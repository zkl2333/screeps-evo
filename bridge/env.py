"""封装免 V8 `zero-sim gym-pipe` 子进程的通信客户端。"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

from bridge.paths import zero_sim_bin
from zero.schema import MAX_TICKS, POST_RCL3_TICKS


class ZeroSimPipe:
    """免 V8 `zero-sim gym-pipe` 的行分隔 JSON 标准输入输出客户端。"""

    def __init__(
        self,
        seed: int = 1,
        max_ticks: int = MAX_TICKS,
        post_rcl3_ticks: int = POST_RCL3_TICKS,
        bin_path: Path | None = None,
    ) -> None:
        self.bin_path = bin_path or zero_sim_bin()
        self.proc = subprocess.Popen(
            [
                str(self.bin_path),
                "gym-pipe",
                "--seed",
                str(int(seed)),
                "--max-ticks",
                str(int(max_ticks)),
                "--post-rcl3-ticks",
                str(int(post_rcl3_ticks)),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.terrain: str = ""
        self.room: str = ""
        self.user_id: str = ""
        self.last_reset: dict[str, Any] = self._read_msg()
        if self.last_reset.get("type") != "reset":
            raise RuntimeError(f"Expected reset message from zero-sim, got: {self.last_reset}")
        self.terrain = self.last_reset["terrain"]
        self.room = self.last_reset["room"]
        self.user_id = self.last_reset["userId"]

    def _read_msg(self) -> dict[str, Any]:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"zero-sim gym-pipe closed unexpectedly. stderr={stderr.strip()}")
        msg = json.loads(line)
        if msg.get("type") == "error":
            raise RuntimeError(f"zero-sim error: {msg.get('message')}")
        return msg

    def _send(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()

    def reset(
        self,
        seed: int,
        max_ticks: int = MAX_TICKS,
        post_rcl3_ticks: int = POST_RCL3_TICKS,
    ) -> dict[str, Any]:
        self._send(
            {
                "cmd": "reset",
                "seed": int(seed),
                "maxTicks": int(max_ticks),
                "postRcl3Ticks": int(post_rcl3_ticks),
            }
        )
        msg = self._read_msg()
        self.last_reset = msg
        self.terrain = msg["terrain"]
        self.room = msg["room"]
        self.user_id = msg["userId"]
        return msg

    def step(
        self,
        intents: dict[str, Any],
        strip_non_physical: bool = True,
        rooms: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cmd": "step",
            "intents": intents,
            "stripNonPhysical": bool(strip_non_physical),
        }
        if rooms is not None:
            payload["rooms"] = rooms
        self._send(payload)
        return self._read_msg()

    def close(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            self._send({"cmd": "close"})
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=3)

    def __enter__(self) -> ZeroSimPipe:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
