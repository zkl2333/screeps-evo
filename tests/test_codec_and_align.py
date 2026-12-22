"""老师动作编解码与合法掩码对齐审计测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from bridge.codec import audit_trace_file, strip_non_physical_intents
from bridge.paths import repo_root


def test_strip_non_physical_intents():
    raw = {
        "room": {
            "createFlag": [{"name": "f1", "x": 1, "y": 1}],
            "removeFlag": [{"name": "f2"}],
            "createConstructionSite": [{"x": 10, "y": 10, "structureType": "road", "roomName": "E1S1"}],
        },
        "c1": {"move": {"direction": 1}},
    }
    cleaned, stripped = strip_non_physical_intents(raw)
    assert "createFlag" not in cleaned["room"]
    assert "removeFlag" not in cleaned["room"]
    assert len(cleaned["room"]["createConstructionSite"]) == 1
    assert cleaned["c1"] == {"move": {"direction": 1}}
    assert stripped == {"room.createFlag": 1, "room.removeFlag": 1}


def _recorded_traces() -> list[Path]:
    trace_dir = repo_root() / "data" / "traces"
    if not trace_dir.exists():
        return []
    return sorted(trace_dir.glob("replay_*.jsonl"))


def test_teacher_alignment_on_recorded_traces():
    import json

    from zero.schema import DIR_OFFSETS, ROOM_SIZE

    traces = _recorded_traces()
    if not traces:
        pytest.skip("No recorded replay_*.jsonl traces found under data/traces/")
    for tp in traces:
        report = audit_trace_file(tp)
        assert report["totalDecisions"] > 0
        assert report["unmappedIntents"] == {}, f"Unmapped intents in {tp.name}: {report['unmappedIntents']}"
        assert report["bodyTokenHitRate"] == 1.0, f"Body token miss in {tp.name}"

        # 除老师自身发出的撞墙/出界无效移动外，其余全部动作头必须 100.0% 命中。
        for head, misses in report["headMisses"].items():
            assert head == "creep.move", f"{tp.name} 的 {head} 存在意外未命中：{misses}"

        # 逐条核实 creep.move 未命中确实是越界或天然墙体格。
        if report["headMisses"].get("creep.move", 0) > 0:
            terrain = ""
            with tp.open("r", encoding="utf-8") as f:
                header = json.loads(f.readline())
                terrain = header["terrain"]
            for sample in report["missSamples"]:
                if sample["head"] != "creep.move":
                    continue
                x, y = sample["pos"]
                dx, dy = DIR_OFFSETS[sample["dir"]]
                nx, ny = x + dx, y + dy
                out_of_bounds = nx < 0 or nx >= ROOM_SIZE or ny < 0 or ny >= ROOM_SIZE
                is_wall = (not out_of_bounds) and ((int(terrain[ny * ROOM_SIZE + nx]) & 1) != 0)
                assert out_of_bounds or is_wall, f"False move mask miss in {tp.name}: {sample}"
        assert report["overallHitRate"] >= 0.999
