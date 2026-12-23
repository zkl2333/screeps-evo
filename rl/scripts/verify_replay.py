"""M0 第一铁律校验器：将录制的老师物理 `UserIntents` 回灌免 V8 `gym-pipe`，
断言从第 1 `tick` 到终局 100% 逐帧物理状态零差异。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from bridge.codec import strip_non_physical_intents
from bridge.env import ZeroSimPipe
from bridge.paths import zero_sim_bin


def _creep_key(c: dict[str, Any]) -> tuple[Any, ...]:
    return (
        c.get("id"),
        c.get("x"),
        c.get("y"),
        c.get("hits"),
        c.get("energy"),
        c.get("ttl"),
        c.get("fatigue"),
        c.get("spawning"),
    )


def _struct_key(s: dict[str, Any]) -> tuple[Any, ...]:
    return (
        s.get("id"),
        s.get("type"),
        s.get("x"),
        s.get("y"),
        s.get("hits"),
        s.get("energy"),
    )


def _site_key(cs: dict[str, Any]) -> tuple[Any, ...]:
    return (
        cs.get("id"),
        cs.get("structureType"),
        cs.get("x"),
        cs.get("y"),
        cs.get("progress"),
        cs.get("progressTotal"),
    )


def compare_snapshots(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """逐字段对比 V8 录制快照与免 V8 回放快照中的全部必检物理状态。"""
    diffs: list[str] = []

    ec = expected.get("controller", {})
    ac = actual.get("controller", {})
    if (ec.get("level"), ec.get("progress")) != (ac.get("level"), ac.get("progress")):
        diffs.append(
            f"controller mismatch: expected=({ec.get('level')},{ec.get('progress')}) "
            f"actual=({ac.get('level')},{ac.get('progress')})"
        )

    if (expected.get("energyAvailable"), expected.get("energyCapacityAvailable")) != (
        actual.get("energyAvailable"),
        actual.get("energyCapacityAvailable"),
    ):
        diffs.append(
            f"room energy mismatch: expected=({expected.get('energyAvailable')},{expected.get('energyCapacityAvailable')}) "
            f"actual=({actual.get('energyAvailable')},{actual.get('energyCapacityAvailable')})"
        )

    ecreeps = sorted((_creep_key(c) for c in expected.get("creeps", [])), key=lambda t: str(t[0]))
    acreeps = sorted((_creep_key(c) for c in actual.get("creeps", [])), key=lambda t: str(t[0]))
    if ecreeps != acreeps:
        diffs.append(f"creeps mismatch: expected_n={len(ecreeps)} actual_n={len(acreeps)}")

    estructs = sorted((_struct_key(s) for s in expected.get("structures", [])), key=lambda t: str(t[0]))
    astructs = sorted((_struct_key(s) for s in actual.get("structures", [])), key=lambda t: str(t[0]))
    if estructs != astructs:
        diffs.append(f"structures mismatch: expected_n={len(estructs)} actual_n={len(astructs)}")

    esites = sorted((_site_key(cs) for cs in expected.get("constructionSites", [])), key=lambda t: str(t[0]))
    asites = sorted((_site_key(cs) for cs in actual.get("constructionSites", [])), key=lambda t: str(t[0]))
    if esites != asites:
        diffs.append(f"constructionSites mismatch: expected_n={len(esites)} actual_n={len(asites)}")

    return diffs


def verify_trace(trace_path: str | Path, bin_path: Path | None = None) -> dict[str, Any]:
    path = Path(trace_path)
    sim_bin = bin_path or zero_sim_bin()
    header: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    stripped_totals: dict[str, int] = {}
    ticks_verified = 0
    mismatches: list[dict[str, Any]] = []
    started = time.perf_counter()

    with path.open("r", encoding="utf-8") as f:
        header_line = f.readline().strip()
        header = json.loads(header_line)
        if header.get("type") != "header":
            raise ValueError(f"Expected header line first in {path}")

        seed = int(header["seed"])
        with ZeroSimPipe(seed=seed, max_ticks=20_000, post_rcl3_ticks=20_000, bin_path=sim_bin) as pipe:
            if pipe.terrain != header["terrain"]:
                raise AssertionError(f"Terrain mismatch on seed {seed}")
            if pipe.room != header["room"]:
                raise AssertionError(f"Room mismatch on seed {seed}: {pipe.room} != {header['room']}")

            for raw_line in f:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                rec = json.loads(raw_line)
                rtype = rec.get("type")
                if rtype == "summary":
                    summary = rec
                    continue
                if rtype != "tick":
                    continue

                tick_num = int(rec["tick"])
                expected_before = rec["snapshot"]
                expected_after = rec["afterSnapshot"]

                if ticks_verified == 0:
                    init_diffs = compare_snapshots(expected_before, pipe.last_reset["snapshot"])
                    if init_diffs:
                        mismatches.append({"tick": tick_num, "phase": "before", "diffs": init_diffs})
                        break

                raw_all_rooms = rec.get("allRoomIntents")
                if isinstance(raw_all_rooms, dict) and raw_all_rooms:
                    cleaned_rooms: dict[str, Any] = {}
                    for rname, rintents in raw_all_rooms.items():
                        cleaned_r, stripped = strip_non_physical_intents(rintents)
                        for k, v in stripped.items():
                            stripped_totals[k] = stripped_totals.get(k, 0) + v
                        if cleaned_r:
                            cleaned_rooms[rname] = cleaned_r
                    step_resp = pipe.step({}, strip_non_physical=True, rooms=cleaned_rooms)
                else:
                    physical_intents, stripped = strip_non_physical_intents(rec.get("intents", {}))
                    for k, v in stripped.items():
                        stripped_totals[k] = stripped_totals.get(k, 0) + v
                    step_resp = pipe.step(physical_intents, strip_non_physical=True)
                actual_after = step_resp["snapshot"]
                after_diffs = compare_snapshots(expected_after, actual_after)
                if after_diffs:
                    mismatches.append({"tick": tick_num, "phase": "after", "diffs": after_diffs})
                    break
                ticks_verified += 1

    elapsed = time.perf_counter() - started
    return {
        "trace": path.name,
        "seed": int(header["seed"]),
        "room": header["room"],
        "sources": header.get("sources"),
        "ticksVerified": ticks_verified,
        "expectedTicks": summary.get("ticksRun") if summary else ticks_verified,
        "tRcl3": summary.get("tRcl3") if summary else None,
        "steadyPassed": summary.get("steadyPassed") if summary else None,
        "passed": len(mismatches) == 0 and (summary is None or ticks_verified == int(summary.get("ticksRun", ticks_verified))),
        "mismatches": mismatches,
        "strippedNonPhysical": stripped_totals,
        "pipeWallSeconds": round(elapsed, 3),
        "pipeMsPerTick": round((elapsed * 1000.0) / max(1, ticks_verified), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="校验 V8 老师轨迹经免 V8 gym-pipe 回放的 100% 逐帧物理一致性。")
    parser.add_argument("traces", nargs="+", help="一个或多个已录制的 JSONL 轨迹文件。")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式报告。")
    args = parser.parse_args()

    results = [verify_trace(t) for t in args.traces]
    all_ok = all(r["passed"] for r in results)
    if args.json:
        print(json.dumps({"allPassed": all_ok, "results": results}, indent=2, ensure_ascii=False))
    else:
        for r in results:
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"[{status}] seed={r['seed']} room={r['room']} sources={r['sources']} "
                f"ticks={r['ticksVerified']}/{r['expectedTicks']} tRcl3={r['tRcl3']} "
                f"steady={r['steadyPassed']} pipe={r['pipeMsPerTick']} ms/tick "
                f"stripped={r['strippedNonPhysical']}"
            )
            if r["mismatches"]:
                print(f"  first mismatch: {r['mismatches'][0]}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
