"""冻结 64/8/16 合法种子池并评测现役老师机器人冲至 RCL 3（含 +300 tick 稳态校验）的基准成绩。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

from bridge.paths import repo_root, teacher_bot_path, zero_sim_bin


def inspect_seeds(bin_path: Path, start: int, count: int) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            str(bin_path),
            "inspect-seeds",
            "--start",
            str(start),
            "--count",
            str(count),
            "--max-scan",
            str(max(100, count * 10)),
        ],
        text=True,
    )
    return json.loads(out)


def run_single_teacher(
    bin_path: Path,
    bot_path: Path,
    seed: int,
    max_ticks: int,
    post_rcl3_ticks: int,
    trace_path: Path | None = None,
) -> dict[str, Any]:
    cmd = [
        str(bin_path),
        "record-teacher",
        "--seed",
        str(seed),
        "--bot",
        str(bot_path),
        "--max-ticks",
        str(max_ticks),
        "--post-rcl3-ticks",
        str(post_rcl3_ticks),
    ]
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--trace", str(trace_path)]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    reached = [r for r in rows if r.get("tRcl3") is not None]
    passed = [r for r in rows if r.get("steadyPassed")]
    times = [int(r["tRcl3"]) for r in passed]
    ms_list = [float(r["msPerTick"]) for r in rows]
    avg_cpu_list = [float(r["avgCpu"]) for r in rows]

    fastest = min(passed, key=lambda r: int(r["tRcl3"])) if passed else None
    slowest = max(passed, key=lambda r: int(r["tRcl3"])) if passed else None

    intent_totals: dict[str, int] = {}
    global_totals: dict[str, int] = {}
    for r in rows:
        for k, v in r.get("intentCounts", {}).items():
            intent_totals[k] = intent_totals.get(k, 0) + int(v)
        for k, v in r.get("globalIntentCounts", {}).items():
            global_totals[k] = global_totals.get(k, 0) + int(v)

    return {
        "count": total,
        "reachedRcl3": len(reached),
        "steadyPassed": len(passed),
        "passRate": round(len(passed) / total, 4) if total else 0.0,
        "tRcl3Mean": round(statistics.mean(times), 2) if times else None,
        "tRcl3Median": round(float(statistics.median(times)), 2) if times else None,
        "tRcl3Min": min(times) if times else None,
        "tRcl3Max": max(times) if times else None,
        "fastestSeed": fastest["seed"] if fastest else None,
        "slowestSeed": slowest["seed"] if slowest else None,
        "msPerTickMean": round(statistics.mean(ms_list), 3) if ms_list else None,
        "avgCpuMean": round(statistics.mean(avg_cpu_list), 3) if avg_cpu_list else None,
        "minBucket": min((float(r["minBucket"]) for r in rows), default=None),
        "bucketEmptyTicksTotal": sum(int(r["bucketEmptyTicks"]) for r in rows),
        "errorCountTotal": sum(int(r["errorCount"]) for r in rows),
        "intentTotals": dict(sorted(intent_totals.items())),
        "globalIntentTotals": dict(sorted(global_totals.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="在冻结的 64/8/16 种子池上评测现役老师机器人。")
    parser.add_argument("--workers", type=int, default=2, help="低并发上限（建议 <=2，防止 CPU 桶节流失真）。")
    parser.add_argument("--max-ticks", type=int, default=10_000)
    parser.add_argument("--post-rcl3-ticks", type=int, default=300)
    parser.add_argument("--out", default="data/benchmarks/rcl3_teacher_baseline.json")
    parser.add_argument("--trace-dir", default="data/traces")
    parser.add_argument("--record-seeds", default="", help="需要同步落盘完整 JSONL 轨迹的种子列表（逗号分隔）。")
    args = parser.parse_args()

    if args.workers < 1 or args.workers > 2:
        raise SystemExit("--workers must be 1 or 2 to avoid CPU bucket throttling distortion")

    root = repo_root()
    bin_path = zero_sim_bin()
    bot_path = teacher_bot_path()
    out_path = root / args.out
    trace_dir = root / args.trace_dir
    record_set = {int(s.strip()) for s in args.record_seeds.split(",") if s.strip()}

    t0 = time.perf_counter()
    splits_meta = {
        "train": inspect_seeds(bin_path, 1, 64),
        "val": inspect_seeds(bin_path, 501, 8),
        "test": inspect_seeds(bin_path, 1001, 16),
    }

    all_tasks: list[tuple[str, int]] = []
    for split_name in ("train", "val", "test"):
        for entry in splits_meta[split_name]["valid"]:
            all_tasks.append((split_name, int(entry["seed"])))

    # 校验训练/验证/盲测三个种子集合互不重叠。
    seen_seeds = [s for _, s in all_tasks]
    assert len(seen_seeds) == len(set(seen_seeds)), "Seed overlap detected across splits!"

    print(
        f"Evaluating {len(all_tasks)} seeds (train=64, val=8, test=16) with workers={args.workers}...",
        file=sys.stderr,
    )

    results_by_seed: dict[int, dict[str, Any]] = {}
    done_cnt = 0
    if args.workers == 1:
        for split_name, seed in all_tasks:
            tp = (trace_dir / f"seed_{seed}.jsonl") if seed in record_set else None
            res = run_single_teacher(bin_path, bot_path, seed, args.max_ticks, args.post_rcl3_ticks, tp)
            res["split"] = split_name
            results_by_seed[seed] = res
            done_cnt += 1
            print(
                f"[{done_cnt:2d}/{len(all_tasks)}] {split_name:5s} seed={seed:4d} "
                f"src={res['sources']} tRcl3={res['tRcl3']} steady={res['steadyPassed']} "
                f"ms/tick={res['msPerTick']} minBucket={res['minBucket']} err={res['errorCount']}",
                file=sys.stderr,
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            fut_map = {}
            for split_name, seed in all_tasks:
                tp = (trace_dir / f"seed_{seed}.jsonl") if seed in record_set else None
                fut = ex.submit(run_single_teacher, bin_path, bot_path, seed, args.max_ticks, args.post_rcl3_ticks, tp)
                fut_map[fut] = (split_name, seed)
            for fut in as_completed(fut_map):
                split_name, seed = fut_map[fut]
                res = fut.result()
                res["split"] = split_name
                results_by_seed[seed] = res
                done_cnt += 1
                print(
                    f"[{done_cnt:2d}/{len(all_tasks)}] {split_name:5s} seed={seed:4d} "
                    f"src={res['sources']} tRcl3={res['tRcl3']} steady={res['steadyPassed']} "
                    f"ms/tick={res['msPerTick']} minBucket={res['minBucket']} err={res['errorCount']}",
                    file=sys.stderr,
                )

    all_rows = [results_by_seed[s] for _, s in all_tasks]
    split_summaries = {}
    for split_name in ("train", "val", "test"):
        srows = [r for r in all_rows if r["split"] == split_name]
        split_summaries[split_name] = summarize_group(srows)

    source_summaries = {
        "1_source": summarize_group([r for r in all_rows if int(r["sources"]) == 1]),
        "2_source": summarize_group([r for r in all_rows if int(r["sources"]) == 2]),
    }

    wall_total = round(time.perf_counter() - t0, 2)
    payload = {
        "schemaVersion": 1,
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "worldMode": "1x1",
        "maxTicks": args.max_ticks,
        "postRcl3Ticks": args.post_rcl3_ticks,
        "workers": args.workers,
        "wallSecondsTotal": wall_total,
        "seedPools": {
            name: {
                "start": meta["start"],
                "count": meta["count"],
                "lastScanned": meta["lastScanned"],
                "skipped": meta["skipped"],
                "seeds": [int(v["seed"]) for v in meta["valid"]],
            }
            for name, meta in splits_meta.items()
        },
        "summary": {
            "overall": summarize_group(all_rows),
            "bySplit": split_summaries,
            "bySourceCount": source_summaries,
        },
        "results": all_rows,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote baseline to {out_path} in {wall_total}s", file=sys.stderr)
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
