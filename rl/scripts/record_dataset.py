"""录制现役老师通关轨迹并实时打包为紧凑 `.npz` 序列分片（严格仅限 seed < 500）。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from bridge.paths import repo_root, teacher_bot_path, zero_sim_bin
from zero.packer import pack_trace_to_npz


def _record_and_pack_one(
    bin_path: Path,
    bot_path: Path,
    seed: int,
    out_dir: Path,
    tmp_dir: Path,
    max_ticks: int,
    post_rcl3_ticks: int,
    keep_replay: bool,
    force: bool,
) -> dict[str, Any]:
    if seed >= 500:
        raise ValueError(f"严禁录制验证/盲测集种子 {seed} 用于训练！")
    npz_path = out_dir / f"seed_{seed}.npz"
    replay_path = tmp_dir.parent / f"replay_seed_{seed}.jsonl"
    if npz_path.exists() and not force and (not keep_replay or replay_path.exists()):
        return {"seed": seed, "status": "cached", "sizeBytes": npz_path.stat().st_size}

    t0 = time.perf_counter()
    trace_path = replay_path if keep_replay else (tmp_dir / f"tmp_seed_{seed}.jsonl")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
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
        "--trace",
        str(trace_path),
    ]
    raw_out = subprocess.check_output(cmd, text=True)
    summary = json.loads(raw_out)

    if not summary.get("steadyPassed") or int(summary.get("errorCount", 0)) != 0:
        if not keep_replay and trace_path.exists():
            trace_path.unlink()
        return {
            "seed": seed,
            "status": "filtered_unpassed",
            "sources": summary.get("sources"),
            "tRcl3": summary.get("tRcl3"),
            "steadyPassed": summary.get("steadyPassed"),
            "errorCount": summary.get("errorCount"),
        }

    pack_info = pack_trace_to_npz(trace_path, npz_path)
    if not keep_replay and trace_path.exists():
        trace_path.unlink()

    pack_info["status"] = "ok"
    pack_info["wallSeconds"] = round(time.perf_counter() - t0, 2)
    return pack_info


def _load_baseline_train_passed_seeds(baseline_path: Path) -> list[int]:
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    seeds = [
        int(r["seed"])
        for r in data["results"]
        if r.get("split") == "train" and r.get("steadyPassed") and int(r.get("errorCount", 0)) == 0 and int(r["seed"]) < 500
    ]
    return sorted(set(seeds))


def _inspect_extra_seeds(bin_path: Path, start: int, count: int) -> list[int]:
    if count <= 0:
        return []
    raw = subprocess.check_output(
        [str(bin_path), "inspect-seeds", "--start", str(start), "--count", str(count), "--max-scan", str(max(100, count * 6))],
        text=True,
    )
    info = json.loads(raw)
    seeds = [int(v["seed"]) for v in info["valid"] if int(v["seed"]) < 500]
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="录制并打包现役老师通关轨迹（严格 seed < 500）。")
    parser.add_argument("--workers", type=int, default=3, help="并行录制进程数（建议 2..4，避免 CPU 桶耗尽）。")
    parser.add_argument("--out-dir", default="data/traces/packed")
    parser.add_argument("--baseline", default="data/benchmarks/rcl3_teacher_baseline.json")
    parser.add_argument("--extra-start", type=int, default=65, help="补充训练种子起始值。")
    parser.add_argument("--extra-count", type=int, default=0, help="从 65..256 额外补充的合法种子数量。")
    parser.add_argument("--max-seeds", type=int, default=0, help="调试用：仅录制前 N 个种子（0 表示全部）。")
    parser.add_argument("--keep-replay-seeds", default="2,3,4", help="保留原始 JSONL 供 M0 回放回归测试的种子。")
    parser.add_argument("--max-ticks", type=int, default=10_000)
    parser.add_argument("--post-rcl3-ticks", type=int, default=300)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = repo_root()
    bin_path = zero_sim_bin()
    bot_path = teacher_bot_path()
    out_dir = root / args.out_dir
    tmp_dir = out_dir.parent / "_tmp_jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    keep_set = {int(s.strip()) for s in args.keep_replay_seeds.split(",") if s.strip()}
    seeds = _load_baseline_train_passed_seeds(root / args.baseline)
    extra = [s for s in _inspect_extra_seeds(bin_path, args.extra_start, args.extra_count) if s <= 256 and s not in seeds]
    all_seeds = sorted(set(seeds + extra))
    if args.max_seeds > 0:
        all_seeds = all_seeds[: args.max_seeds]

    print(f"Preparing {len(all_seeds)} teacher train seeds (<500), workers={args.workers}...", file=sys.stderr)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    skipped_totals: dict[str, int] = {}
    ok_cnt = 0
    total_ticks = 0
    total_bytes = 0
    done = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {
            ex.submit(
                _record_and_pack_one,
                bin_path,
                bot_path,
                seed,
                out_dir,
                tmp_dir,
                args.max_ticks,
                args.post_rcl3_ticks,
                seed in keep_set,
                args.force,
            ): seed
            for seed in all_seeds
        }
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            st = res["status"]
            if st == "ok":
                ok_cnt += 1
                total_ticks += int(res.get("ticks", 0))
                total_bytes += int(res.get("sizeBytes", 0))
                for k, v in res.get("skippedLabels", {}).items():
                    skipped_totals[k] = skipped_totals.get(k, 0) + int(v)
                print(
                    f"[{done:2d}/{len(all_seeds)}] seed={res['seed']:3d} src={res['sources']} "
                    f"ticks={res['ticks']:5d} tRcl3={res['tRcl3']:4d} "
                    f"build={res['buildPos']:2d} spawn={res['spawnPos']:3d} "
                    f"hit={res['audit']['overallHitRate']:.5f} size={res['sizeBytes']/1e6:.2f}MB "
                    f"t={res['wallSeconds']}s",
                    file=sys.stderr,
                )
            elif st == "cached":
                ok_cnt += 1
                total_bytes += int(res.get("sizeBytes", 0))
                print(f"[{done:2d}/{len(all_seeds)}] seed={res['seed']:3d} CACHED", file=sys.stderr)
            else:
                print(f"[{done:2d}/{len(all_seeds)}] seed={res['seed']:3d} SKIPPED ({st}) tRcl3={res.get('tRcl3')}", file=sys.stderr)

    try:
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()
    except OSError:
        pass

    results.sort(key=lambda r: int(r["seed"]))
    manifest = {
        "totalSeeds": len(all_seeds),
        "packedCount": ok_cnt,
        "totalTicksNewlyPacked": total_ticks,
        "totalSizeMB": round(total_bytes / 1e6, 2),
        "skippedLabelsTotal": skipped_totals,
        "wallSeconds": round(time.perf_counter() - t0, 2),
        "episodes": [
            {k: v for k, v in r.items() if k != "audit"} | ({"hitRate": r["audit"]["overallHitRate"], "bodyHitRate": r["audit"]["bodyTokenHitRate"]} if "audit" in r else {})
            for r in results
        ],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Done in {manifest['wallSeconds']}s. Manifest -> {manifest_path}", file=sys.stderr)
    print(json.dumps({k: v for k, v in manifest.items() if k != "episodes"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
