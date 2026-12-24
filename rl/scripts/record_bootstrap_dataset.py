"""录制极简全能工过渡老师轨迹并打包为标准 .npz 分片（严格仅限 0 < seed < 500）。

产物写入独立的 data/traces/packed_bootstrap/，绝不触碰现役老师 packed/ 或验证/盲测种子。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bridge.codec import decode_actions_to_intents  # noqa: E402
from bridge.env import ZeroSimPipe  # noqa: E402
from bridge.paths import packed_traces_dir, repo_root  # noqa: E402
from zero.bootstrap_teacher import DEFAULT_TARGET_CREEPS, bootstrap_actions  # noqa: E402
from zero.intent_audit import intents_physical_errors  # noqa: E402
from zero.mask import compute_action_masks  # noqa: E402
from zero.obs import encode_observation  # noqa: E402
from zero.packer import pack_trace_to_npz  # noqa: E402
from zero.pathfinder import PathCache  # noqa: E402
from zero.schema import N_MAX_ENTITIES, cumulative_controller_energy  # noqa: E402


def validate_bootstrap_seed(seed: int) -> int:
    """硬种子守门：任何录制/训练分片种子必须严格满足 0 < seed < 500。"""
    s = int(seed)
    if not (0 < s < 500):
        raise ValueError(f"过渡数据严禁录制种子 {seed}：必须严格满足 0 < seed < 500")
    return s


def record_bootstrap_episode(
    seed: int,
    out_dir: str | Path,
    max_ticks: int = 900,
    extra_after_rcl2: int = 250,
    target_creeps: int = DEFAULT_TARGET_CREEPS,
) -> dict[str, Any]:
    seed = validate_bootstrap_seed(seed)
    out_path = Path(out_dir).resolve()
    if out_path == packed_traces_dir().resolve():
        raise ValueError(f"严禁写入现役老师 packed 目录 {out_path}，请使用独立 packed_bootstrap 目录")
    out_path.mkdir(parents=True, exist_ok=True)
    npz_path = out_path / f"seed_{seed}.npz"

    t0 = time.perf_counter()
    max_rcl = 1
    t_rcl2: int | None = None
    t_rcl3: int | None = None
    illegal_intents = 0
    ticks = 0
    cum_e = 0
    end_tick = 0

    with tempfile.TemporaryDirectory(prefix=f"_bs_{seed}_", dir=str(out_path)) as tmp_d:
        trace_path = Path(tmp_d) / "trace.jsonl"
        with ZeroSimPipe(seed=seed, max_ticks=max_ticks, post_rcl3_ticks=300) as pipe:
            terrain = pipe.terrain
            pc = PathCache(terrain)
            snap = pipe.last_reset["snapshot"]
            sources_cnt = int(pipe.last_reset.get("sources", len(snap.get("sources", []))))
            seq = 0

            def _name(sid: str) -> str:
                nonlocal seq
                seq += 1
                return f"b{seq}_{sid[-3:]}"

            mt_direct_rows: list[Any] = []
            with trace_path.open("w", encoding="utf-8") as fp:
                fp.write(json.dumps({"type": "header", "seed": seed, "sources": sources_cnt, "terrain": terrain}) + "\n")
                for _ in range(max_ticks):
                    obs = encode_observation(snap, terrain)
                    masks = compute_action_masks(snap, terrain, obs)
                    act = bootstrap_actions(snap, obs, target_creeps=target_creeps, masks=masks)
                    intents = decode_actions_to_intents(act, snap, obs, creep_name_fn=_name, path_cache=pc)
                    illegal_intents += len(intents_physical_errors(intents, snap, obs, masks))

                    mt_row = np.full((N_MAX_ENTITIES,), -1, dtype=np.int16)
                    for cid, ca in act.creeps.items():
                        slot = obs.entity_id_to_idx.get(cid)
                        if slot is not None and 0 <= slot < N_MAX_ENTITIES:
                            mt_row[slot] = int(ca.move_target)
                    mt_direct_rows.append(mt_row)

                    fp.write(json.dumps({
                        "type": "tick", "tick": int(snap.get("tick", ticks)), "snapshot": snap, "intents": intents,
                    }) + "\n")

                    resp = pipe.step(intents, strip_non_physical=True)
                    snap = resp["snapshot"]
                    ticks += 1
                    end_tick = int(snap.get("tick", ticks))
                    ctrl = snap.get("controller") or {}
                    lvl = int(ctrl.get("level", 1))
                    max_rcl = max(max_rcl, lvl)
                    if t_rcl2 is None and lvl >= 2:
                        t_rcl2 = int(snap.get("tick", end_tick))
                    if resp.get("tRcl3") is not None and t_rcl3 is None:
                        t_rcl3 = int(resp["tRcl3"])
                    cum_e = cumulative_controller_energy(lvl, int(ctrl.get("progress", 0)))

                    if resp["done"]:
                        break
                    if t_rcl2 is not None and ticks >= int(t_rcl2) + int(extra_after_rcl2):
                        break

                fp.write(json.dumps({
                    "type": "summary", "tRcl3": t_rcl3, "steadyPassed": False, "errorCount": illegal_intents,
                }) + "\n")

        pack_info = pack_trace_to_npz(trace_path, npz_path)

    with np.load(npz_path, allow_pickle=False) as z:
        merged = {k: z[k] for k in z.files}
    merged["move_target_lbl"] = np.stack(mt_direct_rows[: int(pack_info["ticks"])], axis=0)
    np.savez_compressed(npz_path, **merged)

    return {
        "seed": seed,
        "status": "ok",
        "ticks": int(pack_info["ticks"]),
        "endTick": end_tick,
        "maxRcl": max_rcl,
        "tRcl2": t_rcl2,
        "cumE": int(cum_e),
        "illegalIntents": int(illegal_intents),
        "spawnPos": int(pack_info["spawnPos"]),
        "skippedLabels": pack_info["skippedLabels"],
        "hitRate": pack_info["audit"]["overallHitRate"],
        "bodyTokenHitRate": pack_info["audit"]["bodyTokenHitRate"],
        "sizeBytes": int(pack_info["sizeBytes"]),
        "wallSeconds": round(time.perf_counter() - t0, 2),
        "npzPath": str(npz_path),
    }


def parse_bootstrap_seeds(raw: str) -> list[int]:
    """解析显式 --seeds 并做保序去重，全部种子必须满足 0 < seed < 500。"""
    out: list[int] = []
    seen: set[int] = set()
    for tok in raw.split(","):
        if not tok.strip():
            continue
        s = validate_bootstrap_seed(int(tok.strip()))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def is_valid_bootstrap_npz(path: Path | str) -> bool:
    """检查已有分片存在且可读（含核心键并实际解压校验 num_ticks），损坏或缺失返回 False。"""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        with np.load(p, allow_pickle=False) as z:
            if "seed" not in z.files or "num_ticks" not in z.files:
                return False
            return int(z["num_ticks"]) >= 0
    except Exception:
        return False


def default_bootstrap_seeds(baseline_path: Path, count: int = 36) -> list[int]:
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    pool = [int(s) for s in data["seedPools"]["train"]["seeds"] if 0 < int(s) < 500]
    chosen = list(pool[:max(1, count)])
    if 25 not in chosen:
        chosen = [25] + chosen[:-1]
    for s in chosen:
        validate_bootstrap_seed(s)
    return sorted(set(chosen))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="录制极简全能工过渡轨迹并打包（严格 0 < seed < 500）。")
    p.add_argument("--out-dir", default="data/traces/packed_bootstrap")
    p.add_argument("--baseline", default="data/benchmarks/rcl3_teacher_baseline.json")
    p.add_argument("--count", type=int, default=36)
    p.add_argument("--seeds", default="", help="显式逗号分隔训练种子（全部必须 0 < s < 500，自动保序去重）。")
    p.add_argument("--max-ticks", type=int, default=900)
    p.add_argument("--extra-after-rcl2", type=int, default=250)
    p.add_argument("--target-creeps", type=int, default=DEFAULT_TARGET_CREEPS)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--force", action="store_true", help="强制重录已存在且合法的 seed_<N>.npz（默认跳过）。")
    args = p.parse_args(argv)

    root = repo_root()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_resolved = out_dir.resolve()
    if out_resolved == packed_traces_dir().resolve():
        raise SystemExit("拒绝覆盖现役老师 data/traces/packed/！请改用 packed_bootstrap。")

    if args.seeds.strip():
        seeds = parse_bootstrap_seeds(args.seeds)
    else:
        seeds = default_bootstrap_seeds(root / args.baseline, count=args.count)
    for s in seeds:
        validate_bootstrap_seed(s)

    to_record: list[int] = []
    skipped: list[int] = []
    for s in seeds:
        if not args.force and is_valid_bootstrap_npz(out_dir / f"seed_{s}.npz"):
            skipped.append(s)
        else:
            to_record.append(s)

    print(
        f"Recording {len(to_record)}/{len(seeds)} bootstrap seeds (skip {len(skipped)} existing valid, max={max(seeds)} < 500) -> {out_dir}",
        file=sys.stderr,
    )
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {
            ex.submit(
                record_bootstrap_episode, s, out_dir,
                args.max_ticks, args.extra_after_rcl2, args.target_creeps,
            ): s
            for s in to_record
        }
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"  seed={r['seed']:3d} maxRcl={r['maxRcl']} tRcl2={r['tRcl2']} cumE={r['cumE']} "
                f"ticks={r['ticks']} sp={r['spawnPos']} illegal={r['illegalIntents']} "
                f"hit={r['hitRate']:.4f} bodyHit={r['bodyTokenHitRate']:.4f} t={r['wallSeconds']}s",
                file=sys.stderr,
                flush=True,
            )

    results.sort(key=lambda r: int(r["seed"]))
    passed = [r for r in results if r["maxRcl"] >= 2]
    t2s = [float(r["tRcl2"]) for r in passed if r["tRcl2"] is not None]
    manifest = {
        "count": len(results),
        "skippedSeeds": skipped,
        "rcl2Passed": len(passed),
        "rcl2PassRate": round(len(passed) / max(1, len(results)), 4),
        "meanTRcl2": round(sum(t2s) / len(t2s), 2) if t2s else None,
        "meanCumE": round(sum(r["cumE"] for r in results) / max(1, len(results)), 1),
        "totalIllegalIntents": sum(r["illegalIntents"] for r in results),
        "totalSkippedLabels": sum(len(r["skippedLabels"]) for r in results),
        "wallSeconds": round(time.perf_counter() - t0, 2),
        "episodes": results,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "episodes"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
