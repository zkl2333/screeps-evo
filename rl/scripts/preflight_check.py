"""一键开训前硬体检脚本：Gate ① 标签/掩码闭环、Gate ② 物理合法一致、Gate ③ 阶段配比、Gate ⑤ 奖励红线与 PPO 冒烟。

默认模式约 12~20 秒（Gate ①②③⑤）；`--with-overfit-seed N` 额外运行 Gate ④ 单图过拟合（单次训练严格 <5 分钟，不触碰 val/test）。
任一启用体检闸失败返回非 0 退出码。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bridge.paths import packed_traces_dir  # noqa: E402
from zero.dataset import (  # noqa: E402
    EpisodeShard,
    SequenceChunkDataset,
    classify_episode_windows,
    compute_phase_distribution,
    rcl1_end_tick,
)
from zero.learner_bc import load_model_from_checkpoint  # noqa: E402
from zero.model import ScreepsZeroNet  # noqa: E402
from zero.rollout import evaluate_single_seed  # noqa: E402
import zero.preflight_gates as pg  # noqa: E402


def _pick_train_seeds(pdir: Path, count: int = 5) -> list[int]:
    seeds = sorted(
        int(p.stem.split("_")[1]) for p in pdir.glob("seed_*.npz")
        if 0 < int(p.stem.split("_")[1]) < 500
    )
    # 优先取既有连续小种子；不存在种子 1 时用现有 <500 种子补齐
    preferred = [s for s in [2, 3, 4, 6, 7, 8] if s in seeds]
    for s in seeds:
        if len(preferred) >= count:
            break
        if s not in preferred:
            preferred.append(s)
    return preferred[:count]


def compute_gate1_passed(a_off: dict[str, Any], a_par: dict[str, Any], oracle_illegal: int) -> bool:
    return bool(
        a_off.get("passed")
        and a_par.get("available")
        and int(a_par.get("checked_ticks", 0)) > 0
        and a_par.get("passed")
        and int(oracle_illegal) == 0
    )


def overfit_subprocess_env(root: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """构造 Gate ④ 训练子进程环境：PYTHONPATH 首项固定为当前 worktree 的 rl/ 根，避免导入其他 worktree 代码。"""
    env = dict(os.environ if base_env is None else base_env)
    root_str = str(root.resolve())
    old_pp = env.get("PYTHONPATH", "")
    parts = [p for p in old_pp.split(os.pathsep) if p and Path(p).resolve() != root.resolve()]
    env["PYTHONPATH"] = os.pathsep.join([root_str, *parts])
    return env


def _run_overfit_gate(seed: int, budget_seconds: float, init_ckpt: str) -> dict[str, Any]:
    """Gate ④：单图过拟合训练（硬时间墙 <300s）+ 纯贪心 10,000 tick 真实仿真闭环。"""
    t0 = time.perf_counter()
    run_dir = ROOT / "data" / "runs" / f"preflight_overfit_seed_{int(seed)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale_ckpt in run_dir.glob("*.pt"):
        stale_ckpt.unlink()
    best_out = run_dir / "overfit.pt"
    budget = min(270.0, max(30.0, float(budget_seconds)))

    baseline = json.loads((ROOT / "data" / "benchmarks" / "rcl3_teacher_baseline.json").read_text(encoding="utf-8"))
    teacher_row = next((r for r in baseline["results"] if r.get("seed") == seed and r.get("type") == "summary"), None)
    if teacher_row is None or teacher_row.get("tRcl3") is None:
        raise RuntimeError(f"seed {seed} 的老师基线未破 RCL 3（maxRcl={teacher_row.get('maxRcl') if teacher_row else None}），不能作为单图 RCL 3 验收图")

    cmd = [
        sys.executable, str(ROOT / "scripts" / "train_bc.py"),
        "--only-seed", str(seed), "--no-val", "--phase-balanced",
        "--run-dir", str(run_dir.relative_to(ROOT)), "--best-out", str(best_out.relative_to(ROOT)),
        "--seq-len", "16", "--stride", "8", "--batch-size", "8",
        "--epochs", "500", "--max-steps-per-epoch", "20",
        "--lr", "3e-4", "--move-active-boost", "4.0", "--work-active-boost", "2.0",
        "--build-boost", "5.0", "--spawn-boost", "4.0", "--device", "auto",
    ]
    if init_ckpt:
        cmd.extend(["--resume", init_ckpt])

    train_log = run_dir / "train_overfit.log"
    train_wall = 0.0
    timed_out = False
    with train_log.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=overfit_subprocess_env(ROOT),
            stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
        )
        t_train0 = time.perf_counter()
        while proc.poll() is None:
            if time.perf_counter() - t_train0 >= budget:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
                break
            time.sleep(0.5)
        train_wall = time.perf_counter() - t_train0
    if not timed_out:
        rc = proc.returncode if proc.returncode is not None else proc.wait(timeout=5)
        if rc != 0:
            raise RuntimeError(f"单图过拟合训练异常退出 returncode={rc}，拒绝沿用残缺权重验收，日志见 {train_log}")
    if not best_out.exists():
        raise RuntimeError(f"单图过拟合未产出新鲜权重文件 {best_out}，日志见 {train_log}")

    device = torch.device("cpu")
    torch.set_num_threads(4)
    model, meta = load_model_from_checkpoint(str(best_out), device)
    ev = evaluate_single_seed(
        model, seed=seed, device=device, temperature=0.0,
        spawn_temperature=0.0, build_temperature=0.0, body_temperature=0.0, build_xy_temperature=0.0,
        max_ticks=10_000, post_rcl3_ticks=300,
    )
    passed = bool(ev["maxRcl"] >= 3 and ev["actionCounts"]["buildSite"] > 0 and ev["tRcl3"] is not None)
    return {
        "passed": passed,
        "seed": seed,
        "trainWallSeconds": round(train_wall, 2),
        "stoppedAtTimeBudget": timed_out,
        "overfitMetaEpoch": meta.get("epoch"),
        "tRcl2": ev.get("tRcl2"),
        "tRcl3": ev.get("tRcl3"),
        "maxRcl": ev.get("maxRcl"),
        "steadyPassed": ev.get("steadyPassed"),
        "buildSite": ev["actionCounts"]["buildSite"],
        "builtExtensions": ev.get("builtExtensions", 0),
        "cumE": ev.get("cumE", ev.get("endCumulativeEnergy", 0)),
        "sourceEnergySpent": ev.get("sourceEnergySpent", 0),
        "harvestedCreepEnergy": ev.get("harvestedCreepEnergy", 0),
        "creepsHatched": ev.get("creepsHatched", ev.get("endCreepCount", 0)),
        "illegalIntents": ev.get("illegalIntents", 0),
        "spawnCreate": ev["actionCounts"].get("spawnCreate", 0),
        "dismantle": ev["actionCounts"]["dismantle"],
        "evalWallSeconds": ev.get("wallSeconds"),
        "ckpt": str(best_out.relative_to(ROOT)),
        "endTick": ev.get("endTick"),
        "totalGateWallSeconds": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="一键开训前硬体检脚本（Gate ①②③⑤ 默认全跑，Gate ④ 可选）。")
    parser.add_argument("--with-overfit-seed", type=int, default=None, help="额外运行 Gate ④ 单图过拟合验收（如 25；严禁验证/盲测种子）。")
    parser.add_argument("--overfit-seconds", type=float, default=210.0, help="Gate ④ 训练时间墙（秒，硬上限 270 秒 < 5 分钟）。")
    parser.add_argument("--overfit-init", default="checkpoints/m1_bc_best.pt", help="Gate ④ 热启动权重（只读，绝不覆盖）；空字符串表示从零训练。")
    args = parser.parse_args()

    torch.set_num_threads(4)
    rows: list[tuple[str, bool, str, float]] = []
    details: dict[str, Any] = {}

    # Gate ① 打包标签闭环重放保真闸
    t0 = time.perf_counter()
    pdir = packed_traces_dir()
    seeds = _pick_train_seeds(pdir, 5)
    shards = [EpisodeShard.load(pdir / f"seed_{s}.npz") for s in seeds]
    a_off = pg.audit_packed_labels_and_masks(shards, stride=64)
    a_par = pg.audit_offline_online_mask_parity(seed=3, ticks=200, check_every=20)
    orc_rows = [pg.run_label_oracle_closed_loop(sh, max_ticks=1200) for sh in shards[:2]]
    oracle_illegal = sum(int(r["illegalIntents"]) for r in orc_rows)
    oracle_max_rcl = max(int(r["maxRcl"]) for r in orc_rows)
    g1_ok = compute_gate1_passed(a_off, a_par, oracle_illegal)
    dt1 = time.perf_counter() - t0
    details["gate1"] = {"offline": a_off, "parity": a_par, "oracle": orc_rows}
    oracle_desc = "; ".join(f"s{r['seed']}:maxRcl={r['maxRcl']},site={r['buildSite']},cumE={r['cumE']},非法意图={r['illegalIntents']}" for r in orc_rows)
    rows.append((
        "Gate① 打包标签/掩码保真闸",
        g1_ok,
        f"标签落掩码率={a_off['label_in_mask_rate']:.4f}, bxy解码={a_off['bxy_decode_mask_rate']:.4f}, 在线/离线掩码不一致={a_par['mismatches']}, "
        f"移动帧-1率={a_off['move_neg1_ratio']:.3f}, stay率={a_off['move_stay0_ratio']:.3f}, HORIZON截断率={a_off['horizon_trunc_ratio_among_seek']:.3f}; "
        f"Oracle闭环: {oracle_desc}",
        dt1,
    ))

    # Gate ② 动作头与物理引擎一致性闸
    t0 = time.perf_counter()
    m_init = ScreepsZeroNet()
    leg_init = pg.audit_model_greedy_physical_legality(m_init, seed=3, ticks=120)
    leg_ckpt = None
    ckpt_path = ROOT / "checkpoints" / "m1_bc_best.pt"
    if ckpt_path.exists():
        m_ck, _ = load_model_from_checkpoint(str(ckpt_path), torch.device("cpu"))
        leg_ckpt = pg.audit_model_greedy_physical_legality(m_ck, seed=3, ticks=120)
    g2_ok = leg_init["passed"] and (leg_ckpt is None or leg_ckpt["passed"])
    dt2 = time.perf_counter() - t0
    details["gate2"] = {"randomInit": leg_init, "bcBest": leg_ckpt}
    rows.append((
        "Gate② 动作头物理合法一致闸",
        g2_ok,
        f"随机初始化贪心={leg_init['checkedTicks']}帧非法意图{leg_init['illegalCount']}个; "
        + (f"m1_bc_best贪心={leg_ckpt['checkedTicks']}帧非法意图{leg_ckpt['illegalCount']}个" if leg_ckpt else "无m1_bc_best可测"),
        dt2,
    ))

    # Gate ③ 数据分布与阶段均衡采样闸
    t0 = time.perf_counter()
    pdist = compute_phase_distribution(shards, seq_len=32, stride=16)
    ds_bal = SequenceChunkDataset(shards, seq_len=32, stride=16, phase_balanced=True, rcl1_ratio=0.35, build_ratio=0.15)
    phase_lookup: dict[tuple[int, int], str] = {}
    for ei, sh in enumerate(shards):
        cut = rcl1_end_tick(sh.data)
        for st, ph in classify_episode_windows(sh, 32, 16, cut):
            phase_lookup[(ei, st)] = ph
    cnt_ph = {"rcl1": 0, "rcl2_build": 0, "rcl2_general": 0}
    for item in ds_bal.indices:
        cnt_ph[phase_lookup[item]] += 1
    tot_s = max(1, sum(cnt_ph.values()))
    s_rcl1 = cnt_ph["rcl1"] / tot_s
    s_build = cnt_ph["rcl2_build"] / tot_s
    g3_ok = abs(s_rcl1 - 0.35) <= 0.03 and abs(s_build - 0.15) <= 0.03 and len(ds_bal) > 0
    dt3 = time.perf_counter() - t0
    details["gate3"] = {"raw": pdist, "balancedShare": {"rcl1": s_rcl1, "build": s_build, "general": cnt_ph["rcl2_general"] / tot_s}}
    rows.append((
        "Gate③ 数据分布与阶段均衡闸",
        g3_ok,
        f"原始窗口占比 RCL1={pdist['win_share_rcl1']:.3f}, 施工/工地={pdist['win_share_build']:.3f} -> 均衡后 "
        f"RCL1={s_rcl1:.3f}(目标0.35), 施工/工地={s_build:.3f}(目标0.15)",
        dt3,
    ))

    # Gate ⑤ 奖励反例红线 + 10 轮 PPO 短冒烟（复用 pytest 行为测试）
    t0 = time.perf_counter()
    import pytest

    rc = pytest.main([str(ROOT / "tests" / "test_reward_invariants.py"), "-q", "--tb=short"])
    dt5 = time.perf_counter() - t0
    rows.append((
        "Gate⑤ 奖励反例红线与PPO冒烟闸",
        rc == 0,
        f"pytest test_reward_invariants.py 退出码={rc}（含4条红线不变量 + 10轮真实SubprocVecEnv PPO冒烟<30s）",
        dt5,
    ))

    # 可选 Gate ④ 单图过拟合硬验收
    if args.with_overfit_seed is not None:
        ov_seed = int(args.with_overfit_seed)
        if not (0 < ov_seed < 500):
            print(f"[拒绝] Gate ④ 种子必须满足 0 < seed < 500，收到 {ov_seed}", file=sys.stderr)
            return 2
        try:
            ov = _run_overfit_gate(ov_seed, args.overfit_seconds, args.overfit_init)
            details["gate4"] = ov
            rows.append((
                f"Gate④ 单图(seed {ov_seed})过拟合验收",
                ov["passed"],
                f"tRcl2={ov['tRcl2']} tRcl3={ov['tRcl3']} maxRcl={ov['maxRcl']} steadyPassed={ov['steadyPassed']} "
                f"buildSite={ov['buildSite']} builtExt={ov['builtExtensions']} cumE={ov['cumE']} srcE={ov.get('sourceEnergySpent')} "
                f"hatched={ov.get('creepsHatched')} spCreate={ov.get('spawnCreate')} illegal={ov.get('illegalIntents')} "
                f"trainWall={ov['trainWallSeconds']}s evalWall={ov['evalWallSeconds']}s",
                ov["totalGateWallSeconds"],
            ))
        except Exception as exc:
            details["gate4"] = {"passed": False, "error": str(exc)}
            rows.append(("Gate④ 单图过拟合验收", False, f"执行异常: {exc}", 0.0))

    print("\n================ 开训前硬体检摘要 ================")
    for name, ok, desc, dt in rows:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name} ({dt:.1f}s)\n      {desc}")
    all_ok = all(r[1] for r in rows)
    print(f"==================================================\n总判定: {'全部通过' if all_ok else '存在未过闸项'}\n")
    out_json = ROOT / "data" / "runs" / "preflight_last_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"allPassed": all_ok, "details": details}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
