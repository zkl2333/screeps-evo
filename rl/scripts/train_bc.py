"""M1 行为克隆训练脚本：在 Apple M4 MPS 上执行截断 BPTT 训练，仅依据 val 闭环成绩选优。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bridge.paths import packed_traces_dir, repo_root
from zero.dataset import (
    SequenceChunkDataset,
    StatefulStreamBatcher,
    apply_rcl2_curriculum,
    ThreadPrefetchLoader,
    load_shards_from_dir,
)
from zero.learner_bc import (
    BCLossWeights,
    LOSS_NAMES,
    compute_bc_loss,
    export_fp16_checkpoint,
    save_training_checkpoint,
)
from zero.model import ScreepsZeroNet, count_parameters
from zero.rollout import evaluate_seeds_parallel, summarize_eval


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("当前环境 MPS 不可用，请检查 Apple Silicon PyTorch 安装。")
    return torch.device(requested)


def _load_val_seeds(baseline_path: Path) -> list[int]:
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in data["seedPools"]["val"]["seeds"]]
    assert all(500 <= s < 1000 for s in seeds), f"val seeds out of expected range: {seeds}"
    return seeds


def _val_score_key(summary: dict[str, Any]) -> tuple[int, int, int, int, float, float]:
    passed = int(summary["steadyPassed"])
    g1 = int(summary.get("gate1Rcl2Count", 0))
    rcl2 = int(summary.get("reachedRcl2", 0))
    rcl3 = int(summary.get("reachedRcl3", 0))
    med = float(summary["tRcl3Median"]) if summary["tRcl3Median"] is not None else 1e9
    mean_e = float(summary.get("meanEndCumEnergy", 0.0))
    return (passed, g1, rcl2, rcl3, mean_e, -med)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def freeze_trunk_parameters(model: ScreepsZeroNet) -> None:
    """冻结除动作头（heads.*）外的全部主干与 GRU 参数，消除共享主干上多动作头梯度互扰并省主干反向开销。"""
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("heads."))


def validate_overfit_best_out(best_out: Path, root: Path, only_seed: int | None) -> None:
    """单图过拟合模式严禁把输出权重写到基线 checkpoints/m1_bc_best.pt（支持绝对路径与相对 root 路径）。"""
    if only_seed is None:
        return
    resolved = best_out if best_out.is_absolute() else root / best_out
    base_ckpt = (root / "checkpoints" / "m1_bc_best.pt").resolve()
    if resolved.resolve() == base_ckpt:
        raise ValueError("单图过拟合严禁覆盖 checkpoints/m1_bc_best.pt，请用 --best-out 指定 data/runs/ 下的隔离路径")


def main() -> None:
    parser = argparse.ArgumentParser(description="在 Apple M4 MPS 上训练 M1 行为克隆模型。")
    parser.add_argument("--data-dir", default="data/traces/packed")
    parser.add_argument("--rcl2-curriculum", action="store_true", help="仅截取 tick 0 到 RCL2 达标后 post-ticks 的课程切片训练。")
    parser.add_argument("--rcl2-post-ticks", type=int, default=300)
    parser.add_argument("--early-stop-gate1", action="store_true", help="val 上 RCL2>=200cumE 地图数达到 gate1-min-pass 时提前结束 BC。")
    parser.add_argument("--gate1-min-pass", type=int, default=6)
    parser.add_argument("--gate1-min-cume", type=float, default=200.0)
    parser.add_argument("--baseline", default="data/benchmarks/rcl3_teacher_baseline.json")
    parser.add_argument("--run-dir", default="data/runs/m1_bc")
    parser.add_argument("--best-out", default="checkpoints/m1_bc_best.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-steps-per-epoch", type=int, default=400)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--only-seed", type=int, default=None, help="仅使用指定训练种子（必须 <500）做单图训练。")
    parser.add_argument("--no-val", action="store_true", help="跳过 val 评测选优（不触碰验证集），按训练损失保存权重。")
    parser.add_argument("--phase-balanced", action="store_true", help="启用阶段与施工均衡采样。")
    parser.add_argument("--rcl1-ratio", type=float, default=0.35)
    parser.add_argument("--build-ratio", type=float, default=0.15)
    parser.add_argument("--eval-max-ticks", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default="", help="可选：从已有权重热启动继续微调。")
    parser.add_argument("--oversample-build", type=int, default=4)
    parser.add_argument("--oversample-spawn", type=int, default=0)
    parser.add_argument("--oversample-remove", type=int, default=6)
    parser.add_argument("--oversample-start", type=int, default=12)
    parser.add_argument("--spawn-boost", type=float, default=1.0)
    parser.add_argument("--spawn-create-balance", type=float, default=0.0, help=">0 时 spawn_op 正孵化分支在交叉熵中的目标占比（如 0.5）。")
    parser.add_argument("--build-pos-balance", type=float, default=0.0, help=">0 时 build_type 放工地正分支在交叉熵中的目标占比（如 0.5）。")
    parser.add_argument("--build-boost", type=float, default=3.0)
    parser.add_argument("--remove-boost", type=float, default=4.0)
    parser.add_argument("--move-active-boost", type=float, default=1.0)
    parser.add_argument("--work-active-boost", type=float, default=1.0)
    parser.add_argument("--move-target-weight", type=float, default=2.0)
    parser.add_argument("--work-op-weight", type=float, default=1.5)
    parser.add_argument("--spawn-body-weight", type=float, default=4.0)
    parser.add_argument("--augment-d4", action="store_true", help="启用 D4 八对称空间增强（将房间几何多样性放大 8 倍）。")
    parser.add_argument("--eval-temp", type=float, default=0.0)
    parser.add_argument("--eval-spawn-temp", type=float, default=0.0)
    parser.add_argument("--eval-build-temp", type=float, default=0.0)
    parser.add_argument("--eval-body-temp", type=float, default=0.0)
    parser.add_argument("--eval-build-xy-temp", type=float, default=0.0)
    parser.add_argument("--stateful", action="store_true", help="启用整局跨窗传递 GRU 隐藏态的 Stateful TBPTT 训练模式。")
    parser.add_argument("--burn-in", type=int, default=0, help="非 stateful 随机窗模式下，主窗前无梯度 GRU 预热帧数（让隐藏态对齐连续在线稳态分布）。")
    parser.add_argument("--no-amp", action="store_true", help="禁用 MPS 下默认的 bfloat16 自动混合精度。")
    parser.add_argument("--freeze-trunk", action="store_true", help="冻结空间/实体主干与双层 GRU，仅训练动作头（单图过拟合防跨头干扰、提速）。")
    parser.add_argument("--prefetch", type=int, default=2, help="后台线程预取批次数（0 表示关闭）。")
    parser.add_argument("--sweep-temps", action="store_true", help="训练结束后在 val 上扫描最优采样温度。")
    args = parser.parse_args()

    _set_seed(args.seed)
    root = repo_root()
    device = _select_device(args.device)
    run_dir = root / args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    best_out = root / args.best_out
    try:
        validate_overfit_best_out(best_out, root, args.only_seed)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    use_amp = (device.type == "mps") and (not args.no_amp)
    print(f"Device: {device} (mps_available={torch.backends.mps.is_available()}, amp_bf16={use_amp})", file=sys.stderr)
    t_load = time.perf_counter()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    if not list(data_dir.glob("seed_*.npz")):
        data_dir = packed_traces_dir()
    shards = load_shards_from_dir(data_dir, max_seed_exclusive=500)
    if not shards:
        raise SystemExit(f"未在 {root / args.data_dir} 找到训练分片，请先运行 scripts/record_dataset.py")
    if args.only_seed is not None:
        if not (0 < args.only_seed < 500):
            raise SystemExit(f"--only-seed 必须满足 0 < seed < 500，收到 {args.only_seed}")
        shards = [s for s in shards if s.seed == args.only_seed]
        if not shards:
            raise SystemExit(f"打包数据中未找到训练种子 {args.only_seed}")
    val_seeds: list[int] = [] if args.no_val else _load_val_seeds(root / args.baseline)
    if args.rcl2_curriculum:
        apply_rcl2_curriculum(shards, post_ticks=args.rcl2_post_ticks)
        print(f"RCL 1->2 curriculum enabled: median end_tick={sorted(s.end_tick for s in shards)[len(shards)//2]} min={min(s.end_tick for s in shards)} max={max(s.end_tick for s in shards)}", file=sys.stderr)

    stream_batcher: StatefulStreamBatcher | None = None
    loader: DataLoader[dict[str, torch.Tensor]] | None = None
    burn_in = 0 if args.stateful else max(0, int(args.burn_in))
    if args.stateful and args.burn_in > 0:
        raise SystemExit("--stateful 跨窗隐状态传递与 --burn-in 随机窗预热二选一，不可同时开启")
    if args.stateful:
        stream_batcher = StatefulStreamBatcher(
            shards, batch_size=args.batch_size, seq_len=args.seq_len,
            augment_d4=args.augment_d4, seed=args.seed,
        )
        steps_per_ep = max(1, args.max_steps_per_epoch if args.max_steps_per_epoch > 0 else 200)
        print(
            f"Loaded {len(shards)} train episodes ({sum(s.num_ticks for s in shards)} ticks) "
            f"in STATEFUL stream mode (B={args.batch_size}, T={args.seq_len}, d4={args.augment_d4}) "
            f"in {time.perf_counter() - t_load:.2f}s",
            file=sys.stderr,
        )
    else:
        dataset = SequenceChunkDataset(
            shards,
            seq_len=args.seq_len,
            stride=args.stride,
            oversample_build=args.oversample_build,
            oversample_spawn=args.oversample_spawn,
            oversample_remove=args.oversample_remove,
            oversample_start=args.oversample_start,
            augment_d4=args.augment_d4,
            phase_balanced=args.phase_balanced,
            rcl1_ratio=args.rcl1_ratio,
            build_ratio=args.build_ratio,
            burn_in=burn_in,
        )
        print(
            f"Loaded {len(shards)} train episodes ({sum(s.num_ticks for s in shards)} ticks) "
            f"-> {len(dataset.base_windows)} base windows, {len(dataset)} sampled windows "
            f"(events={dataset.event_stats}) in {time.perf_counter() - t_load:.2f}s",
            file=sys.stderr,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,  # 全部压缩分片已在内存，零多进程 IPC 开销
            drop_last=True,
        )
        steps_per_ep = min(len(loader), args.max_steps_per_epoch) if args.max_steps_per_epoch > 0 else len(loader)

    model = ScreepsZeroNet()
    if args.resume:
        ckpt = torch.load(root / args.resume, map_location="cpu", weights_only=False)
        raw_sd = ckpt.get("state_dict_fp16") or ckpt.get("state_dict") or ckpt
        sd = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in raw_sd.items()}
        model.load_state_dict(sd, strict=True)
        print(f"Resumed weights from {args.resume}", file=sys.stderr)
    if args.freeze_trunk:
        freeze_trunk_parameters(model)
    model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = count_parameters(model)
    print(f"Model params: {n_params:,} (~{n_params * 2 / 1e6:.2f} MB fp16)", file=sys.stderr)

    weights = BCLossWeights(
        move_target=args.move_target_weight,
        move_active_boost=args.move_active_boost,
        work_op=args.work_op_weight,
        work_active_boost=args.work_active_boost,
        spawn_body=args.spawn_body_weight,
        spawn_op_create_boost=args.spawn_boost,
        spawn_create_balance=args.spawn_create_balance,
        build_pos_balance=args.build_pos_balance,
        build_type_pos_boost=args.build_boost,
        remove_pos_boost=args.remove_boost,
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, steps_per_ep * args.epochs)
    warmup_steps = max(10, int(total_steps * 0.05))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history: list[dict[str, Any]] = []
    best_key = (-1, -1, -1, -1, -1e9, -1e9)
    best_ckpt_path = run_dir / "best_train.pt"
    best_meta: dict[str, Any] = {}
    global_step = 0
    state_room_h: torch.Tensor | None = None
    state_creep_h: torch.Tensor | None = None
    stateful_iter = None
    if args.stateful:
        assert stream_batcher is not None
        raw_stream = iter(stream_batcher)
        stateful_iter = iter(ThreadPrefetchLoader(raw_stream, prefetch=args.prefetch) if args.prefetch > 0 else raw_stream)

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_acc = torch.zeros((len(LOSS_NAMES),), dtype=torch.float64)
        skip_acc = torch.zeros((len(LOSS_NAMES) - 1,), dtype=torch.int64)
        ep_steps = 0

        if args.stateful:
            assert stateful_iter is not None
            ep_iter = (next(stateful_iter) for _ in range(steps_per_ep))
        else:
            assert loader is not None
            ep_iter = ThreadPrefetchLoader(loader, prefetch=args.prefetch) if args.prefetch > 0 else loader
        for batch in ep_iter:
            optimizer.zero_grad(set_to_none=True)
            out = compute_bc_loss(
                model,
                batch,
                weights=weights,
                use_amp=use_amp,
                init_room_h=state_room_h if args.stateful else None,
                init_creep_h=state_creep_h if args.stateful else None,
                reset_mask=batch.get("reset_mask") if args.stateful else None,
                burn_in=burn_in,
            )
            if args.stateful:
                state_room_h = out.last_room_h
                state_creep_h = out.last_creep_h
            out.total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            # 每步仅做 1 次批量 .detach().cpu() 读回，彻底消除逐头同步（先回 CPU 再转 float64，规避 MPS 不支持 Double）。
            loss_acc += out.loss_vec.detach().cpu().to(dtype=torch.float64)
            skip_acc += out.skip_vec.detach().cpu().to(dtype=torch.int64)

            ep_steps += 1
            global_step += 1
            if args.max_steps_per_epoch > 0 and ep_steps >= args.max_steps_per_epoch:
                break

        if not bool(torch.isfinite(loss_acc).all()):
            raise RuntimeError(f"Non-finite BC loss detected at epoch={epoch}: {loss_acc.tolist()}")
        if device.type == "mps":
            torch.mps.synchronize()
        ep_wall = time.perf_counter() - ep_t0
        avg_metrics = {LOSS_NAMES[i]: round(float(loss_acc[i].item()) / max(1, ep_steps), 4) for i in range(len(LOSS_NAMES))}
        skip_totals = {LOSS_NAMES[i]: int(skip_acc[i].item()) for i in range(len(LOSS_NAMES) - 1) if int(skip_acc[i].item()) > 0}
        cur_lr = float(optimizer.param_groups[0]["lr"])
        print(
            f"[ep {epoch:02d}/{args.epochs}] steps={ep_steps} lr={cur_lr:.2e} "
            f"wall={ep_wall:.1f}s ({ep_steps * args.batch_size * args.seq_len / max(0.1, ep_wall):.0f} frames/s) "
            f"loss={avg_metrics.get('total')} mv={avg_metrics.get('move_target')} wk={avg_metrics.get('work_op')} "
            f"sp={avg_metrics.get('spawn_op')} bd={avg_metrics.get('spawn_body')} "
            f"bt={avg_metrics.get('build_type')} bxy={avg_metrics.get('build_xy')} "
            f"skipped={skip_totals}",
            file=sys.stderr,
        )

        rec: dict[str, Any] = {
            "epoch": epoch,
            "steps": ep_steps,
            "lr": cur_lr,
            "trainWallSeconds": round(ep_wall, 2),
            "trainLoss": avg_metrics,
            "skippedLabels": skip_totals,
        }

        ep_ckpt = run_dir / f"epoch_{epoch:02d}.pt"
        save_training_checkpoint(model, str(ep_ckpt), meta={"epoch": epoch, "nParams": n_params})

        if args.no_val:
            best_meta = {
                "epoch": epoch,
                "nParams": n_params,
                "trainEpisodes": len(shards),
                "onlySeed": args.only_seed,
                "stateful": bool(args.stateful),
                "trainLoss": avg_metrics,
                "lossWeights": weights.__dict__,
            }
            save_training_checkpoint(model, str(best_ckpt_path), meta=best_meta)
            export_fp16_checkpoint(model, str(best_out), meta=best_meta)
            history.append(rec)
            (run_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            continue

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev_t0 = time.perf_counter()
            val_rows = evaluate_seeds_parallel(
                str(ep_ckpt),
                val_seeds,
                workers=args.eval_workers,
                device_name="cpu",
                temperature=args.eval_temp,
                spawn_temperature=args.eval_spawn_temp,
                build_temperature=args.eval_build_temp,
                body_temperature=args.eval_body_temp,
                build_xy_temperature=args.eval_build_xy_temp,
                max_ticks=args.eval_max_ticks,
            )
            val_sum = summarize_eval(val_rows)
            ev_wall = round(time.perf_counter() - ev_t0, 1)
            spawn_ens = [r["meanSpawnEnergy"] for r in val_rows if r.get("meanSpawnEnergy") is not None]
            first_ens = [r["firstSpawnEnergy"] for r in val_rows if r.get("firstSpawnEnergy") is not None]
            tot_sc = sum(r["actionCounts"]["spawnCreate"] for r in val_rows)
            tot_sr = sum(r["actionCounts"]["spawnRecycle"] for r in val_rows)
            tot_bd = sum(r["actionCounts"]["buildSite"] for r in val_rows)
            max_rcl = max(int(r.get("maxRcl", 1)) for r in val_rows)
            g1_n = sum(
                1 for r in val_rows
                if int(r.get("maxRcl", 1)) >= 2 and float(r.get("endCumulativeEnergy", 0)) >= args.gate1_min_cume
            )
            val_sum["gate1Rcl2Count"] = g1_n
            compact = [(r["seed"], r["maxRcl"], r.get("tRcl2"), r.get("endCumulativeEnergy"), r.get("creepsEverAdjacentToSource")) for r in val_rows]
            print(
                f"  -> [val @{epoch:02d}] pass={val_sum['steadyPassed']}/{val_sum['count']} gate1={g1_n}/8 "
                f"maxRcl={max_rcl} medT={val_sum['tRcl3Median']} meanEndE={val_sum['meanEndCumEnergy']} "
                f"spC={tot_sc} spRec={tot_sr} bd={tot_bd} compact(s,rcl,t2,cumE,adj)={compact} eval={ev_wall}s",
                file=sys.stderr,
            )
            rec["valSummary"] = val_sum
            rec["valRows"] = val_rows

            key = _val_score_key(val_sum)
            if key >= best_key:
                best_key = key
                best_meta = {
                    "epoch": epoch,
                    "nParams": n_params,
                    "trainEpisodes": len(shards),
                    "stateful": bool(args.stateful),
                    "valSummary": val_sum,
                    "temperature": args.eval_temp,
                    "spawnTemperature": args.eval_spawn_temp,
                    "buildTemperature": args.eval_build_temp,
                    "bodyTemperature": args.eval_body_temp,
                    "buildXyTemperature": args.eval_build_xy_temp,
                    "lossWeights": weights.__dict__,
                }
                save_training_checkpoint(model, str(best_ckpt_path), meta=best_meta)
                size_b = export_fp16_checkpoint(model, str(best_out), meta=best_meta)
                print(f"  *** New best val checkpoint! Saved {best_out} ({size_b / 1e6:.2f} MB fp16)", file=sys.stderr)
            if args.early_stop_gate1 and g1_n >= args.gate1_min_pass:
                print(f"GATE1_PASSED early stop at epoch={epoch}: gate1={g1_n}/8 >= {args.gate1_min_pass}", file=sys.stderr)
                history.append(rec)
                (run_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                break

        history.append(rec)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 可选：基于最优权重在 val 上执行分头温度扫描（固定 body=0.0, build_xy=0.0，严格不碰 test）。
    if args.no_val:
        print(f"Training complete (--no-val). Final checkpoint saved to {best_out}", file=sys.stderr)
        return

    if args.sweep_temps and best_ckpt_path.exists():
        print("Sweeping decoupled temperatures on val (501..508) with body=0.0, build_xy=0.0...", file=sys.stderr)
        cand_temps = [
            (mv_t, sp_t, bd_t, 0.0, 0.0)
            for mv_t in (0.0, 0.2)
            for sp_t in (0.0, 0.35)
            for bd_t in (0.0, 0.35)
        ]
        sweep_results = []
        best_temp_key = best_key
        best_temp_cfg = (
            args.eval_temp, args.eval_spawn_temp, args.eval_build_temp,
            args.eval_body_temp, args.eval_build_xy_temp,
        )
        for t_all, t_sp, t_bd, t_body, t_bxy in cand_temps:
            rows = evaluate_seeds_parallel(
                str(best_ckpt_path),
                val_seeds,
                workers=args.eval_workers,
                device_name="cpu",
                temperature=t_all,
                spawn_temperature=t_sp,
                build_temperature=t_bd,
                body_temperature=t_body,
                build_xy_temperature=t_bxy,
                max_ticks=args.eval_max_ticks,
            )
            sm = summarize_eval(rows)
            sc = sum(r["actionCounts"]["spawnCreate"] for r in rows)
            sr = sum(r["actionCounts"]["spawnRecycle"] for r in rows)
            bd = sum(r["actionCounts"]["buildSite"] for r in rows)
            mr = max(int(r.get("maxRcl", 1)) for r in rows)
            print(
                f"  temp=({t_all},{t_sp},{t_bd},{t_body},{t_bxy}) -> pass={sm['steadyPassed']}/{sm['count']} "
                f"maxRcl={mr} medT={sm['tRcl3Median']} meanEndE={sm['meanEndCumEnergy']} "
                f"spC={sc} spRec={sr} bd={bd}",
                file=sys.stderr,
            )
            sweep_results.append({"temps": [t_all, t_sp, t_bd, t_body, t_bxy], "valSummary": sm, "valRows": rows})
            tk = _val_score_key(sm)
            if tk > best_temp_key:
                best_temp_key = tk
                best_temp_cfg = (t_all, t_sp, t_bd, t_body, t_bxy)

        best_meta["temperature"] = best_temp_cfg[0]
        best_meta["spawnTemperature"] = best_temp_cfg[1]
        best_meta["buildTemperature"] = best_temp_cfg[2]
        best_meta["bodyTemperature"] = best_temp_cfg[3]
        best_meta["buildXyTemperature"] = best_temp_cfg[4]
        best_meta["valTempSweep"] = sweep_results
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        export_fp16_checkpoint(model, str(best_out), meta=best_meta)
        (run_dir / "temp_sweep.json").write_text(json.dumps(sweep_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Selected best val temps: {best_temp_cfg}", file=sys.stderr)

    print(f"Training complete. Best val meta: {json.dumps(best_meta.get('valSummary'), ensure_ascii=False)}", file=sys.stderr)


if __name__ == "__main__":
    main()
