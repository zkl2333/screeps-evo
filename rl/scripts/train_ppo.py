"""M2 免 V8 并行在线 PPO 竞速训练脚本（Apple M4 MPS + SubprocVecEnv）。

严格遵守数据隔离红线：
- 在线采样与可选离线 BC 锚点辅助批：严格 seed < 500
- 验证集 val (501..508)：仅闭环评测与选优，绝不参与梯度更新
- 盲测终考集 test (1001..1016)：本脚本绝不读取或运行
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

from bridge.paths import packed_traces_dir, repo_root
from bridge.vec_env import SubprocVecEnv
from zero.dataset import SequenceChunkDataset, load_shards_from_dir
from zero.learner_bc import (
    BCLossWeights,
    compute_bc_loss,
    export_fp16_checkpoint,
    load_model_from_checkpoint,
)
from zero.model import ScreepsZeroNet, count_parameters
from zero.ppo_actor import HeadTemps, ZeroActorCritic
from zero.ppo_body import PPO_HEAD_NAMES
from zero.ppo_loss import DEFAULT_ENTROPY_WEIGHTS, BcRefChunk, PPOConfig, RolloutBuffer, compute_bc_ref_chunk, evaluate_ppo_chunk
from zero.reward import RewardConfig
from zero.rollout import evaluate_seeds_parallel, summarize_eval
from zero.schema import MAX_TICKS, N_MAX_ENTITIES, POST_RCL3_TICKS


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("当前环境 MPS 不可用。")
    return torch.device(requested)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_seed_pools(baseline_path: Path, use_packed_seeds: bool = True) -> tuple[list[int], list[int]]:
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    train_seeds = {int(s) for s in data["seedPools"]["train"]["seeds"]}
    val_seeds = [int(s) for s in data["seedPools"]["val"]["seeds"]]
    if use_packed_seeds:
        pdir = packed_traces_dir()
        if pdir.exists():
            for fp in pdir.glob("seed_*.npz"):
                try:
                    s = int(fp.stem.split("_")[1])
                    if 0 < s < 500:
                        train_seeds.add(s)
                except (IndexError, ValueError):
                    pass
    train_list = sorted(train_seeds)
    assert train_list and all(0 < s < 500 for s in train_list), "训练种子必须严格满足 0 < seed < 500！"
    assert val_seeds and all(500 <= s < 1000 for s in val_seeds), "验证种子必须严格满足 500 <= seed < 1000！"
    return train_list, val_seeds


def _parse_seed_csv(raw: str, upper_exclusive: int, label: str) -> list[int]:
    text = (raw or "").strip()
    if not text:
        return []
    out: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        try:
            s = int(tok)
        except ValueError as exc:
            raise ValueError(f"{label} 含非法整数 {tok!r}：必须满足 0 < seed < {upper_exclusive}") from exc
        if not (0 < s < upper_exclusive):
            raise ValueError(f"{label} 种子 {s} 越界：必须严格满足 0 < seed < {upper_exclusive}（严禁触碰验证上界/盲测集）")
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def parse_train_seeds(raw: str) -> list[int]:
    """解析 --train-seeds（0 < seed < 500，去重保序）；空串返回 [] 表示沿用默认训练池。"""
    return _parse_seed_csv(raw, 500, "--train-seeds")


def parse_val_seeds(raw: str) -> list[int]:
    """解析 --val-seeds（0 < seed < 1000，去重保序）；空串返回 [] 表示沿用默认验证池。"""
    return _parse_seed_csv(raw, 1000, "--val-seeds")


def validate_ppo_best_out(best_out: Path | str, root: Path, custom_seeds: bool) -> None:
    """启用自定义训练/验证种子时，严禁把 --best-out 写到默认基线 checkpoints/m2_ppo_best.pt。"""
    if not custom_seeds:
        return
    p = Path(best_out)
    resolved = p if p.is_absolute() else root / p
    base_ckpt = (root / "checkpoints" / "m2_ppo_best.pt").resolve()
    if resolved.resolve() == base_ckpt:
        raise ValueError("自定义 --train-seeds/--val-seeds 时严禁覆盖 checkpoints/m2_ppo_best.pt，请用 --best-out 指定 data/runs/... 隔离路径")


def build_policy_and_anchor(
    init_ckpt: str, root: Path, device: torch.device
) -> tuple[ScreepsZeroNet, ScreepsZeroNet | None]:
    """按 --init-ckpt 构造策略与 KL 锚点；传 none/空串时从零随机初始化且 bc_anchor=None。"""
    spec = (init_ckpt or "").strip()
    if spec.lower() in ("none", ""):
        policy = ScreepsZeroNet().to(device)
        policy.eval()
        return policy, None
    ckpt_path = Path(spec)
    if not ckpt_path.is_absolute():
        ckpt_path = root / ckpt_path
    policy, _ = load_model_from_checkpoint(str(ckpt_path), device)
    bc_anchor, _ = load_model_from_checkpoint(str(ckpt_path), device)
    bc_anchor.eval()
    for param in bc_anchor.parameters():
        param.requires_grad_(False)
    return policy, bc_anchor


def _val_score_key(summary: dict[str, Any]) -> tuple[int, int, float, int, float]:
    passed = int(summary["steadyPassed"])
    rcl3 = int(summary.get("reachedRcl3", 0))
    med = float(summary["tRcl3Median"]) if summary["tRcl3Median"] is not None else 1e9
    rcl2 = int(summary.get("reachedRcl2", 0))
    mean_e = float(summary.get("meanEndCumEnergy", 0.0))
    return (passed, rcl3, -med, rcl2, mean_e)


def _format_eval_row(row: dict[str, Any]) -> dict[str, Any]:
    ac = row.get("actionCounts", {})
    return {
        "seed": row["seed"],
        "maxRcl": row["maxRcl"],
        "tRcl2": row.get("tRcl2"),
        "tRcl3": row.get("tRcl3"),
        "passed": bool(row.get("steadyPassed", row.get("passed", False))),
        "cumE": row.get("endCumulativeEnergy", row.get("cumE", 0)),
        "endCreep": row.get("endCreepCount"),
        "spC": ac.get("spawnCreate", 0),
        "rcC": ac.get("spawnRecycle", 0),
        "bdC": ac.get("buildSite", 0),
        "disC": ac.get("dismantle", 0),
    }


def _linear_anneal(start: float, end: float, cur: int, total: int) -> float:
    if total <= 0:
        return end
    frac = max(0.0, min(1.0, float(cur) / float(total)))
    return start + (end - start) * frac


def _collect_rollout(
    ac: ZeroActorCritic,
    vec: SubprocVecEnv,
    obs_np: dict[str, np.ndarray],
    room_h: torch.Tensor,
    creep_h: torch.Tensor,
    reset_mask_np: np.ndarray,
    rollout_len: int,
    temps: HeadTemps,
    reward_cfg: RewardConfig,
    gae_lambda: float,
    device: torch.device,
    amp_bf16: bool = False,
) -> tuple[dict[str, np.ndarray], torch.Tensor, torch.Tensor, dict[str, np.ndarray], torch.Tensor, torch.Tensor, np.ndarray, list[dict[str, Any]]]:
    bsz = vec.num_envs
    buf = RolloutBuffer(rollout_len, bsz)
    buf.init_room_h = room_h.clone()
    buf.init_creep_h = creep_h.clone()
    cur_obs = obs_np
    cur_rh = room_h
    cur_ch = creep_h
    cur_reset = reset_mask_np.copy()
    episodes: list[dict[str, Any]] = []

    for t in range(rollout_len):
        rm_t = torch.from_numpy(cur_reset).to(device=device)
        act_np, rec_np, vals, next_rh, next_ch = ac.act_batch(cur_obs, cur_rh, cur_ch, rm_t, temps, device, amp_bf16=amp_bf16)
        batch_acts = [{k: v[b] for k, v in act_np.items()} for b in range(bsz)]
        next_obs, rew, term, trunc, infos, term_obs_list = vec.step(batch_acts)

        # 对 TRUNCATED_HORIZON 环境用真实终止观测 S_{t+1} 计算无偏 bootstrap V(S_term)。
        trunc_v = np.zeros((bsz,), dtype=np.float32)
        if bool(trunc.any()):
            t_idxs = np.nonzero(trunc)[0]
            t_batch = {k: np.stack([term_obs_list[i][k] for i in t_idxs], axis=0) for k in term_obs_list[t_idxs[0]]}
            tv_sub = ac.value_only(
                t_batch,
                next_rh[t_idxs],
                next_ch[t_idxs],
                torch.zeros((len(t_idxs),), dtype=torch.bool, device=device),
                device,
            )
            trunc_v[t_idxs] = tv_sub

        for info in infos:
            ep = info.get("episode")
            if ep is not None:
                episodes.append(ep)

        buf.add(t, cur_obs, act_np, rec_np, cur_reset, rew, vals, term, trunc, trunc_v)
        cur_obs = next_obs
        cur_rh = next_rh
        cur_ch = next_ch
        cur_reset = (term | trunc).astype(bool)

    last_v = ac.value_only(cur_obs, cur_rh, cur_ch, torch.from_numpy(cur_reset).to(device=device), device)
    data = buf.finalize(last_v, gamma=reward_cfg.gamma, gae_lambda=gae_lambda)
    return data, buf.init_room_h, buf.init_creep_h, cur_obs, cur_rh, cur_ch, cur_reset, episodes


def _to_dev_batch(arr: Any, device: torch.device) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.to(device=device)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device)


def _run_ppo_update(
    ac: ZeroActorCritic,
    opt: torch.optim.Optimizer,
    data: dict[str, np.ndarray],
    init_rh: torch.Tensor,
    init_ch: torch.Tensor,
    temps: HeadTemps,
    cfg: PPOConfig,
    device: torch.device,
    bc_anchor: ScreepsZeroNet | None = None,
    actor_enabled: bool = True,
    adv_norm: bool = True,
    entropy_weights: dict[str, float] | None = None,
    use_bc_cache: bool = True,
) -> dict[str, float]:
    bsz, t_len = data["advantages"].shape
    adv_all = data["advantages"].astype(np.float32)
    adv_std_raw = float(adv_all.std())
    if actor_enabled and adv_norm:
        from zero.ppo_buffer import normalize_advantages
        adv_all = normalize_advantages(adv_all, float(getattr(cfg, "adv_std_floor", 0.2)))

    body_tok = data.get("sp_body_tok")
    act_body = data.get("act_body_seq")
    body_healthy = 0.0
    if body_tok is not None and act_body is not None and bool(np.any(act_body)):
        from zero.schema import BODY_PART_TO_IDX
        bt_np = np.asarray(body_tok)
        row_active = np.asarray(act_body, dtype=bool)
        wk_c = (bt_np == (BODY_PART_TO_IDX["work"] + 1)) & row_active[..., None]
        ca_c = (bt_np == (BODY_PART_TO_IDX["carry"] + 1)) & row_active[..., None]
        mv_c = (bt_np == (BODY_PART_TO_IDX["move"] + 1)) & row_active[..., None]
        healthy_rows = wk_c.any(axis=-1) & ca_c.any(axis=-1) & mv_c.any(axis=-1)
        body_healthy = float(healthy_rows.sum() / max(1, int(row_active.sum())))

    data_dev = {k: _to_dev_batch(v, device) for k, v in data.items() if k != "advantages"}
    adv_t = torch.from_numpy(np.ascontiguousarray(adv_all, dtype=np.float32)).to(device=device)
    use_bc = actor_enabled and cfg.kl_bc_coef > 0.0 and bc_anchor is not None

    bc_refs: list[BcRefChunk] | None = None
    if use_bc and use_bc_cache and bc_anchor is not None:
        bc_refs = []
        bc_rh = bc_anchor.init_room_hidden(bsz, device)
        bc_ch = bc_anchor.init_creep_hidden(bsz, N_MAX_ENTITIES, device)
        for c0 in range(0, t_len, cfg.chunk_len):
            c1 = min(t_len, c0 + cfg.chunk_len)
            ref_chunk = {k: v[:, c0:c1] for k, v in data_dev.items()}
            ref = compute_bc_ref_chunk(
                bc_anchor, ref_chunk, bc_rh, bc_ch, temps, ac.part_costs,
                device=device, amp_bf16=cfg.amp_bf16,
            )
            bc_refs.append(ref)
            bc_rh, bc_ch = ref.last_room_h, ref.last_creep_h

    pg_l, vf_l, ent_l, kl_l, akl_l, cf_l = [], [], [], [], [], []
    n_heads = len(PPO_HEAD_NAMES)
    hent_sum = np.zeros(n_heads, dtype=np.float64)
    hent_cnt = np.zeros(n_heads, dtype=np.float64)
    max_err_v = 0.0
    epochs = cfg.update_epochs if actor_enabled else max(2, cfg.update_epochs)
    stop_early = False
    for ep in range(epochs):
        cur_rh = init_rh.detach().to(device=device)
        cur_ch = init_ch.detach().to(device=device)
        bc_rh = bc_anchor.init_room_hidden(bsz, device) if (use_bc and bc_refs is None and bc_anchor is not None) else None
        bc_ch = bc_anchor.init_creep_hidden(bsz, N_MAX_ENTITIES, device) if (use_bc and bc_refs is None and bc_anchor is not None) else None

        for ci, c0 in enumerate(range(0, t_len, cfg.chunk_len)):
            c1 = min(t_len, c0 + cfg.chunk_len)
            chunk = {k: v[:, c0:c1] for k, v in data_dev.items()}
            stats = evaluate_ppo_chunk(
                ac, chunk, cur_rh, cur_ch, temps, cfg,
                bc_anchor=bc_anchor if (use_bc and bc_refs is None) else None,
                bc_init_room_h=bc_rh, bc_init_creep_h=bc_ch,
                adv_override=adv_t[:, c0:c1], actor_enabled=actor_enabled,
                entropy_weights=entropy_weights,
                bc_ref=(bc_refs[ci] if bc_refs is not None else None),
            )
            opt.zero_grad(set_to_none=True)
            stats.total_loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad_norm)
            opt.step()

            cur_rh = stats.last_room_h
            cur_ch = stats.last_creep_h
            if bc_refs is None and stats.bc_last_room_h is not None:
                bc_rh = stats.bc_last_room_h
                bc_ch = stats.bc_last_creep_h

            parts = [torch.stack([stats.pg_loss, stats.vf_loss, stats.entropy, stats.kl_bc, stats.approx_kl, stats.clip_frac, stats.max_ratio_err])]
            if stats.head_ents is not None and stats.head_ent_active is not None:
                parts.extend([stats.head_ents, stats.head_ent_active.to(dtype=torch.float32)])
            vec = torch.cat(parts).detach().cpu().numpy()
            pg_l.append(float(vec[0]))
            vf_l.append(float(vec[1]))
            ent_l.append(float(vec[2]))
            kl_l.append(float(vec[3]))
            akl_v = float(vec[4])
            akl_l.append(akl_v)
            cf_l.append(float(vec[5]))
            max_err_v = max(max_err_v, float(vec[6]))
            if len(vec) >= 7 + 2 * n_heads:
                hent_sum += vec[7:7 + n_heads] * vec[7 + n_heads:7 + 2 * n_heads]
                hent_cnt += vec[7 + n_heads:7 + 2 * n_heads]
            if actor_enabled and cfg.target_kl > 0.0 and ep > 0 and akl_v > 1.5 * cfg.target_kl:
                stop_early = True
                break
        if stop_early:
            break

    out_stats = {
        "pg": float(np.mean(pg_l)) if pg_l else 0.0,
        "vf": float(np.mean(vf_l)) if vf_l else 0.0,
        "ent": float(np.mean(ent_l)) if ent_l else 0.0,
        "kl_bc": float(np.mean(kl_l)) if kl_l else 0.0,
        "akl": float(np.mean(akl_l)) if akl_l else 0.0,
        "clip": float(np.mean(cf_l)) if cf_l else 0.0,
        "max_err": float(max_err_v),
        "adv_std": adv_std_raw,
        "val_mean": float(data["old_values"].mean()),
        "bodyHealthy": body_healthy,
    }
    if actor_enabled:
        for i, name in enumerate(PPO_HEAD_NAMES):
            out_stats[f"ent_{name}"] = float(hent_sum[i] / hent_cnt[i]) if hent_cnt[i] > 0.0 else 0.0
    return out_stats


def _eval_and_save(
    ac: ZeroActorCritic,
    val_seeds: list[int],
    best_out: Path,
    tmp_ckpt: Path,
    eval_workers: int,
    eval_temps: tuple[float, float, float, float, float],
    best_key: tuple[int, int, float, int, float],
    meta: dict[str, Any],
    eval_max_ticks: int = MAX_TICKS,
) -> tuple[dict[str, Any], tuple[int, int, float, int, float], bool]:
    t0 = time.perf_counter()
    export_fp16_checkpoint(ac.policy, str(tmp_ckpt), meta=meta)
    rows = evaluate_seeds_parallel(
        str(tmp_ckpt), val_seeds, workers=eval_workers, device_name="cpu",
        temperature=eval_temps[0], spawn_temperature=eval_temps[1],
        build_temperature=eval_temps[2], body_temperature=eval_temps[3],
        build_xy_temperature=eval_temps[4],
        max_ticks=eval_max_ticks, post_rcl3_ticks=POST_RCL3_TICKS,
    )
    summary = summarize_eval(rows)
    summary["wallSeconds"] = round(time.perf_counter() - t0, 2)
    summary["rows"] = [_format_eval_row(r) for r in rows]
    key = _val_score_key(summary)
    improved = key > best_key
    if improved:
        export_fp16_checkpoint(ac.policy, str(best_out), meta={**meta, "valSummary": summary})
        best_key = key
    return summary, best_key, improved


def parse_ent_weight_overrides(raw: str) -> dict[str, float]:
    """解析分头熵权重覆盖（JSON dict 或 k=v,k=v），合并到 DEFAULT_ENTROPY_WEIGHTS 上。"""
    text = (raw or "").strip()
    if not text:
        return dict(DEFAULT_ENTROPY_WEIGHTS)
    out: dict[str, float] = {}
    if text.startswith("{"):
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError("--ent-weight-overrides JSON 必须是对象")
        for k, v in obj.items():
            out[str(k)] = float(v)
    else:
        for part in text.split(","):
            tok = part.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"--ent-weight-overrides 片段 {tok!r} 缺少 '='")
            k, v = tok.split("=", 1)
            out[k.strip()] = float(v)
    unknown = sorted(set(out) - set(PPO_HEAD_NAMES))
    if unknown:
        raise ValueError(f"--ent-weight-overrides 含未知动作头 {unknown}，合法头为 {list(PPO_HEAD_NAMES)}")
    for k, v in out.items():
        if not np.isfinite(v) or v < 0.0:
            raise ValueError(f"--ent-weight-overrides[{k}]={v} 必须是非负有限数")
    return {**DEFAULT_ENTROPY_WEIGHTS, **out}


def build_head_temps(rollout_temps: str | list[float] | tuple[float, ...], body_temp: float | None = None) -> HeadTemps:
    """按 --rollout-temps 构造 HeadTemps；--body-temp 仅覆盖 body 头，不连带 spawn_dir / spawn_ptr。"""
    rt = [float(x) for x in rollout_temps.split(",")] if isinstance(rollout_temps, str) else [float(x) for x in rollout_temps]
    assert len(rt) == 5, "--rollout-temps 需要 5 个逗号分隔浮点数：mv/wk/pt,spawn,build,body,bxy"
    body_t = float(body_temp) if body_temp is not None else rt[3]
    return HeadTemps(
        move=rt[0], work=rt[0], creep_ptr=rt[0], spawn_op=rt[1], spawn_dir=rt[3],
        body=body_t, spawn_ptr=rt[3], tower=rt[1], link=rt[1],
        build_type=rt[2], build_xy=rt[4], remove=rt[2],
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M2 免 V8 并行在线 PPO 竞速训练器。")
    p.add_argument("--init-ckpt", default="checkpoints/m1_bc_best.pt")
    p.add_argument("--resume", default="", help="恢复 full latest_ppo.pt 状态。")
    p.add_argument("--baseline", default="data/benchmarks/rcl3_teacher_baseline.json")
    p.add_argument("--run-dir", default="data/runs/m2_ppo")
    p.add_argument("--best-out", default="checkpoints/m2_ppo_best.pt")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout-len", type=int, default=64)
    p.add_argument("--chunk-len", type=int, default=32)
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--critic-warmup-iters", type=int, default=12)
    p.add_argument("--total-iters", type=int, default=120)
    p.add_argument("--actor-lr", type=float, default=5e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-start", type=float, default=0.01)
    p.add_argument("--ent-end", type=float, default=0.002)
    p.add_argument("--kl-bc-start", type=float, default=0.08)
    p.add_argument("--kl-bc-end", type=float, default=0.01)
    p.add_argument("--kl-anneal-iters", type=int, default=100)
    p.add_argument("--target-kl", type=float, default=0.05)
    p.add_argument("--bc-aux-coef", type=float, default=0.0)
    p.add_argument("--bc-aux-every", type=int, default=2)
    p.add_argument("--stagnation-ticks", type=int, default=0, help="无进展早停 tick 阈值；0 表示关闭（短局默认关闭）。")
    p.add_argument("--stagnation-penalty", type=float, default=-8.0, help="仅当 --stagnation-ticks > 0 时生效的停滞终局惩罚。")
    p.add_argument("--train-max-ticks", type=int, default=MAX_TICKS)
    p.add_argument("--eval-max-ticks", type=int, default=MAX_TICKS)
    p.add_argument("--train-seeds", default="", help="逗号分隔训练种子（0 < s < 500），留空用默认池。")
    p.add_argument("--val-seeds", default="", help="逗号分隔验证种子（0 < s < 1000），留空用默认池。")
    p.add_argument("--shaping-scale", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--eval-temps", default="0.0,0.0,0.0,0.0,0.0", help="all,spawn,build,body,bxy")
    p.add_argument("--rollout-temps", default="0.8,0.6,0.7,0.25,0.6", help="mv/wk/pt,spawn,build,body,bxy")
    p.add_argument("--body-temp", type=float, default=None, help="显式覆盖 body_seq 采样温度（rollout 与 TBPTT 共享，不影响 spawn_dir/spawn_ptr）。")
    p.add_argument("--amp-bf16", dest="amp_bf16", action="store_true", default=False, help="PPO 更新前向开启 bf16 autocast（log_prob/KL/PG/V 损失仍保持 fp32）。")
    p.add_argument("--no-amp-bf16", dest="amp_bf16", action="store_false", help="关闭 PPO 更新的 bf16 autocast（默认）。")
    p.add_argument("--amp-bf16-sample", action="store_true", default=False, help="采样 act_batch 开启 bf16 autocast（默认关闭以保持 old_lp 精度）。")
    p.add_argument("--ent-weight-overrides", default="", help="分头归一化熵权重覆盖，如 build_xy=0.0,body_seq=0.1 或 JSON。")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bench-seconds", type=float, default=0.0)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    _set_seed(args.seed)
    root = repo_root()
    device = _select_device(args.device)
    run_dir = root / args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    best_out = root / args.best_out
    try:
        custom_train = parse_train_seeds(args.train_seeds)
        custom_val = parse_val_seeds(args.val_seeds)
        validate_ppo_best_out(args.best_out, root, custom_seeds=bool(custom_train or custom_val))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    default_train, default_val = _load_seed_pools(root / args.baseline, use_packed_seeds=True)
    train_seeds = custom_train or default_train
    val_seeds = custom_val or default_val

    temps = build_head_temps(args.rollout_temps, args.body_temp)
    try:
        ent_weights = parse_ent_weight_overrides(args.ent_weight_overrides)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc)) from exc
    eval_temps = tuple(float(x) for x in args.eval_temps.split(","))
    assert len(eval_temps) == 5

    policy, bc_anchor = build_policy_and_anchor(args.init_ckpt, root, device)

    ac = ZeroActorCritic(policy=policy).to(device)
    ac.disable_dropout()
    ac.eval()
    start_iter = 1
    best_key: tuple[int, int, float, int, float] = (-1, -1, -1e9, -1, -1e9)
    if args.resume and (root / args.resume).exists():
        ck = torch.load(root / args.resume, map_location="cpu", weights_only=False)
        ac.load_state_dict(ck["ac_state"])
        start_iter = int(ck.get("iter", 0)) + 1
        raw_bk = ck.get("best_key", best_key)
        if isinstance(raw_bk, (list, tuple)) and len(raw_bk) == 5:
            best_key = (int(raw_bk[0]), int(raw_bk[1]), float(raw_bk[2]), int(raw_bk[3]), float(raw_bk[4]))
        else:
            print(f"Ignoring legacy best_key of unexpected shape: {raw_bk!r}", file=sys.stderr)
        print(f"Resumed from {args.resume} at iter {start_iter}", file=sys.stderr)

    print(
        f"PPO device={device} params={count_parameters(ac)} envs={args.num_envs} "
        f"rollout={args.rollout_len} chunk={args.chunk_len} train_seeds={len(train_seeds)} "
        f"(max={max(train_seeds)}) val_seeds={val_seeds}",
        file=sys.stderr,
    )

    bc_ds: SequenceChunkDataset | None = None
    bc_weights = BCLossWeights()
    if bc_anchor is not None and args.bc_aux_coef > 0.0 and args.bench_seconds <= 0.0:
        shards = load_shards_from_dir(packed_traces_dir(), max_seed_exclusive=500)
        if shards:
            bc_ds = SequenceChunkDataset(shards, seq_len=args.chunk_len, stride=args.chunk_len, oversample_build=2, oversample_spawn=2, oversample_remove=2)
            print(f"Loaded BC anchor aux dataset: {len(shards)} shards, {len(bc_ds)} windows (seed < 500)", file=sys.stderr)

    reward_cfg = RewardConfig(
        stagnation_ticks=args.stagnation_ticks,
        stagnation_penalty=args.stagnation_penalty,
        shaping_scale=args.shaping_scale,
    )
    actor_opt = torch.optim.AdamW(
        [
            {"params": list(ac.policy.parameters()), "lr": args.actor_lr, "weight_decay": 1e-5},
            {"params": list(ac.value_head.parameters()), "lr": args.critic_lr, "weight_decay": 1e-4},
        ]
    )
    critic_opt = torch.optim.AdamW(ac.value_head.parameters(), lr=args.critic_lr, weight_decay=1e-4)

    metrics_fp = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
    try:
        with SubprocVecEnv(train_seeds, num_envs=args.num_envs, max_ticks=args.train_max_ticks, reward_cfg=reward_cfg, rng_seed=args.seed) as vec:
            obs_np = vec.reset()
            rh, ch = ac.init_hidden(args.num_envs, N_MAX_ENTITIES, device)
            reset_mask = np.ones((args.num_envs,), dtype=bool)

            if args.bench_seconds > 0.0:
                t_start = time.perf_counter()
                tot_s = tot_u = 0.0
                tot_steps = 0
                iters = 0
                while time.perf_counter() - t_start < args.bench_seconds:
                    ts0 = time.perf_counter()
                    data, irh, ich, obs_np, rh, ch, reset_mask, _ = _collect_rollout(
                        ac, vec, obs_np, rh, ch, reset_mask, args.rollout_len, temps, reward_cfg, 0.95, device,
                        amp_bf16=args.amp_bf16_sample,
                    )
                    ts1 = time.perf_counter()
                    cfg = PPOConfig(
                        chunk_len=args.chunk_len, update_epochs=args.update_epochs,
                        kl_bc_coef=0.0 if bc_anchor is None else args.kl_bc_start,
                        amp_bf16=args.amp_bf16,
                    )
                    _run_ppo_update(ac, actor_opt, data, irh, ich, temps, cfg, device, bc_anchor=bc_anchor, actor_enabled=True)
                    ts2 = time.perf_counter()
                    tot_s += ts1 - ts0
                    tot_u += ts2 - ts1
                    tot_steps += args.num_envs * args.rollout_len
                    iters += 1
                wall = max(1e-6, tot_s + tot_u)
                out = {
                    "numEnvs": args.num_envs, "rolloutLen": args.rollout_len, "chunkLen": args.chunk_len,
                    "iters": iters, "envSteps": tot_steps, "envStepsPerSec": round(tot_steps / wall, 1),
                    "sampleSec": round(tot_s, 2), "updateSec": round(tot_u, 2),
                    "samplePct": round(100.0 * tot_s / wall, 1), "updatePct": round(100.0 * tot_u / wall, 1),
                }
                print(json.dumps(out, indent=2, ensure_ascii=False))
                return

            env_steps_total = 0
            recent_eps: list[dict[str, Any]] = []
            for it in range(start_iter, args.total_iters + 1):
                is_warmup = it <= args.critic_warmup_iters
                kl_c = 0.0 if bc_anchor is None else _linear_anneal(args.kl_bc_start, args.kl_bc_end, max(0, it - args.critic_warmup_iters), args.kl_anneal_iters)
                ent_c = _linear_anneal(args.ent_start, args.ent_end, max(0, it - args.critic_warmup_iters), args.kl_anneal_iters)
                cfg = PPOConfig(
                    clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=ent_c,
                    kl_bc_coef=kl_c, chunk_len=args.chunk_len, update_epochs=args.update_epochs,
                    gamma=reward_cfg.gamma, target_kl=args.target_kl, amp_bf16=args.amp_bf16,
                )

                t0 = time.perf_counter()
                data, irh, ich, obs_np, rh, ch, reset_mask, eps = _collect_rollout(
                    ac, vec, obs_np, rh, ch, reset_mask, args.rollout_len, temps, reward_cfg, cfg.gae_lambda, device,
                    amp_bf16=args.amp_bf16_sample,
                )
                t1 = time.perf_counter()
                for param in ac.policy.parameters():
                    param.requires_grad_(not is_warmup)
                stats = _run_ppo_update(
                    ac, critic_opt if is_warmup else actor_opt, data, irh, ich, temps, cfg, device,
                    bc_anchor=None if is_warmup else bc_anchor, actor_enabled=not is_warmup,
                    entropy_weights=ent_weights,
                )
                bc_aux_loss = 0.0
                if not is_warmup and bc_ds is not None and args.bc_aux_coef > 0.0 and (it % args.bc_aux_every == 0):
                    idxs = np.random.randint(0, len(bc_ds), size=min(4, len(bc_ds)))
                    items = [bc_ds[int(j)] for j in idxs]
                    bb = {k: torch.stack([it_[k] for it_ in items], dim=0) for k in items[0]}
                    out_bc = compute_bc_loss(ac.policy, bb, weights=bc_weights, use_amp=False)
                    actor_opt.zero_grad(set_to_none=True)
                    (args.bc_aux_coef * out_bc.total).backward()
                    torch.nn.utils.clip_grad_norm_(ac.policy.parameters(), cfg.max_grad_norm)
                    actor_opt.step()
                    bc_aux_loss = float(out_bc.total.detach().cpu().item())
                t2 = time.perf_counter()

                env_steps_total += args.num_envs * args.rollout_len
                recent_eps.extend(eps)
                ep_log = {}
                if recent_eps:
                    window = recent_eps[-16:]
                    rcl2_ticks = [float(e["tRcl2"]) for e in window if e.get("tRcl2") is not None]
                    ep_log = {
                        "nEp": len(eps),
                        "maxRcl": max(e["maxRcl"] for e in window),
                        "nRcl2": sum(1 for e in window if int(e["maxRcl"]) >= 2),
                        "meanTRcl2": round(float(np.mean(rcl2_ticks)), 1) if rcl2_ticks else None,
                        "meanCumE": round(float(np.mean([e["endCumEnergy"] for e in window])), 1),
                        "nPass": sum(1 for e in window if e["steadyPassed"]),
                        "meanSp": round(float(np.mean([e["spawnCreates"] for e in window])), 1),
                        "meanBd": round(float(np.mean([e["buildSites"] for e in window])), 1),
                        "meanRc": round(float(np.mean([e["recycles"] for e in window])), 1),
                        "meanRet": round(float(np.mean([e["epReturn"] for e in window])), 2),
                    }
                fps = (args.num_envs * args.rollout_len) / max(1e-6, t2 - t0)
                rec: dict[str, Any] = {
                    "iter": it, "phase": "warmup" if is_warmup else "ppo", "steps": env_steps_total,
                    "fps": round(fps, 1), "sampleS": round(t1 - t0, 2), "updateS": round(t2 - t1, 2),
                    "klCoef": round(kl_c, 4), "entCoef": round(ent_c, 4), "bcAux": round(bc_aux_loss, 4),
                    **{k: round(v, 5) for k, v in stats.items()}, **ep_log,
                }
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                metrics_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                metrics_fp.flush()

                if it % args.eval_every == 0 or it == args.total_iters:
                    meta = {
                        "iter": it, "envSteps": env_steps_total,
                        "temperature": eval_temps[0], "spawnTemperature": eval_temps[1],
                        "buildTemperature": eval_temps[2], "bodyTemperature": eval_temps[3],
                        "buildXyTemperature": eval_temps[4],
                    }
                    summary, best_key, improved = _eval_and_save(
                        ac, val_seeds, best_out, run_dir / "_eval_tmp.pt",
                        args.eval_workers, eval_temps, best_key, meta,
                        eval_max_ticks=args.eval_max_ticks,
                    )
                    torch.save({"ac_state": ac.state_dict(), "iter": it, "best_key": list(best_key)}, run_dir / "latest_ppo.pt")
                    ev = {"type": "val_eval", "iter": it, "improved": improved, **summary}
                    print(json.dumps(ev, ensure_ascii=False), flush=True)
                    metrics_fp.write(json.dumps(ev, ensure_ascii=False) + "\n")
                    metrics_fp.flush()
    finally:
        metrics_fp.close()


if __name__ == "__main__":
    main()
