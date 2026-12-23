"""PPO 三个结构黑洞修复的先败后通行为不变量测试（只断言数学/行为不变量，不写死常量值）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from bridge.vec_env import pack_obs_and_masks
from zero.mask import compute_action_masks
from zero.obs import encode_observation
from zero.ppo_actor import HeadTemps, ZeroActorCritic
from zero.ppo_body import eval_body_seq, masked_cat_eval
from zero.ppo_loss import PPOConfig, RolloutBuffer, evaluate_ppo_chunk
from zero.reward import EpisodePhase, RewardConfig, RewardTracker
from zero.schema import BODYPART_COST, N_MAX_ENTITIES, ROOM_SIZE


def _terrain() -> str:
    return "0" * (ROOM_SIZE * ROOM_SIZE)


def _make_creep(cid: str, x: int, y: int, energy: int = 0) -> dict[str, Any]:
    parts = ("work", "carry", "move", "move")
    return {
        "id": cid, "user": "u1", "x": x, "y": y, "hits": 400, "hitsMax": 400,
        "energy": energy, "storeCapacity": 50, "ttl": 1400, "fatigue": 0, "spawning": False,
        "body": [{"type": p, "hits": 100} for p in parts],
    }


def _snapshot(tick: int = 10, creeps: list[dict[str, Any]] | None = None, energy_avail: int = 300) -> dict[str, Any]:
    return {
        "tick": tick, "room": "E1S1", "userId": "u1",
        "energyAvailable": energy_avail, "energyCapacityAvailable": 300,
        "controller": {"id": "ctrl1", "x": 20, "y": 20, "user": "u1", "level": 1, "progress": 0, "progressTotal": 200},
        "sources": [{"id": "src1", "x": 10, "y": 10, "energy": 3000, "energyCapacity": 3000}],
        "minerals": [],
        "structures": [{"id": "sp1", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": energy_avail, "energyCapacity": 300}],
        "constructionSites": [],
        "creeps": creeps if creeps is not None else [_make_creep("c1", 12, 10, 50)],
        "resources": [], "tombstones": [], "ruins": [],
    }


def _obs_batch(bsz: int = 2, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    packed = []
    for b in range(bsz):
        snap = _snapshot(tick=10 + b, creeps=[_make_creep(f"c{b}", 12, 10, 50)])
        obs = encode_observation(snap, _terrain())
        masks = compute_action_masks(snap, _terrain(), obs)
        packed.append(pack_obs_and_masks(snap, obs, masks, {f"c{b}": int(rng.integers(0, 5))}))
    return {k: np.stack([p[k] for p in packed], axis=0) for k in packed[0]}


def test_normalized_entropy_dimensionless_scale():
    """不变量 1：不同候选规模的均匀分布归一化熵严格相等且接近 1，非均匀熵落在 [0,1]，候选 <= 1 严格为 0。"""
    torch.manual_seed(0)
    n_large, n_small = 2500, 2
    a_large = torch.zeros((3,), dtype=torch.long)
    valid = torch.ones(3, dtype=torch.bool)

    logits_large = torch.zeros((3, n_large))
    mask_large = torch.ones((3, n_large), dtype=torch.bool)
    _, ent_large, _, _ = masked_cat_eval(logits_large, mask_large, a_large, valid, temp=1.0)

    logits_small = torch.zeros((3, n_small))
    mask_small = torch.ones((3, n_small), dtype=torch.bool)
    _, ent_small, _, _ = masked_cat_eval(logits_small, mask_small, a_large, valid, temp=1.0)

    assert torch.allclose(ent_large, ent_small, atol=1e-5)
    assert torch.allclose(ent_large, torch.ones_like(ent_large), atol=1e-5)
    assert torch.all((ent_large >= 0.0) & (ent_large <= 1.0 + 1e-5))

    # 非均匀分布熵严格小于 1 且大于 0
    peaked = torch.zeros((3, n_large))
    peaked[:, 0] = 5.0
    _, ent_peaked, _, _ = masked_cat_eval(peaked, mask_large, a_large, valid, temp=1.0)
    assert torch.all(ent_peaked >= 0.0) and torch.all(ent_peaked < ent_large)

    # 单候选 / 全零掩码熵严格为 0
    one_mask = torch.zeros((3, n_large), dtype=torch.bool)
    one_mask[:, 3] = True
    _, ent_one, act_one, _ = masked_cat_eval(logits_large, one_mask, a_large, valid, temp=1.0)
    assert not bool(act_one.any()) and torch.all(ent_one == 0.0)

    zero_mask = torch.zeros((3, n_large), dtype=torch.bool)
    _, ent_zero, _, _ = masked_cat_eval(logits_large, zero_mask, a_large, valid, temp=1.0)
    assert torch.all(ent_zero == 0.0)

    # body_seq 逐有效步平均熵也落在同一无量纲 [0, 1] 尺度
    policy = ZeroActorCritic().policy
    hs = torch.randn(4, policy.heads.body_decoder.init_proj[0].in_features)
    b_tok = torch.zeros((4, 51), dtype=torch.long)
    b_tok[:, 0] = 2  # work
    b_tok[:, 1] = 3  # carry
    b_tok[:, 2] = 0  # STOP
    b_len = torch.tensor([3, 3, 1, 2])
    en = torch.tensor([300, 250, 100, 300])
    vrows = torch.ones(4, dtype=torch.bool)
    costs = torch.tensor([0] + [BODYPART_COST[p] for p in ("move", "work", "carry", "attack", "ranged_attack", "heal", "claim", "tough")], dtype=torch.long)
    _, body_ent, _, _ = eval_body_seq(policy, hs, b_tok, b_len, en, vrows, costs, temp=1.0)
    assert torch.all(body_ent >= 0.0) and torch.all(body_ent <= 1.0 + 1e-5)


def test_build_xy_entropy_arbitrage_blocked_but_pg_kept():
    """不变量 2：激活均匀 build_xy 不会拉高总 entropy（熵增 <= 0），但 build_xy 的 PG 梯度仍非零回传。"""
    torch.manual_seed(11)
    device = torch.device("cpu")
    ac = ZeroActorCritic().to(device)
    ac.disable_dropout()
    ac.eval()

    # 令 build_xy 卷积输出近均匀 logits，放大 2,500 格熵套利诱惑
    xy_layers = [m for m in ac.policy.heads.build_head.modules() if isinstance(m, torch.nn.Conv2d)]
    last_xy_conv = xy_layers[-1]
    with torch.no_grad():
        last_xy_conv.weight.zero_()
        if last_xy_conv.bias is not None:
            last_xy_conv.bias.zero_()

    obs_np = _obs_batch(bsz=2, seed=3)
    temps = HeadTemps()
    cfg = PPOConfig(kl_bc_coef=0.0, ent_coef=0.05, vf_coef=0.5)

    def _aligned_chunk(force_build: bool) -> dict[str, torch.Tensor]:
        ob = {k: v.copy() for k, v in obs_np.items()}
        ob["sp_op_mask"][..., :] = False
        ob["sp_op_mask"][..., 0] = True
        rh, ch = ac.init_hidden(2, N_MAX_ENTITIES, device)
        th = ac.policy.heads.build_head.type_head[-1]
        with torch.no_grad():
            saved_w = th.weight.clone()
            saved_b = th.bias.clone() if th.bias is not None else None
            th.weight.zero_()
            th.bias.zero_()
            if force_build:
                bt_target = int(np.flatnonzero(ob["btype_mask"][0] & (np.arange(ob["btype_mask"].shape[1]) > 0))[0])
                th.bias[bt_target] = 50.0
            else:
                th.bias[0] = 50.0
            act_np, rec_np, vals, _, _ = ac.act_batch(ob, rh, ch, torch.ones(2, dtype=torch.bool), temps, device)
            th.weight.copy_(saved_w)
            if th.bias is not None and saved_b is not None:
                th.bias.copy_(saved_b)
        buf = RolloutBuffer(rollout_len=1, num_envs=2)
        buf.add(0, ob, act_np, rec_np, np.ones(2, dtype=bool), np.zeros(2, np.float32), vals, np.zeros(2, bool), np.zeros(2, bool), np.zeros(2, np.float32))
        data = buf.finalize(np.zeros(2, np.float32))
        return {k: torch.from_numpy(v) for k, v in data.items()}

    chunk_noop = _aligned_chunk(force_build=False)
    chunk_build = _aligned_chunk(force_build=True)
    assert not bool(chunk_noop["act_build_xy"].any())
    assert bool(chunk_build["act_build_xy"].any())

    with torch.no_grad():
        st_noop = evaluate_ppo_chunk(ac, chunk_noop, *ac.init_hidden(2, N_MAX_ENTITIES, device), temps, cfg)
        st_build = evaluate_ppo_chunk(ac, chunk_build, *ac.init_hidden(2, N_MAX_ENTITIES, device), temps, cfg)
    assert float(st_build.entropy.item()) <= float(st_noop.entropy.item()) + 1e-5, (
        f"激活 build_xy 后熵被拉高：{st_noop.entropy.item()} -> {st_build.entropy.item()}"
    )

    adv_override = torch.ones((2, 1), dtype=torch.float32)
    hw_only_xy = {k: 0.0 for k in chunk_keys_heads()} | {"build_xy": 1.0}
    st_xy_only = evaluate_ppo_chunk(
        ac, chunk_build, *ac.init_hidden(2, N_MAX_ENTITIES, device), temps, cfg,
        adv_override=adv_override, head_weights=hw_only_xy,
    )
    xy_params = [p for n, p in ac.policy.heads.build_head.named_parameters() if not n.startswith("type_head")]
    grads = torch.autograd.grad(st_xy_only.pg_loss, xy_params, allow_unused=True)
    nz_grads = [g for g in grads if g is not None]
    assert nz_grads and all(torch.isfinite(g).all() for g in nz_grads)
    assert sum(float(g.abs().sum().item()) for g in nz_grads) > 0.0


def chunk_keys_heads() -> tuple[str, ...]:
    from zero.ppo_body import PPO_HEAD_NAMES
    return PPO_HEAD_NAMES


def test_ppo_exact_ratio_with_custom_temps_and_entropy_weights():
    """不变量 3：调整 HeadTemps 与分头熵权重后，更新前参数未变时所有活跃头 ratio == 1.0（误差 < 1e-4）。"""
    torch.manual_seed(23)
    device = torch.device("cpu")
    ac = ZeroActorCritic().to(device)
    ac.disable_dropout()
    ac.eval()

    temps = HeadTemps(move=0.65, work=0.7, spawn_op=0.5, body=0.25, build_type=0.6, build_xy=0.5)
    ent_w = {"build_xy": 0.0, "body_seq": 0.1, "spawn_op": 1.0, "move_target": 1.0}
    bsz, t_len = 2, 4
    buf = RolloutBuffer(rollout_len=t_len, num_envs=bsz)
    rh, ch = ac.init_hidden(bsz, N_MAX_ENTITIES, device)
    buf.init_room_h, buf.init_creep_h = rh.clone(), ch.clone()
    for t in range(t_len):
        ob = _obs_batch(bsz=bsz, seed=40 + t)
        act_np, rec_np, vals, rh, ch = ac.act_batch(ob, rh, ch, torch.zeros(bsz, dtype=torch.bool), temps, device)
        buf.add(t, ob, act_np, rec_np, np.zeros(bsz, bool), np.full(bsz, 0.2, np.float32), vals, np.zeros(bsz, bool), np.zeros(bsz, bool), np.zeros(2, np.float32))
    data = buf.finalize(np.zeros(bsz, np.float32))
    cfg = PPOConfig(chunk_len=2, ent_coef=0.01, kl_bc_coef=0.0)

    cur_rh, cur_ch = buf.init_room_h.clone(), buf.init_creep_h.clone()
    for c0 in range(0, t_len, cfg.chunk_len):
        c1 = c0 + cfg.chunk_len
        chunk = {k: torch.from_numpy(v[:, c0:c1]) for k, v in data.items()}
        with torch.no_grad():
            st = evaluate_ppo_chunk(
                ac, chunk, cur_rh, cur_ch, temps, cfg,
                entropy_weights=ent_w, record_head_diffs=True,
            )
        assert float(st.max_ratio_err.item()) < 1e-4, f"ratio 误差超限: {st.max_ratio_err.item()}, heads={st.head_logp_diffs}"
        for h, d in st.head_logp_diffs.items():
            assert d < 1e-4, f"头 {h} logp 重算偏差 {d}"
        cur_rh, cur_ch = st.last_room_h, st.last_creep_h


def test_short_horizon_no_stagnation_cliff_ordering():
    """不变量 4：短局无断头台配置下 800 tick 内「全能工+采矿+靠近控制器(未升级)」>「躺平」，「破 RCL2」远高于两者。"""
    assert RewardConfig().stagnation_ticks == 0

    def run_mode(mode: str, use_default_cfg: bool = False) -> tuple[float, bool]:
        cfg = RewardConfig() if use_default_cfg else RewardConfig(stagnation_ticks=0)
        tr = RewardTracker(cfg)
        parts = ("work", "carry", "move", "move")
        body = [{"type": p, "hits": 100} for p in parts]

        def mk_snap(t: int, mode: str) -> dict[str, Any]:
            s = _snapshot(tick=t, creeps=[], energy_avail=300)
            s["sources"] = [{"id": "src1", "x": 10, "y": 10, "energy": 3000.0 - min(t, 300) * 2, "energyCapacity": 3000}]
            if mode == "idle":
                return s
            c1 = dict(_make_creep("c1", 11 if t < 120 else 24, 11 if t < 120 else 21, energy=min(50, (t % 60))), body=body)
            c2 = dict(_make_creep("c2", 12 if t < 120 else 25, 12 if t < 120 else 22, energy=min(50, (t % 50))), body=body)
            hatched = t >= 30
            s["creeps"] = [c1, c2] if hatched else []
            s["structures"][0]["energy"] = 50 if hatched else 300
            s["energyAvailable"] = 50 if hatched else 300
            s["controller"]["progress"] = 0
            s["controller"]["level"] = 1
            if mode == "rcl2" and t >= 500:
                s["controller"]["level"] = 2
                s["controller"]["progressTotal"] = 45000
                s["controller"]["progress"] = (t - 500) * 2
            return s

        tr.reset(mk_snap(0, mode))
        tot = 0.0
        saw_stag = False
        for t in range(1, 801):
            info = tr.step(mk_snap(t, mode), env_done=(t == 800), env_passed=False)
            tot += info.reward
            saw_stag = saw_stag or info.stagnated or info.phase is EpisodePhase.TERMINATED_STAGNATION
        return tot, saw_stag

    r_idle, stag_idle = run_mode("idle")
    r_work, stag_work = run_mode("work")
    r_rcl2, stag_rcl2 = run_mode("rcl2")
    r_idle_def, stag_idle_def = run_mode("idle", use_default_cfg=True)

    assert not (stag_idle or stag_work or stag_rcl2 or stag_idle_def)
    assert r_work > r_idle, f"孵化+采矿+靠近控制器回报 {r_work:.3f} 未高于躺平 {r_idle:.3f}"
    assert r_rcl2 > r_work and (r_rcl2 - r_work) > max(0.0, r_work - r_idle), (
        f"破 RCL2 回报优势不足：idle={r_idle:.3f} work={r_work:.3f} rcl2={r_rcl2:.3f}"
    )

    # 显式配置停滞早停 + 负惩罚的 CLI 透传入口存在
    from scripts.train_ppo import build_arg_parser
    parser = build_arg_parser()
    ns = parser.parse_args(["--stagnation-penalty", "-1.5", "--stagnation-ticks", "0", "--body-temp", "0.25"])
    assert ns.stagnation_penalty == -1.5 and ns.stagnation_ticks == 0 and abs(ns.body_temp - 0.25) < 1e-9
