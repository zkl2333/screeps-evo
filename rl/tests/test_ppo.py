"""M2 在线 PPO 三项先败后通的逆向反例与核心不变量单元测试。

1. Rollout 采样 vs TBPTT 重算对数概率严格等价（ratio == 1.0 ± 1e-5），含：
   creep 移动/工作/指针、母巢 createCreep 多部位 body_seq、build_xy、prev_slot 槽位迁移、
   中途 done/reset，以及 TRUNCATED_HORIZON vs TERMINATED 的 GAE bootstrap 严格区分。
2. 三大刷分环路非正收益反例（Anti-Reward-Hacking）：
   ① drop <-> pickup、② transfer <-> withdraw、③ createConstructionSite <-> remove
   任意循环 K >= 1 圈累计/折扣奖励严格 <= 0；正向经济链条累计奖励严格 > 0。
3. 锚点 KL / 掩码数值稳定性反例：
   从 checkpoints/m1_bc_best.pt 初始化时，在单候选强掩码、无塔/无 Link、母巢孵化中等帧上
   KL(pi_theta || pi_BC) == 0 (< 1e-6)，且 Actor + Critic 全部参数梯度有限（零 NaN/Inf）。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bridge.paths import repo_root
from bridge.vec_env import (
    MAX_LINK_SLOTS,
    MAX_SPAWN_SLOTS,
    MAX_TOWER_SLOTS,
    pack_obs_and_masks,
)
from zero.learner_bc import load_model_from_checkpoint
from zero.mask import compute_action_masks
from zero.obs import encode_observation
from zero.ppo_actor import HeadTemps, ZeroActorCritic
from zero.ppo_loss import PPOConfig, RolloutBuffer, compute_gae, evaluate_ppo_chunk
from zero.reward import EpisodePhase, RewardConfig, RewardTracker, compute_potential
from zero.schema import (
    N_MAX_ENTITIES,
    NUM_BUILD_TYPES,
    NUM_MOVE_DIRS,
    NUM_SPAWN_DIRS,
    NUM_SPAWN_OPS,
    NUM_TOWER_OPS,
    NUM_WORK_OPS,
    ROOM_SIZE,
    SPAWN_OP_TO_IDX,
)


def _plain_terrain() -> str:
    return "0" * (ROOM_SIZE * ROOM_SIZE)


def _base_snapshot(
    tick: int = 10,
    user_id: str = "u1",
    creeps: list[dict[str, Any]] | None = None,
    structures: list[dict[str, Any]] | None = None,
    sites: list[dict[str, Any]] | None = None,
    resources: list[dict[str, Any]] | None = None,
    ctrl_level: int = 2,
    ctrl_prog: int = 100,
    energy_avail: int = 300,
    energy_cap: int = 300,
) -> dict[str, Any]:
    return {
        "tick": tick,
        "room": "E1S1",
        "userId": user_id,
        "energyAvailable": energy_avail,
        "energyCapacityAvailable": energy_cap,
        "controller": {
            "id": "ctrl1",
            "x": 20,
            "y": 20,
            "user": user_id,
            "level": ctrl_level,
            "progress": ctrl_prog,
            "progressTotal": 200 if ctrl_level == 1 else 45000,
        },
        "sources": [{"id": "src1", "x": 10, "y": 10, "energy": 3000, "energyCapacity": 3000}],
        "minerals": [],
        "structures": structures
        if structures is not None
        else [
            {
                "id": "sp1",
                "type": "spawn",
                "x": 25,
                "y": 25,
                "user": user_id,
                "hits": 5000,
                "hitsMax": 5000,
                "energy": 300,
                "energyCapacity": 300,
            }
        ],
        "constructionSites": sites if sites is not None else [],
        "creeps": creeps if creeps is not None else [],
        "resources": resources if resources is not None else [],
        "tombstones": [],
        "ruins": [],
    }


def _make_creep(
    cid: str,
    x: int,
    y: int,
    energy: int = 0,
    cap: int = 100,
    parts: tuple[str, ...] = ("work", "carry", "move", "move"),
) -> dict[str, Any]:
    return {
        "id": cid,
        "user": "u1",
        "x": x,
        "y": y,
        "hits": 100 * len(parts),
        "hitsMax": 100 * len(parts),
        "energy": energy,
        "storeCapacity": cap,
        "ttl": 1400,
        "fatigue": 0,
        "spawning": False,
        "body": [{"type": p, "hits": 100} for p in parts],
    }


def _make_synthetic_obs_batch(bsz: int = 2, n_slots: int = N_MAX_ENTITIES, seed: int = 0) -> dict[str, np.ndarray]:
    """构造含 creep、多部位母巢 createCreep、build_xy、塔与 Link 全分支的合法掩码观测批。"""
    rng = np.random.default_rng(seed)
    terrain = _plain_terrain()
    packed_list = []
    for b in range(bsz):
        c1 = _make_creep(f"c{b}_1", 11, 10, energy=50, cap=100)
        c2 = _make_creep(f"c{b}_2", 24, 25, energy=0, cap=100)
        snap = _base_snapshot(
            tick=10 + b,
            creeps=[c1, c2],
            structures=[
                {"id": f"sp{b}", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300},
                {"id": f"tw{b}", "type": "tower", "x": 26, "y": 25, "user": "u1", "hits": 3000, "hitsMax": 3000, "energy": 500, "energyCapacity": 1000},
                {"id": f"ext{b}", "type": "extension", "x": 27, "y": 25, "user": "u1", "hits": 1000, "hitsMax": 1000, "energy": 0, "energyCapacity": 50},
            ],
            energy_avail=300,
            energy_cap=350,
            ctrl_level=3,
        )
        obs = encode_observation(snap, terrain)
        masks = compute_action_masks(snap, terrain, obs)
        prev_map = {f"c{b}_1": 2 + int(rng.integers(0, 2))}  # 模拟 slot 迁移
        packed = pack_obs_and_masks(snap, obs, masks, prev_map)
        packed_list.append(packed)
    return {k: np.stack([p[k] for p in packed_list], axis=0) for k in packed_list[0]}


def test_rollout_vs_tbptt_logp_ratio_equivalence_and_gae_bootstrap():
    """反例 1：多步 rollout old_logp 与 TBPTT 重算 new_logp 误差 < 1e-5（含 slot 迁移、body_seq、中途 reset）；
    且 GAE 严格区分 TERMINATED（不 bootstrap）与 TRUNCATED_HORIZON（无偏 bootstrap）。"""
    torch.manual_seed(123)
    device = torch.device("cpu")
    ac = ZeroActorCritic()
    ac.disable_dropout()
    ac.eval()
    temps = HeadTemps(move=0.9, work=0.9, creep_ptr=0.9, spawn_op=1.5, spawn_dir=1.0, body=1.0, build_type=1.5, build_xy=1.0, remove=1.0)

    bsz, t_len = 2, 6
    buf = RolloutBuffer(rollout_len=t_len, num_envs=bsz)
    rh, ch = ac.init_hidden(bsz, N_MAX_ENTITIES, device)
    # 故意注入非零初始隐状态，检验 init_hidden 与 reset_mask 严格对齐
    rh = torch.randn_like(rh) * 0.3
    ch = torch.randn_like(ch) * 0.3
    buf.init_room_h = rh.clone()
    buf.init_creep_h = ch.clone()

    reset_mask = np.zeros((bsz,), dtype=bool)
    saw_body = False
    saw_build_xy = False
    for t in range(t_len):
        obs_np = _make_synthetic_obs_batch(bsz=bsz, seed=100 + t)
        if t == 2:
            # 在第 2 步制造 env 0 reset（测试跨步隐状态与 prev_slot 清零无残留）
            reset_mask = np.array([True, False], dtype=bool)
        elif t == 3:
            reset_mask = np.array([False, False], dtype=bool)

        rm_t = torch.from_numpy(reset_mask)
        act_np, rec_np, vals, rh, ch = ac.act_batch(obs_np, rh, ch, rm_t, temps, device)
        if bool(rec_np["act_body_seq"].any()):
            saw_body = True
        if bool(rec_np["act_build_xy"].any()):
            saw_build_xy = True
        term = np.array([t == 1, False], dtype=bool)
        trunc = np.array([False, t == 3], dtype=bool)
        trunc_v = np.array([0.0, 7.5], dtype=np.float32)
        rew = np.full((bsz,), 0.25, dtype=np.float32)
        buf.add(t, obs_np, act_np, rec_np, reset_mask, rew, vals, term, trunc, trunc_v)

    last_vals = np.array([1.0, 2.0], dtype=np.float32)
    data = buf.finalize(last_vals, gamma=0.999, gae_lambda=0.95)

    # 分 2 段 chunk_len=3 执行 TBPTT 跨窗重算（检验隐藏态跨窗无缝衔接）
    cfg = PPOConfig(chunk_len=3, clip_eps=0.2, kl_bc_coef=0.0)
    cur_rh = buf.init_room_h.clone()
    cur_ch = buf.init_creep_h.clone()
    max_err = 0.0
    for c0 in range(0, t_len, cfg.chunk_len):
        c1 = c0 + cfg.chunk_len
        chunk = {k: torch.from_numpy(v[:, c0:c1]) for k, v in data.items()}
        with torch.no_grad():
            stats = evaluate_ppo_chunk(ac, chunk, cur_rh, cur_ch, temps, cfg, record_head_diffs=True)
        err = float(stats.max_ratio_err.item())
        assert err < 1e-5, f"chunk [{c0}:{c1}] logp 误差超限: {err}, diffs={stats.head_logp_diffs}"
        max_err = max(max_err, err)
        cur_rh = stats.last_room_h
        cur_ch = stats.last_creep_h

    # 验证 GAE 在 TERMINATED vs TRUNCATED_HORIZON 上的精确 bootstrap 语义
    r = np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32)
    v = np.array([[0.5, 0.5], [1.0, 1.0]], dtype=np.float32)
    term_m = np.array([[True, False], [False, False]], dtype=bool)
    trunc_m = np.array([[False, True], [False, False]], dtype=bool)
    last_v = np.array([10.0, 10.0], dtype=np.float32)
    tv = np.array([[99.0, 5.0], [0.0, 0.0]], dtype=np.float32)
    adv, ret = compute_gae(r, v, term_m, trunc_m, last_v, tv, gamma=0.9, gae_lambda=0.95)
    # env 0 t=0 TERMINATED: delta = 1.0 + 0 - 0.5 = 0.5（绝不混入 tv=99 或 v[1]=1.0）
    assert abs(adv[0, 0] - 0.5) < 1e-6
    # env 1 t=0 TRUNCATED: delta = 1.0 + 0.9 * 5.0 - 0.5 = 5.0（严格用 tv=5.0 bootstrap，且不跨局泄漏 t=1）
    assert abs(adv[0, 1] - 5.0) < 1e-6
    # t=1 正常 bootstrap last_v=10.0: delta = 2.0 + 0.9 * 10.0 - 1.0 = 10.0
    assert abs(adv[1, 0] - 10.0) < 1e-6
    assert abs(ret[1, 0] - 11.0) < 1e-6
    # 确认确实覆盖了常规分支（若随机权重碰巧未采出 body/build_xy，另用一次强制高概率验证不退化）
    assert max_err < 1e-5
    if not (saw_body and saw_build_xy):
        # 用 20 步单环境强触发一次确认 body_seq 和 build_xy 同样严格等价
        obs_np = _make_synthetic_obs_batch(bsz=1, seed=7)
        obs_np["mc_wk_mask"][:] = False
        obs_np["mc_wk_mask"][..., 0] = True
        obs_np["sp_op_mask"][0, 0, :] = False
        obs_np["sp_op_mask"][0, 0, SPAWN_OP_TO_IDX["createCreep"]] = True
        obs_np["btype_mask"][0, 0] = False  # 强制选一种建筑放工地
        b2 = RolloutBuffer(1, 1)
        rh0, ch0 = ac.init_hidden(1, N_MAX_ENTITIES, device)
        b2.init_room_h, b2.init_creep_h = rh0.clone(), ch0.clone()
        act_np, rec_np, vals, _, _ = ac.act_batch(obs_np, rh0, ch0, torch.tensor([True]), temps, device)
        assert bool(rec_np["act_body_seq"].any()) and bool(rec_np["act_build_xy"].any())
        b2.add(0, obs_np, act_np, rec_np, np.array([True]), np.zeros(1, np.float32), vals, np.zeros(1, bool), np.zeros(1, bool), np.zeros(1, np.float32))
        d2 = b2.finalize(np.zeros(1, np.float32))
        with torch.no_grad():
            st2 = evaluate_ppo_chunk(ac, {k: torch.from_numpy(v) for k, v in d2.items()}, rh0, ch0, temps, cfg)
        assert float(st2.max_ratio_err.item()) < 1e-5, f"强制 body/build_xy 误差超限: {st2.head_logp_diffs}"


def _run_reward_loop(states: list[dict[str, Any]], k_cycles: int, cfg: RewardConfig) -> float:
    tracker = RewardTracker(cfg)
    tracker.reset(states[0])
    disc_sum = 0.0
    g_pow = 1.0
    t = 1
    for _ in range(k_cycles):
        for s in states[1:] + [states[0]]:
            sc = copy.deepcopy(s)
            sc["tick"] = t
            info = tracker.step(sc, env_done=False, env_passed=False)
            disc_sum += g_pow * info.reward
            g_pow *= cfg.gamma
            t += 1
    return disc_sum


def test_anti_reward_hacking_loops_and_positive_chain():
    """反例 2：三大刷分环路任意 K 圈折扣净收益严格 <= 0；正向采矿-供能-建房-升控制器链条严格 > 0。"""
    cfg = RewardConfig()

    # ① drop <-> pickup 能量乒乓环
    s_carry = _base_snapshot(creeps=[_make_creep("c1", 20, 20, energy=50)], resources=[])
    s_drop = _base_snapshot(creeps=[_make_creep("c1", 20, 20, energy=0)], resources=[{"id": "r1", "x": 20, "y": 20, "amount": 50, "resourceType": "energy"}])
    # ② transfer <-> withdraw 存取乒乓环
    st_empty = [{"id": "sp1", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 200, "energyCapacity": 300}]
    st_full = [{"id": "sp1", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 250, "energyCapacity": 300}]
    s_tr0 = _base_snapshot(creeps=[_make_creep("c1", 24, 25, energy=50)], structures=st_empty)
    s_tr1 = _base_snapshot(creeps=[_make_creep("c1", 24, 25, energy=0)], structures=st_full)
    # ③ createConstructionSite <-> remove 拍拆工地环
    s_site0 = _base_snapshot(creeps=[_make_creep("c1", 24, 25, energy=50)], sites=[])
    s_site1 = _base_snapshot(creeps=[_make_creep("c1", 24, 25, energy=50)], sites=[{"id": "cs1", "structureType": "extension", "x": 26, "y": 26, "user": "u1", "progress": 0, "progressTotal": 3000}])

    for name, cycle in [
        ("drop_pickup", [s_carry, s_drop]),
        ("transfer_withdraw", [s_tr0, s_tr1]),
        ("create_remove_site", [s_site0, s_site1]),
    ]:
        for k in (1, 5, 20):
            ret = _run_reward_loop(cycle, k_cycles=k, cfg=cfg)
            assert ret < 0.0, f"刷分环路 {name} (K={k}) 出现正收益: {ret}"

    # 势能严格非负且正向链条净收益严格 > 0
    chain = [
        _base_snapshot(tick=0, creeps=[_make_creep("c1", 11, 10, energy=0)], ctrl_level=2, ctrl_prog=0, energy_avail=200),
        _base_snapshot(tick=1, creeps=[_make_creep("c1", 11, 10, energy=50)], ctrl_level=2, ctrl_prog=0, energy_avail=200),
        _base_snapshot(tick=2, creeps=[_make_creep("c1", 24, 25, energy=0)], ctrl_level=2, ctrl_prog=0, energy_avail=250),
        _base_snapshot(tick=3, creeps=[_make_creep("c1", 21, 20, energy=50)], sites=[{"id": "cs1", "structureType": "extension", "x": 22, "y": 22, "user": "u1", "progress": 500, "progressTotal": 3000}], ctrl_level=2, ctrl_prog=0, energy_avail=250),
        _base_snapshot(tick=4, creeps=[_make_creep("c1", 21, 20, energy=0)], structures=[{"id": "sp1", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300}, {"id": "ex1", "type": "extension", "x": 22, "y": 22, "user": "u1", "hits": 1000, "hitsMax": 1000, "energy": 50, "energyCapacity": 50}], ctrl_level=2, ctrl_prog=2000, energy_avail=350),
    ]
    tracker = RewardTracker(cfg)
    tracker.reset(chain[0])
    total = 0.0
    for s in chain[1:]:
        assert compute_potential(s, cfg) >= 0.0
        total += tracker.step(s, env_done=False, env_passed=False).reward
    assert total > 0.0, f"正向经济链条收益应为正: {total}"


def test_bc_anchor_kl_zero_and_finite_grads():
    """反例 3：从 m1_bc_best.pt 热启动时，KL(pi_theta || pi_BC) == 0 (< 1e-6) 且全参数梯度有限。"""
    ckpt_path = repo_root() / "checkpoints" / "m1_bc_best.pt"
    if not ckpt_path.exists():
        pytest.skip("缺少 checkpoints/m1_bc_best.pt")

    device = torch.device("cpu")
    policy, _ = load_model_from_checkpoint(str(ckpt_path), device)
    bc_anchor, _ = load_model_from_checkpoint(str(ckpt_path), device)
    ac = ZeroActorCritic(policy=policy)
    ac.disable_dropout()
    ac.eval()
    bc_anchor.eval()
    for p in bc_anchor.parameters():
        p.requires_grad_(False)

    temps = HeadTemps()
    obs_np = _make_synthetic_obs_batch(bsz=2, seed=21)
    # 制造大量单候选强制掩码、无塔、无 Link、母巢孵化中状态
    obs_np["tw_valid"][1] = False
    obs_np["lk_valid"][:] = False
    obs_np["sp_op_mask"][1, 0, :] = False
    obs_np["sp_op_mask"][1, 0, 0] = True
    obs_np["mc_mv_mask"][0, :, :] = False
    obs_np["mc_mv_mask"][0, :, 0] = True

    buf = RolloutBuffer(rollout_len=2, num_envs=2)
    rh, ch = ac.init_hidden(2, N_MAX_ENTITIES, device)
    buf.init_room_h, buf.init_creep_h = rh.clone(), ch.clone()
    for t in range(2):
        act_np, rec_np, vals, rh, ch = ac.act_batch(obs_np, rh, ch, torch.zeros(2, dtype=torch.bool), temps, device)
        buf.add(t, obs_np, act_np, rec_np, np.zeros(2, bool), np.ones(2, np.float32) * 0.1, vals, np.zeros(2, bool), np.zeros(2, bool), np.zeros(2, np.float32))
    data = buf.finalize(np.zeros(2, np.float32))
    chunk = {k: torch.from_numpy(v) for k, v in data.items()}
    cfg = PPOConfig(kl_bc_coef=0.1, ent_coef=0.01, vf_coef=0.5)

    stats = evaluate_ppo_chunk(
        ac,
        chunk,
        buf.init_room_h,
        buf.init_creep_h,
        temps,
        cfg,
        bc_anchor=bc_anchor,
        bc_init_room_h=buf.init_room_h.clone(),
        bc_init_creep_h=buf.init_creep_h.clone(),
    )
    assert float(stats.kl_bc.item()) < 1e-6, f"初始 KL(pi || pi_BC) 非零: {stats.kl_bc.item()}"
    assert float(stats.max_ratio_err.item()) < 1e-5
    assert torch.isfinite(stats.total_loss)

    stats.total_loss.backward()
    for name, p in ac.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"参数梯度含 NaN/Inf: {name}"


def test_fake_rcl3_horizon_timeout_truncates_without_penalty():
    """反例 4a：达成 RCL3 后稳态窗口未跑完即超时截断（steady 为 null）→ TRUNCATED_HORIZON 且不扣伪冲线惩罚。"""
    cfg = RewardConfig()
    ref_cfg = RewardConfig(fake_rcl3_penalty=0.0)
    s0 = _base_snapshot(tick=9_000, ctrl_level=2, ctrl_prog=100)
    s_rcl3 = _base_snapshot(tick=9_500, ctrl_level=3, ctrl_prog=0)
    s_timeout = _base_snapshot(tick=10_000, ctrl_level=3, ctrl_prog=120)

    tracker = RewardTracker(cfg)
    tracker.reset(s0)
    ref = RewardTracker(ref_cfg)
    ref.reset(s0)

    mid = tracker.step(s_rcl3, env_done=False, env_passed=False, env_t_rcl3=9_500)
    ref.step(s_rcl3, env_done=False, env_passed=False, env_t_rcl3=9_500)
    assert mid.phase is EpisodePhase.RUNNING_POST_RCL3_STEADY_WINDOW

    info = tracker.step(
        s_timeout,
        env_done=True,
        env_passed=False,
        env_t_rcl3=9_500,
        env_steady_evaluated=False,
    )
    ref_info = ref.step(s_timeout, env_done=True, env_passed=False, env_t_rcl3=9_500)

    assert info.phase is EpisodePhase.TRUNCATED_HORIZON
    assert info.truncated is True
    assert info.terminated is False
    assert info.main_reward == pytest.approx(ref_info.main_reward), "超时截断不应扣除 fake_rcl3_penalty"


def test_fake_rcl3_settled_window_failure_terminates_with_penalty():
    """反例 4b：达成 RCL3 后稳态窗口跑完未通过（steady 非空且 passed=False）→ TERMINATED_FAKE_RCL3 且扣惩罚。"""
    cfg = RewardConfig()
    ref_cfg = RewardConfig(fake_rcl3_penalty=0.0)
    s0 = _base_snapshot(tick=9_000, ctrl_level=2, ctrl_prog=100)
    s_rcl3 = _base_snapshot(tick=9_500, ctrl_level=3, ctrl_prog=0)
    s_fail = _base_snapshot(tick=9_800, ctrl_level=3, ctrl_prog=50)

    tracker = RewardTracker(cfg)
    tracker.reset(s0)
    ref = RewardTracker(ref_cfg)
    ref.reset(s0)

    tracker.step(s_rcl3, env_done=False, env_passed=False, env_t_rcl3=9_500)
    ref.step(s_rcl3, env_done=False, env_passed=False, env_t_rcl3=9_500)

    info = tracker.step(
        s_fail,
        env_done=True,
        env_passed=False,
        env_t_rcl3=9_500,
        env_steady_evaluated=True,
    )
    ref_info = ref.step(s_fail, env_done=True, env_passed=False, env_t_rcl3=9_500)

    assert info.phase is EpisodePhase.TERMINATED_FAKE_RCL3
    assert info.terminated is True
    assert info.truncated is False
    assert cfg.fake_rcl3_penalty < 0
    assert info.main_reward - ref_info.main_reward == pytest.approx(cfg.fake_rcl3_penalty)

    legacy = RewardTracker(cfg)
    legacy.reset(s0)
    legacy.step(s_rcl3, env_done=False, env_passed=False, env_t_rcl3=9_500)
    legacy_info = legacy.step(s_fail, env_done=True, env_passed=False, env_t_rcl3=9_500)
    assert legacy_info.phase is EpisodePhase.TERMINATED_FAKE_RCL3
    assert legacy_info.main_reward == pytest.approx(info.main_reward)
