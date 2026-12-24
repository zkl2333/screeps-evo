"""PPO MPS 提速与上轮复审 4 项清理的先败后通回归测试。"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bridge.vec_env import MAX_LINK_SLOTS, MAX_SPAWN_SLOTS, MAX_TOWER_SLOTS
from scripts import record_bootstrap_dataset as rbd
from scripts import train_ppo as tp
from zero.model import ScreepsZeroNet
from zero.ppo_actor import HeadTemps, ZeroActorCritic
from zero.ppo_body import PPO_HEAD_NAMES
from zero.ppo_loss import PPOConfig, RolloutBuffer, compute_bc_ref_chunk, evaluate_ppo_chunk
from zero.schema import (
    N_MAX_ENTITIES,
    NUM_BUILD_TYPES,
    NUM_SPAWN_DIRS,
    NUM_SPAWN_OPS,
    NUM_TOWER_OPS,
    NUM_WORK_OPS,
    ROOM_SIZE,
    SPATIAL_CHANNELS,
    SPAWN_OP_TO_IDX,
    entity_feature_dim,
    global_feature_dim,
)


def _synthetic_obs(bsz: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = N_MAX_ENTITIES
    obs: dict[str, np.ndarray] = {
        "spatial": rng.random((bsz, SPATIAL_CHANNELS, ROOM_SIZE, ROOM_SIZE), dtype=np.float32) * 0.2,
        "entities": rng.random((bsz, n, entity_feature_dim()), dtype=np.float32),
        "entity_mask": np.zeros((bsz, n), dtype=bool),
        "entity_xy": rng.integers(0, ROOM_SIZE, size=(bsz, n, 2)).astype(np.int64),
        "globals": rng.random((bsz, global_feature_dim()), dtype=np.float32),
        "prev_slot": rng.integers(-1, 8, size=(bsz, n)).astype(np.int64),
        "my_creep_mask": np.zeros((bsz, n), dtype=bool),
        "sp_idx": np.tile(np.array([0, 1, -1], dtype=np.int64), (bsz, 1))[:, :MAX_SPAWN_SLOTS],
        "sp_valid": np.ones((bsz, MAX_SPAWN_SLOTS), dtype=bool),
        "sp_op_mask": np.ones((bsz, MAX_SPAWN_SLOTS, NUM_SPAWN_OPS), dtype=bool),
        "sp_dir_mask": np.ones((bsz, MAX_SPAWN_SLOTS, NUM_SPAWN_DIRS), dtype=bool),
        "spawn_energy": np.full((bsz,), 300, dtype=np.int64),
        "tw_idx": np.zeros((bsz, MAX_TOWER_SLOTS), dtype=np.int64),
        "tw_valid": np.ones((bsz, MAX_TOWER_SLOTS), dtype=bool),
        "tw_op_mask": np.ones((bsz, MAX_TOWER_SLOTS, NUM_TOWER_OPS), dtype=bool),
        "lk_idx": np.zeros((bsz, MAX_LINK_SLOTS), dtype=np.int64),
        "lk_valid": np.ones((bsz, MAX_LINK_SLOTS), dtype=bool),
        "lk_mask": np.ones((bsz, MAX_LINK_SLOTS, n + 1), dtype=bool),
        "btype_mask": np.ones((bsz, NUM_BUILD_TYPES), dtype=bool),
        "rm_mask": np.ones((bsz, n + 1), dtype=bool),
        "mc_mt_mask": np.ones((bsz, n, n + 1), dtype=bool),
        "mc_wk_mask": np.ones((bsz, n, NUM_WORK_OPS), dtype=bool),
        "mc_pt_mask": np.ones((bsz, n, NUM_WORK_OPS, n), dtype=bool),
        "sp_pt_mask": np.ones((bsz, MAX_SPAWN_SLOTS, NUM_SPAWN_OPS, n), dtype=bool),
        "tw_pt_mask": np.ones((bsz, MAX_TOWER_SLOTS, NUM_TOWER_OPS, n), dtype=bool),
        "bxy_mask_all": np.ones((bsz, NUM_BUILD_TYPES, ROOM_SIZE * ROOM_SIZE), dtype=bool),
    }
    obs["entity_mask"][:, :10] = True
    obs["my_creep_mask"][:, :4] = True
    obs["bxy_mask_all"][:, 0] = False
    obs["mc_mt_mask"][~obs["my_creep_mask"]] = False
    obs["mc_mt_mask"][..., 0] = True
    obs["mc_wk_mask"][~obs["my_creep_mask"]] = False
    obs["mc_wk_mask"][..., 0] = True
    return obs


def _build_rollout_data(ac: ZeroActorCritic, bsz: int, t_len: int, seed: int, device: torch.device) -> dict[str, np.ndarray]:
    temps = HeadTemps(move=0.9, work=0.9, creep_ptr=0.9, spawn_op=1.2, spawn_dir=1.0, body=0.8, spawn_ptr=1.0, tower=1.0, build_type=1.2, build_xy=1.0, remove=1.0)
    buf = RolloutBuffer(t_len, bsz)
    rh, ch = ac.init_hidden(bsz, N_MAX_ENTITIES, device)
    rh = torch.randn_like(rh) * 0.2
    ch = torch.randn_like(ch) * 0.2
    buf.init_room_h, buf.init_creep_h = rh.clone(), ch.clone()
    cur_reset = np.ones((bsz,), dtype=bool)
    for t in range(t_len):
        if t in (2, 5):
            cur_reset = np.array([True, False][:bsz], dtype=bool) if bsz <= 2 else np.arange(bsz) % 2 == 0
        elif t == 3 or t == 6:
            cur_reset = np.zeros((bsz,), dtype=bool)
        obs = _synthetic_obs(bsz, seed + t)
        # 强制部分槽位有指向指针目标 / 塔目标 / 特定 build_type，确保各头有效样本非空
        rm_t = torch.from_numpy(cur_reset).to(device)
        act_np, rec_np, vals, rh, ch = ac.act_batch(obs, rh, ch, rm_t, temps, device)
        term = np.zeros((bsz,), dtype=bool)
        trunc = np.zeros((bsz,), dtype=bool)
        buf.add(t, obs, act_np, rec_np, cur_reset, np.full(bsz, 0.2, dtype=np.float32), vals, term, trunc, np.zeros(bsz, dtype=np.float32))
        cur_reset = np.zeros((bsz,), dtype=bool)
    return buf.finalize(np.zeros(bsz, dtype=np.float32))


def _make_models(seed: int = 7) -> tuple[ZeroActorCritic, ScreepsZeroNet]:
    torch.manual_seed(seed)
    policy = ScreepsZeroNet(dropout=0.0)
    ac = ZeroActorCritic(policy=policy)
    ac.disable_dropout()
    ac.eval()
    bc = copy.deepcopy(policy)
    bc.eval()
    for p in bc.parameters():
        p.requires_grad_(False)
    # 让 policy 与 bc 权重略有差异，避免 KL 恒为 0 掩盖缓存错位
    with torch.no_grad():
        for p in ac.policy.parameters():
            p.add_(torch.randn_like(p) * 0.005)
    return ac, bc


def _slice_chunk(data: dict[str, np.ndarray], c0: int, c1: int) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v[:, c0:c1])) for k, v in data.items()}


def test_bc_ref_cache_matches_direct_recompute_multichunk_resets():
    device = torch.device("cpu")
    ac, bc = _make_models(11)
    data = _build_rollout_data(ac, bsz=2, t_len=8, seed=50, device=device)
    temps = HeadTemps(move=0.9, work=0.9, spawn_op=1.2, body=0.8, build_type=1.2, build_xy=1.0)
    cfg = PPOConfig(chunk_len=3, update_epochs=2, kl_bc_coef=0.08, ent_coef=0.01, vf_coef=0.5, target_kl=0.0)
    ac_fresh, bc_fresh = _make_models(23)
    init_state = copy.deepcopy(ac_fresh.state_dict())
    irh = torch.randn(2, ac_fresh.policy.room_gru_dim) * 0.1
    ich = torch.randn(2, N_MAX_ENTITIES, ac_fresh.policy.creep_gru_dim) * 0.1

    ac_direct = ZeroActorCritic(policy=ScreepsZeroNet(dropout=0.0))
    ac_direct.load_state_dict(init_state)
    ac_direct.disable_dropout()
    ac_direct.eval()
    bc_d = copy.deepcopy(bc_fresh).eval()

    o_direct = torch.optim.AdamW(ac_direct.parameters(), lr=1e-3)
    st_direct = tp._run_ppo_update(ac_direct, o_direct, copy.deepcopy(data), irh, ich, temps, cfg, device, bc_anchor=bc_d, actor_enabled=True, use_bc_cache=False)

    ac_cached = ZeroActorCritic(policy=ScreepsZeroNet(dropout=0.0))
    ac_cached.load_state_dict(init_state)
    ac_cached.disable_dropout()
    ac_cached.eval()
    o_cached = torch.optim.AdamW(ac_cached.parameters(), lr=1e-3)
    st_cached = tp._run_ppo_update(ac_cached, o_cached, copy.deepcopy(data), irh, ich, temps, cfg, device, bc_anchor=bc_fresh, actor_enabled=True, use_bc_cache=True)

    for k in ("pg", "vf", "ent", "kl_bc", "akl", "clip", "max_err"):
        assert abs(st_direct[k] - st_cached[k]) <= 1e-5, f"统计量 {k} 不一致: {st_direct[k]} vs {st_cached[k]}"
    for (k1, p1), (k2, p2) in zip(ac_direct.named_parameters(), ac_cached.named_parameters()):
        assert k1 == k2
        assert torch.allclose(p1, p2, atol=1e-5, rtol=0.0), f"参数 {k1} 缓存前后不一致: max diff {(p1 - p2).abs().max()}"


def test_bc_ref_chunk_single_chunk_matches_direct_and_grads():
    device = torch.device("cpu")
    ac, bc = _make_models(31)
    data = _build_rollout_data(ac, bsz=2, t_len=6, seed=70, device=device)
    temps = HeadTemps()
    cfg = PPOConfig(kl_bc_coef=0.1, ent_coef=0.01)
    c0 = {k: torch.from_numpy(v[:, 2:5]) for k, v in data.items()}
    rh0 = torch.randn(2, ac.policy.room_gru_dim) * 0.3
    ch0 = torch.randn(2, N_MAX_ENTITIES, ac.policy.creep_gru_dim) * 0.3
    brh = torch.randn(2, ac.policy.room_gru_dim) * 0.2
    bch = torch.randn(2, N_MAX_ENTITIES, ac.policy.creep_gru_dim) * 0.2

    st_direct = evaluate_ppo_chunk(ac, c0, rh0, ch0, temps, cfg, bc_anchor=bc, bc_init_room_h=brh, bc_init_creep_h=bch)
    st_direct.total_loss.backward()
    grad_direct = {k: p.grad.detach().clone() for k, p in ac.named_parameters() if p.grad is not None}
    ac.zero_grad(set_to_none=True)

    ref = compute_bc_ref_chunk(bc, c0, brh, bch, temps, ac.part_costs, device=device)
    st_cached = evaluate_ppo_chunk(ac, c0, rh0, ch0, temps, cfg, bc_ref=ref)
    st_cached.total_loss.backward()
    grad_cached = {k: p.grad.detach().clone() for k, p in ac.named_parameters() if p.grad is not None}

    for a, b in [(st_direct.total_loss, st_cached.total_loss), (st_direct.pg_loss, st_cached.pg_loss), (st_direct.vf_loss, st_cached.vf_loss), (st_direct.entropy, st_cached.entropy), (st_direct.kl_bc, st_cached.kl_bc), (st_direct.approx_kl, st_cached.approx_kl), (st_direct.max_ratio_err, st_cached.max_ratio_err)]:
        assert torch.allclose(a, b, atol=1e-5), f"{a} != {b}"
    assert torch.allclose(ref.last_room_h, st_direct.bc_last_room_h, atol=1e-5)
    assert torch.allclose(ref.last_creep_h, st_direct.bc_last_creep_h, atol=1e-5)
    assert grad_direct.keys() == grad_cached.keys()
    for k in grad_direct:
        assert torch.allclose(grad_direct[k], grad_cached[k], atol=1e-5, rtol=0.0), f"梯度 {k} 差异过大"


def test_amp_bf16_autocast_finite_and_aligned_with_fp32():
    device = torch.device("cpu")
    ac, bc = _make_models(41)
    data = _build_rollout_data(ac, bsz=2, t_len=4, seed=90, device=device)
    temps = HeadTemps()
    chunk = {k: torch.from_numpy(v) for k, v in data.items()}
    rh0, ch0 = ac.init_hidden(2, N_MAX_ENTITIES, device)

    st_fp32 = evaluate_ppo_chunk(ac, chunk, rh0, ch0, temps, PPOConfig(kl_bc_coef=0.08, amp_bf16=False), bc_anchor=bc)
    st_fp32.total_loss.backward()
    g_fp32 = torch.cat([p.grad.detach().flatten() for p in ac.parameters() if p.grad is not None])
    ac.zero_grad(set_to_none=True)

    st_bf16 = evaluate_ppo_chunk(ac, chunk, rh0, ch0, temps, PPOConfig(kl_bc_coef=0.08, amp_bf16=True), bc_anchor=bc)
    for t in (st_bf16.total_loss, st_bf16.pg_loss, st_bf16.vf_loss, st_bf16.entropy, st_bf16.kl_bc):
        assert torch.isfinite(t), "bf16 损失出现 NaN/Inf"
    assert st_bf16.kl_bc.dtype == torch.float32 and st_bf16.pg_loss.dtype == torch.float32 and st_bf16.vf_loss.dtype == torch.float32
    assert 0.0 <= float(st_bf16.max_ratio_err.item()) < 1.0
    st_bf16.total_loss.backward()
    g_bf16 = torch.cat([p.grad.detach().flatten() for p in ac.parameters() if p.grad is not None])
    assert torch.isfinite(g_bf16).all(), "bf16 梯度出现 NaN/Inf"
    cos = torch.nn.functional.cosine_similarity(g_fp32, g_bf16, dim=0)
    assert float(cos.item()) > 0.98, f"bf16 与 fp32 梯度方向偏离: cos={cos.item()}"


def test_boundary_no_actor_no_kl_and_target_kl_early_stop(monkeypatch):
    device = torch.device("cpu")
    ac, bc = _make_models(51)
    data = _build_rollout_data(ac, bsz=2, t_len=8, seed=110, device=device)
    irh, ich = ac.init_hidden(2, N_MAX_ENTITIES, device)
    temps = HeadTemps()
    opt = torch.optim.AdamW(ac.parameters(), lr=1e-4)

    # 1) actor_enabled=False 且 bc_anchor 非空、kl_bc_coef>0：绝不触碰 bc_ref 预计算
    import zero.ppo_loss as pl

    def _forbid_bc(*a, **kw):
        raise AssertionError("非 actor 或 kl_bc=0 路径不应计算 bc_anchor 参考")

    monkeypatch.setattr(pl, "compute_bc_ref_chunk", _forbid_bc)
    monkeypatch.setattr(tp, "compute_bc_ref_chunk", _forbid_bc)
    st_warm = tp._run_ppo_update(ac, opt, data, irh, ich, temps, PPOConfig(chunk_len=4, update_epochs=2, kl_bc_coef=0.1), device, bc_anchor=bc, actor_enabled=False)
    assert st_warm["kl_bc"] == 0.0 and np.isfinite(st_warm["vf"])

    # 2) kl_bc_coef=0 且 actor_enabled=True：同样不计算 bc_ref
    st_nokl = tp._run_ppo_update(ac, opt, data, irh, ich, temps, PPOConfig(chunk_len=4, update_epochs=2, kl_bc_coef=0.0), device, bc_anchor=bc, actor_enabled=True)
    assert st_nokl["kl_bc"] == 0.0

    # 3) target_kl 极小时中途早停，随后再次正常更新无残留状态
    monkeypatch.undo()
    calls = {"n": 0}
    orig_eval = tp.evaluate_ppo_chunk

    def _count_eval(*a, **kw):
        calls["n"] += 1
        return orig_eval(*a, **kw)

    monkeypatch.setattr(tp, "evaluate_ppo_chunk", _count_eval)
    st_early = tp._run_ppo_update(ac, opt, data, irh, ich, temps, PPOConfig(chunk_len=4, update_epochs=4, kl_bc_coef=0.1, target_kl=1e-7), device, bc_anchor=bc, actor_enabled=True)
    assert calls["n"] < 8, f"target_kl 早停未生效: 调用了 {calls['n']} 次 chunk"
    assert np.isfinite(st_early["pg"])
    st_after = tp._run_ppo_update(ac, opt, data, irh, ich, temps, PPOConfig(chunk_len=4, update_epochs=2, kl_bc_coef=0.1, target_kl=0.0), device, bc_anchor=bc, actor_enabled=True)
    assert np.isfinite(st_after["pg"])


def test_review_body_temp_only_overrides_body_head():
    temps = tp.build_head_temps("0.8,0.6,0.7,0.25,0.6", body_temp=0.05)
    assert temps.body == pytest.approx(0.05)
    assert temps.spawn_dir == pytest.approx(0.25)
    assert temps.spawn_ptr == pytest.approx(0.25)
    assert temps.spawn_op == pytest.approx(0.6)
    assert temps.tower == pytest.approx(0.6)
    t_default = tp.build_head_temps("0.8,0.6,0.7,0.25,0.6", body_temp=None)
    assert t_default.body == pytest.approx(0.25)


def test_review_head_entropy_mean_not_diluted_by_inactive_chunks():
    device = torch.device("cpu")
    ac, _ = _make_models(61)
    data = _build_rollout_data(ac, bsz=2, t_len=8, seed=130, device=device)
    # chunk 1 (t=4..8) 令 tower_ptr 完全非活跃（tw_valid 全 False 或 tw_pt_mask 单候选），chunk 0 保持活跃
    for t in range(4, 8):
        data["tw_valid"][:, t] = False
        data["act_tower_ptr"][:, t] = False
    irh, ich = ac.init_hidden(2, N_MAX_ENTITIES, device)
    temps = HeadTemps()
    cfg = PPOConfig(chunk_len=4, update_epochs=1, kl_bc_coef=0.0, target_kl=0.0)
    opt = torch.optim.SGD(ac.parameters(), lr=0.0)  # lr=0 保证逐 chunk 重算时权重不变，可直接对照解析期望
    out = tp._run_ppo_update(ac, opt, data, irh, ich, temps, cfg, device, bc_anchor=None, actor_enabled=True)

    c0 = _slice_chunk(data, 0, 4)
    c1 = _slice_chunk(data, 4, 8)
    with torch.no_grad():
        s0 = evaluate_ppo_chunk(ac, c0, irh, ich, temps, cfg)
        s1 = evaluate_ppo_chunk(ac, c1, s0.last_room_h, s0.last_creep_h, temps, cfg)
    t_idx = PPO_HEAD_NAMES.index("tower_ptr")
    assert bool(s0.head_ent_active[t_idx]) and not bool(s1.head_ent_active[t_idx])
    expected_tower = float(s0.head_ents[t_idx].item())
    assert out["ent_tower_ptr"] == pytest.approx(expected_tower, abs=1e-5)
    # 同时校验全体头均值不被空 chunk 稀释（汇总活跃权重平均）
    vals = []
    cnts = []
    for s in (s0, s1):
        vals.append(s.head_ents.numpy())
        cnts.append(s.head_ent_active.numpy().astype(np.float32))
    v = np.stack(vals)
    c = np.stack(cnts)
    mean_expected = (v * c).sum(axis=0) / np.maximum(c.sum(axis=0), 1.0)
    for i, name in enumerate(PPO_HEAD_NAMES):
        assert out[f"ent_{name}"] == pytest.approx(float(mean_expected[i]), abs=1e-5)


def test_review_bootstrap_seeds_dedup_and_force_skip(tmp_path: Path, monkeypatch):
    assert rbd.parse_bootstrap_seeds("5,5,2") == [5, 2]
    assert rbd.parse_bootstrap_seeds(" 25 , 3,25 ") == [25, 3]
    with pytest.raises(ValueError):
        rbd.parse_bootstrap_seeds("1001")
    with pytest.raises(ValueError):
        rbd.parse_bootstrap_seeds("0")

    # 预置合法的 seed_5.npz 与损坏的 seed_2.npz
    np.savez(tmp_path / "seed_5.npz", seed=np.array(5), num_ticks=np.array(120))
    (tmp_path / "seed_2.npz").write_bytes(b"corrupted npz payload")
    assert rbd.is_valid_bootstrap_npz(tmp_path / "seed_5.npz")
    assert not rbd.is_valid_bootstrap_npz(tmp_path / "seed_2.npz")
    assert not rbd.is_valid_bootstrap_npz(tmp_path / "seed_99.npz")

    calls: list[int] = []

    def _fake_record(seed: int, out_dir: Path | str, *a: Any, **kw: Any) -> dict[str, Any]:
        calls.append(int(seed))
        p = Path(out_dir) / f"seed_{seed}.npz"
        np.savez(p, seed=np.array(seed), num_ticks=np.array(120))
        return {
            "seed": int(seed), "status": "ok", "ticks": 120, "endTick": 120, "maxRcl": 2, "tRcl2": 100,
            "cumE": 100, "illegalIntents": 0, "spawnPos": 10, "skippedLabels": [], "hitRate": 1.0,
            "bodyTokenHitRate": 1.0, "sizeBytes": p.stat().st_size, "wallSeconds": 0.01, "npzPath": str(p),
        }

    monkeypatch.setattr(rbd, "record_bootstrap_episode", _fake_record)
    rbd.main(["--seeds", "5,5,2,2", "--out-dir", str(tmp_path), "--workers", "1"])
    assert sorted(calls) == [2], f"默认应跳过合法 seed_5 并去重，实际录制: {calls}"

    calls.clear()
    rbd.main(["--seeds", "5,5,2", "--out-dir", str(tmp_path), "--workers", "2", "--force"])
    assert sorted(calls) == [2, 5], f"--force 应对去重后的全部种子强制重录，实际录制: {calls}"
