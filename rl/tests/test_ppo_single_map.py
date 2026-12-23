"""单图种子与从零初始化 PPO 入口的先败后通行为测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bridge.vec_env import pack_obs_and_masks
from zero.mask import compute_action_masks
from zero.model import ScreepsZeroNet
from zero.obs import encode_observation
from zero.ppo_actor import HeadTemps, ZeroActorCritic
from zero.ppo_loss import PPOConfig, RolloutBuffer
from zero.schema import MAX_TICKS, N_MAX_ENTITIES, ROOM_SIZE
from scripts import train_ppo as tp

RL_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_obs_batch(bsz: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    terrain = "0" * (ROOM_SIZE * ROOM_SIZE)
    packed_list = []
    for b in range(bsz):
        creep = {
            "id": f"c{b}", "user": "u1", "x": 12, "y": 11, "hits": 400, "hitsMax": 400,
            "energy": 50, "storeCapacity": 100, "ttl": 1400, "fatigue": 0, "spawning": False,
            "body": [{"type": p, "hits": 100} for p in ("work", "carry", "move", "move")],
        }
        snap = {
            "tick": 10 + b,
            "room": "E1S1",
            "userId": "u1",
            "energyAvailable": 300,
            "energyCapacityAvailable": 300,
            "controller": {
                "id": "ctrl1", "x": 20, "y": 20, "user": "u1", "level": 1,
                "progress": 100, "progressTotal": 200,
            },
            "sources": [{"id": "src1", "x": 10, "y": 10, "energy": 3000, "energyCapacity": 3000}],
            "minerals": [],
            "structures": [{
                "id": f"sp{b}", "type": "spawn", "x": 25, "y": 25, "user": "u1",
                "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300,
            }],
            "constructionSites": [],
            "creeps": [creep],
            "resources": [],
            "tombstones": [],
            "ruins": [],
        }
        obs = encode_observation(snap, terrain)
        masks = compute_action_masks(snap, terrain, obs)
        packed_list.append(pack_obs_and_masks(snap, obs, masks, {f"c{b}": int(rng.integers(1, 4))}))
    return {k: np.stack([p[k] for p in packed_list], axis=0) for k in packed_list[0]}


def _make_rollout(ac: ZeroActorCritic, bsz: int = 2, t_len: int = 4, device: torch.device = torch.device("cpu")):
    temps = HeadTemps(move=1.0, work=1.0, creep_ptr=1.0, spawn_op=1.0, spawn_dir=1.0, body=1.0, build_type=1.0, build_xy=1.0, remove=1.0)
    buf = RolloutBuffer(rollout_len=t_len, num_envs=bsz)
    rh, ch = ac.init_hidden(bsz, N_MAX_ENTITIES, device)
    irh, ich = rh.clone(), ch.clone()
    for t in range(t_len):
        obs_np = _synthetic_obs_batch(bsz, seed=10 + t)
        rm = np.zeros((bsz,), dtype=bool)
        act_np, rec_np, vals, rh, ch = ac.act_batch(obs_np, rh, ch, torch.zeros(bsz, dtype=torch.bool), temps, device)
        buf.add(t, obs_np, act_np, rec_np, rm, np.full(bsz, 0.5, dtype=np.float32), vals, np.zeros(bsz, bool), np.zeros(bsz, bool), np.zeros(bsz, np.float32))
    last_v = ac.value_only(obs_np, rh, ch, torch.zeros(bsz, dtype=torch.bool), device)
    return buf.finalize(last_v, gamma=0.99, gae_lambda=0.95), irh, ich, temps


def test_seed_list_parsing_rejects_out_of_pool_and_keeps_order():
    assert tp.parse_train_seeds("") == []
    assert tp.parse_val_seeds("") == []
    assert tp.parse_train_seeds("25") == [25]
    assert tp.parse_val_seeds("25") == [25]
    assert tp.parse_train_seeds("25, 7,25,12,7") == [25, 7, 12]
    assert tp.parse_val_seeds("25,25,999") == [25, 999]

    for bad in ("500", "501", "1001", "0", "-1", "25,500", "abc"):
        with pytest.raises(ValueError):
            tp.parse_train_seeds(bad)
    for bad in ("1000", "1001", "0", "-1", "25,1000"):
        with pytest.raises(ValueError):
            tp.parse_val_seeds(bad)


def test_validate_ppo_best_out_blocks_default_baseline_on_custom_seeds():
    default_rel = Path("checkpoints/m2_ppo_best.pt")
    default_abs = (RL_ROOT / "checkpoints" / "m2_ppo_best.pt").resolve()

    with pytest.raises(ValueError):
        tp.validate_ppo_best_out(default_rel, RL_ROOT, custom_seeds=True)
    with pytest.raises(ValueError):
        tp.validate_ppo_best_out(default_abs, RL_ROOT, custom_seeds=True)
    with pytest.raises(ValueError):
        tp.validate_ppo_best_out(Path("checkpoints/../checkpoints/m2_ppo_best.pt"), RL_ROOT, custom_seeds=True)

    tp.validate_ppo_best_out(Path("data/runs/ppo_s25/best.pt"), RL_ROOT, custom_seeds=True)
    tp.validate_ppo_best_out(RL_ROOT / "data" / "runs" / "ppo_s25" / "best.pt", RL_ROOT, custom_seeds=True)
    tp.validate_ppo_best_out(default_rel, RL_ROOT, custom_seeds=False)


def test_build_policy_and_anchor_from_scratch_and_default_bc(tmp_path: Path):
    device = torch.device("cpu")
    torch.manual_seed(11)
    p_none, a_none = tp.build_policy_and_anchor("none", tmp_path, device)
    torch.manual_seed(22)
    p_upper, a_upper = tp.build_policy_and_anchor("NONE", tmp_path, device)
    p_empty, a_empty = tp.build_policy_and_anchor("", tmp_path, device)
    assert isinstance(p_none, ScreepsZeroNet) and isinstance(p_upper, ScreepsZeroNet) and isinstance(p_empty, ScreepsZeroNet)
    assert a_none is None and a_upper is None and a_empty is None
    assert p_none is not p_upper
    assert not all(torch.equal(v1, v2) for v1, v2 in zip(p_none.state_dict().values(), p_upper.state_dict().values()))

    p_bc, a_bc = tp.build_policy_and_anchor("checkpoints/m1_bc_best.pt", RL_ROOT, device)
    assert isinstance(p_bc, ScreepsZeroNet) and isinstance(a_bc, ScreepsZeroNet)
    assert not any(param.requires_grad for param in a_bc.parameters())
    for (k1, v1), (k2, v2) in zip(p_bc.state_dict().items(), a_bc.state_dict().items()):
        assert k1 == k2 and torch.allclose(v1.float(), v2.float(), atol=1e-4)


def test_from_scratch_ppo_update_actor_and_critic_warmup_no_anchor():
    torch.manual_seed(7)
    device = torch.device("cpu")
    policy = ScreepsZeroNet().to(device)
    ac = ZeroActorCritic(policy=policy).to(device)
    ac.disable_dropout()
    ac.eval()
    opt = torch.optim.AdamW(
        [
            {"params": list(ac.policy.parameters()), "lr": 3e-4},
            {"params": list(ac.value_head.parameters()), "lr": 5e-4},
        ]
    )
    data, irh, ich, temps = _make_rollout(ac, bsz=2, t_len=4, device=device)
    before = {k: p.detach().clone() for k, p in ac.policy.named_parameters()}

    cfg = PPOConfig(chunk_len=2, update_epochs=2, kl_bc_coef=0.0, target_kl=0.0)
    stats = tp._run_ppo_update(ac, opt, data, irh, ich, temps, cfg, device, bc_anchor=None, actor_enabled=True)
    assert stats["kl_bc"] == 0.0
    assert all(np.isfinite(v) for v in stats.values())
    changed = sum(1 for k, p in ac.policy.named_parameters() if not torch.equal(p.detach(), before[k]))
    assert changed > 0, "从零纯 PPO 更新后策略参数必须发生真实梯度变化"

    warm_stats = tp._run_ppo_update(
        ac, opt, data, irh, ich, temps, cfg, device, bc_anchor=None, actor_enabled=False
    )
    assert warm_stats["kl_bc"] == 0.0 and np.isfinite(warm_stats["vf"])


def test_eval_and_save_forwards_eval_max_ticks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    captured: list[dict] = []

    def _fake_eval(ckpt_path: str, seeds: list[int], **kwargs):
        captured.append(kwargs)
        return [{
            "seed": seeds[0], "maxRcl": 1, "tRcl2": None, "tRcl3": None,
            "steadyPassed": False, "endCumulativeEnergy": 1234, "endCreepCount": 3,
            "actionCounts": {"spawnCreate": 1, "spawnRecycle": 0, "buildSite": 0, "dismantle": 0},
        }]

    monkeypatch.setattr(tp, "evaluate_seeds_parallel", _fake_eval)
    ac = ZeroActorCritic()
    init_key = (-1, -1, -1e9, -1, -1e9)
    summary, _, improved = tp._eval_and_save(
        ac, [25], tmp_path / "best.pt", tmp_path / "tmp.pt", 1, (0.0,) * 5, init_key, {}, eval_max_ticks=2500
    )
    assert improved and summary["count"] == 1
    assert captured[-1]["max_ticks"] == 2500

    tp._eval_and_save(
        ac, [25], tmp_path / "best.pt", tmp_path / "tmp.pt", 1, (0.0,) * 5, (-1, -1, -1e9, -1, -1e9), {}
    )
    assert captured[-1]["max_ticks"] == MAX_TICKS
