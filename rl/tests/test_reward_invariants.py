"""Gate ⑤ 奖励与终局状态机红线反例不变量测试（纯状态快照驱动，无引擎/无 mock 逻辑）。"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch

from zero.reward import EpisodePhase, RewardConfig, RewardTracker


def _creep(cid: str, x: int, y: int, energy: int = 0, cap: int = 50, user: str = "u1") -> dict[str, Any]:
    return {
        "id": cid, "name": cid, "user": user, "x": x, "y": y, "hits": 300, "hitsMax": 300,
        "energy": energy, "storeCapacity": cap, "fatigue": 0, "spawning": False,
        "body": [{"type": "work", "hits": 100}, {"type": "carry", "hits": 100}, {"type": "move", "hits": 100}],
    }


def _snap(
    tick: int,
    creeps: list[dict[str, Any]] | None = None,
    structures: list[dict[str, Any]] | None = None,
    sites: list[dict[str, Any]] | None = None,
    level: int = 1,
    progress: int = 0,
    src_e: float = 3000,
    energy_avail: int = 300,
    resources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    uid = "u1"
    if structures is None:
        structures = [
            {"id": "sp1", "type": "spawn", "x": 25, "y": 25, "user": uid, "hits": 5000, "hitsMax": 5000,
             "energy": energy_avail, "energyCapacity": 300}
        ]
    if creeps is None:
        creeps = [_creep("c1", 15, 12, energy=30)]
    return {
        "room": "W1N1", "tick": tick, "userId": uid,
        "energyAvailable": energy_avail, "energyCapacityAvailable": 300,
        "controller": {"id": "ctl1", "x": 30, "y": 30, "user": uid, "level": level, "progress": progress,
                       "progressTotal": 200 if level == 1 else 45000},
        "sources": [{"id": "src1", "x": 12, "y": 10, "energy": src_e, "energyCapacity": 3000}],
        "minerals": [], "structures": structures, "constructionSites": sites or [],
        "creeps": creeps, "resources": resources or [], "tombstones": [], "ruins": [],
    }


def test_invariant_1_slacking_without_ctrl_progress_never_positive():
    """红线 1：采矿/移动晃悠但控制器增量=0，跑满时间截断或停滞早停总回报均严格 <= 0。"""
    # A) 跑满时间上限（TRUNCATED_HORIZON）
    cfg = RewardConfig()
    tr = RewardTracker(cfg)
    tr.reset(_snap(0, src_e=3000))
    tot = 0.0
    last = None
    for t in range(1, 2001):
        # 周期性抽走源能量模拟持续采矿（源随后部分再生，造成反复采能入账但控制器零增长）
        cycle_pos = t % 100
        src_e = 3000 - cycle_pos * 15 if cycle_pos < 50 else 3000 - (100 - cycle_pos) * 15
        s = _snap(t, src_e=src_e, creeps=[_creep("c1", 14 + (t % 4), 12, energy=30, cap=50)])
        last = tr.step(s, env_done=(t == 2000), env_passed=False)
        tot += last.reward
    assert last is not None and last.phase is EpisodePhase.TRUNCATED_HORIZON
    assert last.truncated is True and last.terminated is False
    assert tot < 0.0, f"摆烂跑满 2000 tick 回报应为严格负，实测 {tot:.4f} (main={tr.ep_main_return:.3f}, shaping={tr.ep_shaping_return:.3f})"

    # B) 停滞早停：不得借截断自举获利，且终局负惩罚使其总回报严格为负
    cfg_s = RewardConfig(stagnation_ticks=120)
    tr_s = RewardTracker(cfg_s)
    tr_s.reset(_snap(0, src_e=3000))
    tot_s = 0.0
    for t in range(1, 500):
        src_e = 3000 - (t % 40) * 5
        info = tr_s.step(_snap(t, src_e=src_e, creeps=[_creep("c1", 14 + (t % 3), 12, energy=20, cap=50)]),
                         env_done=False, env_passed=False)
        tot_s += info.reward
        if info.terminated or info.truncated:
            assert info.terminated is True and info.truncated is False
            assert info.stagnated is True
            assert info.phase is EpisodePhase.TERMINATED_STAGNATION
            break
    assert tot_s < 0.0, f"停滞早停摆烂总回报应 < 0，实测 {tot_s:.4f}"


def test_invariant_2_room_wipe_is_terminated_failure_not_truncated():
    """红线 2：RCL 3 前失去全部母巢（团灭/无恢复）即使引擎 done=False 也必须 terminated=True, truncated=False 且负终奖。"""
    tr = RewardTracker(RewardConfig())
    tr.reset(_snap(0))
    tr.step(_snap(1), env_done=False, env_passed=False)
    # 母巢与全部 creep 消失（pipe.rs 自身在团灭时不会置 done=True）
    wipe_snap = _snap(2, structures=[], creeps=[], energy_avail=0)
    info = tr.step(wipe_snap, env_done=False, env_passed=False)
    assert info.terminated is True and info.truncated is False
    assert info.phase is EpisodePhase.TERMINATED_FAILURE
    assert info.main_reward < 0.0 and info.reward < 0.0


def test_invariant_3_building_extension_not_penalized_vs_direct_feed():
    """红线 3：建 1 座扩展并投入使用的短视野收益，不低于同能耗直灌控制器而被系统性惩罚。"""
    cfg = RewardConfig()

    def run_build_extension() -> float:
        tr = RewardTracker(cfg)
        base = _snap(0, creeps=[_creep("c1", 24, 26, energy=0)], energy_avail=300)
        tr.reset(base)
        tot = 0.0
        for t in range(1, 61):
            # 前 10 tick 采能装填 50 能量，随后放下工地并推满 3000 进度，第 45 tick 落成扩展
            if t < 12:
                s = _snap(t, creeps=[_creep("c1", 24, 26, energy=min(50, t * 5))], src_e=3000 - t * 5)
            elif t < 45:
                prog = int(3000 * (t - 11) / 34)
                s = _snap(t, creeps=[_creep("c1", 26, 26, energy=50)],
                          sites=[{"id": "cs1", "structureType": "extension", "x": 27, "y": 26, "user": "u1",
                                  "progress": prog, "progressTotal": 3000}], src_e=2900)
            else:
                structs = [
                    {"id": "sp1", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300},
                    {"id": "ex1", "type": "extension", "x": 27, "y": 26, "user": "u1", "hits": 1000, "hitsMax": 1000, "energy": 50, "energyCapacity": 50},
                ]
                s = _snap(t, creeps=[_creep("c1", 26, 26, energy=50)], structures=structs, src_e=2900)
            tot += tr.step(s, env_done=False, env_passed=False).reward
        return tot

    def run_direct_feed() -> float:
        tr = RewardTracker(cfg)
        tr.reset(_snap(0, level=2, progress=0, creeps=[_creep("c1", 29, 30, energy=0)], energy_avail=300))
        tot = 0.0
        for t in range(1, 61):
            # 同时间窗内把 3000 能量直灌控制器（RCL 2 进度 0 -> 3000）
            prog = int(3000 * t / 60)
            s = _snap(t, level=2, progress=prog, creeps=[_creep("c1", 29, 30, energy=50)], src_e=2900)
            tot += tr.step(s, env_done=False, env_passed=False).reward
        return tot

    r_ext = run_build_extension()
    r_dir = run_direct_feed()
    assert r_ext >= r_dir * 0.9 - 0.5, f"建扩展收益 {r_ext:.4f} 显著低于同能耗直灌 {r_dir:.4f}"


def _run_level_trajectory(
    t_rcl2: int,
    t_rcl3: int | None,
    end_tick: int,
    end_mode: str,
    max_ctrl_cum: float,
) -> float:
    cfg = RewardConfig()
    tr = RewardTracker(cfg)
    tr.reset(_snap(0, level=1, progress=0, energy_avail=300))
    tot = 0.0
    for t in range(1, end_tick + 1):
        if t_rcl3 is not None and t >= t_rcl3:
            lvl = 3
            prog = int(min(2000, max(0, (t - t_rcl3) * 20)))
        elif t_rcl2 <= t and (t_rcl3 is None or t < t_rcl3):
            lvl = 2
            max_p = max(0.0, max_ctrl_cum - 200.0)
            prog = int(min(max_p, max_p * (t - t_rcl2) / max(1, (t_rcl3 or end_tick) - t_rcl2)))
        else:
            lvl = 1
            p1 = max_ctrl_cum if t_rcl2 <= t else (200.0 * t / max(1, t_rcl2))
            prog = int(max(0, min(200, p1)))
        env_done = t == end_tick
        env_passed = end_mode == "steady_pass" and env_done
        env_steady = True if (end_mode in ("steady_pass", "fake_rcl3") and env_done) else (None if end_mode == "horizon" else False)
        info = tr.step(_snap(t, level=lvl, progress=prog, creeps=[_creep("c1", 29, 30, energy=20)]),
                       env_done=env_done, env_passed=env_passed, env_t_rcl3=(t_rcl3 if (t_rcl3 is not None and t >= t_rcl3) else None),
                       env_steady_evaluated=env_steady)
        tot += info.reward
    return tot


def test_invariant_4_main_goal_monotonic_ordering():
    """红线 4：稳态RCL3(快) > 稳态RCL3(慢) > 假RCL3 > RCL2推进 > 摆烂不升级 > 团灭。"""
    r_fast = _run_level_trajectory(500, 2000, 2300, "steady_pass", 46000)
    r_slow = _run_level_trajectory(800, 7000, 7300, "steady_pass", 46000)
    r_fake = _run_level_trajectory(600, 2500, 2800, "fake_rcl3", 45200)
    r_rcl2 = _run_level_trajectory(500, None, 5000, "horizon", 25000)
    # 摆烂：采能但零控制器增量跑满 2000 tick
    tr = RewardTracker(RewardConfig())
    tr.reset(_snap(0))
    r_slack = 0.0
    for t in range(1, 5001):
        r_slack += tr.step(_snap(t, src_e=3000 - (t % 100) * 10), env_done=(t == 5000), env_passed=False).reward
    # 团灭：短暂推进后第 200 tick 失去全部母巢
    tr_w = RewardTracker(RewardConfig())
    tr_w.reset(_snap(0))
    r_wipe = 0.0
    for t in range(1, 201):
        if t < 200:
            r_wipe += tr_w.step(_snap(t, src_e=3000 - t * 5), env_done=False, env_passed=False).reward
        else:
            r_wipe += tr_w.step(_snap(200, structures=[], creeps=[], energy_avail=0), env_done=False, env_passed=False).reward

    assert r_fast > r_slow, (r_fast, r_slow)
    assert r_slow > r_fake, (r_slow, r_fake)
    assert r_fake > r_rcl2, (r_fake, r_rcl2)
    assert r_rcl2 > r_slack, (r_rcl2, r_slack)
    assert r_slack > r_wipe, (r_slack, r_wipe)


def test_ppo_10_iter_short_smoke_finite_and_healthy_grads():
    """Gate ⑤.3：修复后 PPO 10 轮真实采样/更新链路无 NaN、无维度错配、梯度健康且耗时 < 30 秒。"""
    import time
    from bridge.vec_env import SubprocVecEnv
    from scripts.train_ppo import _collect_rollout, _run_ppo_update
    from zero.ppo_actor import HeadTemps, ZeroActorCritic
    from zero.ppo_loss import PPOConfig
    from zero.reward import RewardConfig
    from zero.schema import N_MAX_ENTITIES

    t0 = time.perf_counter()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    policy = ZeroActorCritic().policy.to(device)
    ac = ZeroActorCritic(policy=policy).to(device)
    ac.disable_dropout()
    ac.eval()
    opt = torch.optim.AdamW(ac.parameters(), lr=1e-4)
    r_cfg = RewardConfig(stagnation_ticks=100)
    temps = HeadTemps(0.8, 0.8, 0.8, 0.6, 0.6, 0.6, 0.6, 0.6, 0.8, 0.8, 0.8, 0.8)
    ppo_cfg = PPOConfig(chunk_len=8, update_epochs=1, gamma=r_cfg.gamma, target_kl=0.0)

    with SubprocVecEnv([2, 3], num_envs=2, max_ticks=400, reward_cfg=r_cfg, rng_seed=7) as vec:
        obs_np = vec.reset(seeds=[2, 3])
        rh, ch = ac.init_hidden(2, N_MAX_ENTITIES, device)
        reset_mask = np.ones((2,), dtype=bool)
        for it in range(10):
            data, irh, ich, obs_np, rh, ch, reset_mask, _ = _collect_rollout(
                ac, vec, obs_np, rh, ch, reset_mask, 16, temps, r_cfg, 0.95, device
            )
            for k in ("advantages", "returns", "old_values"):
                assert np.isfinite(data[k]).all(), f"non-finite {k} at iter {it}"
            stats = _run_ppo_update(ac, opt, data, irh, ich, temps, ppo_cfg, device, actor_enabled=True, adv_norm=True)
            assert all(math.isfinite(v) for v in stats.values()), stats
            gnorm = torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
            assert math.isfinite(float(gnorm.item()))

    assert time.perf_counter() - t0 < 30.0
