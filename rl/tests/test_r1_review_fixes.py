"""R1 独立代码复审 P1~P3 修复回归测试（纯单测，零训练）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bridge.codec import CreepAction, StructuredActions, decode_actions_to_intents
from bridge.audit import AuditReport, audit_teacher_intents_tick
from bridge.paths import repo_root
from zero.learner_bc import load_model_from_checkpoint
from zero.mask import compute_action_masks
from zero.obs import encode_observation
from zero.pathfinder import PathCache, obstacle_and_road_sets
from zero.reward import RewardConfig, RewardTracker
from zero.schema import (
    ACTIVE_WORK_COUNT_COL,
    BODY_PARTS,
    NUM_ENTITY_KINDS,
    NUM_STRUCTURES,
    SPAWNING_FLAG_COL,
    STRUCTURE_TO_IDX,
    WORK_OP_TO_IDX,
    structure_has_construction_cost,
)


def test_obstacle_sets_include_own_obstacle_site_and_foreign_private_rampart():
    snap = {
        "userId": "u1",
        "structures": [
            {"id": "st_r1", "type": "rampart", "x": 10, "y": 10, "user": "u2", "isPublic": False},
            {"id": "st_r2", "type": "rampart", "x": 11, "y": 10, "user": "u2", "isPublic": True},
            {"id": "st_r3", "type": "rampart", "x": 12, "y": 10, "user": "u1", "isPublic": False},
            {"id": "st_road", "type": "road", "x": 13, "y": 10, "user": "u1"},
        ],
        "constructionSites": [
            {"id": "cs1", "structureType": "extension", "x": 14, "y": 10, "user": "u1"},
            {"id": "cs2", "structureType": "extension", "x": 15, "y": 10, "user": "u2"},
        ],
        "sources": [], "controller": None, "minerals": [],
    }
    blocked, roads = obstacle_and_road_sets(snap, "u1")
    assert (10, 10) in blocked, "敌方非公共 rampart（城墙）应禁行"
    assert (11, 10) not in blocked, "公共 rampart 不应禁行"
    assert (12, 10) not in blocked, "己方 rampart 不应禁行"
    assert (14, 10) in blocked, "己方障碍类型工地应禁行"
    assert (15, 10) not in blocked, "非己方工地不应按己方工地规则禁行"
    assert (13, 10) in roads and (13, 10) not in blocked

    # 在线 PathFinder 绕过己方工地与敌方私属城墙到达目标
    pc = PathCache("0" * 2500)
    pos = (13, 15)
    goal = (10, 8)
    for t in range(40):
        d = pc.direction("c1", pos, "g", goal, 1, blocked, set(), tick=t)
        if d == 0:
            break
        from zero.schema import DIR_OFFSETS
        dx, dy = DIR_OFFSETS[d]
        nxt = (pos[0] + dx, pos[1] + dy)
        assert nxt not in blocked
        pos = nxt
    assert max(abs(pos[0] - goal[0]), abs(pos[1] - goal[1])) <= 1


def test_pathcache_stuck_same_position_forces_repath_and_fatigue_safe():
    pc = PathCache("0" * 2500)
    pos = (10, 10)
    goal = (25, 10)
    d1 = pc.direction("c1", pos, "g", goal, 1, set(), set(), tick=0)
    assert d1 > 0
    assert pc.stats["repath"] == 1 and pc.stats["cache_hit"] == 0
    # 上一 tick 返回了非零移动方向但本 tick 坐标仍在原位（且缓存本身仍看似有效）-> 必须强制走 S4 重算而非 cache_hit
    d2 = pc.direction("c1", pos, "g", goal, 1, set(), set(), tick=1)
    assert d2 > 0
    assert pc.stats["repath"] >= 2, "同格未推进必须触发强制重算"
    assert pc.stats["cache_hit"] == 0, "移动失败时不得沿用旧缓存命中"
    # 当 creep 正常推进到新位置时，缓存仍可正常命中
    from zero.schema import DIR_OFFSETS
    dx, dy = DIR_OFFSETS[d2]
    new_pos = (pos[0] + dx, pos[1] + dy)
    d3 = pc.direction("c1", new_pos, "g", goal, 1, set(), set(), tick=2)
    assert pc.stats["cache_hit"] == 1 or pc.stats["repath"] >= 3

    # fatigue > 0 时 codec 不调用 direction，不污染卡死检测
    snap = {
        "room": "W1N1", "tick": 5, "userId": "u1",
        "creeps": [{"id": "c9", "user": "u1", "x": 10, "y": 10, "energy": 0, "storeCapacity": 50, "fatigue": 5, "body": [{"type": "move", "hits": 100}]}],
        "structures": [], "constructionSites": [], "sources": [{"id": "s", "x": 30, "y": 10, "energy": 1000, "energyCapacity": 3000}],
        "controller": None, "resources": [], "tombstones": [], "ruins": [], "minerals": [],
    }
    obs = encode_observation(snap, "0" * 2500)
    pc2 = PathCache("0" * 2500)
    sidx = obs.entity_id_to_idx["s"]
    act = StructuredActions(creeps={"c9": CreepAction(move_target=sidx + 1)})
    it = decode_actions_to_intents(act, snap, obs, path_cache=pc2)
    assert "move" not in it.get("c9", {})
    assert "c9" not in pc2.entries


def test_dismantle_online_and_backfill_match_krebs_rules():
    assert structure_has_construction_cost("road")
    su = WORK_OP_TO_IDX["suicide"]
    dm = WORK_OP_TO_IDX["dismantle"]

    # 在线 mask.py：非道路外，road 只要 structure_has_construction_cost 且 hits>0 且 dist<=1 同样允许 dismantle
    tstr = "0" * 2500
    snap = {
        "room": "W1N1", "tick": 3, "userId": "u1",
        "creeps": [{"id": "c1", "user": "u1", "x": 10, "y": 10, "energy": 0, "storeCapacity": 50, "fatigue": 0, "ttl": 1000, "hits": 100, "hitsMax": 100, "body": [{"type": "work", "hits": 100}]}],
        "structures": [{"id": "rd", "type": "road", "x": 11, "y": 10, "user": "u1", "hits": 100, "hitsMax": 5000}],
        "constructionSites": [], "sources": [], "controller": {"id": "ctl", "x": 30, "y": 30, "level": 1, "user": "u1", "progress": 0, "progressTotal": 200},
        "resources": [], "tombstones": [], "ruins": [], "minerals": [], "energyAvailable": 300, "energyCapacityAvailable": 300,
    }
    obs = encode_observation(snap, tstr)
    m = compute_action_masks(snap, tstr, obs)
    assert bool(m.creep_work["c1"][dm]) and bool(m.creep_target["c1"][dm, obs.entity_id_to_idx["rd"]])

    # 离线回填：孵化中 creep 即使有 WORK 且紧邻建筑，dismantle 也必须为 False；非孵化且贴 road 时 dismantle 为 True
    from zero.mask import backfill_legacy_work_masks
    from zero.schema import N_MAX_ENTITIES
    t, n = 1, N_MAX_ENTITIES
    ents = np.zeros((t, n, 59), dtype=np.float32)
    em = np.zeros((t, n), dtype=bool)
    xy = np.zeros((t, n, 2), dtype=np.int64)
    myc = np.zeros((t, n), dtype=bool)
    # slot 0 孵化中带 WORK 靠近 slot 4 spawn；slot 1 非孵化带 WORK 靠近 slot 4 spawn；slot 2 非孵化带 WORK 靠近 slot 5 road
    for s, (sp, x, y) in enumerate([(True, 10, 10), (False, 11, 10), (False, 20, 20)]):
        ents[0, s, 0] = 1.0  # creep
        ents[0, s, SPAWNING_FLAG_COL] = 1.0 if sp else 0.0
        ents[0, s, ACTIVE_WORK_COUNT_COL] = 0.04
        em[0, s] = True
        xy[0, s] = (x, y)
        myc[0, s] = True
    ents[0, 4, 1] = 1.0  # structure spawn
    ents[0, 4, NUM_ENTITY_KINDS + STRUCTURE_TO_IDX["spawn"]] = 1.0
    ents[0, 4, 30] = 1.0
    em[0, 4] = True
    xy[0, 4] = (10, 10)
    ents[0, 5, 1] = 1.0  # structure road
    ents[0, 5, NUM_ENTITY_KINDS + STRUCTURE_TO_IDX["road"]] = 1.0
    ents[0, 5, 30] = 1.0
    em[0, 5] = True
    xy[0, 5] = (21, 20)
    wk_m = np.zeros((t, n, 14), dtype=bool)
    wk_m[:, :, 0] = True
    act = np.zeros((t, n), dtype=bool)
    act[0, :3] = True
    backfill_legacy_work_masks(wk_m, act, ents, em, xy, myc, t)
    assert not bool(wk_m[0, 0, dm]), "孵化中 creep 的 dismantle 必须为 False"
    assert bool(wk_m[0, 1, dm]), "非孵化带 WORK 贴可拆建筑 dismantle 应为 True"
    assert bool(wk_m[0, 2, dm]), "贴 road 的 dismantle 应为 True"
    assert bool(wk_m[0, 1, su])


def test_reward_harvest_bonus_capped_and_stagnation_triggers():
    cfg = RewardConfig(harvest_bonus_cap=200.0, stagnation_ticks=20)
    base = {
        "room": "W1N1", "tick": 0, "userId": "u1",
        "creeps": [{"id": "c1", "user": "u1", "x": 11, "y": 10, "energy": 0, "storeCapacity": 50, "fatigue": 0, "ttl": 1000, "body": [{"type": "work", "hits": 100}, {"type": "carry", "hits": 100}, {"type": "move", "hits": 100}], "hits": 300, "hitsMax": 300}],
        "structures": [], "constructionSites": [],
        "sources": [{"id": "s1", "x": 10, "y": 10, "energy": 3000, "energyCapacity": 3000}],
        "controller": {"id": "ctl", "x": 40, "y": 40, "level": 1, "user": "u1", "progress": 0, "progressTotal": 200},
        "resources": [], "tombstones": [], "ruins": [], "minerals": [], "energyAvailable": 300, "energyCapacityAvailable": 300,
    }
    tracker = RewardTracker(cfg)
    tracker.reset(base)
    early_bonus_seen = False
    stagnated_seen = False
    last_info = None
    for t in range(1, 1200):
        # 奇数 tick 采走 10 能量，偶数 tick 源再生 10 能量：源净能量回到原位，形成无限采能循环
        en = 2990 if t % 2 == 1 else 3000
        snap = dict(base, tick=t, sources=[{"id": "s1", "x": 10, "y": 10, "energy": en, "energyCapacity": 3000}])
        info = tracker.step(snap, env_done=False, env_passed=False)
        if t <= 5 and info.main_reward > cfg.tick_penalty:
            early_bonus_seen = True
        if info.stagnated and info.terminated and not info.truncated:
            stagnated_seen = True
            last_info = info
            break
        last_info = info
    assert early_bonus_seen, "达到上限前采能奖励仍应正常发放"
    assert stagnated_seen, "持续采能但不升控制器必须触发 stagnation_ticks 早停截断"
    max_harvest_bonus = cfg.w_harvest_bonus * cfg.harvest_bonus_cap
    assert tracker.ep_main_return <= max_harvest_bonus + 1e-6, f"采能主奖励累计超过硬上限: {tracker.ep_main_return} > {max_harvest_bonus}"


def test_audit_suicide_without_target_id():
    tstr = "0" * 2500
    snap = {
        "room": "W1N1", "tick": 5, "userId": "u1",
        "creeps": [{"id": "c1", "user": "u1", "x": 10, "y": 10, "energy": 0, "storeCapacity": 50, "fatigue": 0, "ttl": 1000, "body": [{"type": "move", "hits": 100}], "hits": 100, "hitsMax": 100}],
        "structures": [], "constructionSites": [], "sources": [], "controller": {"id": "ctl", "x": 30, "y": 30, "level": 1, "user": "u1", "progress": 0, "progressTotal": 200},
        "resources": [], "tombstones": [], "ruins": [], "minerals": [], "energyAvailable": 300, "energyCapacityAvailable": 300,
    }
    rep = AuditReport()
    out = audit_teacher_intents_tick(rep, 5, snap, tstr, {"c1": {"suicide": {}}})
    su = WORK_OP_TO_IDX["suicide"]
    assert rep.head_totals.get("creep.suicide") == 1
    assert rep.head_hits.get("creep.suicide") == 1 and not rep.head_misses.get("creep.suicide", 0)
    assert out.creeps["c1"].work_op == su


def test_default_checkpoint_loads_in_all_entrypoints():
    ckpt = repo_root() / "checkpoints" / "m1_bc_best.pt"
    assert ckpt.exists()
    from scripts.train_ppo import ZeroActorCritic
    device = torch.device("cpu")
    policy, meta = load_model_from_checkpoint(str(ckpt), device)
    bc_anchor, _ = load_model_from_checkpoint(str(ckpt), device)
    assert policy is not None and bc_anchor is not None
    # train_ppo.py 与 build_report.py 默认参数均指向该文件，且核心加载路径就是 load_model_from_checkpoint
    import inspect
    import scripts.train_ppo as tp
    import scripts.build_report as br
    src_tp = inspect.getsource(tp.main)
    src_br = inspect.getsource(br.main)
    assert '"--init-ckpt", default="checkpoints/m1_bc_best.pt"' in src_tp
    assert '"--ckpt", default="checkpoints/m1_bc_best.pt"' in src_br

    # 跑一次 ZeroActorCritic 前向确认 PPO 包装结构兼容
    ac = ZeroActorCritic(policy=policy)
    ac.eval()
    from tests.test_ppo import _make_synthetic_obs_batch
    obs_np = _make_synthetic_obs_batch(bsz=2, seed=7)
    rh, ch = ac.init_hidden(2, obs_np["entities"].shape[1], device)
    act_np, rec_np, vals, rh2, ch2 = ac.act_batch(obs_np, rh, ch, torch.zeros(2, dtype=torch.bool), __import__("zero.ppo_body", fromlist=["HeadTemps"]).HeadTemps(), device)
    assert np.isfinite(vals).all()
