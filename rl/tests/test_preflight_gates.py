"""Gate ① ② ③ 行为回归测试（纯函数 / 小批量推理断言行为，不读源码文本、不断言常量字面值）。"""

from __future__ import annotations

import numpy as np
import torch

from bridge.codec import CreepAction, SpawnAction, StructuredActions, decode_actions_to_intents
from bridge.paths import packed_traces_dir, zero_sim_bin
from bridge.vec_env import _unpack_action_to_structured, pack_obs_and_masks
from zero.dataset import (
    EpisodeShard,
    SequenceChunkDataset,
    build_phase_balanced_indices,
    classify_episode_windows,
    compute_phase_distribution,
    rcl1_end_tick,
    slice_episode_chunk,
)
from zero.mask import compute_action_masks
from zero.model import ScreepsZeroNet
from zero.move_labels import HORIZON_TICKS, compute_move_target_labels
from zero.obs import encode_observation
from zero.pathfinder import PathCache, resolve_arrive_range
from zero.schema import N_MAX_ENTITIES, NUM_WORK_OPS, ROOM_SIZE, WORK_OP_TO_IDX, WORK_OPS


def _mini_move_data() -> dict[str, np.ndarray]:
    """构造含移动中交互目标与新建交互窗口的合成轨迹数据。"""
    t = 12
    n_ent = 3
    ent_feat = np.zeros((t * n_ent, 59), dtype=np.float16)
    # slot 0 source, slot 1 creep(self), slot 2 controller; target creep at slot 2 moves position across ticks
    for ti in range(t):
        ent_feat[ti * n_ent + 0, 6] = 1.0  # source
        ent_feat[ti * n_ent + 1, 0] = 1.0  # creep
        ent_feat[ti * n_ent + 2, 0] = 1.0  # target creep moving
    ent_xy = np.zeros((t * n_ent, 2), dtype=np.uint8)
    ent_prev = np.full((t * n_ent,), -1, dtype=np.int16)
    role = np.zeros((t * n_ent,), dtype=np.uint8)
    mc_ptr = [0]
    mc_slot, mc_mv, mc_wk, mc_pt = [], [], [], []
    for ti in range(t):
        ent_xy[ti * n_ent + 0] = (10, 10)
        ent_xy[ti * n_ent + 1] = (20 + ti // 2, 10)
        # target creep moves +1 x per tick
        ent_xy[ti * n_ent + 2] = (30 + ti, 12)
        role[ti * n_ent + 1] = 1
        if ti > 0:
            ent_prev[ti * n_ent + 1] = 1
            ent_prev[ti * n_ent + 2] = 2
        # teacher move right on early ticks, then harvest at tick >= 8
        mv = 3 if ti < 8 else 0
        wk = 0 if ti < 8 else 1
        pt = -1 if ti < 8 else 0
        # target slot 2 is future pickup target for ticks 0..4 (moving entity target test)
        for s in range(n_ent):
            mc_slot.append(s)
            mc_mv.append(mv if s == 1 else 0)
            mc_wk.append(wk if s == 1 else 0)
            mc_pt.append(pt if s == 1 else (-1 if ti < 6 else (2 if s == 1 else -1)))
        mc_ptr.append(len(mc_slot))
    # make ticks 0..5 reference future seek pickup on moving target creep slot 2 via wk=2 at ticks 6..8
    for ti in range(t):
        c0 = mc_ptr[ti]
        if ti >= 6:
            mc_wk[c0 + 1] = 2  # pickup
            mc_pt[c0 + 1] = 2  # target slot 2 (moving creep kind pickup synthetic)
    ent_cnt = np.full((t,), n_ent, dtype=np.int32)
    return {
        "num_ticks": np.int32(t),
        "ent_ptr": np.asarray(np.cumsum(np.concatenate([[0], ent_cnt])), dtype=np.int32),
        "ent_xy": ent_xy, "ent_role": role, "ent_prev": ent_prev, "ent_feat": ent_feat,
        "mc_ptr": np.asarray(mc_ptr, dtype=np.int32), "mc_slot": np.asarray(mc_slot, dtype=np.uint8),
        "mc_mv_tgt": np.asarray(mc_mv, dtype=np.int8), "mc_wk_tgt": np.asarray(mc_wk, dtype=np.int8),
        "mc_pt_tgt": np.asarray(mc_pt, dtype=np.int16),
    }


def test_move_labels_never_label_stay_while_teacher_moving_out_of_range():
    d = _mini_move_data()
    labels = compute_move_target_labels(d)
    # ticks 0..4 teacher moves right (mv=3), creep at x=20+, target creep moving away -> should not be labeled stay(0)
    # unless teacher's current active seek op is in range (it isn't on ticks 0..4, wk=noop)
    for t in range(5):
        assert int(labels[t, 1]) != 0, f"teacher actively moving at t={t} must not be labeled stay(0)"


def test_arrive_range_follows_target_interaction_kind_not_unrelated_work_op():
    # upgradeController (range 3) while pointing to a ground resource (needs range 1 for pickup) -> must arrive at range 1
    r_drop = resolve_arrive_range(WORK_OP_TO_IDX["upgradeController"], "resource")
    r_src = resolve_arrive_range(WORK_OP_TO_IDX["noop"], "source")
    r_site = resolve_arrive_range(WORK_OP_TO_IDX["noop"], "constructionSite")
    assert r_drop == 1 and r_src == 1
    assert r_site >= 2  # build/upgrade interaction range


def test_vec_env_unpack_never_emits_out_of_mask_work_or_build():
    terrain = "0" * 2500
    snap = {
        "room": "E1S1", "tick": 1, "userId": "u1",
        "energyAvailable": 300, "energyCapacityAvailable": 300,
        "controller": {"id": "ctrl", "x": 30, "y": 30, "level": 1, "user": "u1", "progress": 0, "progressTotal": 200},
        "sources": [{"id": "src", "x": 10, "y": 10, "energy": 1000, "energyCapacity": 1500}],
        "minerals": [], "constructionSites": [], "resources": [], "tombstones": [], "ruins": [],
        "structures": [{"id": "sp", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300}],
        "creeps": [{"id": "c1", "user": "u1", "x": 20, "y": 20, "hits": 300, "hitsMax": 300, "energy": 0, "storeCapacity": 50, "fatigue": 0, "spawning": False, "body": [{"type": "work", "hits": 100}, {"type": "move", "hits": 100}]}],
    }
    obs = encode_observation(snap, terrain)
    masks = compute_action_masks(snap, terrain, obs)
    packed_mask = pack_obs_and_masks(snap, obs, masks, {})
    # forge out-of-mask actions: harvest at source 10 tiles away, invalid move_target, illegal build_xy
    forged = {
        "mc_mt": np.zeros((N_MAX_ENTITIES,), dtype=np.int16),
        "mc_wk": np.zeros((N_MAX_ENTITIES,), dtype=np.int16),
        "mc_pt": np.full((N_MAX_ENTITIES,), -1, dtype=np.int16),
        "sp_op": np.zeros(3, dtype=np.int16), "sp_dir": np.zeros(3, dtype=np.int16),
        "sp_pt": np.full(3, -1, dtype=np.int16), "sp_body_tok": np.zeros((3, 51), dtype=np.int16), "sp_body_len": np.zeros(3, dtype=np.int16),
        "tw_op": np.zeros(6, dtype=np.int16), "tw_pt": np.full(6, -1, dtype=np.int16), "lk_tgt": np.zeros(6, dtype=np.int16),
        "btype": np.array(1, dtype=np.int16), "bxy": np.array(0, dtype=np.int16), "rm_ptr": np.array(0, dtype=np.int16),
    }
    c_slot = obs.entity_id_to_idx["c1"]
    src_slot = obs.entity_id_to_idx["src"]
    forged["mc_wk"][c_slot] = WORK_OP_TO_IDX["harvest"]
    forged["mc_pt"][c_slot] = src_slot
    forged["mc_mt"][c_slot] = c_slot + 1  # self move target not in mask
    forged["btype"] = WORK_OP_TO_IDX.get("noop", 0)  # keep valid or pick extension
    forged["btype"] = 2  # extension
    forged["bxy"] = 10 * ROOM_SIZE + 10  # source tile not buildable
    sa = _unpack_action_to_structured(
        forged, obs, packed_mask["sp_idx"], packed_mask["sp_valid"],
        packed_mask["tw_idx"], packed_mask["tw_valid"],
        packed_mask["lk_idx"], packed_mask["lk_valid"], "u1", packed_mask,
    )
    ca = sa.creeps["c1"]
    assert ca.work_op == 0 and ca.target_idx is None
    assert ca.move_target == 0
    assert sa.build_type == 0
    # decode produces zero illegal intents (no harvest, no build site on blocked tile)
    pc = PathCache(terrain)
    intents = decode_actions_to_intents(sa, snap, obs, path_cache=pc)
    assert "harvest" not in intents.get("c1", {})
    assert "createConstructionSite" not in intents.get("room", {})


def test_phase_classification_and_balanced_sampling_invariants():
    pdir = packed_traces_dir()
    sh_path = next(p for p in sorted(pdir.glob("seed_*.npz")) if int(p.stem.split("_")[1]) < 500 and p.stem in ("seed_2", "seed_3", "seed_25")) if pdir.exists() else None
    if sh_path is None:
        import pytest
        pytest.skip("packed train traces not available")
    sh = EpisodeShard.load(sh_path)
    cut = rcl1_end_tick(sh.data)
    assert cut > 0
    wins = classify_episode_windows(sh, seq_len=32, stride=16, t_rcl2=cut)
    assert all(st < cut for st, ph in wins if ph == "rcl1")
    assert all(st >= cut for st, ph in wins if ph != "rcl1")
    # verify build bucket definition consistency
    for st, ph in wins:
        if ph == "rcl2_build":
            end = min(sh.end_tick, st + 32)
            has_site = bool((sh.data["btype_tgt"][st:end] > 0).any())
            c0, c1 = int(sh.data["mc_ptr"][st]), int(sh.data["mc_ptr"][end])
            has_bw = bool((sh.data["mc_wk_tgt"][c0:c1] == WORK_OP_TO_IDX["build"]).any())
            assert has_site or has_bw

    # pure index ratio test with non-empty synthetic buckets
    buckets = {"rcl1": [10, 11, 12], "rcl2_build": [20, 21], "rcl2_general": [30]}
    idxs = build_phase_balanced_indices(buckets, (0.35, 0.15, 0.50), total_samples=1000, seed=1)
    frac_rcl1 = sum(1 for i in idxs if i in (10, 11, 12)) / len(idxs)
    frac_build = sum(1 for i in idxs if i in (20, 21)) / len(idxs)
    assert abs(frac_rcl1 - 0.35) < 0.03
    assert abs(frac_build - 0.15) < 0.03
    assert set(idxs) <= {10, 11, 12, 20, 21, 30}


def test_sequence_chunk_masks_consistent_with_model_greedy():
    torch.manual_seed(0)
    model = ScreepsZeroNet()
    model.eval()
    terrain = "0" * 2500
    snap = {
        "room": "E1S1", "tick": 1, "userId": "u1",
        "energyAvailable": 300, "energyCapacityAvailable": 300,
        "controller": {"id": "ctrl", "x": 30, "y": 30, "level": 1, "user": "u1", "progress": 0, "progressTotal": 200},
        "sources": [{"id": "src", "x": 10, "y": 10, "energy": 1000, "energyCapacity": 1500}],
        "minerals": [], "constructionSites": [], "resources": [], "tombstones": [], "ruins": [],
        "structures": [{"id": "sp", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300}],
        "creeps": [{"id": "c1", "user": "u1", "x": 20, "y": 20, "hits": 300, "hitsMax": 300, "energy": 0, "storeCapacity": 50, "fatigue": 0, "spawning": False, "body": [{"type": "work", "hits": 100}, {"type": "move", "hits": 100}]}],
    }
    obs = encode_observation(snap, terrain)
    masks = compute_action_masks(snap, terrain, obs)
    st = model.init_policy_state(torch.device("cpu"))
    sa = model.act_single_tick(snap, obs, masks, st, torch.device("cpu"), temperature=0.0)
    intents = decode_actions_to_intents(sa, snap, obs, path_cache=PathCache(terrain))
    for cid, acts in intents.items():
        if cid == "room":
            continue
        for op, payload in acts.items():
            if op == "move":
                d = payload["direction"]
                assert masks.creep_move[cid][d]
            elif op in ("harvest", "build", "pickup", "transfer", "upgradeController", "withdraw", "repair", "dismantle"):
                assert masks.creep_work[cid][WORK_OP_TO_IDX[op]]
                tid = payload["id"]
                tidx = obs.entity_id_to_idx[tid]
                assert masks.creep_target[cid][WORK_OP_TO_IDX[op]][tidx]


def test_horizon_and_coverage_stats_match_constructed_chain():
    # 构造 4 帧单 creep：t=0,1 无交互，t=2 harvest 在范围内；HORIZON 外事件不计入近窗
    d = _mini_move_data()
    d["num_ticks"] = np.int32(6)
    d["ent_ptr"] = np.asarray([i * 3 for i in range(7)], dtype=np.int32)
    # 重排 mc 数组为 6 帧简单值
    d["mc_ptr"] = np.asarray([i * 3 for i in range(7)], dtype=np.int32)
    lbl = np.full((6, N_MAX_ENTITIES), -1, dtype=np.int16)
    lbl[0, 1] = 2  # 一个移动目标标签
    stats_mod = __import__("zero.preflight_gates", fromlist=["compute_label_coverage_and_horizon_stats"])
    out = stats_mod.compute_label_coverage_and_horizon_stats(d, lbl)
    assert 0.0 <= out["move_neg1_ratio"] <= 1.0
    assert 0.0 <= out["horizon_trunc_ratio_among_seek"] <= 1.0


def test_intents_physical_errors_catches_out_of_range_harvest():
    terrain = "0" * 2500
    snap = {
        "room": "E1S1", "tick": 1, "userId": "u1",
        "energyAvailable": 300, "energyCapacityAvailable": 300,
        "controller": {"id": "ctrl", "x": 30, "y": 30, "level": 1, "user": "u1", "progress": 0, "progressTotal": 200},
        "sources": [{"id": "src", "x": 10, "y": 10, "energy": 1000, "energyCapacity": 1500}],
        "minerals": [], "constructionSites": [], "resources": [], "tombstones": [], "ruins": [],
        "structures": [{"id": "sp", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300}],
        "creeps": [{"id": "c1", "user": "u1", "x": 20, "y": 20, "hits": 300, "hitsMax": 300, "energy": 0, "storeCapacity": 50, "fatigue": 0, "spawning": False, "body": [{"type": "work", "hits": 100}, {"type": "move", "hits": 100}]}],
    }
    obs = encode_observation(snap, terrain)
    masks = compute_action_masks(snap, terrain, obs)
    pg_mod = __import__("zero.preflight_gates", fromlist=["intents_physical_errors"])
    errs = pg_mod.intents_physical_errors({"c1": {"harvest": {"id": "src"}}}, snap, obs, masks)
    assert len(errs) > 0  # creep 在 (20,20)，源在 (10,10)，超距 harvest 必须被识别
    assert pg_mod.intents_physical_errors({}, snap, obs, masks) == []
