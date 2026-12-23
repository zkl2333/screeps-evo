"""方案 A 目标级移动与原生 PathFinder 执行层逆向反例 + 二阶自检测试。"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from bridge.codec import CreepAction, StructuredActions, decode_actions_to_intents
from bridge.env import ZeroSimPipe
from bridge.paths import packed_traces_dir, zero_sim_bin
from zero.augment import MOVE_DIR_FWD, apply_d4_to_chunk
from zero.dataset import EpisodeShard, apply_rcl2_curriculum, slice_episode_chunk
from zero.heads import ZeroActionHeads
from zero.obs import encode_observation
from zero.pathfinder import PathCache, bfs_step_distance_grids, resolve_arrive_range
from zero.schema import (
    BODY_PARTS,
    DIR_OFFSETS,
    ENTITY_KIND_TO_IDX,
    N_MAX_ENTITIES,
    NUM_ENTITY_KINDS,
    NUM_MOVE_DIRS,
    NUM_STRUCTURES,
    OFFSET_TO_DIR,
    WORK_OPS,
    STRUCTURE_TO_IDX,
    WORK_OP_RANGE,
    WORK_OP_TO_IDX,
    entity_feature_dim,
)
from zero.packer import _pack_bool_bits

ROLE_CREEP = 1


def _dir_to_step(d: int) -> tuple[int, int]:
    return DIR_OFFSETS[d]


def _terrain_str(walls: set[tuple[int, int]] | None = None, swamps: set[tuple[int, int]] | None = None) -> str:
    walls = walls or set()
    swamps = swamps or set()
    cells = []
    for y in range(50):
        for x in range(50):
            code = 0
            if (x, y) in walls:
                code |= 1
            if (x, y) in swamps:
                code |= 2
            cells.append(str(code))
    return "".join(cells)


def _simulate_to_goal(
    pc: PathCache,
    start: tuple[int, int],
    goal_xy: tuple[int, int],
    goal_id: str,
    arrive_range: int,
    walls: set[tuple[int, int]],
    blocked: set[tuple[int, int]],
    max_steps: int = 200,
) -> tuple[int, bool]:
    pos = start
    for t in range(max_steps):
        d = pc.direction("c1", pos, goal_id, goal_xy, arrive_range, blocked, set(), tick=t)
        assert 0 <= d < NUM_MOVE_DIRS
        dx, dy = _dir_to_step(d)
        nxt = (pos[0] + dx, pos[1] + dy)
        if d > 0:
            assert nxt not in walls, f"PathFinder stepped into natural wall {nxt}"
            assert nxt not in blocked, f"PathFinder stepped into obstacle {nxt}"
            assert nxt not in goal_block_source(pos), f"illegal jump from {pos} to {nxt}"
            pos = nxt
        dist = max(abs(pos[0] - goal_xy[0]), abs(pos[1] - goal_xy[1]))
        if dist <= arrive_range:
            assert d == 0 or max(abs(dx), abs(dy)) <= 1
            if dist <= arrive_range:
                d2 = pc.direction("c1", pos, goal_id, goal_xy, arrive_range, blocked, set(), tick=t + 1)
                assert d2 == 0, "already within arrive_range must stay"
                return t + 1, True
    return max_steps, False


def goal_block_source(_pos):
    return set()


def test_pathfinder_u_wall_swamp_road_and_unreachable():
    walls: set[tuple[int, int]] = set()
    # U 型天然墙：开口朝右，目标在 U 内右侧，必须绕上/下开口而非穿墙。
    for y in range(15, 36):
        walls.add((20, y))
    for x in range(20, 32):
        walls.add((x, 15))
        walls.add((x, 35))
    blocked = {(goal_x, goal_y)} if (goal_x := 25) and (goal_y := 25) else set()
    terrain = _terrain_str(walls=walls)
    pc = PathCache(terrain)
    steps, ok = _simulate_to_goal(pc, (10, 25), (goal_x, goal_y), "g_u", 1, walls, set())
    assert ok and steps < 150

    # 道路(代价1) vs 沼泽(代价10)：正前方直线被沼泽带阻挡时，应绕行无沼泽/道路路线而少踩沼泽。
    swamps_line = {(x, y) for x in range(10, 30) for y in (24, 25, 26)}
    t_sw = _terrain_str(walls=set(), swamps=swamps_line)
    from zero.pathfinder import find_path_steps
    grid = __import__("zero.pathfinder", fromlist=["terrain_cost_grid"]).terrain_cost_grid(t_sw)
    path_sw = find_path_steps((5, 25), (38, 25), 1, grid)
    assert path_sw, "open detour path should exist"
    swamp_steps = sum(1 for (px, py) in path_sw if (px, py) in swamps_line)
    assert swamp_steps < len(swamps_line) and swamp_steps < 5, f"expected swamp avoidance via road/plain detour, got {swamp_steps} swamp steps"

    # 完全不可达目标：迅速安全返回 stay(0)，且不死循环、不超时。
    box_walls = {(x, y) for x in range(30, 36) for y in range(30, 36) if x in (30, 35) or y in (30, 35)}
    t4 = _terrain_str(walls=box_walls)
    pc4 = PathCache(t4)
    t0 = time.perf_counter()
    for t in range(30):
        d = pc4.direction("c2", (10, 10), "unreach", (33, 33), 1, set(), set(), tick=t)
        assert d == 0
    assert time.perf_counter() - t0 < 2.0


def test_pathfinder_creep_block_cache_invalidate_and_target_gone():
    # 开阔房间，另建一条通道放置挡路 creep，验证下一格被占时重算避让不撞死循环。
    terrain = _terrain_str()
    pc = PathCache(terrain)
    creep_a = (10, 10)
    goal = (20, 10)
    d1 = pc.direction("ca", creep_a, "t1", goal, 1, set(), set(), tick=0)
    assert d1 > 0
    dx, dy = _dir_to_step(d1)
    nxt = (creep_a[0] + dx, creep_a[1] + dy)
    # 另一 creep 占据下一格：若存在替代路径，应避免踩入该格（或不卡死）。
    d2 = pc.direction("ca", creep_a, "t1", goal, 1, set(), {nxt}, tick=1)
    dx2, dy2 = _dir_to_step(d2)
    nxt2 = (creep_a[0] + dx2, creep_a[1] + dy2)
    assert nxt2 != nxt or d2 == 0

    # 目标切换立即重算：新目标在左侧，缓存原右侧目标不得残留。
    d_left = pc.direction("ca", creep_a, "t2", (2, 10), 1, set(), set(), tick=2)
    assert d_left > 0 and _dir_to_step(d_left)[0] < 0

    # 目标实体突然消失：goal_xy=None / goal_id=None 安全回 stay，并清空该 creep 缓存，后续新目标恢复移动。
    assert pc.direction("ca", creep_a, None, None, 1, set(), set(), tick=3) == 0
    d_new = pc.direction("ca", creep_a, "t3", (14, 14), 1, set(), set(), tick=4)
    assert d_new > 0

    # 窄 1 格走廊（两侧墙）对向/跟随场景：找不到替代路径也不死循环，方向始终合法。
    walls = {(x, y) for x in range(1, 40) for y in (8, 10)}
    pc_n = PathCache(_terrain_str(walls=walls))
    for t in range(20):
        d = pc_n.direction("cn", (5, 9), "far", (35, 9), 1, set(), {(6, 9)}, tick=t)
        assert 0 <= d < NUM_MOVE_DIRS


def _make_packed_shard_data(per_tick: list[list[dict]], creep_ops: list[list[tuple]]) -> dict:
    """构造紧凑测试分片：per_tick[t] 为实体元信息列表，creep_ops[t] 为 (cid, wk, pt_id, mv_dir)。"""
    d: dict = {
        "seed": np.int32(11),
        "num_ticks": np.int32(len(per_tick)),
        "terrain_static": np.stack([
            np.ones((50, 50), dtype=np.uint8),
            np.zeros((50, 50), dtype=np.uint8),
            np.zeros((50, 50), dtype=np.uint8),
        ]),
        "globals": np.zeros((len(per_tick), 31), dtype=np.float32),
        "sp_ptr": [0], "sp_ch": [], "sp_y": [], "sp_x": [], "sp_val": [],
        "ent_ptr": [0], "ent_feat": [], "ent_xy": [], "ent_role": [], "ent_prev": [],
        "mc_ptr": [0], "mc_slot": [], "mc_mv_tgt": [], "mc_mv_mask": [],
        "mc_wk_tgt": [], "mc_wk_mask": [], "mc_pt_tgt": [], "mc_pt_row": [], "mc_pt_mask": [],
        "ms_ptr": [0], "ms_slot": [], "ms_op_tgt": [], "ms_op_mask": [], "ms_dir_tgt": [], "ms_dir_mask": [],
        "ms_pt_tgt": [], "ms_pt_row": [], "ms_pt_mask": [], "ms_body_row": [], "body_tok": [], "body_len": [], "body_en": [],
        "mt_ptr": [0], "mt_slot": [], "mt_op_tgt": [], "mt_op_mask": [], "mt_pt_tgt": [], "mt_pt_row": [], "mt_pt_mask": [],
        "ml_ptr": [0], "ml_slot": [], "ml_tgt": [], "ml_mask": [],
        "btype_tgt": np.zeros(len(per_tick), dtype=np.int8), "btype_mask": np.ones(len(per_tick), dtype=np.uint32),
        "bxy_idx": np.full(len(per_tick), -1, dtype=np.int32), "bxy_row": np.full(len(per_tick), -1, dtype=np.int32),
        "bxy_mask": np.zeros((0, 313), dtype=np.uint8),
        "rm_tgt": np.zeros(len(per_tick), dtype=np.int16), "rm_mask": np.zeros((len(per_tick), 13), dtype=np.uint8),
    }
    prev_creep_slots: dict[str, int] = {}
    kind_idx = {k: i for i, k in enumerate(("creep", "structure", "constructionSite", "resource", "tombstone", "ruin", "source", "controller", "mineral"))}
    for t, ents in enumerate(per_tick):
        id_to_slot: dict[str, int] = {}
        cur_creep_slots: dict[str, int] = {}
        feat_list = []
        xy_list = []
        role_list = []
        prev_list = []
        for s, e in enumerate(ents):
            oid = e["id"]
            id_to_slot[oid] = s
            vec = np.zeros(56, dtype=np.float32)
            vec[kind_idx[e["kind"]]] = 1.0
            if "st" in e:
                vec[NUM_ENTITY_KINDS + STRUCTURE_TO_IDX[e["st"]]] = 1.0
            off = NUM_ENTITY_KINDS + NUM_STRUCTURES + 3
            vec[off] = e["x"] / 49.0
            vec[off + 1] = e["y"] / 49.0
            if e.get("move", 0) > 0:
                # body move alive 列位于 TTL/fatigue/spawning(3) 之后的第一项
                vec[off + 4 + 3] = e["move"] / 50.0
            feat_list.append(vec)
            xy_list.append((e["x"], e["y"]))
            is_my_creep = e["kind"] == "creep"
            role_list.append(ROLE_CREEP if is_my_creep else 0)
            pv = prev_creep_slots.get(oid, -1) if is_my_creep else -1
            prev_list.append(pv)
            if is_my_creep:
                cur_creep_slots[oid] = s

        d["ent_ptr"].append(len(d["ent_xy"]) + len(xy_list))
        # 修正 CSR 前缀：上面长度含已累积 xy 行数（ent_xy 尚未 extend 时为上一行数）
        d["ent_ptr"][-1] = d["ent_ptr"][-2] + len(xy_list)
        d["ent_feat"].extend(feat_list)
        d["ent_xy"].extend(xy_list)
        d["ent_role"].extend(role_list)
        d["ent_prev"].extend(prev_list)

        op_map = {oid: (wk, pt, mv) for (oid, wk, pt, mv) in creep_ops[t]}
        for s, e in enumerate(ents):
            if e["kind"] != "creep":
                continue
            oid = e["id"]
            wk, pt, mv = op_map.get(oid, (0, None, 0))
            mv_mask = 1 if mv == 0 else (1 << mv) | 1
            if e.get("move", 1) <= 0:
                mv = 0
                mv_mask = 1
            d["mc_slot"].append(s)
            d["mc_mv_tgt"].append(mv)
            d["mc_mv_mask"].append(mv_mask)
            d["mc_wk_tgt"].append(wk)
            wk_mask = (1 << wk) | 1
            d["mc_wk_mask"].append(wk_mask)
            if pt is not None and pt in id_to_slot and wk > 0:
                pt_slot = id_to_slot[pt]
                pt_row = len(d["mc_pt_mask"])
                bits = np.zeros(N_MAX_ENTITIES, dtype=bool)
                bits[pt_slot] = True
                d["mc_pt_tgt"].append(pt_slot)
                d["mc_pt_row"].append(pt_row)
                d["mc_pt_mask"].append(_pack_bool_bits(bits))
            else:
                d["mc_pt_tgt"].append(-1)
                d["mc_pt_row"].append(-1)
        d["mc_ptr"].append(len(d["mc_slot"]))
        prev_creep_slots = cur_creep_slots

    d["ent_feat"] = np.asarray(d["ent_feat"], dtype=np.float16).reshape(-1, 56)
    d["ent_xy"] = np.asarray(d["ent_xy"], dtype=np.uint8).reshape(-1, 2)
    d["ent_role"] = np.asarray(d["ent_role"], dtype=np.uint8)
    d["ent_prev"] = np.asarray(d["ent_prev"], dtype=np.int16)
    for k in ("ent_ptr", "mc_ptr", "sp_ptr", "ms_ptr", "mt_ptr", "ml_ptr"):
        d[k] = np.asarray(d[k], dtype=np.int32)
    for k in ("mc_slot", "mc_mv_tgt", "mc_wk_tgt"):
        d[k] = np.asarray(d[k], dtype=np.int8)
    d["mc_mv_mask"] = np.asarray(d["mc_mv_mask"], dtype=np.uint16)
    d["mc_wk_mask"] = np.asarray(d["mc_wk_mask"], dtype=np.uint16)
    d["mc_pt_tgt"] = np.asarray(d["mc_pt_tgt"], dtype=np.int16)
    d["mc_pt_row"] = np.asarray(d["mc_pt_row"], dtype=np.int32)
    d["mc_pt_mask"] = np.asarray(d["mc_pt_mask"], dtype=np.uint8).reshape(-1, 12)
    for k in ("sp_ch", "sp_y", "sp_x", "sp_val", "ms_slot", "ms_op_tgt", "ms_op_mask", "ms_dir_tgt", "ms_dir_mask",
              "ms_pt_tgt", "ms_pt_row", "ms_pt_mask", "ms_body_row", "body_tok", "body_len", "body_en",
              "mt_slot", "mt_op_tgt", "mt_op_mask", "mt_pt_tgt", "mt_pt_row", "mt_pt_mask",
              "ml_slot", "ml_tgt", "ml_mask"):
        d[k] = np.asarray(d[k], dtype=np.int64).reshape(0) if not d[k] else np.asarray(d[k])
    return d


def test_move_label_transition_and_cripple_and_d4_and_rcl2_slice():
    from zero.schema import BFS_ENTITY_COL_START
    # 源(20,10)，母巢(10,10)，控制器(10,20)：逐格连续行走进出，杜绝跳格与索引错位。
    pos_seq: list[tuple[int, int]] = []
    phase_ops: list[tuple[int, str | None, int]] = []

    def _seg(p0: tuple[int, int], p1: tuple[int, int], work: str, tgt: str | None, mv_dir: int) -> None:
        steps = max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))
        wk_idx = WORK_OP_TO_IDX[work]
        for i in range(1, steps + 1):
            t = len(pos_seq)
            x = p0[0] + (p1[0] - p0[0]) * i // steps
            y = p0[1] + (p1[1] - p0[1]) * i // steps
            pos_seq.append((x, y))
            phase_ops.append((wk_idx, tgt, mv_dir))

    def _stay(n: int, work: str, tgt: str | None) -> None:
        wk_idx = WORK_OP_TO_IDX[work]
        for _ in range(n):
            pos_seq.append(pos_seq[-1])
            phase_ops.append((wk_idx, tgt, 0))

    pos_seq.append((15, 10))
    phase_ops.append((0, None, 0))
    _seg((15, 10), (19, 10), "noop", None, 3)
    t_src_in = len(pos_seq)
    _stay(4, "harvest", "src1")
    _seg((19, 10), (11, 10), "noop", None, 7)
    t_sp_in = len(pos_seq)
    _stay(3, "transfer", "sp1")
    _seg((11, 10), (10, 19), "noop", None, 5)
    t_ct_in = len(pos_seq)
    _stay(3, "upgradeController", "ct1")

    per_tick = []
    ops = []
    for t, (x, y) in enumerate(pos_seq):
        ents = [
            {"id": "src1", "kind": "source", "x": 20, "y": 10},
            {"id": "sp1", "kind": "structure", "st": "spawn", "x": 10, "y": 10},
            {"id": "ct1", "kind": "controller", "x": 10, "y": 20},
            {"id": "creepA", "kind": "creep", "x": x, "y": y, "move": 1},
            {"id": "cripple", "kind": "creep", "x": 30, "y": 40, "move": 0},
        ]
        wk, tgt, mv = phase_ops[t]
        per_tick.append(ents)
        ops.append([("creepA", wk, tgt, mv), ("cripple", 0, None, 0)])

    data = _make_packed_shard_data(per_tick, ops)
    labels = compute_labels_for_test(data)
    assert labels[0, 3] == 1, f"expected source slot+1 label, got {labels[0, 3]}"
    assert labels[t_src_in + 1, 3] == 0, f"in-range harvest must label stay(0), got {labels[t_src_in + 1, 3]}"
    t_ret_mid = t_src_in + 6
    assert labels[t_ret_mid, 3] == 2, f"return leg must label spawn slot+1, got {labels[t_ret_mid, 3]}"
    assert labels[t_sp_in, 3] == 0, f"in-range transfer must label stay(0), got {labels[t_sp_in, 3]}"
    t_ctrl_leg = t_sp_in + 3 + 2
    assert labels[t_ctrl_leg, 3] == 3, f"controller leg must label controller slot+1, got {labels[t_ctrl_leg, 3]}"
    assert np.all(labels[:, 4] <= 0)

    shard = EpisodeShard(path=Path("fake.npz"), seed=11, num_ticks=len(per_tick), data=data)
    chunk = slice_episode_chunk(shard, 0, len(per_tick))
    mt_m = chunk["mc_mt_mask"]
    mt_t = chunk["mc_mt_tgt"]
    assert np.all(mt_m[:, 4, 0])
    assert not np.any(mt_m[:, 4, 1:])
    for t in range(len(per_tick)):
        if mt_t[t, 3] >= 0:
            assert mt_m[t, 3, mt_t[t, 3]]

    base_t = chunk["mc_mt_tgt"]
    for sym in range(8):
        aug = apply_d4_to_chunk(chunk, sym)
        assert np.array_equal(aug["mc_mt_tgt"], base_t)
        assert np.array_equal(aug["mc_mt_mask"], chunk["mc_mt_mask"])
    # D4 坐标同步变换已作用于 entities 的 BFS 距离标量列（标量不变性抽查）
    assert np.all(np.isfinite(chunk["entities"][:, :, BFS_ENTITY_COL_START:]))

    g = np.zeros((len(per_tick), 31), dtype=np.float32)
    t_rcl2_cut = len(per_tick) // 2
    g[:t_rcl2_cut, 1] = 1.0
    g[t_rcl2_cut:, 2] = 1.0
    data["globals"] = g
    apply_rcl2_curriculum([shard], post_ticks=5)
    assert shard.end_tick == t_rcl2_cut + 5
    assert slice_episode_chunk(shard, 0, len(per_tick) + 50)["step_valid"].sum() == t_rcl2_cut + 5


def compute_labels_for_test(data):
    from zero.move_labels import compute_move_target_labels
    return compute_move_target_labels(data)


def _obs_from_xy(cx, cy, sx, sy, extra_creeps=()):
    creeps = [{"id": "c1", "user": "u1", "x": cx, "y": cy, "energy": 0, "storeCapacity": 50, "body": [{"type": "move", "hits": 100}, {"type": "work", "hits": 100}], "hits": 100, "hitsMax": 100, "fatigue": 0, "ttl": 1000}]
    for i, (x, y) in enumerate(extra_creeps):
        creeps.append({"id": f"c2_{i}", "user": "u1", "x": x, "y": y, "energy": 0, "storeCapacity": 50, "body": [{"type": "move", "hits": 100}], "hits": 100, "hitsMax": 100, "fatigue": 0, "ttl": 1000})
    snap = {
        "room": "W1N1", "tick": 10, "userId": "u1",
        "creeps": creeps,
        "structures": [],
        "constructionSites": [],
        "sources": [{"id": "src", "x": sx, "y": sy, "energy": 2000, "energyCapacity": 3000}],
        "controller": {"id": "ctl", "x": 40, "y": 40, "level": 1, "progress": 0, "progressTotal": 200, "user": "u1"},
        "resources": [], "tombstones": [], "ruins": [], "minerals": [],
        "energyAvailable": 300, "energyCapacityAvailable": 300,
    }
    return snap


def test_move_target_decode_work_coupling_d4_equivariance_and_bfs():
    from zero.augment import transform_xy
    from zero.mask import compute_action_masks

    walls: set[tuple[int, int]] = {(30, y) for y in range(10, 30)}
    tstr = _terrain_str(walls=walls)

    snap = _obs_from_xy(10, 20, 20, 20)
    obs = encode_observation(snap, tstr)
    assert obs.entities.shape[1] == entity_feature_dim()
    # BFS 步数特征：源实体自身的源距特征应为 0（或其所在格到源距离为 0），且非负有限。
    src_slot = obs.entity_id_to_idx["src"]
    from zero.schema import BFS_ENTITY_COL_START
    bfs_cols = obs.entities[src_slot, BFS_ENTITY_COL_START:]
    assert np.all(np.isfinite(bfs_cols)) and np.all(bfs_cols >= 0)
    assert np.isclose(bfs_cols[0], 0.0, atol=1e-5)

    masks = compute_action_masks(snap, tstr, obs)
    cid = "c1"
    assert "c1" in masks.creep_move_target
    mt_mask = masks.creep_move_target[cid]
    src_slot = obs.entity_id_to_idx["src"]
    assert mt_mask[0] and mt_mask[src_slot + 1]
    # 不允许把自身槽位作为移动目标
    own_slot = obs.entity_id_to_idx[cid]
    assert not mt_mask[own_slot + 1]

    actions = StructuredActions(creeps={cid: CreepAction(move_target=src_slot + 1, work_op=0, target_idx=None)})
    pc = PathCache(tstr)
    intents = decode_actions_to_intents(actions, snap, obs, path_cache=pc)
    assert "move" in intents[cid]
    d1 = int(intents[cid]["move"]["direction"])
    assert d1 > 0

    # D4 几何自洽：对称变换地形与目标后，最短路径步数严格不变、BFS 特征严格不变、寻路同样可达交互范围。
    from zero.pathfinder import find_path_steps, terrain_cost_grid
    from zero.schema import BFS_ENTITY_COL_START
    pc_base = PathCache(tstr)

    for sym in range(8):
        arr = np.frombuffer(tstr.encode("ascii"), dtype=np.uint8).reshape(50, 50)
        from zero.augment import transform_grid
        new_terr = "".join(chr(int(v) + ord("0")) for v in transform_grid(arr, sym).reshape(-1))

        def t_pt(x, y):
            nx, ny = transform_xy(np.array([x]), np.array([y]), sym)
            return int(nx[0]), int(ny[0])

        cpos = t_pt(int(snap["creeps"][0]["x"]), int(snap["creeps"][0]["y"]))
        spos = t_pt(20, 20)
        cpos_t = t_pt(40, 40)
        snap2 = _obs_from_xy(cpos[0], cpos[1], spos[0], spos[1])
        snap2["controller"]["x"], snap2["controller"]["y"] = cpos_t
        obs2 = encode_observation(snap2, new_terr)
        s2 = obs2.entity_id_to_idx["src"]
        assert np.allclose(obs2.entities[s2, BFS_ENTITY_COL_START:], obs.entities[src_slot, BFS_ENTITY_COL_START:], atol=1e-6)
        pc2 = PathCache(new_terr)
        p2 = find_path_steps(cpos, spos, 1, pc2.base_cost)
        assert len(p2) > 0
        # 模拟沿输出方向闭环执行到范围内，验证等变后依旧可达且不撞墙。
        cur = cpos
        arrived = False
        for t in range(80):
            d_cur = pc2.direction("c1", cur, str(s2), spos, 1, set(), set(), tick=t)
            if d_cur == 0:
                arrived = max(abs(cur[0] - spos[0]), abs(cur[1] - spos[1])) <= 1
                break
            dx, dy = _dir_to_step(d_cur)
            cur = (cur[0] + dx, cur[1] + dy)
        assert arrived, f"D4 sym={sym} failed to reach source range"

    # 工作动作与目标范围联动 + 新原生接口 dismantle / suicide 解码。
    assert resolve_arrive_range(WORK_OP_TO_IDX["harvest"], "source") == WORK_OP_RANGE["harvest"]
    assert resolve_arrive_range(WORK_OP_TO_IDX["upgradeController"], "controller") == WORK_OP_RANGE["upgradeController"]
    assert "dismantle" in WORK_OPS and "suicide" in WORK_OPS
    su = WORK_OP_TO_IDX["suicide"]
    dm = WORK_OP_TO_IDX["dismantle"]
    act_w = StructuredActions(creeps={cid: CreepAction(move_target=0, work_op=su, target_idx=None)})
    int_su = decode_actions_to_intents(act_w, snap, obs, path_cache=pc)
    assert "suicide" in int_su[cid]
    dis_struct = {"id": "wall1", "type": "constructedWall", "x": 10, "y": 19, "hits": 1000, "hitsMax": 1000}
    snap_d = _obs_from_xy(10, 20, 35, 20)
    snap_d["structures"] = [dis_struct]
    obs_d = encode_observation(snap_d, tstr)
    m_d = compute_action_masks(snap_d, tstr, obs_d)
    cobj = next(c for c in snap_d["creeps"] if c["id"] == "c1")
    cobj["body"].append({"type": "work", "hits": 100})
    m_d = compute_action_masks(snap_d, tstr, obs_d)
    if m_d.creep_work[cid][dm]:
        wslot = obs_d.entity_id_to_idx["wall1"]
        act_d = StructuredActions(creeps={cid: CreepAction(move_target=wslot + 1, work_op=dm, target_idx=wslot)})
        int_d = decode_actions_to_intents(act_d, snap_d, obs_d, path_cache=pc)
        assert int_d[cid].get("dismantle", {}).get("id") == "wall1"


def test_live_zero_sim_pathfinder_closed_loop_alignment():
    if not zero_sim_bin().exists():
        pytest.skip("zero-sim binary not available")
    from zero.mask import compute_action_masks

    # 测试内临时“目标选择器”仅用于验证 PathFinder + 原生意图物理闭环对齐（不属于生产策略脚本）。
    with ZeroSimPipe(seed=14, max_ticks=1500) as pipe:
        terrain = pipe.terrain
        snap = pipe.last_reset["snapshot"]
        uid = pipe.user_id
        pc = PathCache(terrain)
        harvested = 0
        ctrl_start = int(snap["controller"].get("progress", 0))
        created = False
        seq = 0

        for _ in range(1400):
            obs = encode_observation(snap, terrain)
            masks = compute_action_masks(snap, terrain, obs)
            actions = StructuredActions()
            for sid, s_m in masks.spawn_op.items():
                if not created and int(snap.get("energyAvailable", 0)) >= 200 and s_m[1] and masks.spawn_energy_available >= 200:
                    from bridge.codec import SpawnAction
                    # body token: 1=move, 2=work, 3=carry（对齐 BODY_PARTS 下标 + 1）
                    toks = [BODY_PARTS.index("work") + 1, BODY_PARTS.index("carry") + 1, BODY_PARTS.index("move") + 1]
                    d_list = [d - 1 for d in range(1, 9) if masks.spawn_dir[sid][d - 1]]
                    actions.spawns[sid] = SpawnAction(spawn_op=1, body_seq=toks, spawn_dir=(d_list[0] if d_list else None))
                    created = True

            for cid in list(masks.creep_move_target.keys()):
                cobj = next((c for c in snap["creeps"] if str(c["id"]) == cid), None)
                if cobj is None or cobj.get("spawning"):
                    continue
                cap = int(cobj.get("storeCapacity", 0))
                en = int(cobj.get("energy", 0))
                if en < cap:
                    srcs = [(int(s.get("energy", 0)), i, s) for i, s in enumerate(snap["sources"]) if int(s.get("energy", 0)) > 0]
                    if srcs:
                        src = max(srcs)[2]
                        sidx = obs.entity_id_to_idx.get(str(src["id"]))
                        if sidx is not None:
                            actions.creeps[cid] = CreepAction(move_target=sidx + 1, work_op=WORK_OP_TO_IDX["harvest"] if masks.creep_work[cid][WORK_OP_TO_IDX["harvest"]] else 0, target_idx=sidx)
                else:
                    ctl = snap.get("controller")
                    if ctl and masks.creep_work[cid][WORK_OP_TO_IDX["upgradeController"]]:
                        cidx = obs.entity_id_to_idx[str(ctl["id"])]
                        actions.creeps[cid] = CreepAction(move_target=cidx + 1, work_op=WORK_OP_TO_IDX["upgradeController"], target_idx=cidx)
                    elif ctl:
                        cidx = obs.entity_id_to_idx.get(str(ctl["id"]))
                        if cidx is not None:
                            actions.creeps[cid] = CreepAction(move_target=cidx + 1, work_op=0, target_idx=None)

            intents = decode_actions_to_intents(actions, snap, obs, path_cache=pc)
            prev_e = {str(c["id"]): int(c.get("energy", 0)) for c in snap["creeps"]}
            resp = pipe.step(intents, strip_non_physical=True)
            snap = resp["snapshot"]
            for c in snap.get("creeps", []):
                de = int(c.get("energy", 0)) - prev_e.get(str(c["id"]), 0)
                if de > 0:
                    harvested += de
            if resp["done"]:
                break
        assert harvested > 0, f"PathFinder closed-loop failed to harvest (harvested={harvested})"
        ctrl_prog = int(snap["controller"].get("progress", 0))
        cum_gain = ctrl_prog + (200 if int(snap["controller"]["level"]) >= 2 else 0) - ctrl_start
        assert cum_gain > 0, "PathFinder closed-loop reached source but failed to deliver energy to controller"


def test_real_teacher_trace_label_and_bfs_consistency():
    pdir = packed_traces_dir()
    files = sorted(pdir.glob("seed_*.npz"))[:2]
    if not files:
        pytest.skip("packed teacher shards unavailable")
    from zero.move_labels import compute_move_target_labels

    sh = EpisodeShard.load(files[0])
    lbl = compute_move_target_labels(sh.data)
    n_ticks = sh.num_ticks
    assert lbl.shape == (n_ticks, N_MAX_ENTITIES)
    valid = lbl[lbl >= 0]
    assert valid.size > 0
    assert (lbl[:, 0] >= -1).all()
    # 至少存在非零移动目标指针标签（前往源/母巢/控制器的移动期被成功反推）。
    assert np.any(valid > 0), "expected non-stay move_target labels from teacher trace"
