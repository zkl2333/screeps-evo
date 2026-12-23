"""为 screeps-zero 全部动作头计算纯函数布尔物理合法掩码。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from zero.mask_room import compute_build_masks, compute_remove_mask
from zero.obs import EncodedObs, parse_terrain_codes
from zero.schema import (
    ENTITY_KIND_TO_IDX,
    NUM_ENTITY_KINDS,
    NUM_STRUCTURES,
    BODY_PARTS,
    BODYPART_COST,
    CREEP_LIFE_TIME,
    CREEP_SPAWN_TIME,
    DIR_OFFSETS,
    ENERGY_STORAGE_STRUCTURES,
    MAX_CREEP_SIZE,
    MIN_SPAWN_ENERGY,
    NUM_BODY_PARTS,
    NUM_MOVE_DIRS,
    NUM_SPAWN_DIRS,
    NUM_SPAWN_OPS,
    NUM_TOWER_OPS,
    NUM_WORK_OPS,
    OBSTACLE_STRUCTURES,
    ROOM_SIZE,
    SPAWN_OP_TO_IDX,
    SPAWN_RENEW_RATIO,
    STRUCTURES_16,
    TOWER_ENERGY_COST,
    TOWER_OP_TO_IDX,
    WALKABLE_STRUCTURES,
    WORK_OP_RANGE,
    WORK_OP_TO_IDX,
    chebyshev,
    structure_has_construction_cost,
    creep_body_cost,
)


@dataclass
class ActionMasks:
    # 每个己方活跃 creep（按 creep 对象 ID 索引）
    creep_move: dict[str, np.ndarray]          # (9,) bool（原生方向掩码，供老师意图审计/打包）
    creep_move_target: dict[str, np.ndarray]   # (1 + N,) bool（0=stay，1..N=实体槽位+1）
    creep_work: dict[str, np.ndarray]          # (14,) bool
    creep_target: dict[str, np.ndarray]        # (14, N) bool

    # 每个己方母巢（按母巢对象 ID 索引）
    spawn_op: dict[str, np.ndarray]            # (4,) bool
    spawn_dir: dict[str, np.ndarray]           # (8,) bool（下标 0..7 对应方向 1..8）
    spawn_target: dict[str, np.ndarray]        # (4, N) bool（用于 renewCreep 续命 / recycleCreep 回收）
    spawn_energy_available: int

    # 每个己方塔（按塔对象 ID 索引）
    tower_op: dict[str, np.ndarray]            # (4,) bool
    tower_target: dict[str, np.ndarray]        # (4, N) bool

    # 每个己方 Link（按 Link 对象 ID 索引）
    link_target: dict[str, np.ndarray]         # (1 + N,) bool（0=不传能，1+i=目标 Link）

    # 房间全局建造与拆撤动作头
    build_type: np.ndarray                     # (17,) bool（0=不放工地，1..16=STRUCTURES_16）
    build_xy: np.ndarray                       # (17, 50, 50) bool（按建筑类型分别给掩码）
    remove_ptr: np.ndarray                     # (1 + N,) bool（0=不拆撤，1+i=拆建筑/撤工地）


def _active_parts(creep: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for part in creep.get("body", []):
        if part.get("hits", 0) > 0:
            pt = part.get("type", "")
            counts[pt] = counts.get(pt, 0) + 1
    return counts


def _tile_blocked_for_creep(
    x: int,
    y: int,
    terrain: np.ndarray,
    structs_at: dict[tuple[int, int], list[dict[str, Any]]],
    user_id: str,
) -> bool:
    if x < 0 or x >= ROOM_SIZE or y < 0 or y >= ROOM_SIZE:
        return True
    if (int(terrain[y, x]) & 1) != 0:
        return True
    for s in structs_at.get((x, y), []):
        st = s.get("type", "")
        if st in ("road", "container"):
            continue
        if st == "rampart":
            if not s.get("isPublic", False) and s.get("user") != user_id:
                return True
            continue
        if st in OBSTACLE_STRUCTURES or st not in WALKABLE_STRUCTURES:
            return True
    return False


def compute_body_step_mask(step: int, remaining_energy: int) -> np.ndarray:
    """自回归 body_seq 每步合法词表掩码（0=STOP 停止，1..8 对应 8 种身体部位）。"""
    mask = np.zeros((1 + NUM_BODY_PARTS,), dtype=bool)
    if step >= MAX_CREEP_SIZE:
        mask[0] = True
        return mask
    if step > 0:
        mask[0] = True
    for idx, part in enumerate(BODY_PARTS):
        if BODYPART_COST[part] <= remaining_energy:
            mask[1 + idx] = True
    if not mask.any():
        mask[0] = True
    return mask


def compute_action_masks(
    snapshot: dict[str, Any],
    terrain_str: str,
    obs: EncodedObs,
) -> ActionMasks:
    """根据快照与 EncodedObs 计算全部动作头的精确布尔合法掩码。"""
    user_id = snapshot.get("userId", "")
    terrain = parse_terrain_codes(terrain_str)
    n_slots = obs.entities.shape[0]
    ctrl = snapshot.get("controller")
    rcl = int(ctrl.get("level", 1)) if isinstance(ctrl, dict) else 1
    ctrl_owner = ctrl.get("user") if isinstance(ctrl, dict) else None
    energy_avail = int(snapshot.get("energyAvailable", 0))

    structs_at: dict[tuple[int, int], list[dict[str, Any]]] = {}
    sites_at: dict[tuple[int, int], list[dict[str, Any]]] = {}
    minerals_at: set[tuple[int, int]] = set()
    my_spawn_count = 0
    has_hostile_creep = False
    struct_used_counts: dict[str, int] = {st: 0 for st in STRUCTURES_16}

    for m in snapshot.get("minerals", []):
        minerals_at.add((int(m["x"]), int(m["y"])))

    for c in snapshot.get("creeps", []):
        if c.get("user") != user_id:
            has_hostile_creep = True

    for s in snapshot.get("structures", []):
        x, y = int(s["x"]), int(s["y"])
        structs_at.setdefault((x, y), []).append(s)
        st = s.get("type", "")
        if s.get("user") == user_id:
            if st == "spawn":
                my_spawn_count += 1
            if st in struct_used_counts:
                struct_used_counts[st] += 1
        elif st in ("road", "container", "constructedWall") and st in struct_used_counts:
            # 道路与容器在房间内按公共建筑计入数量上限。
            if st in ("road", "container"):
                struct_used_counts[st] += 1

    for cs in snapshot.get("constructionSites", []):
        x, y = int(cs["x"]), int(cs["y"])
        sites_at.setdefault((x, y), []).append(cs)
        st = cs.get("structureType", "")
        if cs.get("user") == user_id and st in struct_used_counts:
            struct_used_counts[st] += 1

    # --- 1. Creeps ---
    creep_move: dict[str, np.ndarray] = {}
    creep_move_target: dict[str, np.ndarray] = {}
    creep_work: dict[str, np.ndarray] = {}
    creep_target: dict[str, np.ndarray] = {}

    for c in snapshot.get("creeps", []):
        if c.get("user") != user_id:
            continue
        cid = str(c["id"])
        mv = np.zeros((NUM_MOVE_DIRS,), dtype=bool)
        mv[0] = True
        wk = np.zeros((NUM_WORK_OPS,), dtype=bool)
        wk[0] = True
        tg = np.zeros((NUM_WORK_OPS, n_slots), dtype=bool)
        mt = np.zeros((1 + n_slots,), dtype=bool)
        mt[0] = True

        if c.get("spawning", False):
            creep_move[cid] = mv
            creep_move_target[cid] = mt
            creep_work[cid] = wk
            creep_target[cid] = tg
            continue

        own_slot = obs.entity_id_to_idx.get(cid)

        cx, cy = int(c["x"]), int(c["y"])
        fatigue = int(c.get("fatigue", 0))
        energy = int(c.get("energy", 0))
        cap = int(c.get("storeCapacity", 0))
        free_cap = max(0, cap - energy)
        parts = _active_parts(c)
        has_move = parts.get("move", 0) > 0
        has_work = parts.get("work", 0) > 0
        has_carry = parts.get("carry", 0) > 0
        has_attack = parts.get("attack", 0) > 0
        has_ranged = parts.get("ranged_attack", 0) > 0
        has_heal = parts.get("heal", 0) > 0

        if fatigue <= 0 and has_move:
            if own_slot is not None:
                mt[1:] = obs.entity_mask
                mt[0] = True
                mt[1 + own_slot] = False
            for d in range(1, NUM_MOVE_DIRS):
                dx, dy = DIR_OFFSETS[d]
                if not _tile_blocked_for_creep(cx + dx, cy + dy, terrain, structs_at, user_id):
                    mv[d] = True

        # drop（丢弃能量，无需目标指针）
        if energy > 0:
            wk[WORK_OP_TO_IDX["drop"]] = True

        for i, meta in enumerate(obs.entity_meta):
            kind = meta["kind"]
            obj = meta["obj"]
            oid = str(obj["id"])
            if oid == cid:
                continue
            tx, ty = int(obj.get("x", 0)), int(obj.get("y", 0))
            dist = chebyshev(cx, cy, tx, ty)

            if dist <= WORK_OP_RANGE["harvest"] and has_work:
                if kind == "source" and int(obj.get("energy", 0)) > 0:
                    tg[WORK_OP_TO_IDX["harvest"], i] = True
                elif kind == "mineral" and int(obj.get("mineralAmount", 0)) > 0:
                    has_ext = any(s.get("type") == "extractor" and s.get("user") == user_id for s in structs_at.get((tx, ty), []))
                    if has_ext:
                        tg[WORK_OP_TO_IDX["harvest"], i] = True

            if dist <= WORK_OP_RANGE["pickup"] and free_cap > 0:
                if kind == "resource" and obj.get("resourceType", "energy") == "energy" and int(obj.get("amount", 0)) > 0:
                    tg[WORK_OP_TO_IDX["pickup"], i] = True

            if dist <= WORK_OP_RANGE["withdraw"] and free_cap > 0:
                if kind in ("tombstone", "ruin") and int(obj.get("energy", 0)) > 0:
                    tg[WORK_OP_TO_IDX["withdraw"], i] = True
                elif kind == "structure":
                    st = obj.get("type", "")
                    if st in ENERGY_STORAGE_STRUCTURES and int(obj.get("energy", 0)) > 0:
                        if obj.get("user") in (None, user_id) or st == "container":
                            tg[WORK_OP_TO_IDX["withdraw"], i] = True

            if dist <= WORK_OP_RANGE["transfer"] and energy > 0:
                if kind == "structure":
                    st = obj.get("type", "")
                    ecap = int(obj.get("energyCapacity", 0))
                    if st in ENERGY_STORAGE_STRUCTURES and int(obj.get("energy", 0)) < ecap:
                        if obj.get("user") in (None, user_id) or st == "container":
                            tg[WORK_OP_TO_IDX["transfer"], i] = True
                elif kind == "creep" and obj.get("user") == user_id and not obj.get("spawning", False):
                    ccap = int(obj.get("storeCapacity", 0))
                    if int(obj.get("energy", 0)) < ccap:
                        tg[WORK_OP_TO_IDX["transfer"], i] = True

            if dist <= WORK_OP_RANGE["build"] and has_work and has_carry and energy > 0:
                if kind == "constructionSite" and obj.get("user") == user_id:
                    tg[WORK_OP_TO_IDX["build"], i] = True

            if dist <= WORK_OP_RANGE["upgradeController"] and has_work and has_carry and energy > 0:
                if kind == "controller" and obj.get("user") == user_id:
                    tg[WORK_OP_TO_IDX["upgradeController"], i] = True

            if dist <= WORK_OP_RANGE["repair"] and has_work and has_carry and energy > 0:
                if kind == "structure":
                    h = int(obj.get("hits", 0))
                    hm = int(obj.get("hitsMax", 0))
                    if hm > 0 and h < hm:
                        if obj.get("user") in (None, user_id) or obj.get("type") in ("road", "container", "constructedWall"):
                            tg[WORK_OP_TO_IDX["repair"], i] = True

            if dist <= WORK_OP_RANGE["dismantle"] and has_work and kind == "structure":
                if int(obj.get("hits", 0)) > 0 and structure_has_construction_cost(str(obj.get("type", ""))):
                    tg[WORK_OP_TO_IDX["dismantle"], i] = True

            if dist <= WORK_OP_RANGE["attack"] and has_attack:
                if kind in ("creep", "structure") and obj.get("user") != user_id and obj.get("type") != "controller":
                    if kind == "creep" or int(obj.get("hits", 0)) > 0:
                        tg[WORK_OP_TO_IDX["attack"], i] = True

            if dist <= WORK_OP_RANGE["rangedAttack"] and has_ranged:
                if kind in ("creep", "structure") and obj.get("user") != user_id and obj.get("type") != "controller":
                    if kind == "creep" or int(obj.get("hits", 0)) > 0:
                        tg[WORK_OP_TO_IDX["rangedAttack"], i] = True

            if dist <= WORK_OP_RANGE["heal"] and has_heal:
                if kind == "creep" and obj.get("user") == user_id and not obj.get("spawning", False):
                    if int(obj.get("hits", 0)) < int(obj.get("hitsMax", 0)):
                        tg[WORK_OP_TO_IDX["heal"], i] = True

        # 若自身受损且拥有 HEAL（治疗）部位，允许原地自愈。
        if has_heal and int(c.get("hits", 0)) < int(c.get("hitsMax", 0)) and cid in obs.entity_id_to_idx:
            tg[WORK_OP_TO_IDX["heal"], obs.entity_id_to_idx[cid]] = True

        wk[WORK_OP_TO_IDX["suicide"]] = True

        for op_name in WORK_OP_RANGE:
            op_idx = WORK_OP_TO_IDX[op_name]
            if tg[op_idx].any():
                wk[op_idx] = True

        creep_move[cid] = mv
        creep_move_target[cid] = mt
        creep_work[cid] = wk
        creep_target[cid] = tg

    # --- 2. Spawns ---
    spawn_op: dict[str, np.ndarray] = {}
    spawn_dir: dict[str, np.ndarray] = {}
    spawn_target: dict[str, np.ndarray] = {}

    for s in snapshot.get("structures", []):
        if s.get("type") != "spawn" or s.get("user") != user_id:
            continue
        sid = str(s["id"])
        sx, sy = int(s["x"]), int(s["y"])
        sop = np.zeros((NUM_SPAWN_OPS,), dtype=bool)
        sop[0] = True
        sdir = np.zeros((NUM_SPAWN_DIRS,), dtype=bool)
        stg = np.zeros((NUM_SPAWN_OPS, n_slots), dtype=bool)

        is_spawning = isinstance(s.get("spawning"), dict)
        if not is_spawning:
            for d in range(1, NUM_MOVE_DIRS):
                dx, dy = DIR_OFFSETS[d]
                if not _tile_blocked_for_creep(sx + dx, sy + dy, terrain, structs_at, user_id):
                    sdir[d - 1] = True
            if energy_avail >= MIN_SPAWN_ENERGY and sdir.any():
                sop[SPAWN_OP_TO_IDX["createCreep"]] = True

        # 对齐官方引擎：recycleCreep（回收 creep）不检查 spawning 状态；renewCreep（续命 creep）会检查。
        for i, meta in enumerate(obs.entity_meta):
            if meta["kind"] != "creep":
                continue
            c = meta["obj"]
            if c.get("user") != user_id or c.get("spawning", False):
                continue
            if chebyshev(sx, sy, int(c["x"]), int(c["y"])) > 1:
                continue
            stg[SPAWN_OP_TO_IDX["recycleCreep"], i] = True
            if not is_spawning:
                body_types = [p.get("type", "") for p in c.get("body", [])]
                n_parts = len(body_types)
                if n_parts > 0 and "claim" not in body_types:
                    ttl = c.get("ttl")
                    effect = int(SPAWN_RENEW_RATIO * CREEP_LIFE_TIME / CREEP_SPAWN_TIME / n_parts)
                    cost = int(np.ceil(SPAWN_RENEW_RATIO * creep_body_cost(body_types) / CREEP_SPAWN_TIME / n_parts))
                    if ttl is not None and int(ttl) + effect <= CREEP_LIFE_TIME and energy_avail >= cost:
                        stg[SPAWN_OP_TO_IDX["renewCreep"], i] = True

        if stg[SPAWN_OP_TO_IDX["renewCreep"]].any():
            sop[SPAWN_OP_TO_IDX["renewCreep"]] = True
        if stg[SPAWN_OP_TO_IDX["recycleCreep"]].any():
            sop[SPAWN_OP_TO_IDX["recycleCreep"]] = True

        spawn_op[sid] = sop
        spawn_dir[sid] = sdir
        spawn_target[sid] = stg

    # --- 3. Towers ---
    tower_op: dict[str, np.ndarray] = {}
    tower_target: dict[str, np.ndarray] = {}
    for s in snapshot.get("structures", []):
        if s.get("type") != "tower" or s.get("user") != user_id:
            continue
        tid = str(s["id"])
        top = np.zeros((NUM_TOWER_OPS,), dtype=bool)
        top[0] = True
        ttg = np.zeros((NUM_TOWER_OPS, n_slots), dtype=bool)
        if int(s.get("energy", 0)) >= TOWER_ENERGY_COST:
            for i, meta in enumerate(obs.entity_meta):
                kind = meta["kind"]
                obj = meta["obj"]
                if kind == "creep" and obj.get("user") != user_id and not obj.get("spawning", False):
                    ttg[TOWER_OP_TO_IDX["attack"], i] = True
                elif kind == "creep" and obj.get("user") == user_id and not obj.get("spawning", False):
                    if int(obj.get("hits", 0)) < int(obj.get("hitsMax", 0)):
                        ttg[TOWER_OP_TO_IDX["heal"], i] = True
                elif kind == "structure":
                    hm = int(obj.get("hitsMax", 0))
                    if hm > 0 and int(obj.get("hits", 0)) < hm:
                        if obj.get("user") in (None, user_id) or obj.get("type") in ("road", "container", "constructedWall"):
                            ttg[TOWER_OP_TO_IDX["repair"], i] = True
            for op_name in ("attack", "heal", "repair"):
                oi = TOWER_OP_TO_IDX[op_name]
                if ttg[oi].any():
                    top[oi] = True
        tower_op[tid] = top
        tower_target[tid] = ttg

    # --- 4. Links ---
    link_target: dict[str, np.ndarray] = {}
    my_links = [s for s in snapshot.get("structures", []) if s.get("type") == "link" and s.get("user") == user_id]
    for lk in my_links:
        lid = str(lk["id"])
        lmask = np.zeros((1 + n_slots,), dtype=bool)
        lmask[0] = True
        if int(lk.get("cooldown", 0)) == 0 and int(lk.get("energy", 0)) > 0:
            for other in my_links:
                oid = str(other["id"])
                if oid == lid:
                    continue
                if int(other.get("energy", 0)) < int(other.get("energyCapacity", 0)) and oid in obs.entity_id_to_idx:
                    lmask[1 + obs.entity_id_to_idx[oid]] = True
        link_target[lid] = lmask

    # --- 5. 全局放工地 & 6. 拆建筑/撤工地指针（含唯一母巢防自杀硬锁） ---
    build_type, build_xy = compute_build_masks(rcl, terrain, structs_at, sites_at, minerals_at, struct_used_counts)
    remove_ptr = compute_remove_mask(obs, user_id, ctrl_owner, has_hostile_creep, my_spawn_count)

    return ActionMasks(
        creep_move=creep_move,
        creep_move_target=creep_move_target,
        creep_work=creep_work,
        creep_target=creep_target,
        spawn_op=spawn_op,
        spawn_dir=spawn_dir,
        spawn_target=spawn_target,
        spawn_energy_available=energy_avail,
        tower_op=tower_op,
        tower_target=tower_target,
        link_target=link_target,
        build_type=build_type,
        build_xy=build_xy,
        remove_ptr=remove_ptr,
    )

def backfill_legacy_work_masks(
    mc_wk_mask: np.ndarray,
    active_slots: np.ndarray,
    entities: np.ndarray,
    entity_mask: np.ndarray,
    entity_xy: np.ndarray,
    my_creep_mask: np.ndarray,
    t_eff: int,
) -> None:
    """离线 `.npz` 解包辅助：给旧 12 位 `mc_wk_mask` 按官方物理规则补齐 `dismantle`/`suicide` 两位。

    纯输入→输出原位更新切片掩码，不修改在线 `compute_action_masks` 与 `compute_body_step_mask` 的任何物理规则。
    与 `compute_action_masks` 的非孵化分支一致：suicide 对所有非孵化活跃己方 creep 放行；dismantle 对非孵化、
    有活跃 WORK 且切比雪夫 <=1 存在可建造类型（structure_has_construction_cost）且 hits>0 建筑放行。
    """
    from zero.schema import (
        ACTIVE_WORK_COUNT_COL,
        HITS_RATIO_COL,
        SPAWNING_FLAG_COL,
        WORK_OP_TO_IDX,
    )
    m = mc_wk_mask[:t_eff]
    act = active_slots[:t_eff]
    ent_m = entity_mask[:t_eff]
    is_struct = entities[:t_eff, :, ENTITY_KIND_TO_IDX["structure"]] > 0.5
    has_struct_type = entities[:t_eff, :, NUM_ENTITY_KINDS : NUM_ENTITY_KINDS + NUM_STRUCTURES].max(axis=-1) > 0.5
    dm_tgt = is_struct & has_struct_type & (entities[:t_eff, :, HITS_RATIO_COL] > 0.0) & ent_m
    if bool(dm_tgt.any()) and bool(act.any()):
        xs = entity_xy[:t_eff, :, 0]
        ys = entity_xy[:t_eff, :, 1]
        dx = np.abs(xs[:, :, None] - xs[:, None, :])
        dy = np.abs(ys[:, :, None] - ys[:, None, :])
        has_dm_near = ((np.maximum(dx, dy) <= 1) & dm_tgt[:, None, :]).any(axis=-1)
    else:
        has_dm_near = np.zeros((t_eff, m.shape[1]), dtype=bool)
    has_work = entities[:t_eff, :, ACTIVE_WORK_COUNT_COL] > 0.0
    m[:, :, WORK_OP_TO_IDX["suicide"]] |= act & my_creep_mask[:t_eff] & (entities[:t_eff, :, SPAWNING_FLAG_COL] < 0.5)
    non_spawning = (entities[:t_eff, :, SPAWNING_FLAG_COL] < 0.5) & my_creep_mask[:t_eff]
    m[:, :, WORK_OP_TO_IDX["dismantle"]] |= act & non_spawning & has_work & has_dm_near
