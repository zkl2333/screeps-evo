"""确定性观测编码器：生成 29×50×50 空间网格 + N_max×D_e 实体表 + 全局标量特征。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from zero.pathfinder import BFS_NORM_STEPS, cached_bfs_grids
from zero.schema import (
    BFS_ENTITY_COL_START,
    BFS_ENTITY_FEATURE_DIM,
    BODY_PART_TO_IDX,
    CREEP_LIFE_TIME,
    ENTITY_KIND_TO_IDX,
    MAX_TICKS,
    N_MAX_ENTITIES,
    NUM_BODY_PARTS,
    NUM_STRUCTURES,
    ROOM_SIZE,
    SOURCE_ENERGY_CAPACITY,
    SOURCE_ENERGY_REGEN_TIME,
    SPATIAL_CHANNELS,
    STRUCTURE_TO_IDX,
    controller_limit,
    entity_feature_dim,
    global_feature_dim,
)


@dataclass
class EncodedObs:
    spatial: np.ndarray        # (29, 50, 50) float32
    entities: np.ndarray       # (N_max, D_e) float32
    entity_mask: np.ndarray    # (N_max,) bool，True 表示有效实体
    entity_ids: list[str]      # 长度 <= N_max，槽位下标 -> 对象 ID
    entity_id_to_idx: dict[str, int]
    entity_meta: list[dict[str, Any]]  # 与 entity_ids 对齐的原始元数据（供掩码与编解码器使用）
    globals: np.ndarray        # (D_g,) float32


def parse_terrain_codes(terrain_str: str) -> np.ndarray:
    """将 2500 字符的数据库地形字符串解析为 (50, 50) uint8 数组（下标顺序 [y, x]）。"""
    arr = np.frombuffer(terrain_str.encode("ascii"), dtype=np.uint8) - ord("0")
    return arr.reshape(ROOM_SIZE, ROOM_SIZE)


def _log1p_norm(value: float, scale: float = 10.0) -> float:
    return math.log1p(max(0.0, value)) / scale


def _count_body(body: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    alive = np.zeros(NUM_BODY_PARTS, dtype=np.float32)
    active = np.zeros(NUM_BODY_PARTS, dtype=np.float32)
    for part in body:
        idx = BODY_PART_TO_IDX.get(part.get("type", ""))
        if idx is None:
            continue
        alive[idx] += 1.0
        if part.get("hits", 0) > 0:
            active[idx] += 1.0
    return alive, active


def _build_entity_list(snapshot: dict[str, Any], user_id: str) -> list[dict[str, Any]]:
    """按固定优先级收集房间可交互对象，确保己方 creep、母巢、能量源与控制器排在前列。"""
    my_creeps: list[dict[str, Any]] = []
    other_creeps: list[dict[str, Any]] = []
    my_structs: list[dict[str, Any]] = []
    other_structs: list[dict[str, Any]] = []
    sites: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    ctrl_list: list[dict[str, Any]] = []
    resources: list[dict[str, Any]] = []
    tombstones: list[dict[str, Any]] = []
    ruins: list[dict[str, Any]] = []
    minerals: list[dict[str, Any]] = []

    for c in snapshot.get("creeps", []):
        item = {"kind": "creep", "obj": c}
        (my_creeps if c.get("user") == user_id else other_creeps).append(item)

    for s in snapshot.get("structures", []):
        if s.get("type") not in STRUCTURE_TO_IDX:
            continue
        item = {"kind": "structure", "obj": s}
        (my_structs if s.get("user") == user_id else other_structs).append(item)

    for cs in snapshot.get("constructionSites", []):
        sites.append({"kind": "constructionSite", "obj": cs})

    for src in snapshot.get("sources", []):
        sources.append({"kind": "source", "obj": src})

    ctrl = snapshot.get("controller")
    if isinstance(ctrl, dict) and ctrl.get("id"):
        ctrl_list.append({"kind": "controller", "obj": ctrl})

    for r in snapshot.get("resources", []):
        resources.append({"kind": "resource", "obj": r})

    for t in snapshot.get("tombstones", []):
        tombstones.append({"kind": "tombstone", "obj": t})

    for ru in snapshot.get("ruins", []):
        ruins.append({"kind": "ruin", "obj": ru})

    for m in snapshot.get("minerals", []):
        minerals.append({"kind": "mineral", "obj": m})

    # 优先保留核心可交互对象，防止实体表在 N_max 截断时丢掉能量源、控制器、母巢或 creep。
    def struct_priority(item: dict[str, Any]) -> tuple[int, str]:
        st = item["obj"].get("type", "")
        rank = 0 if st in ("spawn", "tower", "link", "storage", "container", "extension") else (1 if st != "road" else 2)
        return (rank, item["obj"].get("id", ""))

    my_structs.sort(key=struct_priority)
    other_structs.sort(key=struct_priority)
    return (
        ctrl_list
        + sources
        + my_creeps
        + my_structs
        + sites
        + resources
        + tombstones
        + ruins
        + other_creeps
        + other_structs
        + minerals
    )


def encode_observation(
    snapshot: dict[str, Any],
    terrain_str: str,
    n_max: int = N_MAX_ENTITIES,
) -> EncodedObs:
    """将房间快照 S_t 确定性编码为固定形状的 float32 张量。"""
    user_id: str = snapshot.get("userId", "")
    terrain = parse_terrain_codes(terrain_str)

    spatial = np.zeros((SPATIAL_CHANNELS, ROOM_SIZE, ROOM_SIZE), dtype=np.float32)

    # 0..2：静态地形（平地、沼泽、天然墙壁；编码 3 同时带有墙与沼泽位）。
    is_wall = (terrain & 1) != 0
    is_swamp = (terrain & 2) != 0
    spatial[0] = (~is_wall & ~is_swamp).astype(np.float32)
    spatial[1] = is_swamp.astype(np.float32)
    spatial[2] = is_wall.astype(np.float32)

    # 3..6：固定能量源、再生倒计时、控制器与矿物预留层
    for src in snapshot.get("sources", []):
        x, y = int(src["x"]), int(src["y"])
        cap = max(1.0, float(src.get("energyCapacity", SOURCE_ENERGY_CAPACITY)))
        spatial[3, y, x] = float(src.get("energy", 0)) / cap
        ttr = src.get("ticksToRegeneration")
        if ttr is not None:
            spatial[4, y, x] = float(ttr) / SOURCE_ENERGY_REGEN_TIME

    ctrl = snapshot.get("controller")
    if isinstance(ctrl, dict) and "x" in ctrl and "y" in ctrl:
        spatial[5, int(ctrl["y"]), int(ctrl["x"])] = 1.0

    for m in snapshot.get("minerals", []):
        spatial[6, int(m["y"]), int(m["x"])] = 1.0

    # 7..22：16 种建筑空间分布掩码
    # 23..25：建筑生命值比例、建筑存能比例（log1p）、工地剩余建造进度比例（log1p）
    struct_counts: dict[str, int] = {k: 0 for k in STRUCTURE_TO_IDX}
    for s in snapshot.get("structures", []):
        st = s.get("type", "")
        sidx = STRUCTURE_TO_IDX.get(st)
        if sidx is None:
            continue
        x, y = int(s["x"]), int(s["y"])
        spatial[7 + sidx, y, x] = 1.0
        hits_max = float(s.get("hitsMax", 0))
        if hits_max > 0:
            spatial[23, y, x] = max(spatial[23, y, x], float(s.get("hits", 0)) / hits_max)
        en = float(s.get("energy", 0))
        if en > 0:
            spatial[24, y, x] = max(spatial[24, y, x], _log1p_norm(en))
        if s.get("user") == user_id or st in ("road", "container", "constructedWall"):
            struct_counts[st] = struct_counts.get(st, 0) + 1

    for cs in snapshot.get("constructionSites", []):
        st = cs.get("structureType", "")
        x, y = int(cs["x"]), int(cs["y"])
        rem = max(0.0, float(cs.get("progressTotal", 0)) - float(cs.get("progress", 0)))
        spatial[25, y, x] = max(spatial[25, y, x], _log1p_norm(rem))
        if cs.get("user") == user_id and st in struct_counts:
            struct_counts[st] += 1

    # 26..28：可拾取能量（掉落/墓碑/废墟）、己方 creep 占位、非己方 creep 占位
    for r in snapshot.get("resources", []):
        if r.get("resourceType", "energy") == "energy":
            x, y = int(r["x"]), int(r["y"])
            spatial[26, y, x] = max(spatial[26, y, x], _log1p_norm(float(r.get("amount", 0))))
    for t in snapshot.get("tombstones", []):
        en = float(t.get("energy", 0))
        if en > 0:
            x, y = int(t["x"]), int(t["y"])
            spatial[26, y, x] = max(spatial[26, y, x], _log1p_norm(en))
    for ru in snapshot.get("ruins", []):
        en = float(ru.get("energy", 0))
        if en > 0:
            x, y = int(ru["x"]), int(ru["y"])
            spatial[26, y, x] = max(spatial[26, y, x], _log1p_norm(en))

    for c in snapshot.get("creeps", []):
        x, y = int(c["x"]), int(c["y"])
        if c.get("user") == user_id:
            spatial[27, y, x] = 1.0
        else:
            spatial[28, y, x] = 1.0

    # 实体清单表（N_max, D_e）
    d_e = entity_feature_dim()
    entities = np.zeros((n_max, d_e), dtype=np.float32)
    entity_mask = np.zeros((n_max,), dtype=bool)
    entity_ids: list[str] = []
    entity_id_to_idx: dict[str, int] = {}
    entity_meta: list[dict[str, Any]] = []

    items = _build_entity_list(snapshot, user_id)[:n_max]
    sources_xy = tuple((int(s["x"]), int(s["y"])) for s in snapshot.get("sources", []))
    ctrl_xy_bfs = (int(ctrl["x"]), int(ctrl["y"])) if isinstance(ctrl, dict) and "x" in ctrl else None
    spawns_xy = tuple(
        (int(s["x"]), int(s["y"]))
        for s in snapshot.get("structures", [])
        if s.get("type") == "spawn" and s.get("user") == user_id
    )
    if not spawns_xy:
        spawns_xy = tuple(
            (int(s["x"]), int(s["y"]))
            for s in snapshot.get("structures", [])
            if s.get("type") == "spawn"
        )
    bfs_grids = cached_bfs_grids(terrain_str, sources_xy, ctrl_xy_bfs, spawns_xy)

    for i, item in enumerate(items):
        kind = item["kind"]
        obj = item["obj"]
        oid = str(obj["id"])
        entity_mask[i] = True
        entity_ids.append(oid)
        entity_id_to_idx[oid] = i
        entity_meta.append(item)

        vec = entities[i]
        vec[ENTITY_KIND_TO_IDX[kind]] = 1.0
        off = len(ENTITY_KIND_TO_IDX)

        st = obj.get("type", "") if kind == "structure" else obj.get("structureType", "") if kind == "constructionSite" else ""
        if st in STRUCTURE_TO_IDX:
            vec[off + STRUCTURE_TO_IDX[st]] = 1.0
        off += NUM_STRUCTURES

        owner = obj.get("user")
        if owner == user_id:
            vec[off] = 1.0
        elif owner is None or owner == "":
            vec[off + 2] = 1.0
        else:
            vec[off + 1] = 1.0
        off += 3

        vec[off] = float(obj.get("x", 0)) / 49.0
        vec[off + 1] = float(obj.get("y", 0)) / 49.0
        off += 2

        hits = float(obj.get("hits", 0))
        hits_max = float(obj.get("hitsMax", 0))
        vec[off] = (hits / hits_max) if hits_max > 0 else 0.0

        if kind == "resource":
            en = float(obj.get("amount", 0)) if obj.get("resourceType", "energy") == "energy" else 0.0
            cap = en
        else:
            en = float(obj.get("energy", 0))
            cap = float(obj.get("energyCapacity", obj.get("storeCapacity", 0)))
        vec[off + 1] = _log1p_norm(en)
        vec[off + 2] = _log1p_norm(cap)
        vec[off + 3] = (en / cap) if cap > 0 else 0.0
        off += 4

        cooldown = float(obj.get("cooldown", 0))
        vec[off] = min(1.0, cooldown / 50.0)
        spawning_info = obj.get("spawning")
        if kind == "structure" and isinstance(spawning_info, dict):
            need = max(1.0, float(spawning_info.get("needTime", 1)))
            rem = float(spawning_info.get("remainingTime", 0))
            vec[off + 1] = max(0.0, min(1.0, rem / need))
        if kind == "constructionSite":
            ptot = max(1.0, float(obj.get("progressTotal", 1)))
            vec[off + 2] = float(obj.get("progress", 0)) / ptot
        off += 3

        if kind == "creep":
            ttl = obj.get("ttl")
            vec[off] = (float(ttl) / CREEP_LIFE_TIME) if ttl is not None else 0.0
            vec[off + 1] = min(1.0, float(obj.get("fatigue", 0)) / 100.0)
            vec[off + 2] = 1.0 if obj.get("spawning") else 0.0
            alive, active = _count_body(obj.get("body", []))
            vec[off + 3 : off + 3 + NUM_BODY_PARTS] = alive / 50.0
            vec[off + 3 + NUM_BODY_PARTS : off + 3 + 2 * NUM_BODY_PARTS] = active / 50.0

        ex, ey = int(obj.get("x", 0)), int(obj.get("y", 0))
        ex_c, ey_c = min(max(ex, 0), ROOM_SIZE - 1), min(max(ey, 0), ROOM_SIZE - 1)
        for gi in range(BFS_ENTITY_FEATURE_DIM):
            vec[BFS_ENTITY_COL_START + gi] = float(bfs_grids[gi][ey_c, ex_c]) / BFS_NORM_STEPS

    # 全局标量特征
    d_g = global_feature_dim()
    glob = np.zeros((d_g,), dtype=np.float32)
    rcl = int(ctrl.get("level", 1)) if isinstance(ctrl, dict) else 1
    glob[0] = float(snapshot.get("tick", 0)) / MAX_TICKS
    if 1 <= rcl <= 8:
        glob[1 + (rcl - 1)] = 1.0
    off_g = 9
    if isinstance(ctrl, dict):
        ptot = float(ctrl.get("progressTotal", 0))
        glob[off_g] = (float(ctrl.get("progress", 0)) / ptot) if ptot > 0 else 0.0
    off_g += 1

    en_avail = float(snapshot.get("energyAvailable", 0))
    en_cap = float(snapshot.get("energyCapacityAvailable", 0))
    glob[off_g] = _log1p_norm(en_avail)
    glob[off_g + 1] = _log1p_norm(en_cap)
    glob[off_g + 2] = (en_avail / en_cap) if en_cap > 0 else 0.0
    off_g += 3

    my_creep_count = sum(1 for c in snapshot.get("creeps", []) if c.get("user") == user_id)
    glob[off_g] = my_creep_count / 50.0
    glob[off_g + 1] = len(snapshot.get("constructionSites", [])) / 50.0
    off_g += 2

    for st, sidx in STRUCTURE_TO_IDX.items():
        limit = controller_limit(st, rcl)
        used = struct_counts.get(st, 0)
        rem = max(0, limit - used)
        denom = max(1, limit)
        glob[off_g + sidx] = float(rem) / float(denom) if limit > 0 else 0.0

    return EncodedObs(
        spatial=spatial,
        entities=entities,
        entity_mask=entity_mask,
        entity_ids=entity_ids,
        entity_id_to_idx=entity_id_to_idx,
        entity_meta=entity_meta,
        globals=glob,
    )
