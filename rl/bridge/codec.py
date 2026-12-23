"""模型结构化动作与原生 Screeps `UserIntents`（玩家意图）双向编解码器。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from zero.obs import EncodedObs
from zero.schema import (
    BODY_PARTS,
    DIR_OFFSETS,
    NON_PHYSICAL_ROOM_INTENTS,
    SPAWN_OPS,
    STRUCTURES_16,
    TOWER_OPS,
    WORK_OPS,
)

# 不改变物理模拟状态的纯展示/偏好类意图。
COSMETIC_CREEP_INTENTS: frozenset[str] = frozenset({"say", "signController", "notifyWhenAttacked"})
COSMETIC_ROOM_INTENTS: frozenset[str] = NON_PHYSICAL_ROOM_INTENTS


@dataclass
class CreepAction:
    move_target: int = 0  # 0=stay（原地不动），1..N=obs 实体表槽位+1
    raw_move_dir: int = 0  # 仅供老师轨迹打包/审计记录原始方向，不进模型动作空间
    work_op: int = 0
    target_idx: int | None = None


@dataclass
class SpawnAction:
    spawn_op: int = 0
    body_seq: list[int] = field(default_factory=list)  # token ids: 1..8, terminated by 0
    spawn_dir: int | None = None  # 0..7 -> directions 1..8
    target_idx: int | None = None  # for renewCreep / recycleCreep


@dataclass
class TowerAction:
    tower_op: int = 0
    target_idx: int | None = None


@dataclass
class StructuredActions:
    creeps: dict[str, CreepAction] = field(default_factory=dict)
    spawns: dict[str, SpawnAction] = field(default_factory=dict)
    towers: dict[str, TowerAction] = field(default_factory=dict)
    links: dict[str, int] = field(default_factory=dict)  # 0=noop, 1+entity_idx
    build_type: int = 0  # 0=noop, 1..16=STRUCTURES_16
    build_xy: tuple[int, int] | None = None
    remove_ptr: int = 0  # 0=noop, 1+entity_idx


def strip_non_physical_intents(room_intents: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """从 `room_intents` 中剥离无物理效果的旗帜类意图，返回新字典及剥离计数。"""
    cleaned: dict[str, Any] = {}
    stripped: dict[str, int] = {}
    for obj_id, actions in room_intents.items():
        if not isinstance(actions, dict):
            continue
        if obj_id == "room":
            kept: dict[str, Any] = {}
            for name, payload in actions.items():
                if name in COSMETIC_ROOM_INTENTS:
                    cnt = len(payload) if isinstance(payload, list) else 1
                    stripped[f"room.{name}"] = stripped.get(f"room.{name}", 0) + cnt
                else:
                    kept[name] = payload
            if kept:
                cleaned[obj_id] = kept
        else:
            cleaned[obj_id] = dict(actions)
    return cleaned, stripped


def _extract_creep_direction(move_payload: Any, creep_obj: dict[str, Any], obs: EncodedObs) -> int | None:
    if not isinstance(move_payload, dict):
        return None
    d = move_payload.get("direction")
    if d is not None:
        try:
            di = int(d)
            if 1 <= di <= 8:
                return di
        except (TypeError, ValueError):
            pass
    target_id = move_payload.get("id")
    if target_id and target_id in obs.entity_id_to_idx:
        tmeta = obs.entity_meta[obs.entity_id_to_idx[target_id]]
        dx = int(tmeta["obj"]["x"]) - int(creep_obj["x"])
        dy = int(tmeta["obj"]["y"]) - int(creep_obj["y"])
        for idx, off in enumerate(DIR_OFFSETS):
            if off == (dx, dy) and idx > 0:
                return idx
    return None


def _spawn_center(snapshot: dict[str, Any], user_id: str) -> tuple[int, int]:
    for s in snapshot.get("structures", []):
        if s.get("type") == "spawn" and s.get("user") == user_id:
            return int(s["x"]), int(s["y"])
    return (25, 25)


def decode_actions_to_intents(
    actions: StructuredActions,
    snapshot: dict[str, Any],
    obs: EncodedObs,
    creep_name_fn: Any | None = None,
    path_cache: Any | None = None,
) -> dict[str, Any]:
    """将结构化模型动作解码回 `krebs` 原生房间 `UserIntents`。

    `move_target` 通过调用方显式传入的 `PathCache`（`zero.pathfinder.PathCache`）翻译为标准
    `move: {direction}`；`move_target > 0` 时必须显式提供 `path_cache`（不藏隐式全局寻路缓存）。
    """
    from zero.pathfinder import obstacle_and_road_sets, resolve_arrive_range

    room_name = snapshot.get("room", "")
    intents: dict[str, Any] = {}
    creep_by_id = {str(c["id"]): c for c in snapshot.get("creeps", [])}
    tick_now = int(snapshot.get("tick", 0))
    blocked_xy, road_xy = obstacle_and_road_sets(snapshot, str(snapshot.get('userId', ''))) if path_cache is not None else (set(), set())

    for cid, ca in actions.creeps.items():
        obj_i: dict[str, Any] = {}
        cobj = creep_by_id.get(cid)
        if ca.move_target == 0:
            if path_cache is not None:
                path_cache.forget(cid)
        elif 1 <= ca.move_target <= len(obs.entity_meta):
            if path_cache is None:
                raise ValueError("move_target > 0 requires explicit PathCache instance")
            tmeta = obs.entity_meta[ca.move_target - 1]
            tobj = tmeta["obj"]
            goal_xy = (int(tobj.get("x", 0)), int(tobj.get("y", 0)))
            goal_id = str(tobj.get("id", ca.move_target))
            arrive_range = resolve_arrive_range(ca.work_op, tmeta["kind"], str(tobj.get("type", tobj.get("structureType", ""))))
            if cobj is not None and not cobj.get("spawning", False) and int(cobj.get("fatigue", 0)) == 0:
                others = {
                    (int(o["x"]), int(o["y"]))
                    for oid, o in creep_by_id.items()
                    if oid != cid and not o.get("spawning", False)
                }
                d = path_cache.direction(
                    cid,
                    (int(cobj["x"]), int(cobj["y"])),
                    goal_id,
                    goal_xy,
                    arrive_range,
                    blocked_xy,
                    others,
                    tick=tick_now,
                    road_xy=road_xy,
                )
                if 1 <= d <= 8:
                    obj_i["move"] = {"direction": int(d)}
        if 1 <= ca.work_op < len(WORK_OPS):
            op_name = WORK_OPS[ca.work_op]
            if op_name == "drop":
                amt = int(cobj.get("energy", 0)) if cobj else 0
                if amt > 0:
                    obj_i["drop"] = {"amount": amt, "resourceType": "energy"}
            elif op_name == "suicide":
                if cobj is not None and not cobj.get("spawning", False):
                    obj_i["suicide"] = {}
            elif op_name == "upgradeController":
                if ca.target_idx is not None and 0 <= ca.target_idx < len(obs.entity_ids):
                    obj_i["upgradeController"] = {"id": obs.entity_ids[ca.target_idx]}
            elif op_name in ("transfer", "withdraw"):
                if ca.target_idx is not None and 0 <= ca.target_idx < len(obs.entity_ids):
                    tid = obs.entity_ids[ca.target_idx]
                    tmeta = obs.entity_meta[ca.target_idx]["obj"] if ca.target_idx < len(obs.entity_meta) else {}
                    if cobj is not None:
                        if op_name == "transfer":
                            c_en = int(cobj.get("energy", 0))
                            t_free = max(0, int(tmeta.get("energyCapacity", tmeta.get("storeCapacity", 0))) - int(tmeta.get("energy", 0)))
                            amt = min(c_en, t_free)
                        else:
                            c_free = max(0, int(cobj.get("storeCapacity", 0)) - int(cobj.get("energy", 0)))
                            t_en = int(tmeta.get("energy", 0))
                            amt = min(c_free, t_en)
                        if amt > 0:
                            obj_i[op_name] = {"id": tid, "amount": amt, "resourceType": "energy"}
            else:
                if ca.target_idx is not None and 0 <= ca.target_idx < len(obs.entity_ids):
                    obj_i[op_name] = {"id": obs.entity_ids[ca.target_idx]}
        if obj_i:
            intents[cid] = obj_i

    for sid, sa in actions.spawns.items():
        if sa.spawn_op <= 0 or sa.spawn_op >= len(SPAWN_OPS):
            continue
        op_name = SPAWN_OPS[sa.spawn_op]
        if op_name == "createCreep":
            body = [BODY_PARTS[tok - 1] for tok in sa.body_seq if 1 <= tok <= len(BODY_PARTS)]
            if not body:
                continue
            name = creep_name_fn(sid) if creep_name_fn else f"z_{snapshot.get('tick', 0)}_{sid[-4:]}"
            payload: dict[str, Any] = {"name": name, "body": body}
            if sa.spawn_dir is not None and 0 <= sa.spawn_dir <= 7:
                payload["directions"] = [sa.spawn_dir + 1]
            intents[sid] = {"createCreep": payload}
        elif op_name in ("renewCreep", "recycleCreep"):
            if sa.target_idx is not None and 0 <= sa.target_idx < len(obs.entity_ids):
                intents[sid] = {op_name: {"id": obs.entity_ids[sa.target_idx]}}

    for tid, ta in actions.towers.items():
        if 1 <= ta.tower_op < len(TOWER_OPS) and ta.target_idx is not None and 0 <= ta.target_idx < len(obs.entity_ids):
            intents[tid] = {TOWER_OPS[ta.tower_op]: {"id": obs.entity_ids[ta.target_idx]}}

    for lid, lptr in actions.links.items():
        if lptr > 0 and (lptr - 1) < len(obs.entity_ids):
            lobj = next((s for s in snapshot.get("structures", []) if str(s["id"]) == lid), None)
            amt = int(lobj.get("energy", 0)) if lobj else 0
            if amt > 0:
                intents[lid] = {"transfer": {"id": obs.entity_ids[lptr - 1], "amount": amt}}

    room_i: dict[str, Any] = {}
    if 1 <= actions.build_type <= len(STRUCTURES_16) and actions.build_xy is not None:
        st = STRUCTURES_16[actions.build_type - 1]
        bx, by = actions.build_xy
        entry: dict[str, Any] = {"roomName": room_name, "x": int(bx), "y": int(by), "structureType": st}
        if st == "spawn":
            entry["name"] = f"Spawn_{snapshot.get('tick', 0)}"
        room_i["createConstructionSite"] = [entry]

    if actions.remove_ptr > 0 and (actions.remove_ptr - 1) < len(obs.entity_meta):
        meta = obs.entity_meta[actions.remove_ptr - 1]
        oid = str(meta["obj"]["id"])
        if meta["kind"] == "constructionSite":
            room_i["removeConstructionSite"] = [{"id": oid}]
        elif meta["kind"] == "structure":
            room_i["destroyStructure"] = [{"id": oid}]

    if room_i:
        intents["room"] = room_i

    return intents


# 兼容旧引用：重新导出老师对齐审计函数。
from bridge.audit import AuditReport, audit_teacher_intents_tick, audit_trace_file  # noqa: E402,F401
