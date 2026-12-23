"""原生 UserIntents 物理合法性纯函数校验器（对照 compute_action_masks 全头核验）。"""

from __future__ import annotations

from typing import Any

from zero.schema import (
    BODYPART_COST,
    BODY_PART_TO_IDX,
    MAX_CREEP_SIZE,
    NUM_WORK_OPS,
    STRUCTURES_16,
    SPAWN_OP_TO_IDX,
    TOWER_OPS,
    TOWER_OP_TO_IDX,
    WORK_OP_TO_IDX,
)


def intents_physical_errors(
    intents: dict[str, Any],
    snap: dict[str, Any],
    obs: Any,
    masks: Any,
) -> list[str]:
    """校验解码后的原生 `UserIntents` 是否 100% 满足 `compute_action_masks` 物理合法集合。"""
    errs: list[str] = []
    uid = str(snap.get("userId", ""))
    op_name_to_idx = WORK_OP_TO_IDX
    for oid, acts in intents.items():
        if oid == "room":
            for cs_entry in acts.get("createConstructionSite", []):
                st = cs_entry.get("structureType", "")
                bx, by = int(cs_entry["x"]), int(cs_entry["y"])
                bidx = STRUCTURES_16.index(st) + 1 if st in STRUCTURES_16 else 0
                if bidx == 0 or not masks.build_type[bidx] or not masks.build_xy[bidx, by, bx]:
                    errs.append(f"illegal createConstructionSite {st}@({bx},{by})")
            for key in ("removeConstructionSite", "destroyStructure"):
                for entry in acts.get(key, []):
                    tid = str(entry.get("id", ""))
                    sl = obs.entity_id_to_idx.get(tid)
                    if sl is None or not masks.remove_ptr[1 + sl]:
                        errs.append(f"illegal {key} id={tid}")
            continue
        cobj = next((c for c in snap.get("creeps", []) if str(c["id"]) == oid and c.get("user") == uid), None)
        if cobj is not None:
            for name, payload in acts.items():
                if name == "move":
                    d = int(payload.get("direction", 0))
                    if not (0 <= d < masks.creep_move[oid].shape[0] and masks.creep_move[oid][d]):
                        errs.append(f"illegal move dir={d} creep={oid}")
                elif name in op_name_to_idx:
                    wi = op_name_to_idx[name]
                    if wi >= NUM_WORK_OPS or not masks.creep_work[oid][wi]:
                        errs.append(f"illegal work op {name} on creep {oid}")
                    if wi in (1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12):
                        tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
                        sl = obs.entity_id_to_idx.get(tid)
                        if sl is None or not masks.creep_target[oid][wi][sl]:
                            errs.append(f"illegal target {name} id={tid} on creep {oid}")
            continue
        if oid in masks.spawn_op:
            for name, payload in acts.items():
                if name == "createCreep":
                    si = SPAWN_OP_TO_IDX["createCreep"]
                    if not masks.spawn_op[oid][si]:
                        errs.append(f"illegal spawn_op createCreep on spawn {oid}")
                    body = payload.get("body", []) if isinstance(payload, dict) else []
                    if not isinstance(body, list) or not (1 <= len(body) <= MAX_CREEP_SIZE):
                        errs.append(f"illegal createCreep body length on spawn {oid}: {len(body) if isinstance(body, list) else type(body)}")
                    else:
                        total_cost = sum(BODYPART_COST.get(str(part), 10**9) for part in body)
                        invalid_parts = [part for part in body if part not in BODY_PART_TO_IDX]
                        if invalid_parts:
                            errs.append(f"illegal body parts on spawn {oid}: {invalid_parts}")
                        if total_cost > int(masks.spawn_energy_available):
                            errs.append(f"createCreep cost {total_cost} exceeds energyAvailable {masks.spawn_energy_available} on spawn {oid}")
                    dirs = payload.get("directions") if isinstance(payload, dict) else None
                    if dirs is not None:
                        dir_ok = False
                        if isinstance(dirs, list) and dirs:
                            for d in dirs:
                                try:
                                    di = int(d)
                                except (TypeError, ValueError):
                                    continue
                                if 1 <= di <= 8 and bool(masks.spawn_dir[oid][di - 1]):
                                    dir_ok = True
                        if not dir_ok:
                            errs.append(f"illegal spawn_dir {dirs} on spawn {oid}")
                elif name in ("renewCreep", "recycleCreep"):
                    si = SPAWN_OP_TO_IDX[name]
                    if not masks.spawn_op[oid][si]:
                        errs.append(f"illegal {name} op on spawn {oid}")
                    tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
                    sl = obs.entity_id_to_idx.get(tid)
                    if sl is None or sl >= masks.spawn_target[oid][si].shape[0] or not masks.spawn_target[oid][si][sl]:
                        errs.append(f"illegal {name} target id={tid} on spawn {oid}")
            continue
        if oid in masks.tower_op:
            for name, payload in acts.items():
                if name in TOWER_OPS and name != "noop":
                    ti = TOWER_OP_TO_IDX[name]
                    if not masks.tower_op[oid][ti]:
                        errs.append(f"illegal tower_op {name} on tower {oid}")
                    tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
                    sl = obs.entity_id_to_idx.get(tid)
                    if sl is None or sl >= masks.tower_target[oid][ti].shape[0] or not masks.tower_target[oid][ti][sl]:
                        errs.append(f"illegal tower_target {name} id={tid} on tower {oid}")
            continue
        if oid in masks.link_target:
            for name, payload in acts.items():
                if name == "transfer":
                    tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
                    sl = obs.entity_id_to_idx.get(tid)
                    lmask = masks.link_target[oid]
                    if sl is None or (1 + sl) >= lmask.shape[0] or not lmask[1 + sl]:
                        errs.append(f"illegal link transfer target id={tid} on link {oid}")
    return errs
