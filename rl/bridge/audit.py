"""针对 `zero.mask` 与 `bridge.codec` 的老师真实动作对齐审计器。"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from bridge.codec import (
    COSMETIC_CREEP_INTENTS,
    COSMETIC_ROOM_INTENTS,
    CreepAction,
    SpawnAction,
    StructuredActions,
    TowerAction,
    _extract_creep_direction,
    _spawn_center,
)
from zero.mask import ActionMasks, compute_action_masks, compute_body_step_mask
from zero.obs import EncodedObs, encode_observation
from zero.schema import (
    BODY_PART_TO_IDX,
    BODY_STOP_TOKEN,
    BODYPART_COST,
    BUILD_TYPE_TO_IDX,
    SPAWN_OP_TO_IDX,
    TOWER_OP_TO_IDX,
    WORK_OP_TO_IDX,
)


@dataclass
class AuditReport:
    ticks: int = 0
    head_totals: dict[str, int] = field(default_factory=dict)
    head_hits: dict[str, int] = field(default_factory=dict)
    head_misses: dict[str, int] = field(default_factory=dict)
    unmapped_intents: dict[str, int] = field(default_factory=dict)
    cosmetic_ignored: dict[str, int] = field(default_factory=dict)
    miss_samples: list[dict[str, Any]] = field(default_factory=list)
    body_token_hits: int = 0
    body_token_total: int = 0

    def record(self, head: str, ok: bool, sample: dict[str, Any] | None = None) -> None:
        self.head_totals[head] = self.head_totals.get(head, 0) + 1
        if ok:
            self.head_hits[head] = self.head_hits.get(head, 0) + 1
        else:
            self.head_misses[head] = self.head_misses.get(head, 0) + 1
            if sample is not None and len(self.miss_samples) < 25:
                self.miss_samples.append({"head": head, **sample})

    def to_dict(self) -> dict[str, Any]:
        rates = {
            h: round(self.head_hits.get(h, 0) / tot, 6) if tot > 0 else 1.0
            for h, tot in sorted(self.head_totals.items())
        }
        total_all = sum(self.head_totals.values())
        hits_all = sum(self.head_hits.values())
        return {
            "ticks": self.ticks,
            "overallHitRate": round(hits_all / total_all, 6) if total_all > 0 else 1.0,
            "totalDecisions": total_all,
            "totalHits": hits_all,
            "totalMisses": sum(self.head_misses.values()),
            "bodyTokenHitRate": round(self.body_token_hits / self.body_token_total, 6) if self.body_token_total > 0 else 1.0,
            "headTotals": dict(sorted(self.head_totals.items())),
            "headHits": dict(sorted(self.head_hits.items())),
            "headMisses": dict(sorted(self.head_misses.items())),
            "headHitRates": rates,
            "unmappedIntents": dict(sorted(self.unmapped_intents.items())),
            "cosmeticIgnored": dict(sorted(self.cosmetic_ignored.items())),
            "missSamples": self.miss_samples,
        }


def audit_teacher_intents_tick(
    report: AuditReport,
    tick: int,
    snapshot: dict[str, Any],
    terrain_str: str,
    intents: dict[str, Any],
    obs: EncodedObs | None = None,
    masks: ActionMasks | None = None,
) -> StructuredActions:
    """编码单 `tick` 老师意图并校验每项物理决策是否均在 `mask.py` 合法掩码内。"""
    if obs is None:
        obs = encode_observation(snapshot, terrain_str)
    if masks is None:
        masks = compute_action_masks(snapshot, terrain_str, obs)

    report.ticks += 1
    user_id = snapshot.get("userId", "")
    sx0, sy0 = _spawn_center(snapshot, user_id)
    out = StructuredActions()

    creeps_by_id = {str(c["id"]): c for c in snapshot.get("creeps", []) if c.get("user") == user_id}
    spawns_by_id = {str(s["id"]): s for s in snapshot.get("structures", []) if s.get("type") == "spawn" and s.get("user") == user_id}
    towers_by_id = {str(s["id"]): s for s in snapshot.get("structures", []) if s.get("type") == "tower" and s.get("user") == user_id}
    links_by_id = {str(s["id"]): s for s in snapshot.get("structures", []) if s.get("type") == "link" and s.get("user") == user_id}

    for obj_id, acts in intents.items():
        if not isinstance(acts, dict):
            continue
        if obj_id == "room":
            _audit_room_intents(report, tick, acts, sx0, sy0, obs, masks, out)
            continue
        if obj_id in creeps_by_id:
            out.creeps[obj_id] = _audit_creep_intents(report, tick, obj_id, creeps_by_id[obj_id], acts, obs, masks)
            continue
        if obj_id in spawns_by_id:
            out.spawns[obj_id] = _audit_spawn_intents(report, tick, obj_id, acts, obs, masks)
            continue
        if obj_id in towers_by_id:
            out.towers[obj_id] = _audit_tower_intents(report, tick, obj_id, acts, obs, masks)
            continue
        if obj_id in links_by_id:
            _audit_link_intents(report, tick, obj_id, acts, obs, masks, out)
            continue
        for name in acts:
            report.unmapped_intents[f"other.{name}"] = report.unmapped_intents.get(f"other.{name}", 0) + 1

    return out


def _audit_room_intents(
    report: AuditReport,
    tick: int,
    acts: dict[str, Any],
    sx0: int,
    sy0: int,
    obs: EncodedObs,
    masks: ActionMasks,
    out: StructuredActions,
) -> None:
    c_sites = acts.get("createConstructionSite")
    if isinstance(c_sites, list) and c_sites:
        sorted_sites = sorted(
            c_sites,
            key=lambda e: (abs(int(e.get("x", 0)) - sx0) + abs(int(e.get("y", 0)) - sy0), int(e.get("x", 0)), int(e.get("y", 0))),
        )
        for idx_s, entry in enumerate(sorted_sites):
            st = entry.get("structureType", "")
            bx, by = int(entry.get("x", -1)), int(entry.get("y", -1))
            bidx = BUILD_TYPE_TO_IDX.get(st)
            ok = bidx is not None and 0 <= bx < 50 and 0 <= by < 50 and bool(masks.build_type[bidx]) and bool(masks.build_xy[bidx, by, bx])
            report.record("room.createConstructionSite", ok, None if ok else {"tick": tick, "type": st, "x": bx, "y": by, "typeAllowed": bool(masks.build_type[bidx]) if bidx else False})
            if idx_s == 0 and bidx is not None:
                out.build_type = bidx
                out.build_xy = (bx, by)

    for rname in ("destroyStructure", "removeConstructionSite"):
        rlist = acts.get(rname)
        if isinstance(rlist, list) and rlist:
            for idx_r, entry in enumerate(rlist):
                tid = str(entry.get("id", ""))
                eidx = obs.entity_id_to_idx.get(tid)
                ok = eidx is not None and bool(masks.remove_ptr[1 + eidx])
                report.record(f"room.{rname}", ok, None if ok else {"tick": tick, "id": tid, "inEntityTable": eidx is not None})
                if idx_r == 0 and eidx is not None and out.remove_ptr == 0:
                    out.remove_ptr = 1 + eidx

    for k, v in acts.items():
        if k in COSMETIC_ROOM_INTENTS:
            cnt = len(v) if isinstance(v, list) else 1
            report.cosmetic_ignored[f"room.{k}"] = report.cosmetic_ignored.get(f"room.{k}", 0) + cnt
        elif k not in ("createConstructionSite", "destroyStructure", "removeConstructionSite"):
            report.unmapped_intents[f"room.{k}"] = report.unmapped_intents.get(f"room.{k}", 0) + 1


def _audit_creep_intents(
    report: AuditReport,
    tick: int,
    obj_id: str,
    cobj: dict[str, Any],
    acts: dict[str, Any],
    obs: EncodedObs,
    masks: ActionMasks,
) -> CreepAction:
    ca = CreepAction()
    mv_mask = masks.creep_move[obj_id]
    wk_mask = masks.creep_work[obj_id]
    tg_mask = masks.creep_target[obj_id]
    for name, payload in acts.items():
        if name in COSMETIC_CREEP_INTENTS:
            report.cosmetic_ignored[f"creep.{name}"] = report.cosmetic_ignored.get(f"creep.{name}", 0) + 1
        elif name == "move":
            d = _extract_creep_direction(payload, cobj, obs)
            ok = d is not None and bool(mv_mask[d])
            report.record("creep.move", ok, None if ok else {"tick": tick, "id": obj_id, "dir": d, "pos": [cobj["x"], cobj["y"]], "fatigue": cobj.get("fatigue", 0)})
            if d is not None:
                ca.raw_move_dir = d
        elif name in WORK_OP_TO_IDX and name != "noop":
            wi = WORK_OP_TO_IDX[name]
            if name == "drop":
                ok = bool(wk_mask[wi])
                report.record("creep.drop", ok, None if ok else {"tick": tick, "id": obj_id, "energy": cobj.get("energy", 0)})
                ca.work_op = wi
            elif name == "suicide":
                ok = bool(wk_mask[wi])
                report.record("creep.suicide", ok, None if ok else {"tick": tick, "id": obj_id})
                ca.work_op = wi
            else:
                tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
                eidx = obs.entity_id_to_idx.get(tid)
                ok = eidx is not None and bool(wk_mask[wi]) and bool(tg_mask[wi, eidx])
                report.record(
                    f"creep.{name}",
                    ok,
                    None if ok else {"tick": tick, "id": obj_id, "target": tid, "inEntityTable": eidx is not None, "workAllowed": bool(wk_mask[wi]), "creepPos": [cobj["x"], cobj["y"]], "energy": cobj.get("energy", 0)},
                )
                ca.work_op = wi
                ca.target_idx = eidx
        else:
            report.unmapped_intents[f"creep.{name}"] = report.unmapped_intents.get(f"creep.{name}", 0) + 1
    return ca


def _audit_spawn_intents(
    report: AuditReport,
    tick: int,
    obj_id: str,
    acts: dict[str, Any],
    obs: EncodedObs,
    masks: ActionMasks,
) -> SpawnAction:
    sa = SpawnAction()
    sop_m = masks.spawn_op[obj_id]
    sdir_m = masks.spawn_dir[obj_id]
    stg_m = masks.spawn_target[obj_id]
    for name, payload in acts.items():
        if name == "createCreep":
            si = SPAWN_OP_TO_IDX["createCreep"]
            body_ok = True
            rem = masks.spawn_energy_available
            seq: list[int] = []
            body = payload.get("body", []) if isinstance(payload, dict) else []
            for step, part in enumerate(body):
                pidx = BODY_PART_TO_IDX.get(part)
                sm = compute_body_step_mask(step, rem)
                report.body_token_total += 1
                if pidx is not None and bool(sm[1 + pidx]):
                    report.body_token_hits += 1
                    seq.append(1 + pidx)
                    rem -= BODYPART_COST[part]
                else:
                    body_ok = False
            stop_mask = compute_body_step_mask(len(body), rem)
            report.body_token_total += 1
            if bool(stop_mask[BODY_STOP_TOKEN]):
                report.body_token_hits += 1
                seq.append(BODY_STOP_TOKEN)
            else:
                body_ok = False
            dirs = payload.get("directions") if isinstance(payload, dict) else None
            dir_ok = True
            chosen_dir: int | None = None
            if isinstance(dirs, list) and dirs:
                d0 = int(dirs[0])
                if 1 <= d0 <= 8 and bool(sdir_m[d0 - 1]):
                    chosen_dir = d0 - 1
                else:
                    dir_ok = False
            else:
                valid_dirs = [i for i in range(8) if sdir_m[i]]
                if valid_dirs:
                    chosen_dir = valid_dirs[0]
                else:
                    dir_ok = False
            ok = bool(sop_m[si]) and body_ok and dir_ok
            report.record("spawn.createCreep", ok, None if ok else {"tick": tick, "id": obj_id, "opOk": bool(sop_m[si]), "bodyOk": body_ok, "dirOk": dir_ok, "body": body, "dirs": dirs, "energyAvail": masks.spawn_energy_available})
            sa.spawn_op = si
            sa.body_seq = seq
            sa.spawn_dir = chosen_dir
        elif name in ("renewCreep", "recycleCreep"):
            si = SPAWN_OP_TO_IDX[name]
            tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
            eidx = obs.entity_id_to_idx.get(tid)
            ok = eidx is not None and bool(sop_m[si]) and bool(stg_m[si, eidx])
            report.record(f"spawn.{name}", ok, None if ok else {"tick": tick, "id": obj_id, "target": tid})
            sa.spawn_op = si
            sa.target_idx = eidx
        else:
            report.unmapped_intents[f"spawn.{name}"] = report.unmapped_intents.get(f"spawn.{name}", 0) + 1
    return sa


def _audit_tower_intents(
    report: AuditReport,
    tick: int,
    obj_id: str,
    acts: dict[str, Any],
    obs: EncodedObs,
    masks: ActionMasks,
) -> TowerAction:
    ta = TowerAction()
    top_m = masks.tower_op[obj_id]
    ttg_m = masks.tower_target[obj_id]
    for name, payload in acts.items():
        if name in TOWER_OP_TO_IDX and name != "noop":
            ti = TOWER_OP_TO_IDX[name]
            tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
            eidx = obs.entity_id_to_idx.get(tid)
            ok = eidx is not None and bool(top_m[ti]) and bool(ttg_m[ti, eidx])
            report.record(f"tower.{name}", ok, None if ok else {"tick": tick, "id": obj_id, "target": tid, "opOk": bool(top_m[ti])})
            ta.tower_op = ti
            ta.target_idx = eidx
        else:
            report.unmapped_intents[f"tower.{name}"] = report.unmapped_intents.get(f"tower.{name}", 0) + 1
    return ta


def _audit_link_intents(
    report: AuditReport,
    tick: int,
    obj_id: str,
    acts: dict[str, Any],
    obs: EncodedObs,
    masks: ActionMasks,
    out: StructuredActions,
) -> None:
    lm = masks.link_target[obj_id]
    for name, payload in acts.items():
        if name == "transfer":
            tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
            eidx = obs.entity_id_to_idx.get(tid)
            ok = eidx is not None and bool(lm[1 + eidx])
            report.record("link.transfer", ok, None if ok else {"tick": tick, "id": obj_id, "target": tid})
            if eidx is not None:
                out.links[obj_id] = 1 + eidx
        else:
            report.unmapped_intents[f"link.{name}"] = report.unmapped_intents.get(f"link.{name}", 0) + 1


def audit_trace_file(trace_path: str | Path) -> dict[str, Any]:
    """对已录制的 JSONL 轨迹文件执行完整老师动作对齐审计。"""
    path = Path(trace_path)
    report = AuditReport()
    terrain_str = ""
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            rec = json.loads(raw_line)
            rtype = rec.get("type")
            if rtype == "header":
                terrain_str = rec["terrain"]
            elif rtype == "tick":
                audit_teacher_intents_tick(report, int(rec["tick"]), rec["snapshot"], terrain_str, rec.get("intents", {}))
    return report.to_dict()
