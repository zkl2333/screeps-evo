"""极简全能工过渡老师：仅依赖 snapshot + EncodedObs 输出原生 StructuredActions，用于过渡基座轨迹生成。

不修改观测维度、不注入角色标签或额外状态特征；动作 100% 经 compute_action_masks 合法性校验。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bridge.codec import CreepAction, SpawnAction, StructuredActions
from zero.mask import ActionMasks, compute_action_masks
from zero.obs import EncodedObs
from zero.schema import (
    BODY_PART_TO_IDX,
    BODYPART_COST,
    SPAWN_OP_TO_IDX,
    WORK_OP_RANGE,
    WORK_OP_TO_IDX,
    chebyshev,
)

BOOTSTRAP_BODY_NAMES: tuple[str, ...] = ("work", "carry", "move", "move")
BOOTSTRAP_BODY_COST: int = sum(BODYPART_COST[p] for p in BOOTSTRAP_BODY_NAMES)
BOOTSTRAP_BODY_TOKENS: list[int] = [BODY_PART_TO_IDX[p] + 1 for p in BOOTSTRAP_BODY_NAMES] + [0]
DEFAULT_TARGET_CREEPS: int = 4
MIN_GROUND_PICKUP_AMOUNT: int = 25


def terrain_str_from_obs(obs: EncodedObs) -> str:
    """从静态地形通道（ch1=沼泽位2、ch2=墙位1）无损还原 zero-sim 2500 字符地形串。"""
    codes = (obs.spatial[1] > 0.5).astype(np.uint8) * 2 + (obs.spatial[2] > 0.5).astype(np.uint8)
    return (codes.reshape(-1) + ord("0")).tobytes().decode("ascii")


def _apply_work_or_move(
    ca: CreepAction,
    op_name: str,
    target_slot: int,
    target_xy: tuple[int, int],
    c_xy: tuple[int, int],
    wk_mask: np.ndarray,
    tg_mask: np.ndarray,
    mt_mask: np.ndarray,
) -> None:
    wi = WORK_OP_TO_IDX[op_name]
    in_range = chebyshev(c_xy[0], c_xy[1], target_xy[0], target_xy[1]) <= int(WORK_OP_RANGE[op_name])
    if in_range and bool(wk_mask[wi]) and 0 <= target_slot < tg_mask.shape[1] and bool(tg_mask[wi, target_slot]):
        ca.work_op = wi
        ca.target_idx = int(target_slot)
        ca.move_target = 0
        return
    mt = int(target_slot) + 1
    ca.move_target = mt if (0 <= mt < mt_mask.shape[0] and bool(mt_mask[mt])) else 0


def bootstrap_actions(
    snapshot: dict[str, Any],
    obs: EncodedObs,
    target_creeps: int = DEFAULT_TARGET_CREEPS,
    masks: ActionMasks | None = None,
) -> StructuredActions:
    """统一全能体（WORK+CARRY+MOVE+MOVE，250 能量）孵化 + 采矿/补能/升级单状态机。"""
    out = StructuredActions()
    uid = snapshot.get("userId", "")
    if masks is None:
        masks = compute_action_masks(snapshot, terrain_str_from_obs(obs), obs)

    sources: list[tuple[int, int, int]] = []
    drops: list[tuple[int, int, int]] = []
    spawns_exts: list[tuple[int, int, int]] = []
    ctrl_xy: tuple[int, int] | None = None
    ctrl_slot: int | None = None

    for i, meta in enumerate(obs.entity_meta):
        kind = meta["kind"]
        obj = meta["obj"]
        x, y = int(obj.get("x", 0)), int(obj.get("y", 0))
        if kind == "source" and int(obj.get("energy", 0)) > 0:
            sources.append((i, x, y))
        elif kind == "resource" and obj.get("resourceType", "energy") == "energy" and int(obj.get("amount", 0)) >= MIN_GROUND_PICKUP_AMOUNT:
            drops.append((i, x, y))
        elif kind == "structure" and obj.get("type") in ("spawn", "extension") and obj.get("user") == uid:
            if int(obj.get("energy", 0)) < int(obj.get("energyCapacity", 0)):
                spawns_exts.append((i, x, y))
        elif kind == "controller":
            ctrl_slot = i
            ctrl_xy = (x, y)

    my_creeps = [c for c in snapshot.get("creeps", []) if c.get("user") == uid]
    n_team = len(my_creeps)

    for c in my_creeps:
        cid = str(c["id"])
        if cid not in masks.creep_work or c.get("spawning", False):
            continue
        c_xy = (int(c["x"]), int(c["y"]))
        en = int(c.get("energy", 0))
        cap = max(0, int(c.get("storeCapacity", 0)))
        wk_mask = masks.creep_work[cid]
        tg_mask = masks.creep_target[cid]
        mt_mask = masks.creep_move_target[cid]
        ca = CreepAction()

        best_src = min(sources, key=lambda t: (chebyshev(*c_xy, t[1], t[2]), t[1], t[2], t[0])) if sources else None
        best_drop = min(drops, key=lambda t: (chebyshev(*c_xy, t[1], t[2]), t[1], t[2], t[0])) if drops else None

        acq: tuple[int, int, int, str] | None = None
        if best_src is not None and best_drop is not None:
            dd = chebyshev(*c_xy, best_drop[1], best_drop[2])
            ds = chebyshev(*c_xy, best_src[1], best_src[2])
            acq = (best_drop[0], best_drop[1], best_drop[2], "pickup") if dd < ds else (*best_src, "harvest")
        elif best_src is not None:
            acq = (*best_src, "harvest")
        elif best_drop is not None:
            acq = (*best_drop, "pickup")

        do_acquire = en == 0 or (
            en < cap and acq is not None and chebyshev(*c_xy, acq[1], acq[2]) <= int(WORK_OP_RANGE[acq[3]])
        )

        if do_acquire and acq is not None:
            _apply_work_or_move(ca, acq[3], acq[0], (acq[1], acq[2]), c_xy, wk_mask, tg_mask, mt_mask)
        elif en > 0:
            refilled_spawn = False
            if n_team < target_creeps and spawns_exts:
                tgt = min(spawns_exts, key=lambda t: (chebyshev(*c_xy, t[1], t[2]), t[1], t[2], t[0]))
                _apply_work_or_move(ca, "transfer", tgt[0], (tgt[1], tgt[2]), c_xy, wk_mask, tg_mask, mt_mask)
                refilled_spawn = True
            if not refilled_spawn and ctrl_slot is not None and ctrl_xy is not None:
                _apply_work_or_move(ca, "upgradeController", ctrl_slot, ctrl_xy, c_xy, wk_mask, tg_mask, mt_mask)

        out.creeps[cid] = ca

    create_op = SPAWN_OP_TO_IDX["createCreep"]
    for sid, sop_m in masks.spawn_op.items():
        if n_team >= target_creeps:
            break
        if bool(sop_m[create_op]) and int(masks.spawn_energy_available) >= BOOTSTRAP_BODY_COST:
            sdir = int(np.flatnonzero(masks.spawn_dir[sid])[0]) if masks.spawn_dir[sid].any() else None
            out.spawns[sid] = SpawnAction(
                spawn_op=create_op,
                body_seq=list(BOOTSTRAP_BODY_TOKENS),
                spawn_dir=sdir,
            )
            n_team += 1

    return out
