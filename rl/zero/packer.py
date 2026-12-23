"""将 V8 老师 JSONL 轨迹高效打包为紧凑二进制 `.npz` 分片，并严格校验监督标签与 ActionMasks 100% 兼容。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from bridge.codec import AuditReport, audit_teacher_intents_tick
from zero.mask import compute_action_masks, compute_body_step_mask
from zero.obs import encode_observation
from zero.schema import (
    BODY_PART_TO_IDX,
    BODY_STOP_TOKEN,
    BODYPART_COST,
    MAX_CREEP_SIZE,
    N_MAX_ENTITIES,
    NUM_BUILD_TYPES,
    NUM_MOVE_DIRS,
    NUM_SPAWN_DIRS,
    NUM_SPAWN_OPS,
    NUM_TOWER_OPS,
    NUM_WORK_OPS,
    ROOM_SIZE,
    SPAWN_OP_TO_IDX,
    SPATIAL_CHANNELS,
    WORK_OP_RANGE,
    WORK_OPS,
    entity_feature_dim,
    global_feature_dim,
)

# 实体角色位掩码（ent_role）。
ROLE_MY_CREEP = 1
ROLE_MY_SPAWN = 2
ROLE_MY_TOWER = 4
ROLE_MY_LINK = 8

PTR_MASK_BYTES = (N_MAX_ENTITIES + 7) // 8         # 12 bytes
PTR1_MASK_BYTES = (1 + N_MAX_ENTITIES + 7) // 8    # 13 bytes
XY_MASK_BYTES = (ROOM_SIZE * ROOM_SIZE + 7) // 8   # 313 bytes


def _pack_bool_bits(arr: np.ndarray) -> np.ndarray:
    return np.packbits(arr.astype(np.uint8).reshape(-1), bitorder="little")


def _bool_to_uint(arr: np.ndarray) -> int:
    val = 0
    for i, b in enumerate(arr):
        if b:
            val |= 1 << i
    return val


def unpack_uint_mask(vals: np.ndarray, width: int) -> np.ndarray:
    """将整型位掩码向量还原为 `(..., width)` 布尔数组。"""
    shifts = np.arange(width, dtype=np.uint32)
    return ((vals[..., None].astype(np.uint32) >> shifts) & 1).astype(bool)


def unpack_bytes_mask(bits: np.ndarray, width: int) -> np.ndarray:
    """将 packbits(little) 字节数组还原为 `(..., width)` 布尔数组。"""
    unpacked = np.unpackbits(bits, axis=-1, bitorder="little")
    return unpacked[..., :width].astype(bool)


def pack_trace_to_npz(trace_path: str | Path, out_path: str | Path) -> dict[str, Any]:
    """读取单局老师 JSONL 轨迹，提取观测/掩码/标签并保存为压缩 `.npz` 分片。"""
    tpath = Path(trace_path)
    opath = Path(out_path)
    audit = AuditReport()
    skipped_labels: dict[str, int] = {}

    def bump_skip(name: str) -> None:
        skipped_labels[name] = skipped_labels.get(name, 0) + 1

    terrain_str = ""
    terrain_static: np.ndarray | None = None
    seed = 0
    sources = 0
    t_rcl3 = -1
    steady_passed = False
    error_count = 0

    sp_ptr = [0]
    sp_ch_l: list[np.ndarray] = []
    sp_y_l: list[np.ndarray] = []
    sp_x_l: list[np.ndarray] = []
    sp_val_l: list[np.ndarray] = []

    ent_ptr = [0]
    ent_feat_l: list[np.ndarray] = []
    ent_xy_l: list[np.ndarray] = []
    ent_role_l: list[np.ndarray] = []
    ent_prev_l: list[np.ndarray] = []

    globals_l: list[np.ndarray] = []

    mc_ptr = [0]
    mc_slot_l: list[int] = []
    mc_mv_tgt_l: list[int] = []
    mc_mv_mask_l: list[int] = []
    mc_wk_tgt_l: list[int] = []
    mc_wk_mask_l: list[int] = []
    mc_pt_tgt_l: list[int] = []
    mc_pt_row_l: list[int] = []
    mc_pt_mask_l: list[np.ndarray] = []

    ms_ptr = [0]
    ms_slot_l: list[int] = []
    ms_op_tgt_l: list[int] = []
    ms_op_mask_l: list[int] = []
    ms_dir_tgt_l: list[int] = []
    ms_dir_mask_l: list[int] = []
    ms_pt_tgt_l: list[int] = []
    ms_pt_row_l: list[int] = []
    ms_pt_mask_l: list[np.ndarray] = []
    ms_body_row_l: list[int] = []
    body_tok_l: list[np.ndarray] = []
    body_len_l: list[int] = []
    body_en_l: list[int] = []

    mt_ptr = [0]
    mt_slot_l: list[int] = []
    mt_op_tgt_l: list[int] = []
    mt_op_mask_l: list[int] = []
    mt_pt_tgt_l: list[int] = []
    mt_pt_row_l: list[int] = []
    mt_pt_mask_l: list[np.ndarray] = []

    ml_ptr = [0]
    ml_slot_l: list[int] = []
    ml_tgt_l: list[int] = []
    ml_mask_l: list[np.ndarray] = []

    btype_tgt_l: list[int] = []
    btype_mask_l: list[int] = []
    bxy_idx_l: list[int] = []
    bxy_row_l: list[int] = []
    bxy_mask_l: list[np.ndarray] = []
    rm_tgt_l: list[int] = []
    rm_mask_l: list[np.ndarray] = []

    prev_my_creep_slots: dict[str, int] = {}
    ticks_packed = 0

    with tpath.open("r", encoding="utf-8") as f:
        for raw_line in f:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            rec = json.loads(raw_line)
            rtype = rec.get("type")
            if rtype == "header":
                seed = int(rec["seed"])
                sources = int(rec.get("sources", 0))
                terrain_str = rec["terrain"]
                continue
            if rtype == "summary":
                t_rcl3 = int(rec["tRcl3"]) if rec.get("tRcl3") is not None else -1
                steady_passed = bool(rec.get("steadyPassed", False))
                error_count = int(rec.get("errorCount", 0))
                continue
            if rtype != "tick":
                continue

            snap = rec["snapshot"]
            user_id = snap.get("userId", "")
            intents = rec.get("intents", {})
            obs = encode_observation(snap, terrain_str)
            masks = compute_action_masks(snap, terrain_str, obs)
            act = audit_teacher_intents_tick(audit, int(rec["tick"]), snap, terrain_str, intents, obs=obs, masks=masks)

            if terrain_static is None:
                terrain_static = obs.spatial[:3].astype(np.uint8)

            # 稀疏保存动态空间通道 3..28。
            dyn = obs.spatial[3:]
            cz, cy, cx = np.nonzero(dyn != 0.0)
            sp_ch_l.append((cz + 3).astype(np.uint8))
            sp_y_l.append(cy.astype(np.uint8))
            sp_x_l.append(cx.astype(np.uint8))
            sp_val_l.append(dyn[cz, cy, cx].astype(np.float16))
            sp_ptr.append(sp_ptr[-1] + int(cz.size))

            n_ent = len(obs.entity_ids)
            ent_feat_l.append(obs.entities[:n_ent].astype(np.float16))
            xy_arr = np.zeros((n_ent, 2), dtype=np.uint8)
            role_arr = np.zeros((n_ent,), dtype=np.uint8)
            prev_arr = np.full((n_ent,), -1, dtype=np.int16)
            cur_my_creep_slots: dict[str, int] = {}

            for i, meta in enumerate(obs.entity_meta):
                kind = meta["kind"]
                obj = meta["obj"]
                xy_arr[i, 0] = int(obj.get("x", 0))
                xy_arr[i, 1] = int(obj.get("y", 0))
                if obj.get("user") != user_id:
                    continue
                oid = str(obj["id"])
                if kind == "creep":
                    role_arr[i] |= ROLE_MY_CREEP
                    cur_my_creep_slots[oid] = i
                    if oid in prev_my_creep_slots:
                        prev_arr[i] = prev_my_creep_slots[oid]
                elif kind == "structure":
                    st = obj.get("type", "")
                    if st == "spawn":
                        role_arr[i] |= ROLE_MY_SPAWN
                    elif st == "tower":
                        role_arr[i] |= ROLE_MY_TOWER
                    elif st == "link":
                        role_arr[i] |= ROLE_MY_LINK

            prev_my_creep_slots = cur_my_creep_slots
            ent_xy_l.append(xy_arr)
            ent_role_l.append(role_arr)
            ent_prev_l.append(prev_arr)
            ent_ptr.append(ent_ptr[-1] + n_ent)
            globals_l.append(obs.globals.astype(np.float32))

            # 1. creep 标签与掩码
            for cid, mv_m in masks.creep_move.items():
                slot = obs.entity_id_to_idx.get(cid)
                if slot is None:
                    continue
                ca = act.creeps.get(cid)
                mv_t = int(ca.raw_move_dir) if ca is not None else 0
                if not (0 <= mv_t < NUM_MOVE_DIRS and bool(mv_m[mv_t])):
                    mv_t = -1
                    bump_skip("creep_move")
                wk_m = masks.creep_work[cid]
                wk_t = int(ca.work_op) if ca is not None else 0
                if not (0 <= wk_t < NUM_WORK_OPS and bool(wk_m[wk_t])):
                    wk_t = -1
                    bump_skip("creep_work")
                pt_t = -1
                pt_row = -1
                if wk_t > 0 and WORK_OPS[wk_t] in WORK_OP_RANGE:
                    tg_m = masks.creep_target[cid][wk_t]
                    cand = ca.target_idx if ca is not None else None
                    if cand is not None and 0 <= cand < n_ent and bool(tg_m[cand]):
                        pt_t = int(cand)
                        pt_row = len(mc_pt_mask_l)
                        mc_pt_mask_l.append(_pack_bool_bits(tg_m))
                    else:
                        bump_skip("creep_target")

                mc_slot_l.append(slot)
                mc_mv_tgt_l.append(mv_t)
                mc_mv_mask_l.append(_bool_to_uint(mv_m))
                mc_wk_tgt_l.append(wk_t)
                mc_wk_mask_l.append(_bool_to_uint(wk_m))
                mc_pt_tgt_l.append(pt_t)
                mc_pt_row_l.append(pt_row)
            mc_ptr.append(len(mc_slot_l))

            # 2. 母巢标签与掩码（含 50 步身体序列）
            for sid, sop_m in masks.spawn_op.items():
                slot = obs.entity_id_to_idx.get(sid)
                if slot is None:
                    continue
                sa = act.spawns.get(sid)
                sop_t = int(sa.spawn_op) if sa is not None else 0
                if not (0 <= sop_t < NUM_SPAWN_OPS and bool(sop_m[sop_t])):
                    sop_t = -1
                    bump_skip("spawn_op")
                sdir_m = masks.spawn_dir[sid]
                sdir_t = -1
                spt_t = -1
                spt_row = -1
                b_row = -1
                if sop_t == SPAWN_OP_TO_IDX["createCreep"] and sa is not None:
                    if sa.spawn_dir is not None and 0 <= sa.spawn_dir < NUM_SPAWN_DIRS and bool(sdir_m[sa.spawn_dir]):
                        sdir_t = int(sa.spawn_dir)
                    else:
                        bump_skip("spawn_dir")
                    # 校验完整 body_seq 是否每步都在合法预算掩码内。
                    raw_sp_int = intents.get(sid, {}).get("createCreep", {})
                    body_names = raw_sp_int.get("body", []) if isinstance(raw_sp_int, dict) else []
                    rem = int(masks.spawn_energy_available)
                    seq_arr = np.zeros((MAX_CREEP_SIZE + 1,), dtype=np.uint8)
                    ok_body = len(body_names) > 0 and len(body_names) <= MAX_CREEP_SIZE
                    if ok_body:
                        for step, pname in enumerate(body_names):
                            pidx = BODY_PART_TO_IDX.get(pname)
                            sm = compute_body_step_mask(step, rem)
                            if pidx is None or not bool(sm[1 + pidx]):
                                ok_body = False
                                break
                            seq_arr[step] = 1 + pidx
                            rem -= BODYPART_COST[pname]
                        if ok_body and bool(compute_body_step_mask(len(body_names), rem)[BODY_STOP_TOKEN]):
                            seq_arr[len(body_names)] = BODY_STOP_TOKEN
                            b_row = len(body_tok_l)
                            body_tok_l.append(seq_arr)
                            body_len_l.append(len(body_names) + 1)
                            body_en_l.append(min(65535, int(masks.spawn_energy_available)))
                        else:
                            ok_body = False
                    if not ok_body:
                        bump_skip("spawn_body")
                elif sop_t in (SPAWN_OP_TO_IDX["renewCreep"], SPAWN_OP_TO_IDX["recycleCreep"]) and sa is not None:
                    stg_m = masks.spawn_target[sid][sop_t]
                    if sa.target_idx is not None and 0 <= sa.target_idx < n_ent and bool(stg_m[sa.target_idx]):
                        spt_t = int(sa.target_idx)
                        spt_row = len(ms_pt_mask_l)
                        ms_pt_mask_l.append(_pack_bool_bits(stg_m))
                    else:
                        bump_skip("spawn_target")

                ms_slot_l.append(slot)
                ms_op_tgt_l.append(sop_t)
                ms_op_mask_l.append(_bool_to_uint(sop_m))
                ms_dir_tgt_l.append(sdir_t)
                ms_dir_mask_l.append(_bool_to_uint(sdir_m))
                ms_pt_tgt_l.append(spt_t)
                ms_pt_row_l.append(spt_row)
                ms_body_row_l.append(b_row)
            ms_ptr.append(len(ms_slot_l))

            # 3. 塔标签与掩码
            for tid, top_m in masks.tower_op.items():
                slot = obs.entity_id_to_idx.get(tid)
                if slot is None:
                    continue
                ta = act.towers.get(tid)
                top_t = int(ta.tower_op) if ta is not None else 0
                if not (0 <= top_t < NUM_TOWER_OPS and bool(top_m[top_t])):
                    top_t = -1
                    bump_skip("tower_op")
                tpt_t = -1
                tpt_row = -1
                if top_t > 0 and ta is not None:
                    ttg_m = masks.tower_target[tid][top_t]
                    if ta.target_idx is not None and 0 <= ta.target_idx < n_ent and bool(ttg_m[ta.target_idx]):
                        tpt_t = int(ta.target_idx)
                        tpt_row = len(mt_pt_mask_l)
                        mt_pt_mask_l.append(_pack_bool_bits(ttg_m))
                    else:
                        bump_skip("tower_target")
                mt_slot_l.append(slot)
                mt_op_tgt_l.append(top_t)
                mt_op_mask_l.append(_bool_to_uint(top_m))
                mt_pt_tgt_l.append(tpt_t)
                mt_pt_row_l.append(tpt_row)
            mt_ptr.append(len(mt_slot_l))

            # 4. Link 标签与掩码
            for lid, lm in masks.link_target.items():
                slot = obs.entity_id_to_idx.get(lid)
                if slot is None:
                    continue
                lt = int(act.links.get(lid, 0))
                if not (0 <= lt < (1 + N_MAX_ENTITIES) and bool(lm[lt])):
                    lt = -1
                    bump_skip("link_target")
                ml_slot_l.append(slot)
                ml_tgt_l.append(lt)
                ml_mask_l.append(_pack_bool_bits(lm))
            ml_ptr.append(len(ml_slot_l))

            # 5. 房间放工地与拆撤
            bt = int(act.build_type)
            bxy_i = -1
            bxy_r = -1
            if not (0 <= bt < NUM_BUILD_TYPES and bool(masks.build_type[bt])):
                bt = -1
                bump_skip("build_type")
            elif bt > 0 and act.build_xy is not None:
                bx, by = int(act.build_xy[0]), int(act.build_xy[1])
                if 0 <= bx < ROOM_SIZE and 0 <= by < ROOM_SIZE and bool(masks.build_xy[bt, by, bx]):
                    bxy_i = by * ROOM_SIZE + bx
                    bxy_r = len(bxy_mask_l)
                    bxy_mask_l.append(_pack_bool_bits(masks.build_xy[bt]))
                else:
                    bt = -1
                    bump_skip("build_xy")
            btype_tgt_l.append(bt)
            btype_mask_l.append(_bool_to_uint(masks.build_type))
            bxy_idx_l.append(bxy_i)
            bxy_row_l.append(bxy_r)

            rm_t = int(act.remove_ptr)
            if not (0 <= rm_t < (1 + N_MAX_ENTITIES) and bool(masks.remove_ptr[rm_t])):
                rm_t = -1
                bump_skip("remove_ptr")
            rm_tgt_l.append(rm_t)
            rm_mask_l.append(_pack_bool_bits(masks.remove_ptr))

            ticks_packed += 1

    if terrain_static is None or ticks_packed == 0:
        raise ValueError(f"Empty trace file: {tpath}")

    def _cat(lst: list[np.ndarray], shape_tail: tuple[int, ...], dtype: Any) -> np.ndarray:
        if lst:
            return np.concatenate(lst, axis=0)
        return np.zeros((0,) + shape_tail, dtype=dtype)

    def _stack(lst: list[np.ndarray], width: int, dtype: Any = np.uint8) -> np.ndarray:
        if lst:
            return np.stack(lst, axis=0)
        return np.zeros((0, width), dtype=dtype)

    opath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        opath,
        seed=np.int32(seed),
        sources=np.int8(sources),
        t_rcl3=np.int32(t_rcl3),
        num_ticks=np.int32(ticks_packed),
        terrain_static=terrain_static,
        sp_ptr=np.asarray(sp_ptr, dtype=np.int32),
        sp_ch=_cat(sp_ch_l, (), np.uint8),
        sp_y=_cat(sp_y_l, (), np.uint8),
        sp_x=_cat(sp_x_l, (), np.uint8),
        sp_val=_cat(sp_val_l, (), np.float16),
        ent_ptr=np.asarray(ent_ptr, dtype=np.int32),
        ent_feat=_cat(ent_feat_l, (entity_feature_dim(),), np.float16),
        ent_xy=_cat(ent_xy_l, (2,), np.uint8),
        ent_role=_cat(ent_role_l, (), np.uint8),
        ent_prev=_cat(ent_prev_l, (), np.int16),
        globals=np.stack(globals_l, axis=0) if globals_l else np.zeros((0, global_feature_dim()), dtype=np.float32),
        mc_ptr=np.asarray(mc_ptr, dtype=np.int32),
        mc_slot=np.asarray(mc_slot_l, dtype=np.uint8),
        mc_mv_tgt=np.asarray(mc_mv_tgt_l, dtype=np.int8),
        mc_mv_mask=np.asarray(mc_mv_mask_l, dtype=np.uint16),
        mc_wk_tgt=np.asarray(mc_wk_tgt_l, dtype=np.int8),
        mc_wk_mask=np.asarray(mc_wk_mask_l, dtype=np.uint16),
        mc_pt_tgt=np.asarray(mc_pt_tgt_l, dtype=np.int16),
        mc_pt_row=np.asarray(mc_pt_row_l, dtype=np.int32),
        mc_pt_mask=_stack(mc_pt_mask_l, PTR_MASK_BYTES),
        ms_ptr=np.asarray(ms_ptr, dtype=np.int32),
        ms_slot=np.asarray(ms_slot_l, dtype=np.uint8),
        ms_op_tgt=np.asarray(ms_op_tgt_l, dtype=np.int8),
        ms_op_mask=np.asarray(ms_op_mask_l, dtype=np.uint8),
        ms_dir_tgt=np.asarray(ms_dir_tgt_l, dtype=np.int8),
        ms_dir_mask=np.asarray(ms_dir_mask_l, dtype=np.uint8),
        ms_pt_tgt=np.asarray(ms_pt_tgt_l, dtype=np.int16),
        ms_pt_row=np.asarray(ms_pt_row_l, dtype=np.int32),
        ms_pt_mask=_stack(ms_pt_mask_l, PTR_MASK_BYTES),
        ms_body_row=np.asarray(ms_body_row_l, dtype=np.int32),
        body_tok=_stack(body_tok_l, MAX_CREEP_SIZE + 1),
        body_len=np.asarray(body_len_l, dtype=np.uint8),
        body_en=np.asarray(body_en_l, dtype=np.uint16),
        mt_ptr=np.asarray(mt_ptr, dtype=np.int32),
        mt_slot=np.asarray(mt_slot_l, dtype=np.uint8),
        mt_op_tgt=np.asarray(mt_op_tgt_l, dtype=np.int8),
        mt_op_mask=np.asarray(mt_op_mask_l, dtype=np.uint8),
        mt_pt_tgt=np.asarray(mt_pt_tgt_l, dtype=np.int16),
        mt_pt_row=np.asarray(mt_pt_row_l, dtype=np.int32),
        mt_pt_mask=_stack(mt_pt_mask_l, PTR_MASK_BYTES),
        ml_ptr=np.asarray(ml_ptr, dtype=np.int32),
        ml_slot=np.asarray(ml_slot_l, dtype=np.uint8),
        ml_tgt=np.asarray(ml_tgt_l, dtype=np.int16),
        ml_mask=_stack(ml_mask_l, PTR1_MASK_BYTES),
        btype_tgt=np.asarray(btype_tgt_l, dtype=np.int8),
        btype_mask=np.asarray(btype_mask_l, dtype=np.uint32),
        bxy_idx=np.asarray(bxy_idx_l, dtype=np.int32),
        bxy_row=np.asarray(bxy_row_l, dtype=np.int32),
        bxy_mask=_stack(bxy_mask_l, XY_MASK_BYTES),
        rm_tgt=np.asarray(rm_tgt_l, dtype=np.int16),
        rm_mask=_stack(rm_mask_l, PTR1_MASK_BYTES),
    )

    return {
        "seed": seed,
        "sources": sources,
        "ticks": ticks_packed,
        "tRcl3": t_rcl3,
        "steadyPassed": steady_passed,
        "errorCount": error_count,
        "skippedLabels": skipped_labels,
        "sizeBytes": opath.stat().st_size,
        "buildPos": int(sum(1 for b in btype_tgt_l if b > 0)),
        "spawnPos": int(sum(1 for s in ms_op_tgt_l if s == SPAWN_OP_TO_IDX["createCreep"])),
        "removePos": int(sum(1 for r in rm_tgt_l if r > 0)),
        "towerPos": int(sum(1 for t in mt_op_tgt_l if t > 0)),
        "audit": audit.to_dict(),
    }
