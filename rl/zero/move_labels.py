"""确定性未来目标反推标注：从既有老师 `.npz` 轨迹还原每只 creep 的目标级移动标签。

不读取老师 Memory，只使用公开物理轨迹中的 `ent_prev` 身份链、实体位置/类型签名、
以及老师随后实际执行的有效工作交互（harvest/transfer/build/upgradeController 等）目标槽位：
- 距离未来交互目标尚远 -> 标注 `move_target = 该目标在 t 帧实体表中的槽位 + 1`（`1..N`）；
- 已处于该工作动作标准交互距离内 -> 标注 `0`（`stay`，原地执行交互）；
- 未来窗口内无明确工作交互目标或目标实体尚未出现在当前实体表 -> 标注 `-1`（不参与损失监督）。
"""

from __future__ import annotations

import numpy as np

from zero.schema import N_MAX_ENTITIES, NUM_ENTITY_KINDS, NUM_STRUCTURES, WORK_OP_RANGE, WORK_OPS, WORK_OP_TO_IDX

SEEK_OP_NAMES: tuple[str, ...] = (
    "harvest", "pickup", "withdraw", "transfer", "build", "upgradeController", "repair", "dismantle",
)
SEEK_OP_IDXS: frozenset[int] = frozenset(WORK_OP_TO_IDX[n] for n in SEEK_OP_NAMES if n in WORK_OP_TO_IDX)
HORIZON_TICKS: int = 80
_ROLE_MY_CREEP = 1


def _op_range_lut() -> np.ndarray:
    lut = np.ones(len(WORK_OPS), dtype=np.int32)
    for name, rng in WORK_OP_RANGE.items():
        if name in ("attack", "rangedAttack", "heal"):
            continue
        if name in WORK_OP_TO_IDX:
            lut[WORK_OP_TO_IDX[name]] = int(rng)
    return lut


def _trace_slot_back(t_ev: int, slot_ev: int, t_target: int, slot_prev: np.ndarray) -> int:
    """沿跨帧 `ent_prev` 身份链把 `t_ev` 帧的槽位回溯到 `t_target` 帧的槽位（找不到返回 -1）。"""
    if t_target < 0 or t_ev <= t_target or slot_ev < 0:
        return -1
    cur = int(slot_ev)
    for t in range(int(t_ev), int(t_target), -1):
        prev_slot = int(slot_prev[t, cur]) if 0 <= cur < slot_prev.shape[1] else -1
        if prev_slot < 0 or prev_slot >= slot_prev.shape[1]:
            return -1
        cur = prev_slot
    return cur


def compute_move_target_labels(data: dict[str, np.ndarray]) -> np.ndarray:
    """返回 `(num_ticks, N_MAX_ENTITIES)` int16 标签：0=stay，1..N=实体槽位+1，-1=忽略监督。"""
    t_total = int(data["num_ticks"])
    n_max = N_MAX_ENTITIES
    labels = np.full((t_total, n_max), -1, dtype=np.int16)
    if t_total == 0:
        return labels

    ent_ptr = np.asarray(data["ent_ptr"], dtype=np.int64)
    ent_cnt = np.diff(ent_ptr)
    e_total = int(ent_ptr[-1] - ent_ptr[0])
    row_tick = np.repeat(np.arange(t_total, dtype=np.int64), ent_cnt)
    row_off = np.cumsum(ent_cnt) - ent_cnt
    row_slot = np.arange(e_total, dtype=np.int64) - np.repeat(row_off, ent_cnt)
    keep_e = row_slot < n_max

    slot_xy = np.zeros((t_total, n_max, 2), dtype=np.int16)
    slot_prev = np.full((t_total, n_max), -1, dtype=np.int64)
    slot_sig = np.full((t_total, n_max), -1, dtype=np.int32)
    ent_cnt_per_tick = np.minimum(ent_cnt, n_max)
    is_mc = np.zeros((t_total, n_max), dtype=bool)

    e_src = np.nonzero(keep_e)[0]
    r_idx = row_tick[keep_e]
    s_idx = row_slot[keep_e]
    slot_xy[r_idx, s_idx] = np.asarray(data["ent_xy"])[e_src].astype(np.int16)
    slot_prev[r_idx, s_idx] = np.asarray(data["ent_prev"])[e_src].astype(np.int64)
    roles = np.asarray(data["ent_role"])[e_src]
    is_mc[r_idx, s_idx] = (roles & _ROLE_MY_CREEP) != 0
    feats = np.asarray(data["ent_feat"])[e_src]
    kind_idx = feats[:, :NUM_ENTITY_KINDS].argmax(axis=-1).astype(np.int32)
    st_idx = feats[:, NUM_ENTITY_KINDS : NUM_ENTITY_KINDS + NUM_STRUCTURES].argmax(axis=-1).astype(np.int32)
    has_st = feats[:, NUM_ENTITY_KINDS : NUM_ENTITY_KINDS + NUM_STRUCTURES].max(axis=-1) > 0.5
    slot_sig[r_idx, s_idx] = kind_idx * 32 + np.where(has_st, st_idx + 1, 0)

    mc_ptr = np.asarray(data["mc_ptr"], dtype=np.int64)
    mc_cnt = np.diff(mc_ptr)
    mc_dt = np.repeat(np.arange(t_total, dtype=np.int64), mc_cnt)
    mc_sl = np.asarray(data["mc_slot"], dtype=np.int64)
    m_ok = (mc_sl >= 0) & (mc_sl < n_max)
    mc_wk = np.full((t_total, n_max), -1, dtype=np.int16)
    mc_pt = np.full((t_total, n_max), -1, dtype=np.int16)
    mc_wk[mc_dt[m_ok], mc_sl[m_ok]] = np.asarray(data["mc_wk_tgt"])[m_ok]
    mc_pt[mc_dt[m_ok], mc_sl[m_ok]] = np.asarray(data["mc_pt_tgt"])[m_ok]
    mc_mv = np.zeros((t_total, n_max), dtype=np.int16)
    if "mc_mv_tgt" in data:
        mc_mv[mc_dt[m_ok], mc_sl[m_ok]] = np.asarray(data["mc_mv_tgt"])[m_ok]

    # 构造跨帧 successor 图（node_id = t * N + slot），ent_prev 在 packer 中按 object_id 精确给出。
    if t_total > 1:
        prev_m = slot_prev[1:]
        valid_l = is_mc[1:] & (prev_m >= 0)
        rr, cc = np.nonzero(valid_l)
        src_nid = rr * n_max + prev_m[rr, cc]
        dst_nid = (rr + 1) * n_max + cc
        succ_nid = np.full(t_total * n_max, -1, dtype=np.int64)
        succ_nid[src_nid] = dst_nid
        has_pred = np.zeros(t_total * n_max, dtype=bool)
        has_pred[dst_nid] = True
    else:
        succ_nid = np.full(t_total * n_max, -1, dtype=np.int64)
        has_pred = np.zeros(t_total * n_max, dtype=bool)

    creep_nids = np.flatnonzero(is_mc.reshape(-1))
    heads = creep_nids[~has_pred[creep_nids]]
    rng_lut = _op_range_lut()
    seek_arr = np.fromiter(SEEK_OP_IDXS, dtype=np.int64) if SEEK_OP_IDXS else np.array([-999], dtype=np.int64)

    tick_maps: list[dict[tuple[int, int, int], int] | None] = [None] * t_total

    def _lookup_slot(t: int, x: int, y: int, sig: int) -> int:
        mp = tick_maps[t]
        if mp is None:
            mp = {}
            cnt = int(ent_cnt_per_tick[t])
            for k in range(cnt):
                key = (int(slot_xy[t, k, 0]), int(slot_xy[t, k, 1]), int(slot_sig[t, k]))
                if key not in mp:
                    mp[key] = k
            tick_maps[t] = mp
        return mp.get((x, y, sig), -1)

    succ_list = succ_nid.tolist()
    for h in heads.tolist():
        chain = [h]
        nxt = succ_list[h]
        while nxt >= 0:
            chain.append(nxt)
            nxt = succ_list[nxt]
        ch = np.asarray(chain, dtype=np.int64)
        ts = ch // n_max
        ss = ch % n_max
        length = len(chain)
        wk_ch = mc_wk[ts, ss].astype(np.int64)
        pt_ch = mc_pt[ts, ss].astype(np.int64)
        mv_ch = mc_mv[ts, ss].astype(np.int64)
        is_ev = np.isin(wk_ch, seek_arr) & (pt_ch >= 0)
        ev_idx = np.flatnonzero(is_ev)
        if ev_idx.size == 0:
            continue

        pos_idx = np.arange(length, dtype=np.int64)
        j = np.searchsorted(ev_idx, pos_idx, side="left")
        valid_j = j < ev_idx.size
        safe_j = np.minimum(j, ev_idx.size - 1)
        ev_pos = ev_idx[safe_j]
        t_ev = ts[ev_pos]
        within = valid_j & ((t_ev - ts) <= HORIZON_TICKS)
        idxs = np.nonzero(within)[0]
        if idxs.size == 0:
            continue

        slot_ev = pt_ch[ev_pos[idxs]]
        tx = slot_xy[t_ev[idxs], slot_ev, 0].astype(np.int32)
        ty = slot_xy[t_ev[idxs], slot_ev, 1].astype(np.int32)
        sig_t = slot_sig[t_ev[idxs], slot_ev]
        cx = slot_xy[ts[idxs], ss[idxs], 0].astype(np.int32)
        cy = slot_xy[ts[idxs], ss[idxs], 1].astype(np.int32)
        fop = wk_ch[ev_pos[idxs]]
        rngs = rng_lut[np.clip(fop, 0, len(WORK_OPS) - 1)]
        in_range = np.maximum(np.abs(cx - tx), np.abs(cy - ty)) <= rngs

        for k, i_pos in enumerate(idxs.tolist()):
            t_i = int(ts[i_pos])
            s_i = int(ss[i_pos])
            if bool(in_range[k]) and (int(mv_ch[i_pos]) == 0 or int(wk_ch[i_pos]) == int(fop[k])):
                labels[t_i, s_i] = 0
                continue
            tgt_slot = _lookup_slot(t_i, int(tx[k]), int(ty[k]), int(sig_t[k]))
            if tgt_slot < 0:
                tgt_slot = _trace_slot_back(int(t_ev[k]), int(slot_ev[k]), t_i, slot_prev)
            if tgt_slot >= 0 and tgt_slot != s_i:
                labels[t_i, s_i] = np.int16(tgt_slot + 1)
            else:
                labels[t_i, s_i] = -1
    return labels
