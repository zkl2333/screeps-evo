"""M2 在线 PPO 子头级 TBPTT 损失重算模块（严格对齐 rollout 因果条件因子分解）。"""

from __future__ import annotations

import torch

from bridge.vec_env import MAX_LINK_SLOTS, MAX_SPAWN_SLOTS, MAX_TOWER_SLOTS
from zero.heads import safe_masked_log_softmax
from zero.model import ScreepsZeroNet
from zero.ppo_actor import ZeroActorCritic
from zero.ppo_body import PPO_HEAD_NAMES, HeadTemps, categorical_kl, masked_cat_eval
from zero.ppo_buffer import PPOConfig, PPOLossStats, RolloutBuffer, compute_gae
from zero.schema import MAX_CREEP_SIZE, ROOM_SIZE, SPAWN_OP_TO_IDX

__all__ = [
    "DEFAULT_ENTROPY_WEIGHTS",
    "DEFAULT_HEAD_WEIGHTS",
    "PPOConfig",
    "PPOLossStats",
    "RolloutBuffer",
    "compute_gae",
    "evaluate_ppo_chunk",
]

# 各动作子头在策略损失 / KL 锚点中的相对权重（平衡高频 creep 与低频 spawn/build 决策）。
DEFAULT_HEAD_WEIGHTS: dict[str, float] = {
    "move_target": 1.0,
    "work_op": 1.0,
    "creep_ptr": 0.8,
    "spawn_op": 1.2,
    "spawn_dir": 0.6,
    "body_seq": 1.0,
    "spawn_ptr": 0.6,
    "tower_op": 0.8,
    "tower_ptr": 0.8,
    "link_target": 0.6,
    "build_type": 1.2,
    "build_xy": 1.0,
    "remove_ptr": 0.8,
}

# 各动作子头在归一化熵正则中的独立权重（与 PG/KL 权重解耦）：
# build_xy 熵权重严格为 0，杜绝切到非 noop build_type 白嫖 2500 格熵分的套利；
# body_seq 熵权重压低到 0.1，防止强熵正则把已学出的健康身体拉回随机乱拼。
DEFAULT_ENTROPY_WEIGHTS: dict[str, float] = {
    "move_target": 1.0,
    "work_op": 1.0,
    "creep_ptr": 0.8,
    "spawn_op": 1.0,
    "spawn_dir": 0.6,
    "body_seq": 0.1,
    "spawn_ptr": 0.6,
    "tower_op": 0.8,
    "tower_ptr": 0.8,
    "link_target": 0.6,
    "build_type": 1.0,
    "build_xy": 0.0,
    "remove_ptr": 0.8,
}


def _ppo_head_term(
    new_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ent: torch.Tensor,
    kl_bc: torch.Tensor,
    active: torch.Tensor,
    adv: torch.Tensor,
    clip_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    act_f = active.to(dtype=torch.float32)
    cnt = act_f.sum()
    adv_b = adv.unsqueeze(-1).expand_as(new_lp) if new_lp.ndim > adv.ndim else adv
    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    pg = -torch.minimum(ratio * adv_b, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_b) * act_f
    approx_kl = ((ratio - 1.0) - log_ratio) * act_f
    clipped = ((ratio - 1.0).abs() > clip_eps).to(dtype=torch.float32) * act_f
    abs_diff = ((new_lp - old_lp).abs() * act_f).amax() if new_lp.numel() > 0 else new_lp.new_zeros(())
    return pg.sum(), ent.sum(), kl_bc.sum(), approx_kl.sum(), clipped.sum(), cnt, abs_diff


def _unroll_backbone(
    policy: ScreepsZeroNet,
    sp: torch.Tensor,
    en: torch.Tensor,
    em: torch.Tensor,
    xy: torch.Tensor,
    gl: torch.Tensor,
    ps: torch.Tensor,
    mcm: torch.Tensor,
    rm_seq: torch.Tensor,
    init_rh: torch.Tensor,
    init_ch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_c, n_slots, _ = en.shape
    bt = bsz * t_c
    f_map, e_flat, ri_flat = policy.encode_backbone(
        sp.reshape(bt, *sp.shape[2:]),
        en.reshape(bt, n_slots, -1),
        em.reshape(bt, n_slots),
        xy.reshape(bt, n_slots, 2),
        gl.reshape(bt, -1),
    )
    e_seq = e_flat.reshape(bsz, t_c, n_slots, -1)
    ri_seq = ri_flat.reshape(bsz, t_c, -1)
    rh = init_rh.to(device=en.device, dtype=torch.float32)
    ch = init_ch.to(device=en.device, dtype=torch.float32)
    rh_list: list[torch.Tensor] = []
    ch_list: list[torch.Tensor] = []
    for t in range(t_c):
        keep_f = (~rm_seq[:, t]).to(dtype=torch.float32)
        rh = rh * keep_f.unsqueeze(-1)
        ch = ch * keep_f.view(bsz, 1, 1)
        ps_t = torch.where(rm_seq[:, t].unsqueeze(1), ps.new_full((bsz, n_slots), -1), ps[:, t])
        rh, ch = policy.step_recurrence(e_seq[:, t], ri_seq[:, t], rh, ch, ps_t, mcm[:, t])
        rh_list.append(rh)
        ch_list.append(ch)
    return (
        f_map,
        e_flat,
        torch.stack(rh_list, dim=1).reshape(bt, -1),
        torch.stack(ch_list, dim=1).reshape(bt, n_slots, -1),
        rh.detach(),
        ch.detach(),
    )


def evaluate_ppo_chunk(
    ac: ZeroActorCritic,
    chunk: dict[str, torch.Tensor],
    init_room_h: torch.Tensor,
    init_creep_h: torch.Tensor,
    temps: HeadTemps,
    cfg: PPOConfig,
    bc_anchor: ScreepsZeroNet | None = None,
    bc_init_room_h: torch.Tensor | None = None,
    bc_init_creep_h: torch.Tensor | None = None,
    adv_override: torch.Tensor | None = None,
    actor_enabled: bool = True,
    head_weights: dict[str, float] | None = None,
    record_head_diffs: bool = False,
    entropy_weights: dict[str, float] | None = None,
) -> PPOLossStats:
    """在 float32 下严格重算一个 (B, T_c) 序列块的全部复合动作 log_prob / V / KL / PPO loss。"""
    device = next(ac.parameters()).device
    hw = head_weights or DEFAULT_HEAD_WEIGHTS
    ew = dict(DEFAULT_ENTROPY_WEIGHTS) if entropy_weights is None else {**DEFAULT_ENTROPY_WEIGHTS, **entropy_weights}

    sp = chunk["spatial"].to(device=device, dtype=torch.float32)
    en = chunk["entities"].to(device=device, dtype=torch.float32)
    em = chunk["entity_mask"].to(device=device, dtype=torch.bool)
    xy = chunk["entity_xy"].to(device=device, dtype=torch.long)
    gl = chunk["globals"].to(device=device, dtype=torch.float32)
    ps = chunk["prev_slot"].to(device=device, dtype=torch.long)
    mcm = chunk["my_creep_mask"].to(device=device, dtype=torch.bool)
    rm_seq = chunk["reset_mask"].to(device=device, dtype=torch.bool)
    adv_seq = (chunk["advantages"] if adv_override is None else adv_override).to(device=device, dtype=torch.float32)
    ret_seq = chunk["returns"].to(device=device, dtype=torch.float32)
    old_val_seq = chunk["old_values"].to(device=device, dtype=torch.float32)

    bsz, t_c, n_slots, _ = en.shape
    bt = bsz * t_c

    f_map, e_flat, rh_flat, ch_flat, last_rh, last_ch = _unroll_backbone(
        ac.policy, sp, en, em, xy, gl, ps, mcm, rm_seq, init_room_h, init_creep_h
    )
    v_rh = rh_flat.detach() if cfg.detach_critic_trunk else rh_flat
    v_ch = ch_flat.detach() if cfg.detach_critic_trunk else ch_flat
    values = ac.value_head(v_rh, gl.reshape(bt, -1), v_ch, mcm.reshape(bt, n_slots))
    ret_flat = ret_seq.reshape(bt)
    if cfg.vf_clip_eps > 0.0:
        ov_flat = old_val_seq.reshape(bt)
        v_cl = ov_flat + (values - ov_flat).clamp(-cfg.vf_clip_eps, cfg.vf_clip_eps)
        vf_loss = 0.5 * torch.maximum((values - ret_flat).pow(2), (v_cl - ret_flat).pow(2)).mean()
    else:
        vf_loss = 0.5 * (values - ret_flat).pow(2).mean()

    if not actor_enabled:
        z = vf_loss.new_zeros(())
        return PPOLossStats(
            cfg.vf_coef * vf_loss, z, vf_loss, z, z, z, z, z, {}, last_rh, last_ch, None, None
        )

    bc_last_rh = bc_last_ch = bc_e_flat = bc_rh_flat = bc_ch_flat = bc_f_map = bc_keys = None
    if bc_anchor is not None:
        with torch.no_grad():
            brh0 = bc_init_room_h if bc_init_room_h is not None else bc_anchor.init_room_hidden(bsz, device)
            bch0 = bc_init_creep_h if bc_init_creep_h is not None else bc_anchor.init_creep_hidden(bsz, n_slots, device)
            bc_f_map, bc_e_flat, bc_rh_flat, bc_ch_flat, bc_last_rh, bc_last_ch = _unroll_backbone(
                bc_anchor, sp, en, em, xy, gl, ps, mcm, rm_seq, brh0, bch0
            )
            bc_keys = bc_anchor.heads.encode_keys(bc_e_flat)

    keys = ac.policy.heads.encode_keys(e_flat)
    adv_flat = adv_seq.reshape(bt)
    zero = vf_loss.new_zeros(())
    pg_num = ent_num = kl_num = akl_num = clip_num = w_den = ent_den = tot_cnt = max_err = zero
    head_diffs: dict[str, float] = {}
    h_idx = {name: i for i, name in enumerate(PPO_HEAD_NAMES)}
    h_ent_vals: list[torch.Tensor] = [zero for _ in PPO_HEAD_NAMES]
    h_ent_cnts: list[torch.Tensor] = [zero for _ in PPO_HEAD_NAMES]

    def _accum(
        name: str,
        new_lp: torch.Tensor,
        ent: torch.Tensor,
        active: torch.Tensor,
        cur_log_p: torch.Tensor | None,
        bc_logits: torch.Tensor | None,
        mask: torch.Tensor | None,
        kl_direct: torch.Tensor | None = None,
    ) -> None:
        nonlocal pg_num, ent_num, kl_num, akl_num, clip_num, w_den, ent_den, tot_cnt, max_err
        old_lp = chunk[f"lp_{name}"].to(device=device, dtype=torch.float32).reshape(new_lp.shape)
        old_act = chunk[f"act_{name}"].to(device=device, dtype=torch.bool).reshape(active.shape)
        eff = active & old_act
        if kl_direct is not None:
            kl_t = kl_direct
        elif bc_logits is not None and cur_log_p is not None and mask is not None:
            with torch.no_grad():
                bc_lp = safe_masked_log_softmax(bc_logits.float() / temps.temp(name), mask.to(dtype=torch.bool), dim=-1)
            kl_t = categorical_kl(cur_log_p, bc_lp, mask, eff)
        else:
            kl_t = new_lp.new_zeros(new_lp.shape)
        pg_s, ent_s, kl_s, akl_s, cl_s, cnt, adiff = _ppo_head_term(
            new_lp, old_lp, ent, kl_t, eff, adv_flat, cfg.clip_eps
        )
        # 训练路径默认零 .item() GPU->CPU 同步；仅在单测/诊断传 record_head_diffs=True 时逐头读回。
        has_t = cnt > 0
        w = float(hw.get(name, 1.0))
        w_ent = float(ew.get(name, 1.0))
        w_eff = torch.where(has_t, pg_s.new_tensor(w), pg_s.new_tensor(0.0))
        w_ent_eff = torch.where(has_t, ent_s.new_tensor(w_ent), ent_s.new_tensor(0.0))
        inv_c = 1.0 / cnt.clamp(min=1.0)
        pg_num = pg_num + w_eff * (pg_s * inv_c)
        ent_num = ent_num + w_ent_eff * (ent_s * inv_c)
        kl_num = kl_num + w_eff * (kl_s * inv_c)
        w_den = w_den + w_eff
        ent_den = ent_den + w_ent_eff
        hi = h_idx[name]
        has_t_f = has_t.to(dtype=torch.float32)
        h_ent_vals[hi] = h_ent_vals[hi] + (ent_s * inv_c) * has_t_f
        h_ent_cnts[hi] = h_ent_cnts[hi] + has_t_f
        akl_num = akl_num + akl_s
        clip_num = clip_num + cl_s
        tot_cnt = tot_cnt + cnt
        max_err = torch.maximum(max_err, adiff)
        if record_head_diffs:
            head_diffs[name] = float(adiff.detach().cpu().item()) if bool(has_t.item()) else 0.0

    # 1. Creeps
    mcm_flat = mcm.reshape(bt, n_slots)
    hc = ac.policy.heads.creep_fuse(torch.cat([e_flat, rh_flat.unsqueeze(1).expand(bt, n_slots, -1), ch_flat], dim=-1))
    bc_hc = None
    if bc_anchor is not None and bc_e_flat is not None and bc_rh_flat is not None and bc_ch_flat is not None:
        with torch.no_grad():
            bc_hc = bc_anchor.heads.creep_fuse(torch.cat([bc_e_flat, bc_rh_flat.unsqueeze(1).expand(bt, n_slots, -1), bc_ch_flat], dim=-1))

    mv_a = chunk["mc_mt"].to(device=device, dtype=torch.long).reshape(bt, n_slots)
    mv_m = chunk["mc_mt_mask"].to(device=device, dtype=torch.bool).reshape(bt, n_slots, -1)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.move_target_logits(hc, keys), mv_m, mv_a, mcm_flat, temps.temp("move_target"))
    _accum("move_target", lp, ent, act, lps, (bc_anchor.heads.move_target_logits(bc_hc, bc_keys) if bc_anchor and bc_hc is not None else None), mv_m)

    wk_a = chunk["mc_wk"].to(device=device, dtype=torch.long).reshape(bt, n_slots)
    wk_m = chunk["mc_wk_mask"].to(device=device, dtype=torch.bool).reshape(bt, n_slots, -1)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.creep_work(hc), wk_m, wk_a, mcm_flat, temps.temp("work_op"))
    _accum("work_op", lp, ent, act, lps, (bc_anchor.heads.creep_work(bc_hc) if bc_anchor and bc_hc is not None else None), wk_m)

    pt_a = chunk["mc_pt"].to(device=device, dtype=torch.long).reshape(bt, n_slots)
    pt_m = chunk["mc_pt_mask"].to(device=device, dtype=torch.bool).reshape(bt, n_slots, n_slots)
    pt_v = ac.work_needs_target.to(device=device)[wk_a] & mcm_flat & (pt_a >= 0) & pt_m.any(dim=-1)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.creep_ptr(hc, keys, wk_a), pt_m, pt_a, pt_v, temps.temp("creep_ptr"))
    bc_pt_l = bc_anchor.heads.creep_ptr(bc_hc, bc_keys, wk_a) if (bc_anchor and bc_hc is not None and bc_keys is not None) else None
    _accum("creep_ptr", lp, ent, act, lps, bc_pt_l, pt_m)

    # 2. Spawns
    sp_idx = chunk["sp_idx"].to(device=device, dtype=torch.long).reshape(bt, MAX_SPAWN_SLOTS)
    sp_v = chunk["sp_valid"].to(device=device, dtype=torch.bool).reshape(bt, MAX_SPAWN_SLOTS)
    sp_op_m = chunk["sp_op_mask"].to(device=device, dtype=torch.bool).reshape(bt, MAX_SPAWN_SLOTS, -1)
    sp_dir_m = chunk["sp_dir_mask"].to(device=device, dtype=torch.bool).reshape(bt, MAX_SPAWN_SLOTS, -1)
    sp_pt_m = chunk["sp_pt_mask"].to(device=device, dtype=torch.bool).reshape(bt, MAX_SPAWN_SLOTS, n_slots)
    sp_en = chunk["spawn_energy"].to(device=device, dtype=torch.long).reshape(bt)

    hs = ac.policy.heads.struct_fuse(torch.cat([ac._gather_slots(e_flat, sp_idx), rh_flat.unsqueeze(1).expand(bt, MAX_SPAWN_SLOTS, -1)], dim=-1))
    bc_hs = None
    if bc_anchor is not None and bc_e_flat is not None and bc_rh_flat is not None:
        with torch.no_grad():
            bc_hs = bc_anchor.heads.struct_fuse(torch.cat([ac._gather_slots(bc_e_flat, sp_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_SPAWN_SLOTS, -1)], dim=-1))

    sop_a = chunk["sp_op"].to(device=device, dtype=torch.long).reshape(bt, MAX_SPAWN_SLOTS)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.spawn_op(hs), sp_op_m, sop_a, sp_v, temps.temp("spawn_op"))
    _accum("spawn_op", lp, ent, act, lps, (bc_anchor.heads.spawn_op(bc_hs) if bc_anchor and bc_hs is not None else None), sp_op_m)

    is_cr = sp_v & (sop_a == SPAWN_OP_TO_IDX["createCreep"])
    sdir_a = chunk["sp_dir"].to(device=device, dtype=torch.long).reshape(bt, MAX_SPAWN_SLOTS)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.spawn_dir(hs), sp_dir_m, sdir_a, is_cr & sp_dir_m.any(dim=-1), temps.temp("spawn_dir"))
    _accum("spawn_dir", lp, ent, act, lps, (bc_anchor.heads.spawn_dir(bc_hs) if bc_anchor and bc_hs is not None else None), sp_dir_m)

    btok = chunk["sp_body_tok"].to(device=device, dtype=torch.long).reshape(bt * MAX_SPAWN_SLOTS, MAX_CREEP_SIZE + 1)
    blen = chunk["sp_body_len"].to(device=device, dtype=torch.long).reshape(bt * MAX_SPAWN_SLOTS)
    ben = sp_en.unsqueeze(1).expand(bt, MAX_SPAWN_SLOTS).reshape(-1)
    blp, bent, bfree, bkl = ac.eval_body_seq(
        hs.reshape(bt * MAX_SPAWN_SLOTS, -1), btok, blen, ben, is_cr.reshape(-1),
        temps.temp("body_seq"), bc_policy=bc_anchor,
        bc_hs_flat=(bc_hs.reshape(bt * MAX_SPAWN_SLOTS, -1) if bc_hs is not None else None),
    )
    _accum("body_seq", blp.reshape(bt, MAX_SPAWN_SLOTS), bent.reshape(bt, MAX_SPAWN_SLOTS), bfree.reshape(bt, MAX_SPAWN_SLOTS), None, None, None, kl_direct=bkl.reshape(bt, MAX_SPAWN_SLOTS))

    spt_a = chunk["sp_pt"].to(device=device, dtype=torch.long).reshape(bt, MAX_SPAWN_SLOTS)
    is_spt = sp_v & ((sop_a == SPAWN_OP_TO_IDX["renewCreep"]) | (sop_a == SPAWN_OP_TO_IDX["recycleCreep"])) & (spt_a >= 0) & sp_pt_m.any(dim=-1)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.spawn_ptr(hs, keys, sop_a), sp_pt_m, spt_a, is_spt, temps.temp("spawn_ptr"))
    bc_spt_l = bc_anchor.heads.spawn_ptr(bc_hs, bc_keys, sop_a) if (bc_anchor and bc_hs is not None and bc_keys is not None) else None
    _accum("spawn_ptr", lp, ent, act, lps, bc_spt_l, sp_pt_m)

    # 3. Towers
    tw_idx = chunk["tw_idx"].to(device=device, dtype=torch.long).reshape(bt, MAX_TOWER_SLOTS)
    tw_v = chunk["tw_valid"].to(device=device, dtype=torch.bool).reshape(bt, MAX_TOWER_SLOTS)
    tw_op_m = chunk["tw_op_mask"].to(device=device, dtype=torch.bool).reshape(bt, MAX_TOWER_SLOTS, -1)
    tw_pt_m = chunk["tw_pt_mask"].to(device=device, dtype=torch.bool).reshape(bt, MAX_TOWER_SLOTS, n_slots)
    ht = ac.policy.heads.struct_fuse(torch.cat([ac._gather_slots(e_flat, tw_idx), rh_flat.unsqueeze(1).expand(bt, MAX_TOWER_SLOTS, -1)], dim=-1))
    bc_ht = None
    if bc_anchor is not None and bc_e_flat is not None and bc_rh_flat is not None:
        with torch.no_grad():
            bc_ht = bc_anchor.heads.struct_fuse(torch.cat([ac._gather_slots(bc_e_flat, tw_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_TOWER_SLOTS, -1)], dim=-1))
    top_a = chunk["tw_op"].to(device=device, dtype=torch.long).reshape(bt, MAX_TOWER_SLOTS)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.tower_op(ht), tw_op_m, top_a, tw_v, temps.temp("tower_op"))
    _accum("tower_op", lp, ent, act, lps, (bc_anchor.heads.tower_op(bc_ht) if bc_anchor and bc_ht is not None else None), tw_op_m)

    tpt_a = chunk["tw_pt"].to(device=device, dtype=torch.long).reshape(bt, MAX_TOWER_SLOTS)
    is_tpt = tw_v & (top_a > 0) & (tpt_a >= 0) & tw_pt_m.any(dim=-1)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.tower_ptr(ht, keys, top_a), tw_pt_m, tpt_a, is_tpt, temps.temp("tower_ptr"))
    bc_tpt_l = bc_anchor.heads.tower_ptr(bc_ht, bc_keys, top_a) if (bc_anchor and bc_ht is not None and bc_keys is not None) else None
    _accum("tower_ptr", lp, ent, act, lps, bc_tpt_l, tw_pt_m)

    # 4. Links
    lk_idx = chunk["lk_idx"].to(device=device, dtype=torch.long).reshape(bt, MAX_LINK_SLOTS)
    lk_v = chunk["lk_valid"].to(device=device, dtype=torch.bool).reshape(bt, MAX_LINK_SLOTS)
    lk_m = chunk["lk_mask"].to(device=device, dtype=torch.bool).reshape(bt, MAX_LINK_SLOTS, -1)
    hl = ac.policy.heads.struct_fuse(torch.cat([ac._gather_slots(e_flat, lk_idx), rh_flat.unsqueeze(1).expand(bt, MAX_LINK_SLOTS, -1)], dim=-1))
    bc_hl = None
    if bc_anchor is not None and bc_e_flat is not None and bc_rh_flat is not None:
        with torch.no_grad():
            bc_hl = bc_anchor.heads.struct_fuse(torch.cat([ac._gather_slots(bc_e_flat, lk_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_LINK_SLOTS, -1)], dim=-1))
    lk_a = chunk["lk_tgt"].to(device=device, dtype=torch.long).reshape(bt, MAX_LINK_SLOTS)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.link_logits(hl, keys), lk_m, lk_a, lk_v, temps.temp("link_target"))
    bc_lk_l = bc_anchor.heads.link_logits(bc_hl, bc_keys) if (bc_anchor and bc_hl is not None and bc_keys is not None) else None
    _accum("link_target", lp, ent, act, lps, bc_lk_l, lk_m)

    # 5. Room build & remove
    room_v = torch.ones((bt,), dtype=torch.bool, device=device)
    bt_a = chunk["btype"].to(device=device, dtype=torch.long).reshape(bt)
    bt_m = chunk["btype_mask"].to(device=device, dtype=torch.bool).reshape(bt, -1)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.build_head.forward_type(rh_flat), bt_m, bt_a, room_v, temps.temp("build_type"))
    bc_bt_l = bc_anchor.heads.build_head.forward_type(bc_rh_flat) if (bc_anchor and bc_rh_flat is not None) else None
    _accum("build_type", lp, ent, act, lps, bc_bt_l, bt_m)

    bxy_a = chunk["bxy"].to(device=device, dtype=torch.long).reshape(bt)
    bxy_m = chunk["bxy_mask"].to(device=device, dtype=torch.bool).reshape(bt, ROOM_SIZE * ROOM_SIZE)
    xy_maps = ac.policy.heads.build_head.forward_xy_maps(f_map, rh_flat)
    sel_ch = (bt_a - 1).clamp(min=0, max=xy_maps.shape[1] - 1)
    bt_ar = torch.arange(bt, device=device)
    sel_bxy_l = xy_maps[bt_ar, sel_ch].reshape(bt, ROOM_SIZE * ROOM_SIZE)
    bc_bxy_l = None
    if bc_anchor is not None and bc_f_map is not None and bc_rh_flat is not None:
        with torch.no_grad():
            bc_bxy_l = bc_anchor.heads.build_head.forward_xy_maps(bc_f_map, bc_rh_flat)[bt_ar, sel_ch].reshape(bt, ROOM_SIZE * ROOM_SIZE)
    lp, ent, act, lps = masked_cat_eval(sel_bxy_l, bxy_m, bxy_a, (bt_a > 0) & (bxy_a >= 0) & bxy_m.any(dim=-1), temps.temp("build_xy"))
    _accum("build_xy", lp, ent, act, lps, bc_bxy_l, bxy_m)

    rm_a = chunk["rm_ptr"].to(device=device, dtype=torch.long).reshape(bt)
    rm_m = chunk["rm_mask"].to(device=device, dtype=torch.bool).reshape(bt, -1)
    lp, ent, act, lps = masked_cat_eval(ac.policy.heads.remove_logits(rh_flat, keys), rm_m, rm_a, room_v, temps.temp("remove_ptr"))
    bc_rm_l = bc_anchor.heads.remove_logits(bc_rh_flat, bc_keys) if (bc_anchor and bc_rh_flat is not None and bc_keys is not None) else None
    _accum("remove_ptr", lp, ent, act, lps, bc_rm_l, rm_m)

    denom = w_den.clamp(min=1.0)
    pg_loss = pg_num / denom
    entropy = ent_num / ent_den.clamp(min=1e-8)
    kl_bc = kl_num / denom
    approx_kl = akl_num / tot_cnt.clamp(min=1.0)
    clip_frac = clip_num / tot_cnt.clamp(min=1.0)
    total_loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy + cfg.kl_bc_coef * kl_bc
    head_ents = torch.stack(h_ent_vals) / torch.stack(h_ent_cnts).clamp(min=1.0)
    return PPOLossStats(
        total_loss, pg_loss, vf_loss, entropy, kl_bc, approx_kl, clip_frac, max_err,
        head_diffs, last_rh, last_ch, bc_last_rh, bc_last_ch, head_ents=head_ents,
    )
