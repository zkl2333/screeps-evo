"""M2 在线 PPO 子头级 TBPTT 损失重算模块（严格对齐 rollout 因果条件因子分解）。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from bridge.vec_env import MAX_LINK_SLOTS, MAX_SPAWN_SLOTS, MAX_TOWER_SLOTS
from zero.heads import safe_masked_log_softmax
from zero.model import ScreepsZeroNet
from zero.ppo_actor import ZeroActorCritic
from zero.ppo_body import PPO_HEAD_NAMES, HeadTemps, body_bc_log_probs, categorical_kl, masked_cat_eval
from zero.ppo_buffer import PPOConfig, PPOLossStats, RolloutBuffer, compute_gae
from zero.schema import MAX_CREEP_SIZE, ROOM_SIZE, SPAWN_OP_TO_IDX

__all__ = [
    "DEFAULT_ENTROPY_WEIGHTS",
    "DEFAULT_HEAD_WEIGHTS",
    "BcRefChunk",
    "PPOConfig",
    "PPOLossStats",
    "RolloutBuffer",
    "compute_bc_ref_chunk",
    "compute_gae",
    "evaluate_ppo_chunk",
]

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

# build_xy 熵权重严格为 0，杜绝白嫖 2500 格熵分；body_seq 压低到 0.1 防拉回随机乱拼。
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

_F32_CHUNK_KEYS = frozenset({"spatial", "entities", "globals", "returns", "old_values"})
_BOOL_CHUNK_KEYS = frozenset({
    "entity_mask", "my_creep_mask", "reset_mask", "mc_mt_mask", "mc_wk_mask", "mc_pt_mask",
    "sp_valid", "sp_op_mask", "sp_dir_mask", "sp_pt_mask", "tw_valid", "tw_op_mask", "tw_pt_mask",
    "lk_valid", "lk_mask", "btype_mask", "bxy_mask", "rm_mask",
})


@dataclass
class BcRefChunk:
    """单个 TBPTT chunk 的冻结 bc_anchor 参考输出（跨 epoch 复用，避免重复前向）。"""

    last_room_h: torch.Tensor
    last_creep_h: torch.Tensor
    head_log_ps: dict[str, torch.Tensor]
    body_log_ps: list[torch.Tensor]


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
    amp_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_c, n_slots, _ = en.shape
    bt = bsz * t_c
    with torch.autocast(device_type=sp.device.type, dtype=torch.bfloat16, enabled=amp_bf16 and sp.device.type in ("mps", "cpu")):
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


def _move_chunk_inputs(chunk: dict[str, torch.Tensor], device: torch.device, adv_override: torch.Tensor | None) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in chunk.items():
        if k == "advantages":
            continue
        if k in _F32_CHUNK_KEYS or k.startswith("lp_"):
            dt = torch.float32
        elif k in _BOOL_CHUNK_KEYS or k.startswith("act_"):
            dt = torch.bool
        else:
            dt = torch.long
        out[k] = v.to(device=device, dtype=dt)
    if adv_override is not None or "advantages" in chunk:
        out["advantages"] = (chunk["advantages"] if adv_override is None else adv_override).to(device=device, dtype=torch.float32)
    return out


@torch.no_grad()
def compute_bc_ref_chunk(
    bc_anchor: ScreepsZeroNet,
    chunk: dict[str, torch.Tensor],
    bc_init_room_h: torch.Tensor,
    bc_init_creep_h: torch.Tensor,
    temps: HeadTemps,
    part_costs: torch.Tensor,
    device: torch.device | None = None,
    amp_bf16: bool = False,
) -> BcRefChunk:
    """一次性计算冻结 bc_anchor 在单个 chunk 上的参考分布（含跨 chunk GRU 隐状态推进）。"""
    dev = device if device is not None else next(bc_anchor.parameters()).device
    amp_on = bool(amp_bf16) and dev.type in ("mps", "cpu")
    c = _move_chunk_inputs(chunk, dev, None)
    bsz, t_c, n_slots, _ = c["entities"].shape
    bt = bsz * t_c
    sp_idx = c["sp_idx"].reshape(bt, MAX_SPAWN_SLOTS)
    tw_idx = c["tw_idx"].reshape(bt, MAX_TOWER_SLOTS)
    lk_idx = c["lk_idx"].reshape(bt, MAX_LINK_SLOTS)
    wk_a = c["mc_wk"].reshape(bt, n_slots)
    sop_a = c["sp_op"].reshape(bt, MAX_SPAWN_SLOTS)
    top_a = c["tw_op"].reshape(bt, MAX_TOWER_SLOTS)
    bt_a = c["btype"].reshape(bt)
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
        bc_f_map, bc_e_flat, bc_rh_flat, bc_ch_flat, bc_last_rh, bc_last_ch = _unroll_backbone(
            bc_anchor, c["spatial"], c["entities"], c["entity_mask"], c["entity_xy"], c["globals"],
            c["prev_slot"], c["my_creep_mask"], c["reset_mask"], bc_init_room_h, bc_init_creep_h, amp_bf16=amp_on,
        )
        bc_keys = bc_anchor.heads.encode_keys(bc_e_flat)
        bc_hc = bc_anchor.heads.creep_fuse(torch.cat([bc_e_flat, bc_rh_flat.unsqueeze(1).expand(bt, n_slots, -1), bc_ch_flat], dim=-1))
        bc_hs = bc_anchor.heads.struct_fuse(torch.cat([ZeroActorCritic._gather_slots(bc_e_flat, sp_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_SPAWN_SLOTS, -1)], dim=-1))
        bc_ht = bc_anchor.heads.struct_fuse(torch.cat([ZeroActorCritic._gather_slots(bc_e_flat, tw_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_TOWER_SLOTS, -1)], dim=-1))
        bc_hl = bc_anchor.heads.struct_fuse(torch.cat([ZeroActorCritic._gather_slots(bc_e_flat, lk_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_LINK_SLOTS, -1)], dim=-1))
        bxy_maps = bc_anchor.heads.build_head.forward_xy_maps(bc_f_map, bc_rh_flat)
        sel_ch = (bt_a - 1).clamp(min=0, max=bxy_maps.shape[1] - 1)
        bt_ar = torch.arange(bt, device=dev)
        logits_map = {
            "move_target": bc_anchor.heads.move_target_logits(bc_hc, bc_keys),
            "work_op": bc_anchor.heads.creep_work(bc_hc),
            "creep_ptr": bc_anchor.heads.creep_ptr(bc_hc, bc_keys, wk_a),
            "spawn_op": bc_anchor.heads.spawn_op(bc_hs),
            "spawn_dir": bc_anchor.heads.spawn_dir(bc_hs),
            "spawn_ptr": bc_anchor.heads.spawn_ptr(bc_hs, bc_keys, sop_a),
            "tower_op": bc_anchor.heads.tower_op(bc_ht),
            "tower_ptr": bc_anchor.heads.tower_ptr(bc_ht, bc_keys, top_a),
            "link_target": bc_anchor.heads.link_logits(bc_hl, bc_keys),
            "build_type": bc_anchor.heads.build_head.forward_type(bc_rh_flat),
            "build_xy": bxy_maps[bt_ar, sel_ch].reshape(bt, ROOM_SIZE * ROOM_SIZE),
            "remove_ptr": bc_anchor.heads.remove_logits(bc_rh_flat, bc_keys),
        }
    masks_map = {
        "move_target": c["mc_mt_mask"].reshape(bt, n_slots, -1),
        "work_op": c["mc_wk_mask"].reshape(bt, n_slots, -1),
        "creep_ptr": c["mc_pt_mask"].reshape(bt, n_slots, n_slots),
        "spawn_op": c["sp_op_mask"].reshape(bt, MAX_SPAWN_SLOTS, -1),
        "spawn_dir": c["sp_dir_mask"].reshape(bt, MAX_SPAWN_SLOTS, -1),
        "spawn_ptr": c["sp_pt_mask"].reshape(bt, MAX_SPAWN_SLOTS, n_slots),
        "tower_op": c["tw_op_mask"].reshape(bt, MAX_TOWER_SLOTS, -1),
        "tower_ptr": c["tw_pt_mask"].reshape(bt, MAX_TOWER_SLOTS, n_slots),
        "link_target": c["lk_mask"].reshape(bt, MAX_LINK_SLOTS, -1),
        "build_type": c["btype_mask"].reshape(bt, -1),
        "build_xy": c["bxy_mask"].reshape(bt, ROOM_SIZE * ROOM_SIZE),
        "remove_ptr": c["rm_mask"].reshape(bt, -1),
    }
    head_log_ps = {
        name: safe_masked_log_softmax(lg.float() / temps.temp(name), masks_map[name].to(dtype=torch.bool), dim=-1)
        for name, lg in logits_map.items()
    }
    sp_v = c["sp_valid"].reshape(bt, MAX_SPAWN_SLOTS)
    is_cr = sp_v & (sop_a == SPAWN_OP_TO_IDX["createCreep"])
    btok = c["sp_body_tok"].reshape(bt * MAX_SPAWN_SLOTS, MAX_CREEP_SIZE + 1)
    blen = c["sp_body_len"].reshape(bt * MAX_SPAWN_SLOTS)
    ben = c["spawn_energy"].reshape(bt).unsqueeze(1).expand(bt, MAX_SPAWN_SLOTS).reshape(-1)
    body_log_ps = body_bc_log_probs(
        bc_anchor, bc_hs.reshape(bt * MAX_SPAWN_SLOTS, -1), btok, blen, ben, is_cr.reshape(-1), part_costs, temps.temp("body_seq")
    )
    return BcRefChunk(bc_last_rh, bc_last_ch, head_log_ps, body_log_ps)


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
    bc_ref: BcRefChunk | None = None,
) -> PPOLossStats:
    """重算一个 (B, T_c) 序列块的全部复合动作 log_prob / V / KL / PPO loss（概率/比率/KL/损失严格 float32）。"""
    device = next(ac.parameters()).device
    amp_on = bool(cfg.amp_bf16) and device.type in ("mps", "cpu")
    hw = head_weights or DEFAULT_HEAD_WEIGHTS
    ew = dict(DEFAULT_ENTROPY_WEIGHTS) if entropy_weights is None else {**DEFAULT_ENTROPY_WEIGHTS, **entropy_weights}
    c = _move_chunk_inputs(chunk, device, adv_override)

    sp, en = c["spatial"], c["entities"]
    em, xy, gl, ps, mcm, rm_seq = c["entity_mask"], c["entity_xy"], c["globals"], c["prev_slot"], c["my_creep_mask"], c["reset_mask"]
    adv_seq, ret_seq, old_val_seq = c["advantages"], c["returns"], c["old_values"]

    bsz, t_c, n_slots, _ = en.shape
    bt = bsz * t_c

    f_map, e_flat, rh_flat, ch_flat, last_rh, last_ch = _unroll_backbone(
        ac.policy, sp, en, em, xy, gl, ps, mcm, rm_seq, init_room_h, init_creep_h, amp_bf16=amp_on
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

    live_bc = bc_anchor is not None and bc_ref is None
    bc_last_rh = bc_ref.last_room_h if bc_ref is not None else None
    bc_last_ch = bc_ref.last_creep_h if bc_ref is not None else None
    bc_hs = None
    sp_idx = c["sp_idx"].reshape(bt, MAX_SPAWN_SLOTS)
    tw_idx = c["tw_idx"].reshape(bt, MAX_TOWER_SLOTS)
    lk_idx = c["lk_idx"].reshape(bt, MAX_LINK_SLOTS)
    wk_a = c["mc_wk"].reshape(bt, n_slots)
    mv_a = c["mc_mt"].reshape(bt, n_slots)
    sop_a = c["sp_op"].reshape(bt, MAX_SPAWN_SLOTS)
    top_a = c["tw_op"].reshape(bt, MAX_TOWER_SLOTS)
    bt_a = c["btype"].reshape(bt)
    mcm_flat = mcm.reshape(bt, n_slots)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
        keys = ac.policy.heads.encode_keys(e_flat)
        hc = ac.policy.heads.creep_fuse(torch.cat([e_flat, rh_flat.unsqueeze(1).expand(bt, n_slots, -1), ch_flat], dim=-1))
        hs = ac.policy.heads.struct_fuse(torch.cat([ac._gather_slots(e_flat, sp_idx), rh_flat.unsqueeze(1).expand(bt, MAX_SPAWN_SLOTS, -1)], dim=-1))
        ht = ac.policy.heads.struct_fuse(torch.cat([ac._gather_slots(e_flat, tw_idx), rh_flat.unsqueeze(1).expand(bt, MAX_TOWER_SLOTS, -1)], dim=-1))
        hl = ac.policy.heads.struct_fuse(torch.cat([ac._gather_slots(e_flat, lk_idx), rh_flat.unsqueeze(1).expand(bt, MAX_LINK_SLOTS, -1)], dim=-1))
        xy_maps = ac.policy.heads.build_head.forward_xy_maps(f_map, rh_flat)
        sel_ch = (bt_a - 1).clamp(min=0, max=xy_maps.shape[1] - 1)
        bt_ar = torch.arange(bt, device=device)
        p_logits = {
            "move_target": ac.policy.heads.move_target_logits(hc, keys),
            "work_op": ac.policy.heads.creep_work(hc),
            "creep_ptr": ac.policy.heads.creep_ptr(hc, keys, wk_a),
            "spawn_op": ac.policy.heads.spawn_op(hs),
            "spawn_dir": ac.policy.heads.spawn_dir(hs),
            "spawn_ptr": ac.policy.heads.spawn_ptr(hs, keys, sop_a),
            "tower_op": ac.policy.heads.tower_op(ht),
            "tower_ptr": ac.policy.heads.tower_ptr(ht, keys, top_a),
            "link_target": ac.policy.heads.link_logits(hl, keys),
            "build_type": ac.policy.heads.build_head.forward_type(rh_flat),
            "build_xy": xy_maps[bt_ar, sel_ch].reshape(bt, ROOM_SIZE * ROOM_SIZE),
            "remove_ptr": ac.policy.heads.remove_logits(rh_flat, keys),
        }
        b_logits: dict[str, torch.Tensor] = {}
        if live_bc:
            assert bc_anchor is not None
            with torch.no_grad():
                brh0 = bc_init_room_h if bc_init_room_h is not None else bc_anchor.init_room_hidden(bsz, device)
                bch0 = bc_init_creep_h if bc_init_creep_h is not None else bc_anchor.init_creep_hidden(bsz, n_slots, device)
                bc_f_map, bc_e_flat, bc_rh_flat, bc_ch_flat, bc_last_rh, bc_last_ch = _unroll_backbone(
                    bc_anchor, sp, en, em, xy, gl, ps, mcm, rm_seq, brh0, bch0, amp_bf16=amp_on
                )
                bc_keys = bc_anchor.heads.encode_keys(bc_e_flat)
                bc_hc = bc_anchor.heads.creep_fuse(torch.cat([bc_e_flat, bc_rh_flat.unsqueeze(1).expand(bt, n_slots, -1), bc_ch_flat], dim=-1))
                bc_hs = bc_anchor.heads.struct_fuse(torch.cat([ac._gather_slots(bc_e_flat, sp_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_SPAWN_SLOTS, -1)], dim=-1))
                bc_ht = bc_anchor.heads.struct_fuse(torch.cat([ac._gather_slots(bc_e_flat, tw_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_TOWER_SLOTS, -1)], dim=-1))
                bc_hl = bc_anchor.heads.struct_fuse(torch.cat([ac._gather_slots(bc_e_flat, lk_idx), bc_rh_flat.unsqueeze(1).expand(bt, MAX_LINK_SLOTS, -1)], dim=-1))
                bc_maps = bc_anchor.heads.build_head.forward_xy_maps(bc_f_map, bc_rh_flat)
                b_logits = {
                    "move_target": bc_anchor.heads.move_target_logits(bc_hc, bc_keys),
                    "work_op": bc_anchor.heads.creep_work(bc_hc),
                    "creep_ptr": bc_anchor.heads.creep_ptr(bc_hc, bc_keys, wk_a),
                    "spawn_op": bc_anchor.heads.spawn_op(bc_hs),
                    "spawn_dir": bc_anchor.heads.spawn_dir(bc_hs),
                    "spawn_ptr": bc_anchor.heads.spawn_ptr(bc_hs, bc_keys, sop_a),
                    "tower_op": bc_anchor.heads.tower_op(bc_ht),
                    "tower_ptr": bc_anchor.heads.tower_ptr(bc_ht, bc_keys, top_a),
                    "link_target": bc_anchor.heads.link_logits(bc_hl, bc_keys),
                    "build_type": bc_anchor.heads.build_head.forward_type(bc_rh_flat),
                    "build_xy": bc_maps[bt_ar, sel_ch].reshape(bt, ROOM_SIZE * ROOM_SIZE),
                    "remove_ptr": bc_anchor.heads.remove_logits(bc_rh_flat, bc_keys),
                }

    pt_a = c["mc_pt"].reshape(bt, n_slots)
    pt_m = c["mc_pt_mask"].reshape(bt, n_slots, n_slots)
    pt_v = ac.work_needs_target[wk_a] & mcm_flat & (pt_a >= 0) & pt_m.any(dim=-1)
    sp_v = c["sp_valid"].reshape(bt, MAX_SPAWN_SLOTS)
    sp_op_m = c["sp_op_mask"].reshape(bt, MAX_SPAWN_SLOTS, -1)
    is_cr = sp_v & (sop_a == SPAWN_OP_TO_IDX["createCreep"])
    sdir_a = c["sp_dir"].reshape(bt, MAX_SPAWN_SLOTS)
    spt_a = c["sp_pt"].reshape(bt, MAX_SPAWN_SLOTS)
    tpt_a = c["tw_pt"].reshape(bt, MAX_TOWER_SLOTS)
    tw_v = c["tw_valid"].reshape(bt, MAX_TOWER_SLOTS)
    lk_v = c["lk_valid"].reshape(bt, MAX_LINK_SLOTS)
    lk_a = c["lk_tgt"].reshape(bt, MAX_LINK_SLOTS)
    rm_a = c["rm_ptr"].reshape(bt)
    bxy_a = c["bxy"].reshape(bt)
    bt_m = c["btype_mask"].reshape(bt, -1)
    bxy_m = c["bxy_mask"].reshape(bt, ROOM_SIZE * ROOM_SIZE)
    mv_m = c["mc_mt_mask"].reshape(bt, n_slots, -1)
    wk_m = c["mc_wk_mask"].reshape(bt, n_slots, -1)
    sp_dir_m = c["sp_dir_mask"].reshape(bt, MAX_SPAWN_SLOTS, -1)
    sp_pt_m = c["sp_pt_mask"].reshape(bt, MAX_SPAWN_SLOTS, n_slots)
    tw_op_m = c["tw_op_mask"].reshape(bt, MAX_TOWER_SLOTS, -1)
    tw_pt_m = c["tw_pt_mask"].reshape(bt, MAX_TOWER_SLOTS, n_slots)
    lk_m = c["lk_mask"].reshape(bt, MAX_LINK_SLOTS, -1)
    rm_m = c["rm_mask"].reshape(bt, -1)
    room_v = torch.ones((bt,), dtype=torch.bool, device=device)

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
        mask: torch.Tensor,
        kl_direct: torch.Tensor | None = None,
    ) -> None:
        nonlocal pg_num, ent_num, kl_num, akl_num, clip_num, w_den, ent_den, tot_cnt, max_err
        old_lp = c[f"lp_{name}"].reshape(new_lp.shape)
        old_act = c[f"act_{name}"].reshape(active.shape)
        eff = active & old_act
        if kl_direct is not None:
            kl_t = kl_direct
        elif bc_ref is not None:
            kl_t = categorical_kl(cur_log_p, bc_ref.head_log_ps[name], mask, eff)
        elif live_bc and name in b_logits and cur_log_p is not None:
            with torch.no_grad():
                bc_lp = safe_masked_log_softmax(b_logits[name].float() / temps.temp(name), mask, dim=-1)
            kl_t = categorical_kl(cur_log_p, bc_lp, mask, eff)
        else:
            kl_t = new_lp.new_zeros(new_lp.shape)
        pg_s, ent_s, kl_s, akl_s, cl_s, cnt, adiff = _ppo_head_term(
            new_lp, old_lp, ent, kl_t, eff, adv_flat, cfg.clip_eps
        )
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

    lp, ent, act, lps = masked_cat_eval(p_logits["move_target"], mv_m, mv_a, mcm_flat, temps.temp("move_target"))
    _accum("move_target", lp, ent, act, lps, mv_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["work_op"], wk_m, wk_a, mcm_flat, temps.temp("work_op"))
    _accum("work_op", lp, ent, act, lps, wk_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["creep_ptr"], pt_m, pt_a, pt_v, temps.temp("creep_ptr"))
    _accum("creep_ptr", lp, ent, act, lps, pt_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["spawn_op"], sp_op_m, sop_a, sp_v, temps.temp("spawn_op"))
    _accum("spawn_op", lp, ent, act, lps, sp_op_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["spawn_dir"], sp_dir_m, sdir_a, is_cr & sp_dir_m.any(dim=-1), temps.temp("spawn_dir"))
    _accum("spawn_dir", lp, ent, act, lps, sp_dir_m)

    btok = c["sp_body_tok"].reshape(bt * MAX_SPAWN_SLOTS, MAX_CREEP_SIZE + 1)
    blen = c["sp_body_len"].reshape(bt * MAX_SPAWN_SLOTS)
    ben = c["spawn_energy"].reshape(bt).unsqueeze(1).expand(bt, MAX_SPAWN_SLOTS).reshape(-1)
    blp, bent, bfree, bkl = ac.eval_body_seq(
        hs.reshape(bt * MAX_SPAWN_SLOTS, -1), btok, blen, ben, is_cr.reshape(-1),
        temps.temp("body_seq"),
        bc_policy=bc_anchor if live_bc else None,
        bc_hs_flat=(bc_hs.reshape(bt * MAX_SPAWN_SLOTS, -1) if (live_bc and bc_hs is not None) else None),
        bc_ref_logps=(bc_ref.body_log_ps if bc_ref is not None else None),
    )
    _accum("body_seq", blp.reshape(bt, MAX_SPAWN_SLOTS), bent.reshape(bt, MAX_SPAWN_SLOTS), bfree.reshape(bt, MAX_SPAWN_SLOTS), None, bxy_m.new_ones((bt, MAX_SPAWN_SLOTS)), kl_direct=bkl.reshape(bt, MAX_SPAWN_SLOTS))

    lp, ent, act, lps = masked_cat_eval(p_logits["spawn_ptr"], sp_pt_m, spt_a, sp_v & ((sop_a == SPAWN_OP_TO_IDX["renewCreep"]) | (sop_a == SPAWN_OP_TO_IDX["recycleCreep"])) & (spt_a >= 0) & sp_pt_m.any(dim=-1), temps.temp("spawn_ptr"))
    _accum("spawn_ptr", lp, ent, act, lps, sp_pt_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["tower_op"], tw_op_m, top_a, tw_v, temps.temp("tower_op"))
    _accum("tower_op", lp, ent, act, lps, tw_op_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["tower_ptr"], tw_pt_m, tpt_a, tw_v & (top_a > 0) & (tpt_a >= 0) & tw_pt_m.any(dim=-1), temps.temp("tower_ptr"))
    _accum("tower_ptr", lp, ent, act, lps, tw_pt_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["link_target"], lk_m, lk_a, lk_v, temps.temp("link_target"))
    _accum("link_target", lp, ent, act, lps, lk_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["build_type"], bt_m, bt_a, room_v, temps.temp("build_type"))
    _accum("build_type", lp, ent, act, lps, bt_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["build_xy"], bxy_m, bxy_a, (bt_a > 0) & (bxy_a >= 0) & bxy_m.any(dim=-1), temps.temp("build_xy"))
    _accum("build_xy", lp, ent, act, lps, bxy_m)
    lp, ent, act, lps = masked_cat_eval(p_logits["remove_ptr"], rm_m, rm_a, room_v, temps.temp("remove_ptr"))
    _accum("remove_ptr", lp, ent, act, lps, rm_m)

    denom = w_den.clamp(min=1.0)
    pg_loss = pg_num / denom
    entropy = ent_num / ent_den.clamp(min=1e-8)
    kl_bc = kl_num / denom
    approx_kl = akl_num / tot_cnt.clamp(min=1.0)
    clip_frac = clip_num / tot_cnt.clamp(min=1.0)
    total_loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy + cfg.kl_bc_coef * kl_bc
    h_cnt = torch.stack(h_ent_cnts)
    head_ents = torch.stack(h_ent_vals) / h_cnt.clamp(min=1.0)
    return PPOLossStats(
        total_loss, pg_loss, vf_loss, entropy, kl_bc, approx_kl, clip_frac, max_err,
        head_diffs, last_rh, last_ch, bc_last_rh, bc_last_ch, head_ents=head_ents, head_ent_active=(h_cnt > 0),
    )
