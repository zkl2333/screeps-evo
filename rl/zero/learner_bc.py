"""M1 离线行为克隆（BC）无同步损失函数与截断 BPTT 训练器（支持 Apple M4 MPS bfloat16 AMP）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from zero.heads import masked_cross_entropy, safe_masked_log_softmax
from zero.model import ScreepsZeroNet
from zero.schema import CONTROLLER_STRUCTURES, ROOM_SIZE, SPAWN_OP_TO_IDX

# 固定 10 个动作头与总损失的 1D 张量槽位顺序（每步仅做 1 次 .detach().cpu() 批量读回）。
LOSS_NAMES: tuple[str, ...] = (
    "move_target",
    "work_op",
    "creep_target",
    "spawn_op",
    "spawn_dir",
    "spawn_body",
    "spawn_target",
    "tower_op",
    "tower_target",
    "link_target",
    "build_type",
    "build_xy",
    "remove_ptr",
    "total",
)

# 官方 RCL 8 建筑上限，用于静态形状 topk 槽位打包（彻底零截断、零 nonzero 同步）。
_MAX_SPAWNS = CONTROLLER_STRUCTURES["spawn"][8]  # 3
_MAX_TOWERS = CONTROLLER_STRUCTURES["tower"][8]  # 6
_MAX_LINKS = CONTROLLER_STRUCTURES["link"][8]    # 6


@dataclass
class BCLossWeights:
    """各动作头损失权重（重点强化导航与条件子头，对触发头保持温和权重防早产）。"""

    move_target: float = 2.0
    move_active_boost: float = 1.0       # 针对非 stay 移动动作（1..8）的温和加权，抑制不确定时塌缩成 stay
    work_op: float = 1.5
    work_active_boost: float = 1.0       # 针对非 noop 工作动作的温和加权
    creep_target: float = 1.5
    spawn_op: float = 3.0
    spawn_op_create_boost: float = 1.0   # 纯先验中性：不靠重加权扭曲 createCreep 相对 noop 的触发门槛
    spawn_create_balance: float = 0.0    # >0 时启用正负分支均衡（正值取 [0,1] 内正分支目标占比），防稀疏孵化触发被 noop 均值稀释
    build_pos_balance: float = 0.0       # >0 时放工地正触发分支目标占比（同上），防 0.2% 稀疏放工地被 noop 淹没
    spawn_dir: float = 1.5
    spawn_body: float = 3.0
    spawn_target: float = 1.0
    tower_op: float = 1.0
    tower_target: float = 1.0
    link_target: float = 1.0
    build_type: float = 2.5
    build_type_pos_boost: float = 3.0    # 温和加权，配合含工地窗口过采样
    build_xy: float = 3.0
    remove_ptr: float = 1.5
    remove_pos_boost: float = 4.0


@dataclass
class BCLossOutput:
    total: torch.Tensor
    loss_vec: torch.Tensor         # (len(LOSS_NAMES),) device float32，无 CPU 同步
    skip_vec: torch.Tensor         # (len(LOSS_NAMES)-1,) device int64，无 CPU 同步
    last_room_h: torch.Tensor      # (B, room_dim) detached float32，供 Stateful TBPTT 跨窗传递
    last_creep_h: torch.Tensor     # (B, N, creep_dim) detached float32，供 Stateful TBPTT 跨窗传递

    def to_dicts(self) -> tuple[dict[str, float], dict[str, int]]:
        """供单测/离线检查调用：仅触发 1 次批量读回。"""
        lv = self.loss_vec.detach().cpu().tolist()
        sv = self.skip_vec.detach().cpu().tolist()
        metrics = {name: float(lv[i]) for i, name in enumerate(LOSS_NAMES)}
        skipped = {LOSS_NAMES[i]: int(sv[i]) for i in range(len(sv)) if sv[i] > 0}
        return metrics, skipped


def _weighted_masked_ce(
    logits: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    pos_cond: torch.Tensor | None = None,
    pos_weight: float = 1.0,
    pos_balance: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """无同步掩码安全交叉熵；pos_balance>0 时对正/负分支各自求均值后按比例合成，消除负样本数量对正触发的稀释。"""
    if logits.numel() == 0:
        return logits.sum().float() * 0.0, torch.zeros((), dtype=torch.int64, device=logits.device)
    tgt = targets.to(dtype=torch.long).clamp(min=0)
    raw_valid = valid.to(dtype=torch.bool) & (targets >= 0)
    in_mask = mask.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).to(dtype=torch.bool)
    eff = raw_valid & in_mask
    eff_f = eff.to(dtype=torch.float32)

    log_p = safe_masked_log_softmax(logits, mask, dim=-1)
    per = -log_p.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    if pos_cond is not None and pos_balance > 0.0:
        pos_b = eff & pos_cond.to(dtype=torch.bool)
        neg_b = eff & ~pos_cond.to(dtype=torch.bool)
        pf = pos_b.to(dtype=per.dtype)
        nf = neg_b.to(dtype=per.dtype)
        p_cnt = pf.sum()
        n_cnt = nf.sum()
        p_nll = (per * pf).sum() / p_cnt.clamp(min=1.0)
        n_nll = (per * nf).sum() / n_cnt.clamp(min=1.0)
        alpha = min(1.0, max(0.0, float(pos_balance)))
        wp = per.new_tensor(alpha) * (p_cnt > 0).to(dtype=per.dtype)
        wn = per.new_tensor(1.0 - alpha) * (n_cnt > 0).to(dtype=per.dtype)
        w_sum = wp + wn
        denom = torch.where(w_sum > 0, w_sum, torch.ones_like(w_sum))
        loss = (wp * p_nll + wn * n_nll) / denom
        return loss, (raw_valid & ~in_mask).to(dtype=torch.int64).sum()
    if pos_cond is not None and pos_weight != 1.0:
        w = torch.where(pos_cond.to(dtype=torch.bool), per.new_tensor(pos_weight), per.new_tensor(1.0)) * eff_f
        return (per * w).sum() / w.sum().clamp(min=1.0), (raw_valid & ~in_mask).to(dtype=torch.int64).sum()
    return (per * eff_f).sum() / eff_f.sum().clamp(min=1.0), (raw_valid & ~in_mask).to(dtype=torch.int64).sum()


def _gather_slots(tensor: torch.Tensor, slot_idx: torch.Tensor) -> torch.Tensor:
    """按 (BT, K) 索引沿 dim=1 静态 gather 特征张量 (BT, N, ...)。"""
    view_shape = (*slot_idx.shape, *([1] * (tensor.ndim - 2)))
    exp_shape = (*slot_idx.shape, *tensor.shape[2:])
    return tensor.gather(dim=1, index=slot_idx.view(view_shape).expand(exp_shape))


def compute_bc_loss(
    model: ScreepsZeroNet,
    batch: dict[str, torch.Tensor],
    weights: BCLossWeights | None = None,
    use_amp: bool = False,
    init_room_h: torch.Tensor | None = None,
    init_creep_h: torch.Tensor | None = None,
    reset_mask: torch.Tensor | None = None,
    burn_in: int = 0,
) -> BCLossOutput:
    """执行一次完全无 CPU↔MPS 同步的 `(B, T)` 截断 BPTT 前向与加权掩码交叉熵计算。

    burn_in>0 时 batch 时间维前 burn_in 帧仅用于无梯度 GRU 预热（其标签与 step_valid 均不计入损失）；
    前缀中 step_valid=False 的补零帧不更新隐状态、原样透传，返回的 last_room_h/last_creep_h 为末帧 detached 隐状态。
    """
    w = weights or BCLossWeights()
    device = next(model.parameters()).device
    amp_enabled = bool(use_amp and device.type == "mps")

    spatial = batch["spatial"].to(device=device, dtype=torch.float32)
    entities = batch["entities"].to(device=device, dtype=torch.float32)
    ent_mask = batch["entity_mask"].to(device=device, dtype=torch.bool)
    ent_xy = batch["entity_xy"].to(device=device, dtype=torch.long)
    globals_v = batch["globals"].to(device=device, dtype=torch.float32)
    prev_slot = batch["prev_slot"].to(device=device, dtype=torch.long)
    my_creep_m = batch["my_creep_mask"].to(device=device, dtype=torch.bool)

    bsz, total_len, n_slots, _ = entities.shape
    burn = int(burn_in)
    if burn < 0 or burn >= total_len:
        raise ValueError(f"burn_in 必须满足 0 <= burn_in < seq_len，收到 burn_in={burn}, total_len={total_len}")
    seq_len = total_len - burn
    bt = bsz * seq_len

    def _m(key: str) -> torch.Tensor:
        return batch[key][:, burn:]

    # 1. 空间主干与实体注意力（MPS 下默认启用 bfloat16 autocast，大幅提速卷积与矩阵乘）。
    bt_full = bsz * total_len
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        f_map_flat, e_out_flat, room_in_flat = model.encode_backbone(
            spatial.reshape(bt_full, *spatial.shape[2:]),
            entities.reshape(bt_full, n_slots, -1),
            ent_mask.reshape(bt_full, n_slots),
            ent_xy.reshape(bt_full, n_slots, 2),
            globals_v.reshape(bt_full, -1),
        )
    e_out_seq = e_out_flat.float().reshape(bsz, total_len, n_slots, -1)
    room_in_seq = room_in_flat.float().reshape(bsz, total_len, -1)

    # 2. 双层 GRU 按时间步展开：burn_in 前缀仅在 no_grad 下预热隐状态，主窗段正常反传 BPTT。
    room_h = model.init_room_hidden(bsz, device) if init_room_h is None else init_room_h.to(device=device, dtype=torch.float32)
    creep_h = model.init_creep_hidden(bsz, n_slots, device) if init_creep_h is None else init_creep_h.to(device=device, dtype=torch.float32)
    if reset_mask is not None:
        rm_b = reset_mask.to(device=device, dtype=torch.bool)
        keep_f = (~rm_b).to(dtype=torch.float32)
        room_h = room_h * keep_f.unsqueeze(-1)
        creep_h = creep_h * keep_f.view(bsz, 1, 1)
        ps0 = torch.where(rm_b.unsqueeze(1), prev_slot.new_full((bsz, n_slots), -1), prev_slot[:, 0])
    else:
        ps0 = prev_slot[:, 0]
    room_h_list: list[torch.Tensor] = []
    creep_h_list: list[torch.Tensor] = []
    step_v_all = batch["step_valid"].to(device=device, dtype=torch.bool)
    for t in range(total_len):
        ps_t = ps0 if t == 0 else prev_slot[:, t]
        if t < burn:
            with torch.no_grad():
                next_room_h, next_creep_h = model.step_recurrence(
                    e_out_seq[:, t], room_in_seq[:, t], room_h, creep_h, ps_t, my_creep_m[:, t]
                )
            keep_t = step_v_all[:, t]
            room_h = torch.where(keep_t.unsqueeze(-1), next_room_h, room_h)
            creep_h = torch.where(keep_t.view(bsz, 1, 1), next_creep_h, creep_h)
        else:
            room_h, creep_h = model.step_recurrence(
                e_out_seq[:, t], room_in_seq[:, t], room_h, creep_h, ps_t, my_creep_m[:, t]
            )
            room_h_list.append(room_h)
            creep_h_list.append(creep_h)
    last_room_h = room_h.detach()
    last_creep_h = creep_h.detach()

    room_h_flat = torch.stack(room_h_list, dim=1).reshape(bt, -1)
    creep_h_flat = torch.stack(creep_h_list, dim=1).reshape(bt, n_slots, -1)
    e_flat_f = e_out_seq[:, burn:].reshape(bt, n_slots, -1)
    f_map_main = f_map_flat.reshape(bsz, total_len, *f_map_flat.shape[1:])[:, burn:].reshape(bt, *f_map_flat.shape[1:])
    step_v_flat = _m("step_valid").to(device=device, dtype=torch.bool).reshape(bt)
    step_ent_v = step_v_flat.unsqueeze(1).expand(bt, n_slots)
    keys_flat = model.heads.encode_keys(e_flat_f)

    # --- 1. creep 分支（全槽位密集计算，零 nonzero 同步） ---
    mc_mt_tgt = _m("mc_mt_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots)
    mc_wk_tgt = _m("mc_wk_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots)
    mc_pt_tgt = _m("mc_pt_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots)
    mc_base_v = step_ent_v & _m("my_creep_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots)
    mc_mt_v = mc_base_v & (mc_mt_tgt >= 0)
    mc_wk_v = mc_base_v & (mc_wk_tgt >= 0)
    mc_pt_v = mc_base_v & (mc_pt_tgt >= 0) & (mc_wk_tgt >= 0)

    room_exp = room_h_flat.unsqueeze(1).expand(bt, n_slots, -1)
    hc_all = model.heads.creep_fuse(torch.cat([e_flat_f, room_exp, creep_h_flat], dim=-1))
    mt_m = _m("mc_mt_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, -1)
    wk_m = _m("mc_wk_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, -1)
    l_mv, sk_mv = _weighted_masked_ce(
        model.heads.move_target_logits(hc_all, keys_flat), mt_m, mc_mt_tgt, valid=mc_mt_v,
        pos_cond=(mc_mt_tgt > 0), pos_weight=w.move_active_boost,
    )
    l_wk, sk_wk = _weighted_masked_ce(
        model.heads.creep_work(hc_all), wk_m, mc_wk_tgt, valid=mc_wk_v,
        pos_cond=(mc_wk_tgt > 0), pos_weight=w.work_active_boost,
    )

    # 实体指针头：静态形状 (BT, N, N)，零同步。
    pt_logits = model.heads.creep_ptr(hc_all, keys_flat, mc_wk_tgt.clamp(min=0))
    pt_m = _m("mc_pt_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, n_slots)
    l_cp, sk_cp = masked_cross_entropy(pt_logits, pt_m, mc_pt_tgt, valid=mc_pt_v)

    # --- 2. 母巢分支（按官方 RCL 8 上限 K=3 静态打包，零同步、零截断） ---
    ms_mask = step_ent_v & _m("ms_slot_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots)
    k_sp = min(_MAX_SPAWNS, n_slots)
    sp_v, sp_idx = torch.topk(ms_mask.to(dtype=torch.int8), k=k_sp, dim=1)
    sp_v_b = sp_v > 0
    hs = model.heads.struct_fuse(torch.cat([_gather_slots(e_flat_f, sp_idx), room_h_flat.unsqueeze(1).expand(bt, k_sp, -1)], dim=-1))

    sop_t = _gather_slots(_m("ms_op_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots), sp_idx)
    sop_m = _gather_slots(_m("ms_op_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, -1), sp_idx)
    l_sop, sk_sop = _weighted_masked_ce(
        model.heads.spawn_op(hs), sop_m, sop_t, sp_v_b & (sop_t >= 0),
        pos_cond=(sop_t == SPAWN_OP_TO_IDX["createCreep"]), pos_weight=w.spawn_op_create_boost,
        pos_balance=w.spawn_create_balance,
    )

    sdir_t = _gather_slots(_m("ms_dir_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots), sp_idx)
    sdir_m = _gather_slots(_m("ms_dir_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, -1), sp_idx)
    l_sd, sk_sd = masked_cross_entropy(model.heads.spawn_dir(hs), sdir_m, sdir_t, valid=sp_v_b & (sdir_t >= 0))

    has_b = sp_v_b & _gather_slots(_m("ms_has_body").to(device=device, dtype=torch.bool).reshape(bt, n_slots), sp_idx)
    btok = _gather_slots(_m("ms_body_tok").to(device=device, dtype=torch.long).reshape(bt, n_slots, -1), sp_idx)
    blen = _gather_slots(_m("ms_body_len").to(device=device, dtype=torch.long).reshape(bt, n_slots), sp_idx)
    ben = _gather_slots(_m("ms_body_en").to(device=device, dtype=torch.long).reshape(bt, n_slots), sp_idx)
    l_body, sk_body = model.heads.body_decoder.forward_teacher(
        hs.reshape(bt * k_sp, -1),
        btok.reshape(bt * k_sp, -1),
        blen.reshape(bt * k_sp),
        ben.reshape(bt * k_sp),
        valid_rows=has_b.reshape(bt * k_sp),
    )

    spt_t = _gather_slots(_m("ms_pt_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots), sp_idx)
    spt_m = _gather_slots(_m("ms_pt_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, n_slots), sp_idx)
    spt_logits = model.heads.spawn_ptr(hs, keys_flat, sop_t.clamp(min=0))
    l_sp_pt, sk_sp_pt = masked_cross_entropy(spt_logits, spt_m, spt_t, valid=sp_v_b & (spt_t >= 0) & (sop_t >= 0))

    # --- 3. 塔分支（静态 K=6） ---
    mt_mask = step_ent_v & _m("mt_slot_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots)
    k_tw = min(_MAX_TOWERS, n_slots)
    tw_v, tw_idx = torch.topk(mt_mask.to(dtype=torch.int8), k=k_tw, dim=1)
    tw_v_b = tw_v > 0
    ht = model.heads.struct_fuse(torch.cat([_gather_slots(e_flat_f, tw_idx), room_h_flat.unsqueeze(1).expand(bt, k_tw, -1)], dim=-1))
    top_t = _gather_slots(_m("mt_op_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots), tw_idx)
    top_m = _gather_slots(_m("mt_op_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, -1), tw_idx)
    l_top, sk_top = masked_cross_entropy(model.heads.tower_op(ht), top_m, top_t, valid=tw_v_b & (top_t >= 0))

    tpt_t = _gather_slots(_m("mt_pt_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots), tw_idx)
    tpt_m = _gather_slots(_m("mt_pt_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, n_slots), tw_idx)
    tpt_logits = model.heads.tower_ptr(ht, keys_flat, top_t.clamp(min=0))
    l_tw_pt, sk_tw_pt = masked_cross_entropy(tpt_logits, tpt_m, tpt_t, valid=tw_v_b & (tpt_t >= 0) & (top_t >= 0))

    # --- 4. Link 分支（静态 K=6） ---
    ml_mask = step_ent_v & _m("ml_slot_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots)
    k_lk = min(_MAX_LINKS, n_slots)
    lk_v, lk_idx = torch.topk(ml_mask.to(dtype=torch.int8), k=k_lk, dim=1)
    lk_v_b = lk_v > 0
    hl = model.heads.struct_fuse(torch.cat([_gather_slots(e_flat_f, lk_idx), room_h_flat.unsqueeze(1).expand(bt, k_lk, -1)], dim=-1))
    lt_t = _gather_slots(_m("ml_tgt").to(device=device, dtype=torch.long).reshape(bt, n_slots), lk_idx)
    lt_m = _gather_slots(_m("ml_mask").to(device=device, dtype=torch.bool).reshape(bt, n_slots, -1), lk_idx)
    l_lk, sk_lk = masked_cross_entropy(model.heads.link_logits(hl, keys_flat), lt_m, lt_t, valid=lk_v_b & (lt_t >= 0))

    # --- 5. 房间放工地 + 拆撤（全密集零同步，build_xy 在 bf16 autocast 下极速卷积） ---
    bt_tgt = _m("btype_tgt").to(device=device, dtype=torch.long).reshape(bt)
    bt_mask = _m("btype_mask").to(device=device, dtype=torch.bool).reshape(bt, -1)
    l_bt, sk_bt = _weighted_masked_ce(
        model.heads.build_head.forward_type(room_h_flat), bt_mask, bt_tgt, step_v_flat,
        pos_cond=(bt_tgt > 0), pos_weight=w.build_type_pos_boost,
        pos_balance=w.build_pos_balance,
    )

    bxy_idx = _m("bxy_idx").to(device=device, dtype=torch.long).reshape(bt)
    bxy_v = step_v_flat & (bt_tgt > 0) & (bxy_idx >= 0)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        xy_maps = model.heads.build_head.forward_xy_maps(f_map_main, room_h_flat)  # (BT, 16, 50, 50)
    sel_ch = (bt_tgt - 1).clamp(min=0, max=xy_maps.shape[1] - 1)
    bt_arange = torch.arange(bt, device=device)
    sel_logits = xy_maps[bt_arange, sel_ch].reshape(bt, ROOM_SIZE * ROOM_SIZE)
    sel_mask = _m("bxy_mask").to(device=device, dtype=torch.bool).reshape(bt, ROOM_SIZE * ROOM_SIZE)
    l_xy, sk_xy = masked_cross_entropy(sel_logits, sel_mask, bxy_idx, valid=bxy_v)

    rm_tgt = _m("rm_tgt").to(device=device, dtype=torch.long).reshape(bt)
    rm_mask = _m("rm_mask").to(device=device, dtype=torch.bool).reshape(bt, -1)
    l_rm, sk_rm = _weighted_masked_ce(
        model.heads.remove_logits(room_h_flat, keys_flat), rm_mask, rm_tgt, step_v_flat,
        pos_cond=(rm_tgt > 0), pos_weight=w.remove_pos_boost,
    )

    total = (
        w.move_target * l_mv
        + w.work_op * l_wk
        + w.creep_target * l_cp
        + w.spawn_op * l_sop
        + w.spawn_dir * l_sd
        + w.spawn_body * l_body
        + w.spawn_target * l_sp_pt
        + w.tower_op * l_top
        + w.tower_target * l_tw_pt
        + w.link_target * l_lk
        + w.build_type * l_bt
        + w.build_xy * l_xy
        + w.remove_ptr * l_rm
    )
    loss_vec = torch.stack([l_mv, l_wk, l_cp, l_sop, l_sd, l_body, l_sp_pt, l_top, l_tw_pt, l_lk, l_bt, l_xy, l_rm, total])
    skip_vec = torch.stack([sk_mv, sk_wk, sk_cp, sk_sop, sk_sd, sk_body, sk_sp_pt, sk_top, sk_tw_pt, sk_lk, sk_bt, sk_xy, sk_rm])
    return BCLossOutput(total=total, loss_vec=loss_vec, skip_vec=skip_vec, last_room_h=last_room_h, last_creep_h=last_creep_h)


def export_fp16_checkpoint(model: ScreepsZeroNet, out_path: str, meta: dict[str, Any] | None = None) -> int:
    """将模型权重导出为精简 fp16 state_dict（供 M2 PPO 热启动与入库复验），返回字节大小。"""
    fp16_state = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict_fp16": fp16_state, "meta": meta or {}}, p)
    return int(p.stat().st_size)


def load_model_from_checkpoint(path: str, device: torch.device) -> tuple[ScreepsZeroNet, dict[str, Any]]:
    """兼容读取 fp16 精简权重与完整 float32 训练检查点。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    raw_sd = ckpt.get("state_dict_fp16") or ckpt.get("state_dict") or ckpt
    sd = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in raw_sd.items()}
    model = ScreepsZeroNet()
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model, meta


def save_training_checkpoint(model: nn.Module, path: str, meta: dict[str, Any] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, p)
