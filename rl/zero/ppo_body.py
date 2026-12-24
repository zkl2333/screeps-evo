"""PPO 复合动作辅助模块：分头温度、掩码分布统计、KL 散度与自回归 body_seq 批处理。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from zero.heads import safe_masked_log_softmax
from zero.model import ScreepsZeroNet
from zero.schema import (
    BODY_SEQ_VOCAB_SIZE,
    BODY_STOP_TOKEN,
    MAX_CREEP_SIZE,
    NUM_BODY_PARTS,
    WORK_OP_RANGE,
    WORK_OPS,
)

# 13 个 PPO 复合动作子头名称（固定顺序）。
PPO_HEAD_NAMES: tuple[str, ...] = (
    "move_target",
    "work_op",
    "creep_ptr",
    "spawn_op",
    "spawn_dir",
    "body_seq",
    "spawn_ptr",
    "tower_op",
    "tower_ptr",
    "link_target",
    "build_type",
    "build_xy",
    "remove_ptr",
)

WORK_NEEDS_TARGET_LIST: list[bool] = [op in WORK_OP_RANGE for op in WORK_OPS]


@dataclass(frozen=True)
class HeadTemps:
    """分头采样温度（Rollout 与 TBPTT 重算共用同一真源，确保 ratio == 1.0）。"""

    move: float = 0.8
    work: float = 0.8
    creep_ptr: float = 0.8
    spawn_op: float = 0.6
    spawn_dir: float = 0.5
    body: float = 0.25
    spawn_ptr: float = 0.5
    tower: float = 0.6
    link: float = 0.6
    build_type: float = 0.7
    build_xy: float = 0.6
    remove: float = 0.6

    def temp(self, name: str) -> float:
        t_map = {
            "move_target": self.move,
            "work_op": self.work,
            "creep_ptr": self.creep_ptr,
            "spawn_op": self.spawn_op,
            "spawn_dir": self.spawn_dir,
            "body_seq": self.body,
            "spawn_ptr": self.spawn_ptr,
            "tower_op": self.tower,
            "tower_ptr": self.tower,
            "link_target": self.link,
            "build_type": self.build_type,
            "build_xy": self.build_xy,
            "remove_ptr": self.remove,
        }
        return max(1e-3, float(t_map[name]))


def masked_cat_eval_from_logp(
    log_p: torch.Tensor,
    mask: torch.Tensor,
    action: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """由已算好的 fp32 log_p 计算 (logp, 归一化熵, active, log_p)，避免重复 softmax。"""
    mask_b = mask.to(dtype=torch.bool)
    k_valid = mask_b.sum(dim=-1)
    active = valid.to(dtype=torch.bool) & (k_valid > 1)
    act_c = action.to(dtype=torch.long).clamp(min=0, max=log_p.shape[-1] - 1)
    logp = log_p.gather(dim=-1, index=act_c.unsqueeze(-1)).squeeze(-1) * active.to(dtype=torch.float32)
    probs = log_p.exp() * mask_b.to(dtype=torch.float32)
    safe_lp = log_p.masked_fill(~mask_b, 0.0)
    norm = torch.log(k_valid.to(dtype=torch.float32).clamp(min=2.0))
    ent = (-(probs * safe_lp).sum(dim=-1) / norm).clamp(0.0, 1.0) * active.to(dtype=torch.float32)
    return logp, ent, active, log_p


def masked_cat_eval(
    logits: torch.Tensor,
    mask: torch.Tensor,
    action: torch.Tensor,
    valid: torch.Tensor,
    temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """在 float32 掩码分布下计算 (logp, 归一化熵 H/ln(K_valid), active_mask, log_probs)。候选数 <= 1 时严格置零。"""
    t_eff = max(1e-3, float(temp))
    mask_b = mask.to(dtype=torch.bool)
    log_p = safe_masked_log_softmax(logits.float() / t_eff, mask_b, dim=-1)
    return masked_cat_eval_from_logp(log_p, mask_b, action, valid)


def sample_cat_from_logp(log_p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """由已算好的 log_p 向量化掩码采样（与 sample_masked_cat 的概率及 RNG 行为完全一致）。"""
    n_cls = log_p.shape[-1]
    mask_flat = mask.reshape(-1, n_cls).to(dtype=torch.bool)
    probs = (log_p.reshape(-1, n_cls).exp() * mask_flat.to(dtype=torch.float32)).clamp(min=0.0)
    has_any = mask_flat.any(dim=-1)
    fallback = torch.zeros_like(probs)
    fallback[:, 0] = 1.0
    probs = torch.where(has_any.unsqueeze(-1), probs, fallback)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    choice = torch.multinomial(probs, num_samples=1).squeeze(-1)
    in_mask = mask_flat.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
    first_valid = mask_flat.to(dtype=torch.int8).argmax(dim=-1)
    choice = torch.where(in_mask | (~has_any), choice, first_valid)
    return choice.reshape(mask.shape[:-1])


def sample_masked_cat(logits: torch.Tensor, mask: torch.Tensor, temp: float) -> torch.Tensor:
    """向量化掩码采样（float32 稳定概率，返回 shape=logits.shape[:-1] long）。"""
    orig_shape = logits.shape[:-1]
    n_cls = logits.shape[-1]
    t_eff = max(1e-3, float(temp))
    mask_flat = mask.reshape(-1, n_cls).to(dtype=torch.bool)
    log_p = safe_masked_log_softmax(logits.float().reshape(-1, n_cls) / t_eff, mask_flat, dim=-1)
    return sample_cat_from_logp(log_p, mask_flat).reshape(orig_shape)


def categorical_kl(
    cur_log_p: torch.Tensor,
    ref_log_p: torch.Tensor,
    mask: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    """逐行计算合法掩码内的精确 KL(cur || ref)，非活跃槽位严格置零。"""
    mask_b = mask.to(dtype=torch.bool)
    probs = cur_log_p.exp() * mask_b.to(dtype=torch.float32)
    diff = (cur_log_p - ref_log_p).masked_fill(~mask_b, 0.0)
    return (probs * diff).sum(dim=-1) * active.to(dtype=torch.float32)


def _body_step_mask(step: int, rem: torch.Tensor, part_costs: torch.Tensor) -> torch.Tensor:
    if step >= MAX_CREEP_SIZE:
        mask = torch.zeros((rem.shape[0], BODY_SEQ_VOCAB_SIZE), dtype=torch.bool, device=rem.device)
        mask[:, BODY_STOP_TOKEN] = True
        return mask
    part_m = rem.unsqueeze(-1) >= part_costs[1:1 + NUM_BODY_PARTS].view(1, -1)
    stop = (~part_m.any(dim=-1)) | (step > 0)
    return torch.cat([stop.unsqueeze(-1), part_m], dim=-1)


def eval_body_seq(
    policy: ScreepsZeroNet,
    hs_flat: torch.Tensor,
    body_tok: torch.Tensor,
    body_len: torch.Tensor,
    energy_avail: torch.Tensor,
    valid_rows: torch.Tensor,
    part_costs: torch.Tensor,
    temp: float,
    bc_policy: ScreepsZeroNet | None = None,
    bc_hs_flat: torch.Tensor | None = None,
    bc_ref_logps: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Teacher-forced 自回归 body_seq（强制 float32），返回 (mean_logp, mean_ent, has_free, mean_kl)。"""
    m = hs_flat.shape[0]
    device = hs_flat.device
    dec = policy.heads.body_decoder
    bdec = bc_policy.heads.body_decoder if (bc_policy is not None and bc_ref_logps is None) else None
    t_eff = max(1e-3, float(temp))
    costs = part_costs.to(device=device)

    with torch.autocast(device_type=device.type, enabled=False):
        h = dec.init_proj(hs_flat.float())
        bh = None
        if bdec is not None and bc_hs_flat is not None:
            with torch.no_grad():
                bh = bdec.init_proj(bc_hs_flat.float())

        prev_tok = torch.full((m,), dec.bos_token, dtype=torch.long, device=device)
        rem = energy_avail.to(dtype=torch.long, device=device).clamp(min=0)
        row_valid = valid_rows.to(dtype=torch.bool)
        blen = body_len.to(dtype=torch.long, device=device)

        sum_lp = hs_flat.new_zeros((m,), dtype=torch.float32)
        sum_ent = hs_flat.new_zeros((m,), dtype=torch.float32)
        sum_kl = hs_flat.new_zeros((m,), dtype=torch.float32)
        cnt_free = hs_flat.new_zeros((m,), dtype=torch.float32)

        max_steps = min(MAX_CREEP_SIZE + 1, int(body_tok.shape[1]))
        n_steps = min(max_steps, int(torch.where(row_valid, blen, torch.zeros_like(blen)).max().item()))
        if bc_ref_logps is not None:
            n_steps = min(n_steps, len(bc_ref_logps))

        for step in range(n_steps):
            x = dec._step_features(prev_tok, step, rem).float()
            h = dec.cell(x, h)
            logits = dec.out_proj(h)
            mask = _body_step_mask(step, rem, costs)
            active_step = row_valid & (step < blen)
            tgt = body_tok[:, step].to(dtype=torch.long).clamp(min=0, max=BODY_SEQ_VOCAB_SIZE - 1)
            lp, ent, free_m, cur_log_p = masked_cat_eval(logits, mask, tgt, active_step, t_eff)

            if bc_ref_logps is not None:
                sum_kl = sum_kl + categorical_kl(cur_log_p, bc_ref_logps[step], mask, free_m)
            elif bdec is not None and bh is not None:
                with torch.no_grad():
                    bx = bdec._step_features(prev_tok, step, rem).float()
                    bh = bdec.cell(bx, bh)
                    blogits = bdec.out_proj(bh)
                    bc_log_p = safe_masked_log_softmax(blogits.float() / t_eff, mask, dim=-1)
                sum_kl = sum_kl + categorical_kl(cur_log_p, bc_log_p, mask, free_m)

            sum_lp = sum_lp + lp
            sum_ent = sum_ent + ent
            cnt_free = cnt_free + free_m.to(dtype=torch.float32)
            prev_tok = tgt
            rem = torch.where(active_step, (rem - costs[prev_tok]).clamp(min=0), rem)

    has_free = cnt_free > 0
    denom = cnt_free.clamp(min=1.0)
    return sum_lp / denom, sum_ent / denom, has_free, sum_kl / denom


@torch.no_grad()
def body_bc_log_probs(
    policy: ScreepsZeroNet,
    hs_flat: torch.Tensor,
    body_tok: torch.Tensor,
    body_len: torch.Tensor,
    energy_avail: torch.Tensor,
    valid_rows: torch.Tensor,
    part_costs: torch.Tensor,
    temp: float,
) -> list[torch.Tensor]:
    """在 no_grad 下预计算参考策略 teacher-forced 每步 log_p（与 eval_body_seq 的 bc 分支严格一致）。"""
    m = hs_flat.shape[0]
    device = hs_flat.device
    dec = policy.heads.body_decoder
    t_eff = max(1e-3, float(temp))
    costs = part_costs.to(device=device)
    with torch.autocast(device_type=device.type, enabled=False):
        h = dec.init_proj(hs_flat.float())
        prev_tok = torch.full((m,), dec.bos_token, dtype=torch.long, device=device)
        rem = energy_avail.to(dtype=torch.long, device=device).clamp(min=0)
        row_valid = valid_rows.to(dtype=torch.bool)
        blen = body_len.to(dtype=torch.long, device=device)
        max_steps = min(MAX_CREEP_SIZE + 1, int(body_tok.shape[1]))
        n_steps = min(max_steps, int(torch.where(row_valid, blen, torch.zeros_like(blen)).max().item()))
        out: list[torch.Tensor] = []
        for step in range(n_steps):
            x = dec._step_features(prev_tok, step, rem).float()
            h = dec.cell(x, h)
            logits = dec.out_proj(h)
            mask = _body_step_mask(step, rem, costs)
            tgt = body_tok[:, step].to(dtype=torch.long).clamp(min=0, max=BODY_SEQ_VOCAB_SIZE - 1)
            out.append(safe_masked_log_softmax(logits.float() / t_eff, mask, dim=-1))
            active_step = row_valid & (step < blen)
            prev_tok = tgt
            rem = torch.where(active_step, (rem - costs[prev_tok]).clamp(min=0), rem)
        return out


@torch.no_grad()
def sample_body_batch(
    policy: ScreepsZeroNet,
    hs_flat: torch.Tensor,
    energy_avail: torch.Tensor,
    create_rows: torch.Tensor,
    part_costs: torch.Tensor,
    temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """批量自回归采样 body_seq（float32），返回 (tokens[M,51], lens[M], mean_logp[M], has_free[M])。"""
    m = hs_flat.shape[0]
    device = hs_flat.device
    dec = policy.heads.body_decoder
    costs = part_costs.to(device=device)
    t_eff = max(1e-3, float(temp))

    tokens = torch.zeros((m, MAX_CREEP_SIZE + 1), dtype=torch.long, device=device)
    lens = torch.zeros((m,), dtype=torch.long, device=device)
    sum_lp = torch.zeros((m,), dtype=torch.float32, device=device)
    cnt_free = torch.zeros((m,), dtype=torch.float32, device=device)

    if not bool(create_rows.any()):
        return tokens, lens, sum_lp, cnt_free > 0

    h = dec.init_proj(hs_flat.float())
    prev_tok = torch.full((m,), dec.bos_token, dtype=torch.long, device=device)
    rem = energy_avail.to(dtype=torch.long, device=device).clamp(min=0)
    alive = create_rows.to(dtype=torch.bool).clone()

    for step in range(MAX_CREEP_SIZE + 1):
        if not bool(alive.any()):
            break
        with torch.autocast(device_type=device.type, enabled=False):
            x = dec._step_features(prev_tok, step, rem).float()
            h = dec.cell(x, h)
            logits = dec.out_proj(h)
        mask = _body_step_mask(step, rem, costs)
        log_p = safe_masked_log_softmax(logits.float() / t_eff, mask, dim=-1)
        tok = sample_cat_from_logp(log_p, mask)
        lp, _, free_m, _ = masked_cat_eval_from_logp(log_p, mask, tok, alive)

        tokens[:, step] = torch.where(alive, tok, torch.zeros_like(tok))
        lens = lens + alive.to(dtype=torch.long)
        sum_lp = sum_lp + lp
        cnt_free = cnt_free + free_m.to(dtype=torch.float32)

        prev_tok = tok
        rem = torch.where(alive, (rem - costs[tok]).clamp(min=0), rem)
        alive = alive & (tok != BODY_STOP_TOKEN)

    has_free = cnt_free > 0
    return tokens, lens, sum_lp / cnt_free.clamp(min=1.0), has_free
