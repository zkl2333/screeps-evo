"""复合动作输出头与掩码安全采样工具（严格对齐 zero/schema.py）。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zero.mask import compute_body_step_mask
from zero.schema import (
    BODY_PARTS,
    BODY_SEQ_VOCAB_SIZE,
    BODY_STOP_TOKEN,
    BODYPART_COST,
    MAX_CREEP_SIZE,
    NUM_BUILD_TYPES,
    NUM_SPAWN_DIRS,
    NUM_SPAWN_OPS,
    NUM_STRUCTURES,
    NUM_TOWER_OPS,
    NUM_WORK_OPS,
    WORK_OP_RANGE,
    WORK_OPS,
)

# 掩码屏蔽值：使用有限大负数替代 -inf，避免极端全掩码行产生 NaN 梯度。
MASK_LOGIT_FLOOR: float = -1e9


def safe_masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """在 float32 精度与布尔合法掩码下计算数值稳定的 log_softmax（全 False 行无同步放行索引 0，防 bf16/NaN）。"""
    logits_f = logits.float()
    mask_bool = mask.to(dtype=torch.bool)
    has_any = mask_bool.any(dim=dim, keepdim=True)
    safe = mask_bool.clone()
    idx_zero = [slice(None)] * safe.ndim
    idx_zero[dim] = 0
    safe[tuple(idx_zero)] = safe[tuple(idx_zero)] | (~has_any.squeeze(dim))
    masked = logits_f.masked_fill(~safe, MASK_LOGIT_FLOOR)
    return F.log_softmax(masked, dim=dim)


def masked_cross_entropy(
    logits: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """无同步掩码安全交叉熵：返回 (0D float32 loss, 0D int64 skipped)，全空分支损失严格为 0。"""
    if logits.numel() == 0:
        return logits.sum().float() * 0.0, torch.zeros((), dtype=torch.int64, device=logits.device)
    tgt = targets.to(dtype=torch.long).clamp(min=0)
    base_v = valid.to(dtype=torch.bool) if valid is not None else torch.ones_like(tgt, dtype=torch.bool)
    raw_valid = base_v & (targets >= 0)
    in_mask = mask.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).to(dtype=torch.bool)
    eff = raw_valid & in_mask
    eff_f = eff.to(dtype=torch.float32)
    log_p = safe_masked_log_softmax(logits, mask, dim=-1)
    nll = -log_p.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    loss = (nll * eff_f).sum() / eff_f.sum().clamp(min=1.0)
    skipped = (raw_valid & ~in_mask).to(dtype=torch.int64).sum()
    return loss, skipped


def sample_from_logits(
    logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 0.0,
) -> int:
    """从单条 1D logit 与布尔合法掩码中执行贪心（temperature<=0）或低温采样。"""
    mask_bool = mask.to(dtype=torch.bool)
    if not bool(mask_bool.any()):
        return 0
    if temperature <= 0.0:
        masked = logits.masked_fill(~mask_bool, MASK_LOGIT_FLOOR)
        return int(torch.argmax(masked, dim=-1).item())
    scaled = logits / max(1e-4, float(temperature))
    log_p = safe_masked_log_softmax(scaled, mask_bool, dim=-1)
    probs = torch.exp(log_p)
    # 防止极端数值下probs未归一化或含零和。
    probs = probs.clamp(min=0.0)
    probs = probs * mask_bool.to(dtype=probs.dtype)
    total = float(probs.sum().item())
    if not math.isfinite(total) or total <= 0.0:
        masked = logits.masked_fill(~mask_bool, MASK_LOGIT_FLOOR)
        return int(torch.argmax(masked, dim=-1).item())
    probs = probs / total
    choice = int(torch.multinomial(probs, num_samples=1).item())
    if not bool(mask_bool[choice].item()):
        valid_indices = torch.nonzero(mask_bool, as_tuple=False).squeeze(-1)
        return int(valid_indices[0].item())
    return choice


def work_op_needs_target(op_idx: int) -> bool:
    """判断工作动作下标是否需要目标实体指针。"""
    return 0 <= op_idx < len(WORK_OPS) and WORK_OPS[op_idx] in WORK_OP_RANGE


class ConditionalPointerHead(nn.Module):
    """条件实体指针头：根据动作类型嵌入与主体隐藏态对 N 个实体打分。"""

    def __init__(self, query_in_dim: int, key_dim: int, num_ops: int = 0, op_emb_dim: int = 16, proj_dim: int = 64) -> None:
        super().__init__()
        self.proj_dim = proj_dim
        self.num_ops = num_ops
        self.op_emb = nn.Embedding(num_ops, op_emb_dim) if num_ops > 0 else None
        q_total = query_in_dim + (op_emb_dim if num_ops > 0 else 0)
        self.q_proj = nn.Linear(q_total, proj_dim)
        self.scale = 1.0 / math.sqrt(proj_dim)
        # 确保 key 投影与外部共享时可直接使用（外部传入已投影 keys）。
        self.key_dim = key_dim

    def forward(self, query_feat: torch.Tensor, keys: torch.Tensor, op_idx: torch.Tensor | None = None) -> torch.Tensor:
        """
        query_feat: (..., query_in_dim)
        keys: (..., N, proj_dim)  或与 query_feat 对齐的批量维
        op_idx: (...) long，当 num_ops > 0 时必传
        返回: (..., N) logit
        """
        if self.op_emb is not None:
            assert op_idx is not None
            emb = self.op_emb(op_idx.clamp(min=0, max=self.num_ops - 1))
            q_in = torch.cat([query_feat, emb], dim=-1)
        else:
            q_in = query_feat
        q = self.q_proj(q_in)
        if q.ndim == keys.ndim - 1:
            return torch.einsum("...d,...nd->...n", q, keys) * self.scale
        return torch.einsum("...md,...nd->...mn", q, keys) * self.scale


class BodySeqDecoder(nn.Module):
    """母巢自回归自由拼装身体部位解码器（最多 50 步，词表为 STOP + 8 种官方部位）。"""

    def __init__(self, hidden_in_dim: int, dec_dim: int = 64, emb_dim: int = 32) -> None:
        super().__init__()
        self.dec_dim = dec_dim
        self.init_proj = nn.Sequential(nn.Linear(hidden_in_dim, dec_dim), nn.Tanh())
        # 额外保留 BOS 起始 token（索引 9）用于第 0 步输入。
        self.bos_token = BODY_SEQ_VOCAB_SIZE
        self.tok_emb = nn.Embedding(BODY_SEQ_VOCAB_SIZE + 1, emb_dim)
        self.cell = nn.GRUCell(emb_dim + 3, dec_dim)
        self.out_proj = nn.Linear(dec_dim, BODY_SEQ_VOCAB_SIZE)

    def _step_features(self, prev_tok: torch.Tensor, step_idx: int, rem_energy: torch.Tensor) -> torch.Tensor:
        emb = self.tok_emb(prev_tok)
        step_norm = torch.full((prev_tok.shape[0], 1), float(step_idx) / float(MAX_CREEP_SIZE), device=prev_tok.device, dtype=emb.dtype)
        rem_f = rem_energy.to(dtype=emb.dtype).clamp(min=0.0).unsqueeze(-1)
        rem_lin = (rem_f / 3000.0).clamp(max=2.0)
        rem_log = torch.log1p(rem_f) / 10.0
        return torch.cat([emb, step_norm, rem_lin, rem_log], dim=-1)

    def forward_teacher(
        self,
        spawn_feat: torch.Tensor,
        target_tokens: torch.Tensor,
        target_lens: torch.Tensor,
        energy_available: torch.Tensor,
        valid_rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        无同步教师强制展开（固定 float32 精度防 bf16 跨步误差），返回 (0D loss, 0D skipped)。
        target_tokens: (M, 51) long（含末尾 STOP=0，超出部分忽略）
        target_lens: (M,) long（有效决策步数，包含 STOP，范围 2..51）
        energy_available: (M,) long/float（孵化当帧可用能量）
        valid_rows: (M,) bool（可选，标记哪些样本为有效 createCreep）
        """
        m = spawn_feat.shape[0]
        device = spawn_feat.device
        zero_i = torch.zeros((), dtype=torch.int64, device=device)
        if m == 0:
            return spawn_feat.sum().float() * 0.0, zero_i
        row_valid = valid_rows.to(dtype=torch.bool) if valid_rows is not None else torch.ones((m,), dtype=torch.bool, device=device)
        max_steps = min(MAX_CREEP_SIZE + 1, int(target_tokens.shape[1]))
        part_costs = torch.tensor(
            [0] + [BODYPART_COST[p] for p in BODY_PARTS],
            dtype=torch.long,
            device=device,
        )

        # 全程强制 float32 执行自回归解码器，避免 bf16 跨步累积漂移。
        with torch.autocast(device_type=device.type, enabled=False):
            h = self.init_proj(spawn_feat.float())
            prev_tok = torch.full((m,), self.bos_token, dtype=torch.long, device=device)
            rem = energy_available.to(dtype=torch.long, device=device).clamp(min=0)
            total_nll = spawn_feat.sum().float() * 0.0
            total_eff = spawn_feat.new_zeros((), dtype=torch.float32)
            total_skip = zero_i

            for step in range(max_steps):
                active = row_valid & (target_lens > step)
                x = self._step_features(prev_tok, step, rem).float()
                h = self.cell(x, h)
                logits = self.out_proj(h)

                mask = torch.zeros((m, BODY_SEQ_VOCAB_SIZE), dtype=torch.bool, device=device)
                if step >= MAX_CREEP_SIZE:
                    mask[:, BODY_STOP_TOKEN] = True
                else:
                    if step > 0:
                        mask[:, BODY_STOP_TOKEN] = True
                    for pidx in range(len(BODY_PARTS)):
                        mask[:, 1 + pidx] = rem >= part_costs[1 + pidx]
                    no_choice = ~mask.any(dim=-1)
                    mask[:, BODY_STOP_TOKEN] = mask[:, BODY_STOP_TOKEN] | no_choice

                tgt = target_tokens[:, step].to(dtype=torch.long).clamp(min=0, max=BODY_SEQ_VOCAB_SIZE - 1)
                in_mask = mask.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).to(dtype=torch.bool)
                eff = active & in_mask
                eff_f = eff.to(dtype=torch.float32)
                log_p = safe_masked_log_softmax(logits, mask, dim=-1)
                nll = -log_p.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
                total_nll = total_nll + (nll * eff_f).sum()
                total_eff = total_eff + eff_f.sum()
                total_skip = total_skip + (active & ~in_mask).to(dtype=torch.int64).sum()

                prev_tok = tgt
                spend = part_costs[prev_tok]
                rem = torch.where(active, (rem - spend).clamp(min=0), rem)

            return total_nll / total_eff.clamp(min=1.0), total_skip

    @torch.no_grad()
    def sample_sequence(
        self,
        spawn_feat: torch.Tensor,
        energy_available: int,
        temperature: float = 0.0,
    ) -> list[int]:
        """单座母巢自回归自由拼装身体部位，返回 `[tok_1, ..., tok_k]`（不含 STOP，长度 1..50，总价 <= energyAvailable）。"""
        device = spawn_feat.device
        h = self.init_proj(spawn_feat.unsqueeze(0))
        prev_tok = torch.tensor([self.bos_token], dtype=torch.long, device=device)
        rem = int(max(0, energy_available))
        seq: list[int] = []

        for step in range(MAX_CREEP_SIZE + 1):
            rem_t = torch.tensor([rem], dtype=torch.long, device=device)
            x = self._step_features(prev_tok, step, rem_t)
            h = self.cell(x, h)
            logits = self.out_proj(h).squeeze(0)
            np_mask = compute_body_step_mask(step, rem)
            mask_t = torch.from_numpy(np_mask).to(device=device, dtype=torch.bool)
            tok = sample_from_logits(logits, mask_t, temperature=temperature)
            if tok == BODY_STOP_TOKEN:
                break
            part_name = BODY_PARTS[tok - 1]
            cost = BODYPART_COST[part_name]
            if cost > rem or len(seq) >= MAX_CREEP_SIZE:
                break
            seq.append(tok)
            rem -= cost
            prev_tok = torch.tensor([tok], dtype=torch.long, device=device)

        if not seq:
            # 极端兜底：仅当能量 >= 50 时至少选一个 move 或最便宜合法部位。
            fallback_mask = compute_body_step_mask(0, max(0, energy_available))
            valid_parts = [i for i in range(1, BODY_SEQ_VOCAB_SIZE) if fallback_mask[i]]
            if valid_parts:
                seq.append(valid_parts[0])
        return seq


class BuildSpatialHead(nn.Module):
    """房间放工地动作头：输出 17 类 build_type 与 16 类条件 50×50 空间热力图。"""

    def __init__(self, room_dim: int, map_channels: int = 64) -> None:
        super().__init__()
        self.type_head = nn.Sequential(
            nn.Linear(room_dim, 128),
            nn.SiLU(),
            nn.Linear(128, NUM_BUILD_TYPES),
        )
        # FiLM 条件调制：让房间宏观记忆控制 50×50 选址热力图。
        self.film_gamma = nn.Linear(room_dim, map_channels)
        self.film_beta = nn.Linear(room_dim, map_channels)
        self.spatial_refine = nn.Sequential(
            nn.Conv2d(map_channels, map_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, map_channels),
            nn.SiLU(),
            nn.Conv2d(map_channels, NUM_STRUCTURES, kernel_size=1),
        )

    def forward_type(self, room_h: torch.Tensor) -> torch.Tensor:
        return self.type_head(room_h)

    def forward_xy_maps(self, f_map: torch.Tensor, room_h: torch.Tensor) -> torch.Tensor:
        """输出 (M, 16, 50, 50) 空间放工地热力图。"""
        gamma = self.film_gamma(room_h).unsqueeze(-1).unsqueeze(-1)
        beta = self.film_beta(room_h).unsqueeze(-1).unsqueeze(-1)
        mod = f_map * (1.0 + gamma) + beta
        return self.spatial_refine(mod)


class ZeroActionHeads(nn.Module):
    """汇总全部全裸原生动作头（creep、spawn、tower、Link、放工地与拆撤）。"""

    def __init__(self, ent_dim: int = 128, room_dim: int = 256, creep_gru_dim: int = 64, map_channels: int = 64, ptr_dim: int = 64) -> None:
        super().__init__()
        self.key_proj = nn.Linear(ent_dim, ptr_dim)

        # creep 分支：融合实体特征、房间记忆与个体 64 维 GRU。
        self.creep_fuse = nn.Sequential(
            nn.Linear(ent_dim + room_dim + creep_gru_dim, ent_dim),
            nn.LayerNorm(ent_dim),
            nn.SiLU(),
        )
        self.creep_move_noop = nn.Linear(ent_dim, 1)
        self.creep_move_ptr = ConditionalPointerHead(ent_dim, ptr_dim, num_ops=0, proj_dim=ptr_dim)
        self.creep_work = nn.Linear(ent_dim, NUM_WORK_OPS)
        self.creep_ptr = ConditionalPointerHead(ent_dim, ptr_dim, num_ops=NUM_WORK_OPS, op_emb_dim=24, proj_dim=ptr_dim)

        # 建筑分支（母巢、塔、Link）：融合实体特征与房间记忆。
        self.struct_fuse = nn.Sequential(
            nn.Linear(ent_dim + room_dim, ent_dim),
            nn.LayerNorm(ent_dim),
            nn.SiLU(),
        )
        self.spawn_op = nn.Linear(ent_dim, NUM_SPAWN_OPS)
        self.spawn_dir = nn.Linear(ent_dim, NUM_SPAWN_DIRS)
        self.spawn_ptr = ConditionalPointerHead(ent_dim, ptr_dim, num_ops=NUM_SPAWN_OPS, op_emb_dim=16, proj_dim=ptr_dim)
        self.body_decoder = BodySeqDecoder(ent_dim, dec_dim=64, emb_dim=32)

        self.tower_op = nn.Linear(ent_dim, NUM_TOWER_OPS)
        self.tower_ptr = ConditionalPointerHead(ent_dim, ptr_dim, num_ops=NUM_TOWER_OPS, op_emb_dim=16, proj_dim=ptr_dim)

        self.link_noop = nn.Linear(ent_dim, 1)
        self.link_ptr = ConditionalPointerHead(ent_dim, ptr_dim, num_ops=0, proj_dim=ptr_dim)

        # 房间全局放工地与拆建筑/撤工地指针。
        self.build_head = BuildSpatialHead(room_dim, map_channels=map_channels)
        self.remove_noop = nn.Linear(room_dim, 1)
        self.remove_ptr = ConditionalPointerHead(room_dim, ptr_dim, num_ops=0, proj_dim=ptr_dim)

    def encode_keys(self, e_out: torch.Tensor) -> torch.Tensor:
        return self.key_proj(e_out)

    def move_target_logits(self, h_creep: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """目标级移动头 logits：下标 0 为 stay(原地不动)，1..N 为实体表槽位 0..N-1（返回宽度 N+1）。"""
        noop = self.creep_move_noop(h_creep)
        ptr = self.creep_move_ptr(h_creep, keys)
        return torch.cat([noop, ptr], dim=-1)

    def link_logits(self, h_struct: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """返回 Link 动作 logits (..., 1 + N)，下标 0 为不传能。"""
        noop = self.link_noop(h_struct)
        ptr = self.link_ptr(h_struct, keys)
        return torch.cat([noop, ptr], dim=-1)

    def remove_logits(self, room_h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """返回房间拆撤指针 logits (..., 1 + N)，下标 0 为不拆撤。"""
        noop = self.remove_noop(room_h)
        ptr = self.remove_ptr(room_h, keys)
        return torch.cat([noop, ptr], dim=-1)


def numpy_mask_to_torch(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.bool)
