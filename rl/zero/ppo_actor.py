"""M2 在线 PPO Actor-Critic 封装（严格兼容既有 `ScreepsZeroNet` 检查点）。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from bridge.vec_env import MAX_LINK_SLOTS, MAX_SPAWN_SLOTS, MAX_TOWER_SLOTS
from zero.model import ScreepsZeroNet
from zero.ppo_body import (
    HeadTemps,
    PPO_HEAD_NAMES,
    WORK_NEEDS_TARGET_LIST,
    eval_body_seq,
    masked_cat_eval,
    sample_body_batch,
    sample_masked_cat,
)
from zero.schema import (
    BODY_PARTS,
    BODYPART_COST,
    MAX_CREEP_SIZE,
    ROOM_SIZE,
    SPAWN_OP_TO_IDX,
)

__all__ = ["HeadTemps", "PPO_HEAD_NAMES", "ValueHead", "ZeroActorCritic"]


class ValueHead(nn.Module):
    """Critic 状态价值头：读取 (room_h, globals, mean_my_creep_h) 输出标量 V(S_t, h_t)。"""

    def __init__(self, room_dim: int, glob_dim: int, creep_gru_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        in_dim = room_dim + glob_dim + creep_gru_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
        )
        self.out = nn.Linear(hidden_dim // 2, 1)
        nn.init.orthogonal_(self.out.weight, gain=0.1)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        room_h: torch.Tensor,
        globals_v: torch.Tensor,
        creep_h: torch.Tensor,
        my_creep_mask: torch.Tensor,
    ) -> torch.Tensor:
        cm_f = my_creep_mask.to(dtype=torch.float32).unsqueeze(-1)
        c_mean = (creep_h.float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp(min=1.0)
        x = torch.cat([room_h.float(), globals_v.float(), c_mean], dim=-1)
        return self.out(self.net(x)).squeeze(-1)


class ZeroActorCritic(nn.Module):
    """组合既有 `ScreepsZeroNet` 策略网络与独立 `ValueHead` 的在线 PPO 模型。"""

    def __init__(self, policy: ScreepsZeroNet | None = None) -> None:
        super().__init__()
        self.policy = policy if policy is not None else ScreepsZeroNet()
        self.value_head = ValueHead(
            room_dim=self.policy.room_gru_dim,
            glob_dim=self.policy.glob_feat_dim,
            creep_gru_dim=self.policy.creep_gru_dim,
        )
        self.register_buffer(
            "part_costs",
            torch.tensor([0] + [BODYPART_COST[p] for p in BODY_PARTS], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "work_needs_target",
            torch.tensor(WORK_NEEDS_TARGET_LIST, dtype=torch.bool),
            persistent=False,
        )

    def disable_dropout(self) -> None:
        """PPO 采样与更新期间统一关闭 Dropout，保证策略比率 ratio 严格等于 1.0。"""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0

    def init_hidden(self, batch_size: int, n_slots: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.policy.init_room_hidden(batch_size, device),
            self.policy.init_creep_hidden(batch_size, n_slots, device),
        )

    @staticmethod
    def _gather_slots(tensor: torch.Tensor, slot_idx: torch.Tensor) -> torch.Tensor:
        safe_idx = slot_idx.clamp(min=0, max=tensor.shape[1] - 1).to(dtype=torch.long)
        view_shape = (*safe_idx.shape, *([1] * (tensor.ndim - 2)))
        exp_shape = (*safe_idx.shape, *tensor.shape[2:])
        return tensor.gather(dim=1, index=safe_idx.view(view_shape).expand(exp_shape))

    def eval_body_seq(
        self,
        hs_flat: torch.Tensor,
        body_tok: torch.Tensor,
        body_len: torch.Tensor,
        energy_avail: torch.Tensor,
        valid_rows: torch.Tensor,
        temp: float,
        bc_policy: ScreepsZeroNet | None = None,
        bc_hs_flat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return eval_body_seq(
            self.policy, hs_flat, body_tok, body_len, energy_avail,
            valid_rows, self.part_costs, temp, bc_policy=bc_policy, bc_hs_flat=bc_hs_flat,
        )

    @torch.no_grad()
    def act_batch(
        self,
        obs_np: dict[str, np.ndarray],
        room_h: torch.Tensor,
        creep_h: torch.Tensor,
        reset_mask: torch.Tensor,
        temps: HeadTemps,
        device: torch.device,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, torch.Tensor, torch.Tensor]:
        """单时间步 B 路批量推理采样（float32 严保与 TBPTT 重算 ratio == 1.0）。"""
        sp = torch.from_numpy(obs_np["spatial"]).to(device=device, dtype=torch.float32)
        en = torch.from_numpy(obs_np["entities"]).to(device=device, dtype=torch.float32)
        em = torch.from_numpy(obs_np["entity_mask"]).to(device=device, dtype=torch.bool)
        xy = torch.from_numpy(obs_np["entity_xy"]).to(device=device, dtype=torch.long)
        gl = torch.from_numpy(obs_np["globals"]).to(device=device, dtype=torch.float32)
        ps = torch.from_numpy(obs_np["prev_slot"]).to(device=device, dtype=torch.long)
        mcm = torch.from_numpy(obs_np["my_creep_mask"]).to(device=device, dtype=torch.bool)
        rm_b = reset_mask.to(device=device, dtype=torch.bool)

        bsz, n_slots, _ = en.shape
        keep_f = (~rm_b).to(dtype=torch.float32)
        rh_in = room_h.float() * keep_f.unsqueeze(-1)
        ch_in = creep_h.float() * keep_f.view(bsz, 1, 1)
        ps_in = torch.where(rm_b.unsqueeze(1), ps.new_full((bsz, n_slots), -1), ps)

        f_map, e_out, room_in = self.policy.encode_backbone(sp, en, em, xy, gl)
        new_rh, new_ch = self.policy.step_recurrence(e_out, room_in, rh_in, ch_in, ps_in, mcm)
        values = self.value_head(new_rh, gl, new_ch, mcm)
        keys = self.policy.heads.encode_keys(e_out)
        b_ar = torch.arange(bsz, device=device).view(bsz, 1)

        # 1. Creeps
        hc = self.policy.heads.creep_fuse(torch.cat([e_out, new_rh.unsqueeze(1).expand(bsz, n_slots, -1), new_ch], dim=-1))
        mv_m = torch.from_numpy(obs_np["mc_mt_mask"]).to(device=device, dtype=torch.bool)
        wk_m = torch.from_numpy(obs_np["mc_wk_mask"]).to(device=device, dtype=torch.bool)
        pt_m_all = torch.from_numpy(obs_np["mc_pt_mask"]).to(device=device, dtype=torch.bool)
        mv_l = self.policy.heads.move_target_logits(hc, keys)
        wk_l = self.policy.heads.creep_work(hc)
        mv_a = sample_masked_cat(mv_l, mv_m, temps.temp("move_target"))
        wk_a = sample_masked_cat(wk_l, wk_m, temps.temp("work_op"))
        mv_lp, _, mv_act, _ = masked_cat_eval(mv_l, mv_m, mv_a, mcm, temps.temp("move_target"))
        wk_lp, _, wk_act, _ = masked_cat_eval(wk_l, wk_m, wk_a, mcm, temps.temp("work_op"))

        s_ar = torch.arange(n_slots, device=device).view(1, n_slots)
        sel_pt_m = pt_m_all[b_ar, s_ar, wk_a]
        pt_l = self.policy.heads.creep_ptr(hc, keys, wk_a)
        pt_a = sample_masked_cat(pt_l, sel_pt_m, temps.temp("creep_ptr"))
        pt_valid = self.work_needs_target.to(device=device)[wk_a] & mcm & sel_pt_m.any(dim=-1)
        pt_lp, _, pt_act, _ = masked_cat_eval(pt_l, sel_pt_m, pt_a, pt_valid, temps.temp("creep_ptr"))
        pt_a = torch.where(pt_valid, pt_a, torch.full_like(pt_a, -1))

        # 2. Spawns
        sp_idx = torch.from_numpy(obs_np["sp_idx"]).to(device=device, dtype=torch.long)
        sp_v = torch.from_numpy(obs_np["sp_valid"]).to(device=device, dtype=torch.bool)
        sp_op_m = torch.from_numpy(obs_np["sp_op_mask"]).to(device=device, dtype=torch.bool)
        sp_dir_m = torch.from_numpy(obs_np["sp_dir_mask"]).to(device=device, dtype=torch.bool)
        sp_pt_m_all = torch.from_numpy(obs_np["sp_pt_mask"]).to(device=device, dtype=torch.bool)
        sp_en = torch.from_numpy(obs_np["spawn_energy"]).to(device=device, dtype=torch.long)

        hs = self.policy.heads.struct_fuse(torch.cat([self._gather_slots(e_out, sp_idx), new_rh.unsqueeze(1).expand(bsz, MAX_SPAWN_SLOTS, -1)], dim=-1))
        sop_l = self.policy.heads.spawn_op(hs)
        sop_a = sample_masked_cat(sop_l, sp_op_m, temps.temp("spawn_op"))
        sop_lp, _, sop_act, _ = masked_cat_eval(sop_l, sp_op_m, sop_a, sp_v, temps.temp("spawn_op"))

        is_cr = sp_v & (sop_a == SPAWN_OP_TO_IDX["createCreep"])
        sdir_l = self.policy.heads.spawn_dir(hs)
        sdir_a = sample_masked_cat(sdir_l, sp_dir_m, temps.temp("spawn_dir"))
        sdir_lp, _, sdir_act, _ = masked_cat_eval(sdir_l, sp_dir_m, sdir_a, is_cr & sp_dir_m.any(dim=-1), temps.temp("spawn_dir"))

        b_tok_f, b_len_f, b_lp_f, b_act_f = sample_body_batch(
            self.policy,
            hs.reshape(bsz * MAX_SPAWN_SLOTS, -1),
            sp_en.unsqueeze(1).expand(bsz, MAX_SPAWN_SLOTS).reshape(-1),
            is_cr.reshape(-1),
            self.part_costs,
            temps.temp("body_seq"),
        )
        b_tok = b_tok_f.reshape(bsz, MAX_SPAWN_SLOTS, MAX_CREEP_SIZE + 1)
        b_len = b_len_f.reshape(bsz, MAX_SPAWN_SLOTS)
        b_lp = b_lp_f.reshape(bsz, MAX_SPAWN_SLOTS)
        b_act = b_act_f.reshape(bsz, MAX_SPAWN_SLOTS)

        sp_k_ar = torch.arange(MAX_SPAWN_SLOTS, device=device).view(1, MAX_SPAWN_SLOTS)
        sel_spt_m = sp_pt_m_all[b_ar, sp_k_ar, sop_a]
        spt_l = self.policy.heads.spawn_ptr(hs, keys, sop_a)
        spt_a = sample_masked_cat(spt_l, sel_spt_m, temps.temp("spawn_ptr"))
        spt_v = sp_v & ((sop_a == SPAWN_OP_TO_IDX["renewCreep"]) | (sop_a == SPAWN_OP_TO_IDX["recycleCreep"])) & sel_spt_m.any(dim=-1)
        spt_lp, _, spt_act, _ = masked_cat_eval(spt_l, sel_spt_m, spt_a, spt_v, temps.temp("spawn_ptr"))
        spt_a = torch.where(spt_v, spt_a, torch.full_like(spt_a, -1))

        # 3. Towers
        tw_idx = torch.from_numpy(obs_np["tw_idx"]).to(device=device, dtype=torch.long)
        tw_v = torch.from_numpy(obs_np["tw_valid"]).to(device=device, dtype=torch.bool)
        tw_op_m = torch.from_numpy(obs_np["tw_op_mask"]).to(device=device, dtype=torch.bool)
        tw_pt_m_all = torch.from_numpy(obs_np["tw_pt_mask"]).to(device=device, dtype=torch.bool)
        ht = self.policy.heads.struct_fuse(torch.cat([self._gather_slots(e_out, tw_idx), new_rh.unsqueeze(1).expand(bsz, MAX_TOWER_SLOTS, -1)], dim=-1))
        top_l = self.policy.heads.tower_op(ht)
        top_a = sample_masked_cat(top_l, tw_op_m, temps.temp("tower_op"))
        top_lp, _, top_act, _ = masked_cat_eval(top_l, tw_op_m, top_a, tw_v, temps.temp("tower_op"))
        tw_k_ar = torch.arange(MAX_TOWER_SLOTS, device=device).view(1, MAX_TOWER_SLOTS)
        sel_tpt_m = tw_pt_m_all[b_ar, tw_k_ar, top_a]
        tpt_l = self.policy.heads.tower_ptr(ht, keys, top_a)
        tpt_a = sample_masked_cat(tpt_l, sel_tpt_m, temps.temp("tower_ptr"))
        tpt_v = tw_v & (top_a > 0) & sel_tpt_m.any(dim=-1)
        tpt_lp, _, tpt_act, _ = masked_cat_eval(tpt_l, sel_tpt_m, tpt_a, tpt_v, temps.temp("tower_ptr"))
        tpt_a = torch.where(tpt_v, tpt_a, torch.full_like(tpt_a, -1))

        # 4. Links
        lk_idx = torch.from_numpy(obs_np["lk_idx"]).to(device=device, dtype=torch.long)
        lk_v = torch.from_numpy(obs_np["lk_valid"]).to(device=device, dtype=torch.bool)
        lk_m = torch.from_numpy(obs_np["lk_mask"]).to(device=device, dtype=torch.bool)
        hl = self.policy.heads.struct_fuse(torch.cat([self._gather_slots(e_out, lk_idx), new_rh.unsqueeze(1).expand(bsz, MAX_LINK_SLOTS, -1)], dim=-1))
        lk_l = self.policy.heads.link_logits(hl, keys)
        lk_a = sample_masked_cat(lk_l, lk_m, temps.temp("link_target"))
        lk_lp, _, lk_act, _ = masked_cat_eval(lk_l, lk_m, lk_a, lk_v, temps.temp("link_target"))

        # 5. Room build & remove
        room_v = torch.ones((bsz,), dtype=torch.bool, device=device)
        bt_m = torch.from_numpy(obs_np["btype_mask"]).to(device=device, dtype=torch.bool)
        bxy_m_all = torch.from_numpy(obs_np["bxy_mask_all"]).to(device=device, dtype=torch.bool)
        bt_l = self.policy.heads.build_head.forward_type(new_rh)
        bt_a = sample_masked_cat(bt_l, bt_m, temps.temp("build_type"))
        bt_lp, _, bt_act, _ = masked_cat_eval(bt_l, bt_m, bt_a, room_v, temps.temp("build_type"))

        xy_maps = self.policy.heads.build_head.forward_xy_maps(f_map, new_rh)
        sel_ch = (bt_a - 1).clamp(min=0, max=xy_maps.shape[1] - 1)
        b_1d = torch.arange(bsz, device=device)
        sel_bxy_l = xy_maps[b_1d, sel_ch].reshape(bsz, ROOM_SIZE * ROOM_SIZE)
        sel_bxy_m = bxy_m_all[b_1d, bt_a]
        bxy_a = sample_masked_cat(sel_bxy_l, sel_bxy_m, temps.temp("build_xy"))
        bxy_v = (bt_a > 0) & sel_bxy_m.any(dim=-1)
        bxy_lp, _, bxy_act, _ = masked_cat_eval(sel_bxy_l, sel_bxy_m, bxy_a, bxy_v, temps.temp("build_xy"))
        bxy_a = torch.where(bxy_v, bxy_a, torch.full_like(bxy_a, -1))

        rm_m = torch.from_numpy(obs_np["rm_mask"]).to(device=device, dtype=torch.bool)
        rm_l = self.policy.heads.remove_logits(new_rh, keys)
        rm_a = sample_masked_cat(rm_l, rm_m, temps.temp("remove_ptr"))
        rm_lp, _, rm_act, _ = masked_cat_eval(rm_l, rm_m, rm_a, room_v, temps.temp("remove_ptr"))

        act_out = {
            "mc_mt": mv_a.cpu().numpy().astype(np.int16),
            "mc_wk": wk_a.cpu().numpy().astype(np.int16),
            "mc_pt": pt_a.cpu().numpy().astype(np.int16),
            "sp_op": sop_a.cpu().numpy().astype(np.int16),
            "sp_dir": sdir_a.cpu().numpy().astype(np.int16),
            "sp_pt": spt_a.cpu().numpy().astype(np.int16),
            "sp_body_tok": b_tok.cpu().numpy().astype(np.int16),
            "sp_body_len": b_len.cpu().numpy().astype(np.int16),
            "tw_op": top_a.cpu().numpy().astype(np.int16),
            "tw_pt": tpt_a.cpu().numpy().astype(np.int16),
            "lk_tgt": lk_a.cpu().numpy().astype(np.int16),
            "btype": bt_a.cpu().numpy().astype(np.int16),
            "bxy": bxy_a.cpu().numpy().astype(np.int16),
            "rm_ptr": rm_a.cpu().numpy().astype(np.int16),
        }
        rec_out = {
            "mc_pt_mask": sel_pt_m.cpu().numpy(),
            "sp_pt_mask": sel_spt_m.cpu().numpy(),
            "tw_pt_mask": sel_tpt_m.cpu().numpy(),
            "bxy_mask": sel_bxy_m.cpu().numpy(),
            "lp_move_target": mv_lp.cpu().numpy().astype(np.float32),
            "act_move_target": mv_act.cpu().numpy(),
            "lp_work_op": wk_lp.cpu().numpy().astype(np.float32),
            "act_work_op": wk_act.cpu().numpy(),
            "lp_creep_ptr": pt_lp.cpu().numpy().astype(np.float32),
            "act_creep_ptr": pt_act.cpu().numpy(),
            "lp_spawn_op": sop_lp.cpu().numpy().astype(np.float32),
            "act_spawn_op": sop_act.cpu().numpy(),
            "lp_spawn_dir": sdir_lp.cpu().numpy().astype(np.float32),
            "act_spawn_dir": sdir_act.cpu().numpy(),
            "lp_body_seq": b_lp.cpu().numpy().astype(np.float32),
            "act_body_seq": b_act.cpu().numpy(),
            "lp_spawn_ptr": spt_lp.cpu().numpy().astype(np.float32),
            "act_spawn_ptr": spt_act.cpu().numpy(),
            "lp_tower_op": top_lp.cpu().numpy().astype(np.float32),
            "act_tower_op": top_act.cpu().numpy(),
            "lp_tower_ptr": tpt_lp.cpu().numpy().astype(np.float32),
            "act_tower_ptr": tpt_act.cpu().numpy(),
            "lp_link_target": lk_lp.cpu().numpy().astype(np.float32),
            "act_link_target": lk_act.cpu().numpy(),
            "lp_build_type": bt_lp.cpu().numpy().astype(np.float32),
            "act_build_type": bt_act.cpu().numpy(),
            "lp_build_xy": bxy_lp.cpu().numpy().astype(np.float32),
            "act_build_xy": bxy_act.cpu().numpy(),
            "lp_remove_ptr": rm_lp.cpu().numpy().astype(np.float32),
            "act_remove_ptr": rm_act.cpu().numpy(),
        }
        return act_out, rec_out, values.cpu().numpy().astype(np.float32), new_rh.detach(), new_ch.detach()

    @torch.no_grad()
    def value_only(
        self,
        obs_np: dict[str, np.ndarray],
        room_h: torch.Tensor,
        creep_h: torch.Tensor,
        reset_mask: torch.Tensor,
        device: torch.device,
    ) -> np.ndarray:
        """仅计算 V(S_t, h_t)，用于 TRUNCATED_HORIZON 末帧或 rollout 尾部 bootstrap。"""
        sp = torch.from_numpy(obs_np["spatial"]).to(device=device, dtype=torch.float32)
        en = torch.from_numpy(obs_np["entities"]).to(device=device, dtype=torch.float32)
        em = torch.from_numpy(obs_np["entity_mask"]).to(device=device, dtype=torch.bool)
        xy = torch.from_numpy(obs_np["entity_xy"]).to(device=device, dtype=torch.long)
        gl = torch.from_numpy(obs_np["globals"]).to(device=device, dtype=torch.float32)
        ps = torch.from_numpy(obs_np["prev_slot"]).to(device=device, dtype=torch.long)
        mcm = torch.from_numpy(obs_np["my_creep_mask"]).to(device=device, dtype=torch.bool)
        rm_b = reset_mask.to(device=device, dtype=torch.bool)

        bsz, n_slots, _ = en.shape
        keep_f = (~rm_b).to(dtype=torch.float32)
        rh_in = room_h.float() * keep_f.unsqueeze(-1)
        ch_in = creep_h.float() * keep_f.view(bsz, 1, 1)
        ps_in = torch.where(rm_b.unsqueeze(1), ps.new_full((bsz, n_slots), -1), ps)
        _, e_out, room_in = self.policy.encode_backbone(sp, en, em, xy, gl)
        new_rh, new_ch = self.policy.step_recurrence(e_out, room_in, rh_in, ch_in, ps_in, mcm)
        return self.value_head(new_rh, gl, new_ch, mcm).cpu().numpy().astype(np.float32)
