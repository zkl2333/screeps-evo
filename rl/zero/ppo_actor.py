"""M2 在线 PPO Actor-Critic 封装（严格兼容既有 `ScreepsZeroNet` 检查点）。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from bridge.vec_env import MAX_LINK_SLOTS, MAX_SPAWN_SLOTS, MAX_TOWER_SLOTS
from zero.heads import safe_masked_log_softmax
from zero.model import ScreepsZeroNet
from zero.ppo_body import (
    HeadTemps,
    PPO_HEAD_NAMES,
    WORK_NEEDS_TARGET_LIST,
    eval_body_seq,
    masked_cat_eval_from_logp,
    sample_body_batch,
    sample_cat_from_logp,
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
        bc_ref_logps: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return eval_body_seq(
            self.policy, hs_flat, body_tok, body_len, energy_avail,
            valid_rows, self.part_costs, temp, bc_policy=bc_policy, bc_hs_flat=bc_hs_flat,
            bc_ref_logps=bc_ref_logps,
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
        amp_bf16: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, torch.Tensor, torch.Tensor]:
        """单时间步 B 路批量推理采样（默认 float32 严保与 TBPTT 重算 ratio == 1.0）。"""
        sp = torch.from_numpy(obs_np["spatial"]).to(device=device, dtype=torch.float32)
        en = torch.from_numpy(obs_np["entities"]).to(device=device, dtype=torch.float32)
        em = torch.from_numpy(obs_np["entity_mask"]).to(device=device, dtype=torch.bool)
        xy = torch.from_numpy(obs_np["entity_xy"]).to(device=device, dtype=torch.long)
        gl = torch.from_numpy(obs_np["globals"]).to(device=device, dtype=torch.float32)
        ps = torch.from_numpy(obs_np["prev_slot"]).to(device=device, dtype=torch.long)
        mcm = torch.from_numpy(obs_np["my_creep_mask"]).to(device=device, dtype=torch.bool)
        rm_b = reset_mask.to(device=device, dtype=torch.bool)
        mv_m = torch.from_numpy(obs_np["mc_mt_mask"]).to(device=device, dtype=torch.bool)
        wk_m = torch.from_numpy(obs_np["mc_wk_mask"]).to(device=device, dtype=torch.bool)
        pt_m_all = torch.from_numpy(obs_np["mc_pt_mask"]).to(device=device, dtype=torch.bool)
        sp_idx = torch.from_numpy(obs_np["sp_idx"]).to(device=device, dtype=torch.long)
        sp_v = torch.from_numpy(obs_np["sp_valid"]).to(device=device, dtype=torch.bool)
        sp_op_m = torch.from_numpy(obs_np["sp_op_mask"]).to(device=device, dtype=torch.bool)
        sp_dir_m = torch.from_numpy(obs_np["sp_dir_mask"]).to(device=device, dtype=torch.bool)
        sp_pt_m_all = torch.from_numpy(obs_np["sp_pt_mask"]).to(device=device, dtype=torch.bool)
        sp_en = torch.from_numpy(obs_np["spawn_energy"]).to(device=device, dtype=torch.long)
        tw_idx = torch.from_numpy(obs_np["tw_idx"]).to(device=device, dtype=torch.long)
        tw_v = torch.from_numpy(obs_np["tw_valid"]).to(device=device, dtype=torch.bool)
        tw_op_m = torch.from_numpy(obs_np["tw_op_mask"]).to(device=device, dtype=torch.bool)
        tw_pt_m_all = torch.from_numpy(obs_np["tw_pt_mask"]).to(device=device, dtype=torch.bool)
        lk_idx = torch.from_numpy(obs_np["lk_idx"]).to(device=device, dtype=torch.long)
        lk_v = torch.from_numpy(obs_np["lk_valid"]).to(device=device, dtype=torch.bool)
        lk_m = torch.from_numpy(obs_np["lk_mask"]).to(device=device, dtype=torch.bool)
        bt_m = torch.from_numpy(obs_np["btype_mask"]).to(device=device, dtype=torch.bool)
        bxy_m_all = torch.from_numpy(obs_np["bxy_mask_all"]).to(device=device, dtype=torch.bool)
        rm_m = torch.from_numpy(obs_np["rm_mask"]).to(device=device, dtype=torch.bool)

        bsz, n_slots, _ = en.shape
        keep_f = (~rm_b).to(dtype=torch.float32)
        rh_in = room_h.float() * keep_f.unsqueeze(-1)
        ch_in = creep_h.float() * keep_f.view(bsz, 1, 1)
        ps_in = torch.where(rm_b.unsqueeze(1), ps.new_full((bsz, n_slots), -1), ps)
        b_ar = torch.arange(bsz, device=device).view(bsz, 1)
        s_ar = torch.arange(n_slots, device=device).view(1, n_slots)
        room_v = torch.ones((bsz,), dtype=torch.bool, device=device)
        amp = bool(amp_bf16) and device.type == "mps"

        def _se(logits: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor, name: str):
            t_eff = max(1e-3, float(temps.temp(name)))
            with torch.autocast(device_type=device.type, enabled=False):
                log_p = safe_masked_log_softmax(logits.float() / t_eff, mask.to(dtype=torch.bool), dim=-1)
            a = sample_cat_from_logp(log_p, mask)
            lp, _, act, _ = masked_cat_eval_from_logp(log_p, mask, a, valid)
            return a, lp, act

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            f_map, e_out, room_in = self.policy.encode_backbone(sp, en, em, xy, gl)
        new_rh, new_ch = self.policy.step_recurrence(e_out, room_in, rh_in, ch_in, ps_in, mcm)
        values = self.value_head(new_rh, gl, new_ch, mcm).float()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            keys = self.policy.heads.encode_keys(e_out)
            hc = self.policy.heads.creep_fuse(torch.cat([e_out, new_rh.unsqueeze(1).expand(bsz, n_slots, -1), new_ch], dim=-1))
            mv_l = self.policy.heads.move_target_logits(hc, keys)
            wk_l = self.policy.heads.creep_work(hc)
        mv_a, mv_lp, mv_act = _se(mv_l, mv_m, mcm, "move_target")
        wk_a, wk_lp, wk_act = _se(wk_l, wk_m, mcm, "work_op")

        sel_pt_m = pt_m_all[b_ar, s_ar, wk_a]
        pt_valid = self.work_needs_target[wk_a] & mcm & sel_pt_m.any(dim=-1)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            pt_l = self.policy.heads.creep_ptr(hc, keys, wk_a)
        pt_a, pt_lp, pt_act = _se(pt_l, sel_pt_m, pt_valid, "creep_ptr")
        pt_a = torch.where(pt_valid, pt_a, torch.full_like(pt_a, -1))

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            hs = self.policy.heads.struct_fuse(torch.cat([self._gather_slots(e_out, sp_idx), new_rh.unsqueeze(1).expand(bsz, MAX_SPAWN_SLOTS, -1)], dim=-1))
            sop_l = self.policy.heads.spawn_op(hs)
        sop_a, sop_lp, sop_act = _se(sop_l, sp_op_m, sp_v, "spawn_op")

        is_cr = sp_v & (sop_a == SPAWN_OP_TO_IDX["createCreep"])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            sdir_l = self.policy.heads.spawn_dir(hs)
        sdir_a, sdir_lp, sdir_act = _se(sdir_l, sp_dir_m, is_cr & sp_dir_m.any(dim=-1), "spawn_dir")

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
        spt_v = sp_v & ((sop_a == SPAWN_OP_TO_IDX["renewCreep"]) | (sop_a == SPAWN_OP_TO_IDX["recycleCreep"])) & sel_spt_m.any(dim=-1)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            spt_l = self.policy.heads.spawn_ptr(hs, keys, sop_a)
        spt_a, spt_lp, spt_act = _se(spt_l, sel_spt_m, spt_v, "spawn_ptr")
        spt_a = torch.where(spt_v, spt_a, torch.full_like(spt_a, -1))

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            ht = self.policy.heads.struct_fuse(torch.cat([self._gather_slots(e_out, tw_idx), new_rh.unsqueeze(1).expand(bsz, MAX_TOWER_SLOTS, -1)], dim=-1))
            top_l = self.policy.heads.tower_op(ht)
        top_a, top_lp, top_act = _se(top_l, tw_op_m, tw_v, "tower_op")
        tw_k_ar = torch.arange(MAX_TOWER_SLOTS, device=device).view(1, MAX_TOWER_SLOTS)
        sel_tpt_m = tw_pt_m_all[b_ar, tw_k_ar, top_a]
        tpt_v = tw_v & (top_a > 0) & sel_tpt_m.any(dim=-1)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            tpt_l = self.policy.heads.tower_ptr(ht, keys, top_a)
        tpt_a, tpt_lp, tpt_act = _se(tpt_l, sel_tpt_m, tpt_v, "tower_ptr")
        tpt_a = torch.where(tpt_v, tpt_a, torch.full_like(tpt_a, -1))

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            hl = self.policy.heads.struct_fuse(torch.cat([self._gather_slots(e_out, lk_idx), new_rh.unsqueeze(1).expand(bsz, MAX_LINK_SLOTS, -1)], dim=-1))
            lk_l = self.policy.heads.link_logits(hl, keys)
        lk_a, lk_lp, lk_act = _se(lk_l, lk_m, lk_v, "link_target")

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            bt_l = self.policy.heads.build_head.forward_type(new_rh)
        bt_a, bt_lp, bt_act = _se(bt_l, bt_m, room_v, "build_type")

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            xy_maps = self.policy.heads.build_head.forward_xy_maps(f_map, new_rh)
        sel_ch = (bt_a - 1).clamp(min=0, max=xy_maps.shape[1] - 1)
        b_1d = torch.arange(bsz, device=device)
        sel_bxy_l = xy_maps[b_1d, sel_ch].reshape(bsz, ROOM_SIZE * ROOM_SIZE)
        sel_bxy_m = bxy_m_all[b_1d, bt_a]
        bxy_v = (bt_a > 0) & sel_bxy_m.any(dim=-1)
        bxy_a, bxy_lp, bxy_act = _se(sel_bxy_l, sel_bxy_m, bxy_v, "build_xy")
        bxy_a = torch.where(bxy_v, bxy_a, torch.full_like(bxy_a, -1))

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            rm_l = self.policy.heads.remove_logits(new_rh, keys)
        rm_a, rm_lp, rm_act = _se(rm_l, rm_m, room_v, "remove_ptr")

        def _d2h_group(tensors: list[torch.Tensor], int16: bool = False) -> list[np.ndarray]:
            sizes = [t.numel() for t in tensors]
            shapes = [tuple(t.shape) for t in tensors]
            flats = [t.reshape(-1).to(dtype=torch.int16) if int16 else t.reshape(-1) for t in tensors]
            arr = torch.cat(flats).detach().cpu().numpy()
            out: list[np.ndarray] = []
            off = 0
            for sz, shp in zip(sizes, shapes):
                out.append(arr[off:off + sz].reshape(shp))
                off += sz
            return out

        a_np = _d2h_group([mv_a, wk_a, pt_a, sop_a, sdir_a, spt_a, b_tok, b_len, top_a, tpt_a, lk_a, bt_a, bxy_a, rm_a], int16=True)
        act_out = dict(zip(
            ("mc_mt", "mc_wk", "mc_pt", "sp_op", "sp_dir", "sp_pt", "sp_body_tok", "sp_body_len", "tw_op", "tw_pt", "lk_tgt", "btype", "bxy", "rm_ptr"),
            a_np,
        ))

        m_np = _d2h_group([sel_pt_m, sel_spt_m, sel_tpt_m, sel_bxy_m])
        rec_out: dict[str, np.ndarray] = dict(zip(("mc_pt_mask", "sp_pt_mask", "tw_pt_mask", "bxy_mask"), m_np))
        f_np = _d2h_group([mv_lp, wk_lp, pt_lp, sop_lp, sdir_lp, b_lp, spt_lp, top_lp, tpt_lp, lk_lp, bt_lp, bxy_lp, rm_lp, values])
        lp_names = (
            "move_target", "work_op", "creep_ptr", "spawn_op", "spawn_dir", "body_seq",
            "spawn_ptr", "tower_op", "tower_ptr", "link_target", "build_type", "build_xy", "remove_ptr",
        )
        for i, name in enumerate(lp_names):
            rec_out[f"lp_{name}"] = f_np[i].astype(np.float32, copy=False)
        act_np = _d2h_group([mv_act, wk_act, pt_act, sop_act, sdir_act, b_act, spt_act, top_act, tpt_act, lk_act, bt_act, bxy_act, rm_act])
        for i, name in enumerate(lp_names):
            rec_out[f"act_{name}"] = act_np[i]
        vals_np = f_np[13].astype(np.float32, copy=False)
        return act_out, rec_out, vals_np, new_rh.detach(), new_ch.detach()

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
