"""screeps-zero 主干网络：多尺度 ConvResNet + 2 层 Entity Transformer + 双层 GRU 记忆。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bridge.codec import CreepAction, SpawnAction, StructuredActions, TowerAction
from zero.heads import (
    ZeroActionHeads,
    numpy_mask_to_torch,
    sample_from_logits,
    work_op_needs_target,
)
from zero.mask import ActionMasks
from zero.obs import EncodedObs
from zero.schema import (
    ROOM_SIZE,
    SPAWN_OP_TO_IDX,
    SPATIAL_CHANNELS,
    TOWER_OPS,
    WORK_OPS,
    entity_feature_dim,
    global_feature_dim,
)


class ResBlock(nn.Module):
    """带 GroupNorm 与 SiLU 激活的轻量残差卷积块。"""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class SpatialBackbone(nn.Module):
    """处理 29×50×50 空间网格（内部拼入 2 维 CoordConv 归一化坐标）的多尺度卷积残差主干。"""

    def __init__(self, in_channels: int = SPATIAL_CHANNELS, map_channels: int = 48, mid_channels: int = 80, global_dim: int = 128) -> None:
        super().__init__()
        # 固定注册归一化坐标平面 (1, 2, 50, 50)，不改动 obs.py/schema.py，纯由几何格点导出。
        ys = torch.linspace(0.0, 1.0, ROOM_SIZE).view(1, 1, ROOM_SIZE, 1).expand(1, 1, ROOM_SIZE, ROOM_SIZE)
        xs = torch.linspace(0.0, 1.0, ROOM_SIZE).view(1, 1, 1, ROOM_SIZE).expand(1, 1, ROOM_SIZE, ROOM_SIZE)
        self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 2, map_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, map_channels),
            nn.SiLU(),
        )
        self.stage1 = ResBlock(map_channels)
        self.down1 = nn.Sequential(
            nn.Conv2d(map_channels, mid_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.SiLU(),
        )
        self.stage2 = nn.Sequential(ResBlock(mid_channels), ResBlock(mid_channels))
        self.down2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.SiLU(),
        )
        self.stage3 = nn.Sequential(ResBlock(mid_channels), ResBlock(mid_channels))
        self.lo_to_hi = nn.Conv2d(mid_channels, map_channels, kernel_size=1, bias=False)
        self.fuse_norm = nn.GroupNorm(8, map_channels)
        self.global_proj = nn.Sequential(
            nn.Linear(mid_channels * 2, global_dim),
            nn.LayerNorm(global_dim),
            nn.SiLU(),
        )

    def forward(self, spatial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (多尺度特征图 f_map: [B, C_map, 50, 50], 全局特征 g_cnn: [B, 128])。"""
        coords = self.coord_grid.expand(spatial.shape[0], -1, -1, -1).to(dtype=spatial.dtype)
        h1 = self.stage1(self.stem(torch.cat([spatial, coords], dim=1)))
        h2 = self.stage2(self.down1(h1))
        h3 = self.stage3(self.down2(h2))
        up = F.interpolate(h3, size=(ROOM_SIZE, ROOM_SIZE), mode="bilinear", align_corners=False)
        f_map = F.silu(self.fuse_norm(h1 + self.lo_to_hi(up)))
        avg_p = h3.mean(dim=(-2, -1))
        max_p = h3.amax(dim=(-2, -1))
        g_cnn = self.global_proj(torch.cat([avg_p, max_p], dim=-1))
        return f_map, g_cnn


class RelativeEntityLayer(nn.Module):
    """带成对相对坐标偏置 (dx, dy, 切比雪夫距, 距离<=1/<=3 指示) 的 Pre-Norm 自注意力层。"""

    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Linear(5, n_heads)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, rel_feat: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D), rel_feat: (B, N, N, 5), pad_mask: (B, N) bool（True 表示填充位）。"""
        bsz, n_slots, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, n_slots, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        bias = self.rel_bias(rel_feat).permute(0, 3, 1, 2)  # (B, H, N, N)
        attn_mask = bias.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e9)
        dp = self.drop.p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        out = out.transpose(1, 2).reshape(bsz, n_slots, self.d_model)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


@dataclass
class StepEncodeResult:
    f_map: torch.Tensor          # (B, 64, 50, 50)
    e_out: torch.Tensor          # (B, N, 128)
    keys: torch.Tensor           # (B, N, 64)
    room_h: torch.Tensor         # (B, 256)
    creep_h: torch.Tensor        # (B, N, 64)


@dataclass
class PolicyState:
    """闭环推理跨 tick 循环记忆：房间 256 维 GRU + 按引擎 object_id 追踪的个体 64 维 GRU。"""

    room_h: torch.Tensor
    creep_h: dict[str, torch.Tensor]

    def reset(self) -> None:
        self.room_h.zero_()
        self.creep_h.clear()


class ScreepsZeroNet(nn.Module):
    """端到端原生 API 策略网络：输出目标级移动指针、工作指针与建筑控制头（寻路缓存显式外置，不含老师 Memory 特征）。"""

    def __init__(
        self,
        map_channels: int = 48,
        ent_dim: int = 128,
        room_gru_dim: int = 256,
        creep_gru_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.ent_dim = ent_dim
        self.room_gru_dim = room_gru_dim
        self.creep_gru_dim = creep_gru_dim
        self.map_channels = map_channels
        self.ent_feat_dim = entity_feature_dim()
        self.glob_feat_dim = global_feature_dim()

        self.spatial_net = SpatialBackbone(
            in_channels=SPATIAL_CHANNELS,
            map_channels=map_channels,
            mid_channels=80,
            global_dim=ent_dim,
        )
        self.ent_proj = nn.Sequential(
            nn.Linear(self.ent_feat_dim + map_channels, ent_dim),
            nn.LayerNorm(ent_dim),
            nn.SiLU(),
        )
        self.ent_layers = nn.ModuleList(
            [RelativeEntityLayer(ent_dim, n_heads, ent_dim * 2, dropout=dropout) for _ in range(n_layers)]
        )

        self.room_in_proj = nn.Sequential(
            nn.Linear(ent_dim + ent_dim + self.glob_feat_dim, room_gru_dim),
            nn.LayerNorm(room_gru_dim),
            nn.SiLU(),
        )
        self.room_gru = nn.GRUCell(room_gru_dim, room_gru_dim)

        self.creep_in_proj = nn.Sequential(
            nn.Linear(ent_dim + room_gru_dim, ent_dim),
            nn.LayerNorm(ent_dim),
            nn.SiLU(),
        )
        self.creep_gru = nn.GRUCell(ent_dim, creep_gru_dim)

        self.heads = ZeroActionHeads(
            ent_dim=ent_dim,
            room_dim=room_gru_dim,
            creep_gru_dim=creep_gru_dim,
            map_channels=map_channels,
            ptr_dim=64,
        )

    def init_room_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, self.room_gru_dim), dtype=torch.float32, device=device)

    def init_creep_hidden(self, batch_size: int, n_slots: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, n_slots, self.creep_gru_dim), dtype=torch.float32, device=device)

    def init_policy_state(self, device: torch.device) -> PolicyState:
        return PolicyState(room_h=self.init_room_hidden(1, device), creep_h={})

    def encode_backbone(
        self,
        spatial: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        entity_xy: torch.Tensor,
        globals_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """单帧（或展平的 B*T）空间主干 + 实体注意力编码。"""
        bsz, n_slots, _ = entities.shape
        f_map, g_cnn = self.spatial_net(spatial)

        # 按实体所在格 (x, y) 精确索引局部 CNN 空间特征。
        xs = entity_xy[..., 0].clamp(0, ROOM_SIZE - 1).to(dtype=torch.long)
        ys = entity_xy[..., 1].clamp(0, ROOM_SIZE - 1).to(dtype=torch.long)
        b_idx = torch.arange(bsz, device=spatial.device).unsqueeze(1).expand(bsz, n_slots)
        local_feat = f_map[b_idx, :, ys, xs]  # (B, N, C_map)

        ent_in = self.ent_proj(torch.cat([entities, local_feat], dim=-1))
        # 构造纯几何相对位置特征 (dx, dy, 切比雪夫距, 距离<=1, 距离<=3)。
        xf = xs.to(dtype=entities.dtype)
        yf = ys.to(dtype=entities.dtype)
        dx = xf.unsqueeze(1) - xf.unsqueeze(2)  # (B, N, N)：target - source
        dy = yf.unsqueeze(1) - yf.unsqueeze(2)
        cheb = torch.maximum(dx.abs(), dy.abs())
        rel_feat = torch.stack(
            [dx / 49.0, dy / 49.0, cheb / 49.0, (cheb <= 1.0).to(dtype=entities.dtype), (cheb <= 3.0).to(dtype=entities.dtype)],
            dim=-1,
        )

        # 若整张图无有效实体，至少放行槽位 0 防 softmax 出 NaN（无 CPU-GPU 同步）。
        pad_mask = ~entity_mask.to(dtype=torch.bool)
        all_pad = pad_mask.all(dim=-1)
        pad_mask = pad_mask.clone()
        pad_mask[:, 0] = pad_mask[:, 0] & (~all_pad)
        e_out = ent_in
        for layer in self.ent_layers:
            e_out = layer(e_out, rel_feat, pad_mask)

        # 掩码均值池化实体摘要。
        em_f = entity_mask.to(dtype=e_out.dtype).unsqueeze(-1)
        e_sum = (e_out * em_f).sum(dim=1)
        e_cnt = em_f.sum(dim=1).clamp(min=1.0)
        e_pool = e_sum / e_cnt

        room_in = self.room_in_proj(torch.cat([g_cnn, e_pool, globals_vec], dim=-1))
        return f_map, e_out, room_in

    def step_recurrence(
        self,
        e_out: torch.Tensor,
        room_in: torch.Tensor,
        prev_room_h: torch.Tensor,
        prev_creep_h_bank: torch.Tensor,
        prev_slot: torch.Tensor,
        my_creep_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        推进单个时间步的双层 GRU 记忆：
        - prev_slot[b, i] >= 0 表示实体槽位 i 的 object_id 与上一 tick 槽位 prev_slot[b, i] 相同；
        - prev_slot[b, i] < 0 表示新出生 creep 或非己方单位，强制从全零隐藏态启动，杜绝跨生命周期串台。
        """
        bsz, n_slots, _ = e_out.shape
        # 双层 GRU 隐藏态与递推强制 float32，防止 bfloat16 跨时间步累积漂移。
        with torch.autocast(device_type=e_out.device.type, enabled=False):
            room_in_f = room_in.float()
            prev_rh_f = prev_room_h.float()
            new_room_h = self.room_gru(room_in_f, prev_rh_f)

            # 按 prev_slot 精确对齐上一帧个体隐藏态；无匹配者置严格全零。
            valid_prev = (prev_slot >= 0) & my_creep_mask
            safe_prev = prev_slot.clamp(min=0, max=n_slots - 1).to(dtype=torch.long)
            b_idx = torch.arange(bsz, device=e_out.device).unsqueeze(1).expand(bsz, n_slots)
            gathered_h = prev_creep_h_bank[b_idx, safe_prev].float()
            gathered_h = gathered_h * valid_prev.to(dtype=torch.float32).unsqueeze(-1)

            room_exp = new_room_h.unsqueeze(1).expand(bsz, n_slots, -1)
            creep_in = self.creep_in_proj(torch.cat([e_out.float(), room_exp], dim=-1))

            # 全槽位静态形状批算个体 GRU 并用掩码清零，避免 MPS 上 bool 稀疏索引触发同步与重编译。
            flat_out = self.creep_gru(
                creep_in.reshape(bsz * n_slots, -1),
                gathered_h.reshape(bsz * n_slots, -1),
            )
            new_creep_h = flat_out.reshape(bsz, n_slots, -1) * my_creep_mask.to(dtype=torch.float32).unsqueeze(-1)
        return new_room_h, new_creep_h

    @torch.no_grad()
    def act_single_tick(
        self,
        snapshot: dict[str, Any],
        obs: EncodedObs,
        masks: ActionMasks,
        state: PolicyState,
        device: torch.device,
        temperature: float = 0.0,
        build_temperature: float | None = None,
        spawn_temperature: float | None = None,
        body_temperature: float = 0.0,
        build_xy_temperature: float = 0.0,
    ) -> StructuredActions:
        """闭环推理：推进双层 GRU 并返回 100% 落在合法掩码内的 StructuredActions。"""
        user_id = snapshot.get("userId", "")
        n_slots = obs.entities.shape[0]
        sp_t = torch.from_numpy(obs.spatial).unsqueeze(0).to(device=device, dtype=torch.float32)
        en_t = torch.from_numpy(obs.entities).unsqueeze(0).to(device=device, dtype=torch.float32)
        em_t = torch.from_numpy(obs.entity_mask).unsqueeze(0).to(device=device, dtype=torch.bool)
        gl_t = torch.from_numpy(obs.globals).unsqueeze(0).to(device=device, dtype=torch.float32)

        xy_np = np.zeros((n_slots, 2), dtype=np.int64)
        for i, meta in enumerate(obs.entity_meta):
            obj = meta["obj"]
            xy_np[i, 0] = int(obj.get("x", 0))
            xy_np[i, 1] = int(obj.get("y", 0))
        xy_t = torch.from_numpy(xy_np).unsqueeze(0).to(device=device, dtype=torch.long)

        f_map, e_out, room_in = self.encode_backbone(sp_t, en_t, em_t, xy_t, gl_t)

        # 按 object_id 严格组装上一帧己方 creep 隐藏态（死亡立即丢弃，新生严格全零）。
        prev_creep_bank = self.init_creep_hidden(1, n_slots, device)
        prev_slot = torch.full((1, n_slots), -1, dtype=torch.long, device=device)
        my_creep_mask = torch.zeros((1, n_slots), dtype=torch.bool, device=device)
        for i, meta in enumerate(obs.entity_meta):
            if meta["kind"] == "creep" and meta["obj"].get("user") == user_id:
                oid = str(meta["obj"]["id"])
                my_creep_mask[0, i] = True
                if oid in state.creep_h:
                    prev_creep_bank[0, i] = state.creep_h[oid].to(device=device)
                    prev_slot[0, i] = i

        new_room_h, new_creep_h = self.step_recurrence(
            e_out, room_in, state.room_h.to(device=device), prev_creep_bank, prev_slot, my_creep_mask
        )
        # 重建字典以立即释放已死亡 creep 的隐藏态，杜绝内存增长与槽位串台。
        next_creep_dict: dict[str, torch.Tensor] = {}
        for i, meta in enumerate(obs.entity_meta):
            if bool(my_creep_mask[0, i].item()):
                oid = str(meta["obj"]["id"])
                next_creep_dict[oid] = new_creep_h[0, i].detach()
        state.room_h = new_room_h.detach()
        state.creep_h = next_creep_dict

        e0 = e_out[0]       # (N, 128)
        rh0 = new_room_h[0] # (256,)
        keys = self.heads.encode_keys(e0)
        actions = StructuredActions()

        t_spawn = temperature if spawn_temperature is None else spawn_temperature
        t_build = temperature if build_temperature is None else build_temperature
        t_body = float(body_temperature)
        t_build_xy = float(build_xy_temperature)

        # 1. 每个己方活跃 creep（目标级移动指针 + 工作动作指针）
        for cid, mt_np in masks.creep_move_target.items():
            idx = obs.entity_id_to_idx.get(cid)
            if idx is None:
                continue
            hc = self.heads.creep_fuse(torch.cat([e0[idx], rh0, new_creep_h[0, idx]], dim=-1))
            mt = sample_from_logits(self.heads.move_target_logits(hc, keys), numpy_mask_to_torch(mt_np, device), temperature)
            wk = sample_from_logits(self.heads.creep_work(hc), numpy_mask_to_torch(masks.creep_work[cid], device), temperature)
            tg_idx: int | None = None
            if work_op_needs_target(wk):
                op_t = torch.tensor(wk, dtype=torch.long, device=device)
                ptr_logits = self.heads.creep_ptr(hc, keys, op_t)
                tg_mask = numpy_mask_to_torch(masks.creep_target[cid][wk], device)
                if bool(tg_mask.any()):
                    tg_idx = sample_from_logits(ptr_logits, tg_mask, temperature)
                else:
                    wk = 0
            actions.creeps[cid] = CreepAction(move_target=mt, work_op=wk, target_idx=tg_idx)

        # 2. 每座己方母巢（触发温度与身体/方向/指针条件温度解耦，防残废体与误回收目标偏移）
        for sid, sop_np in masks.spawn_op.items():
            idx = obs.entity_id_to_idx.get(sid)
            if idx is None:
                continue
            hs = self.heads.struct_fuse(torch.cat([e0[idx], rh0], dim=-1))
            sop = sample_from_logits(self.heads.spawn_op(hs), numpy_mask_to_torch(sop_np, device), t_spawn)
            sa = SpawnAction(spawn_op=sop)
            op_name = ("noop", "createCreep", "renewCreep", "recycleCreep")[sop]
            if op_name == "createCreep":
                body_seq = self.heads.body_decoder.sample_sequence(hs, masks.spawn_energy_available, temperature=t_body)
                sdir = sample_from_logits(self.heads.spawn_dir(hs), numpy_mask_to_torch(masks.spawn_dir[sid], device), t_body)
                if body_seq:
                    sa.body_seq = body_seq
                    sa.spawn_dir = sdir
                else:
                    sa.spawn_op = SPAWN_OP_TO_IDX["noop"]
            elif op_name in ("renewCreep", "recycleCreep"):
                op_t = torch.tensor(sop, dtype=torch.long, device=device)
                ptr_logits = self.heads.spawn_ptr(hs, keys, op_t)
                stg_m = numpy_mask_to_torch(masks.spawn_target[sid][sop], device)
                if bool(stg_m.any()):
                    sa.target_idx = sample_from_logits(ptr_logits, stg_m, t_body)
                else:
                    sa.spawn_op = SPAWN_OP_TO_IDX["noop"]
            actions.spawns[sid] = sa

        # 3. 每座己方塔
        for tid, top_np in masks.tower_op.items():
            idx = obs.entity_id_to_idx.get(tid)
            if idx is None:
                continue
            ht = self.heads.struct_fuse(torch.cat([e0[idx], rh0], dim=-1))
            top = sample_from_logits(self.heads.tower_op(ht), numpy_mask_to_torch(top_np, device), temperature)
            ta = TowerAction(tower_op=top)
            if 1 <= top < len(TOWER_OPS):
                op_t = torch.tensor(top, dtype=torch.long, device=device)
                ptr_logits = self.heads.tower_ptr(ht, keys, op_t)
                ttg_m = numpy_mask_to_torch(masks.tower_target[tid][top], device)
                if bool(ttg_m.any()):
                    ta.target_idx = sample_from_logits(ptr_logits, ttg_m, temperature)
                else:
                    ta.tower_op = 0
            actions.towers[tid] = ta

        # 4. 每座己方 Link（RCL 1～4 无 Link 时零开销跳过）
        for lid, l_np in masks.link_target.items():
            idx = obs.entity_id_to_idx.get(lid)
            if idx is None:
                continue
            hl = self.heads.struct_fuse(torch.cat([e0[idx], rh0], dim=-1))
            ll = self.heads.link_logits(hl, keys)
            actions.links[lid] = sample_from_logits(ll, numpy_mask_to_torch(l_np, device), temperature)

        # 5. 房间全局放工地（类别触发温度与 50×50 选址热力温度解耦） + 拆撤指针
        bt_logits = self.heads.build_head.forward_type(rh0)
        bt = sample_from_logits(bt_logits, numpy_mask_to_torch(masks.build_type, device), t_build)
        if bt > 0:
            xy_maps = self.heads.build_head.forward_xy_maps(f_map, new_room_h)[0, bt - 1]  # (50, 50)
            xy_mask = numpy_mask_to_torch(masks.build_xy[bt], device)
            flat_idx = sample_from_logits(xy_maps.reshape(-1), xy_mask.reshape(-1), t_build_xy)
            by, bx = divmod(flat_idx, ROOM_SIZE)
            if bool(masks.build_xy[bt, by, bx]):
                actions.build_type = bt
                actions.build_xy = (int(bx), int(by))

        rm_logits = self.heads.remove_logits(rh0, keys)
        actions.remove_ptr = sample_from_logits(rm_logits, numpy_mask_to_torch(masks.remove_ptr, device), temperature)
        return actions


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
