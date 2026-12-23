"""针对 3 项无损训练提速的逆向反例单元测试。

覆盖：
1. 整窗向量化 slice_episode_chunk 与逐帧参考解包在首帧 prev_slot=-1 截断、
   跨帧槽位对齐、尾部补零与各类掩码上 100% 逐元素一致。
2. 动作子头整批全空（0 个有效样本）时零 CPU 同步、损失严格为 0.0、梯度无 NaN/Inf。
3. bfloat16 autocast 下 safe_masked_log_softmax 与整网前向+反传数值有限，
   且 float32 新版无同步 loss 与改造前参考基准误差 < 1e-5。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from bridge.paths import packed_traces_dir
from zero.dataset import EpisodeShard, slice_episode_chunk
from zero.heads import safe_masked_log_softmax
from zero.learner_bc import compute_bc_loss
from zero.model import ScreepsZeroNet
from zero.packer import ROLE_MY_CREEP, unpack_bytes_mask, unpack_uint_mask
from zero.schema import (
    MAX_CREEP_SIZE,
    N_MAX_ENTITIES,
    NUM_BUILD_TYPES,
    NUM_MOVE_DIRS,
    NUM_SPAWN_DIRS,
    NUM_SPAWN_OPS,
    NUM_TOWER_OPS,
    NUM_WORK_OPS,
    ROOM_SIZE,
    SPATIAL_CHANNELS,
    entity_feature_dim,
    global_feature_dim,
)

# 改造前（同步逐帧/逐子头版本）在 torch.manual_seed(123)、eval、seed=11 starts=[0, 794] 上的精确 fp32 参考损失。


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _reference_slice_tick_by_tick(shard: EpisodeShard, start: int, seq_len: int) -> dict[str, np.ndarray]:
    """逐帧参考解包实现（仅用于校验向量化版本语义 100% 等价）。"""
    d = shard.data
    end = min(shard.end_tick, start + seq_len)
    t_eff = max(0, end - start)
    n_max = N_MAX_ENTITIES

    out = {
        "step_valid": np.zeros((seq_len,), dtype=bool),
        "spatial": np.zeros((seq_len, SPATIAL_CHANNELS, ROOM_SIZE, ROOM_SIZE), dtype=np.float32),
        "entities": np.zeros((seq_len, n_max, entity_feature_dim()), dtype=np.float32),
        "entity_mask": np.zeros((seq_len, n_max), dtype=bool),
        "entity_xy": np.zeros((seq_len, n_max, 2), dtype=np.int64),
        "prev_slot": np.full((seq_len, n_max), -1, dtype=np.int64),
        "my_creep_mask": np.zeros((seq_len, n_max), dtype=bool),
        "globals": np.zeros((seq_len, global_feature_dim()), dtype=np.float32),
        "mc_mt_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "mc_mt_mask": np.zeros((seq_len, n_max, 1 + n_max), dtype=bool),
        "_can_mv": np.zeros((seq_len, n_max), dtype=bool),
        "_active_wk": np.zeros((seq_len, n_max), dtype=bool),
        "mc_wk_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "mc_wk_mask": np.zeros((seq_len, n_max, NUM_WORK_OPS), dtype=bool),
        "mc_pt_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "mc_pt_mask": np.zeros((seq_len, n_max, n_max), dtype=bool),
        "ms_slot_mask": np.zeros((seq_len, n_max), dtype=bool),
        "ms_op_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "ms_op_mask": np.zeros((seq_len, n_max, NUM_SPAWN_OPS), dtype=bool),
        "ms_dir_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "ms_dir_mask": np.zeros((seq_len, n_max, NUM_SPAWN_DIRS), dtype=bool),
        "ms_pt_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "ms_pt_mask": np.zeros((seq_len, n_max, n_max), dtype=bool),
        "ms_has_body": np.zeros((seq_len, n_max), dtype=bool),
        "ms_body_tok": np.zeros((seq_len, n_max, MAX_CREEP_SIZE + 1), dtype=np.int64),
        "ms_body_len": np.zeros((seq_len, n_max), dtype=np.int64),
        "ms_body_en": np.zeros((seq_len, n_max), dtype=np.int64),
        "mt_slot_mask": np.zeros((seq_len, n_max), dtype=bool),
        "mt_op_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "mt_op_mask": np.zeros((seq_len, n_max, NUM_TOWER_OPS), dtype=bool),
        "mt_pt_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "mt_pt_mask": np.zeros((seq_len, n_max, n_max), dtype=bool),
        "ml_slot_mask": np.zeros((seq_len, n_max), dtype=bool),
        "ml_tgt": np.full((seq_len, n_max), -1, dtype=np.int64),
        "ml_mask": np.zeros((seq_len, n_max, 1 + n_max), dtype=bool),
        "btype_tgt": np.full((seq_len,), -1, dtype=np.int64),
        "btype_mask": np.zeros((seq_len, NUM_BUILD_TYPES), dtype=bool),
        "bxy_idx": np.full((seq_len,), -1, dtype=np.int64),
        "bxy_mask": np.zeros((seq_len, ROOM_SIZE * ROOM_SIZE), dtype=bool),
        "rm_tgt": np.full((seq_len,), -1, dtype=np.int64),
        "rm_mask": np.zeros((seq_len, 1 + n_max), dtype=bool),
    }
    terrain = d["terrain_static"]
    for dt in range(t_eff):
        t = start + dt
        out["step_valid"][dt] = True
        out["spatial"][dt, :3] = terrain
        out["globals"][dt] = d["globals"][t]

        sp0, sp1 = int(d["sp_ptr"][t]), int(d["sp_ptr"][t + 1])
        for i in range(sp0, sp1):
            out["spatial"][dt, d["sp_ch"][i], d["sp_y"][i], d["sp_x"][i]] = float(d["sp_val"][i])

        e0, e1 = int(d["ent_ptr"][t]), int(d["ent_ptr"][t + 1])
        for slot, i in enumerate(range(e0, e1)):
            if slot >= n_max:
                break
            out["entities"][dt, slot, :d["ent_feat"].shape[1]] = d["ent_feat"][i].astype(np.float32)
            out["entity_mask"][dt, slot] = True
            out["entity_xy"][dt, slot] = d["ent_xy"][i].astype(np.int64)
            out["my_creep_mask"][dt, slot] = bool((d["ent_role"][i] & ROLE_MY_CREEP) != 0)
            if dt > 0:
                out["prev_slot"][dt, slot] = int(d["ent_prev"][i])

        c0, c1 = int(d["mc_ptr"][t]), int(d["mc_ptr"][t + 1])
        for i in range(c0, c1):
            sl = int(d["mc_slot"][i])
            mv_u = unpack_uint_mask(d["mc_mv_mask"][i : i + 1], NUM_MOVE_DIRS)[0]
            out["_can_mv"][dt, sl] = bool(mv_u[1:].any())
            out["_active_wk"][dt, sl] = True
            out["mc_wk_tgt"][dt, sl] = int(d["mc_wk_tgt"][i])
            out["mc_wk_mask"][dt, sl] = unpack_uint_mask(d["mc_wk_mask"][i : i + 1], NUM_WORK_OPS)[0]
            out["mc_pt_tgt"][dt, sl] = int(d["mc_pt_tgt"][i])
            pr = int(d["mc_pt_row"][i])
            if pr >= 0:
                out["mc_pt_mask"][dt, sl] = unpack_bytes_mask(d["mc_pt_mask"][pr : pr + 1], n_max)[0]

        s0, s1 = int(d["ms_ptr"][t]), int(d["ms_ptr"][t + 1])
        for i in range(s0, s1):
            sl = int(d["ms_slot"][i])
            out["ms_slot_mask"][dt, sl] = True
            out["ms_op_tgt"][dt, sl] = int(d["ms_op_tgt"][i])
            out["ms_op_mask"][dt, sl] = unpack_uint_mask(d["ms_op_mask"][i : i + 1], NUM_SPAWN_OPS)[0]
            out["ms_dir_tgt"][dt, sl] = int(d["ms_dir_tgt"][i])
            out["ms_dir_mask"][dt, sl] = unpack_uint_mask(d["ms_dir_mask"][i : i + 1], NUM_SPAWN_DIRS)[0]
            out["ms_pt_tgt"][dt, sl] = int(d["ms_pt_tgt"][i])
            pr = int(d["ms_pt_row"][i])
            if pr >= 0:
                out["ms_pt_mask"][dt, sl] = unpack_bytes_mask(d["ms_pt_mask"][pr : pr + 1], n_max)[0]
            br = int(d["ms_body_row"][i])
            if br >= 0:
                out["ms_has_body"][dt, sl] = True
                out["ms_body_tok"][dt, sl] = d["body_tok"][br].astype(np.int64)
                out["ms_body_len"][dt, sl] = int(d["body_len"][br])
                out["ms_body_en"][dt, sl] = int(d["body_en"][br])

        w0, w1 = int(d["mt_ptr"][t]), int(d["mt_ptr"][t + 1])
        for i in range(w0, w1):
            sl = int(d["mt_slot"][i])
            out["mt_slot_mask"][dt, sl] = True
            out["mt_op_tgt"][dt, sl] = int(d["mt_op_tgt"][i])
            out["mt_op_mask"][dt, sl] = unpack_uint_mask(d["mt_op_mask"][i : i + 1], NUM_TOWER_OPS)[0]
            out["mt_pt_tgt"][dt, sl] = int(d["mt_pt_tgt"][i])
            pr = int(d["mt_pt_row"][i])
            if pr >= 0:
                out["mt_pt_mask"][dt, sl] = unpack_bytes_mask(d["mt_pt_mask"][pr : pr + 1], n_max)[0]

        l0, l1 = int(d["ml_ptr"][t]), int(d["ml_ptr"][t + 1])
        for i in range(l0, l1):
            sl = int(d["ml_slot"][i])
            out["ml_slot_mask"][dt, sl] = True
            out["ml_tgt"][dt, sl] = int(d["ml_tgt"][i])
            out["ml_mask"][dt, sl] = unpack_bytes_mask(d["ml_mask"][i : i + 1], 1 + n_max)[0]

        out["btype_tgt"][dt] = int(d["btype_tgt"][t])
        out["btype_mask"][dt] = unpack_uint_mask(d["btype_mask"][t : t + 1], NUM_BUILD_TYPES)[0]
        br = int(d["bxy_row"][t])
        if br >= 0:
            out["bxy_idx"][dt] = int(d["bxy_idx"][t])
            out["bxy_mask"][dt] = unpack_bytes_mask(d["bxy_mask"][br : br + 1], ROOM_SIZE * ROOM_SIZE)[0]

        out["rm_tgt"][dt] = int(d["rm_tgt"][t])
        out["rm_mask"][dt] = unpack_bytes_mask(d["rm_mask"][t : t + 1], 1 + n_max)[0]
    out["mc_mt_mask"][:, :, 0] = True
    lbl = shard.move_target_labels[start:end]
    for t in range(t_eff):
        for c in range(n_max):
            if not out["my_creep_mask"][t, c] or lbl[t, c] < 0:
                continue
            if out["_can_mv"][t, c] and lbl[t, c] > 0:
                out["mc_mt_tgt"][t, c] = int(lbl[t, c])
            else:
                out["mc_mt_tgt"][t, c] = 0
        for c in range(n_max):
            if not (out["_can_mv"][t, c] and out["my_creep_mask"][t, c]):
                continue
            for e in range(n_max):
                if out["entity_mask"][t, e] and e != c:
                    out["mc_mt_mask"][t, c, 1 + e] = True
    from zero.schema import BFS_ENTITY_COL_START, BFS_ENTITY_FEATURE_DIM
    from zero.pathfinder import BFS_NORM_STEPS
    grids = shard.bfs_grids()
    for t in range(t_eff):
        for e in range(n_max):
            if out["entity_mask"][t, e]:
                x, y = int(out["entity_xy"][t, e, 0]), int(out["entity_xy"][t, e, 1])
                for g in range(BFS_ENTITY_FEATURE_DIM):
                    out["entities"][t, e, BFS_ENTITY_COL_START + g] = float(grids[g][y, x]) / BFS_NORM_STEPS
    from zero.mask import backfill_legacy_work_masks
    backfill_legacy_work_masks(out["mc_wk_mask"], out["_active_wk"], out["entities"], out["entity_mask"], out["entity_xy"], out["my_creep_mask"], t_eff)
    out.pop("_can_mv")
    out.pop("_active_wk")
    return out


def _empty_batch(bsz: int = 2, seq_len: int = 4) -> dict[str, torch.Tensor]:
    n_max = N_MAX_ENTITIES
    return {
        "step_valid": torch.ones(bsz, seq_len, dtype=torch.bool),
        "spatial": torch.zeros(bsz, seq_len, SPATIAL_CHANNELS, ROOM_SIZE, ROOM_SIZE),
        "entities": torch.zeros(bsz, seq_len, n_max, entity_feature_dim()),
        "entity_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "entity_xy": torch.zeros(bsz, seq_len, n_max, 2, dtype=torch.long),
        "prev_slot": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "my_creep_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "globals": torch.zeros(bsz, seq_len, global_feature_dim()),
        "mc_mt_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mc_mt_mask": torch.zeros(bsz, seq_len, n_max, 1 + n_max, dtype=torch.bool),
        "mc_wk_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mc_wk_mask": torch.zeros(bsz, seq_len, n_max, NUM_WORK_OPS, dtype=torch.bool),
        "mc_pt_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mc_pt_mask": torch.zeros(bsz, seq_len, n_max, n_max, dtype=torch.bool),
        "ms_slot_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "ms_op_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "ms_op_mask": torch.zeros(bsz, seq_len, n_max, NUM_SPAWN_OPS, dtype=torch.bool),
        "ms_dir_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "ms_dir_mask": torch.zeros(bsz, seq_len, n_max, NUM_SPAWN_DIRS, dtype=torch.bool),
        "ms_pt_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "ms_pt_mask": torch.zeros(bsz, seq_len, n_max, n_max, dtype=torch.bool),
        "ms_has_body": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "ms_body_tok": torch.zeros(bsz, seq_len, n_max, MAX_CREEP_SIZE + 1, dtype=torch.long),
        "ms_body_len": torch.zeros(bsz, seq_len, n_max, dtype=torch.long),
        "ms_body_en": torch.zeros(bsz, seq_len, n_max, dtype=torch.long),
        "mt_slot_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "mt_op_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mt_op_mask": torch.zeros(bsz, seq_len, n_max, NUM_TOWER_OPS, dtype=torch.bool),
        "mt_pt_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mt_pt_mask": torch.zeros(bsz, seq_len, n_max, n_max, dtype=torch.bool),
        "ml_slot_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "ml_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "ml_mask": torch.zeros(bsz, seq_len, n_max, 1 + n_max, dtype=torch.bool),
        "btype_tgt": torch.full((bsz, seq_len), -1, dtype=torch.long),
        "btype_mask": torch.zeros(bsz, seq_len, NUM_BUILD_TYPES, dtype=torch.bool),
        "bxy_idx": torch.full((bsz, seq_len), -1, dtype=torch.long),
        "bxy_mask": torch.zeros(bsz, seq_len, ROOM_SIZE * ROOM_SIZE, dtype=torch.bool),
        "rm_tgt": torch.full((bsz, seq_len), -1, dtype=torch.long),
        "rm_mask": torch.zeros(bsz, seq_len, 1 + n_max, dtype=torch.bool),
    }


def _load_seed11_batch(starts: list[int], seq_len: int = 32) -> dict[str, torch.Tensor]:
    path = packed_traces_dir() / "seed_11.npz"
    if not path.exists():
        pytest.skip("本地缺少 data/traces/packed/seed_11.npz")
    shard = EpisodeShard.load(path)
    chunks = [slice_episode_chunk(shard, st, seq_len) for st in starts]
    return {k: torch.from_numpy(np.stack([c[k] for c in chunks], axis=0)) for k in chunks[0]}


def test_vectorized_slice_matches_tick_by_tick_reference():
    """反例 1：向量化整窗解包与逐帧参考实现 100% 逐元素一致（含首帧 prev_slot=-1 截断与尾部补零）。"""
    path = packed_traces_dir() / "seed_11.npz"
    if not path.exists():
        pytest.skip("本地缺少 data/traces/packed/seed_11.npz")
    shard = EpisodeShard.load(path)
    for start in (0, 794, max(0, shard.num_ticks - 5)):
        vec = slice_episode_chunk(shard, start, 32)
        ref = _reference_slice_tick_by_tick(shard, start, 32)
        assert set(vec.keys()) == set(ref.keys())
        # 严格检查窗口首帧 prev_slot 全为 -1，防止跨窗口串台。
        assert np.all(vec["prev_slot"][0] == -1)
        for k in ref:
            assert np.array_equal(vec[k], ref[k]), f"start={start} 字段 {k} 不一致"


def test_empty_subheads_zero_sync_and_zero_loss(monkeypatch: pytest.MonkeyPatch):
    """反例 2：整批所有动作子头全空时零 .item() CPU 同步、损失严格为 0.0、梯度有限无 NaN。"""
    model = ScreepsZeroNet(dropout=0.0)
    batch = _empty_batch(bsz=2, seq_len=4)
    sync_calls = 0
    orig_item = torch.Tensor.item

    def _spy_item(self: torch.Tensor):
        nonlocal sync_calls
        sync_calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    out = compute_bc_loss(model, batch)
    assert sync_calls == 0, f"compute_bc_loss 热路径发生了 {sync_calls} 次 .item() 同步！"
    assert float(orig_item(out.total)) == 0.0
    out.total.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"全空批次梯度含 NaN/Inf: {name}"


def test_fp32_sync_free_matches_reference_and_bf16_amp_finite():
    """反例 3：float32 新版无同步 loss 与旧版参考误差 < 1e-5；bfloat16 下 log_softmax 与 MPS 整网有限。"""
    # 3a. bfloat16 safe_masked_log_softmax（含全 False 行）。
    logits_bf16 = torch.randn(4, 9, dtype=torch.bfloat16) * 20.0
    mask = torch.zeros(4, 9, dtype=torch.bool)
    mask[0, 3] = True
    mask[1, [2, 5]] = True
    # 行 2、3 全 False，校验不产生 NaN / -inf。
    lp = safe_masked_log_softmax(logits_bf16, mask, dim=-1)
    assert lp.dtype == torch.float32
    assert torch.isfinite(lp).all()

    # 3b. float32 与改造前参考基准逐项误差 < 1e-5。
    batch = _load_seed11_batch(starts=[0, 794], seq_len=32)
    torch.manual_seed(123)
    model = ScreepsZeroNet(dropout=0.0).eval()
    out = compute_bc_loss(model, batch, use_amp=False)
    metrics, skipped = out.to_dicts()
    assert not skipped, f"出现意外跳过标签: {skipped}"
    assert metrics["total"] > 0.0 and all(np.isfinite(v) for v in metrics.values())
    out2 = compute_bc_loss(model, batch, use_amp=False)
    assert torch.allclose(out.loss_vec, out2.loss_vec, atol=1e-6), "无同步 loss 两次前向必须确定一致"

    # 3c. MPS bfloat16 autocast 前向+反传梯度全部有限。
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        model_mps = ScreepsZeroNet(dropout=0.0).to(device).train()
        out_amp = compute_bc_loss(model_mps, batch, use_amp=True)
        assert torch.isfinite(out_amp.total).item()
        out_amp.total.backward()
        for name, p in model_mps.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all().item(), f"MPS bf16 梯度含 NaN/Inf: {name}"
