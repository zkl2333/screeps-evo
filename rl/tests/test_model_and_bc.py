"""M1 行为克隆逆向反例与边界单测（对应任务书第三节 3 大必过反例）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bridge.paths import packed_traces_dir
from zero.dataset import SequenceChunkDataset, load_shards_from_dir
from zero.heads import BodySeqDecoder, masked_cross_entropy, safe_masked_log_softmax
from zero.learner_bc import compute_bc_loss, export_fp16_checkpoint, load_model_from_checkpoint
from zero.mask import compute_action_masks
from zero.model import ScreepsZeroNet, count_parameters
from zero.obs import encode_observation
from zero.schema import (
    BODY_PARTS,
    MAX_CREEP_SIZE,
    N_MAX_ENTITIES,
    ROOM_SIZE,
    SPATIAL_CHANNELS,
    creep_body_cost,
    entity_feature_dim,
    global_feature_dim,
)


def _plain_terrain() -> str:
    return "0" * (ROOM_SIZE * ROOM_SIZE)


def _make_snapshot(tick: int, creeps: list[dict], energy_avail: int = 300) -> dict:
    return {
        "tick": tick,
        "room": "E1S1",
        "userId": "u1",
        "energyAvailable": energy_avail,
        "energyCapacityAvailable": max(300, energy_avail),
        "controller": {"id": "ctrl1", "x": 20, "y": 20, "user": "u1", "level": 2, "progress": 1000, "progressTotal": 45000},
        "sources": [{"id": "src1", "x": 10, "y": 10, "energy": 3000, "energyCapacity": 3000}],
        "minerals": [],
        "structures": [
            {
                "id": "sp1",
                "type": "spawn",
                "user": "u1",
                "x": 25,
                "y": 25,
                "hits": 5000,
                "hitsMax": 5000,
                "energy": min(300, energy_avail),
                "energyCapacity": 300,
                "spawning": None,
            }
        ],
        "constructionSites": [],
        "creeps": creeps,
        "resources": [],
        "tombstones": [],
        "ruins": [],
    }


def _creep(oid: str, x: int, y: int) -> dict:
    return {
        "id": oid,
        "name": oid,
        "user": "u1",
        "x": x,
        "y": y,
        "hits": 200,
        "hitsMax": 200,
        "energy": 0,
        "storeCapacity": 50,
        "ttl": 1400,
        "fatigue": 0,
        "spawning": False,
        "body": [{"type": "work", "hits": 100}, {"type": "carry", "hits": 50}, {"type": "move", "hits": 50}],
    }


def test_counterexample_1_creep_gru_lifecycle_no_crosstalk():
    """反例 1：c1 死亡、新出生 c3 占用原槽位时，c2 隐藏态精确延续，c3 严格从全零初始化。"""
    torch.manual_seed(0)
    model = ScreepsZeroNet(dropout=0.0)
    model.eval()
    device = torch.device("cpu")
    terrain = _plain_terrain()

    # tick 1：同时存活 c1、c2
    snap1 = _make_snapshot(1, [_creep("c1", 24, 25), _creep("c2", 26, 25)])
    obs1 = encode_observation(snap1, terrain)
    masks1 = compute_action_masks(snap1, terrain, obs1)
    state = model.init_policy_state(device)
    model.act_single_tick(snap1, obs1, masks1, state, device)

    assert set(state.creep_h.keys()) == {"c1", "c2"}
    h_c2_after_t1 = state.creep_h["c2"].clone()
    assert h_c2_after_t1.abs().sum() > 0

    # 验证单步 BPTT 接口：tick 2 中 c3 抢占了原本 c1 的槽位索引。
    n_slots = N_MAX_ENTITIES
    e_out = torch.randn(1, n_slots, model.ent_dim)
    room_in = torch.randn(1, model.room_gru_dim)
    prev_bank = model.init_creep_hidden(1, n_slots, device)
    prev_bank[0, 0] = torch.full((model.creep_gru_dim,), 99.0)  # 模拟已死 c1 的脏隐藏态
    prev_bank[0, 1] = h_c2_after_t1
    prev_slot = torch.full((1, n_slots), -1, dtype=torch.long)
    # 槽位 0 现在是新出生的 c3（prev_slot = -1），槽位 1 仍为 c2（prev_slot = 1）。
    prev_slot[0, 1] = 1
    my_mask = torch.zeros((1, n_slots), dtype=torch.bool)
    my_mask[0, 0] = True
    my_mask[0, 1] = True

    rh_a, ch_a = model.step_recurrence(e_out, room_in, state.room_h, prev_bank, prev_slot, my_mask)

    # 对照组：槽位 0 严格清零。
    prev_bank_clean = prev_bank.clone()
    prev_bank_clean[0, 0].zero_()
    rh_b, ch_b = model.step_recurrence(e_out, room_in, state.room_h, prev_bank_clean, prev_slot, my_mask)

    assert torch.allclose(ch_a[0, 0], ch_b[0, 0], atol=1e-6), "新生 c3 不得继承已死 c1 的任何隐藏态"
    assert torch.allclose(ch_a[0, 1], ch_b[0, 1], atol=1e-6), "存活 c2 须精确延续自身隐藏态"

    # 闭环推理中验证 c1 字典项被立即释放、reset 后与全新策略完全等价。
    snap2 = _make_snapshot(2, [_creep("c3", 24, 25), _creep("c2", 26, 25)])
    obs2 = encode_observation(snap2, terrain)
    masks2 = compute_action_masks(snap2, terrain, obs2)
    model.act_single_tick(snap2, obs2, masks2, state, device)
    assert set(state.creep_h.keys()) == {"c2", "c3"}
    assert "c1" not in state.creep_h

    state.reset()
    assert state.room_h.abs().sum() == 0
    assert len(state.creep_h) == 0


@pytest.mark.parametrize("energy", [50, 100, 300, 550, 800, 1200])
def test_counterexample_2_body_seq_and_extreme_masks_no_nan(energy: int):
    """反例 2：极端能量预算与全掩码边界下无 NaN/Inf，自回归身体合法且绝不超支。"""
    torch.manual_seed(energy)
    device = torch.device("cpu")
    model = ScreepsZeroNet(dropout=0.0)
    model.eval()
    dec: BodySeqDecoder = model.heads.body_decoder

    for temp in (0.0, 0.5, 1.0):
        feat = torch.randn(model.ent_dim)
        seq = dec.sample_sequence(feat, energy_available=energy, temperature=temp)
        parts = [BODY_PARTS[tok - 1] for tok in seq]
        assert 1 <= len(parts) <= MAX_CREEP_SIZE
        assert creep_body_cost(parts) <= energy

    # 全 False 极端掩码下 safe_masked_log_softmax 与 masked_cross_entropy 均不得产生 NaN/Inf。
    logits = torch.randn(3, 10, requires_grad=True)
    all_false = torch.zeros(3, 10, dtype=torch.bool)
    log_p = safe_masked_log_softmax(logits, all_false)
    assert torch.isfinite(log_p).all()
    loss, skipped = masked_cross_entropy(logits, all_false, torch.zeros(3, dtype=torch.long))
    assert skipped == 3
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()

    # 闭环单步采样在极端能量下所有输出 100% 落在合法掩码内。
    snap = _make_snapshot(5, [_creep("c1", 25, 24)], energy_avail=energy)
    obs = encode_observation(snap, _plain_terrain())
    masks = compute_action_masks(snap, _plain_terrain(), obs)
    state = model.init_policy_state(device)
    act = model.act_single_tick(snap, obs, masks, state, device, temperature=0.8)

    for cid, ca in act.creeps.items():
        assert bool(masks.creep_move_target[cid][ca.move_target])
        assert bool(masks.creep_work[cid][ca.work_op])
        if ca.target_idx is not None:
            assert bool(masks.creep_target[cid][ca.work_op, ca.target_idx])
    for sid, sa in act.spawns.items():
        assert bool(masks.spawn_op[sid][sa.spawn_op])
        if sa.spawn_op == 1:
            parts = [BODY_PARTS[tok - 1] for tok in sa.body_seq]
            assert 1 <= len(parts) <= MAX_CREEP_SIZE
            assert creep_body_cost(parts) <= energy
            assert sa.spawn_dir is not None and bool(masks.spawn_dir[sid][sa.spawn_dir])
    assert bool(masks.build_type[act.build_type])
    if act.build_type > 0:
        assert act.build_xy is not None
        bx, by = act.build_xy
        assert bool(masks.build_xy[act.build_type, by, bx])
    assert bool(masks.remove_ptr[act.remove_ptr])


def test_counterexample_3_bc_loss_finite_and_fp16_size():
    """反例 3：合成含异常非法标签批次与真实分片批次均不得炸出 NaN/Inf loss，且 fp16 权重 <= 10MB。"""
    model = ScreepsZeroNet()
    n_params = count_parameters(model)
    assert n_params * 2 <= 10 * 1024 * 1024, f"fp16 模型超过 10MB 限制：{n_params * 2 / 1e6:.2f} MB"

    bsz, seq_len, n_max = 2, 4, N_MAX_ENTITIES
    batch = {
        "step_valid": torch.ones(bsz, seq_len, dtype=torch.bool),
        "spatial": torch.rand(bsz, seq_len, SPATIAL_CHANNELS, ROOM_SIZE, ROOM_SIZE),
        "entities": torch.randn(bsz, seq_len, n_max, entity_feature_dim()),
        "entity_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "entity_xy": torch.zeros(bsz, seq_len, n_max, 2, dtype=torch.long),
        "prev_slot": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "my_creep_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "globals": torch.randn(bsz, seq_len, global_feature_dim()),
        "mc_mt_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mc_mt_mask": torch.zeros(bsz, seq_len, n_max, 1 + n_max, dtype=torch.bool),
        "mc_wk_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mc_wk_mask": torch.zeros(bsz, seq_len, n_max, 14, dtype=torch.bool),
        "mc_pt_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mc_pt_mask": torch.zeros(bsz, seq_len, n_max, n_max, dtype=torch.bool),
        "ms_slot_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "ms_op_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "ms_op_mask": torch.zeros(bsz, seq_len, n_max, 4, dtype=torch.bool),
        "ms_dir_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "ms_dir_mask": torch.zeros(bsz, seq_len, n_max, 8, dtype=torch.bool),
        "ms_pt_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "ms_pt_mask": torch.zeros(bsz, seq_len, n_max, n_max, dtype=torch.bool),
        "ms_has_body": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "ms_body_tok": torch.zeros(bsz, seq_len, n_max, MAX_CREEP_SIZE + 1, dtype=torch.long),
        "ms_body_len": torch.zeros(bsz, seq_len, n_max, dtype=torch.long),
        "ms_body_en": torch.zeros(bsz, seq_len, n_max, dtype=torch.long),
        "mt_slot_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "mt_op_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mt_op_mask": torch.zeros(bsz, seq_len, n_max, 4, dtype=torch.bool),
        "mt_pt_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "mt_pt_mask": torch.zeros(bsz, seq_len, n_max, n_max, dtype=torch.bool),
        "ml_slot_mask": torch.zeros(bsz, seq_len, n_max, dtype=torch.bool),
        "ml_tgt": torch.full((bsz, seq_len, n_max), -1, dtype=torch.long),
        "ml_mask": torch.zeros(bsz, seq_len, n_max, 1 + n_max, dtype=torch.bool),
        "btype_tgt": torch.zeros(bsz, seq_len, dtype=torch.long),
        "btype_mask": torch.zeros(bsz, seq_len, 17, dtype=torch.bool),
        "bxy_idx": torch.full((bsz, seq_len), -1, dtype=torch.long),
        "bxy_mask": torch.zeros(bsz, seq_len, ROOM_SIZE * ROOM_SIZE, dtype=torch.bool),
        "rm_tgt": torch.zeros(bsz, seq_len, dtype=torch.long),
        "rm_mask": torch.zeros(bsz, seq_len, 1 + n_max, dtype=torch.bool),
    }
    # 故意注入一个掩码外非法标签（btype_tgt=1 但 btype_mask[1]=False），校验安全跳过不炸梯度。
    batch["entity_mask"][:, :, 0] = True
    batch["my_creep_mask"][:, :, 0] = True
    batch["mc_mt_tgt"][:, :, 0] = 0
    batch["mc_mt_mask"][:, :, 0, 0] = True
    batch["btype_tgt"][0, 0] = 1
    batch["btype_mask"][:, :, 0] = True
    batch["rm_mask"][:, :, 0] = True

    out = compute_bc_loss(model, batch)
    metrics, skipped = out.to_dicts()
    assert torch.isfinite(out.total)
    assert skipped.get("build_type", 0) == 1
    assert metrics["total"] >= 0.0
    out.total.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"梯度含 NaN/Inf: {name}"

    # 若本地已打包真实老师分片，额外校验真实批次前向标签与掩码 100% 兼容。
    packed_dir = packed_traces_dir()
    if packed_dir.exists() and any(packed_dir.glob("seed_*.npz")):
        shards = load_shards_from_dir(packed_dir, max_seed_exclusive=500)[:1]
        ds = SequenceChunkDataset(shards, seq_len=16, stride=16, oversample_build=0, oversample_spawn=0, oversample_remove=0)
        real_batch = {k: v.unsqueeze(0) for k, v in ds[0].items()}
        real_out = compute_bc_loss(model, real_batch)
        _, real_skipped = real_out.to_dicts()
        assert torch.isfinite(real_out.total)
        assert sum(real_skipped.values()) == 0, f"真实批次出现掩码外标签: {real_skipped}"


def test_fp16_export_and_reload(tmp_path: Path):
    model = ScreepsZeroNet()
    out_p = tmp_path / "m1_bc_best.pt"
    size_b = export_fp16_checkpoint(model, str(out_p), meta={"epoch": 1})
    assert size_b <= 10 * 1024 * 1024
    loaded, meta = load_model_from_checkpoint(str(out_p), torch.device("cpu"))
    assert meta["epoch"] == 1
    assert count_parameters(loaded) == count_parameters(model)
