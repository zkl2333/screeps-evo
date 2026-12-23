"""分头温度解码与整局跨窗 Stateful TBPTT 的 3 项逆向反例/不变量回归单测。"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from bridge.paths import packed_traces_dir
from zero.augment import apply_d4_to_chunk
from zero.dataset import EpisodeShard, StatefulStreamBatcher, slice_episode_chunk
from zero.learner_bc import compute_bc_loss
from zero.mask import compute_action_masks
from zero.model import ScreepsZeroNet
from zero.obs import encode_observation
from zero.schema import N_MAX_ENTITIES, ROOM_SIZE, STRUCTURE_TO_IDX


def _seed_path(name: str = "seed_11.npz") -> Path:
    return packed_traces_dir() / name


def _find_window_with_creep_turnover(shard: EpisodeShard, seq_len: int = 32) -> int:
    """在真实分片中查找后半段首帧 dt==T 同时存在「存活延续(槽位可迁移)与新生或死亡」的起点。"""
    d = shard.data
    limit = shard.num_ticks - 2 * seq_len
    fallback = 0
    for st in range(1, max(2, limit), 4):
        mid = st + seq_len
        e0, e1 = int(d["ent_ptr"][mid]), int(d["ent_ptr"][mid + 1])
        prevs = d["ent_prev"][e0:e1]
        #ent_role 第 0 位为 ROLE_MY_CREEP（见 zero/packer.py）。
        my_c = (d["ent_role"][e0:e1] & 1) != 0
        if not np.any(my_c):
            continue
        p_c = prevs[my_c]
        has_cont = np.any(p_c >= 0)
        has_new = np.any(p_c < 0)
        has_shift = np.any((p_c >= 0) & (p_c != np.nonzero(my_c)[0]))
        if has_cont and (has_new or has_shift):
            return st
        if has_cont and fallback == 0:
            fallback = st
    return fallback


def _to_batch_dict(chunks: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.stack([c[k] for c in chunks], axis=0)) for k in chunks[0]}


def test_stateful_cross_window_equivalence_fp32():
    """不变量 1：单窗 2T 后半段 [T, 2T) 的隐藏态与 fp32 loss 必须与跨窗传递 (keep_first_prev=True) 误差 < 1e-6。"""
    path = _seed_path("seed_11.npz")
    if not path.exists():
        pytest.skip("本地缺少 data/traces/packed/seed_11.npz")
    shard = EpisodeShard.load(path)
    seq_len = 32
    start = _find_window_with_creep_turnover(shard, seq_len)

    full_2t = _to_batch_dict([slice_episode_chunk(shard, start, 2 * seq_len, keep_first_prev=False)])
    win_a = _to_batch_dict([slice_episode_chunk(shard, start, seq_len, keep_first_prev=False)])
    win_b = _to_batch_dict([slice_episode_chunk(shard, start + seq_len, seq_len, keep_first_prev=True)])
    # 断言续窗首帧确有存活 creep 携带 prev_slot >= 0，避免退化为平凡全 -1 测试。
    assert bool((win_b["prev_slot"][0, 0] >= 0).any()), "续窗首帧未出现延续 creep"

    torch.manual_seed(7)
    model = ScreepsZeroNet(dropout=0.0).eval()

    # 1. 一次跑 2T，提取后半段 [T, 2T) 的损失与末帧隐藏态。
    with torch.no_grad():
        out_full = compute_bc_loss(model, full_2t, use_amp=False)
        half_b = {k: v[:, seq_len:] for k, v in full_2t.items()}
        # 直接用单步前向得到 t=T-1 的隐藏态作为参考对比（避免重复展开）。
        out_a = compute_bc_loss(model, win_a, use_amp=False)
        out_b_stateful = compute_bc_loss(
            model,
            win_b,
            use_amp=False,
            init_room_h=out_a.last_room_h,
            init_creep_h=out_a.last_creep_h,
            reset_mask=torch.tensor([False]),
        )
        # 用单窗 2T 末帧隐藏态对比跨窗末帧隐藏态（严格 < 1e-6）。
        assert torch.max(torch.abs(out_full.last_room_h - out_b_stateful.last_room_h)).item() < 1e-6
        assert torch.max(torch.abs(out_full.last_creep_h - out_b_stateful.last_creep_h)).item() < 1e-6

        # 额外校验后半段切片 loss 与跨窗 loss 严格一致：将 out_a 隐藏态传入 half_b（其首帧已含真实 prev_slot）。
        assert bool((half_b["prev_slot"][0, 0] >= 0).any())
        out_half_ref = compute_bc_loss(
            model,
            half_b,
            use_amp=False,
            init_room_h=out_a.last_room_h,
            init_creep_h=out_a.last_creep_h,
            reset_mask=torch.tensor([False]),
        )
        assert torch.max(torch.abs(out_half_ref.loss_vec - out_b_stateful.loss_vec)).item() < 1e-6
        # 反证：若错误地清零或丢失首帧 prev_slot，末帧隐藏态必产生明显差异。
        out_b_broken = compute_bc_loss(model, _to_batch_dict([slice_episode_chunk(shard, start + seq_len, seq_len, keep_first_prev=False)]), use_amp=False)
        diff_broken = torch.max(torch.abs(out_b_stateful.last_creep_h - out_b_broken.last_creep_h)).item()
        assert diff_broken > 1e-5, f"断 prev_slot 对照组差异应显著高于 1e-6 等价容差: {diff_broken}"


def test_reset_mask_isolates_parallel_streams_and_d4_stays_fixed_per_episode():
    """不变量 2：B=2 并行流中仅 reset 一路时，重置路零残留、连续路零污染；且 D4 sym_id 在同一局内恒定。"""
    p1 = _seed_path("seed_11.npz")
    p2 = _seed_path("seed_12.npz")
    if not (p1.exists() and p2.exists()):
        pytest.skip("本地缺少 seed_11.npz / seed_12.npz")
    sh1, sh2 = EpisodeShard.load(p1), EpisodeShard.load(p2)
    seq_len = 16
    st2 = _find_window_with_creep_turnover(sh2, seq_len)

    torch.manual_seed(13)
    model = ScreepsZeroNet(dropout=0.0).eval()
    with torch.no_grad():
        # 构造非零历史隐藏态
        dirty_r = torch.randn(2, model.room_gru_dim)
        dirty_c = torch.randn(2, N_MAX_ENTITIES, model.creep_gru_dim)

        c0 = slice_episode_chunk(sh1, 0, seq_len, keep_first_prev=False)
        c1 = slice_episode_chunk(sh2, st2 + seq_len, seq_len, keep_first_prev=True)
        # 故意在待重置流 0 的首帧写入脏 prev_slot，验证 reset_mask 强制清零不串台。
        c0_dirty = dict(c0)
        c0_dirty["prev_slot"] = c0["prev_slot"].copy()
        c0_dirty["prev_slot"][0, :5] = 0

        batch = _to_batch_dict([c0_dirty, c1])
        out_mix = compute_bc_loss(
            model, batch, use_amp=False,
            init_room_h=dirty_r, init_creep_h=dirty_c,
            reset_mask=torch.tensor([True, False]),
        )
        # 流 0 单独干净启动对比
        out_0 = compute_bc_loss(model, _to_batch_dict([c0]), use_amp=False)
        # 流 1 单独连续推进对比
        out_1 = compute_bc_loss(
            model, _to_batch_dict([c1]), use_amp=False,
            init_room_h=dirty_r[1:2], init_creep_h=dirty_c[1:2],
            reset_mask=torch.tensor([False]),
        )
        assert torch.max(torch.abs(out_mix.last_room_h[0:1] - out_0.last_room_h)).item() < 1e-6
        assert torch.max(torch.abs(out_mix.last_creep_h[0:1] - out_0.last_creep_h)).item() < 1e-6
        assert torch.max(torch.abs(out_mix.last_room_h[1:2] - out_1.last_room_h)).item() < 1e-6
        assert torch.max(torch.abs(out_mix.last_creep_h[1:2] - out_1.last_creep_h)).item() < 1e-6

    # 验证 StatefulStreamBatcher 在同一局推进期间锁定 D4 sym_id，切换新局时触发 reset_mask=True。
    batcher = StatefulStreamBatcher([sh1, sh2], batch_size=2, seq_len=16, augment_d4=True, seed=99)
    b1 = next(iter(batcher))
    assert b1["reset_mask"].tolist() == [True, True]
    syms_ep = list(batcher._stream_sym)
    b2 = batcher.next_batch()
    if not bool(b2["reset_mask"][0]):
        assert batcher._stream_sym[0] == syms_ep[0]
    if not bool(b2["reset_mask"][1]):
        assert batcher._stream_sym[1] == syms_ep[1]


def test_decoupled_temperatures_keep_body_and_build_xy_deterministic():
    """不变量 3：触发温度 > 0 而条件参数温度 = 0.0 时，身体序列、出生方向、母巢指针与 50×50 工地坐标严格确定性。"""
    device = torch.device("cpu")
    torch.manual_seed(21)
    model = ScreepsZeroNet(dropout=0.0).eval()
    terrain = "0" * (ROOM_SIZE * ROOM_SIZE)
    snap = {
        "userId": "u1",
        "tick": 100,
        "energyAvailable": 300,
        "energyCapacityAvailable": 300,
        "controller": {"id": "ctrl1", "x": 25, "y": 15, "level": 2, "progress": 10, "progressTotal": 45000, "user": "u1"},
        "sources": [{"id": "src1", "x": 15, "y": 25, "energy": 3000, "energyCapacity": 3000}],
        "structures": [
            {"id": "sp1", "type": "spawn", "user": "u1", "x": 25, "y": 25, "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300},
        ],
        "creeps": [
            {"id": "c1", "user": "u1", "x": 25, "y": 24, "hits": 100, "hitsMax": 100, "energy": 0, "storeCapacity": 50, "ttl": 1000, "body": [{"type": "move", "hits": 100}, {"type": "work", "hits": 100}]},
        ],
        "constructionSites": [],
        "resources": [],
        "tombstones": [],
        "ruins": [],
        "minerals": [],
    }
    obs = encode_observation(snap, terrain)
    masks = compute_action_masks(snap, terrain, obs)

    # 强制让 spawn_op 与 build_type logits 偏向 createCreep / extension，确保每次触发后校验条件参数完全一致。
    with torch.no_grad():
        model.heads.spawn_op.bias.zero_()
        model.heads.spawn_op.bias[1] = 2.0
        model.heads.build_head.type_head[-1].bias.zero_()
        model.heads.build_head.type_head[-1].bias[1 + STRUCTURE_TO_IDX["extension"]] = 2.0

    bodies = set()
    sdirs = set()
    bxys_by_type: dict[int, set[tuple[int, int]]] = {}
    sptrs_by_op: dict[int, set[int | None]] = {}
    for rng_seed in range(25):
        torch.manual_seed(rng_seed)
        state = model.init_policy_state(device)
        act = model.act_single_tick(
            snap, obs, masks, state, device,
            temperature=0.0,
            spawn_temperature=1.0,
            build_temperature=1.0,
            body_temperature=0.0,
            build_xy_temperature=0.0,
        )
        sa = act.spawns["sp1"]
        if sa.spawn_op == 1:
            bodies.add(tuple(sa.body_seq or ()))
            sdirs.add(sa.spawn_dir)
        elif sa.spawn_op in (2, 3):
            sptrs_by_op.setdefault(sa.spawn_op, set()).add(sa.target_idx)
        if act.build_type > 0 and act.build_xy is not None:
            bxys_by_type.setdefault(act.build_type, set()).add(act.build_xy)

    assert len(bodies) == 1, f"body_temperature=0.0 下出现非确定性身体: {bodies}"
    assert len(sdirs) == 1, f"body_temperature=0.0 下出现非确定性出生方向: {sdirs}"
    assert len(bxys_by_type) >= 1
    for bt, coords in bxys_by_type.items():
        assert len(coords) == 1, f"build_xy_temperature=0.0 下 build_type={bt} 出现非确定性坐标: {coords}"
    for sop, ptrs in sptrs_by_op.items():
        assert len(ptrs) == 1, f"body_temperature=0.0 下 spawn_op={sop} 出现非确定性目标指针: {ptrs}"
