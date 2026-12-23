"""Gate ④ 单图过拟合根因修复的行为回归测试（先败后通，不锁私有常量字面值）。"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from bridge.paths import packed_traces_dir
from zero.dataset import EpisodeShard, StatefulStreamBatcher, slice_episode_chunk
from zero.heads import BodySeqDecoder
from zero.model import ScreepsZeroNet
from zero.rollout import evaluate_single_seed
from zero.schema import BODY_PART_TO_IDX, BODY_PARTS, MAX_CREEP_SIZE, MAX_TICKS


RL_ROOT = Path(__file__).resolve().parents[1]


def _teacher_body_targets() -> tuple[torch.Tensor, torch.Tensor, list[list[str]]]:
    bodies = [["carry", "move", "carry", "move"], ["work", "work", "move"]]
    tok = torch.zeros((len(bodies), MAX_CREEP_SIZE + 1), dtype=torch.long)
    lens = torch.zeros((len(bodies),), dtype=torch.long)
    for r, parts in enumerate(bodies):
        for i, p in enumerate(parts):
            tok[r, i] = BODY_PART_TO_IDX[p] + 1
        lens[r] = len(parts) + 1
    return tok, lens, bodies


def test_body_decoder_budget_conditioning_learns_200_vs_250_quickly() -> None:
    """同一上下文下，解码器应在少量梯度步内按精确可用能量区分 CMCM(200) 与 WWM(250)，不吐出 WW。"""
    tok, lens, expected = _teacher_body_targets()
    feat = torch.zeros((2, 128), dtype=torch.float32)
    budgets = torch.tensor([200, 250], dtype=torch.long)
    max_steps = 60

    for seed in (10, 11, 12):
        torch.manual_seed(seed)
        dec = BodySeqDecoder(hidden_in_dim=128, dec_dim=64, emb_dim=32)
        opt = torch.optim.Adam(dec.parameters(), lr=3e-3)
        solved_step = None
        for step in range(max_steps):
            opt.zero_grad(set_to_none=True)
            loss, _ = dec.forward_teacher(
                feat, tok, lens, budgets, valid_rows=torch.tensor([True, True])
            )
            loss.backward()
            opt.step()
            got = [
                [BODY_PARTS[t - 1] for t in dec.sample_sequence(feat[r], int(budgets[r]), temperature=0.0)]
                for r in range(2)
            ]
            if got == expected:
                solved_step = step + 1
                break
        assert solved_step is not None, f"seed={seed} 在 {max_steps} 步内未学会按能量预算区分身体（200 易塌缩成 WW）"


def test_stateful_batcher_staggers_single_shard_lanes_and_preserves_reset_continuity() -> None:
    """单分片且 B>1 时不得让 B 路从同一帧锁步复制；各流相位错开，跨窗连续，整局回绕才重置。"""
    p = packed_traces_dir() / "seed_25.npz"
    if not p.exists():
        import pytest
        pytest.skip("本地缺少 seed_25.npz")

    shard = EpisodeShard.load(p)
    seq_len = 32
    bsz = 4
    batcher = StatefulStreamBatcher([shard], batch_size=bsz, seq_len=seq_len, augment_d4=False, seed=7)

    b1 = batcher.next_batch()
    assert bool(b1["reset_mask"].all()), "首批各路流必须全部重置 GRU 隐状态"
    starts1 = np.rint(b1["globals"][:, 0, 0].numpy() * MAX_TICKS).astype(int).tolist()
    assert len(set(starts1)) == bsz, f"同一局 B 路流起始相位应错开，实测起点 tick 全部挤在一起: {starts1}"
    assert bool((b1["prev_slot"][:, 0] == -1).all()), "重置流首帧 prev_slot 必须全为 -1，防止串台"

    b2 = batcher.next_batch()
    tick_axis = np.rint(shard.data["globals"][:shard.end_tick, 0].astype(np.float64) * MAX_TICKS).astype(int)
    starts2 = np.rint(b2["globals"][:, 0, 0].numpy() * MAX_TICKS).astype(int).tolist()
    for b in range(bsz):
        row1 = int(np.argmin(np.abs(tick_axis - starts1[b])))
        row2 = row1 + seq_len
        if row2 >= shard.end_tick:
            row2 = 0
            assert bool(b2["reset_mask"][b])
            ref = slice_episode_chunk(shard, row2, seq_len, keep_first_prev=False)
        else:
            assert not bool(b2["reset_mask"][b])
            ref = slice_episode_chunk(shard, row2, seq_len, keep_first_prev=True)
        assert starts2[b] == int(tick_axis[row2]), f"lane {b} 第二批起点不连续: got {starts2[b]} expected {tick_axis[row2]}"
        assert np.array_equal(b2["prev_slot"][b].numpy(), ref["prev_slot"]), "续窗首帧 prev_slot 应与整局物理身份链一致"


def test_train_bc_direct_script_works_without_pythonpath(tmp_path: Path) -> None:
    """直接以脚本路径启动 train_bc.py（外部环境无 PYTHONPATH、cwd 也不在 rl/）必须能正常解析本仓库包。"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(RL_ROOT / "scripts" / "train_bc.py"), "--help"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"train_bc.py 直接脚本启动失败:\n{proc.stderr[-1500:]}"


def test_overfit_checkpoint_path_guard_and_preflight_child_env() -> None:
    """单图过拟合严禁把权重写到 checkpoints/m1_bc_best.pt；preflight 子进程 PYTHONPATH 必须优先指向本 worktree rl/。"""
    from scripts import train_bc as tbc
    from scripts import preflight_check as pfc

    best_ckpt = RL_ROOT / "checkpoints" / "m1_bc_best.pt"
    import pytest

    with pytest.raises(ValueError):
        tbc.validate_overfit_best_out(best_ckpt, RL_ROOT, only_seed=25)
    # 通过 --best-out 默认值以外的显式路径解析（含 ./ 相对形态）同样拦截
    with pytest.raises(ValueError):
        tbc.validate_overfit_best_out(Path("checkpoints/m1_bc_best.pt"), RL_ROOT, only_seed=25)
    # 正常的多种子默认 M1 训练或单图隔离目录不受限制
    tbc.validate_overfit_best_out(best_ckpt, RL_ROOT, only_seed=None)
    tbc.validate_overfit_best_out(
        RL_ROOT / "data" / "runs" / "preflight_overfit_seed_25" / "overfit.pt", RL_ROOT, only_seed=25
    )

    env = pfc.overfit_subprocess_env(RL_ROOT, {"PATH": "/usr/bin", "PYTHONPATH": "/somewhere/else"})
    py_parts = env["PYTHONPATH"].split(os.pathsep)
    assert Path(py_parts[0]).resolve() == RL_ROOT.resolve()
    assert Path("/somewhere/else") in [Path(p) for p in py_parts[1:]]
    assert env["PATH"] == "/usr/bin"


def test_rollout_reports_physical_illegal_intents_and_hatched_creeps() -> None:
    """评测结果必须含真实物理非法意图数与累计孵化 creep 数（非动作触发次数）。"""
    if not zero_sim_available():
        import pytest
        pytest.skip("本地缺少 zero-sim 二进制")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = ScreepsZeroNet().eval()
    res = evaluate_single_seed(
        model, seed=3, device=torch.device("cpu"), temperature=0.0,
        max_ticks=80, post_rcl3_ticks=20,
    )
    assert "illegalIntents" in res and int(res["illegalIntents"]) == 0
    assert "creepsHatched" in res and int(res["creepsHatched"]) >= int(res["endCreepCount"])
    assert "sourceEnergySpent" in res and int(res["sourceEnergySpent"]) >= 0


def _spawn_imbalance_batch(extra_neg_slots: int) -> dict[str, torch.Tensor]:
    from zero.schema import MAX_CREEP_SIZE, NUM_SPAWN_OPS, NUM_TOWER_OPS, NUM_WORK_OPS, ROOM_SIZE, SPATIAL_CHANNELS, entity_feature_dim, global_feature_dim

    n_slots = 1 + extra_neg_slots + 1
    bsz, seq_len = 1, 4
    b = {
        "step_valid": torch.ones((bsz, seq_len), dtype=torch.bool),
        "spatial": torch.zeros((bsz, seq_len, SPATIAL_CHANNELS, ROOM_SIZE, ROOM_SIZE)),
        "entities": torch.zeros((bsz, seq_len, n_slots, entity_feature_dim())),
        "entity_mask": torch.zeros((bsz, seq_len, n_slots), dtype=torch.bool),
        "entity_xy": torch.zeros((bsz, seq_len, n_slots, 2), dtype=torch.long),
        "prev_slot": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "my_creep_mask": torch.zeros((bsz, seq_len, n_slots), dtype=torch.bool),
        "globals": torch.zeros((bsz, seq_len, global_feature_dim())),
        "mc_mt_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "mc_mt_mask": torch.zeros((bsz, seq_len, n_slots, 1 + n_slots), dtype=torch.bool),
        "mc_wk_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "mc_wk_mask": torch.zeros((bsz, seq_len, n_slots, NUM_WORK_OPS), dtype=torch.bool),
        "mc_pt_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "mc_pt_mask": torch.zeros((bsz, seq_len, n_slots, n_slots), dtype=torch.bool),
        "ms_slot_mask": torch.zeros((bsz, seq_len, n_slots), dtype=torch.bool),
        "ms_op_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "ms_op_mask": torch.zeros((bsz, seq_len, n_slots, NUM_SPAWN_OPS), dtype=torch.bool),
        "ms_dir_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "ms_dir_mask": torch.zeros((bsz, seq_len, n_slots, 8), dtype=torch.bool),
        "ms_pt_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "ms_pt_mask": torch.zeros((bsz, seq_len, n_slots, n_slots), dtype=torch.bool),
        "ms_has_body": torch.zeros((bsz, seq_len, n_slots), dtype=torch.bool),
        "ms_body_tok": torch.zeros((bsz, seq_len, n_slots, MAX_CREEP_SIZE + 1), dtype=torch.long),
        "ms_body_len": torch.zeros((bsz, seq_len, n_slots), dtype=torch.long),
        "ms_body_en": torch.zeros((bsz, seq_len, n_slots), dtype=torch.long),
        "mt_slot_mask": torch.zeros((bsz, seq_len, n_slots), dtype=torch.bool),
        "mt_op_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "mt_op_mask": torch.zeros((bsz, seq_len, n_slots, NUM_TOWER_OPS), dtype=torch.bool),
        "mt_pt_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "mt_pt_mask": torch.zeros((bsz, seq_len, n_slots, n_slots), dtype=torch.bool),
        "ml_slot_mask": torch.zeros((bsz, seq_len, n_slots), dtype=torch.bool),
        "ml_tgt": torch.full((bsz, seq_len, n_slots), -1, dtype=torch.long),
        "ml_mask": torch.zeros((bsz, seq_len, n_slots, 1 + n_slots), dtype=torch.bool),
        "btype_tgt": torch.zeros((bsz, seq_len), dtype=torch.long),
        "btype_mask": torch.zeros((bsz, seq_len, 17), dtype=torch.bool),
        "bxy_idx": torch.full((bsz, seq_len), -1, dtype=torch.long),
        "bxy_mask": torch.zeros((bsz, seq_len, ROOM_SIZE * ROOM_SIZE), dtype=torch.bool),
        "rm_tgt": torch.zeros((bsz, seq_len), dtype=torch.long),
        "rm_mask": torch.zeros((bsz, seq_len, 1 + n_slots), dtype=torch.bool),
    }
    b["entity_mask"][:, :, : 1 + extra_neg_slots] = True
    b["ms_slot_mask"][:, :, : 1 + extra_neg_slots] = True
    b["ms_op_mask"][:, :, : 1 + extra_neg_slots, 0] = True
    b["ms_op_mask"][:, :, : 1 + extra_neg_slots, 1] = True
    b["ms_op_tgt"][:, :, : 1 + extra_neg_slots] = 0
    b["ms_op_tgt"][:, 2, 0] = 1
    b["btype_mask"][:, :, 0] = True
    return b


def test_spawn_create_loss_not_diluted_by_replicated_negative_slots() -> None:
    """开启 spawn_create_balance 后，复制同质 noop 母巢槽位不得稀释正孵化样本的损失；默认加权均值则会被稀释。"""
    from zero.learner_bc import BCLossWeights, LOSS_NAMES, compute_bc_loss

    torch.manual_seed(5)
    model = ScreepsZeroNet(dropout=0.0).eval()
    b_small = _spawn_imbalance_batch(extra_neg_slots=0)
    b_large = _spawn_imbalance_batch(extra_neg_slots=2)
    idx = LOSS_NAMES.index("spawn_op")

    with torch.no_grad():
        bal_small = float(compute_bc_loss(model, b_small, BCLossWeights(spawn_create_balance=0.5)).loss_vec[idx])
        bal_large = float(compute_bc_loss(model, b_large, BCLossWeights(spawn_create_balance=0.5)).loss_vec[idx])
        old_small = float(compute_bc_loss(model, b_small, BCLossWeights()).loss_vec[idx])
        old_large = float(compute_bc_loss(model, b_large, BCLossWeights()).loss_vec[idx])

    assert abs(bal_small - bal_large) / max(bal_small, 1e-6) < 0.002, f"分支均衡下复制负样本改变了损失: {bal_small} vs {bal_large}"
    assert abs(old_small - old_large) / max(old_small, 1e-6) > 0.03, f"对照组默认 CE 应明显被负样本稀释: {old_small} vs {old_large}"


def test_burn_in_random_window_excludes_prefix_labels_and_keeps_main_loss() -> None:
    """burn-in 随机窗：数据集切出 burn+主窗长度连续切片；计算损失时前缀标签变化不得改变 loss，主窗标签变化必须改变 loss。"""
    from zero.dataset import SequenceChunkDataset
    from zero.learner_bc import compute_bc_loss

    p = packed_traces_dir() / "seed_25.npz"
    if not p.exists():
        import pytest
        pytest.skip("本地缺少 seed_25.npz")
    shard = EpisodeShard.load(p)
    burn, main_t = 16, 16
    ds = SequenceChunkDataset([shard], seq_len=main_t, stride=32, oversample_build=0, oversample_start=0, burn_in=burn)
    item = ds[0]
    assert int(item["spatial"].shape[0]) == burn + main_t, "数据集窗口应包含 burn 前缀 + 主窗连续帧"
    assert torch.is_tensor(item["btype_tgt"])

    batch = {k: v.unsqueeze(0) for k, v in item.items()}
    torch.manual_seed(3)
    model = ScreepsZeroNet(dropout=0.0).eval()
    with torch.no_grad():
        base_loss = compute_bc_loss(model, batch, burn_in=burn).loss_vec

        mutated_prefix = {k: v.clone() for k, v in batch.items()}
        mutated_prefix["btype_tgt"][:, :burn] = 3  # 修改 burn 前缀的放工地标签
        mutated_prefix["btype_mask"][:, :burn, :] = False
        mutated_prefix["btype_mask"][:, :burn, 3] = True
        prefix_loss = compute_bc_loss(model, mutated_prefix, burn_in=burn).loss_vec
        assert torch.allclose(base_loss, prefix_loss, atol=1e-6), "burn 前缀不应贡献任何监督损失"

        mutated_main = {k: v.clone() for k, v in batch.items()}
        mutated_main["btype_tgt"][:, burn:] = 3
        mutated_main["btype_mask"][:, burn:, :] = False
        mutated_main["btype_mask"][:, burn:, 3] = True
        main_loss = compute_bc_loss(model, mutated_main, burn_in=burn).loss_vec
        assert not torch.allclose(base_loss, main_loss, atol=1e-4), "主窗标签必须真实参与损失计算"


def test_freeze_trunk_keeps_only_action_heads_trainable() -> None:
    """--freeze-trunk 后只有 heads.* 参数保持 requires_grad，主干/GRU/嵌入参数全部冻结以消除跨头特征干扰。"""
    from scripts import train_bc as tbc

    model = ScreepsZeroNet(dropout=0.0)
    tbc.freeze_trunk_parameters(model)
    for name, p in model.named_parameters():
        if name.startswith("heads."):
            assert p.requires_grad, f"动作头参数应保持可训练: {name}"
        else:
            assert not p.requires_grad, f"非动作头参数应被冻结: {name}"


def test_pos_balance_single_branch_matches_standard_ce_scale() -> None:
    """pos_balance 在纯负批次与纯正批次下必须与标准掩码 CE 完全同尺度，不能被 alpha/(1-alpha) 缩放；全无效样本返回 0。"""
    from zero.learner_bc import BCLossWeights, LOSS_NAMES, compute_bc_loss

    torch.manual_seed(17)
    model = ScreepsZeroNet(dropout=0.0).eval()
    idx = LOSS_NAMES.index("spawn_op")
    alpha = 0.25

    b_pure_neg = _spawn_imbalance_batch(extra_neg_slots=1)
    b_pure_neg["ms_op_tgt"][:] = 0

    b_pure_pos = _spawn_imbalance_batch(extra_neg_slots=1)
    b_pure_pos["ms_op_tgt"][:, :, 0] = 0
    b_pure_pos["ms_op_tgt"][:, :, 1] = 1
    b_pure_pos["ms_slot_mask"][:, :, 0] = False  # 仅留 1 个正孵化母巢槽位，避免额外 noop 混入
    b_pure_pos["entity_mask"][:, :, 0] = False

    with torch.no_grad():
        std_neg = float(compute_bc_loss(model, b_pure_neg, BCLossWeights()).loss_vec[idx])
        bal_neg = float(compute_bc_loss(model, b_pure_neg, BCLossWeights(spawn_create_balance=alpha)).loss_vec[idx])
        std_pos = float(compute_bc_loss(model, b_pure_pos, BCLossWeights()).loss_vec[idx])
        bal_pos = float(compute_bc_loss(model, b_pure_pos, BCLossWeights(spawn_create_balance=alpha)).loss_vec[idx])

        b_empty = {k: v.clone() for k, v in b_pure_neg.items()}
        b_empty["ms_op_tgt"][:] = -1
        empty_loss = float(compute_bc_loss(model, b_empty, BCLossWeights(spawn_create_balance=alpha)).loss_vec[idx])

    assert std_neg > 1e-3 and std_pos > 1e-3
    assert abs(bal_neg - std_neg) < 1e-5, f"纯负批次被错误缩放: bal={bal_neg} std={std_neg}"
    assert abs(bal_pos - std_pos) < 1e-5, f"纯正批次被错误缩放: bal={bal_pos} std={std_pos}"
    assert abs(empty_loss) < 1e-6, f"全无效样本应安全返回 0 损失，实得 {empty_loss}"


def test_burn_in_left_zero_padding_preserves_initial_gru_state() -> None:
    """补零前缀原样透传 GRU：st=0 主窗入口隐状态与无 burn-in 开局严格一致；部分补零窗口等价于去掉补零后从第 0 tick 预热。"""
    from zero.dataset import SequenceChunkDataset
    from zero.learner_bc import compute_bc_loss

    p = packed_traces_dir() / "seed_25.npz"
    if not p.exists():
        import pytest
        pytest.skip("本地缺少 seed_25.npz")
    shard = EpisodeShard.load(p)
    burn, main_t = 16, 16
    ds = SequenceChunkDataset(
        [shard], seq_len=main_t, stride=8, oversample_build=0, oversample_start=0, burn_in=burn
    )
    torch.manual_seed(9)
    model = ScreepsZeroNet(dropout=0.0).eval()
    # stride=8 且过采样为 0 时前两项分别为 st=0（16 帧全补零）与 st=8（8 帧补零 + 8 帧真实第 0..7 tick 前缀）
    for idx, b_pad in ((0, burn), (1, burn // 2)):
        item = ds[idx]
        assert int((~item["step_valid"][:burn]).sum()) == b_pad, "左侧补零帧数应与 st 截断一致"
        assert bool(item["step_valid"][b_pad:].all()), "补零前缀之后的主窗与真实前缀必须全部有效"
        batch = {k: v.unsqueeze(0) for k, v in item.items()}
        # 去掉左侧补零后：前 (burn - b_pad) 帧为真实前缀（st=0 时为 0 帧即纯主窗 burn_in=0），其余为主窗
        b_real_prefix = burn - b_pad
        ref_batch = {k: v[:, b_pad:].clone() for k, v in batch.items()}
        with torch.no_grad():
            out_burn = compute_bc_loss(model, batch, burn_in=burn)
            out_ref = compute_bc_loss(model, ref_batch, burn_in=b_real_prefix)
        loss_diff = float(torch.max(torch.abs(out_burn.loss_vec - out_ref.loss_vec)))
        rh_diff = float(torch.max(torch.abs(out_burn.last_room_h - out_ref.last_room_h)))
        ch_diff = float(torch.max(torch.abs(out_burn.last_creep_h - out_ref.last_creep_h)))
        assert loss_diff < 1e-5, f"idx={idx} 左补零帧污染了主窗 loss: diff={loss_diff}"
        assert rh_diff < 1e-5 and ch_diff < 1e-5, f"idx={idx} 左补零帧改变了末帧 GRU 隐状态: rh={rh_diff} ch={ch_diff}"


def zero_sim_available() -> bool:
    from bridge.paths import zero_sim_bin
    return zero_sim_bin().exists()
