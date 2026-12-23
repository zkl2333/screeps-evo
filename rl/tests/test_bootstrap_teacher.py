"""极简全能工过渡老师与过渡数据打包的行为测试（真实 zero_sim 沙盒，先败后通）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bridge.codec import decode_actions_to_intents
from bridge.env import ZeroSimPipe
from zero.dataset import EpisodeShard, slice_episode_chunk
from zero.intent_audit import intents_physical_errors
from zero.learner_bc import compute_bc_loss
from zero.mask import compute_action_masks
from zero.obs import encode_observation
from zero.model import ScreepsZeroNet
from zero.pathfinder import PathCache
from zero.schema import BODY_PART_TO_IDX, cumulative_controller_energy

from zero.bootstrap_teacher import bootstrap_actions
from scripts.record_bootstrap_dataset import record_bootstrap_episode, validate_bootstrap_seed


def test_bootstrap_teacher_breaks_rcl2_seed25_and_outputs_legal():
    """seed 25 在 800 tick 内 maxRcl >= 2 且 cumE >= 200，全程零非法意图、零工地、身体统一全能体。"""
    expected_tokens = [BODY_PART_TO_IDX[p] + 1 for p in ("work", "carry", "move", "move")] + [0]
    max_rcl = 1
    t_rcl2 = None
    cum_e = 0
    illegal_total = 0
    spawn_creates = 0
    build_count = 0

    with ZeroSimPipe(seed=25, max_ticks=800, post_rcl3_ticks=300) as pipe:
        terrain = pipe.terrain
        pc = PathCache(terrain)
        snap = pipe.last_reset["snapshot"]
        for _ in range(800):
            obs = encode_observation(snap, terrain)
            masks = compute_action_masks(snap, terrain, obs)
            act = bootstrap_actions(snap, obs)
            # 纯函数确定性：同输入重复调用结果完全一致
            assert act == bootstrap_actions(snap, obs)
            assert act.build_type == 0
            assert act.remove_ptr == 0
            build_count += act.build_type
            for sa in act.spawns.values():
                if sa.spawn_op == 1:
                    spawn_creates += 1
                    assert list(sa.body_seq) == expected_tokens

            intents = decode_actions_to_intents(act, snap, obs, path_cache=pc)
            illegal_total += len(intents_physical_errors(intents, snap, obs, masks))
            resp = pipe.step(intents, strip_non_physical=True)
            snap = resp["snapshot"]
            lvl = int((snap.get("controller") or {}).get("level", 1))
            max_rcl = max(max_rcl, lvl)
            if t_rcl2 is None and lvl >= 2:
                t_rcl2 = int(snap["tick"])
            ctrl = snap.get("controller") or {}
            cum_e = cumulative_controller_energy(int(ctrl.get("level", 1)), int(ctrl.get("progress", 0)))
            if resp["done"]:
                break

    assert max_rcl >= 2 and cum_e >= 200, f"seed25 800 tick 内未破 RCL2: maxRcl={max_rcl}, cumE={cum_e}, tRcl2={t_rcl2}"
    assert spawn_creates >= 2
    assert illegal_total == 0, f"出现 {illegal_total} 个非法物理意图"
    assert build_count == 0


def test_bootstrap_seed_guard_rejects_non_train_pool(tmp_path: Path):
    assert validate_bootstrap_seed(25) == 25
    assert validate_bootstrap_seed(1) == 1
    for bad in (0, -1, 500, 501, 1001, 1016):
        with pytest.raises(ValueError):
            validate_bootstrap_seed(bad)
        with pytest.raises(ValueError):
            record_bootstrap_episode(bad, tmp_path / "should_not_exist")
    assert not (tmp_path / "should_not_exist").exists()


def test_bootstrap_record_pack_load_bc_loss_smoke(tmp_path: Path):
    """打包→EpisodeShard 加载→compute_bc_loss 冒烟，且打包标签命中率高、无身体标签跳过。"""
    summary = record_bootstrap_episode(25, tmp_path, max_ticks=200, extra_after_rcl2=20)
    npz_path = tmp_path / "seed_25.npz"
    assert npz_path.exists() and summary["ticks"] > 50
    assert summary["illegalIntents"] == 0
    assert not summary["skippedLabels"], f"存在被跳过的监督标签: {summary['skippedLabels']}"

    shard = EpisodeShard.load(npz_path)
    assert shard.seed == 25 and shard.num_ticks == summary["ticks"]
    # 直接精确移动指针标签：正值标签 100% 落在合法目标指针掩码内
    lbl = shard.move_target_labels
    assert lbl.shape == (shard.num_ticks, 96) and (lbl > 0).any()
    n_pos_checked = 0
    for st in range(0, shard.num_ticks - 16 + 1, 16):
        c = slice_episode_chunk(shard, st, 16, keep_first_prev=False)
        pos = c["mc_mt_tgt"] > 0
        if pos.any():
            sel = c["mc_mt_mask"][pos]
            tgt = c["mc_mt_tgt"][pos]
            assert bool(sel[np.arange(len(tgt)), tgt].all())
            n_pos_checked += int(pos.sum())
    assert n_pos_checked > 100
    chunk = slice_episode_chunk(shard, 0, min(32, shard.num_ticks), keep_first_prev=False)
    batch = {k: torch.from_numpy(v[None]) for k, v in chunk.items()}
    model = ScreepsZeroNet(dropout=0.0)
    out = compute_bc_loss(model, batch, use_amp=False)
    assert torch.isfinite(out.total)
    assert float(out.loss_vec[5].item()) > 0.0, "过渡轨迹中应有真实 spawn_body 监督损失（前 200 tick 必有孵化）"
