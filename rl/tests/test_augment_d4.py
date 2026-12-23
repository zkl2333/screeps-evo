"""D4 二面体群 8 种空间对称增强的物理一致性单元测试。"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from bridge.paths import packed_traces_dir
from zero.augment import (
    MOVE_DIR_FWD,
    SPAWN_DIR_FWD,
    apply_d4_to_chunk,
    transform_xy,
)
from zero.dataset import EpisodeShard, slice_episode_chunk
from zero.schema import DIR_OFFSETS, ROOM_SIZE


def test_d4_direction_equivariance():
    """验证所有 8 种 D4 变换满足：先沿方向 d 走一步再变换 == 先变换再沿映射方向 d' 走一步。"""
    cx = np.array([25])
    cy = np.array([25])
    for sym in range(8):
        tx0, ty0 = transform_xy(cx, cy, sym)
        for d, (dx, dy) in enumerate(DIR_OFFSETS):
            tx1, ty1 = transform_xy(cx + dx, cy + dy, sym)
            nd = int(MOVE_DIR_FWD[sym, d])
            ndx, ndy = DIR_OFFSETS[nd]
            assert int(tx0[0] + ndx) == int(tx1[0]), f"sym={sym} d={d}"
            assert int(ty0[0] + ndy) == int(ty1[0]), f"sym={sym} d={d}"
            if d > 0:
                assert int(SPAWN_DIR_FWD[sym, d - 1]) == nd - 1


def test_d4_real_chunk_alignment_and_mask_consistency():
    """在真实老师轨迹分片上校验 8 种变换后：空间网格/实体坐标/方向掩码/工地热力掩码 100% 对齐。"""
    path = packed_traces_dir() / "seed_11.npz"
    if not path.exists():
        pytest.skip("本地缺少 data/traces/packed/seed_11.npz")
    shard = EpisodeShard.load(path)
    # 选取一个包含放工地的窗口，确保 bxy_idx / bxy_mask 分支也被严密覆盖。
    bpos = np.nonzero(shard.data["btype_tgt"] > 0)[0]
    start = int(bpos[0]) if len(bpos) > 0 else 0
    raw = slice_episode_chunk(shard, start, 16)

    for sym in range(8):
        aug = apply_d4_to_chunk(raw, sym)
        # 1. 实体所在格的空间网格值必须与变换前精确相等。
        t_idx, s_idx = np.nonzero(raw["entity_mask"])
        ox, oy = raw["entity_xy"][t_idx, s_idx, 0], raw["entity_xy"][t_idx, s_idx, 1]
        nx, ny = aug["entity_xy"][t_idx, s_idx, 0], aug["entity_xy"][t_idx, s_idx, 1]
        assert np.array_equal(raw["spatial"][t_idx, :, oy, ox], aug["spatial"][t_idx, :, ny, nx])
        # 2. 实体特征 x/49, y/49 列精确对齐（sym=0 保留 npz fp16 打包精度，容差 1e-3）。
        assert np.allclose(aug["entities"][t_idx, s_idx, 28], nx / float(ROOM_SIZE - 1), atol=1e-3)
        assert np.allclose(aug["entities"][t_idx, s_idx, 29], ny / float(ROOM_SIZE - 1), atol=1e-3)
        # 3. 目标级移动指针与掩码在 D4 下严格不变且合法。
        assert np.array_equal(aug["mc_mt_tgt"], raw["mc_mt_tgt"])
        assert np.array_equal(aug["mc_mt_mask"], raw["mc_mt_mask"])
        mt_t = aug["mc_mt_tgt"]
        mt_v = mt_t >= 0
        assert np.all(aug["mc_mt_mask"][mt_v, mt_t[mt_v]])
        # 4. 孵化方向目标在变换后掩码内仍为 True。
        sd_t = aug["ms_dir_tgt"]
        sd_v = sd_t >= 0
        assert np.all(aug["ms_dir_mask"][sd_v, sd_t[sd_v]])
        # 5. 工地坐标目标在变换后 50×50 掩码内仍为 True。
        bt_v = aug["bxy_idx"] >= 0
        assert np.any(bt_v)
        assert np.all(aug["bxy_mask"][bt_v, aug["bxy_idx"][bt_v]])
