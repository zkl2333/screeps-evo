"""D4 二面体群（8 种精确旋转与镜像）物理无损空间增强模块。

Screeps 50×50 房间在 4 种旋转 × 2 种水平翻转下物理规律 100% 不变。
将空间网格、实体坐标、移动方向、孵化出生方向与放工地坐标同步变换，
零额外录制成本把训练房间几何多样性放大 8 倍，抑制网络死记硬背绝对坐标。
"""

from __future__ import annotations

import numpy as np

from zero.schema import (
    DIR_OFFSETS,
    NUM_ENTITY_KINDS,
    NUM_MOVE_DIRS,
    NUM_SPAWN_DIRS,
    NUM_STRUCTURES,
    OFFSET_TO_DIR,
    ROOM_SIZE,
)

# 实体特征向量中归一化坐标 (x/49, y/49) 的起始列下标（对齐 zero/obs.py）。
_ENT_X_COL: int = NUM_ENTITY_KINDS + NUM_STRUCTURES + 3  # 9 + 16 + 3 = 28
_ENT_Y_COL: int = _ENT_X_COL + 1                          # 29


def _build_dir_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """预计算 8 种 D4 变换下的方向重映射表（旧方向 -> 新方向，以及反向 gathers 下标）。"""
    mv_fwd = np.zeros((8, NUM_MOVE_DIRS), dtype=np.int64)
    mv_inv = np.zeros((8, NUM_MOVE_DIRS), dtype=np.int64)
    sp_fwd = np.zeros((8, NUM_SPAWN_DIRS), dtype=np.int64)
    sp_inv = np.zeros((8, NUM_SPAWN_DIRS), dtype=np.int64)

    for sym in range(8):
        do_flip = (sym & 4) != 0
        rot = sym & 3
        for d, (dx, dy) in enumerate(DIR_OFFSETS):
            nx, ny = (-dx, dy) if do_flip else (dx, dy)
            for _ in range(rot):
                nx, ny = ny, -nx
            nd = OFFSET_TO_DIR[(nx, ny)]
            mv_fwd[sym, d] = nd
            mv_inv[sym, nd] = d
        for i in range(NUM_SPAWN_DIRS):
            nd = int(mv_fwd[sym, i + 1]) - 1
            sp_fwd[sym, i] = nd
            sp_inv[sym, nd] = i
    return mv_fwd, mv_inv, sp_fwd, sp_inv


MOVE_DIR_FWD, MOVE_DIR_INV, SPAWN_DIR_FWD, SPAWN_DIR_INV = _build_dir_tables()


def transform_xy(x: np.ndarray, y: np.ndarray, sym: int, size: int = ROOM_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """将格点坐标 (x, y) 按 D4 变换编号 `sym`（0..7）精确映射到新坐标。"""
    s = size - 1
    do_flip = (sym & 4) != 0
    rot = sym & 3
    nx = (s - x) if do_flip else x.copy()
    ny = y.copy()
    for _ in range(rot):
        nx, ny = ny, s - nx
    return nx, ny


def transform_grid(arr: np.ndarray, sym: int) -> np.ndarray:
    """对最后两维为 `(H, W)`（下标 `[y, x]`）的数组执行对应的 D4 变换。"""
    out = arr[..., :, ::-1] if (sym & 4) != 0 else arr
    rot = sym & 3
    if rot:
        out = np.rot90(out, k=rot, axes=(-2, -1))
    return np.ascontiguousarray(out)


def apply_d4_to_chunk(chunk: dict[str, np.ndarray], sym: int) -> dict[str, np.ndarray]:
    """原地/浅拷贝对整段序列块字典施加 D4 精确几何对称变换（sym=0 为恒等变换）。"""
    if sym == 0:
        return chunk
    sym = int(sym) & 7
    out = dict(chunk)

    # 1. 空间网格 (T, C, 50, 50)
    out["spatial"] = transform_grid(chunk["spatial"], sym)

    # 2. 实体坐标与实体特征中的 x/49, y/49 列（仅改有效实体位，填充位保持全零）
    xy = chunk["entity_xy"]
    em = chunk["entity_mask"]
    nx, ny = transform_xy(xy[..., 0], xy[..., 1], sym)
    new_xy = np.stack([nx, ny], axis=-1)
    new_xy[~em] = 0
    out["entity_xy"] = new_xy

    ents = chunk["entities"].copy()
    norm = float(ROOM_SIZE - 1)
    ents[..., _ENT_X_COL] = np.where(em, nx.astype(np.float32) / norm, 0.0)
    ents[..., _ENT_Y_COL] = np.where(em, ny.astype(np.float32) / norm, 0.0)
    out["entities"] = ents

    # 3. creep 移动方向目标与掩码
    mv_fwd = MOVE_DIR_FWD[sym]
    mv_inv = MOVE_DIR_INV[sym]
    mv_t = chunk["mc_mv_tgt"]
    out["mc_mv_tgt"] = np.where(mv_t >= 0, mv_fwd[np.clip(mv_t, 0, NUM_MOVE_DIRS - 1)], -1)
    out["mc_mv_mask"] = np.ascontiguousarray(chunk["mc_mv_mask"][..., mv_inv])

    # 4. 母巢孵化方向目标与掩码
    sp_fwd = SPAWN_DIR_FWD[sym]
    sp_inv = SPAWN_DIR_INV[sym]
    sd_t = chunk["ms_dir_tgt"]
    out["ms_dir_tgt"] = np.where(sd_t >= 0, sp_fwd[np.clip(sd_t, 0, NUM_SPAWN_DIRS - 1)], -1)
    out["ms_dir_mask"] = np.ascontiguousarray(chunk["ms_dir_mask"][..., sp_inv])

    # 5. 房间放工地坐标目标与 50×50 空间掩码
    bxy_idx = chunk["bxy_idx"]
    has_b = bxy_idx >= 0
    if np.any(has_b):
        new_bxy = bxy_idx.copy()
        safe = np.clip(bxy_idx[has_b], 0, ROOM_SIZE * ROOM_SIZE - 1)
        by, bx = np.divmod(safe, ROOM_SIZE)
        nbx, nby = transform_xy(bx, by, sym)
        new_bxy[has_b] = nby * ROOM_SIZE + nbx
        out["bxy_idx"] = new_bxy

        bmask = chunk["bxy_mask"].copy()
        grid = bmask[has_b].reshape(-1, ROOM_SIZE, ROOM_SIZE)
        bmask[has_b] = transform_grid(grid, sym).reshape(-1, ROOM_SIZE * ROOM_SIZE)
        out["bxy_mask"] = bmask

    return out
