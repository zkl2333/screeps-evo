"""截断 BPTT 连续时间步序列块数据集：整窗批量向量化解包 + 轻量后台线程预取。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import threading
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from zero.augment import apply_d4_to_chunk
from zero.move_labels import compute_move_target_labels
from zero.packer import (
    ROLE_MY_CREEP,
    unpack_bytes_mask,
    unpack_uint_mask,
)
from zero.pathfinder import BFS_NORM_STEPS, bfs_step_distance_grids
from zero.schema import (
    BFS_ENTITY_COL_START,
    BFS_ENTITY_FEATURE_DIM,
    ENTITY_KIND_TO_IDX,
    MAX_CREEP_SIZE,
    N_MAX_ENTITIES,
    NUM_BUILD_TYPES,
    NUM_MOVE_DIRS,
    NUM_SPAWN_DIRS,
    NUM_SPAWN_OPS,
    NUM_TOWER_OPS,
    NUM_WORK_OPS,
    ROOM_SIZE,
    SPAWN_OP_TO_IDX,
    SPATIAL_CHANNELS,
    STRUCTURE_TO_IDX,
    WORK_OP_TO_IDX,
    entity_feature_dim,
    global_feature_dim,
)


@dataclass
class EpisodeShard:
    """单局压缩轨迹常驻内存句柄，提供毫秒级向量化切片还原。"""

    path: Path
    seed: int
    num_ticks: int
    data: dict[str, np.ndarray]
    end_tick: int = 0

    def __post_init__(self) -> None:
        if self.end_tick <= 0:
            self.end_tick = int(self.num_ticks)
        self._move_labels: np.ndarray | None = None
        self._bfs_grids: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @classmethod
    def load(cls, path: Path) -> EpisodeShard:
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        return cls(
            path=path,
            seed=int(data["seed"]),
            num_ticks=int(data["num_ticks"]),
            data=data,
        )

    @property
    def move_target_labels(self) -> np.ndarray:
        if self._move_labels is None:
            if "move_target_lbl" in self.data:
                self._move_labels = np.asarray(self.data["move_target_lbl"], dtype=np.int16)
            else:
                self._move_labels = compute_move_target_labels(self.data)
        return self._move_labels

    def bfs_grids(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """惰性计算整局静态地形 BFS 步数网格（源/控制器/母巢坐标取第 0 帧实体表，天然墙取静态通道）。"""
        if self._bfs_grids is None:
            d = self.data
            wall = np.asarray(d["terrain_static"])[2] > 0.5
            e0, e1 = int(d["ent_ptr"][0]), int(d["ent_ptr"][1])
            xy = np.asarray(d["ent_xy"])[e0:e1]
            feat = np.asarray(d["ent_feat"])[e0:e1]
            kind_idx = feat[:, : len(ENTITY_KIND_TO_IDX)].argmax(axis=-1) if len(xy) else np.empty(0, dtype=int)
            src_k = ENTITY_KIND_TO_IDX["source"]
            ctrl_k = ENTITY_KIND_TO_IDX["controller"]
            srcs = [(int(xy[i, 0]), int(xy[i, 1])) for i in range(len(xy)) if kind_idx[i] == src_k]
            ctrl_rows = [i for i in range(len(xy)) if kind_idx[i] == ctrl_k]
            ctrl_xy = (int(xy[ctrl_rows[0], 0]), int(xy[ctrl_rows[0], 1])) if ctrl_rows else None
            from zero.schema import NUM_ENTITY_KINDS, STRUCTURE_TO_IDX
            sp_col = NUM_ENTITY_KINDS + STRUCTURE_TO_IDX["spawn"]
            spawns = [(int(xy[i, 0]), int(xy[i, 1])) for i in range(len(xy)) if feat[i, sp_col] > 0.5]
            self._bfs_grids = bfs_step_distance_grids(wall, srcs, ctrl_xy, spawns)
        return self._bfs_grids

    def event_counts_for_window(self, start: int, seq_len: int) -> tuple[int, int, int, int]:
        """返回窗口 `[start, start+seq_len)` 内的 (工地数, 孵化数, 拆撤数, 塔动作数)。"""
        d = self.data
        end = min(self.end_tick, start + seq_len)
        n_build = int((d["btype_tgt"][start:end] > 0).sum())
        n_rm = int((d["rm_tgt"][start:end] > 0).sum())
        s0, s1 = int(d["ms_ptr"][start]), int(d["ms_ptr"][end])
        n_spawn = int((d["ms_op_tgt"][s0:s1] == SPAWN_OP_TO_IDX["createCreep"]).sum())
        t0, t1 = int(d["mt_ptr"][start]), int(d["mt_ptr"][end])
        n_tower = int((d["mt_op_tgt"][t0:t1] > 0).sum())
        return n_build, n_spawn, n_rm, n_tower


def _window_dt(ptr: np.ndarray, start: int, end: int) -> tuple[int, int, np.ndarray]:
    """根据 CSR 指针区间批量生成窗口内每个元素对应的相对时间步下标 `dt`。"""
    sub = ptr[start : end + 1]
    a0, a1 = int(sub[0]), int(sub[-1])
    if a1 <= a0:
        return a0, a1, np.empty((0,), dtype=np.int64)
    counts = np.diff(sub)
    dt = np.repeat(np.arange(end - start, dtype=np.int64), counts)
    return a0, a1, dt


def slice_episode_chunk(
    shard: EpisodeShard,
    start: int,
    seq_len: int,
    keep_first_prev: bool = False,
) -> dict[str, np.ndarray]:
    """整窗向量化还原长度 `T` 的连续时间步序列块（不足处末尾补零并用 `step_valid` 屏蔽）。

    当 `keep_first_prev=True` 且 `start > 0` 时，保留窗口首帧 `dt==0` 的 `prev_slot`（用于跨窗 Stateful TBPTT 延续个体 GRU），
    否则强制将首帧 `prev_slot[0, :]` 置 `-1` 防止跨局或无记忆窗口串台。
    """
    d = shard.data
    end = min(shard.end_tick, start + seq_len)
    t_eff = max(0, end - start)
    n_max = N_MAX_ENTITIES
    d_e = entity_feature_dim()
    d_g = global_feature_dim()

    spatial = np.zeros((seq_len, SPATIAL_CHANNELS, ROOM_SIZE, ROOM_SIZE), dtype=np.float32)
    entities = np.zeros((seq_len, n_max, d_e), dtype=np.float32)
    entity_mask = np.zeros((seq_len, n_max), dtype=bool)
    entity_xy = np.zeros((seq_len, n_max, 2), dtype=np.int64)
    prev_slot = np.full((seq_len, n_max), -1, dtype=np.int64)
    my_creep_mask = np.zeros((seq_len, n_max), dtype=bool)
    globals_arr = np.zeros((seq_len, d_g), dtype=np.float32)
    step_valid = np.zeros((seq_len,), dtype=bool)

    active_wk_slot = np.zeros((seq_len, n_max), dtype=bool)
    mc_mt_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    mc_mt_mask = np.zeros((seq_len, n_max, 1 + n_max), dtype=bool)
    mc_mt_mask[:, :, 0] = True
    mc_wk_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    mc_wk_mask = np.zeros((seq_len, n_max, NUM_WORK_OPS), dtype=bool)
    mc_pt_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    mc_pt_mask = np.zeros((seq_len, n_max, n_max), dtype=bool)

    ms_slot_mask = np.zeros((seq_len, n_max), dtype=bool)
    ms_op_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    ms_op_mask = np.zeros((seq_len, n_max, NUM_SPAWN_OPS), dtype=bool)
    ms_dir_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    ms_dir_mask = np.zeros((seq_len, n_max, NUM_SPAWN_DIRS), dtype=bool)
    ms_pt_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    ms_pt_mask = np.zeros((seq_len, n_max, n_max), dtype=bool)
    ms_has_body = np.zeros((seq_len, n_max), dtype=bool)
    ms_body_tok = np.zeros((seq_len, n_max, MAX_CREEP_SIZE + 1), dtype=np.int64)
    ms_body_len = np.zeros((seq_len, n_max), dtype=np.int64)
    ms_body_en = np.zeros((seq_len, n_max), dtype=np.int64)

    mt_slot_mask = np.zeros((seq_len, n_max), dtype=bool)
    mt_op_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    mt_op_mask = np.zeros((seq_len, n_max, NUM_TOWER_OPS), dtype=bool)
    mt_pt_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    mt_pt_mask = np.zeros((seq_len, n_max, n_max), dtype=bool)

    ml_slot_mask = np.zeros((seq_len, n_max), dtype=bool)
    ml_tgt = np.full((seq_len, n_max), -1, dtype=np.int64)
    ml_mask = np.zeros((seq_len, n_max, 1 + n_max), dtype=bool)

    btype_tgt = np.full((seq_len,), -1, dtype=np.int64)
    btype_mask = np.zeros((seq_len, NUM_BUILD_TYPES), dtype=bool)
    bxy_idx = np.full((seq_len,), -1, dtype=np.int64)
    bxy_mask = np.zeros((seq_len, ROOM_SIZE * ROOM_SIZE), dtype=bool)

    rm_tgt = np.full((seq_len,), -1, dtype=np.int64)
    rm_mask = np.zeros((seq_len, 1 + n_max), dtype=bool)

    if t_eff > 0:
        step_valid[:t_eff] = True
        spatial[:t_eff, :3] = d["terrain_static"][None]
        globals_arr[:t_eff] = d["globals"][start:end]

        # 1. 稀疏空间通道 3..28 整窗批量回填。
        sp0, sp1, dt_sp = _window_dt(d["sp_ptr"], start, end)
        if sp1 > sp0:
            spatial[dt_sp, d["sp_ch"][sp0:sp1], d["sp_y"][sp0:sp1], d["sp_x"][sp0:sp1]] = (
                d["sp_val"][sp0:sp1].astype(np.float32)
            )

        # 2. 实体表整窗批量展开，窗口首帧 dt==0 严格截断 prev_slot=-1。
        e_sub = d["ent_ptr"][start : end + 1]
        e0, e1 = int(e_sub[0]), int(e_sub[-1])
        if e1 > e0:
            e_counts = np.diff(e_sub)
            dt_e = np.repeat(np.arange(t_eff, dtype=np.int64), e_counts)
            e_offsets = np.cumsum(e_counts) - e_counts
            slot_e = np.arange(e1 - e0, dtype=np.int64) - np.repeat(e_offsets, e_counts)
            keep = slot_e < n_max
            dt_k = dt_e[keep]
            sl_k = slot_e[keep]
            idx_k = np.arange(e0, e1, dtype=np.int64)[keep]
            src_cols = min(d["ent_feat"].shape[1], BFS_ENTITY_COL_START)
            entities[dt_k, sl_k, :src_cols] = d["ent_feat"][idx_k, :src_cols].astype(np.float32)
            entity_mask[dt_k, sl_k] = True
            entity_xy[dt_k, sl_k] = d["ent_xy"][idx_k].astype(np.int64)
            my_creep_mask[dt_k, sl_k] = (d["ent_role"][idx_k] & ROLE_MY_CREEP) != 0
            if keep_first_prev and start > 0:
                pv = d["ent_prev"][idx_k].astype(np.int64)
                prev_slot[dt_k, sl_k] = np.where((pv >= 0) & (pv < n_max), pv, -1)
            else:
                non_first = dt_k > 0
                if np.any(non_first):
                    pv = d["ent_prev"][idx_k[non_first]].astype(np.int64)
                    prev_slot[dt_k[non_first], sl_k[non_first]] = np.where((pv >= 0) & (pv < n_max), pv, -1)

        # 3b. 静态 BFS 步数特征（末 3 列统一现算，兼容历史 56 列 ent_feat）。
        if np.any(entity_mask[:t_eff]):
            grids = shard.bfs_grids()
            xs_b = np.clip(entity_xy[:t_eff, :, 0], 0, ROOM_SIZE - 1)
            ys_b = np.clip(entity_xy[:t_eff, :, 1], 0, ROOM_SIZE - 1)
            bvals = np.stack([grids[g][ys_b, xs_b] for g in range(BFS_ENTITY_FEATURE_DIM)], axis=-1) / BFS_NORM_STEPS
            entities[:t_eff, :, BFS_ENTITY_COL_START:] = bvals * entity_mask[:t_eff, :, None].astype(np.float32)

        # 3. creep 整窗批量解包（目标级移动指针 + 工作动作指针）。
        c0, c1, dt_c = _window_dt(d["mc_ptr"], start, end)
        can_mv = np.zeros((seq_len, n_max), dtype=bool)
        if c1 > c0:
            sl_c = d["mc_slot"][c0:c1].astype(np.int64)
            mv_u = unpack_uint_mask(d["mc_mv_mask"][c0:c1], NUM_MOVE_DIRS)
            can_mv[dt_c, sl_c] = mv_u[:, 1:].any(axis=1)
            mc_wk_tgt[dt_c, sl_c] = d["mc_wk_tgt"][c0:c1].astype(np.int64)
            packed_wk = unpack_uint_mask(d["mc_wk_mask"][c0:c1], NUM_WORK_OPS)
            mc_wk_mask[dt_c, sl_c] = packed_wk
            active_wk_slot[dt_c, sl_c] = True
            pt_rows = d["mc_pt_row"][c0:c1]
            mc_pt_tgt[dt_c, sl_c] = d["mc_pt_tgt"][c0:c1].astype(np.int64)
            has_p = pt_rows >= 0
            if np.any(has_p):
                mc_pt_mask[dt_c[has_p], sl_c[has_p]] = unpack_bytes_mask(d["mc_pt_mask"][pt_rows[has_p]], n_max)

        # 4. 母巢整窗批量解包。
        s0, s1, dt_s = _window_dt(d["ms_ptr"], start, end)
        if s1 > s0:
            sl_s = d["ms_slot"][s0:s1].astype(np.int64)
            ms_slot_mask[dt_s, sl_s] = True
            ms_op_tgt[dt_s, sl_s] = d["ms_op_tgt"][s0:s1].astype(np.int64)
            ms_op_mask[dt_s, sl_s] = unpack_uint_mask(d["ms_op_mask"][s0:s1], NUM_SPAWN_OPS)
            ms_dir_tgt[dt_s, sl_s] = d["ms_dir_tgt"][s0:s1].astype(np.int64)
            ms_dir_mask[dt_s, sl_s] = unpack_uint_mask(d["ms_dir_mask"][s0:s1], NUM_SPAWN_DIRS)
            pt_rows = d["ms_pt_row"][s0:s1]
            ms_pt_tgt[dt_s, sl_s] = d["ms_pt_tgt"][s0:s1].astype(np.int64)
            has_p = pt_rows >= 0
            if np.any(has_p):
                ms_pt_mask[dt_s[has_p], sl_s[has_p]] = unpack_bytes_mask(d["ms_pt_mask"][pt_rows[has_p]], n_max)
            b_rows = d["ms_body_row"][s0:s1]
            has_b = b_rows >= 0
            if np.any(has_b):
                bdt, bsl, br = dt_s[has_b], sl_s[has_b], b_rows[has_b]
                ms_has_body[bdt, bsl] = True
                ms_body_tok[bdt, bsl] = d["body_tok"][br].astype(np.int64)
                ms_body_len[bdt, bsl] = d["body_len"][br].astype(np.int64)
                ms_body_en[bdt, bsl] = d["body_en"][br].astype(np.int64)

        # 5. 塔整窗批量解包。
        w0, w1, dt_w = _window_dt(d["mt_ptr"], start, end)
        if w1 > w0:
            sl_w = d["mt_slot"][w0:w1].astype(np.int64)
            mt_slot_mask[dt_w, sl_w] = True
            mt_op_tgt[dt_w, sl_w] = d["mt_op_tgt"][w0:w1].astype(np.int64)
            mt_op_mask[dt_w, sl_w] = unpack_uint_mask(d["mt_op_mask"][w0:w1], NUM_TOWER_OPS)
            pt_rows = d["mt_pt_row"][w0:w1]
            mt_pt_tgt[dt_w, sl_w] = d["mt_pt_tgt"][w0:w1].astype(np.int64)
            has_p = pt_rows >= 0
            if np.any(has_p):
                mt_pt_mask[dt_w[has_p], sl_w[has_p]] = unpack_bytes_mask(d["mt_pt_mask"][pt_rows[has_p]], n_max)

        # 6. Link 整窗批量解包。
        l0, l1, dt_l = _window_dt(d["ml_ptr"], start, end)
        if l1 > l0:
            sl_l = d["ml_slot"][l0:l1].astype(np.int64)
            ml_slot_mask[dt_l, sl_l] = True
            ml_tgt[dt_l, sl_l] = d["ml_tgt"][l0:l1].astype(np.int64)
            ml_mask[dt_l, sl_l] = unpack_bytes_mask(d["ml_mask"][l0:l1], 1 + n_max)

        # 7. 房间全局放工地与拆撤整窗批量解包。
        btype_tgt[:t_eff] = d["btype_tgt"][start:end].astype(np.int64)
        btype_mask[:t_eff] = unpack_uint_mask(d["btype_mask"][start:end], NUM_BUILD_TYPES)
        b_rows = d["bxy_row"][start:end]
        has_bxy = b_rows >= 0
        if np.any(has_bxy):
            bdt = np.nonzero(has_bxy)[0]
            bxy_idx[bdt] = d["bxy_idx"][start:end][has_bxy].astype(np.int64)
            bxy_mask[bdt] = unpack_bytes_mask(d["bxy_mask"][b_rows[has_bxy]], ROOM_SIZE * ROOM_SIZE)

        rm_tgt[:t_eff] = d["rm_tgt"][start:end].astype(np.int64)
        rm_mask[:t_eff] = unpack_bytes_mask(d["rm_mask"][start:end], 1 + n_max)

        from zero.mask import backfill_legacy_work_masks
        backfill_legacy_work_masks(mc_wk_mask, active_wk_slot, entities, entity_mask, entity_xy, my_creep_mask, t_eff)

        # 目标级移动监督：不能移动（无 MOVE 或 fatigue>0 或孵化中）时掩码仅放行 stay(0)，非零目标改标 stay。
        lbl = shard.move_target_labels[start:end].astype(np.int64)
        allow_ptr = (can_mv[:t_eff] & my_creep_mask[:t_eff])[:, :, None]
        mc_mt_mask[:t_eff, :, 1:] = entity_mask[:t_eff][:, None, :] & (~np.eye(n_max, dtype=bool))[None]
        mc_mt_mask[:t_eff, :, 1:] &= allow_ptr
        mc_mt_tgt[:t_eff] = np.where(
            my_creep_mask[:t_eff] & (lbl >= 0),
            np.where(can_mv[:t_eff] & (lbl > 0), lbl, 0),
            -1,
        )

    return {
        "step_valid": step_valid,
        "spatial": spatial,
        "entities": entities,
        "entity_mask": entity_mask,
        "entity_xy": entity_xy,
        "prev_slot": prev_slot,
        "my_creep_mask": my_creep_mask,
        "globals": globals_arr,
        "mc_mt_tgt": mc_mt_tgt,
        "mc_mt_mask": mc_mt_mask,
        "mc_wk_tgt": mc_wk_tgt,
        "mc_wk_mask": mc_wk_mask,
        "mc_pt_tgt": mc_pt_tgt,
        "mc_pt_mask": mc_pt_mask,
        "ms_slot_mask": ms_slot_mask,
        "ms_op_tgt": ms_op_tgt,
        "ms_op_mask": ms_op_mask,
        "ms_dir_tgt": ms_dir_tgt,
        "ms_dir_mask": ms_dir_mask,
        "ms_pt_tgt": ms_pt_tgt,
        "ms_pt_mask": ms_pt_mask,
        "ms_has_body": ms_has_body,
        "ms_body_tok": ms_body_tok,
        "ms_body_len": ms_body_len,
        "ms_body_en": ms_body_en,
        "mt_slot_mask": mt_slot_mask,
        "mt_op_tgt": mt_op_tgt,
        "mt_op_mask": mt_op_mask,
        "mt_pt_tgt": mt_pt_tgt,
        "mt_pt_mask": mt_pt_mask,
        "ml_slot_mask": ml_slot_mask,
        "ml_tgt": ml_tgt,
        "ml_mask": ml_mask,
        "btype_tgt": btype_tgt,
        "btype_mask": btype_mask,
        "bxy_idx": bxy_idx,
        "bxy_mask": bxy_mask,
        "rm_tgt": rm_tgt,
        "rm_mask": rm_mask,
    }


class SequenceChunkDataset(Dataset[dict[str, torch.Tensor]]):
    """按连续时间窗口切片的 BC 训练集（支持对含工地/孵化/拆撤/开局的关键窗口温和过采样）。

    burn_in>0 时每个样本在主窗 `[st, st+seq_len)` 前拼接最多 burn_in 帧连续前缀（不足处在左侧补零），
    供 compute_bc_loss 以无梯度预热方式初始化 GRU 隐状态，主窗标签长度仍为 seq_len。
    """

    def __init__(
        self,
        shards: list[EpisodeShard],
        seq_len: int = 32,
        stride: int = 16,
        oversample_build: int = 4,
        oversample_spawn: int = 0,
        oversample_remove: int = 6,
        oversample_start: int = 10,
        augment_d4: bool = False,
        phase_balanced: bool = False,
        rcl1_ratio: float = 0.35,
        build_ratio: float = 0.15,
        rcl2_general_ratio: float = 0.50,
        sampler_seed: int = 42,
        burn_in: int = 0,
    ) -> None:
        self.shards = shards
        self.seq_len = seq_len
        self.burn_in = max(0, int(burn_in))
        self.stride = stride
        self.augment_d4 = augment_d4
        self.phase_balanced = bool(phase_balanced)
        self.phase_targets = (float(rcl1_ratio), float(build_ratio), float(rcl2_general_ratio))
        self.base_windows: list[tuple[int, int]] = []
        self.indices: list[tuple[int, int]] = []
        self.event_stats = {"build_win": 0, "spawn_win": 0, "remove_win": 0, "tower_win": 0, "start_win": 0}
        self.phase_buckets: dict[str, list[int]] = {"rcl1": [], "rcl2_build": [], "rcl2_general": []}

        if self.phase_balanced:
            pool: list[tuple[int, int]] = []
            for ei, sh in enumerate(shards):
                t_rcl2 = rcl1_end_tick(sh.data)
                for st, ph in classify_episode_windows(sh, self.seq_len, self.stride, t_rcl2):
                    self.base_windows.append((ei, st))
                    self.phase_buckets[ph].append(len(pool))
                    pool.append((ei, st))
            pos_indices = build_phase_balanced_indices(
                self.phase_buckets, self.phase_targets, total_samples=max(len(pool), 1), seed=sampler_seed
            )
            self.indices = [pool[i] for i in pos_indices]
            self.event_stats.update(
                start_win=len(self.phase_buckets["rcl1"]),
                build_win=len(self.phase_buckets["rcl2_build"]),
            )
            return

        for ei, sh in enumerate(shards):
            max_start = max(1, sh.end_tick - seq_len + 1)
            for st in range(0, max_start, stride):
                item = (ei, st)
                self.base_windows.append(item)
                self.indices.append(item)
                if st < 256 and oversample_start > 0:
                    self.event_stats["start_win"] += 1
                    self.indices.extend([item] * oversample_start)
                nb, ns, nr, nt = sh.event_counts_for_window(st, seq_len)
                if nb > 0:
                    self.event_stats["build_win"] += 1
                    self.indices.extend([item] * max(0, oversample_build))
                if ns > 0:
                    self.event_stats["spawn_win"] += 1
                    self.indices.extend([item] * max(0, oversample_spawn))
                if nr > 0:
                    self.event_stats["remove_win"] += 1
                    self.indices.extend([item] * max(0, oversample_remove))
                if nt > 0:
                    self.event_stats["tower_win"] += 1

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ei, st = self.indices[idx]
        b_in = min(self.burn_in, int(st))
        s_start = int(st) - b_in
        arrs = slice_episode_chunk(
            self.shards[ei], s_start, b_in + self.seq_len, keep_first_prev=(s_start > 0)
        )
        b_pad = self.burn_in - b_in
        if b_pad > 0:
            t_len = b_in + self.seq_len
            padded: dict[str, np.ndarray] = {}
            for k, v in arrs.items():
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == t_len:
                    padded[k] = np.concatenate([np.zeros((b_pad, *v.shape[1:]), dtype=v.dtype), v], axis=0)
                else:
                    padded[k] = v
            padded["prev_slot"][:b_pad] = -1
            arrs = padded
        if self.augment_d4:
            arrs = apply_d4_to_chunk(arrs, int(np.random.randint(0, 8)))
        return {k: torch.from_numpy(v) for k, v in arrs.items()}


class ThreadPrefetchLoader:
    """轻量后台线程预取包装器：NumPy 向量化解包释放 GIL，零多进程分片拷贝开销。"""

    def __init__(self, loader: DataLoader[dict[str, torch.Tensor]], prefetch: int = 2) -> None:
        self.loader = loader
        self.prefetch = max(1, int(prefetch))

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        q: queue.Queue[object] = queue.Queue(maxsize=self.prefetch)
        sentinel = object()
        stop_evt = threading.Event()
        err_box: list[BaseException] = []

        def _producer() -> None:
            try:
                for batch in self.loader:
                    while not stop_evt.is_set():
                        try:
                            q.put(batch, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if stop_evt.is_set():
                        break
            except BaseException as exc:
                err_box.append(exc)
            finally:
                while not stop_evt.is_set():
                    try:
                        q.put(sentinel, timeout=0.1)
                        break
                    except queue.Full:
                        continue

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    if err_box:
                        raise err_box[0]
                    break
                yield item  # type: ignore[misc]
        finally:
            stop_evt.set()
            th.join(timeout=1.0)


class StatefulStreamBatcher:
    """B 路并行流式整局切片器：无重叠连续推进（stride=seq_len），同一局内锁定 D4 变换编号。

    当分片数少于 batch_size 时，初始各路按局内相位错开起点，避免同一局被复制成 B 条完全锁步的重复流；
    各路首次进入或整局回绕时 reset_mask=True，续窗通过 keep_first_prev=True 延续跨帧身份链。
    """

    def __init__(
        self,
        shards: list[EpisodeShard],
        batch_size: int = 8,
        seq_len: int = 32,
        augment_d4: bool = False,
        seed: int = 42,
    ) -> None:
        if not shards:
            raise ValueError("StatefulStreamBatcher requires at least 1 shard")
        self.shards = shards
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.augment_d4 = bool(augment_d4)
        self._rng = np.random.default_rng(seed)
        self._order: list[int] = []
        self._stream_ep = [0] * self.batch_size
        self._stream_cur = [0] * self.batch_size
        self._stream_sym = [0] * self.batch_size
        self._stream_need_reset = [True] * self.batch_size
        self._refill_order()
        for b in range(self.batch_size):
            self._assign_next_episode(b)
            if len(self.shards) < self.batch_size:
                sh = self.shards[self._stream_ep[b]]
                max_off = max(0, sh.end_tick - 1)
                self._stream_cur[b] = min(max_off, (b * sh.end_tick) // self.batch_size)

    def _refill_order(self) -> None:
        perm = self._rng.permutation(len(self.shards)).tolist()
        self._order.extend(perm)

    def _assign_next_episode(self, b: int) -> None:
        if not self._order:
            self._refill_order()
        self._stream_ep[b] = self._order.pop()
        self._stream_cur[b] = 0
        self._stream_sym[b] = int(self._rng.integers(0, 8)) if self.augment_d4 else 0
        self._stream_need_reset[b] = True

    def next_batch(self) -> dict[str, torch.Tensor]:
        chunks: list[dict[str, np.ndarray]] = []
        resets = np.zeros((self.batch_size,), dtype=bool)
        for b in range(self.batch_size):
            sh = self.shards[self._stream_ep[b]]
            if self._stream_cur[b] >= sh.end_tick:
                self._assign_next_episode(b)
                sh = self.shards[self._stream_ep[b]]
            st = self._stream_cur[b]
            is_reset = self._stream_need_reset[b] or (st == 0)
            resets[b] = is_reset
            arrs = slice_episode_chunk(sh, st, self.seq_len, keep_first_prev=(not is_reset))
            if self._stream_sym[b] != 0:
                arrs = apply_d4_to_chunk(arrs, self._stream_sym[b])
            chunks.append(arrs)
            self._stream_cur[b] = st + self.seq_len
            self._stream_need_reset[b] = (self._stream_cur[b] >= sh.end_tick)
        out = {k: torch.from_numpy(np.stack([c[k] for c in chunks], axis=0)) for k in chunks[0]}
        out["reset_mask"] = torch.from_numpy(resets)
        return out

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        while True:
            yield self.next_batch()


def rcl1_end_tick(data: dict[str, np.ndarray]) -> int:
    """返回该分片真实 RCL 1→2 切换帧下标（首帧 RCL>=2 的 tick；未达 RCL2 返回 num_ticks）。"""
    g = np.asarray(data["globals"])
    rows = np.nonzero(g[:, 2] > 0.5)[0]
    return int(rows[0]) if rows.size else int(data["num_ticks"])


def classify_episode_windows(
    sh: EpisodeShard,
    seq_len: int,
    stride: int,
    t_rcl2: int | None = None,
) -> list[tuple[int, str]]:
    """将单局窗口 `[st, st+seq_len)` 划分为 `rcl1` / `rcl2_build` / `rcl2_general` 三类。

    - `rcl1`：窗口起点严格在 RCL1→2 切换点之前；
    - `rcl2_build`：窗口含放工地帧（`btype_tgt > 0`）或含活跃施工工作动作帧（`mc_wk_tgt == build` 且标签合法）；
    - `rcl2_general`：其余 RCL2 阶段窗口。
    """
    cut = int(rcl1_end_tick(sh.data) if t_rcl2 is None else t_rcl2)
    end_lim = int(sh.end_tick)
    d = sh.data
    build_op = WORK_OP_TO_IDX["build"]
    out: list[tuple[int, str]] = []
    for st in range(0, max(1, end_lim - seq_len + 1), stride):
        if st < cut:
            ph = "rcl1"
        else:
            win_end = min(end_lim, st + seq_len)
            has_site = bool((d["btype_tgt"][st:win_end] > 0).any())
            c0, c1 = int(d["mc_ptr"][st]), int(d["mc_ptr"][win_end])
            wk = d["mc_wk_tgt"][c0:c1] if c1 > c0 else np.empty(0, dtype=np.int8)
            has_build_work = bool((wk == build_op).any())
            ph = "rcl2_build" if (has_site or has_build_work) else "rcl2_general"
        out.append((int(st), ph))
    return out


def compute_phase_distribution(shards: list[EpisodeShard], seq_len: int = 32, stride: int = 16) -> dict[str, float | int]:
    """统计窗口级与帧级阶段配比（纯函数，供数据体检与均衡配比打印）。"""
    win_counts = {"rcl1": 0, "rcl2_build": 0, "rcl2_general": 0}
    frame_rcl1 = frame_total = frame_build_op = 0
    for sh in shards:
        cut = rcl1_end_tick(sh.data)
        t_eff = int(sh.end_tick)
        frame_rcl1 += min(cut, t_eff)
        frame_total += t_eff
        frame_build_op += int((sh.data["btype_tgt"][:t_eff] > 0).sum())
        for _, ph in classify_episode_windows(sh, seq_len, stride, cut):
            win_counts[ph] += 1
    tot_w = max(1, sum(win_counts.values()))
    return {
        "windows": win_counts,
        "win_share_rcl1": win_counts["rcl1"] / tot_w,
        "win_share_build": win_counts["rcl2_build"] / tot_w,
        "win_share_rcl2_general": win_counts["rcl2_general"] / tot_w,
        "frame_rcl1_share": frame_rcl1 / max(1, frame_total),
        "frame_build_site_count": frame_build_op,
    }


def build_phase_balanced_indices(
    buckets: dict[str, list[int]],
    ratios: tuple[float, float, float],
    total_samples: int,
    seed: int = 42,
) -> list[int]:
    """按目标占比 (rcl1, build, general) 从索引桶确定性有放回抽样生成训练下标序列。"""
    keys = ("rcl1", "rcl2_build", "rcl2_general")
    non_empty = [k for k in keys if buckets.get(k)]
    if not non_empty:
        return []
    r = np.asarray(ratios, dtype=np.float64)
    r = np.clip(r, 0.0, None)
    mask = np.asarray([1.0 if buckets.get(k) else 0.0 for k in keys])
    w = r * mask
    if w.sum() <= 0:
        w = mask
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    out: list[int] = []
    n_total = max(1, int(total_samples))
    for key, share in zip(keys, w):
        cnt = int(round(share * n_total))
        b = buckets.get(key, [])
        if not b or cnt <= 0:
            continue
        choice = rng.integers(0, len(b), size=cnt)
        out.extend(int(b[int(i)]) for i in choice)
    rng.shuffle(out)
    return out


def apply_rcl2_curriculum(shards: list[EpisodeShard], post_ticks: int = 300) -> list[EpisodeShard]:
    """把训练分片有效长度截断到 `首个 RCL 2 tick + post_ticks`（不拷贝底层 CSR 数组）。"""
    for sh in shards:
        g = np.asarray(sh.data["globals"])
        rows = np.nonzero(g[:, 2] > 0.5)[0]
        t_rcl2 = int(rows[0]) if rows.size else int(sh.num_ticks)
        sh.end_tick = max(1, min(int(sh.num_ticks), t_rcl2 + int(post_ticks)))
    return shards


def load_shards_from_dir(packed_dir: str | Path, max_seed_exclusive: int = 500) -> list[EpisodeShard]:
    """加载指定目录下严格 `< max_seed_exclusive` 的训练分片，杜绝验证/盲测集泄漏。"""
    pdir = Path(packed_dir)
    shards: list[EpisodeShard] = []
    for path in sorted(pdir.glob("seed_*.npz")):
        sh = EpisodeShard.load(path)
        if sh.seed >= max_seed_exclusive:
            raise ValueError(f"严禁将验证或盲测种子 {sh.seed} 混入训练集 ({path})！")
        shards.append(sh)
    return shards
