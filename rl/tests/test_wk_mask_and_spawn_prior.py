"""修复 1（旧 12 位 mc_wk_mask 高位物理补齐）与修复 2（spawn 先验不加正样本偏置）反例测试。

红线约束：测试同时确认 `mask.py` 的物理掩码 100% 保持官方规则（不因修复而在推理掩码中硬禁任何 API）。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from zero.dataset import EpisodeShard, slice_episode_chunk
from zero.learner_bc import BCLossWeights, compute_bc_loss
from zero.mask import compute_action_masks
from zero.model import ScreepsZeroNet
from zero.obs import encode_observation
from zero.schema import (
    BODY_PART_TO_IDX,
    ENTITY_KIND_TO_IDX,
    N_MAX_ENTITIES,
    NUM_ENTITY_KINDS,
    STRUCTURE_TO_IDX,
    WORK_OP_TO_IDX,
)
from zero.packer import _pack_bool_bits


def _tiny_old12_shard() -> EpisodeShard:
    # 单帧：2 个己方活跃 creep（槽位 0、1），1 个己方正孵化 creep（槽位 2），1 个 source（槽位 3），1 个 extension 建筑（槽位 4）
    # creep0 紧邻 extension(25,25) 在 (24,25) 且有 work -> dismantle 应补齐 True；creep1 远离建筑无 work -> dismantle 为 False，suicide 均 True。
    t_total = 2
    d: dict = {
        "seed": np.int32(12), "num_ticks": np.int32(t_total),
        "terrain_static": np.stack([np.ones((50, 50), np.uint8), np.zeros((50, 50), np.uint8), np.zeros((50, 50), np.uint8)]),
        "globals": np.zeros((t_total, 31), np.float32),
        "sp_ptr": np.zeros(t_total + 1, np.int32), "sp_ch": np.empty(0, np.uint8), "sp_y": np.empty(0, np.uint8), "sp_x": np.empty(0, np.uint8), "sp_val": np.empty(0, np.float16),
        "ent_ptr": [], "ent_feat": [], "ent_xy": [], "ent_role": [], "ent_prev": [],
        "mc_ptr": [], "mc_slot": [], "mc_mv_tgt": [], "mc_mv_mask": [], "mc_wk_tgt": [], "mc_wk_mask": [], "mc_pt_tgt": [], "mc_pt_row": [], "mc_pt_mask": [],
        "ms_ptr": np.zeros(t_total + 1, np.int32), "ms_slot": np.empty(0, np.int8), "ms_op_tgt": np.empty(0, np.int8), "ms_op_mask": np.empty(0, np.uint8),
        "ms_dir_tgt": np.empty(0, np.int8), "ms_dir_mask": np.empty(0, np.uint8), "ms_pt_tgt": np.empty(0, np.int16), "ms_pt_row": np.empty(0, np.int32),
        "ms_pt_mask": np.empty((0, 12), np.uint8), "ms_body_row": np.full(t_total, -1, np.int32),
        "body_tok": np.zeros((0, 51), np.uint8), "body_len": np.zeros(0, np.uint8), "body_en": np.zeros(0, np.uint16),
        "mt_ptr": np.zeros(t_total + 1, np.int32), "mt_slot": np.empty(0, np.uint8), "mt_op_tgt": np.empty(0, np.int8), "mt_op_mask": np.empty(0, np.uint8),
        "mt_pt_tgt": np.empty(0, np.int16), "mt_pt_row": np.empty(0, np.int32), "mt_pt_mask": np.empty((0, 12), np.uint8),
        "ml_ptr": np.zeros(t_total + 1, np.int32), "ml_slot": np.empty(0, np.uint8), "ml_tgt": np.empty(0, np.int16), "ml_mask": np.empty((0, 13), np.uint8),
        "btype_tgt": np.zeros(t_total, np.int8), "btype_mask": np.full(t_total, 1, np.uint32), "bxy_idx": np.full(t_total, -1, np.int32),
        "bxy_row": np.full(t_total, -1, np.int32), "bxy_mask": np.empty((0, 313), np.uint8),
        "rm_tgt": np.zeros(t_total, np.int16), "rm_mask": np.ones((t_total, 13), np.uint8),
    }
    ent_ptr = [0]
    mc_ptr = [0]
    ents_base = [
        ("c0", "creep", 24, 25, False, True, False),
        ("c1", "creep", 10, 10, False, False, False),
        ("c2", "creep", 25, 26, True, True, True),
        ("src", "source", 20, 20, False, False, False),
        ("ex", "structure", 25, 25, False, False, False),
    ]
    mc_mask_12bit = (1 << 0) | (1 << WORK_OP_TO_IDX["harvest"])  # 旧 12 位掩码，高位 12/13 不存在（存储宽度仅 12）
    for t in range(t_total):
        for cid, kind, x, y, spawning, has_work, _ in ents_base:
            vec = np.zeros(56, np.float32)
            vec[ENTITY_KIND_TO_IDX[kind]] = 1.0
            off = NUM_ENTITY_KINDS + 16 + 3 + 2 + 4 + 3
            if kind == "structure":
                vec[NUM_ENTITY_KINDS + STRUCTURE_TO_IDX["extension"]] = 1.0
                vec[30] = 1.0  # hits / hitsMax
            vec[off + 2] = 1.0 if spawning else 0.0
            if kind == "creep" and has_work:
                from zero.schema import NUM_BODY_PARTS, BODY_PARTS
                vec[off + 3 + NUM_BODY_PARTS + BODY_PARTS.index("work")] = 0.02
            d["ent_feat"].append(vec)
            d["ent_xy"].append((x, y))
            d["ent_role"].append(1 if kind == "creep" and not spawning else 0)
            d["ent_prev"].append(-1)
        ent_ptr.append(len(d["ent_xy"]))
        # mc_slot 对应 packer 写入的所有己方 creep（含孵化中槽位，其掩码只有 noop）
        for s, (cid, kind, x, y, spawning, has_work, _) in enumerate(ents_base):
            if kind != "creep":
                continue
            d["mc_slot"].append(s)
            d["mc_mv_tgt"].append(0)
            d["mc_mv_mask"].append(1 if spawning else (1 | (1 << 3)))
            d["mc_wk_tgt"].append(0)  # 老师全部 noop
            d["mc_wk_mask"].append(1 if spawning else mc_mask_12bit)
            d["mc_pt_tgt"].append(-1)
            d["mc_pt_row"].append(-1)
        mc_ptr.append(len(d["mc_slot"]))

    d["ent_ptr"] = np.asarray(ent_ptr, np.int32)
    d["ent_feat"] = np.asarray(d["ent_feat"], np.float16)
    d["ent_xy"] = np.asarray(d["ent_xy"], np.uint8)
    d["ent_role"] = np.asarray(d["ent_role"], np.uint8)
    d["ent_prev"] = np.asarray(d["ent_prev"], np.int16)
    d["mc_ptr"] = np.asarray(mc_ptr, np.int32)
    d["mc_slot"] = np.asarray(d["mc_slot"], np.int8)
    d["mc_mv_tgt"] = np.asarray(d["mc_mv_tgt"], np.int8)
    d["mc_mv_mask"] = np.asarray(d["mc_mv_mask"], np.uint16)
    d["mc_wk_tgt"] = np.asarray(d["mc_wk_tgt"], np.int8)
    d["mc_wk_mask"] = np.asarray(d["mc_wk_mask"], np.uint16)
    d["mc_pt_tgt"] = np.asarray(d["mc_pt_tgt"], np.int16)
    d["mc_pt_row"] = np.asarray(d["mc_pt_row"], np.int32)
    d["mc_pt_mask"] = np.asarray(d["mc_pt_mask"], np.uint8).reshape(-1, 12)
    return EpisodeShard(path=Path("synthetic12.npz"), seed=12, num_ticks=t_total, data=d)


def test_old_12bit_mc_wk_mask_backfills_physical_suicide_dismantle_and_grad():
    from zero.schema import WORK_OPS
    su_idx = WORK_OPS.index("suicide")
    dm_idx = WORK_OPS.index("dismantle")
    sh = _tiny_old12_shard()
    chunk = slice_episode_chunk(sh, 0, 2)
    # 槽位 0：活跃且有 work、紧邻 extension -> suicide 与 dismantle 均为 True
    assert bool(chunk["mc_wk_mask"][0, 0, su_idx])
    assert bool(chunk["mc_wk_mask"][0, 0, dm_idx])
    # 槽位 1：活跃但无 work 且远离建筑 -> suicide True，dismantle False（纯物理规则）
    assert bool(chunk["mc_wk_mask"][0, 1, su_idx])
    assert not bool(chunk["mc_wk_mask"][0, 1, dm_idx])
    # 槽位 2：孵化中（mask.py 对孵化中仅放行 noop）-> suicide False
    assert not bool(chunk["mc_wk_mask"][0, 2, su_idx])

    # 1 步 compute_bc_loss 后 creep_work 在 suicide/dismantle 行梯度非零（因为 noop 正标签与这两类负标签均合法参与 CE）
    torch.manual_seed(0)
    model = ScreepsZeroNet(dropout=0.0)
    b = {k: torch.from_numpy(v[None].repeat(2, axis=0)) for k, v in chunk.items()}
    b["step_valid"][:] = True
    out = compute_bc_loss(model, b)
    out.total.backward()
    grad = model.heads.creep_work.weight.grad
    assert grad is not None
    assert float(grad[su_idx].abs().sum()) > 0.0, "suicide 行应收到来自合法掩码内负标签的非零梯度"
    assert float(grad[dm_idx].abs().sum()) > 0.0, "dismantle 行应收到非零梯度"


def test_default_spawn_boost_has_no_prior_distortion_and_masks_stay_physical():
    # 默认 BCLossWeights 对 createCreep 的正样本加权应与显式 1.0 完全一致（不引入额外触发偏置）
    w_def = BCLossWeights()
    w_one = BCLossWeights(spawn_op_create_boost=1.0)
    assert w_def.spawn_op_create_boost == w_one.spawn_op_create_boost

    # mask.py 仍保持 100% 官方物理掩码：活跃 creep 的 suicide 合法放行、无 MOVE 体不被新增人工禁令改变
    tstr = "0" * 2500
    snap = {
        "room": "W1N1", "tick": 10, "userId": "u",
        "creeps": [{"id": "c_no_mv", "user": "u", "x": 10, "y": 10, "energy": 0, "storeCapacity": 50, "fatigue": 0, "ttl": 1000, "hits": 100, "hitsMax": 100, "body": [{"type": "work", "hits": 100}]}],
        "structures": [{"id": "sp", "type": "spawn", "x": 12, "y": 10, "user": "u", "energy": 300, "energyCapacity": 300, "hits": 5000, "hitsMax": 5000}],
        "constructionSites": [], "sources": [{"id": "s", "x": 5, "y": 5, "energy": 1000, "energyCapacity": 3000}],
        "controller": {"id": "ctl", "x": 30, "y": 30, "level": 1, "user": "u", "progress": 0, "progressTotal": 200},
        "resources": [], "tombstones": [], "ruins": [], "minerals": [], "energyAvailable": 300, "energyCapacityAvailable": 300,
    }
    obs = encode_observation(snap, tstr)
    m = compute_action_masks(snap, tstr, obs)
    assert m.creep_work["c_no_mv"][WORK_OP_TO_IDX["suicide"]] is True or bool(m.creep_work["c_no_mv"][WORK_OP_TO_IDX["suicide"]])
