"""单一真源词表（schema）与观测编码器（obs）单元测试。"""

from __future__ import annotations

import numpy as np

from zero.obs import encode_observation
from zero.schema import (
    BODY_PARTS,
    BODYPART_COST,
    N_MAX_ENTITIES,
    ROOM_SIZE,
    SPATIAL_CHANNELS,
    STRUCTURES_16,
    STRUCTURES_ACTIVE_1_5,
    STRUCTURES_RESERVED_6_8,
    controller_limit,
    entity_feature_dim,
    global_feature_dim,
)


def _plain_terrain() -> str:
    return "0" * (ROOM_SIZE * ROOM_SIZE)


def _minimal_snapshot() -> dict:
    return {
        "tick": 42,
        "room": "E1S1",
        "userId": "u1",
        "energyAvailable": 300,
        "energyCapacityAvailable": 300,
        "structureEnergyTotal": 300,
        "aliveWorkParts": 2,
        "controller": {
            "id": "ctrl1",
            "x": 20,
            "y": 20,
            "user": "u1",
            "level": 2,
            "progress": 1000,
            "progressTotal": 45000,
        },
        "sources": [
            {"id": "src1", "x": 10, "y": 10, "energy": 2500, "energyCapacity": 3000, "ticksToRegeneration": 150},
        ],
        "minerals": [
            {"id": "min1", "x": 40, "y": 40, "mineralType": "H", "mineralAmount": 50000},
        ],
        "structures": [
            {
                "id": "sp1",
                "type": "spawn",
                "user": "u1",
                "x": 25,
                "y": 25,
                "hits": 5000,
                "hitsMax": 5000,
                "energy": 300,
                "energyCapacity": 300,
                "cooldown": 0,
                "isPublic": False,
                "spawning": None,
            },
            {
                "id": "rd1",
                "type": "road",
                "user": None,
                "x": 26,
                "y": 25,
                "hits": 5000,
                "hitsMax": 5000,
                "energy": 0,
                "energyCapacity": 0,
            },
            {
                "id": "ct1",
                "type": "container",
                "user": None,
                "x": 26,
                "y": 25,
                "hits": 250000,
                "hitsMax": 250000,
                "energy": 100,
                "energyCapacity": 2000,
            },
        ],
        "constructionSites": [
            {
                "id": "cs1",
                "structureType": "extension",
                "user": "u1",
                "x": 27,
                "y": 25,
                "progress": 500,
                "progressTotal": 3000,
            }
        ],
        "creeps": [
            {
                "id": "cr1",
                "name": "c1",
                "user": "u1",
                "x": 24,
                "y": 25,
                "hits": 200,
                "hitsMax": 200,
                "energy": 25,
                "storeCapacity": 50,
                "ttl": 1400,
                "fatigue": 0,
                "spawning": False,
                "body": [{"type": "work", "hits": 100}, {"type": "carry", "hits": 50}, {"type": "move", "hits": 50}],
            }
        ],
        "resources": [{"id": "en1", "x": 23, "y": 25, "resourceType": "energy", "amount": 50}],
        "tombstones": [],
        "ruins": [],
    }


def test_vocabularies_and_quotas():
    assert len(STRUCTURES_ACTIVE_1_5) == 9
    assert len(STRUCTURES_RESERVED_6_8) == 7
    assert len(STRUCTURES_16) == 16
    assert len(BODY_PARTS) == 8
    assert set(BODY_PARTS) == set(BODYPART_COST.keys())
    assert controller_limit("tower", 2) == 0
    assert controller_limit("tower", 3) == 1
    assert controller_limit("extension", 2) == 5
    assert controller_limit("extension", 3) == 10
    assert controller_limit("storage", 4) == 1
    assert controller_limit("link", 5) == 2
    assert controller_limit("lab", 5) == 0
    assert controller_limit("lab", 6) == 3


def test_obs_shapes_and_stacked_layers():
    snap = _minimal_snapshot()
    obs = encode_observation(snap, _plain_terrain())
    assert obs.spatial.shape == (SPATIAL_CHANNELS, ROOM_SIZE, ROOM_SIZE)
    assert obs.spatial.dtype == np.float32
    assert obs.entities.shape == (N_MAX_ENTITIES, entity_feature_dim())
    assert obs.entities.dtype == np.float32
    assert obs.globals.shape == (global_feature_dim(),)
    assert obs.globals.dtype == np.float32

    # 同格 (26, 25) 叠加道路（下标 2 -> 通道 9）与容器（下标 5 -> 通道 12）。
    assert obs.spatial[7 + 2, 25, 26] == 1.0
    assert obs.spatial[7 + 5, 25, 26] == 1.0
    assert obs.spatial[27, 25, 24] == 1.0  # 己方 creep
    assert obs.spatial[28, 25, 24] == 0.0  # 无敌方 creep
    assert obs.spatial[26, 25, 23] > 0.0   # 地面掉落能量
    assert obs.spatial[25, 25, 27] > 0.0   # 工地剩余进度
    assert obs.entity_mask.sum() == len(obs.entity_ids)
    assert "sp1" in obs.entity_id_to_idx
    assert "cr1" in obs.entity_id_to_idx


def test_obs_counts_neutral_public_structures_in_globals():
    """回归测试：user=None 的道路、容器、建筑墙壁须计入剩余可建配额统计，与 mask_room 一致。"""
    snap = _minimal_snapshot()
    snap["structures"].append(
        {
            "id": "cw1",
            "type": "constructedWall",
            "user": None,
            "x": 28,
            "y": 25,
            "hits": 300000000,
            "hitsMax": 300000000,
            "energy": 0,
            "energyCapacity": 0,
        }
    )
    obs = encode_observation(snap, _plain_terrain())
    # globals 布局：tick(1) + rcl_onehot(8) + ctrl_prog(1) + energy(3) + counts(2) = 15，随后是 16 种建筑剩余配额比例。
    off_g = 15
    # RCL 2 配额：road=2500（已有 1），container=5（已有 1），constructedWall=2500（已有 1）。
    assert abs(obs.globals[off_g + 2] - (2499.0 / 2500.0)) < 1e-6
    assert abs(obs.globals[off_g + 5] - (4.0 / 5.0)) < 1e-6
    assert abs(obs.globals[off_g + 3] - (2499.0 / 2500.0)) < 1e-6
