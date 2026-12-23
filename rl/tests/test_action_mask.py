"""反例 1（唯一母巢防自杀硬锁）及 `zero.mask` 二阶边界单元测试。"""

from __future__ import annotations

from zero.mask import compute_action_masks, compute_body_step_mask
from zero.obs import encode_observation
from zero.schema import BUILD_TYPE_TO_IDX, DIR_OFFSETS, NUM_MOVE_DIRS, ROOM_SIZE, STRUCTURES_RESERVED_6_8, TOWER_OP_TO_IDX, WORK_OP_TO_IDX


def _terrain_with_walls(walls: list[tuple[int, int]] | None = None) -> str:
    grid = ["0"] * (ROOM_SIZE * ROOM_SIZE)
    for x, y in walls or []:
        grid[y * ROOM_SIZE + x] = "1"
    return "".join(grid)


def _base_snapshot(**overrides) -> dict:
    snap = {
        "tick": 10,
        "room": "E1S1",
        "userId": "u1",
        "energyAvailable": 300,
        "energyCapacityAvailable": 300,
        "controller": {"id": "ctrl1", "x": 20, "y": 20, "user": "u1", "level": 3, "progress": 0, "progressTotal": 135000},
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
                "energy": 300,
                "energyCapacity": 300,
                "spawning": None,
            }
        ],
        "constructionSites": [],
        "creeps": [],
        "resources": [],
        "tombstones": [],
        "ruins": [],
    }
    snap.update(overrides)
    return snap


def test_counterexample_1_unique_spawn_cannot_be_destroyed():
    # 场上仅剩唯一母巢时，remove_ptr 必须永久禁止拆除该母巢。
    snap = _base_snapshot(
        structures=[
            {"id": "sp1", "type": "spawn", "user": "u1", "x": 25, "y": 25, "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300, "spawning": None},
            {"id": "ext1", "type": "extension", "user": "u1", "x": 26, "y": 25, "hits": 1000, "hitsMax": 1000, "energy": 50, "energyCapacity": 50},
        ],
        constructionSites=[
            {"id": "cs1", "structureType": "road", "user": "u1", "x": 27, "y": 25, "progress": 0, "progressTotal": 300},
        ],
    )
    t = _terrain_with_walls()
    obs = encode_observation(snap, t)
    masks = compute_action_masks(snap, t, obs)

    sp1_idx = obs.entity_id_to_idx["sp1"]
    ext1_idx = obs.entity_id_to_idx["ext1"]
    cs1_idx = obs.entity_id_to_idx["cs1"]
    assert not masks.remove_ptr[1 + sp1_idx], "防自杀硬锁必须禁止拆除唯一母巢"
    assert masks.remove_ptr[1 + ext1_idx], "其余己方建筑仍可正常拆除"
    assert masks.remove_ptr[1 + cs1_idx], "工地仍可正常撤销"

    # 当房内存在第 2 座己方母巢时，两座母巢均可点选拆除。
    snap2 = _base_snapshot(
        structures=[
            {"id": "sp1", "type": "spawn", "user": "u1", "x": 25, "y": 25, "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300, "spawning": None},
            {"id": "sp2", "type": "spawn", "user": "u1", "x": 30, "y": 25, "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300, "spawning": None},
        ]
    )
    obs2 = encode_observation(snap2, t)
    masks2 = compute_action_masks(snap2, t, obs2)
    assert masks2.remove_ptr[1 + obs2.entity_id_to_idx["sp1"]]
    assert masks2.remove_ptr[1 + obs2.entity_id_to_idx["sp2"]]


def test_boundary_edges_and_fatigue_and_walkability():
    # 左上角边缘 (0, 0) 且疲劳为 0 的 creep：禁止走出房间边界。
    snap = _base_snapshot(
        creeps=[
            {
                "id": "c_edge",
                "name": "edge",
                "user": "u1",
                "x": 0,
                "y": 0,
                "hits": 100,
                "hitsMax": 100,
                "energy": 0,
                "storeCapacity": 50,
                "ttl": 1000,
                "fatigue": 0,
                "spawning": False,
                "body": [{"type": "move", "hits": 100}],
            },
            {
                "id": "c_tired",
                "name": "tired",
                "user": "u1",
                "x": 25,
                "y": 24,
                "hits": 100,
                "hitsMax": 100,
                "energy": 0,
                "storeCapacity": 50,
                "ttl": 1000,
                "fatigue": 2,
                "spawning": False,
                "body": [{"type": "move", "hits": 100}],
            },
            {
                "id": "c_walk",
                "name": "walk",
                "user": "u1",
                "x": 25,
                "y": 26,
                "hits": 100,
                "hitsMax": 100,
                "energy": 0,
                "storeCapacity": 50,
                "ttl": 1000,
                "fatigue": 0,
                "spawning": False,
                "body": [{"type": "move", "hits": 100}],
            },
        ],
        structures=[
            {"id": "sp1", "type": "spawn", "user": "u1", "x": 25, "y": 25, "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300, "spawning": None},
            {"id": "rd1", "type": "road", "user": None, "x": 26, "y": 26, "hits": 5000, "hitsMax": 5000, "energy": 0, "energyCapacity": 0},
            {"id": "ct1", "type": "container", "user": None, "x": 26, "y": 27, "hits": 250000, "hitsMax": 250000, "energy": 0, "energyCapacity": 2000},
            {"id": "rm_mine", "type": "rampart", "user": "u1", "x": 25, "y": 27, "hits": 10000, "hitsMax": 300000, "energy": 0, "energyCapacity": 0, "isPublic": False},
            {"id": "rm_enemy", "type": "rampart", "user": "u2", "x": 24, "y": 26, "hits": 10000, "hitsMax": 300000, "energy": 0, "energyCapacity": 0, "isPublic": False},
            {"id": "ext1", "type": "extension", "user": "u1", "x": 24, "y": 27, "hits": 1000, "hitsMax": 1000, "energy": 50, "energyCapacity": 50},
            {"id": "tw_low", "type": "tower", "user": "u1", "x": 30, "y": 30, "hits": 2000, "hitsMax": 3000, "energy": 9, "energyCapacity": 1000},
            {"id": "tw_ok", "type": "tower", "user": "u1", "x": 31, "y": 30, "hits": 3000, "hitsMax": 3000, "energy": 10, "energyCapacity": 1000},
        ],
    )
    t = _terrain_with_walls()
    obs = encode_observation(snap, t)
    masks = compute_action_masks(snap, t, obs)

    # 边缘 (0, 0)：仅允许原地(0)、RIGHT(3)、BOTTOM_RIGHT(4)、BOTTOM(5)。
    mv_edge = masks.creep_move["c_edge"]
    assert mv_edge[0]
    for d in range(1, NUM_MOVE_DIRS):
        dx, dy = DIR_OFFSETS[d]
        assert bool(mv_edge[d]) == (dx >= 0 and dy >= 0)

    # fatigue > 0（有疲劳值）：仅允许原地不动(0)。
    mv_tired = masks.creep_move["c_tired"]
    assert mv_tired[0] and not mv_tired[1:].any()

    # (25, 26) 周边建筑可通行与阻塞校验。
    mv_walk = masks.creep_move["c_walk"]
    assert not mv_walk[1]  # TOP (25,25)：母巢 -> 阻塞
    assert mv_walk[3]      # RIGHT (26,26)：道路 -> 可通行
    assert mv_walk[4]      # BOTTOM_RIGHT (26,27)：容器 -> 可通行
    assert mv_walk[5]      # BOTTOM (25,27)：己方城墙 -> 可通行
    assert not mv_walk[6]  # BOTTOM_LEFT (24,27)：扩展 -> 阻塞
    assert not mv_walk[7]  # LEFT (24,26)：敌方私有城墙 -> 阻塞

    # 塔能量 < 10 时仅允许不动；能量 == 10 时允许维修受损建筑。
    assert masks.tower_op["tw_low"][0] and not masks.tower_op["tw_low"][1:].any()
    assert masks.tower_op["tw_ok"][TOWER_OP_TO_IDX["repair"]]

    # 建造边界禁区：x=0/49 与 y=0/49 恒禁建；RCL 3 下屏蔽 RCL 6～8 预留建筑。
    road_idx = BUILD_TYPE_TO_IDX["road"]
    assert not masks.build_xy[road_idx, 0, :].any()
    assert not masks.build_xy[road_idx, 49, :].any()
    assert not masks.build_xy[road_idx, :, 0].any()
    assert not masks.build_xy[road_idx, :, 49].any()
    for st in STRUCTURES_RESERVED_6_8:
        assert not masks.build_type[BUILD_TYPE_TO_IDX[st]]

    # 贴近平地出口 (0, 20) 的 x=1 格禁止建非道路/非容器建筑。
    ext_idx = BUILD_TYPE_TO_IDX["extension"]
    assert not masks.build_xy[ext_idx, 20, 1]
    assert masks.build_xy[road_idx, 20, 1]

    # 身体序列第 0 步禁止 STOP；后续步骤预算不足时强制允许 STOP。
    m0 = compute_body_step_mask(0, 300)
    assert not m0[0] and m0[1:].any()
    m1 = compute_body_step_mask(1, 0)
    assert m1[0] and not m1[1:].any()
    m50 = compute_body_step_mask(50, 1000)
    assert m50[0] and not m50[1:].any()

    # 没有 WORK 部位的 creep 屏蔽采集/建造/升级/维修。
    wk = masks.creep_work["c_walk"]
    for op in ("harvest", "build", "upgradeController", "repair"):
        assert not wk[WORK_OP_TO_IDX[op]]
