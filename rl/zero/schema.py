"""Screeps 官方全集词表、物理常量与动作枚举单一真源。"""

from __future__ import annotations

# 官方 16 种可建建筑固定词表（RCL 1～8 全程不变）。
# 前 9 种在 RCL 1～5 激活（spawn=母巢、extension=扩展、road=道路、constructedWall=建筑墙壁、
# rampart=城墙、container=容器、tower=塔、storage=仓库、Link）；后 7 种为 RCL 6～8 预留位。
STRUCTURES_ACTIVE_1_5: tuple[str, ...] = (
    "spawn",
    "extension",
    "road",
    "constructedWall",
    "rampart",
    "container",
    "tower",
    "storage",
    "link",
)

STRUCTURES_RESERVED_6_8: tuple[str, ...] = (
    "extractor",
    "lab",
    "terminal",
    "factory",
    "observer",
    "nuker",
    "powerSpawn",
)

STRUCTURES_16: tuple[str, ...] = STRUCTURES_ACTIVE_1_5 + STRUCTURES_RESERVED_6_8
STRUCTURE_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(STRUCTURES_16)}
NUM_STRUCTURES: int = len(STRUCTURES_16)  # 16
ACTIVE_STRUCTURE_COUNT_RCL5: int = len(STRUCTURES_ACTIVE_1_5)  # 9

# creep 可直接站立通行的建筑（道路、容器、城墙）。
WALKABLE_STRUCTURES: frozenset[str] = frozenset({"road", "container", "rampart"})
# 允许与其它非道路/非城墙建筑同格叠加的建筑（道路、城墙）。
STACKABLE_STRUCTURES: frozenset[str] = frozenset({"road", "rampart"})
# 即使贴近房间出口边界（x=1/48 或 y=1/48）也允许建造的建筑（道路、容器）。
BORDER_ALLOWED_STRUCTURES: frozenset[str] = frozenset({"road", "container"})
# 可存储能量的建筑集合（用于不断粮稳态统计与观测归一化）。
ENERGY_STORAGE_STRUCTURES: frozenset[str] = frozenset(
    {
        "spawn",
        "extension",
        "container",
        "storage",
        "link",
        "tower",
        "terminal",
        "factory",
        "powerSpawn",
        "nuker",
        "lab",
    }
)
# 阻挡非 creep 实体的障碍物类型（对齐引擎 OBSTACLE_OBJECT_TYPES）。
OBSTACLE_STRUCTURES: frozenset[str] = frozenset(
    {
        "spawn",
        "source",
        "mineral",
        "deposit",
        "controller",
        "constructedWall",
        "extension",
        "link",
        "storage",
        "tower",
        "observer",
        "powerSpawn",
        "powerBank",
        "lab",
        "terminal",
        "nuker",
        "factory",
        "invaderCore",
        "keeperLair",
    }
)

# 官方 8 种身体部位固定词表及造价。
BODY_PARTS: tuple[str, ...] = (
    "move",
    "work",
    "carry",
    "attack",
    "ranged_attack",
    "heal",
    "claim",
    "tough",
)
BODY_PART_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(BODY_PARTS)}
NUM_BODY_PARTS: int = len(BODY_PARTS)  # 8
BODY_STOP_TOKEN: int = 0
BODY_SEQ_VOCAB_SIZE: int = 1 + NUM_BODY_PARTS  # 0=STOP, 1..8=BODY_PARTS
MAX_CREEP_SIZE: int = 50

BODYPART_COST: dict[str, int] = {
    "move": 50,
    "work": 100,
    "carry": 50,
    "attack": 80,
    "ranged_attack": 150,
    "heal": 250,
    "claim": 600,
    "tough": 10,
}
MIN_BODY_COST: int = min(BODYPART_COST.values())  # 最小部位造价 10；有效孵化下限为 50（move/carry）
MIN_SPAWN_ENERGY: int = 50

# 官方方向定义：0=原地不动，1..8 从正上方（TOP）起顺时针排列。
DIR_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 0),    # 0: stay
    (0, -1),   # 1: TOP
    (1, -1),   # 2: TOP_RIGHT
    (1, 0),    # 3: RIGHT
    (1, 1),    # 4: BOTTOM_RIGHT
    (0, 1),    # 5: BOTTOM
    (-1, 1),   # 6: BOTTOM_LEFT
    (-1, 0),   # 7: LEFT
    (-1, -1),  # 8: TOP_LEFT
)
OFFSET_TO_DIR: dict[tuple[int, int], int] = {off: d for d, off in enumerate(DIR_OFFSETS)}
NUM_MOVE_DIRS: int = 9  # 0..8
NUM_SPAWN_DIRS: int = 8  # 1..8 mapped to indices 0..7

# creep 工作/交互动作枚举（尾部追加 dismantle/suicide，保持历史 0..11 下标与旧打包位掩码完全兼容）。
WORK_OPS: tuple[str, ...] = (
    "noop",
    "harvest",
    "pickup",
    "withdraw",
    "transfer",
    "build",
    "upgradeController",
    "repair",
    "drop",
    "attack",
    "rangedAttack",
    "heal",
    "dismantle",
    "suicide",
)
WORK_OP_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(WORK_OPS)}
NUM_WORK_OPS: int = len(WORK_OPS)  # 14

# 各工作动作要求的切比雪夫距离上限。
WORK_OP_RANGE: dict[str, int] = {
    "harvest": 1,
    "pickup": 1,
    "withdraw": 1,
    "transfer": 1,
    "attack": 1,
    "dismantle": 1,
    "build": 3,
    "upgradeController": 3,
    "repair": 3,
    "rangedAttack": 3,
    "heal": 3,
}

# 母巢主动作枚举（4 选 1：无动作、孵化、贴身续命、贴身回收）。
SPAWN_OPS: tuple[str, ...] = ("noop", "createCreep", "renewCreep", "recycleCreep")
SPAWN_OP_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(SPAWN_OPS)}
NUM_SPAWN_OPS: int = len(SPAWN_OPS)  # 4

# 塔动作枚举（4 选 1：不动、攻击、治疗、维修）。
TOWER_OPS: tuple[str, ...] = ("noop", "attack", "heal", "repair")
TOWER_OP_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(TOWER_OPS)}
NUM_TOWER_OPS: int = len(TOWER_OPS)  # 4
TOWER_ENERGY_COST: int = 10

# 房间全局放工地动作头（17 选 1：0=不放工地，1..16 对应 16 种官方建筑）。
BUILD_TYPES: tuple[str, ...] = ("noop",) + STRUCTURES_16
BUILD_TYPE_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(BUILD_TYPES)}
NUM_BUILD_TYPES: int = len(BUILD_TYPES)  # 17

# 官方 CONTROLLER_LEVELS[rcl]：从 rcl 升至 rcl+1 所需的控制器能量。
CONTROLLER_LEVELS: dict[int, int] = {
    1: 200,
    2: 45_000,
    3: 135_000,
    4: 405_000,
    5: 1_215_000,
    6: 3_645_000,
    7: 10_935_000,
}

# 官方 CONTROLLER_STRUCTURES[structureType][rcl]：RCL 0～8 各类建筑数量上限。
CONTROLLER_STRUCTURES: dict[str, tuple[int, ...]] = {
    "spawn":           (0, 1, 1, 1, 1, 1, 1, 2, 3),
    "extension":       (0, 0, 5, 10, 20, 30, 40, 50, 60),
    "road":            (2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 2500),
    "constructedWall": (0, 0, 2500, 2500, 2500, 2500, 2500, 2500, 2500),
    "rampart":         (0, 0, 2500, 2500, 2500, 2500, 2500, 2500, 2500),
    "container":       (5, 5, 5, 5, 5, 5, 5, 5, 5),
    "tower":           (0, 0, 0, 1, 1, 2, 2, 3, 6),
    "storage":         (0, 0, 0, 0, 1, 1, 1, 1, 1),
    "link":            (0, 0, 0, 0, 0, 2, 3, 4, 6),
    "extractor":       (0, 0, 0, 0, 0, 0, 1, 1, 1),
    "lab":             (0, 0, 0, 0, 0, 0, 3, 6, 10),
    "terminal":        (0, 0, 0, 0, 0, 0, 1, 1, 1),
    "factory":         (0, 0, 0, 0, 0, 0, 0, 1, 1),
    "observer":        (0, 0, 0, 0, 0, 0, 0, 0, 1),
    "nuker":           (0, 0, 0, 0, 0, 0, 0, 0, 1),
    "powerSpawn":      (0, 0, 0, 0, 0, 0, 0, 0, 1),
}

# 实体清单表中的对象大类。
ENTITY_KINDS: tuple[str, ...] = (
    "creep",
    "structure",
    "constructionSite",
    "resource",
    "tombstone",
    "ruin",
    "source",
    "controller",
    "mineral",
)
ENTITY_KIND_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(ENTITY_KINDS)}
NUM_ENTITY_KINDS: int = len(ENTITY_KINDS)  # 9

# 房间网格与观测张量维度常量。
ROOM_SIZE: int = 50
SPATIAL_CHANNELS: int = 29
N_MAX_ENTITIES: int = 96
MAX_TICKS: int = 10_000
POST_RCL3_TICKS: int = 300
CREEP_LIFE_TIME: int = 1500
SOURCE_ENERGY_CAPACITY: int = 3000
SOURCE_ENERGY_REGEN_TIME: int = 300
SPAWN_RENEW_RATIO: float = 1.2
CREEP_SPAWN_TIME: int = 3

# 无物理结算效果的房间意图（回放与强化学习中忽略）。
NON_PHYSICAL_ROOM_INTENTS: frozenset[str] = frozenset({"createFlag", "removeFlag"})

# RCL 3 冲线后不断粮稳态校验阈值（见 DESIGN.md 第 2.2 节）。
STEADY_MIN_WORK_PARTS: int = 2
STEADY_MIN_DELTA: int = 600


def controller_limit(structure_type: str, rcl: int) -> int:
    """返回 `structure_type` 在指定 `rcl`（0～8）下的官方数量上限。"""
    table = CONTROLLER_STRUCTURES.get(structure_type)
    if table is None:
        return 0
    clamped = max(0, min(8, int(rcl)))
    return table[clamped]


def cumulative_controller_energy(level: int, progress: int) -> int:
    """计算从 RCL 1 进度 0 累计灌入控制器的总能量。"""
    total = int(progress)
    for lvl in range(1, max(1, min(8, int(level)))):
        total += CONTROLLER_LEVELS.get(lvl, 0)
    return total


def creep_body_cost(parts: list[str] | tuple[str, ...]) -> int:
    return sum(BODYPART_COST.get(p, 0) for p in parts)


def chebyshev(x1: int, y1: int, x2: int, y2: int) -> int:
    return max(abs(x1 - x2), abs(y1 - y2))


def structure_has_construction_cost(structure_type: str) -> bool:
    return structure_type in STRUCTURE_TO_IDX


HITS_RATIO_COL: int = NUM_ENTITY_KINDS + NUM_STRUCTURES + 3 + 2  # 30
SPAWNING_FLAG_COL: int = HITS_RATIO_COL + 4 + 3 + 2  # 39
ACTIVE_WORK_COUNT_COL: int = HITS_RATIO_COL + 4 + 3 + 3 + NUM_BODY_PARTS + BODY_PART_TO_IDX["work"]  # 49
BFS_ENTITY_FEATURE_DIM: int = 3
BFS_ENTITY_COL_START: int = NUM_ENTITY_KINDS + NUM_STRUCTURES + 3 + 2 + 4 + 3 + 3 + 2 * NUM_BODY_PARTS


def entity_feature_dim() -> int:
    """固定实体特征宽度 D_e：
    - 实体大类 one-hot（9）
    - 16 种建筑子类型 one-hot（16）
    - 敌我归属：己方、敌方、中立（3）
    - 归一化坐标 x/49、y/49（2）
    - 生命值比例、能量 log1p、容量 log1p、能量满载率（4）
    - 冷却归一化、母巢孵化剩余比例、工地进度比例（3）
    - TTL 归一化、fatigue（疲劳值）归一化、孵化中标记（3）
    - 8 种身体部位存活数 / 50（8）
    - 8 种身体部位未受损有效数 / 50（8）
    - 静态地形 8 连通 BFS 真实步数距离 / 50：最近能量源、控制器、母巢（3）
    合计 = 59（历史 .npz 前 56 维保持不变，末 3 维由统一地形函数现算）。
    """
    return BFS_ENTITY_COL_START + BFS_ENTITY_FEATURE_DIM


def global_feature_dim() -> int:
    """固定全局标量向量宽度：
    - tick / 10000（1）
    - RCL 1～8 one-hot（8）
    - 控制器升级进度比例（1）
    - energyAvailable log1p、energyCapacityAvailable log1p、能量比（3）
    - 己方 creep 数 / 50、工地数 / 50（2）
    - 16 种建筑在当前 RCL 下的剩余可建配额比例（16）
    合计 = 31。
    """
    return 1 + 8 + 1 + 3 + 2 + NUM_STRUCTURES
