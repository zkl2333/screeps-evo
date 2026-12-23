"""原生 PathFinder 目标级移动执行小盒：纯函数寻路核 + 显式 `PathCache` 状态对象 + 静态地形 BFS 步数特征。

Screeps 官方通行代价对齐：道路 1、平地 2、沼泽 10、天然墙(bit 0=1)与 OBSTACLE_STRUCTURES 禁行。
creep 移动采用 8 方向（允许官方斜穿墙角），到达目标标准交互距离后立即返回 `stay(0)`。
寻路缓存显式挂在调用方持有的 `PathCache` 实例上，绝不藏在模型类或全局变量内。
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
import heapq
from typing import Any, AbstractSet

import numpy as np

from zero.schema import (
    DIR_OFFSETS,
    OFFSET_TO_DIR,
    ROOM_SIZE,
    WALKABLE_STRUCTURES,
    ENERGY_STORAGE_STRUCTURES,
    WORK_OPS,
    WORK_OP_RANGE,
    OBSTACLE_STRUCTURES,
)

ROAD_COST: float = 1.0
PLAIN_COST: float = 2.0
SWAMP_COST: float = 10.0
CREEP_AVOID_PENALTY: float = 40.0
BFS_UNREACHABLE: float = 60.0
BFS_NORM_STEPS: float = 50.0

_N8: tuple[tuple[int, int], ...] = DIR_OFFSETS[1:]


def terrain_cost_grid(terrain_str: str) -> np.ndarray:
    """解析 2500 字符地形字符串为 `(50, 50)` float32 基础代价网格（`[y, x]`，-1 表示天然墙禁行）。"""
    t = np.frombuffer(terrain_str.encode("ascii"), dtype=np.uint8) - ord("0")
    t = t.reshape(ROOM_SIZE, ROOM_SIZE)
    grid = np.full((ROOM_SIZE, ROOM_SIZE), PLAIN_COST, dtype=np.float32)
    grid[(t & 2) != 0] = SWAMP_COST
    grid[(t & 1) != 0] = -1.0
    return grid


def resolve_arrive_range(work_op_idx: int, target_kind: str, target_struct_type: str = "") -> int:
    """按目标实体可交互类型决定标准到达切比雪夫范围（避免被独立预测的 work_op 距离错位影响）。"""
    op = WORK_OPS[work_op_idx] if 0 <= int(work_op_idx) < len(WORK_OPS) else "noop"
    if op in ("attack", "rangedAttack", "heal") and op in WORK_OP_RANGE:
        return int(WORK_OP_RANGE[op])
    if target_kind in ("controller", "constructionSite"):
        return int(WORK_OP_RANGE["upgradeController"] if target_kind == "controller" else WORK_OP_RANGE["build"])
    if target_kind == "structure":
        if target_struct_type in ENERGY_STORAGE_STRUCTURES or target_struct_type in ("extension", "container", "road"):
            return 1
        if target_struct_type in ("constructedWall", "rampart"):
            return int(WORK_OP_RANGE["repair"]) if op == "repair" else int(WORK_OP_RANGE["dismantle"])
        return 1
    return 1


def obstacle_and_road_sets(snapshot: dict[str, Any], user_id: str | None = None) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """从房间快照提取禁行格与道路格（道路代价 1），规则对齐 krebs movement.rs 与 mask.py。

    包含：天然不可走建筑、非公共且非己方 rampart（城墙）、己方障碍类型工地、源/控制器/矿点格。
    """
    if user_id is None:
        user_id = str(snapshot.get("userId", ""))
    blocked: set[tuple[int, int]] = set()
    roads: set[tuple[int, int]] = set()
    for s in snapshot.get("structures", []):
        st = s.get("type", "")
        xy = (int(s["x"]), int(s["y"]))
        if st == "road":
            roads.add(xy)
        if st in OBSTACLE_STRUCTURES and st not in WALKABLE_STRUCTURES:
            blocked.add(xy)
        elif st == "rampart" and not s.get("isPublic", False) and s.get("user") != user_id:
            blocked.add(xy)
    for cs in snapshot.get("constructionSites", []):
        if cs.get("user") == user_id and str(cs.get("structureType", "")) in OBSTACLE_STRUCTURES:
            blocked.add((int(cs["x"]), int(cs["y"])))
    for key in ("sources", "controller", "minerals"):
        val = snapshot.get(key)
        items = val if isinstance(val, list) else ([val] if isinstance(val, dict) and val.get("id") else [])
        for it in items:
            if "x" in it and "y" in it:
                blocked.add((int(it["x"]), int(it["y"])))
    return blocked, roads


def find_path_steps(
    start: tuple[int, int],
    goal_xy: tuple[int, int],
    arrive_range: int,
    base_cost: np.ndarray,
    blocked_xy: AbstractSet[tuple[int, int]] = frozenset(),
    other_creep_xy: AbstractSet[tuple[int, int]] = frozenset(),
    road_xy: AbstractSet[tuple[int, int]] = frozenset(),
) -> list[tuple[int, int]]:
    """A* 最短路（纯函数）：返回不含起点、含末端位置的路径点列表；不可达返回 `[]`。"""
    gx, gy = int(goal_xy[0]), int(goal_xy[1])
    sx, sy = int(start[0]), int(start[1])
    rng = max(0, int(arrive_range))

    def step_cost(x: int, y: int) -> float:
        c = float(base_cost[y, x])
        if c < 0.0 or (x, y) in blocked_xy:
            return -1.0
        if (x, y) in road_xy:
            c = ROAD_COST
        if (x, y) in other_creep_xy:
            c += CREEP_AVOID_PENALTY
        return c

    def heuristic(x: int, y: int) -> float:
        return max(0.0, float(max(abs(x - gx), abs(y - gy)) - rng)) * ROAD_COST

    g_best: dict[tuple[int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, int, int, int]] = [(heuristic(sx, sy), 0, sx, sy)]
    tie = 0
    closed: set[tuple[int, int]] = set()

    while heap:
        _, _, x, y = heapq.heappop(heap)
        if (x, y) in closed:
            continue
        if max(abs(x - gx), abs(y - gy)) <= rng:
            out: list[tuple[int, int]] = []
            cur = (x, y)
            while cur != (sx, sy):
                out.append(cur)
                cur = parent[cur]
            out.reverse()
            return out
        closed.add((x, y))
        gx0 = g_best[(x, y)]
        for dx, dy in _N8:
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= ROOM_SIZE or ny >= ROOM_SIZE:
                continue
            c = step_cost(nx, ny)
            if c < 0.0:
                continue
            ng = gx0 + c
            key = (nx, ny)
            if ng < g_best.get(key, float("inf")) - 1e-9:
                g_best[key] = ng
                parent[key] = (x, y)
                tie += 1
                heapq.heappush(heap, (ng + heuristic(nx, ny), tie, nx, ny))
    return []


def _bfs_from_seeds(wall_mask: np.ndarray, seeds: list[tuple[int, int]]) -> np.ndarray:
    dist = np.full((ROOM_SIZE, ROOM_SIZE), BFS_UNREACHABLE, dtype=np.float32)
    q: deque[tuple[int, int]] = deque()
    for sx, sy in seeds:
        if 0 <= sx < ROOM_SIZE and 0 <= sy < ROOM_SIZE and dist[sy, sx] > 0.0:
            dist[sy, sx] = 0.0
            q.append((int(sx), int(sy)))
    while q:
        x, y = q.popleft()
        nd = float(dist[y, x]) + 1.0
        for dx, dy in _N8:
            nx, ny = x + dx, y + dy
            if 0 <= nx < ROOM_SIZE and 0 <= ny < ROOM_SIZE and not wall_mask[ny, nx]:
                if nd < float(dist[ny, nx]):
                    dist[ny, nx] = nd
                    q.append((nx, ny))
    return dist


def bfs_step_distance_grids(
    wall_mask: np.ndarray,
    sources_xy: list[tuple[int, int]],
    ctrl_xy: tuple[int, int] | None,
    spawn_xy: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """静态地形 8 连通 BFS 真实步数距离网格（到最近能量源、控制器、母巢），不可达填 `BFS_UNREACHABLE`。"""
    src_g = _bfs_from_seeds(wall_mask, list(sources_xy)) if sources_xy else np.full((ROOM_SIZE, ROOM_SIZE), BFS_UNREACHABLE, dtype=np.float32)
    ctrl_g = _bfs_from_seeds(wall_mask, [ctrl_xy]) if ctrl_xy is not None else np.full((ROOM_SIZE, ROOM_SIZE), BFS_UNREACHABLE, dtype=np.float32)
    sp_g = _bfs_from_seeds(wall_mask, list(spawn_xy)) if spawn_xy else np.full((ROOM_SIZE, ROOM_SIZE), BFS_UNREACHABLE, dtype=np.float32)
    return src_g, ctrl_g, sp_g


@lru_cache(maxsize=128)
def cached_bfs_grids(
    terrain_str: str,
    sources_xy: tuple[tuple[int, int], ...],
    ctrl_xy: tuple[int, int] | None,
    spawn_xy: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按房间静态地形与固定锚点坐标缓存 BFS 距离网格（每局仅首次计算一次）。"""
    t = np.frombuffer(terrain_str.encode("ascii"), dtype=np.uint8) - ord("0")
    wall = (t & 1) != 0
    return bfs_step_distance_grids(wall.reshape(ROOM_SIZE, ROOM_SIZE), list(sources_xy), ctrl_xy, list(spawn_xy))


class PathCache:
    """每只己方 creep 显式持有的寻路缓存与状态机（调用方按房间/进程创建并传入）。

    MECE 移动执行状态机（`direction` 每次调用严格命中且只命中一支）：
    - S0 `stay` 无目标/目标消失（goal_xy 或 goal_id 为 None、arrive_range<=0）：清除缓存，返回 0；
    - S1 `已达交互范围`（chebyshev(creep, goal) <= arrive_range）：清除旧路径，返回 0；
    - S2 `不可达冷却内`（缓存标记 retry_tick 未到且目标未变）：返回 0 防每 tick 空跑 A*；
    - S3 `已有缓存有效`（目标 id 与坐标均未变、路径非空、下一格可通行且无其他 creep 占用）：
        弹出已到站位并复用缓存下一步方向；
    - S4 `目标切换 / 堵路 / 缓存耗尽重算`（目标 id 或坐标变化、下一格遇建筑障碍/被其他 creep 堵住、或上 tick 发移动但本 tick 坐标未推进）：
        立即执行 A*（其他 creep 格附加软避让惩罚）重算并缓存新路径；无路可走进入 S2 返回 0。
    """

    def __init__(self, terrain_str: str) -> None:
        self.terrain_str = terrain_str
        self.base_cost = terrain_cost_grid(terrain_str)
        self.entries: dict[str, dict[str, Any]] = {}
        self.stats: dict[str, int] = {
            "stay_none": 0, "stay_range": 0, "unreachable": 0, "cache_hit": 0,
            "repath": 0, "target_switch": 0, "blocked_repath": 0, "stuck_repath": 0,
        }

    def forget(self, creep_id: str) -> None:
        self.entries.pop(creep_id, None)

    def clear(self) -> None:
        self.entries.clear()

    def direction(
        self,
        creep_id: str,
        creep_xy: tuple[int, int],
        goal_id: str | None,
        goal_xy: tuple[int, int] | None,
        arrive_range: int,
        blocked_xy: AbstractSet[tuple[int, int]] = frozenset(),
        other_creep_xy: AbstractSet[tuple[int, int]] = frozenset(),
        tick: int = 0,
        road_xy: AbstractSet[tuple[int, int]] = frozenset(),
    ) -> int:
        cx, cy = int(creep_xy[0]), int(creep_xy[1])
        pos = (cx, cy)

        # S0：目标消失 / stay 指令
        if goal_xy is None or goal_id is None or int(arrive_range) <= 0:
            self.entries.pop(creep_id, None)
            self.stats["stay_none"] += 1
            return 0
        gx, gy = int(goal_xy[0]), int(goal_xy[1])
        goal_t = (gx, gy)
        rng = int(arrive_range)

        # S1：已达交互范围
        if max(abs(cx - gx), abs(cy - gy)) <= rng:
            self.entries.pop(creep_id, None)
            self.stats["stay_range"] += 1
            return 0

        ent = self.entries.get(creep_id)
        # S2：不可达短期冷却，防死循环与每 tick 重复全盘 A*
        if ent is not None and not ent["path"]:
            if ent["goal_id"] == goal_id and ent["goal_xy"] == goal_t and tick < ent.get("retry_tick", 0):
                self.stats["stay_none"] += 1
                return 0

        # 上 tick 发出非零移动但坐标未推进（且本次调用非 fatigue>0，fatigue>0 在 codec 已拦截）：强制失效缓存走 S4
        stuck_failed_move = ent is not None and bool(ent["path"]) and ent.get("last_move_from") == pos
        if stuck_failed_move:
            self.stats["stuck_repath"] += 1

        # S3：已有缓存有效复用
        if not stuck_failed_move and ent is not None and ent["path"] and ent["goal_id"] == goal_id and ent["goal_xy"] == goal_t:
            path: list[tuple[int, int]] = ent["path"]
            while path and path[0] == pos:
                path.pop(0)
            if path:
                nxt = path[0]
                nx, ny = nxt
                cost_ok = 0 <= nx < ROOM_SIZE and 0 <= ny < ROOM_SIZE and float(self.base_cost[ny, nx]) > 0.0 and nxt not in blocked_xy
                if cost_ok and nxt not in other_creep_xy and max(abs(nx - cx), abs(ny - cy)) <= 1:
                    self.stats["cache_hit"] += 1
                    d = OFFSET_TO_DIR.get((nx - cx, ny - cy), 0)
                    if d > 0:
                        ent["last_move_from"] = pos
                        return d
            # 目标未变但缓存路径断掉或被挡：落入 S4 重算
            self.stats["blocked_repath"] += 1
        else:
            self.stats["target_switch"] += 1

        # S4：重算路径
        self.stats["repath"] += 1
        new_path = find_path_steps(pos, goal_t, rng, self.base_cost, blocked_xy, other_creep_xy, road_xy)
        if not new_path:
            self.entries[creep_id] = {"goal_id": goal_id, "goal_xy": goal_t, "path": [], "retry_tick": int(tick) + 10, "last_move_from": None}
            self.stats["unreachable"] += 1
            return 0
        nx, ny = new_path[0]
        d_out = 0
        if 0 <= nx < ROOM_SIZE and 0 <= ny < ROOM_SIZE:
            if (nx, ny) == pos and len(new_path) > 1:
                nx, ny = new_path[1]
            d_out = int(OFFSET_TO_DIR.get((nx - cx, ny - cy), 0))
        self.entries[creep_id] = {
            "goal_id": goal_id, "goal_xy": goal_t, "path": list(new_path), "retry_tick": 0,
            "last_move_from": pos if d_out > 0 else None,
        }
        return d_out
