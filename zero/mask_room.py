"""房间全局放工地与拆撤合法掩码辅助函数（含唯一母巢防自杀硬锁）。"""

from __future__ import annotations

from typing import Any

import numpy as np

from zero.obs import EncodedObs
from zero.schema import (
    BORDER_ALLOWED_STRUCTURES,
    NUM_BUILD_TYPES,
    ROOM_SIZE,
    STACKABLE_STRUCTURES,
    STRUCTURES_16,
    controller_limit,
)


def _border_blocked(x: int, y: int, terrain: np.ndarray) -> bool:
    checks: list[tuple[int, int]] = []
    if x == 1:
        checks = [(0, y - 1), (0, y), (0, y + 1)]
    elif x == 48:
        checks = [(49, y - 1), (49, y), (49, y + 1)]
    if y == 1:
        checks = [(x - 1, 0), (x, 0), (x + 1, 0)]
    elif y == 48:
        checks = [(x - 1, 49), (x, 49), (x + 1, 49)]
    for bx, by in checks:
        if 0 <= bx < ROOM_SIZE and 0 <= by < ROOM_SIZE and (int(terrain[by, bx]) & 1) == 0:
            return True
    return False


def compute_build_masks(
    rcl: int,
    terrain: np.ndarray,
    structs_at: dict[tuple[int, int], list[dict[str, Any]]],
    sites_at: dict[tuple[int, int], list[dict[str, Any]]],
    minerals_at: set[tuple[int, int]],
    struct_used_counts: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """计算 `(build_type, build_xy)` 布尔掩码，遵循 RCL 配额与边界禁建规则。"""
    build_type = np.zeros((NUM_BUILD_TYPES,), dtype=bool)
    build_type[0] = True
    build_xy = np.zeros((NUM_BUILD_TYPES, ROOM_SIZE, ROOM_SIZE), dtype=bool)

    wall_mask = (terrain & 1) != 0
    has_site_mask = np.zeros((ROOM_SIZE, ROOM_SIZE), dtype=bool)
    for sx, sy in sites_at:
        has_site_mask[sy, sx] = True

    interior = np.zeros((ROOM_SIZE, ROOM_SIZE), dtype=bool)
    interior[1:49, 1:49] = True

    has_solid_struct = np.zeros((ROOM_SIZE, ROOM_SIZE), dtype=bool)
    has_type_mask: dict[str, np.ndarray] = {}
    for (sx, sy), slist in structs_at.items():
        for s in slist:
            st = s.get("type", "")
            has_type_mask.setdefault(st, np.zeros((ROOM_SIZE, ROOM_SIZE), dtype=bool))[sy, sx] = True
            if st in STRUCTURES_16 and st not in STACKABLE_STRUCTURES:
                has_solid_struct[sy, sx] = True

    for idx, st in enumerate(STRUCTURES_16):
        if struct_used_counts.get(st, 0) >= controller_limit(st, rcl):
            continue
        valid = interior & ~has_site_mask
        if st in has_type_mask:
            valid = valid & ~has_type_mask[st]
        if st == "extractor":
            min_mask = np.zeros((ROOM_SIZE, ROOM_SIZE), dtype=bool)
            for mx, my in minerals_at:
                min_mask[my, mx] = True
            valid = valid & min_mask
        else:
            if st != "road":
                valid = valid & ~wall_mask
            if st not in STACKABLE_STRUCTURES:
                valid = valid & ~has_solid_struct
            if st not in BORDER_ALLOWED_STRUCTURES:
                for y in range(1, 49):
                    if valid[y, 1] and _border_blocked(1, y, terrain):
                        valid[y, 1] = False
                    if valid[y, 48] and _border_blocked(48, y, terrain):
                        valid[y, 48] = False
                for x in range(1, 49):
                    if valid[1, x] and _border_blocked(x, 1, terrain):
                        valid[1, x] = False
                    if valid[48, x] and _border_blocked(x, 48, terrain):
                        valid[48, x] = False

        if valid.any():
            build_type[1 + idx] = True
            build_xy[1 + idx] = valid

    return build_type, build_xy


def compute_remove_mask(
    obs: EncodedObs,
    user_id: str,
    ctrl_owner: str | None,
    has_hostile_creep: bool,
    my_spawn_count: int,
) -> np.ndarray:
    """计算 `remove_ptr`（拆撤指针）掩码，场上己方母巢数 <= 1 时永久锁死唯一母巢不可拆除。"""
    n_slots = obs.entities.shape[0]
    remove_ptr = np.zeros((1 + n_slots,), dtype=bool)
    remove_ptr[0] = True
    for i, meta in enumerate(obs.entity_meta):
        kind = meta["kind"]
        obj = meta["obj"]
        if kind == "constructionSite":
            if obj.get("user") == user_id or ctrl_owner == user_id:
                remove_ptr[1 + i] = True
        elif kind == "structure":
            st = obj.get("type", "")
            if st not in STRUCTURES_16 or ctrl_owner != user_id or has_hostile_creep:
                continue
            if st == "constructedWall" and obj.get("decayTime") is not None and obj.get("user") is None:
                continue
            # 防自杀硬锁：绝对禁止拆除己方唯一母巢。
            if st == "spawn" and obj.get("user") == user_id and my_spawn_count <= 1:
                continue
            remove_ptr[1 + i] = True
    return remove_ptr
