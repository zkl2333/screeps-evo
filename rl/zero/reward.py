"""M2 在线 PPO 环境生命周期状态机与势能塑形奖励模块（纯几何坐标，零寻路）。

MECE 并行槽位生命周期状态（互斥且穷尽）：
- RUNNING_PRE_RCL3: 尚未冲上 RCL 3，正常推进中
- RUNNING_POST_RCL3_STEADY_WINDOW: 已达 RCL 3，正在跑 +300 tick 不断粮稳态校验窗口
- TERMINATED_STEADY_PASS: 真正终局（通过稳态校验），GAE 严禁 bootstrap (next_non_terminal=0)
- TERMINATED_FAKE_RCL3: 真正终局（伪冲线断粮失败），GAE 严禁 bootstrap (next_non_terminal=0)
- TRUNCATED_HORIZON: 时间上限或训练无进展早停截断（非死亡终局），GAE 必须用 V(S_next) bootstrap
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from zero.schema import (
    ENERGY_STORAGE_STRUCTURES,
    MAX_TICKS,
    POST_RCL3_TICKS,
    chebyshev,
    cumulative_controller_energy,
)


class EpisodePhase(str, Enum):
    RUNNING_PRE_RCL3 = "RUNNING_PRE_RCL3"
    RUNNING_POST_RCL3_STEADY_WINDOW = "RUNNING_POST_RCL3_STEADY_WINDOW"
    TERMINATED_STEADY_PASS = "TERMINATED_STEADY_PASS"
    TERMINATED_FAKE_RCL3 = "TERMINATED_FAKE_RCL3"
    TRUNCATED_HORIZON = "TRUNCATED_HORIZON"


# 参与势能计算的有用建筑参考造价与每房计分上限（避免盲目堆砌无用道路/墙刷分）。
_STRUCT_VALUE_AND_CAP: dict[str, tuple[float, int]] = {
    "extension": (3000.0, 10),
    "container": (5000.0, 2),
    "tower": (5000.0, 1),
    "storage": (30000.0, 1),
    "link": (5000.0, 2),
    "road": (300.0, 20),
}

# 参与存活运力势能计算的有效身体部位造价（仅计 WORK/CARRY/MOVE，防垃圾部件刷分）。
_USEFUL_BODY_PART_VALUE: dict[str, float] = {
    "work": 100.0,
    "carry": 50.0,
    "move": 50.0,
}


@dataclass(frozen=True)
class RewardConfig:
    """对齐 DESIGN.md §6.2 主目标与有界势能塑形系数（每 1,000 能量严格低于控制器主奖励 0.2212）。"""

    gamma: float = 0.999
    # 主目标项
    tick_penalty: float = -0.01
    ctrl_energy_scale: float = 10.0          # 整局 45,200 能量封顶 +10.0 (0.0002212 / energy)
    ctrl_energy_target: float = 45_200.0
    steady_pass_base: float = 20.0
    steady_pass_speed_scale: float = 0.005   # +0.005 * (10000 - T_RCL3)
    steady_pass_ref_ticks: int = MAX_TICKS
    fake_rcl3_penalty: float = -5.0

    # 有界状态势能系数（能量守恒阶梯：drop < creep < store < spawn_e < site_prog < struct < body < ctrl_main）
    w_drop_energy: float = 0.00002
    w_creep_energy: float = 0.00006
    w_store_energy: float = 0.00009
    w_spawn_energy: float = 0.00012
    w_site_progress: float = 0.00015
    w_built_struct: float = 0.00018
    w_useful_body: float = 0.00020
    useful_body_cap: float = 3000.0
    shaping_scale: float = 1.0

    # 纯坐标切比雪夫几何接近势能（零寻路；仅作早期破冰微引导）
    w_geo_src: float = 0.015
    w_geo_src_cap: float = 0.15
    w_geo_sink: float = 0.025
    w_geo_sink_cap: float = 0.25

    # 训练期无进展早停截断阈值（0 表示关闭；val 正式评测必须设为 0）。
    stagnation_ticks: int = 0


def _active_part_counts(creep: dict[str, Any]) -> tuple[int, int, int]:
    work = carry = move = 0
    for part in creep.get("body", []):
        if int(part.get("hits", 0)) <= 0:
            continue
        pt = part.get("type", "")
        if pt == "work":
            work += 1
        elif pt == "carry":
            carry += 1
        elif pt == "move":
            move += 1
    return work, carry, move


def compute_potential(snapshot: dict[str, Any], cfg: RewardConfig | None = None) -> float:
    """计算纯几何坐标与守恒物理状态的非负有界势能 Phi(S) >= 0（严禁任何寻路）。"""
    c = cfg or RewardConfig()
    user_id = snapshot.get("userId", "")

    # 1. 地面掉落/墓碑/废墟能量
    drop_e = 0.0
    for r in snapshot.get("resources", []):
        if r.get("resourceType", "energy") == "energy":
            drop_e += max(0.0, float(r.get("amount", 0)))
    for tb in snapshot.get("tombstones", []):
        drop_e += max(0.0, float(tb.get("energy", 0)))
    for ru in snapshot.get("ruins", []):
        drop_e += max(0.0, float(ru.get("energy", 0)))
    drop_e = min(drop_e, 10_000.0)

    # 2. 建筑存能与已建成有用建筑价值
    spawn_e = 0.0
    store_e = 0.0
    struct_counts: dict[str, int] = {}
    unfilled_spawn_xy: list[tuple[int, int]] = []
    for s in snapshot.get("structures", []):
        st = s.get("type", "")
        owner = s.get("user")
        en = max(0.0, float(s.get("energy", 0)))
        ecap = max(0.0, float(s.get("energyCapacity", 0)))
        if owner == user_id and st in ("spawn", "extension"):
            spawn_e += en
            if en < ecap:
                unfilled_spawn_xy.append((int(s["x"]), int(s["y"])))
        elif st in ENERGY_STORAGE_STRUCTURES and owner in (None, user_id):
            store_e += min(en, 10_000.0)
        if st in _STRUCT_VALUE_AND_CAP and (owner == user_id or st in ("container", "road")):
            struct_counts[st] = struct_counts.get(st, 0) + 1
    store_e = min(store_e, 20_000.0)

    built_val = 0.0
    for st, (unit_val, cap) in _STRUCT_VALUE_AND_CAP.items():
        built_val += min(struct_counts.get(st, 0), cap) * unit_val

    # 3. 己方工地已累计建造进度（仅计有效建筑类型，且总值受限）
    site_prog = 0.0
    site_xy: list[tuple[int, int]] = []
    for cs in snapshot.get("constructionSites", []):
        if cs.get("user") != user_id:
            continue
        st = cs.get("structureType", "")
        if st not in _STRUCT_VALUE_AND_CAP:
            continue
        ptot = max(0.0, float(cs.get("progressTotal", 0)))
        prog = min(ptot, max(0.0, float(cs.get("progress", 0))))
        site_prog += prog
        site_xy.append((int(cs["x"]), int(cs["y"])))
    site_prog = min(site_prog, 30_000.0)

    # 4. 己方存活 creep 携带能量、有效身体造价与纯切比雪夫几何接近势能
    active_sources = [
        (int(src["x"]), int(src["y"]))
        for src in snapshot.get("sources", [])
        if int(src.get("energy", 0)) > 0
    ]
    ctrl = snapshot.get("controller") or {}
    ctrl_xy = (int(ctrl["x"]), int(ctrl["y"])) if ctrl.get("user") == user_id and "x" in ctrl else None

    creep_e = 0.0
    body_val = 0.0
    geo_src = 0.0
    geo_sink = 0.0
    for cr in snapshot.get("creeps", []):
        if cr.get("user") != user_id or cr.get("spawning", False):
            continue
        en = max(0.0, float(cr.get("energy", 0)))
        cap = max(0.0, float(cr.get("storeCapacity", 0)))
        creep_e += en
        wk, ca, mv = _active_part_counts(cr)
        body_val += (
            wk * _USEFUL_BODY_PART_VALUE["work"]
            + ca * _USEFUL_BODY_PART_VALUE["carry"]
            + mv * _USEFUL_BODY_PART_VALUE["move"]
        )
        cx, cy = int(cr["x"]), int(cr["y"])
        if en <= 0.0 and wk > 0 and cap > 0 and active_sources:
            d_min = min(chebyshev(cx, cy, sx, sy) for sx, sy in active_sources)
            geo_src += max(0.0, 1.0 - float(d_min) / 49.0) * c.w_geo_src
        elif en > 0.0:
            sinks: list[tuple[int, int]] = list(unfilled_spawn_xy)
            if wk > 0:
                sinks.extend(site_xy)
                if ctrl_xy is not None:
                    sinks.append(ctrl_xy)
            if sinks:
                d_min = min(chebyshev(cx, cy, tx, ty) for tx, ty in sinks)
                geo_sink += max(0.0, 1.0 - float(d_min) / 49.0) * c.w_geo_sink

    body_val = min(body_val, c.useful_body_cap)
    geo_src = min(geo_src, c.w_geo_src_cap)
    geo_sink = min(geo_sink, c.w_geo_sink_cap)

    energy_phi = (
        c.w_drop_energy * drop_e
        + c.w_creep_energy * creep_e
        + c.w_store_energy * store_e
        + c.w_spawn_energy * spawn_e
        + c.w_site_progress * site_prog
        + c.w_built_struct * built_val
        + c.w_useful_body * body_val
    )
    return float(energy_phi + geo_src + geo_sink)


def _progress_fingerprint(snapshot: dict[str, Any]) -> float:
    """用于训练期无进展早停检测的经济总进度指标（不进入奖励公式）。"""
    ctrl = snapshot.get("controller") or {}
    ctrl_cum = cumulative_controller_energy(int(ctrl.get("level", 1)), int(ctrl.get("progress", 0)))
    user_id = snapshot.get("userId", "")
    site_p = sum(
        float(cs.get("progress", 0))
        for cs in snapshot.get("constructionSites", [])
        if cs.get("user") == user_id
    )
    built_n = sum(
        1
        for s in snapshot.get("structures", [])
        if s.get("user") == user_id and s.get("type") in ("extension", "container", "tower", "storage", "link")
    )
    return float(ctrl_cum) + site_p + built_n * 1000.0


@dataclass
class StepRewardInfo:
    reward: float
    main_reward: float
    shaping_reward: float
    phase: EpisodePhase
    terminated: bool
    truncated: bool
    stagnated: bool
    potential: float
    ctrl_cum_energy: int


class RewardTracker:
    """单槽位跨 tick 奖励与生命周期状态机跟踪器（reset 时显式清零，无跨局残留）。"""

    def __init__(self, cfg: RewardConfig | None = None) -> None:
        self.cfg = cfg or RewardConfig()
        self.phase: EpisodePhase = EpisodePhase.RUNNING_PRE_RCL3
        self.prev_phi: float = 0.0
        self.max_seen_ctrl_cum: int = 0
        self.ctrl_reward_given: float = 0.0
        self.best_fingerprint: float = 0.0
        self.ticks_since_progress: int = 0
        self.t_rcl3: int | None = None
        self.ep_return: float = 0.0
        self.ep_main_return: float = 0.0
        self.ep_shaping_return: float = 0.0

    def reset(self, init_snapshot: dict[str, Any]) -> None:
        self.phase = EpisodePhase.RUNNING_PRE_RCL3
        self.prev_phi = compute_potential(init_snapshot, self.cfg)
        ctrl = init_snapshot.get("controller") or {}
        self.max_seen_ctrl_cum = cumulative_controller_energy(
            int(ctrl.get("level", 1)), int(ctrl.get("progress", 0))
        )
        self.ctrl_reward_given = 0.0
        self.best_fingerprint = _progress_fingerprint(init_snapshot)
        self.ticks_since_progress = 0
        self.t_rcl3 = None
        self.ep_return = 0.0
        self.ep_main_return = 0.0
        self.ep_shaping_return = 0.0

    def step(
        self,
        next_snapshot: dict[str, Any],
        env_done: bool,
        env_passed: bool,
        env_t_rcl3: int | None = None,
        env_steady_evaluated: bool | None = None,
    ) -> StepRewardInfo:
        c = self.cfg
        ctrl = next_snapshot.get("controller") or {}
        rcl = int(ctrl.get("level", 1))
        ctrl_cum = cumulative_controller_energy(rcl, int(ctrl.get("progress", 0)))

        # 1. 主目标：每 tick 时间成本 + 单调控制器累计增量奖励（整局严格封顶 +10.0）
        main_r = c.tick_penalty
        if ctrl_cum > self.max_seen_ctrl_cum:
            delta_e = float(ctrl_cum - self.max_seen_ctrl_cum)
            self.max_seen_ctrl_cum = ctrl_cum
            raw_bonus = c.ctrl_energy_scale * (delta_e / c.ctrl_energy_target)
            allow = max(0.0, c.ctrl_energy_scale - self.ctrl_reward_given)
            bonus = min(raw_bonus, allow)
            self.ctrl_reward_given += bonus
            main_r += bonus

        # 2. 更新 MECE 生命周期状态机
        if env_t_rcl3 is not None and self.t_rcl3 is None:
            self.t_rcl3 = int(env_t_rcl3)
        elif self.t_rcl3 is None and rcl >= 3:
            self.t_rcl3 = int(next_snapshot.get("tick", 0))

        fp = _progress_fingerprint(next_snapshot)
        if fp > self.best_fingerprint + 1e-6:
            self.best_fingerprint = fp
            self.ticks_since_progress = 0
        else:
            self.ticks_since_progress += 1

        terminated = False
        truncated = False
        stagnated = False
        if env_done:
            if self.t_rcl3 is not None:
                if env_passed:
                    self.phase = EpisodePhase.TERMINATED_STEADY_PASS
                    terminated = True
                    main_r += c.steady_pass_base + c.steady_pass_speed_scale * max(
                        0.0, float(c.steady_pass_ref_ticks - self.t_rcl3)
                    )
                elif env_steady_evaluated is not False:
                    self.phase = EpisodePhase.TERMINATED_FAKE_RCL3
                    terminated = True
                    main_r += c.fake_rcl3_penalty
                else:
                    self.phase = EpisodePhase.TRUNCATED_HORIZON
                    truncated = True
            else:
                self.phase = EpisodePhase.TRUNCATED_HORIZON
                truncated = True
        elif (
            c.stagnation_ticks > 0
            and self.t_rcl3 is None
            and self.ticks_since_progress >= c.stagnation_ticks
        ):
            self.phase = EpisodePhase.TRUNCATED_HORIZON
            truncated = True
            stagnated = True
        elif self.t_rcl3 is not None:
            self.phase = EpisodePhase.RUNNING_POST_RCL3_STEADY_WINDOW
        else:
            self.phase = EpisodePhase.RUNNING_PRE_RCL3

        # 3. 势能塑形项：gamma * Phi(S_{t+1}) - Phi(S_t)
        next_phi = compute_potential(next_snapshot, c)
        shaping_r = c.shaping_scale * (c.gamma * next_phi - self.prev_phi)
        self.prev_phi = next_phi

        total_r = main_r + shaping_r
        self.ep_return += total_r
        self.ep_main_return += main_r
        self.ep_shaping_return += shaping_r

        return StepRewardInfo(
            reward=float(total_r),
            main_reward=float(main_r),
            shaping_reward=float(shaping_r),
            phase=self.phase,
            terminated=terminated,
            truncated=truncated,
            stagnated=stagnated,
            potential=float(next_phi),
            ctrl_cum_energy=int(ctrl_cum),
        )
