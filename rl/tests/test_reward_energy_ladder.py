"""能量价值阶梯与身体构成分级奖励的行为回归测试（纯状态快照驱动，无引擎依赖）。

只断言物理行为不变量（净正孵化、净正升级、刷分环负收益、cap 与停滞早停），不写死系数取值。
"""

from __future__ import annotations

from typing import Any

import pytest

from zero.reward import EpisodePhase, RewardConfig, RewardTracker, compute_potential

_UID = "u1"
_PART_COST = {"work": 100, "carry": 50, "move": 50}


def _body(parts: tuple[str, ...]) -> tuple[list[dict[str, Any]], int]:
    return [{"type": p, "hits": 100} for p in parts], sum(_PART_COST[p] for p in parts)


def _creep(
    cid: str,
    x: int,
    y: int,
    parts: tuple[str, ...] = ("work", "carry", "move"),
    energy: int = 0,
    cap: int | None = None,
) -> dict[str, Any]:
    body, _ = _body(parts)
    n_carry = sum(1 for p in parts if p == "carry")
    store_cap = 50 * n_carry if cap is None else cap
    return {
        "id": cid, "name": cid, "user": _UID, "x": x, "y": y,
        "hits": 100 * len(parts), "hitsMax": 100 * len(parts),
        "energy": energy, "storeCapacity": store_cap, "fatigue": 0, "spawning": False,
        "body": body,
    }


def _spawn_s(e: int) -> dict[str, Any]:
    return {
        "id": "sp1", "type": "spawn", "x": 25, "y": 25, "user": _UID,
        "hits": 5000, "hitsMax": 5000, "energy": e, "energyCapacity": 300,
    }


def _snap(
    tick: int,
    spawn_e: int = 300,
    creeps: list[dict[str, Any]] | None = None,
    ctrl_prog: int = 0,
    src_e: int = 3000,
    extra_structs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    structs = [_spawn_s(spawn_e)] + list(extra_structs or [])
    return {
        "room": "E1S1", "tick": tick, "userId": _UID,
        "energyAvailable": spawn_e, "energyCapacityAvailable": 300,
        "controller": {
            "id": "ctrl1", "x": 30, "y": 30, "user": _UID,
            "level": 1, "progress": ctrl_prog, "progressTotal": 200,
        },
        "sources": [{"id": "src1", "x": 10, "y": 10, "energy": src_e, "energyCapacity": 3000}],
        "minerals": [], "structures": structs, "constructionSites": [],
        "creeps": list(creeps or []), "resources": [], "tombstones": [], "ruins": [],
    }


def _iso_cfg(**kwargs: Any) -> RewardConfig:
    kwargs.setdefault("w_geo_src", 0.0)
    kwargs.setdefault("w_geo_sink", 0.0)
    return RewardConfig(**kwargs)


def test_energy_ladder_and_upgrade_unit_value_strictly_ordered():
    """能量价值阶梯与单点控制器主奖励严格满足物理转化顺序。"""
    cfg = RewardConfig()
    ctrl_unit_main = cfg.ctrl_energy_scale / cfg.ctrl_energy_target
    assert 0.0 <= cfg.w_drop_energy < cfg.w_store_energy
    assert cfg.w_store_energy < cfg.w_creep_energy
    assert cfg.w_creep_energy < cfg.w_spawn_energy
    assert cfg.w_partial_body < cfg.w_spawn_energy
    assert cfg.w_spawn_energy < cfg.w_useful_body
    assert ctrl_unit_main > cfg.w_creep_energy, "单点升级主奖励必须大于背包能量势能单价"
    assert ctrl_unit_main > cfg.w_spawn_energy, "单点升级主奖励必须大于母巢能量势能单价"
    assert cfg.w_built_struct >= ctrl_unit_main, "建扩展单位势能不得低于直灌控制器单位收益"


def test_spawn_full_body_immediate_positive_partial_brick_scout_negative():
    """反例 1：孵健康全能体当帧总奖励严格 > 0；无 MOVE 砖头/纯 MOVE 侦察兵/无 CARRY WWM 当帧势能严格下降。"""
    cfg = _iso_cfg()

    # 1) 健康全能体 WCM：母巢支付其真实造价后立即出现，当帧总奖励（含 tick_penalty）严格 > 0
    parts = ("work", "carry", "move")
    _, cost = _body(parts)
    s0 = _snap(0, spawn_e=300)
    s1 = _snap(1, spawn_e=300 - cost, creeps=[_creep("c1", 25, 24, parts)])
    tr = RewardTracker(cfg)
    tr.reset(s0)
    info = tr.step(s1, env_done=False, env_passed=False)
    assert info.shaping_reward > 0.0
    assert info.main_reward == pytest.approx(cfg.tick_penalty)  # 未跨 RCL 里程碑、无采矿额外主奖励
    assert info.reward > 0.0, f"孵健康全能体当帧总奖励应严格为正，实测 {info.reward}"

    # 2) 残缺/无效身体：当帧总势能严格低于母巢能量转化的消耗
    for label, bad_parts in [
        ("immobile_brick_ww", ("work", "work")),
        ("no_carry_wwm", ("work", "work", "move")),
        ("no_carry_wm", ("work", "move")),
    ]:
        _, bcost = _body(bad_parts)
        b0 = _snap(0, spawn_e=300)
        b1 = _snap(1, spawn_e=300 - bcost, creeps=[_creep("cb", 25, 24, bad_parts)])
        btr = RewardTracker(cfg)
        btr.reset(b0)
        binfo = btr.step(b1, env_done=False, env_passed=False)
        assert compute_potential(b1, cfg) < compute_potential(b0, cfg), f"{label} 当帧势能应严格下降"
        assert binfo.shaping_reward < 0.0 and binfo.reward < 0.0, f"{label} 孵化当帧奖励应严格为负"

    # 3) 纯 MOVE 侦察兵：身体势能严格为 0（移除侦察兵后势能完全不变）
    scout = _creep("scout", 25, 24, ("move",))
    with_scout = _snap(1, spawn_e=300, creeps=[scout])
    without_scout = _snap(1, spawn_e=300, creeps=[])
    assert compute_potential(with_scout, cfg) == pytest.approx(compute_potential(without_scout, cfg))

    # 纯 MOVE 花费母巢能量孵出也必须是负收益
    _, mcost = _body(("move",))
    m0 = _snap(0, spawn_e=300)
    m1 = _snap(1, spawn_e=300 - mcost, creeps=[_creep("m1", 25, 24, ("move",))])
    mtr = RewardTracker(cfg)
    mtr.reset(m0)
    minfo = mtr.step(m1, env_done=False, env_passed=False)
    assert compute_potential(m1, cfg) < compute_potential(m0, cfg)
    assert minfo.shaping_reward < 0.0 and minfo.reward < 0.0


def test_upgrade_controller_step_strictly_positive_and_beats_idle():
    """反例 2：消耗背包 10 能量升级控制器（未跨 RCL2）当帧总奖励严格 > 0 且显著高于原地不动。"""
    cfg = _iso_cfg()
    base_creep = _creep("c1", 29, 30, ("work", "carry", "move"), energy=50)
    s0 = _snap(0, spawn_e=300, creeps=[base_creep], ctrl_prog=0)

    tr_up = RewardTracker(cfg)
    tr_up.reset(s0)
    after_creep = dict(base_creep, energy=40)
    s_up = _snap(1, spawn_e=300, creeps=[after_creep], ctrl_prog=10)
    info_up = tr_up.step(s_up, env_done=False, env_passed=False)

    tr_idle = RewardTracker(cfg)
    tr_idle.reset(s0)
    s_idle = _snap(1, spawn_e=300, creeps=[dict(base_creep)], ctrl_prog=0)
    info_idle = tr_idle.step(s_idle, env_done=False, env_passed=False)

    assert info_up.main_reward > 0.0, "升级主奖励在扣除 tick_penalty 后应为正"
    assert info_up.reward > 0.0, f"单步升级当帧总奖励应严格 > 0，实测 {info_up.reward}"
    assert info_idle.reward < 0.0, "原地抱能量不动应持续承担负 tick_penalty"
    assert info_up.reward > info_idle.reward


def test_spawn_recycle_suicide_remine_loop_discounted_return_negative():
    """反例 3：孵兵-回收/自杀-采矿补能闭环在任意 K 圈下折扣总回报严格 < 0。"""
    gamma = RewardConfig().gamma
    cfg = RewardConfig()
    wcm = ("work", "carry", "move")
    _, cost = _body(wcm)

    # 轨迹 A：回收立即全额返还能量到母巢（对刷分者最有利，连源能量都不动）→ 回到完全相同的 S0
    s0 = _snap(0, spawn_e=300, creeps=[])
    s_hatch = _snap(1, spawn_e=300 - cost, creeps=[_creep("c_new", 25, 24, wcm)])

    def run_closed_hatch_recycle(k_cycles: int) -> float:
        tr = RewardTracker(cfg)
        tr.reset(s0)
        total = 0.0
        g = 1.0
        tick = 0
        for _ in range(k_cycles):
            for st in (s_hatch, s0):
                tick += 1
                sc = dict(st, tick=tick)
                total += g * tr.step(sc, env_done=False, env_passed=False).reward
                g *= gamma
        return total

    for k in (1, 5, 20):
        ret = run_closed_hatch_recycle(k)
        assert ret < 0.0, f"孵化-回收闭环 K={k} 折扣回报应严格 < 0，实测 {ret}"

    # 轨迹 B：孵出后自杀/回收无返还（或部分损失），再由外部采矿把母巢能量从低位补回 300（源能量真实减少）
    refiller = _creep("c_refill", 15, 12, ("work", "carry", "move"), energy=0)

    def run_hatch_suicide_remined(k_cycles: int) -> float:
        src_base = 3000
        tr = RewardTracker(cfg)
        tr.reset(_snap(0, spawn_e=300, creeps=[refiller], src_e=src_base))
        total = 0.0
        g = 1.0
        tick = 0
        for _ in range(k_cycles):
            # 1) 孵出 WCM：母巢支出全部造价，场上多一只全能体
            step_states = [_snap(tick + 1, spawn_e=300 - cost, creeps=[refiller, _creep("c_loop", 25, 24, wcm)], src_e=src_base)]
            # 2) 立刻回收/自杀：新 creep 消失，母巢仅补回一半能量（保守留 50% 损失）
            spawn_after_rec = 300 - cost + cost // 2
            step_states.append(_snap(tick + 2, spawn_e=spawn_after_rec, creeps=[refiller], src_e=src_base))
            # 3) 外部采矿分 8 个 tick 把缺口能量补回母巢（源能量同步下降 1:1，计入真实采能奖励上限）
            deficit = 300 - spawn_after_rec
            for j in range(1, 9):
                se = spawn_after_rec + deficit * j // 8
                src_e = src_base - (deficit * j // 8)
                step_states.append(_snap(tick + 2 + j, spawn_e=se, creeps=[refiller], src_e=src_e))
            for sc in step_states:
                tick += 1
                info = tr.step(sc, env_done=False, env_passed=False)
                total += g * info.reward
                g *= gamma
            src_base -= deficit
            end_phi = compute_potential(_snap(0, spawn_e=300, creeps=[refiller], src_e=src_base), cfg)
            assert tr.prev_phi == pytest.approx(end_phi), "每圈结束母巢与身体状态必须回到初始水平"
        return total

    for k in (1, 5, 20):
        ret_b = run_hatch_suicide_remined(k)
        assert ret_b < 0.0, f"孵化-自杀-采矿补能闭环 K={k} 折扣回报应严格 < 0，实测 {ret_b}"


def test_useful_body_cap_saturation_and_full_energy_stagnation_negative():
    """反例 4：超过 useful_body_cap 后继续加全能体势能不再增长；满能量不升级停滞早停严格为负。"""
    cfg = _iso_cfg()
    base = _snap(0, spawn_e=300, creeps=[])
    creeps: list[dict[str, Any]] = []
    prev_phi = compute_potential(base, cfg)
    saturated_phi: float | None = None
    for i in range(80):
        creeps.append(_creep(f"c{i}", 20 + (i % 10), 20 + (i // 10), ("work", "carry", "move"), energy=0))
        snap = _snap(i + 1, spawn_e=300, creeps=creeps)
        phi = compute_potential(snap, cfg)
        assert phi >= prev_phi - 1e-9
        if saturated_phi is not None:
            assert phi == pytest.approx(saturated_phi), "达到 useful_body_cap 后身体势能不得继续增长"
        raw_body_phi = cfg.w_useful_body * sum(
            100 * sum(p["type"] == "work" for p in c["body"])
            + 50 * sum(p["type"] == "carry" for p in c["body"])
            + 50 * sum(p["type"] == "move" for p in c["body"])
            for c in creeps
        )
        if raw_body_phi >= cfg.w_useful_body * cfg.useful_body_cap:
            saturated_phi = phi
        prev_phi = phi
    assert saturated_phi is not None, "测试应真实触达 useful_body_cap 上限"

    # 满能量（背包已满 50/50）原地不升级，触发停滞早停且全程总回报严格为负
    cfg_s = RewardConfig(stagnation_ticks=20)
    full_c = _creep("c_full", 29, 30, ("work", "carry", "move"), energy=50)
    tr = RewardTracker(cfg_s)
    tr.reset(_snap(0, spawn_e=300, creeps=[full_c], ctrl_prog=0))
    tot = 0.0
    last = None
    for t in range(1, 200):
        info = tr.step(_snap(t, spawn_e=300, creeps=[full_c], ctrl_prog=0), env_done=False, env_passed=False)
        tot += info.reward
        last = info
        if info.terminated or info.truncated:
            break
    assert last is not None
    assert last.stagnated and last.terminated and not last.truncated
    assert last.phase is EpisodePhase.TERMINATED_STAGNATION
    assert tot < 0.0 and last.reward < 0.0
