"""反例 3：RCL 3 + 300 tick 不断粮稳态校验（防伪冲线）单元测试。"""

from __future__ import annotations

from zero.metrics import evaluate_steady_state


def _snap(tick: int, level: int, progress: int, work: int, struct_energy: int) -> dict:
    return {
        "tick": tick,
        "controller": {"level": level, "progress": progress},
        "aliveWorkParts": work,
        "structureEnergyTotal": struct_energy,
    }


def test_steady_state_passes_with_progress():
    res = evaluate_steady_state(
        t_rcl3=1500,
        snap_at_rcl3=_snap(1500, 3, 0, 4, 300),
        snap_after_post=_snap(1800, 3, 600, 2, 300),
    )
    assert res.passed is True
    assert res.reason == "ok"


def test_steady_state_passes_with_structure_energy_gain():
    res = evaluate_steady_state(
        t_rcl3=1500,
        snap_at_rcl3=_snap(1500, 3, 0, 4, 300),
        snap_after_post=_snap(1800, 3, 100, 2, 900),
    )
    assert res.passed is True
    assert res.post_energy_delta == 600


def test_counterexample_3_rejects_low_work_parts():
    # 虽升至 RCL 3 且新增升级进度 >= 600，但 T+300 时仅剩 1 个存活 WORK 部位。
    res = evaluate_steady_state(
        t_rcl3=1500,
        snap_at_rcl3=_snap(1500, 3, 0, 4, 300),
        snap_after_post=_snap(1800, 3, 1200, 1, 800),
    )
    assert res.passed is False
    assert res.reason == "insufficient_work_parts"


def test_counterexample_3_rejects_starved_output():
    # 有足够 WORK 部位，但 300 tick 内进度与建筑总存能净增均不足 600。
    res = evaluate_steady_state(
        t_rcl3=1500,
        snap_at_rcl3=_snap(1500, 3, 0, 4, 300),
        snap_after_post=_snap(1800, 3, 599, 4, 899),
    )
    assert res.passed is False
    assert res.reason == "insufficient_energy_or_progress"


def test_counterexample_3_rejects_short_window_and_timeout():
    short = evaluate_steady_state(
        t_rcl3=1500,
        snap_at_rcl3=_snap(1500, 3, 0, 4, 300),
        snap_after_post=_snap(1799, 3, 2000, 6, 1000),
    )
    assert short.passed is False
    assert not short.checked

    timeout = evaluate_steady_state(t_rcl3=None, snap_at_rcl3=None, snap_after_post=None)
    assert timeout.passed is False
    assert not timeout.reached_rcl3
