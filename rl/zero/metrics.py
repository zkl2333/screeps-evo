"""RCL 3 冲线后 +300 tick 不断粮稳态校验器（单一真源）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from zero.schema import (
    POST_RCL3_TICKS,
    STEADY_MIN_DELTA,
    STEADY_MIN_WORK_PARTS,
    cumulative_controller_energy,
)


@dataclass
class SteadyStateResult:
    reached_rcl3: bool
    t_rcl3: int | None
    checked: bool
    passed: bool
    post_work_parts: int
    post_ctrl_delta: int
    post_energy_delta: int
    reason: str


def evaluate_steady_state(
    t_rcl3: int | None,
    snap_at_rcl3: dict[str, Any] | None,
    snap_after_post: dict[str, Any] | None,
    post_ticks: int = POST_RCL3_TICKS,
) -> SteadyStateResult:
    """校验 DESIGN.md 第 2.2 节的防伪冲线稳态判据。"""
    if t_rcl3 is None or snap_at_rcl3 is None:
        return SteadyStateResult(
            reached_rcl3=False,
            t_rcl3=None,
            checked=False,
            passed=False,
            post_work_parts=0,
            post_ctrl_delta=0,
            post_energy_delta=0,
            reason="did_not_reach_rcl3",
        )
    if snap_after_post is None:
        return SteadyStateResult(
            reached_rcl3=True,
            t_rcl3=t_rcl3,
            checked=False,
            passed=False,
            post_work_parts=0,
            post_ctrl_delta=0,
            post_energy_delta=0,
            reason="missing_post_window",
        )

    elapsed = int(snap_after_post.get("tick", 0)) - t_rcl3
    if elapsed < post_ticks:
        return SteadyStateResult(
            reached_rcl3=True,
            t_rcl3=t_rcl3,
            checked=False,
            passed=False,
            post_work_parts=int(snap_after_post.get("aliveWorkParts", 0)),
            post_ctrl_delta=0,
            post_energy_delta=0,
            reason=f"post_window_too_short:{elapsed}<{post_ticks}",
        )

    c0 = snap_at_rcl3.get("controller", {})
    c1 = snap_after_post.get("controller", {})
    cum0 = cumulative_controller_energy(int(c0.get("level", 1)), int(c0.get("progress", 0)))
    cum1 = cumulative_controller_energy(int(c1.get("level", 1)), int(c1.get("progress", 0)))
    ctrl_delta = cum1 - cum0

    en0 = int(snap_at_rcl3.get("structureEnergyTotal", 0))
    en1 = int(snap_after_post.get("structureEnergyTotal", 0))
    en_delta = en1 - en0

    work_parts = int(snap_after_post.get("aliveWorkParts", 0))
    has_work = work_parts >= STEADY_MIN_WORK_PARTS
    has_output = ctrl_delta >= STEADY_MIN_DELTA or en_delta >= STEADY_MIN_DELTA

    if has_work and has_output:
        return SteadyStateResult(
            reached_rcl3=True,
            t_rcl3=t_rcl3,
            checked=True,
            passed=True,
            post_work_parts=work_parts,
            post_ctrl_delta=ctrl_delta,
            post_energy_delta=en_delta,
            reason="ok",
        )
    if not has_work and not has_output:
        reason = "insufficient_work_and_output"
    elif not has_work:
        reason = "insufficient_work_parts"
    else:
        reason = "insufficient_energy_or_progress"
    return SteadyStateResult(
        reached_rcl3=True,
        t_rcl3=t_rcl3,
        checked=True,
        passed=False,
        post_work_parts=work_parts,
        post_ctrl_delta=ctrl_delta,
        post_energy_delta=en_delta,
        reason=reason,
    )
