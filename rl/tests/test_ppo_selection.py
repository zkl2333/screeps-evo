from __future__ import annotations

import importlib.util
from pathlib import Path

from zero.rollout import summarize_eval


def _load_train_ppo():
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_ppo.py"
    spec = importlib.util.spec_from_file_location("train_ppo_under_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(seed: int, rcl: int, t_rcl3: int | None, passed: bool, cum_e: int, end_creep: int = 5) -> dict:
    return {
        "seed": seed,
        "maxRcl": rcl,
        "tRcl2": 500 if rcl >= 2 else None,
        "tRcl3": t_rcl3,
        "steadyPassed": passed,
        "endCumulativeEnergy": cum_e,
        "endCreepCount": end_creep,
        "actionCounts": {"spawnCreate": 7, "spawnRecycle": 2, "buildSite": 3, "dismantle": 1},
    }


def test_summarize_eval_reports_mean_dismantle_and_rcl_counts():
    rows = [
        _row(501, 3, 3000, True, 12000),
        _row(502, 2, None, False, 6000),
    ]
    summary = summarize_eval(rows)
    assert summary["reachedRcl2"] == 2
    assert summary["reachedRcl3"] == 1
    assert summary["meanDismantle"] == 1.0


def test_val_score_key_prioritizes_rcl3_over_passed_and_mean_energy():
    mod = _load_train_ppo()
    # RCL 1/2 物理上不可能通过 RCL 3 稳态校验，passed 必须为 False。
    # 1 个 RCL3 但稳态未全过，应胜过 0 个 RCL3 但均能量更高（假稳态 passed=True）的基线。
    s_rcl3 = summarize_eval([_row(501, 3, 4000, True, 5000)] + [_row(502 + i, 1, None, False, 500) for i in range(7)])
    s_base = summarize_eval([_row(501 + i, 2, None, False, 50000) for i in range(8)])
    assert mod._val_score_key(s_rcl3) > mod._val_score_key(s_base)

    # reachedRcl3 数量优先于更早的 tRcl3Median（保持 steadyPassed 相同）。
    s_2rcl3 = summarize_eval([_row(501, 3, 6000, True, 1000), _row(502, 3, 6000, True, 1000), _row(503, 2, None, False, 1000)])
    s_1rcl3_fast = summarize_eval([_row(501, 3, 2000, True, 9000), _row(502, 2, None, True, 9000), _row(503, 2, None, True, 9000)])
    assert mod._val_score_key(s_2rcl3) == (2, 2, -6000.0, 3, 1000.0)
    assert mod._val_score_key(s_1rcl3_fast) == (3, 1, -2000.0, 3, 9000.0)

    # 均无 RCL3 时先看 reachedRcl2，再看均能量。
    s_rcl2 = summarize_eval([_row(501, 2, None, False, 1000)])
    s_cum = summarize_eval([_row(501, 1, None, False, 99999)])
    assert mod._val_score_key(s_rcl2) > mod._val_score_key(s_cum)

    # 完整物理口径排序：真稳态 RCL 3 > 裸 RCL 3（未过稳态） > 更快冲线中位用时 > RCL 2 推进 > 均能量。
    s_steady = summarize_eval([_row(501, 3, 5000, True, 1000)])
    s_bare_rcl3 = summarize_eval([_row(501, 3, 2000, False, 90000)])
    s_rcl3_slow = summarize_eval([_row(501, 3, 7000, False, 50000)])
    s_rcl2_hi_e = summarize_eval([_row(501, 2, None, False, 99999)])
    s_rcl1_hi_e = summarize_eval([_row(501, 1, None, False, 99999)])
    k_steady = mod._val_score_key(s_steady)
    k_bare = mod._val_score_key(s_bare_rcl3)
    k_slow = mod._val_score_key(s_rcl3_slow)
    k_rcl2 = mod._val_score_key(s_rcl2_hi_e)
    k_rcl1 = mod._val_score_key(s_rcl1_hi_e)
    assert k_steady > k_bare
    assert k_bare > k_slow  # 同为裸 RCL 3 时 tRcl3 更快者胜
    # 裸 RCL 3 数量多于稳态/均能量维度上的劣势时优先 RCL 3 数与用时
    s_2fast = summarize_eval([_row(501, 3, 2000, False, 100), _row(502, 3, 2000, False, 100)])
    s_1slow = summarize_eval([_row(501, 3, 7000, False, 99999), _row(502, 2, None, False, 99999)])
    assert mod._val_score_key(s_2fast) > mod._val_score_key(s_1slow)
    assert k_rcl2 > k_rcl1  # 均无 RCL3 时 RCL 2 推进优先于高均能量 RCL 1


def test_format_eval_row_extracts_expected_public_fields():
    mod = _load_train_ppo()
    out = mod._format_eval_row(_row(503, 3, 4321, True, 23456, end_creep=11))
    assert out == {
        "seed": 503,
        "maxRcl": 3,
        "tRcl2": 500,
        "tRcl3": 4321,
        "passed": True,
        "cumE": 23456,
        "endCreep": 11,
        "spC": 7,
        "rcC": 2,
        "bdC": 3,
        "disC": 1,
    }
