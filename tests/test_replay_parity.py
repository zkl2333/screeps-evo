"""反例 2：多张真实形态地图 100% 逐帧回放等价校验测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from bridge.paths import repo_root, zero_sim_bin
from scripts.verify_replay import verify_trace


def test_replay_parity_across_recorded_maps():
    if not zero_sim_bin().exists():
        pytest.skip("zero-sim binary not built yet")
    trace_dir = repo_root() / "data" / "traces"
    traces = sorted(trace_dir.glob("replay_*.jsonl")) if trace_dir.exists() else []
    if len(traces) < 3:
        pytest.skip("Need at least 3 replay_*.jsonl traces under data/traces/")

    seen_sources: set[int] = set()
    rcl3_steady_passes = 0
    for tp in traces:
        res = verify_trace(tp)
        assert res["passed"], f"Replay mismatch on {tp.name}: {res['mismatches'][:1]}"
        assert res["ticksVerified"] == res["expectedTicks"]
        if res["tRcl3"] is not None and res["steadyPassed"] is True:
            rcl3_steady_passes += 1
        if res["sources"] is not None:
            seen_sources.add(int(res["sources"]))

    assert 1 in seen_sources and 2 in seen_sources, f"Expected both 1-source and 2-source maps, got {seen_sources}"
    assert rcl3_steady_passes >= 1, "Expected at least one RCL3 + 300 tick steady-state replay trace"
