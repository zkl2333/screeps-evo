"""R1 复审 5 项后续缺陷回归测试（行为级断言，零长训练）。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bridge.codec import decode_actions_to_intents
from bridge.vec_env import _unpack_action_to_structured, pack_obs_and_masks
from zero.mask import compute_action_masks
from zero.obs import encode_observation
from zero.pathfinder import PathCache, resolve_arrive_range
from zero.schema import (
    BODYPART_COST,
    NUM_WORK_OPS,
    ROOM_SIZE,
    WORK_OP_RANGE,
    WORK_OP_TO_IDX,
)
import zero.preflight_gates as pg


def _load_preflight_script():
    script = Path(__file__).resolve().parents[1] / "scripts" / "preflight_check.py"
    spec = importlib.util.spec_from_file_location("preflight_check_under_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p1_arrive_range_wall_rampart_repair_vs_dismantle_or_noop():
    for st_type in ("constructedWall", "rampart"):
        r_repair = resolve_arrive_range(WORK_OP_TO_IDX["repair"], "structure", st_type)
        r_dismantle = resolve_arrive_range(WORK_OP_TO_IDX["dismantle"], "structure", st_type)
        r_noop = resolve_arrive_range(WORK_OP_TO_IDX["noop"], "structure", st_type)
        assert r_repair == WORK_OP_RANGE["repair"] and r_repair > r_dismantle
        assert r_dismantle == WORK_OP_RANGE["dismantle"] == 1
        assert r_noop == 1


def test_p1_overfit_gate_seed_dir_cleans_stale_and_checks_returncode(monkeypatch, tmp_path):
    mod = _load_preflight_script()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    bench_dir = tmp_path / "data" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "rcl3_teacher_baseline.json").write_text(
        json.dumps({"results": [{"type": "summary", "seed": 3, "tRcl3": 5000, "maxRcl": 3}]}),
        encoding="utf-8",
    )

    seed_dir = tmp_path / "data" / "runs" / "preflight_overfit_seed_3"
    seed_dir.mkdir(parents=True)
    (seed_dir / "overfit.pt").write_bytes(b"stale checkpoint")
    (seed_dir / "epoch_99.pt").write_bytes(b"stale epoch")
    other_dir = tmp_path / "data" / "runs" / "preflight_overfit_seed_25"
    other_dir.mkdir(parents=True)
    other_marker = other_dir / "overfit.pt"
    other_marker.write_bytes(b"other seed untouched")

    eval_calls: list[str] = []
    monkeypatch.setattr(mod, "load_model_from_checkpoint", lambda path, dev: (object(), {"epoch": 1}))

    def fake_eval(model, seed, **kwargs):
        eval_calls.append(str(seed))
        return {
            "maxRcl": 1, "tRcl2": None, "tRcl3": None, "steadyPassed": False,
            "actionCounts": {"buildSite": 0, "dismantle": 0}, "cumE": 0, "endCumulativeEnergy": 0,
            "builtExtensions": 0, "wallSeconds": 0.1,
        }

    monkeypatch.setattr(mod, "evaluate_single_seed", fake_eval)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)

    captured: dict[str, Any] = {}

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.returncode = captured["returncode"]
            self._exit_now = captured.get("exit_now", True)
            captured["cmd"] = cmd
            run_dir_arg = cmd[cmd.index("--run-dir") + 1]
            best_out_arg = cmd[cmd.index("--best-out") + 1]
            captured["run_dir_arg"] = run_dir_arg
            if captured.get("write_ckpt", False):
                out_p = tmp_path / best_out_arg
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(b"fresh model")

        def poll(self):
            return self.returncode if self._exit_now else None

        def wait(self, timeout=None):
            return self.returncode

        @property
        def pid(self) -> int:
            return 999999999

    monkeypatch.setattr(mod.subprocess, "Popen", FakeProc)

    # A) 训练非超时失败（returncode != 0）：必须抛错且不得调用评测沿用旧权重
    captured.update({"returncode": 2, "exit_now": True, "write_ckpt": False})
    with pytest.raises(RuntimeError):
        mod._run_overfit_gate(3, budget_seconds=30.0, init_ckpt="")
    assert eval_calls == [], "训练非零退出码时严禁继续沿用权重做闭环验收"
    # 启动训练前旧权重必须已被清除
    assert not (seed_dir / "overfit.pt").exists(), "启动训练前应删除旧的 overfit.pt"
    assert not (seed_dir / "epoch_99.pt").exists(), "启动训练前应清理同目录旧权重"
    assert other_marker.read_bytes() == b"other seed untouched", "不得删除其他种子的产物目录"

    # B) returncode == 0 但未产出新权重：即使目录曾有旧权重也必须抛错
    (seed_dir / "overfit.pt").write_bytes(b"stale again")
    captured.update({"returncode": 0, "exit_now": True, "write_ckpt": False})
    with pytest.raises(RuntimeError):
        mod._run_overfit_gate(3, budget_seconds=30.0, init_ckpt="")
    assert eval_calls == []

    # C) 正常退出且产出新权重：通过，且 --run-dir / --best-out 指向按种子隔离目录
    captured.update({"returncode": 0, "exit_now": True, "write_ckpt": True})
    out = mod._run_overfit_gate(3, budget_seconds=30.0, init_ckpt="")
    assert eval_calls == ["3"] and out["seed"] == 3
    assert "preflight_overfit_seed_3" in captured["run_dir_arg"]
    assert not captured["run_dir_arg"].endswith("preflight_overfit_seed1")
    assert "preflight_overfit_seed_3" in out["ckpt"]


def _rich_snapshot() -> dict[str, Any]:
    return {
        "room": "E1S1", "tick": 1, "userId": "u1",
        "energyAvailable": 300, "energyCapacityAvailable": 300,
        "controller": {"id": "ctrl", "x": 35, "y": 35, "level": 2, "user": "u1", "progress": 10, "progressTotal": 45000},
        "sources": [{"id": "src", "x": 10, "y": 10, "energy": 1000, "energyCapacity": 1500}],
        "minerals": [], "constructionSites": [], "resources": [], "tombstones": [], "ruins": [],
        "structures": [
            {"id": "sp", "type": "spawn", "x": 25, "y": 25, "user": "u1", "hits": 5000, "hitsMax": 5000, "energy": 300, "energyCapacity": 300},
            {"id": "tw", "type": "tower", "x": 26, "y": 25, "user": "u1", "hits": 3000, "hitsMax": 3000, "energy": 0, "energyCapacity": 100},
            {"id": "lk1", "type": "link", "x": 27, "y": 25, "user": "u1", "hits": 1000, "hitsMax": 1000, "energy": 50, "energyCapacity": 800},
            {"id": "lk2", "type": "link", "x": 28, "y": 25, "user": "u1", "hits": 1000, "hitsMax": 1000, "energy": 0, "energyCapacity": 800},
        ],
        "creeps": [
            {"id": "c1", "user": "u1", "x": 24, "y": 25, "hits": 300, "hitsMax": 300, "energy": 0, "storeCapacity": 50, "fatigue": 0, "spawning": False, "body": [{"type": "work", "hits": 100}, {"type": "move", "hits": 100}]},
            {"id": "c_far", "user": "u1", "x": 40, "y": 40, "hits": 300, "hitsMax": 300, "energy": 0, "storeCapacity": 50, "fatigue": 0, "spawning": False, "body": [{"type": "move", "hits": 100}]},
            {"id": "e1", "user": "u2", "x": 5, "y": 5, "hits": 300, "hitsMax": 300, "energy": 0, "storeCapacity": 50, "fatigue": 0, "spawning": False, "body": [{"type": "move", "hits": 100}]},
        ],
    }


def test_p2_intents_physical_errors_detects_illegal_spawn_tower_link():
    terrain = "0" * ROOM_SIZE * ROOM_SIZE
    snap = _rich_snapshot()
    obs = encode_observation(snap, terrain)
    masks = compute_action_masks(snap, terrain, obs)

    # 合法 createCreep（造价 150 <= 300，方向 1 在平地可用）与合法 link 传能不应误报
    ok_spawn_intents = {"sp": {"createCreep": {"name": "ok1", "body": ["work", "move"], "directions": [1]}}}
    assert pg.intents_physical_errors(ok_spawn_intents, snap, obs, masks) == []
    ok_link_intents = {"lk1": {"transfer": {"id": "lk2", "amount": 50}}}
    assert pg.intents_physical_errors(ok_link_intents, snap, obs, masks) == []

    bad_bodies = [
        ["work", "invalid_part"],  # 非法部位词表
        ["work", "work", "work", "work"],  # 造价 400 > energyAvailable 300
    ]
    for body in bad_bodies:
        assert pg.intents_physical_errors({"sp": {"createCreep": {"name": "bad", "body": body, "directions": [1]}}}, snap, obs, masks), f"非法身体必须被检出: {body}"

    # spawn_dir 不合法方向（>8）
    assert pg.intents_physical_errors({"sp": {"createCreep": {"name": "bad2", "body": ["work", "move"], "directions": [99]}}}, snap, obs, masks)

    # 母巢已在孵化或能量不足时 createCreep 违反 spawn_op 掩码
    snap_low_e = dict(snap, energyAvailable=20)
    masks_low = compute_action_masks(snap_low_e, terrain, obs)
    assert pg.intents_physical_errors(ok_spawn_intents, snap_low_e, obs, masks_low)

    # renewCreep / recycleCreep 目标不在掩码（超距或敌方 creep）
    for op in ("renewCreep", "recycleCreep"):
        assert pg.intents_physical_errors({"sp": {op: {"id": "c_far"}}}, snap, obs, masks)
        assert pg.intents_physical_errors({"sp": {op: {"id": "e1"}}}, snap, obs, masks)

    # 塔：能量为 0 时 attack 违反 tower_op 掩码；能量充足后攻击己方 creep 违反 tower_target 掩码
    assert pg.intents_physical_errors({"tw": {"attack": {"id": "e1"}}}, snap, obs, masks)
    snap_t2 = dict(snap, structures=[dict(s, energy=100) if s["id"] == "tw" else s for s in snap["structures"]])
    masks_t2 = compute_action_masks(snap_t2, terrain, obs)
    assert pg.intents_physical_errors({"tw": {"attack": {"id": "c1"}}}, snap_t2, obs, masks_t2)
    assert pg.intents_physical_errors({"tw": {"attack": {"id": "missing_id"}}}, snap_t2, obs, masks_t2)

    # Link：self-link 或非 link 目标违反 link_target 掩码
    assert pg.intents_physical_errors({"lk1": {"transfer": {"id": "lk1", "amount": 10}}}, snap, obs, masks)
    assert pg.intents_physical_errors({"lk1": {"transfer": {"id": "sp", "amount": 10}}}, snap, obs, masks)


def test_p2_mask_parity_missing_files_and_zero_ticks_fail(monkeypatch, tmp_path):
    empty_traces = tmp_path / "no_traces"
    empty_traces.mkdir()
    monkeypatch.setattr(pg, "traces_dir", lambda: empty_traces)
    r1 = pg.audit_offline_online_mask_parity(seed=3, ticks=100)
    assert r1["passed"] is False and r1["available"] is False and r1["checked_ticks"] == 0

    # 有 jsonl 但无打包 npz -> 也必须失败
    tdir = tmp_path / "traces2"
    tdir.mkdir()
    (tdir / "replay_seed_3.jsonl").write_text(json.dumps({"type": "header", "seed": 3, "terrain": "0" * 2500}) + "\n", encoding="utf-8")
    monkeypatch.setattr(pg, "traces_dir", lambda: tdir)
    monkeypatch.setattr("bridge.paths.packed_traces_dir", lambda: tmp_path / "no_packed")
    r2 = pg.audit_offline_online_mask_parity(seed=3, ticks=100)
    assert r2["passed"] is False and r2["available"] is False and r2["checked_ticks"] == 0

    # 有 jsonl（0 条 tick 记录）与有效 npz -> 0 帧比对必须判失败
    monkeypatch.setattr(pg, "traces_dir", lambda: tdir)
    from bridge.paths import packed_traces_dir as real_ptd

    monkeypatch.setattr("bridge.paths.packed_traces_dir", real_ptd)
    if (real_ptd() / "seed_3.npz").exists():
        r3 = pg.audit_offline_online_mask_parity(seed=3, ticks=100)
        assert r3["checked_ticks"] == 0 and r3["passed"] is False

    # preflight 的 g1 判定必须强要求 parity available 且 checked_ticks > 0
    mod = _load_preflight_script()
    a_off_ok = {"passed": True}
    assert mod.compute_gate1_passed(a_off_ok, {"available": False, "passed": False, "checked_ticks": 0}, 0) is False
    assert mod.compute_gate1_passed(a_off_ok, {"available": True, "passed": True, "checked_ticks": 0}, 0) is False
    assert mod.compute_gate1_passed(a_off_ok, {"available": True, "passed": True, "checked_ticks": 5}, 0) is True
    assert mod.compute_gate1_passed(a_off_ok, {"available": True, "passed": True, "checked_ticks": 5}, 1) is False


def test_p3_unpack_without_packed_mask_handles_wk_out_of_range():
    terrain = "0" * 2500
    snap = _rich_snapshot()
    obs = encode_observation(snap, terrain)
    masks = compute_action_masks(snap, terrain, obs)
    packed_mask = pack_obs_and_masks(snap, obs, masks, {})

    base_act = {
        "mc_mt": np.zeros((96,), dtype=np.int16),
        "mc_wk": np.zeros((96,), dtype=np.int16),
        "mc_pt": np.full((96,), -1, dtype=np.int16),
        "sp_op": np.zeros(3, dtype=np.int16), "sp_dir": np.zeros(3, dtype=np.int16), "sp_pt": np.full(3, -1, dtype=np.int16),
        "sp_body_tok": np.zeros((3, 51), dtype=np.int16), "sp_body_len": np.zeros(3, dtype=np.int16),
        "tw_op": np.zeros(6, dtype=np.int16), "tw_pt": np.full(6, -1, dtype=np.int16), "lk_tgt": np.zeros(6, dtype=np.int16),
        "btype": np.int16(0), "bxy": np.int16(-1), "rm_ptr": np.int16(0),
    }
    for bad_wk in (NUM_WORK_OPS + 10, 10**4, -5):
        act = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_act.items()}
        c_slot = obs.entity_id_to_idx["c1"]
        act["mc_wk"][c_slot] = bad_wk
        act["mc_pt"][c_slot] = obs.entity_id_to_idx["src"]
        # 不传 packed_mask 分支也不得抛 IndexError
        sa = _unpack_action_to_structured(
            act, obs, packed_mask["sp_idx"], packed_mask["sp_valid"],
            packed_mask["tw_idx"], packed_mask["tw_valid"],
            packed_mask["lk_idx"], packed_mask["lk_valid"], "u1", None,
        )
        ca = sa.creeps["c1"]
        assert ca.work_op == 0 and ca.target_idx is None
        intents = decode_actions_to_intents(sa, snap, obs, path_cache=PathCache(terrain))
        assert "harvest" not in intents.get("c1", {})


def test_oracle_closed_loop_emits_zero_illegal_spawn_intents():
    from bridge.paths import packed_traces_dir
    from zero.dataset import EpisodeShard

    p = packed_traces_dir() / "seed_3.npz"
    if not p.exists():
        pytest.skip("seed_3 packed trace unavailable")
    sh = EpisodeShard.load(p)
    res = pg.run_label_oracle_closed_loop(sh, max_ticks=900)
    assert res["illegalIntents"] == 0
