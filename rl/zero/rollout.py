"""基于免 V8 `ZeroSimPipe` 的闭环物理仿真评测与 HTML 回放关键帧采集器。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import statistics
import time
from typing import Any

import torch

from bridge.codec import decode_actions_to_intents
from bridge.env import ZeroSimPipe
from zero.intent_audit import intents_physical_errors
from zero.mask import compute_action_masks
from zero.pathfinder import PathCache
from zero.model import ScreepsZeroNet
from zero.obs import encode_observation
from zero.schema import (
    MAX_TICKS,
    POST_RCL3_TICKS,
    SPAWN_OP_TO_IDX,
    WORK_OP_TO_IDX,
    cumulative_controller_energy,
)


def _compact_frame(snapshot: dict[str, Any]) -> dict[str, Any]:
    """压缩单帧房间关键状态供 HTML 50×50 Canvas 回放使用（不含任何私有 Memory）。"""
    ctrl = snapshot.get("controller") or {}
    structs = [
        [s.get("type", ""), int(s["x"]), int(s["y"]), int(s.get("hits", 0)), int(s.get("energy", 0))]
        for s in snapshot.get("structures", [])
    ]
    sites = [
        [cs.get("structureType", ""), int(cs["x"]), int(cs["y"]), int(cs.get("progress", 0)), int(cs.get("progressTotal", 1))]
        for cs in snapshot.get("constructionSites", [])
    ]
    creeps = [
        [
            str(c["id"])[-4:],
            int(c["x"]),
            int(c["y"]),
            int(c.get("energy", 0)),
            int(c.get("storeCapacity", 0)),
            int(c.get("ttl") or 0),
            len(c.get("body", [])),
            1 if c.get("user") == snapshot.get("userId") else 0,
        ]
        for c in snapshot.get("creeps", [])
        if not c.get("spawning", False)
    ]
    resources = [
        [int(r["x"]), int(r["y"]), int(r.get("amount", 0))]
        for r in snapshot.get("resources", [])
        if r.get("resourceType", "energy") == "energy"
    ]
    sources = [[int(s["x"]), int(s["y"]), int(s.get("energy", 0))] for s in snapshot.get("sources", [])]
    return {
        "t": int(snapshot.get("tick", 0)),
        "lvl": int(ctrl.get("level", 1)),
        "prog": int(ctrl.get("progress", 0)),
        "ptot": int(ctrl.get("progressTotal", 200)),
        "ea": int(snapshot.get("energyAvailable", 0)),
        "ec": int(snapshot.get("energyCapacityAvailable", 0)),
        "st": structs,
        "cs": sites,
        "cr": creeps,
        "rs": resources,
        "sr": sources,
    }


def evaluate_single_seed(
    model: ScreepsZeroNet,
    seed: int,
    device: torch.device,
    temperature: float = 0.0,
    spawn_temperature: float | None = None,
    build_temperature: float | None = None,
    body_temperature: float = 0.0,
    build_xy_temperature: float = 0.0,
    max_ticks: int = MAX_TICKS,
    post_rcl3_ticks: int = POST_RCL3_TICKS,
    record_replay: bool = False,
    replay_stride: int = 25,
) -> dict[str, Any]:
    """在免 V8 `ZeroSimPipe` 上完整实跑单张地图，返回严格物理成绩与可选回放帧。"""
    t0 = time.perf_counter()
    model.eval()
    state = model.init_policy_state(device)
    creep_seq = 0
    action_counts = {
        "spawnCreate": 0,
        "spawnRenew": 0,
        "spawnRecycle": 0,
        "buildSite": 0,
        "remove": 0,
        "towerAct": 0,
        "dismantle": 0,
    }
    first_spawn_energy: int | None = None
    spawn_energies: list[int] = []
    t_rcl2: int | None = None
    t_rcl3: int | None = None
    max_rcl = 1
    replay_frames: list[dict[str, Any]] = []
    terrain = ""
    room_name = ""
    sources_cnt = 0
    steady_info: dict[str, Any] | None = None
    passed = False
    built_ext_max = 0
    end_snap: dict[str, Any] = {}

    def _next_creep_name(sid: str) -> str:
        nonlocal creep_seq
        creep_seq += 1
        return f"z{creep_seq}_{sid[-2:]}"

    with ZeroSimPipe(seed=seed, max_ticks=max_ticks, post_rcl3_ticks=post_rcl3_ticks) as pipe:
        terrain = pipe.terrain
        path_cache = PathCache(terrain)
        source_e_spent = 0
        harvested_creep_e = 0
        pos_changes = 0
        adjacent_creep_ids: set[str] = set()
        hatched_creep_ids: set[str] = set()
        illegal_intents = 0
        room_name = pipe.room
        snap = pipe.last_reset["snapshot"]
        prev_src_e = sum(int(s.get("energy", 0)) for s in snap.get("sources", []))
        sources_cnt = int(pipe.last_reset.get("sources", len(snap.get("sources", []))))
        done = False

        if record_replay:
            replay_frames.append(_compact_frame(snap))

        while not done:
            obs = encode_observation(snap, terrain)
            masks = compute_action_masks(snap, terrain, obs)
            actions = model.act_single_tick(
                snap,
                obs,
                masks,
                state,
                device=device,
                temperature=temperature,
                spawn_temperature=spawn_temperature,
                build_temperature=build_temperature,
                body_temperature=body_temperature,
                build_xy_temperature=build_xy_temperature,
            )

            for sa in actions.spawns.values():
                if sa.spawn_op == SPAWN_OP_TO_IDX["createCreep"]:
                    action_counts["spawnCreate"] += 1
                    spawn_energies.append(int(masks.spawn_energy_available))
                    if first_spawn_energy is None:
                        first_spawn_energy = int(masks.spawn_energy_available)
                elif sa.spawn_op == SPAWN_OP_TO_IDX["renewCreep"]:
                    action_counts["spawnRenew"] += 1
                elif sa.spawn_op == SPAWN_OP_TO_IDX["recycleCreep"]:
                    action_counts["spawnRecycle"] += 1
            for ca in actions.creeps.values():
                if ca.work_op == WORK_OP_TO_IDX["dismantle"]:
                    action_counts["dismantle"] += 1
            if actions.build_type > 0:
                action_counts["buildSite"] += 1
            if actions.remove_ptr > 0:
                action_counts["remove"] += 1
            for ta in actions.towers.values():
                if ta.tower_op > 0:
                    action_counts["towerAct"] += 1

            for c in snap.get("creeps", []):
                if c.get("user") == snap.get("userId"):
                    cid0 = str(c["id"])
                    hatched_creep_ids.add(cid0)
                    cx0, cy0 = int(c["x"]), int(c["y"])
                    for s0 in snap.get("sources", []):
                        if max(abs(cx0 - int(s0["x"])), abs(cy0 - int(s0["y"]))) <= 1:
                            adjacent_creep_ids.add(cid0)
            prev_cpos = {str(c["id"]): (int(c["x"]), int(c["y"]), int(c.get("energy", 0))) for c in snap.get("creeps", [])}
            intents = decode_actions_to_intents(actions, snap, obs, creep_name_fn=_next_creep_name, path_cache=path_cache)
            illegal_intents += len(intents_physical_errors(intents, snap, obs, masks))
            resp = pipe.step(intents, strip_non_physical=True)
            snap = resp["snapshot"]
            new_src_e = sum(int(s.get("energy", 0)) for s in snap.get("sources", []))
            if new_src_e < prev_src_e:
                source_e_spent += prev_src_e - new_src_e
            prev_src_e = new_src_e
            for c in snap.get("creeps", []):
                cid0 = str(c["id"])
                if cid0 in prev_cpos:
                    px, py, pe = prev_cpos[cid0]
                    if (int(c["x"]), int(c["y"])) != (px, py):
                        pos_changes += 1
                    de = int(c.get("energy", 0)) - pe
                    if de > 0:
                        harvested_creep_e += de
            done = bool(resp["done"])
            passed = bool(resp["passed"])
            if resp.get("tRcl3") is not None and t_rcl3 is None:
                t_rcl3 = int(resp["tRcl3"])
            if resp.get("steady") is not None:
                steady_info = resp["steady"]

            ctrl = snap.get("controller") or {}
            lvl = int(ctrl.get("level", 1))
            if lvl > max_rcl:
                max_rcl = lvl
            ext_now = sum(1 for st in snap.get("structures", []) if st.get("type") == "extension" and st.get("user") == snap.get("userId"))
            if ext_now > built_ext_max:
                built_ext_max = ext_now
            if t_rcl2 is None and lvl >= 2:
                t_rcl2 = int(snap.get("tick", 0))

            if record_replay and (done or int(snap.get("tick", 0)) % replay_stride == 0):
                replay_frames.append(_compact_frame(snap))

        end_snap = snap

    wall_s = time.perf_counter() - t0
    ctrl_end = end_snap.get("controller") or {}
    end_lvl = int(ctrl_end.get("level", 1))
    end_prog = int(ctrl_end.get("progress", 0))
    end_cum = cumulative_controller_energy(end_lvl, end_prog)
    end_tick = int(end_snap.get("tick", 0))

    result: dict[str, Any] = {
        "seed": int(seed),
        "room": room_name,
        "sources": sources_cnt,
        "endTick": end_tick,
        "maxRcl": max_rcl,
        "tRcl2": t_rcl2,
        "tRcl3": t_rcl3,
        "steadyPassed": passed,
        "steady": steady_info,
        "endCtrlLevel": end_lvl,
        "endCtrlProgress": end_prog,
        "endCumulativeEnergy": end_cum,
        "cumE": end_cum,
        "sourceEnergySpent": source_e_spent,
        "harvestedCreepEnergy": harvested_creep_e,
        "posChanges": pos_changes,
        "creepsEverAdjacentToSource": len(adjacent_creep_ids),
        "pathStats": dict(path_cache.stats),
        "aliveWorkPartsEnd": int(end_snap.get("aliveWorkParts", 0)),
        "illegalIntents": int(illegal_intents),
        "creepsHatched": len(hatched_creep_ids),
        "builtExtensions": int(built_ext_max),
        "endCreepCount": sum(1 for c in end_snap.get("creeps", []) if c.get("user") == end_snap.get("userId")),
        "actionCounts": action_counts,
        "firstSpawnEnergy": first_spawn_energy,
        "meanSpawnEnergy": round(statistics.mean(spawn_energies), 1) if spawn_energies else None,
        "wallSeconds": round(wall_s, 2),
        "msPerTick": round((wall_s * 1000.0) / max(1, end_tick), 3),
    }
    if record_replay:
        result["replay"] = {
            "seed": int(seed),
            "room": room_name,
            "sources": sources_cnt,
            "terrain": terrain,
            "controllerXY": [int(ctrl_end.get("x", 25)), int(ctrl_end.get("y", 25))],
            "stride": replay_stride,
            "frames": replay_frames,
        }
    return result


def _eval_worker(args: tuple[str, int, str, float, float | None, float | None, float, float, int, int, bool, int]) -> dict[str, Any]:
    ckpt_path, seed, dev_name, temp, s_temp, b_temp, body_temp, bxy_temp, max_t, post_t, rec, stride = args
    from zero.learner_bc import load_model_from_checkpoint

    torch.set_num_threads(1)
    device = torch.device(dev_name)
    model, _ = load_model_from_checkpoint(ckpt_path, device)
    return evaluate_single_seed(
        model=model,
        seed=seed,
        device=device,
        temperature=temp,
        spawn_temperature=s_temp,
        build_temperature=b_temp,
        body_temperature=body_temp,
        build_xy_temperature=bxy_temp,
        max_ticks=max_t,
        post_rcl3_ticks=post_t,
        record_replay=rec,
        replay_stride=stride,
    )


def evaluate_seeds_parallel(
    ckpt_path: str,
    seeds: list[int],
    workers: int = 4,
    device_name: str = "cpu",
    temperature: float = 0.0,
    spawn_temperature: float | None = None,
    build_temperature: float | None = None,
    body_temperature: float = 0.0,
    build_xy_temperature: float = 0.0,
    max_ticks: int = MAX_TICKS,
    post_rcl3_ticks: int = POST_RCL3_TICKS,
    replay_seeds: set[int] | None = None,
    replay_stride: int = 25,
) -> list[dict[str, Any]]:
    """多进程并行评测一组种子（默认 CPU 单线程 worker，彻底规避 MPS 跨进程上下文争用）。"""
    rep = replay_seeds or set()
    tasks = [
        (
            ckpt_path, int(s), device_name, temperature, spawn_temperature, build_temperature,
            body_temperature, build_xy_temperature, max_ticks, post_rcl3_ticks, int(s) in rep, replay_stride,
        )
        for s in seeds
    ]
    out: dict[int, dict[str, Any]] = {}
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r = _eval_worker(t)
            out[int(r["seed"])] = r
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            futs = [ex.submit(_eval_worker, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                out[int(r["seed"])] = r
    return [out[int(s)] for s in seeds]


def summarize_eval(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    passed = [r for r in rows if r.get("steadyPassed")]
    times = [int(r["tRcl3"]) for r in passed if r.get("tRcl3") is not None]
    return {
        "count": total,
        "reachedRcl2": sum(1 for r in rows if int(r.get("maxRcl", 1)) >= 2),
        "reachedRcl3": sum(1 for r in rows if r.get("tRcl3") is not None),
        "steadyPassed": len(passed),
        "passRate": round(len(passed) / total, 4) if total else 0.0,
        "tRcl3Mean": round(statistics.mean(times), 2) if times else None,
        "tRcl3Median": round(float(statistics.median(times)), 2) if times else None,
        "tRcl3Min": min(times) if times else None,
        "tRcl3Max": max(times) if times else None,
        "meanEndCumEnergy": round(statistics.mean(int(r.get("endCumulativeEnergy", 0)) for r in rows), 1) if rows else 0.0,
        "meanDismantle": round(statistics.mean(int(r.get("actionCounts", {}).get("dismantle", 0)) for r in rows), 2) if rows else 0.0,
        "meanBuildSite": round(statistics.mean(int(r.get("actionCounts", {}).get("buildSite", 0)) for r in rows), 2) if rows else 0.0,
    }
