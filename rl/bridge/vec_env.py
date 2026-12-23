"""多进程并行免 V8 `ZeroSimPipe` 向量化环境封装（固定静态槽位打包 + 自动 reset）。

每个 worker 进程独占 1 个常驻 `zero-sim gym-pipe` 子进程，并行完成 JSON 解析、
`encode_observation`、`compute_action_masks`、`RewardTracker` 与动作解码；
主进程仅负责 MPS GPU 批量前向推理与 PPO 更新，最大化 M4 CPU/GPU 流水并行吞吐。
"""

from __future__ import annotations

from dataclasses import asdict
import multiprocessing as mp
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from bridge.codec import (
    CreepAction,
    SpawnAction,
    StructuredActions,
    TowerAction,
    decode_actions_to_intents,
)
from bridge.env import ZeroSimPipe
from zero.mask import ActionMasks, compute_action_masks
from zero.obs import EncodedObs, encode_observation
from zero.pathfinder import PathCache
from zero.reward import RewardConfig, RewardTracker
from zero.schema import (
    CONTROLLER_STRUCTURES,
    MAX_TICKS,
    N_MAX_ENTITIES,
    NUM_BUILD_TYPES,
    NUM_SPAWN_DIRS,
    NUM_SPAWN_OPS,
    NUM_TOWER_OPS,
    NUM_WORK_OPS,
    POST_RCL3_TICKS,
    ROOM_SIZE,
    SPAWN_OP_TO_IDX,
    WORK_OP_RANGE,
    WORK_OPS,
    cumulative_controller_energy,
)

MAX_SPAWN_SLOTS = CONTROLLER_STRUCTURES["spawn"][8]  # 3
MAX_TOWER_SLOTS = CONTROLLER_STRUCTURES["tower"][8]  # 6
MAX_LINK_SLOTS = CONTROLLER_STRUCTURES["link"][8]    # 6


def pack_obs_and_masks(
    snapshot: dict[str, Any],
    obs: EncodedObs,
    masks: ActionMasks,
    prev_ent_id_to_idx: dict[str, int],
) -> dict[str, np.ndarray]:
    """将单帧观测与掩码打包为固定静态形状 numpy 字典，供批量 MPS 推理与 rollout 缓存共用。"""
    user_id = snapshot.get("userId", "")
    n_slots = obs.entities.shape[0]
    entity_xy = np.zeros((n_slots, 2), dtype=np.int16)
    prev_slot = np.full((n_slots,), -1, dtype=np.int16)
    my_creep_mask = np.zeros((n_slots,), dtype=bool)

    mc_mt_mask = np.zeros((n_slots, 1 + n_slots), dtype=bool)
    mc_wk_mask = np.zeros((n_slots, NUM_WORK_OPS), dtype=bool)
    mc_pt_mask = np.zeros((n_slots, NUM_WORK_OPS, n_slots), dtype=bool)
    mc_mt_mask[:, 0] = True
    mc_wk_mask[:, 0] = True

    sp_idx = np.full((MAX_SPAWN_SLOTS,), -1, dtype=np.int16)
    sp_valid = np.zeros((MAX_SPAWN_SLOTS,), dtype=bool)
    sp_op_mask = np.zeros((MAX_SPAWN_SLOTS, NUM_SPAWN_OPS), dtype=bool)
    sp_op_mask[:, 0] = True
    sp_dir_mask = np.zeros((MAX_SPAWN_SLOTS, NUM_SPAWN_DIRS), dtype=bool)
    sp_pt_mask = np.zeros((MAX_SPAWN_SLOTS, NUM_SPAWN_OPS, n_slots), dtype=bool)

    tw_idx = np.full((MAX_TOWER_SLOTS,), -1, dtype=np.int16)
    tw_valid = np.zeros((MAX_TOWER_SLOTS,), dtype=bool)
    tw_op_mask = np.zeros((MAX_TOWER_SLOTS, NUM_TOWER_OPS), dtype=bool)
    tw_op_mask[:, 0] = True
    tw_pt_mask = np.zeros((MAX_TOWER_SLOTS, NUM_TOWER_OPS, n_slots), dtype=bool)

    lk_idx = np.full((MAX_LINK_SLOTS,), -1, dtype=np.int16)
    lk_valid = np.zeros((MAX_LINK_SLOTS,), dtype=bool)
    lk_mask = np.zeros((MAX_LINK_SLOTS, 1 + n_slots), dtype=bool)
    lk_mask[:, 0] = True

    for i, meta in enumerate(obs.entity_meta):
        obj = meta["obj"]
        entity_xy[i, 0] = int(obj.get("x", 0))
        entity_xy[i, 1] = int(obj.get("y", 0))
        if meta["kind"] == "creep" and obj.get("user") == user_id:
            oid = str(obj["id"])
            my_creep_mask[i] = True
            prev_slot[i] = prev_ent_id_to_idx.get(oid, -1)
            if oid in masks.creep_move_target:
                mc_mt_mask[i] = masks.creep_move_target[oid]
                mc_wk_mask[i] = masks.creep_work[oid]
                mc_pt_mask[i] = masks.creep_target[oid]

    for k, (sid, sop_m) in enumerate(masks.spawn_op.items()):
        if k >= MAX_SPAWN_SLOTS:
            break
        idx = obs.entity_id_to_idx.get(sid)
        if idx is None:
            continue
        sp_idx[k] = idx
        sp_valid[k] = True
        sp_op_mask[k] = sop_m
        sp_dir_mask[k] = masks.spawn_dir[sid]
        sp_pt_mask[k] = masks.spawn_target[sid]

    for k, (tid, top_m) in enumerate(masks.tower_op.items()):
        if k >= MAX_TOWER_SLOTS:
            break
        idx = obs.entity_id_to_idx.get(tid)
        if idx is None:
            continue
        tw_idx[k] = idx
        tw_valid[k] = True
        tw_op_mask[k] = top_m
        tw_pt_mask[k] = masks.tower_target[tid]

    for k, (lid, lm) in enumerate(masks.link_target.items()):
        if k >= MAX_LINK_SLOTS:
            break
        idx = obs.entity_id_to_idx.get(lid)
        if idx is None:
            continue
        lk_idx[k] = idx
        lk_valid[k] = True
        lk_mask[k] = lm

    return {
        "spatial": obs.spatial,
        "entities": obs.entities,
        "entity_mask": obs.entity_mask,
        "entity_xy": entity_xy,
        "globals": obs.globals,
        "prev_slot": prev_slot,
        "my_creep_mask": my_creep_mask,
        "mc_mt_mask": mc_mt_mask,
        "mc_wk_mask": mc_wk_mask,
        "mc_pt_mask": mc_pt_mask,
        "sp_idx": sp_idx,
        "sp_valid": sp_valid,
        "sp_op_mask": sp_op_mask,
        "sp_dir_mask": sp_dir_mask,
        "sp_pt_mask": sp_pt_mask,
        "spawn_energy": np.array(int(masks.spawn_energy_available), dtype=np.int32),
        "tw_idx": tw_idx,
        "tw_valid": tw_valid,
        "tw_op_mask": tw_op_mask,
        "tw_pt_mask": tw_pt_mask,
        "lk_idx": lk_idx,
        "lk_valid": lk_valid,
        "lk_mask": lk_mask,
        "btype_mask": masks.build_type,
        "bxy_mask_all": masks.build_xy.reshape(NUM_BUILD_TYPES, ROOM_SIZE * ROOM_SIZE),
        "rm_mask": masks.remove_ptr,
    }


def _unpack_action_to_structured(
    packed_act: dict[str, Any],
    obs: EncodedObs,
    sp_idx: np.ndarray,
    sp_valid: np.ndarray,
    tw_idx: np.ndarray,
    tw_valid: np.ndarray,
    lk_idx: np.ndarray,
    lk_valid: np.ndarray,
    user_id: str,
    packed_mask: dict[str, np.ndarray] | None = None,
) -> StructuredActions:
    actions = StructuredActions()
    mc_mt = packed_act["mc_mt"]
    mc_wk = packed_act["mc_wk"]
    mc_pt = packed_act["mc_pt"]
    n_slots = obs.entities.shape[0]
    for i, meta in enumerate(obs.entity_meta):
        if meta["kind"] == "creep" and meta["obj"].get("user") == user_id:
            cid = str(meta["obj"]["id"])
            wk = int(mc_wk[i])
            mt = int(mc_mt[i])
            pt = int(mc_pt[i])
            tg: int | None = pt if (0 <= wk < len(WORK_OPS) and WORK_OPS[wk] in WORK_OP_RANGE and 0 <= pt < n_slots) else None
            if packed_mask is not None and i < packed_mask["mc_wk_mask"].shape[0]:
                if wk < 0 or wk >= packed_mask["mc_wk_mask"].shape[1] or not bool(packed_mask["mc_wk_mask"][i, wk]):
                    wk, tg = 0, None
                elif WORK_OPS[wk] in WORK_OP_RANGE and (tg is None or not bool(packed_mask["mc_pt_mask"][i, wk, tg])):
                    wk, tg = 0, None
                if mt < 0 or mt >= packed_mask["mc_mt_mask"].shape[1] or not bool(packed_mask["mc_mt_mask"][i, mt]):
                    mt = 0
            elif wk < 0 or wk >= len(WORK_OPS):
                wk, tg = 0, None
            elif tg is None and wk > 0 and WORK_OPS[wk] in WORK_OP_RANGE:
                wk = 0
            actions.creeps[cid] = CreepAction(move_target=mt if mt >= 0 else 0, work_op=wk, target_idx=tg)

    sp_op = packed_act["sp_op"]
    sp_dir = packed_act["sp_dir"]
    sp_pt = packed_act["sp_pt"]
    sp_body_tok = packed_act["sp_body_tok"]
    sp_body_len = packed_act["sp_body_len"]
    for k in range(MAX_SPAWN_SLOTS):
        if not bool(sp_valid[k]):
            continue
        idx = int(sp_idx[k])
        if idx < 0 or idx >= len(obs.entity_ids):
            continue
        sid = obs.entity_ids[idx]
        op = int(sp_op[k])
        sa = SpawnAction(spawn_op=op)
        if op == SPAWN_OP_TO_IDX["createCreep"]:
            blen = int(sp_body_len[k])
            toks = [int(t) for t in sp_body_tok[k, :blen] if int(t) > 0]
            if toks:
                sa.body_seq = toks
                sa.spawn_dir = int(sp_dir[k])
            else:
                sa.spawn_op = SPAWN_OP_TO_IDX["noop"]
        elif op in (SPAWN_OP_TO_IDX["renewCreep"], SPAWN_OP_TO_IDX["recycleCreep"]):
            pt = int(sp_pt[k])
            if pt >= 0:
                sa.target_idx = pt
            else:
                sa.spawn_op = SPAWN_OP_TO_IDX["noop"]
        actions.spawns[sid] = sa

    tw_op = packed_act["tw_op"]
    tw_pt = packed_act["tw_pt"]
    for k in range(MAX_TOWER_SLOTS):
        if not bool(tw_valid[k]):
            continue
        idx = int(tw_idx[k])
        if idx < 0 or idx >= len(obs.entity_ids):
            continue
        tid = obs.entity_ids[idx]
        op = int(tw_op[k])
        pt = int(tw_pt[k])
        actions.towers[tid] = TowerAction(tower_op=op, target_idx=(pt if (op > 0 and pt >= 0) else None))

    lk_tgt = packed_act["lk_tgt"]
    for k in range(MAX_LINK_SLOTS):
        if not bool(lk_valid[k]):
            continue
        idx = int(lk_idx[k])
        if idx < 0 or idx >= len(obs.entity_ids):
            continue
        actions.links[obs.entity_ids[idx]] = int(lk_tgt[k])

    bt = int(packed_act["btype"])
    bxy = int(packed_act["bxy"])
    if packed_mask is not None:
        if bt < 0 or bt >= packed_mask["btype_mask"].shape[0] or not bool(packed_mask["btype_mask"][bt]):
            bt, bxy = 0, -1
        elif bt > 0:
            if bxy < 0 or bxy >= ROOM_SIZE * ROOM_SIZE or not bool(packed_mask["bxy_mask_all"][bt, bxy]):
                bt, bxy = 0, -1
    if bt > 0 and bxy >= 0:
        by, bx = divmod(bxy, ROOM_SIZE)
        actions.build_type = bt
        actions.build_xy = (int(bx), int(by))
    rm_ptr = int(packed_act["rm_ptr"])
    if packed_mask is not None:
        if rm_ptr < 0 or rm_ptr >= packed_mask["rm_mask"].shape[0] or not bool(packed_mask["rm_mask"][rm_ptr]):
            rm_ptr = 0
    actions.remove_ptr = max(0, rm_ptr)
    return actions


def _worker_main(
    conn: Connection,
    seeds: list[int],
    worker_id: int,
    max_ticks: int,
    post_rcl3_ticks: int,
    reward_cfg_dict: dict[str, Any],
    rng_seed: int,
) -> None:
    cfg = RewardConfig(**reward_cfg_dict)
    rng = np.random.default_rng(rng_seed + worker_id * 997)
    tracker = RewardTracker(cfg)
    creep_seq = 0
    pipe: ZeroSimPipe | None = None
    cur_seed = int(seeds[worker_id % len(seeds)])
    cur_snap: dict[str, Any] = {}
    cur_obs: EncodedObs | None = None
    cur_packed: dict[str, np.ndarray] = {}
    prev_id_to_idx: dict[str, int] = {}
    terrain = ""
    path_cache = PathCache("0" * 2500)
    ep_max_rcl = 1
    ep_t_rcl2: int | None = None
    ep_spawn_creates = 0
    ep_build_sites = 0
    ep_recycles = 0

    def _pick_next_seed() -> int:
        return int(seeds[int(rng.integers(0, len(seeds)))])

    def _next_name(sid: str) -> str:
        nonlocal creep_seq
        creep_seq += 1
        return f"p{worker_id}_{creep_seq}_{sid[-2:]}"

    def _reset_local(seed: int) -> dict[str, np.ndarray]:
        nonlocal pipe, cur_seed, cur_snap, cur_obs, cur_packed, prev_id_to_idx, terrain
        nonlocal ep_max_rcl, ep_t_rcl2, ep_spawn_creates, ep_build_sites, ep_recycles
        cur_seed = int(seed)
        if pipe is None:
            pipe = ZeroSimPipe(seed=cur_seed, max_ticks=max_ticks, post_rcl3_ticks=post_rcl3_ticks)
        else:
            pipe.reset(seed=cur_seed, max_ticks=max_ticks, post_rcl3_ticks=post_rcl3_ticks)
        terrain = pipe.terrain
        cur_snap = pipe.last_reset["snapshot"]
        tracker.reset(cur_snap)
        path_cache.__init__(terrain)
        prev_id_to_idx = {}
        cur_obs = encode_observation(cur_snap, terrain)
        masks = compute_action_masks(cur_snap, terrain, cur_obs)
        cur_packed = pack_obs_and_masks(cur_snap, cur_obs, masks, prev_id_to_idx)
        prev_id_to_idx = dict(cur_obs.entity_id_to_idx)
        ep_max_rcl = 1
        ep_t_rcl2 = None
        ep_spawn_creates = 0
        ep_build_sites = 0
        ep_recycles = 0
        return cur_packed

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            elif cmd == "reset":
                s = _pick_next_seed() if payload is None else int(payload)
                conn.send(_reset_local(s))
            elif cmd == "step":
                assert pipe is not None and cur_obs is not None
                actions = _unpack_action_to_structured(
                    payload,
                    cur_obs,
                    cur_packed["sp_idx"],
                    cur_packed["sp_valid"],
                    cur_packed["tw_idx"],
                    cur_packed["tw_valid"],
                    cur_packed["lk_idx"],
                    cur_packed["lk_valid"],
                    cur_snap.get("userId", ""),
                    cur_packed,
                )
                for sa in actions.spawns.values():
                    if sa.spawn_op == SPAWN_OP_TO_IDX["createCreep"]:
                        ep_spawn_creates += 1
                    elif sa.spawn_op == SPAWN_OP_TO_IDX["recycleCreep"]:
                        ep_recycles += 1
                if actions.build_type > 0:
                    ep_build_sites += 1

                intents = decode_actions_to_intents(actions, cur_snap, cur_obs, creep_name_fn=_next_name, path_cache=path_cache)
                resp = pipe.step(intents, strip_non_physical=True)
                next_snap = resp["snapshot"]
                ctrl = next_snap.get("controller") or {}
                ep_max_rcl = max(ep_max_rcl, int(ctrl.get("level", 1)))
                if ep_t_rcl2 is None and int(ctrl.get("level", 1)) >= 2:
                    ep_t_rcl2 = int(next_snap.get("tick", 0))
                env_done = bool(resp["done"])
                env_passed = bool(resp["passed"])
                env_t_rcl3 = resp.get("tRcl3")

                rinfo = tracker.step(
                    next_snap,
                    env_done=env_done,
                    env_passed=env_passed,
                    env_t_rcl3=env_t_rcl3,
                    env_steady_evaluated=(resp.get("steady") is not None),
                )
                done = rinfo.terminated or rinfo.truncated
                info: dict[str, Any] = {
                    "phase": rinfo.phase.value,
                    "main_r": rinfo.main_reward,
                    "shaping_r": rinfo.shaping_reward,
                    "stagnated": rinfo.stagnated,
                }
                term_obs: dict[str, np.ndarray] | None = None
                if done:
                    end_tick = int(next_snap.get("tick", 0))
                    end_cum = cumulative_controller_energy(int(ctrl.get("level", 1)), int(ctrl.get("progress", 0)))
                    info["episode"] = {
                        "seed": cur_seed,
                        "endTick": end_tick,
                        "maxRcl": ep_max_rcl,
                        "tRcl2": ep_t_rcl2,
                        "tRcl3": tracker.t_rcl3,
                        "steadyPassed": bool(env_passed and rinfo.terminated),
                        "stagnated": rinfo.stagnated,
                        "phase": rinfo.phase.value,
                        "endCumEnergy": end_cum,
                        "epReturn": round(tracker.ep_return, 3),
                        "epMainReturn": round(tracker.ep_main_return, 3),
                        "epShapingReturn": round(tracker.ep_shaping_return, 3),
                        "spawnCreates": ep_spawn_creates,
                        "buildSites": ep_build_sites,
                        "recycles": ep_recycles,
                    }
                    # 保留终止帧轻观测供 TRUNCATED_HORIZON 做无偏 GAE V(S_next) bootstrap。
                    t_obs = encode_observation(next_snap, terrain)
                    t_masks = compute_action_masks(next_snap, terrain, t_obs)
                    t_pack = pack_obs_and_masks(next_snap, t_obs, t_masks, prev_id_to_idx)
                    term_obs = {
                        k: t_pack[k]
                        for k in ("spatial", "entities", "entity_mask", "entity_xy", "globals", "prev_slot", "my_creep_mask")
                    }
                    packed_next = _reset_local(_pick_next_seed())
                else:
                    cur_snap = next_snap
                    cur_obs = encode_observation(cur_snap, terrain)
                    masks = compute_action_masks(cur_snap, terrain, cur_obs)
                    cur_packed = pack_obs_and_masks(cur_snap, cur_obs, masks, prev_id_to_idx)
                    prev_id_to_idx = dict(cur_obs.entity_id_to_idx)
                    packed_next = cur_packed

                conn.send((packed_next, rinfo.reward, rinfo.terminated, rinfo.truncated, info, term_obs))
    finally:
        if pipe is not None:
            pipe.close()
        conn.close()


def _stack_dicts(dicts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = dicts[0].keys()
    return {k: np.stack([d[k] for d in dicts], axis=0) for k in keys}


class SubprocVecEnv:
    """管理 N 个常驻 `ZeroSimPipe` worker 进程的并行向量环境。"""

    def __init__(
        self,
        seeds: list[int],
        num_envs: int,
        max_ticks: int = MAX_TICKS,
        post_rcl3_ticks: int = POST_RCL3_TICKS,
        reward_cfg: RewardConfig | None = None,
        rng_seed: int = 42,
    ) -> None:
        assert seeds and all(int(s) < 500 for s in seeds), "在线训练种子必须严格满足 seed < 500！"
        self.seeds = [int(s) for s in seeds]
        self.num_envs = int(num_envs)
        self.reward_cfg = reward_cfg or RewardConfig()
        ctx = mp.get_context("spawn")
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        rc_dict = asdict(self.reward_cfg)
        for i in range(self.num_envs):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(
                target=_worker_main,
                args=(child_c, self.seeds, i, max_ticks, post_rcl3_ticks, rc_dict, rng_seed),
                daemon=True,
            )
            p.start()
            child_c.close()
            self._conns.append(parent_c)
            self._procs.append(p)

    def reset(self, seeds: list[int] | None = None) -> dict[str, np.ndarray]:
        for i, c in enumerate(self._conns):
            s = seeds[i] if seeds is not None else None
            c.send(("reset", s))
        return _stack_dicts([c.recv() for c in self._conns])

    def step(
        self, batch_actions: list[dict[str, Any]]
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, np.ndarray] | None]]:
        for c, act in zip(self._conns, batch_actions):
            c.send(("step", act))
        res = [c.recv() for c in self._conns]
        obs_batch = _stack_dicts([r[0] for r in res])
        rewards = np.array([r[1] for r in res], dtype=np.float32)
        terminated = np.array([r[2] for r in res], dtype=bool)
        truncated = np.array([r[3] for r in res], dtype=bool)
        infos = [r[4] for r in res]
        term_obs = [r[5] for r in res]
        return obs_batch, rewards, terminated, truncated, infos, term_obs

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
                c.close()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1)

    def __enter__(self) -> SubprocVecEnv:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
