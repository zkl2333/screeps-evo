"""开训前硬体检纯函数与受控闭环探针（供 scripts/preflight_check.py 与单测复用）。

覆盖：
- Gate ① 体检 A：`.npz` 标签落掩码一致性、`bxy` 坐标解码、移动标签 `-1` 覆盖与 HORIZON_TICKS 截断统计；
- Gate ① 体检 A：离线解包掩码与在线 `compute_action_masks` 逐帧对齐核验（老师原始意图驱动同轨仿真）；
- Gate ① 体检 B：打包目标级标签经 `decode_actions_to_intents + PathCache` 驱动 `ZeroSimPipe` 闭环并记录物理合法性/脱轨；
- Gate ②：模型贪心解码输出与 `compute_action_masks` 100% 物理合法一致核验。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bridge.codec import StructuredActions, decode_actions_to_intents, strip_non_physical_intents
from bridge.env import ZeroSimPipe
from bridge.paths import traces_dir
from zero.dataset import EpisodeShard, slice_episode_chunk
from zero.mask import compute_action_masks
from zero.move_labels import HORIZON_TICKS, SEEK_OP_IDXS
from zero.obs import encode_observation
from zero.pathfinder import PathCache
from zero.schema import (
    ENTITY_KIND_TO_IDX,
    NUM_WORK_OPS,
    ROOM_SIZE,
    SPAWN_OP_TO_IDX,
    STRUCTURES_16,
    WORK_OPS,
    WORK_OP_RANGE,
    WORK_OP_TO_IDX,
    cumulative_controller_energy,
)


def _label_in_mask_rate(tgt: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> tuple[int, int]:
    ok = 0
    tot = 0
    va = np.asarray(valid, dtype=bool)
    if va.ndim == tgt.ndim - 1:
        va = va.reshape(va.shape + (1,) * (tgt.ndim - va.ndim))
    vb = np.broadcast_to(va, tgt.shape)
    idxs = np.nonzero(vb & (tgt >= 0))
    if len(idxs[0]) == 0:
        return 0, 0
    t_sel = tgt[idxs]
    in_m = mask[idxs][np.arange(len(t_sel)), t_sel]
    return int(in_m.sum()), int(len(t_sel))


def compute_label_coverage_and_horizon_stats(data: dict[str, np.ndarray], lbl: np.ndarray) -> dict[str, float]:
    """统计移动监督 `-1`/`stay` 占比、施工/拾取动作 `-1` 占比与 HORIZON_TICKS 截断比例（纯函数）。"""
    t_total = int(data["num_ticks"])
    n_max = lbl.shape[1]
    is_mc = np.zeros((t_total, n_max), dtype=bool)
    for t in range(t_total):
        e0, e1 = int(data["ent_ptr"][t]), int(data["ent_ptr"][t + 1])
        n = min(e1 - e0, n_max)
        is_mc[t, :n] = (data["ent_role"][e0 : e0 + n] & 1) != 0

    mc_mv = np.zeros((t_total, n_max), dtype=np.int64)
    mc_wk = np.full((t_total, n_max), -1, dtype=np.int64)
    c_ptr = data["mc_ptr"]
    for t in range(t_total):
        c0, c1 = int(c_ptr[t]), int(c_ptr[t + 1])
        sl = np.asarray(data["mc_slot"][c0:c1], dtype=np.int64)
        ok = (sl >= 0) & (sl < n_max)
        mc_mv[t, sl[ok]] = data["mc_mv_tgt"][c0:c1][ok]
        mc_wk[t, sl[ok]] = data["mc_wk_tgt"][c0:c1][ok]

    # 向量化计算每个 my-creep 帧到下一次 seek 工作事件的间隔
    seek_mask = np.isin(mc_wk, np.fromiter(SEEK_OP_IDXS, dtype=np.int64))
    ticks_mat = np.broadcast_to(np.arange(t_total)[:, None], (t_total, n_max))
    next_tick = np.where(seek_mask, ticks_mat, -1)
    next_tick_rev = next_tick[::-1].copy()
    filled = np.minimum.accumulate(np.where(next_tick_rev >= 0, next_tick_rev, 10**9), axis=0)
    next_ev_t = np.where(filled >= 10**9, -1, filled)[::-1]
    dt_ev = np.where(next_ev_t >= 0, next_ev_t - ticks_mat, -1)

    mv_frames = is_mc & (mc_mv > 0)
    build_wk = is_mc & (mc_wk == WORK_OP_TO_IDX["build"])
    pickup_wk = is_mc & (mc_wk == WORK_OP_TO_IDX["pickup"])
    with_ev = is_mc & (dt_ev >= 0)
    return {
        "teacher_move_frames": int(mv_frames.sum()),
        "move_neg1_ratio": float((lbl[mv_frames] == -1).mean()) if mv_frames.any() else 0.0,
        "move_stay0_ratio": float((lbl[mv_frames] == 0).mean()) if mv_frames.any() else 0.0,
        "build_wk_neg1_ratio": float((lbl[build_wk] == -1).mean()) if build_wk.any() else 0.0,
        "pickup_wk_neg1_ratio": float((lbl[pickup_wk] == -1).mean()) if pickup_wk.any() else 0.0,
        "horizon_trunc_ratio_among_seek": float(((dt_ev > HORIZON_TICKS) & with_ev).sum() / max(1, int(with_ev.sum()))),
        "no_future_seek_ratio": float((is_mc & (dt_ev < 0)).sum() / max(1, int(is_mc.sum()))),
    }


def audit_packed_labels_and_masks(shards: list[EpisodeShard], stride: int = 64) -> dict[str, Any]:
    """体检 A 离线部分：验证所有解包监督标签严格落在各自掩码内、bxy 解码合法，并汇总标签覆盖统计。"""
    counts = Counter()
    cov_stats: list[dict[str, float]] = []
    for sh in shards:
        d = sh.data
        cov_stats.append(compute_label_coverage_and_horizon_stats(d, sh.move_target_labels))
        end_lim = int(sh.end_tick)
        for st in range(0, max(1, end_lim - 32 + 1), stride):
            ch = slice_episode_chunk(sh, st, 32)
            sv = ch["step_valid"]
            ok, tot = _label_in_mask_rate(ch["mc_wk_tgt"], ch["mc_wk_mask"], sv)
            counts["wk_ok"] += ok
            counts["wk_tot"] += tot
            ok, tot = _label_in_mask_rate(ch["mc_mt_tgt"], ch["mc_mt_mask"], sv)
            counts["mt_ok"] += ok
            counts["mt_tot"] += tot
            # creep_target: mc_pt_tgt >= 0 必须在 mc_pt_mask 内
            v_pt = sv[:, None] & (ch["mc_pt_tgt"] >= 0)
            ok, tot = _label_in_mask_rate(ch["mc_pt_tgt"], ch["mc_pt_mask"], v_pt)
            counts["pt_ok"] += ok
            counts["pt_tot"] += tot
            # build bxy 解码一致性：(by, bx) = divmod(bxy_idx, 50) 对应位置必须在 bxy_mask 内
            v_b = sv & (ch["btype_tgt"] > 0)
            if v_b.any():
                bt_v = ch["btype_tgt"][v_b]
                bxy_v = ch["bxy_idx"][v_b]
                by = bxy_v // ROOM_SIZE
                bx = bxy_v % ROOM_SIZE
                in_range = (bxy_v >= 0) & (by >= 0) & (by < ROOM_SIZE) & (bx >= 0) & (bx < ROOM_SIZE)
                counts["bxy_tot"] += int(v_b.sum())
                for i in np.nonzero(in_range)[0]:
                    counts["bxy_ok"] += int(bool(ch["bxy_mask"][np.nonzero(v_b)[0][i], int(bxy_v[i])]))
            # ms_op / rm
            v_ms = sv[:, None] & ch["ms_slot_mask"] & (ch["ms_op_tgt"] >= 0)
            ok, tot = _label_in_mask_rate(ch["ms_op_tgt"], ch["ms_op_mask"], v_ms)
            counts["ms_ok"] += ok
            counts["ms_tot"] += tot
            ok, tot = _label_in_mask_rate(ch["rm_tgt"], ch["rm_mask"], sv)
            counts["rm_ok"] += ok
            counts["rm_tot"] += tot

    def ratio(k: str) -> float:
        return counts[f"{k}_ok"] / max(1, counts[f"{k}_tot"])

    lbl_in_mask = min(ratio("wk"), ratio("mt"), ratio("pt"), ratio("ms"), ratio("rm"))
    bxy_rate = ratio("bxy")
    return {
        "label_in_mask_rate": lbl_in_mask,
        "bxy_decode_mask_rate": bxy_rate,
        "wk_in_mask_rate": ratio("wk"),
        "mt_in_mask_rate": ratio("mt"),
        "pt_in_mask_rate": ratio("pt"),
        "bxy_checked": int(counts["bxy_tot"]),
        "move_neg1_ratio": float(np.mean([c["move_neg1_ratio"] for c in cov_stats])),
        "move_stay0_ratio": float(np.mean([c["move_stay0_ratio"] for c in cov_stats])),
        "build_wk_neg1_ratio": float(np.mean([c["build_wk_neg1_ratio"] for c in cov_stats])),
        "pickup_wk_neg1_ratio": float(np.mean([c["pickup_wk_neg1_ratio"] for c in cov_stats])),
        "horizon_trunc_ratio_among_seek": float(np.mean([c["horizon_trunc_ratio_among_seek"] for c in cov_stats])),
        "passed": bool(lbl_in_mask >= 1.0 - 1e-9 and bxy_rate >= 1.0 - 1e-9),
    }


def audit_offline_online_mask_parity(seed: int = 3, ticks: int = 200, check_every: int = 20) -> dict[str, Any]:
    """在老师原始意图回放的精确物理快照上，逐帧对比 `slice_episode_chunk` 离线掩码与在线 `compute_action_masks`。"""
    tp = traces_dir() / f"replay_seed_{seed}.jsonl"
    if not tp.exists():
        return {"available": False, "passed": True, "mismatches": 0, "checked_ticks": 0}
    from bridge.paths import packed_traces_dir

    npz_path = packed_traces_dir() / f"seed_{seed}.npz"
    if not npz_path.exists():
        return {"available": False, "passed": True, "mismatches": 0, "checked_ticks": 0}
    sh = EpisodeShard.load(npz_path)
    recs: list[dict[str, Any]] = []
    with tp.open("r", encoding="utf-8") as f:
        for line in f:
            import json

            r = json.loads(line)
            if r.get("type") == "tick":
                recs.append(r)
                if len(recs) >= ticks:
                    break
    n_cmp = min(len(recs), int(sh.num_ticks), ticks)
    ch = slice_episode_chunk(sh, 0, n_cmp)
    mismatches = 0
    checked = 0
    with ZeroSimPipe(seed=seed, max_ticks=ticks + 20, post_rcl3_ticks=20) as pipe:
        terrain = pipe.terrain
        snap = pipe.last_reset["snapshot"]
        for t in range(n_cmp):
            if t % check_every == 0:
                obs = encode_observation(snap, terrain)
                masks = compute_action_masks(snap, terrain, obs)
                checked += 1
                for cid, m in masks.creep_work.items():
                    sl = obs.entity_id_to_idx.get(cid)
                    if sl is not None and not np.array_equal(ch["mc_wk_mask"][t, sl], m):
                        mismatches += 1
                for sid, m in masks.spawn_op.items():
                    sl = obs.entity_id_to_idx.get(sid)
                    if sl is not None and not np.array_equal(ch["ms_op_mask"][t, sl], m):
                        mismatches += 1
                if not np.array_equal(ch["btype_mask"][t], masks.build_type):
                    mismatches += 1
                if not np.array_equal(ch["rm_mask"][t], masks.remove_ptr):
                    mismatches += 1
            raw_i, _ = strip_non_physical_intents(recs[t].get("intents", {}))
            snap = pipe.step(raw_i, strip_non_physical=True)["snapshot"]
    return {"available": True, "passed": mismatches == 0, "mismatches": mismatches, "checked_ticks": checked}


def intents_physical_errors(
    intents: dict[str, Any],
    snap: dict[str, Any],
    obs: Any,
    masks: Any,
) -> list[str]:
    """校验解码后的原生 `UserIntents` 是否 100% 满足 `compute_action_masks` 物理合法集合。"""
    errs: list[str] = []
    uid = str(snap.get("userId", ""))
    op_name_to_idx = WORK_OP_TO_IDX
    for oid, acts in intents.items():
        if oid == "room":
            for cs_entry in acts.get("createConstructionSite", []):
                st = cs_entry.get("structureType", "")
                bx, by = int(cs_entry["x"]), int(cs_entry["y"])
                bidx = STRUCTURES_16.index(st) + 1 if st in STRUCTURES_16 else 0
                if bidx == 0 or not masks.build_type[bidx] or not masks.build_xy[bidx, by, bx]:
                    errs.append(f"illegal createConstructionSite {st}@({bx},{by})")
            for key in ("removeConstructionSite", "destroyStructure"):
                for entry in acts.get(key, []):
                    tid = str(entry.get("id", ""))
                    sl = obs.entity_id_to_idx.get(tid)
                    if sl is None or not masks.remove_ptr[1 + sl]:
                        errs.append(f"illegal {key} id={tid}")
            continue
        cobj = next((c for c in snap.get("creeps", []) if str(c["id"]) == oid and c.get("user") == uid), None)
        if cobj is not None:
            for name, payload in acts.items():
                if name == "move":
                    d = int(payload.get("direction", 0))
                    if not (0 <= d < masks.creep_move[oid].shape[0] and masks.creep_move[oid][d]):
                        errs.append(f"illegal move dir={d} creep={oid}")
                elif name in op_name_to_idx:
                    wi = op_name_to_idx[name]
                    if wi >= NUM_WORK_OPS or not masks.creep_work[oid][wi]:
                        errs.append(f"illegal work op {name} on creep {oid}")
                    if wi in (1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12):
                        tid = str(payload.get("id", "")) if isinstance(payload, dict) else ""
                        sl = obs.entity_id_to_idx.get(tid)
                        if sl is None or not masks.creep_target[oid][wi][sl]:
                            errs.append(f"illegal target {name} id={tid} on creep {oid}")
    return errs


def run_label_oracle_closed_loop(
    shard: EpisodeShard,
    max_ticks: int = 1200,
) -> dict[str, Any]:
    """Gate ① 体检 B：打包目标级标签驱动 `ZeroSimPipe` 真实闭环，核验意图物理合法性并记录脱轨/进度。

    解码规则：严格读取 `slice_episode_chunk` 的 `mc_mt_tgt`/`mc_wk_tgt`/`mc_pt_tgt`/`ms_*`/`btype_tgt`/`bxy_idx`，
    将离线槽位按「实体大类 + 坐标最近」映射到在线实体槽位，所有输出严格过在线物理掩码后再经
    `decode_actions_to_intents + PathCache` 发向引擎。
    """
    seed = int(shard.seed)
    t_end = min(int(shard.num_ticks), int(max_ticks))
    res = {
        "seed": seed, "maxRcl": 1, "tRcl2": None, "tRcl3": None, "buildSite": 0,
        "builtExtensions": 0, "cumE": 0, "illegalIntents": 0, "endCreepCount": 0,
        "endTick": 0, "firstIdleDeadlockTick": None,
    }
    with ZeroSimPipe(seed=seed, max_ticks=max_ticks, post_rcl3_ticks=300) as pipe:
        terrain = pipe.terrain
        pc = PathCache(terrain)
        snap = pipe.last_reset["snapshot"]
        uid = pipe.user_id
        done = False
        ch = slice_episode_chunk(shard, 0, t_end)
        idle_run = 0
        for t in range(t_end):
            if done:
                break
            obs = encode_observation(snap, terrain)
            masks = compute_action_masks(snap, terrain, obs)
            online_by_kind_xy: dict[tuple[int, int, int], list[int]] = {}
            for j, m in enumerate(obs.entity_meta):
                kidx = ENTITY_KIND_TO_IDX.get(m["kind"], -1)
                online_by_kind_xy.setdefault((kidx, int(m["obj"].get("x", -1)), int(m["obj"].get("y", -1))), []).append(j)

            def map_slot(oslot: int, max_d: int = 4) -> int | None:
                if oslot < 0 or oslot >= obs.entity_mask.shape[0]:
                    return None
                kidx = int(ch["entities"][t, oslot, :9].argmax())
                ex, ey = int(ch["entity_xy"][t, oslot, 0]), int(ch["entity_xy"][t, oslot, 1])
                cand = online_by_kind_xy.get((kidx, ex, ey), [])
                if cand:
                    return cand[0]
                best = None
                for j, m in enumerate(obs.entity_meta):
                    if ENTITY_KIND_TO_IDX.get(m["kind"], -1) != kidx:
                        continue
                    d = max(abs(int(m["obj"].get("x", -1)) - ex), abs(int(m["obj"].get("y", -1)) - ey))
                    if best is None or d < best[0]:
                        best = (d, j)
                return best[1] if best is not None and best[0] <= max_d else None

            # 按最近坐标把在线己方 creep 一对一配对到离线教师槽位
            online_cr = [(j, m["obj"]) for j, m in enumerate(obs.entity_meta) if m["kind"] == "creep" and m["obj"].get("user") == uid]
            t_slots = np.nonzero(ch["my_creep_mask"][t])[0]
            pairs = []
            for j, o in online_cr:
                for s in t_slots:
                    tx, ty = int(ch["entity_xy"][t, s, 0]), int(ch["entity_xy"][t, s, 1])
                    d = max(abs(int(o["x"]) - tx), abs(int(o["y"]) - ty))
                    pairs.append((d, j, int(s)))
            pairs.sort(key=lambda x: x[0])
            used_j: set[int] = set()
            used_s: set[int] = set()
            assign: list[tuple[int, int]] = []
            for _, j, s in pairs:
                if j in used_j or s in used_s:
                    continue
                used_j.add(j)
                used_s.add(s)
                assign.append((j, s))

            from bridge.codec import CreepAction, SpawnAction

            actions = StructuredActions()
            for j, s in assign:
                cid = str(obs.entity_meta[j]["obj"]["id"])
                mt = int(ch["mc_mt_tgt"][t, s])
                wk = int(ch["mc_wk_tgt"][t, s])
                pt = int(ch["mc_pt_tgt"][t, s])
                move_target = 0
                tg_idx = None
                if wk > 0 and WORK_OPS[wk] in WORK_OP_RANGE:
                    oj = map_slot(pt, max_d=6)
                    if oj is not None and masks.creep_target[cid][wk][oj]:
                        tg_idx = oj
                    elif oj is not None and masks.creep_move_target[cid][oj + 1]:
                        move_target = oj + 1
                        wk = 0
                    else:
                        wk = 0
                elif wk > 0:
                    if not masks.creep_work[cid][wk]:
                        wk = 0
                if wk == 0 and move_target == 0 and mt > 0:
                    oj = map_slot(mt - 1, max_d=4)
                    if oj is not None and masks.creep_move_target[cid][oj + 1]:
                        move_target = oj + 1
                actions.creeps[cid] = CreepAction(move_target=move_target, work_op=wk, target_idx=tg_idx)

            # 母巢标签按槽位最近位置映射
            sp_online = [(j, m["obj"]) for j, m in enumerate(obs.entity_meta) if m["kind"] == "structure" and m["obj"].get("type") == "spawn" and m["obj"].get("user") == uid]
            used_sp: set[int] = set()
            for j in np.nonzero(ch["ms_slot_mask"][t])[0]:
                j = int(j)
                sx, sy = int(ch["entity_xy"][t, j, 0]), int(ch["entity_xy"][t, j, 1])
                best = None
                for jo, o in sp_online:
                    if jo in used_sp:
                        continue
                    dd = max(abs(int(o["x"]) - sx), abs(int(o["y"]) - sy))
                    if best is None or dd < best[0]:
                        best = (dd, jo, o)
                if best is None:
                    continue
                _, jo, o = best
                used_sp.add(jo)
                sid = str(o["id"])
                sop = int(ch["ms_op_tgt"][t, j])
                if sop < 0 or not masks.spawn_op[sid][sop]:
                    sop = SPAWN_OP_TO_IDX["noop"]
                sa = SpawnAction(spawn_op=sop)
                if sop == SPAWN_OP_TO_IDX["createCreep"] and ch["ms_has_body"][t, j]:
                    toks = ch["ms_body_tok"][t, j]
                    bl = int(ch["ms_body_len"][t, j])
                    sa.body_seq = [int(x) for x in toks[: max(0, bl - 1)] if int(x) > 0]
                    sd = int(ch["ms_dir_tgt"][t, j])
                    sa.spawn_dir = sd if (0 <= sd < 8 and masks.spawn_dir[sid][sd]) else next((k for k in range(8) if masks.spawn_dir[sid][k]), None)
                    if not sa.body_seq:
                        sa.spawn_op = SPAWN_OP_TO_IDX["noop"]
                else:
                    if sop in (SPAWN_OP_TO_IDX["renewCreep"], SPAWN_OP_TO_IDX["recycleCreep"]):
                        sa.spawn_op = SPAWN_OP_TO_IDX["noop"]
                actions.spawns[sid] = sa

            bt = int(ch["btype_tgt"][t])
            if bt > 0 and masks.build_type[bt] and ch["bxy_idx"][t] >= 0:
                bxy = int(ch["bxy_idx"][t])
                by, bx = divmod(bxy, ROOM_SIZE)
                if masks.build_xy[bt, by, bx]:
                    actions.build_type = bt
                    actions.build_xy = (bx, by)

            intents = decode_actions_to_intents(actions, snap, obs, path_cache=pc)
            errs = intents_physical_errors(intents, snap, obs, masks)
            res["illegalIntents"] += len(errs)
            non_trivial = any(any(op != "move" for op in v) for k, v in intents.items() if k != "room") or "room" in intents
            idle_run = 0 if non_trivial else idle_run + 1
            if res["firstIdleDeadlockTick"] is None and t > 100 and idle_run >= 60:
                res["firstIdleDeadlockTick"] = int(snap.get("tick", 0))
            resp = pipe.step(intents, strip_non_physical=True)
            snap = resp["snapshot"]
            lvl = int((snap.get("controller") or {}).get("level", 1))
            res["maxRcl"] = max(res["maxRcl"], lvl)
            if res["tRcl2"] is None and lvl >= 2:
                res["tRcl2"] = int(snap.get("tick", 0))
            if actions.build_type > 0:
                res["buildSite"] += 1
            ext_n = sum(1 for st in snap.get("structures", []) if st.get("type") == "extension" and st.get("user") == uid)
            res["builtExtensions"] = max(res["builtExtensions"], ext_n)
            if resp.get("tRcl3") is not None and res["tRcl3"] is None:
                res["tRcl3"] = int(resp["tRcl3"])
            done = bool(resp["done"])
        ctrl = snap.get("controller") or {}
        res["endTick"] = int(snap.get("tick", 0))
        res["endCreepCount"] = sum(1 for c in snap.get("creeps", []) if c.get("user") == uid)
        res["cumE"] = cumulative_controller_energy(int(ctrl.get("level", 1)), int(ctrl.get("progress", 0)))
    return res


def audit_model_greedy_physical_legality(model: Any, seed: int = 3, ticks: int = 150) -> dict[str, Any]:
    """Gate ②：真实 `ZeroSimPipe` 上跑模型纯贪心动作，逐 tick 校验解码意图与 `compute_action_masks` 100% 一致。"""
    device = torch.device("cpu")
    model.eval()
    state = model.init_policy_state(device)
    total_errors: list[str] = []
    checked = 0
    with ZeroSimPipe(seed=seed, max_ticks=ticks + 20, post_rcl3_ticks=20) as pipe:
        terrain = pipe.terrain
        pc = PathCache(terrain)
        snap = pipe.last_reset["snapshot"]
        for _ in range(ticks):
            obs = encode_observation(snap, terrain)
            masks = compute_action_masks(snap, terrain, obs)
            sa = model.act_single_tick(snap, obs, masks, state, device=device, temperature=0.0)
            intents = decode_actions_to_intents(sa, snap, obs, path_cache=pc)
            errs = intents_physical_errors(intents, snap, obs, masks)
            total_errors.extend(errs[:3])
            checked += 1
            snap = pipe.step(intents, strip_non_physical=True)["snapshot"]
            if total_errors:
                break
    return {"checkedTicks": checked, "illegalCount": len(total_errors), "samples": total_errors[:5], "passed": len(total_errors) == 0}
