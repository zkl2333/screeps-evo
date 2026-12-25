//! Zero-role 4 concurrent hand slots aligned strictly to `krebs` `CREEP_ACTIONS` execution order:
//! `#1 drop` -> `#2 transfer` -> `#3 withdraw` -> `#4 pickup` -> `#9 harvest` -> `#11 repair`
//! -> `#12 build` -> `#18 upgradeController` -> `#19 reserveController`.

use crate::genome::{clamp01, GenomeV4, V4_MLP_IN};
use crate::intents::IntentBuilder;
use crate::sense::{cheb, world_cheb, ObjInfo};
use crate::supply::FieldContext;
use crate::world::SimWorld;
use engine::world::RoomIdx;
use std::collections::BTreeMap;

pub struct HandTickCtx<'a> {
    pub est_carry: Vec<f64>,
    pub rem_need: Vec<f64>,
    pub rem_struct_e: Vec<f64>,
    pub rem_drop: Vec<f64>,
    pub rem_tomb: Vec<f64>,
    pub rem_ruin: Vec<f64>,
    pub rem_site: Vec<f64>,
    pub creep_transfers: Vec<(u16, u16)>,
    pub withdrew_struct_map: &'a mut BTreeMap<String, String>,
}

impl<'a> HandTickCtx<'a> {
    pub fn new(
        structs: &[ObjInfo],
        drops: &[ObjInfo],
        tombs: &[ObjInfo],
        ruins: &[ObjInfo],
        sites: &[ObjInfo],
        living: &[ObjInfo],
        withdrew_struct_map: &'a mut BTreeMap<String, String>,
    ) -> Self {
        Self {
            est_carry: living.iter().map(|c| c.energy).collect(),
            rem_need: structs.iter().map(ObjInfo::energy_free).collect(),
            rem_struct_e: structs.iter().map(|s| s.energy).collect(),
            rem_drop: drops.iter().map(|d| d.energy).collect(),
            rem_tomb: tombs.iter().map(|t| t.energy).collect(),
            rem_ruin: ruins.iter().map(|r| r.energy).collect(),
            rem_site: sites.iter().map(|si| (si.progress_total - si.progress).max(0.0)).collect(),
            creep_transfers: Vec::new(),
            withdrew_struct_map,
        }
    }
}

#[derive(Default)]
pub struct HandCounters {
    pub harvested_energy: f64,
    pub remote_harvested_energy: f64,
    pub delivered_spawn_energy: f64,
    pub reserve_actions: u64,
    pub drop_actions: u64,
    pub foot_evals: u64,
    pub foot_candidates_built: u64,
}

#[allow(clippy::too_many_arguments)]
pub fn run_creep_hand_slots(
    sim: &SimWorld,
    creep_idx: usize,
    genome: &GenomeV4,
    home_room: RoomIdx,
    sources: &[ObjInfo],
    drops: &[ObjInfo],
    tombs: &[ObjInfo],
    ruins: &[ObjInfo],
    structs: &[ObjInfo],
    sites: &[ObjInfo],
    ctrl: Option<&ObjInfo>,
    remote_ctrls: &BTreeMap<RoomIdx, &ObjInfo>,
    living: &[ObjInfo],
    ctx: &mut HandTickCtx<'_>,
    field_ctx: &FieldContext<'_>,
    ib: &mut IntentBuilder,
    counters: &mut HandCounters,
) -> (bool, u32) {
    let c = &living[creep_idx];
    let work_n = clamp01(c.work as f64 / 6.0);
    let carry_n = clamp01(c.carry as f64 / 10.0);
    let imm = if c.is_immobile() { 1.0 } else { 0.0 };
    let mut cur_e = ctx.est_carry[creep_idx];
    if c.energy <= 0.0 || cur_e <= 0.0 {
        ctx.withdrew_struct_map.remove(&c.id);
    }

    let pick_best_work = |avail_e: f64, rem_site: &[f64]| -> Option<(u8, usize)> {
        if c.work == 0 { return None; }
        let cur_r = if c.cap > 0.0 { avail_e / c.cap } else { 0.0 };
        let mut best: Option<(u8, f64, usize)> = None;
        for (si, s) in sources.iter().enumerate() {
            if s.energy > 0.0 && s.room == c.room && cheb(c.x, c.y, s.x, s.y) <= 1 {
                let sc = genome.score_work_option(0, &[1.0, 1.0 - cur_r, clamp01(s.energy / 3000.0), imm]);
                if best.is_none_or(|(_, bs, _)| sc > bs) { best = Some((0, sc, si)); }
            }
        }
        if avail_e > 0.0 {
            for (si, st) in sites.iter().enumerate() {
                if rem_site[si] > 0.0 && st.room == c.room && cheb(c.x, c.y, st.x, st.y) <= 3 {
                    let sc = genome.score_work_option(1, &[1.0, cur_r, 0.2 + 0.8 * clamp01(st.progress / st.progress_total.max(1.0)), imm]);
                    if best.is_none_or(|(_, bs, _)| sc > bs) { best = Some((1, sc, si)); }
                }
            }
            for (si, su) in structs.iter().enumerate() {
                if su.hits_max > 0.0 && su.hits < su.hits_max * 0.8 && su.room == c.room && cheb(c.x, c.y, su.x, su.y) <= 3 {
                    let sc = genome.score_work_option(2, &[1.0, cur_r, clamp01(1.0 - su.hits / su.hits_max), imm]);
                    if best.is_none_or(|(_, bs, _)| sc > bs) { best = Some((2, sc, si)); }
                }
            }
            if let Some(ct) = ctrl {
                if ct.room == c.room && cheb(c.x, c.y, ct.x, ct.y) <= 3 {
                    let sc = genome.score_work_option(3, &[1.0, cur_r, if ct.downgrade_ticks < 3000.0 { 1.0 } else { 0.0 }, imm]);
                    if best.is_none_or(|(_, bs, _)| sc > bs) { best = Some((3, sc, 0)); }
                }
            }
        }
        best.map(|(k, _, idx)| (k, idx))
    };

    // Stage 0: reserve energy required by #11..#18 work intents so #2 transfer never cannibalizes work.
    let work_reserve = match pick_best_work(cur_e, &ctx.rem_site) {
        Some((1, si)) => cur_e.min(c.work as f64 * 5.0).min(ctx.rem_site[si]),
        Some((2, si)) => {
            let need = ((structs[si].hits_max - structs[si].hits).max(0.0) / 100.0).ceil();
            cur_e.min(c.work as f64).min(need)
        }
        Some((3, _)) => cur_e.min(c.work as f64),
        _ => 0.0,
    };

    // Stage 1: #1 drop / #2 transfer using only real energy currently held (never future withdraw/pickup).
    let xfer_avail = (cur_e - work_reserve).max(0.0);
    let (mut did_xfer, mut did_drop, mut xfer_struct_idx) = (false, false, None);
    if xfer_avail > 0.0 {
        let g_ratio = if c.cap > 0.0 { cur_e / c.cap } else { 0.0 };
        let mut best: Option<(u8, f64, usize, f64, bool)> = None;
        for (si, s) in structs.iter().enumerate() {
            if s.room != c.room || cheb(c.x, c.y, s.x, s.y) > 1 { continue; }
            if ctx.withdrew_struct_map.get(&c.id).is_some_and(|wid| wid == &s.id) { continue; }
            if !matches!(s.struct_type.as_str(), "spawn" | "extension" | "container" | "storage") { continue; }
            let free = ctx.rem_need[si];
            if free <= 0.0 { continue; }
            let f = field_ctx.sample(s.room, s.x, s.y, Some(&c.id));
            let is_se = matches!(s.struct_type.as_str(), "spawn" | "extension");
            let is_cb = matches!(s.struct_type.as_str(), "container" | "storage")
                && ctrl.is_some_and(|ct| ct.room == s.room && cheb(s.x, s.y, ct.x, ct.y) <= 3);
            let dc = ctrl.map_or(1.0, |ct| clamp01(world_cheb(sim, s.room, s.x, s.y, ct.room, ct.x, ct.y) as f64 / 25.0));
            let leg: [f64; 8] = [
                if is_se { 1.0 } else { 0.0 }, if is_cb { 1.0 } else { 0.0 },
                if s.struct_type == "container" && f[0] <= 1.0 / 25.0 + 1e-9 { 1.0 } else { 0.0 },
                0.0, clamp01(free / s.cap.max(1.0)), if is_se { 1.0 } else { 0.0 }, 0.0, dc,
            ];
            let sc = genome.score_transfer_residual(&leg, &[work_n, carry_n, g_ratio, 0.0, 1.0, clamp01(free / 500.0), f[0], f[1], f[2], f[3]]);
            if best.is_none_or(|(_, bs, _, _, _)| sc > bs) { best = Some((0, sc, si, free, is_se)); }
        }
        let ci_u16 = creep_idx as u16;
        for (oi, o) in living.iter().enumerate() {
            if oi == creep_idx || o.room != c.room || cheb(c.x, c.y, o.x, o.y) > 1 || o.work == 0 || o.carry == 0 { continue; }
            if ctx.creep_transfers.contains(&(oi as u16, ci_u16)) { continue; }
            let in_wz = o.is_immobile()
                || sources.iter().any(|s| s.room == o.room && cheb(o.x, o.y, s.x, s.y) <= 1)
                || sites.iter().any(|s| s.room == o.room && cheb(o.x, o.y, s.x, s.y) <= 3)
                || ctrl.is_some_and(|ct| ct.room == o.room && cheb(o.x, o.y, ct.x, ct.y) <= 3);
            let o_est = ctx.est_carry[oi];
            let o_free = (o.cap - o_est).max(0.0);
            if o_free <= 0.0 || (o.cap > 0.0 && o_est / o.cap >= g_ratio) { continue; }
            let f = field_ctx.sample(o.room, o.x, o.y, Some(&c.id));
            let dc = ctrl.map_or(1.0, |ct| clamp01(world_cheb(sim, o.room, o.x, o.y, ct.room, ct.x, ct.y) as f64 / 25.0));
            let leg: [f64; 8] = [
                0.0, 0.0, 0.0, 1.0, clamp01(o_free / o.cap.max(1.0)),
                if o.is_immobile() { 1.0 } else { 0.0 }, if o.is_immobile() { 1.0 } else { 0.0 }, dc,
            ];
            let mut sc = genome.score_transfer_residual(&leg, &[work_n, carry_n, g_ratio, 1.0, 0.0, clamp01(o_free / 500.0), f[0], f[1], f[2], f[3]]);
            if !in_wz {
                sc += genome.scalars.free_transfer_bias;
                if sc <= 0.0 { continue; }
            }
            if best.is_none_or(|(_, bs, _, _, _)| sc > bs) { best = Some((1, sc, oi, o_free, false)); }
        }
        {
            let f = field_ctx.sample(c.room, c.x, c.y, Some(&c.id));
            let ds = genome.score_drop_action(&[work_n, carry_n, g_ratio, imm, f[0], f[1], f[2], f[3], f[4], if c.room == home_room { 1.0 } else { 0.0 }]);
            if ds > 0.0 && best.is_none_or(|(_, bs, _, _, _)| ds > bs) { best = Some((2, ds, 0, cur_e, false)); }
        }
        if let Some((kind, _, tidx, free, is_se)) = best {
            if kind == 2 {
                ib.drop_energy(c.room, &c.id, cur_e);
                cur_e = 0.0;
                did_drop = true;
                did_xfer = true;
                counters.drop_actions += 1;
                ctx.withdrew_struct_map.remove(&c.id);
            } else {
                let amt = xfer_avail.min(free);
                if amt > 0.0 {
                    if kind == 1 {
                        let tgt = &living[tidx];
                        ib.transfer_energy(c.room, &c.id, &tgt.id, amt);
                        cur_e = (cur_e - amt).max(0.0);
                        ctx.creep_transfers.push((ci_u16, tidx as u16));
                        ctx.est_carry[tidx] = (ctx.est_carry[tidx] + amt).min(living[tidx].cap);
                    } else {
                        let tgt = &structs[tidx];
                        ib.transfer_energy(c.room, &c.id, &tgt.id, amt);
                        cur_e = (cur_e - amt).max(0.0);
                        ctx.rem_need[tidx] = (ctx.rem_need[tidx] - amt).max(0.0);
                        xfer_struct_idx = Some(tidx);
                        if is_se { counters.delivered_spawn_energy += amt; }
                    }
                    if cur_e <= 0.0 { ctx.withdrew_struct_map.remove(&c.id); }
                    did_xfer = true;
                }
            }
        }
    }

    // Stage 2: #3 withdraw / #4 pickup using updated free capacity after Stage 1 transfer.
    let adj_src = if c.work > 0 {
        sources.iter().find(|s| s.energy > 0.0 && s.room == c.room && cheb(c.x, c.y, s.x, s.y) <= 1)
    } else {
        None
    };
    let mut did_take = false;
    let carry_free = (c.cap - cur_e).max(0.0);
    if !did_drop && carry_free > 0.0 {
        let free_r = if c.cap > 0.0 { carry_free / c.cap } else { 0.0 };
        let mut best: Option<(u8, f64, usize, f64)> = None;
        for (di, d) in drops.iter().enumerate() {
            let avail = ctx.rem_drop[di];
            if avail > 0.0 && d.room == c.room && cheb(c.x, c.y, d.x, d.y) <= 1 {
                let f = field_ctx.sample(d.room, d.x, d.y, Some(&c.id));
                let inp: [f64; V4_MLP_IN] = [work_n, carry_n, free_r, 1.0, 0.0, clamp01(avail / 500.0), f[0], f[1], f[2], f[3]];
                let sc = genome.score_take_residual(&[1.0, 0.0, clamp01(avail / 200.0), 0.0, 0.0, free_r], &inp);
                if best.is_none_or(|(_, bs, _, _)| sc > bs) { best = Some((0, sc, di, avail)); }
            }
        }
        for (ti, t) in tombs.iter().enumerate() {
            let avail = ctx.rem_tomb[ti];
            if avail > 0.0 && t.room == c.room && cheb(c.x, c.y, t.x, t.y) <= 1 {
                let f = field_ctx.sample(t.room, t.x, t.y, Some(&c.id));
                let inp: [f64; V4_MLP_IN] = [work_n, carry_n, free_r, 0.0, 0.0, clamp01(avail / 500.0), f[0], f[1], f[2], f[3]];
                let sc = genome.score_take_residual(&[1.0, 0.0, clamp01(avail / 200.0), 0.0, 0.0, free_r], &inp);
                if best.is_none_or(|(_, bs, _, _)| sc > bs) { best = Some((1, sc, ti, avail)); }
            }
        }
        for (ri, r) in ruins.iter().enumerate() {
            let avail = ctx.rem_ruin[ri];
            if avail > 0.0 && r.room == c.room && cheb(c.x, c.y, r.x, r.y) <= 1 {
                let f = field_ctx.sample(r.room, r.x, r.y, Some(&c.id));
                let inp: [f64; V4_MLP_IN] = [work_n, carry_n, free_r, 0.0, 0.0, clamp01(avail / 500.0), f[0], f[1], f[2], f[3]];
                let sc = genome.score_take_residual(&[0.0, 1.0, clamp01(avail / 200.0), 0.0, 0.0, free_r], &inp);
                if best.is_none_or(|(_, bs, _, _)| sc > bs) { best = Some((2, sc, ri, avail)); }
            }
        }
        for (si, s) in structs.iter().enumerate() {
            if xfer_struct_idx == Some(si) { continue; }
            if (s.struct_type != "container" && s.struct_type != "storage") || s.room != c.room || cheb(c.x, c.y, s.x, s.y) > 1 { continue; }
            let avail = ctx.rem_struct_e[si];
            let f = field_ctx.sample(s.room, s.x, s.y, Some(&c.id));
            let adj_s = f[0] <= 1.0 / 25.0 + 1e-9;
            if (adj_s && adj_src.is_some() && s.struct_type == "container") || avail < 20.0 { continue; }
            let near_c = ctrl.is_some_and(|ct| ct.room == s.room && cheb(s.x, s.y, ct.x, ct.y) <= 3);
            let inp: [f64; V4_MLP_IN] = [work_n, carry_n, free_r, 0.0, 1.0, clamp01(avail / 500.0), f[0], f[1], f[2], f[3]];
            let sc = genome.score_take_residual(&[0.0, 0.0, clamp01(avail / 500.0), if adj_s { 1.0 } else { 0.0 }, if near_c { 1.0 } else { 0.0 }, free_r], &inp);
            if best.is_none_or(|(_, bs, _, _)| sc > bs) { best = Some((3, sc, si, avail)); }
        }
        if let Some((src_kind, sc, idx, avail)) = best {
            if sc >= genome.scalars.take_exec_gate {
                let got = carry_free.min(avail);
                match src_kind {
                    0 => {
                        ib.pickup(c.room, &c.id, &drops[idx].id);
                        ctx.rem_drop[idx] = (avail - got).max(0.0);
                        ctx.withdrew_struct_map.remove(&c.id);
                    }
                    1 => {
                        ib.withdraw_energy(c.room, &c.id, &tombs[idx].id, got);
                        ctx.rem_tomb[idx] = (avail - got).max(0.0);
                        ctx.withdrew_struct_map.remove(&c.id);
                    }
                    2 => {
                        ib.withdraw_energy(c.room, &c.id, &ruins[idx].id, got);
                        ctx.rem_ruin[idx] = (avail - got).max(0.0);
                        ctx.withdrew_struct_map.remove(&c.id);
                    }
                    _ => {
                        ib.withdraw_energy(c.room, &c.id, &structs[idx].id, got);
                        ctx.rem_struct_e[idx] = (avail - got).max(0.0);
                        ctx.withdrew_struct_map.insert(c.id.clone(), structs[idx].id.clone());
                    }
                }
                cur_e += got;
                did_take = true;
            }
        }
    }

    // Stage 3: #9 harvest / #11 repair / #12 build / #18 upgradeController using post-take energy.
    let mut did_work = false;
    if let Some((kind, idx)) = pick_best_work(cur_e, &ctx.rem_site) {
        match kind {
            0 => {
                let tgt = &sources[idx];
                ib.harvest(c.room, &c.id, &tgt.id);
                let mined = tgt.energy.min(c.work as f64 * 2.0);
                counters.harvested_energy += mined;
                if tgt.room != home_room { counters.remote_harvested_energy += mined; }
                cur_e = (cur_e + mined).min(c.cap);
                ctx.withdrew_struct_map.remove(&c.id);
            }
            1 => {
                let tgt = &sites[idx];
                ib.build(c.room, &c.id, &tgt.id, tgt.x, tgt.y);
                let spent = cur_e.min(c.work as f64 * 5.0).min(ctx.rem_site[idx]);
                cur_e = (cur_e - spent).max(0.0);
                ctx.rem_site[idx] = (ctx.rem_site[idx] - spent).max(0.0);
            }
            2 => {
                let tgt = &structs[idx];
                ib.repair(c.room, &c.id, &tgt.id);
                let need = ((tgt.hits_max - tgt.hits).max(0.0) / 100.0).ceil();
                let spent = cur_e.min(c.work as f64).min(need);
                cur_e = (cur_e - spent).max(0.0);
            }
            _ => {
                let tgt = ctrl.expect("ctrl present for upgrade");
                ib.upgrade_controller(c.room, &c.id, &tgt.id);
                cur_e = (cur_e - cur_e.min(c.work as f64)).max(0.0);
            }
        }
        if cur_e <= 0.0 { ctx.withdrew_struct_map.remove(&c.id); }
        did_work = true;
    }

    // Stage 4: #19 reserveController.
    let mut did_claim = false;
    if c.claim >= 1 && c.room != home_room {
        if let Some(rc) = remote_ctrls.get(&c.room) {
            if !rc.mine && cheb(c.x, c.y, rc.x, rc.y) <= 1 {
                ib.reserve_controller(c.room, &c.id, &rc.id);
                counters.reserve_actions += 1;
                did_claim = true;
            }
        }
    }

    ctx.est_carry[creep_idx] = cur_e;
    let hcnt = did_work as u32 + did_take as u32 + did_xfer as u32 + did_claim as u32;
    (hcnt >= 2, hcnt)
}
