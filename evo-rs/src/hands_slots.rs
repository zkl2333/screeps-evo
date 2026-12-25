//! Zero-role 4 concurrent hand slots (`work`, `take/drop`, `transfer`, `claim`).

use crate::genome::{clamp01, GenomeV4, V4_MLP_IN};
use crate::intents::IntentBuilder;
use crate::sense::{cheb, world_cheb, ObjInfo};
use crate::supply::FieldContext;
use crate::world::SimWorld;
use engine::world::RoomIdx;
use std::collections::{BTreeMap, BTreeSet};

pub struct HandSlotState {
    pub work: bool,
    pub take: bool,
    pub transfer: bool,
    pub claim: bool,
    pub est_carry: f64,
    pub withdrew_from: Option<String>,
    pub harvested_src: Option<String>,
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
    c: &ObjInfo,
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
    slots: &mut BTreeMap<String, HandSlotState>,
    remaining_need: &mut BTreeMap<String, f64>,
    creep_transfers: &mut BTreeSet<(String, String)>,
    field_ctx: &FieldContext<'_>,
    ib: &mut IntentBuilder,
    counters: &mut HandCounters,
) -> (bool, u32) {
    let work_n = clamp01(c.work as f64 / 6.0);
    let carry_n = clamp01(c.carry as f64 / 10.0);
    let imm = if c.is_immobile() { 1.0 } else { 0.0 };
    let est_carry0 = slots.get(&c.id).map_or(c.energy, |s| s.est_carry);
    let mut slot = slots.remove(&c.id).unwrap_or(HandSlotState {
        work: false, take: false, transfer: false, claim: false,
        est_carry: est_carry0, withdrew_from: None, harvested_src: None,
    });

    let try_work = |slot: &mut HandSlotState, ib: &mut IntentBuilder, counters: &mut HandCounters| -> bool {
        if slot.work || c.work == 0 { return false; }
        let cur_r = if c.cap > 0.0 { slot.est_carry / c.cap } else { 0.0 };
        let mut best: Option<(u8, f64, &ObjInfo)> = None;
        for s in sources {
            if s.energy > 0.0 && s.room == c.room && cheb(c.x, c.y, s.x, s.y) <= 1 {
                let sc = genome.score_work_option(0, &[1.0, 1.0 - cur_r, clamp01(s.energy / 3000.0), imm]);
                if best.is_none_or(|(_, bs, _)| sc > bs) { best = Some((0, sc, s)); }
            }
        }
        if slot.est_carry > 0.0 {
            for si in sites {
                if si.room == c.room && cheb(c.x, c.y, si.x, si.y) <= 3 {
                    let sc = genome.score_work_option(1, &[1.0, cur_r, 0.2 + 0.8 * clamp01(si.progress / si.progress_total.max(1.0)), imm]);
                    if best.is_none_or(|(_, bs, _)| sc > bs) { best = Some((1, sc, si)); }
                }
            }
            for su in structs {
                if su.hits_max > 0.0 && su.hits < su.hits_max * 0.8 && su.room == c.room && cheb(c.x, c.y, su.x, su.y) <= 3 {
                    let sc = genome.score_work_option(2, &[1.0, cur_r, clamp01(1.0 - su.hits / su.hits_max), imm]);
                    if best.is_none_or(|(_, bs, _)| sc > bs) { best = Some((2, sc, su)); }
                }
            }
            if let Some(ct) = ctrl {
                if ct.room == c.room && cheb(c.x, c.y, ct.x, ct.y) <= 3 {
                    let sc = genome.score_work_option(3, &[1.0, cur_r, if ct.downgrade_ticks < 3000.0 { 1.0 } else { 0.0 }, imm]);
                    if best.is_none_or(|(_, bs, _)| sc > bs) { best = Some((3, sc, ct)); }
                }
            }
        }
        let Some((kind, _, tgt)) = best else { return false };
        match kind {
            0 => {
                ib.harvest(c.room, &c.id, &tgt.id);
                slot.harvested_src = Some(tgt.id.clone());
                let mined = tgt.energy.min(c.work as f64 * 2.0);
                counters.harvested_energy += mined;
                if tgt.room != home_room { counters.remote_harvested_energy += mined; }
            }
            1 => ib.build(c.room, &c.id, &tgt.id, tgt.x, tgt.y),
            2 => ib.repair(c.room, &c.id, &tgt.id),
            _ => ib.upgrade_controller(c.room, &c.id, &tgt.id),
        }
        slot.work = true;
        true
    };

    let adj_src = if c.work > 0 { sources.iter().find(|s| s.energy > 0.0 && s.room == c.room && cheb(c.x, c.y, s.x, s.y) <= 1) } else { None };
    let mut did_work = if adj_src.is_some() && slot.est_carry == 0.0 { try_work(&mut slot, ib, counters) } else { false };

    let mut did_take = false;
    let carry_free = (c.cap - slot.est_carry).max(0.0);
    if !slot.take && carry_free > 0.0 {
        let free_r = if c.cap > 0.0 { carry_free / c.cap } else { 0.0 };
        let mut best: Option<(u8, f64, String, f64)> = None;
        let blocked_cont: BTreeSet<&str> = if slot.harvested_src.is_some() {
            let (ax, ay) = adj_src.map_or((c.x, c.y), |s| (s.x, s.y));
            structs.iter().filter(|s| s.struct_type == "container" && s.room == c.room && cheb(s.x, s.y, ax, ay) <= 1).map(|s| s.id.as_str()).collect()
        } else { BTreeSet::new() };
        let mut try_t = |kind: u8, oid: &str, avail: f64, leg: [f64; 6], is_drop: bool, is_struct: bool, f: [f64; 5]| {
            let inp: [f64; V4_MLP_IN] = [work_n, carry_n, free_r, if is_drop { 1.0 } else { 0.0 }, if is_struct { 1.0 } else { 0.0 }, clamp01(avail / 500.0), f[0], f[1], f[2], f[3]];
            let sc = genome.score_take_residual(&leg, &inp);
            if best.as_ref().is_none_or(|(_, bs, _, _)| sc > *bs) { best = Some((kind, sc, oid.to_string(), avail)); }
        };
        for d in drops { if d.energy > 0.0 && d.room == c.room && cheb(c.x, c.y, d.x, d.y) <= 1 { try_t(0, &d.id, d.energy, [1.0, 0.0, clamp01(d.energy / 200.0), 0.0, 0.0, free_r], true, false, field_ctx.sample(d.room, d.x, d.y, Some(&c.id))); } }
        for t in tombs { if t.energy > 0.0 && t.room == c.room && cheb(c.x, c.y, t.x, t.y) <= 1 { try_t(1, &t.id, t.energy, [1.0, 0.0, clamp01(t.energy / 200.0), 0.0, 0.0, free_r], false, false, field_ctx.sample(t.room, t.x, t.y, Some(&c.id))); } }
        for r in ruins { if r.energy > 0.0 && r.room == c.room && cheb(c.x, c.y, r.x, r.y) <= 1 { try_t(1, &r.id, r.energy, [0.0, 1.0, clamp01(r.energy / 200.0), 0.0, 0.0, free_r], false, false, field_ctx.sample(r.room, r.x, r.y, Some(&c.id))); } }
        for s in structs {
            if (s.struct_type != "container" && s.struct_type != "storage") || s.room != c.room || cheb(c.x, c.y, s.x, s.y) > 1 || blocked_cont.contains(s.id.as_str()) { continue; }
            let f = field_ctx.sample(s.room, s.x, s.y, Some(&c.id));
            let adj_s = f[0] <= 1.0 / 25.0 + 1e-9;
            if (adj_s && adj_src.is_some() && s.struct_type == "container") || s.energy < 20.0 { continue; }
            let near_c = ctrl.is_some_and(|ct| ct.room == s.room && cheb(s.x, s.y, ct.x, ct.y) <= 3);
            try_t(1, &s.id, s.energy, [0.0, 0.0, clamp01(s.energy / 500.0), if adj_s { 1.0 } else { 0.0 }, if near_c { 1.0 } else { 0.0 }, free_r], false, true, f);
        }
        if let Some((kind, sc, tid, avail)) = best {
            if sc >= genome.scalars.take_exec_gate {
                if kind == 0 { ib.pickup(c.room, &c.id, &tid); } else { ib.withdraw_energy(c.room, &c.id, &tid, carry_free.min(avail)); }
                slot.take = true; slot.withdrew_from = Some(tid); slot.est_carry += carry_free.min(avail); did_take = true;
            }
        }
    }
    if !did_work { did_work = try_work(&mut slot, ib, counters); }

    let mut did_xfer = false;
    if !slot.transfer && slot.est_carry > 0.0 {
        let g_ratio = if c.cap > 0.0 { slot.est_carry / c.cap } else { 0.0 };
        let mut best: Option<(u8, f64, String, f64, bool)> = None;
        for s in structs {
            if s.room != c.room || cheb(c.x, c.y, s.x, s.y) > 1 || slot.withdrew_from.as_deref() == Some(s.id.as_str()) { continue; }
            if !matches!(s.struct_type.as_str(), "spawn" | "extension" | "container" | "storage") { continue; }
            let free = *remaining_need.get(&s.id).unwrap_or(&s.energy_free());
            if free <= 0.0 { continue; }
            let f = field_ctx.sample(s.room, s.x, s.y, Some(&c.id));
            let is_se = matches!(s.struct_type.as_str(), "spawn" | "extension");
            let is_cb = matches!(s.struct_type.as_str(), "container" | "storage") && ctrl.is_some_and(|ct| ct.room == s.room && cheb(s.x, s.y, ct.x, ct.y) <= 3);
            let dc = ctrl.map_or(1.0, |ct| clamp01(world_cheb(sim, s.room, s.x, s.y, ct.room, ct.x, ct.y) as f64 / 25.0));
            let leg: [f64; 8] = [if is_se { 1.0 } else { 0.0 }, if is_cb { 1.0 } else { 0.0 }, if s.struct_type == "container" && f[0] <= 1.0 / 25.0 + 1e-9 { 1.0 } else { 0.0 }, 0.0, clamp01(free / s.cap.max(1.0)), if is_se { 1.0 } else { 0.0 }, 0.0, dc];
            let sc = genome.score_transfer_residual(&leg, &[work_n, carry_n, g_ratio, 0.0, 1.0, clamp01(free / 500.0), f[0], f[1], f[2], f[3]]);
            if best.as_ref().is_none_or(|(_, bs, _, _, _)| sc > *bs) { best = Some((0, sc, s.id.clone(), free, is_se)); }
        }
        let allow_free = genome.scalars.free_transfer_bias > -20.0;
        for o in living {
            if o.id == c.id || o.room != c.room || cheb(c.x, c.y, o.x, o.y) > 1 || creep_transfers.contains(&(o.id.clone(), c.id.clone())) || o.work == 0 || o.carry == 0 { continue; }
            let in_wz = o.is_immobile() || sources.iter().any(|s| s.room == o.room && cheb(o.x, o.y, s.x, s.y) <= 1) || sites.iter().any(|s| s.room == o.room && cheb(o.x, o.y, s.x, s.y) <= 3) || ctrl.is_some_and(|ct| ct.room == o.room && cheb(o.x, o.y, ct.x, ct.y) <= 3);
            if !in_wz && !allow_free { continue; }
            let o_est = slots.get(&o.id).map_or(o.energy, |s| s.est_carry);
            let o_free = (o.cap - o_est).max(0.0);
            if o_free <= 0.0 || (o.cap > 0.0 && o_est / o.cap >= g_ratio) { continue; }
            let f = field_ctx.sample(o.room, o.x, o.y, Some(&c.id));
            let dc = ctrl.map_or(1.0, |ct| clamp01(world_cheb(sim, o.room, o.x, o.y, ct.room, ct.x, ct.y) as f64 / 25.0));
            let leg: [f64; 8] = [0.0, 0.0, 0.0, 1.0, clamp01(o_free / o.cap.max(1.0)), if o.is_immobile() { 1.0 } else { 0.0 }, if o.is_immobile() { 1.0 } else { 0.0 }, dc];
            let mut sc = genome.score_transfer_residual(&leg, &[work_n, carry_n, g_ratio, 1.0, 0.0, clamp01(o_free / 500.0), f[0], f[1], f[2], f[3]]);
            if !in_wz { sc += genome.scalars.free_transfer_bias; }
            if best.as_ref().is_none_or(|(_, bs, _, _, _)| sc > *bs) { best = Some((1, sc, o.id.clone(), o_free, false)); }
        }
        if !did_take && slot.harvested_src.is_none() && genome.scalars.drop_action_bias > -20.0 {
            let f = field_ctx.sample(c.room, c.x, c.y, Some(&c.id));
            let ds = genome.score_drop_action(&[work_n, carry_n, g_ratio, imm, f[0], f[1], f[2], f[3], f[4], if c.room == home_room { 1.0 } else { 0.0 }]);
            if ds > 0.0 && best.as_ref().is_none_or(|(_, bs, _, _, _)| ds > *bs) { best = Some((2, ds, String::new(), slot.est_carry, false)); }
        }
        if let Some((kind, _, tid, free, is_se)) = best {
            if kind == 2 {
                ib.drop_energy(c.room, &c.id, slot.est_carry);
                slot.transfer = true; slot.est_carry = 0.0; counters.drop_actions += 1; did_xfer = true;
            } else {
                let amt = slot.est_carry.min(free);
                if amt > 0.0 {
                    ib.transfer_energy(c.room, &c.id, &tid, amt);
                    slot.transfer = true; slot.est_carry = (slot.est_carry - amt).max(0.0);
                    if kind == 1 {
                        creep_transfers.insert((c.id.clone(), tid.clone()));
                        if let Some(os) = slots.get_mut(&tid) { os.est_carry += amt; }
                        else if let Some(oo) = living.iter().find(|x| x.id == tid) {
                            slots.insert(tid, HandSlotState { work: false, take: false, transfer: false, claim: false, est_carry: oo.energy + amt, withdrew_from: None, harvested_src: None });
                        }
                    } else {
                        remaining_need.insert(tid, (free - amt).max(0.0));
                        if is_se { counters.delivered_spawn_energy += amt; }
                    }
                    did_xfer = true;
                }
            }
        }
    }
    let mut did_claim = false;
    if !slot.claim && c.claim >= 1 && c.room != home_room {
        if let Some(rc) = remote_ctrls.get(&c.room) {
            if !rc.mine && cheb(c.x, c.y, rc.x, rc.y) <= 1 {
                ib.reserve_controller(c.room, &c.id, &rc.id);
                slot.claim = true; counters.reserve_actions += 1; did_claim = true;
            }
        }
    }
    slots.insert(c.id.clone(), slot);
    let hcnt = did_work as u32 + did_take as u32 + did_xfer as u32 + did_claim as u32;
    (hcnt >= 2, hcnt)
}
