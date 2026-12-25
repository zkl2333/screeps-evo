//! Shared per-tick base candidates & exact 3-part factored foot scoring (`evo-v4/src/hands-v4.js`).

use crate::genome::{clamp01, GenomeV4, V4_FOOT_HID};
use crate::sense::{cheb, world_cheb, ObjInfo, RoomIntel};
use crate::supply::{can_physically_renew, creep_renew_score, FieldContext};
use crate::world::{SimWorld, WorldMode};
use engine::world::RoomIdx;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub use crate::hands_slots::{run_creep_hand_slots, HandCounters, HandTickCtx};

#[inline]
pub fn norm_world_dist(raw: u32, mode: WorldMode) -> f64 {
    if mode == WorldMode::Speedrun && raw > 80 {
        0.8 + 0.2 * clamp01((raw as f64 - 80.0) / 170.0)
    } else {
        clamp01(raw as f64 / 100.0)
    }
}

#[derive(Clone, Debug)]
pub struct FootCandidate {
    pub id: String,
    pub ctype: u8,
    pub sub_kind: u8, // 0=none, 1=explore, 2=reserve
    pub room: RoomIdx,
    pub x: u8,
    pub y: u8,
    pub src_x: u8,
    pub src_y: u8,
    pub range: u32,
    pub open_adj: u32,
    pub source_slot: u16,
    pub snap_conts: Vec<(u8, u8)>,
    pub has_free_adj_cont: bool,
    pub is_container: bool,
    pub supply_field: [f64; 5],
    pub cand_h: [f64; V4_FOOT_HID],
    pub claimed_denom: f64,
    pub feed_creep_idx: Option<usize>,
    pub tug_passenger_idx: Option<usize>,
    pub tug_goal: Option<(RoomIdx, u8, u8, u32)>,
}

pub struct SatInfo {
    pub seated_work: Vec<usize>,
    pub seated_count: Vec<usize>,
    pub claimed_work: Vec<usize>,
    pub enroute_counts: Vec<usize>,
}

impl SatInfo {
    pub fn with_slots(n: usize) -> Self {
        Self {
            seated_work: vec![0; n],
            seated_count: vec![0; n],
            claimed_work: vec![0; n],
            enroute_counts: vec![0; n],
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_base_candidates(
    home_room: RoomIdx,
    genome: &GenomeV4,
    sources: &[ObjInfo],
    drops: &[ObjInfo],
    tombs: &[ObjInfo],
    ruins: &[ObjInfo],
    structs: &[ObjInfo],
    sites: &[ObjInfo],
    ctrl: Option<&ObjInfo>,
    living: &[ObjInfo],
    intel: &BTreeMap<RoomIdx, RoomIntel>,
    visible_rooms: &BTreeSet<RoomIdx>,
    active_remote_rooms: &BTreeSet<RoomIdx>,
    src_open_adj: &[u32],
    field_ctx: &FieldContext<'_>,
    e_avail: i64,
    e_cap: i64,
    now: u64,
) -> (Vec<FootCandidate>, usize) {
    let e_cap_f = e_cap.max(1) as f64;
    let e_urg = clamp01((e_cap - e_avail).max(0) as f64 / e_cap_f);
    let conts: Vec<&ObjInfo> = structs.iter().filter(|s| s.struct_type == "container").collect();
    let mut out = Vec::with_capacity(sources.len() + drops.len() + structs.len() + sites.len() + living.len() + 8);
    let mk = |id: String, ctype: u8, sub_kind: u8, room: RoomIdx, x: u8, y: u8, range: u32, val: f64, urg: f64, denom: f64, sf: [f64; 5]| -> FootCandidate {
        FootCandidate {
            id, ctype, sub_kind, room, x, y, src_x: x, src_y: y, range, open_adj: 1,
            source_slot: u16::MAX, snap_conts: Vec::new(), has_free_adj_cont: false, is_container: false,
            supply_field: sf, cand_h: genome.precompute_foot_cand(ctype, val, urg, &sf),
            claimed_denom: denom.max(1.0), feed_creep_idx: None, tug_passenger_idx: None, tug_goal: None,
        }
    };

    for (si, s) in sources.iter().enumerate() {
        if s.energy <= 0.0 && s.regen_ticks > 30.0 { continue; }
        let mut snap_conts = Vec::new();
        let mut has_free = false;
        for ct in &conts {
            if ct.room == s.room && cheb(s.x, s.y, ct.x, ct.y) <= 1 {
                snap_conts.push((ct.x, ct.y));
                if ct.energy_free() > 0.0 { has_free = true; }
            }
        }
        let open_adj = src_open_adj.get(si).copied().unwrap_or(1);
        let val = if s.energy > 0.0 { clamp01(s.energy / 3000.0) } else { 0.2 };
        let sf = field_ctx.sample(s.room, s.x, s.y, None);
        let mut c = mk(s.id.clone(), 0, 0, s.room, s.x, s.y, 1, val, 0.0, open_adj as f64, sf);
        c.open_adj = open_adj; c.source_slot = si as u16; c.snap_conts = snap_conts; c.has_free_adj_cont = has_free;
        out.push(c);
    }
    for d in drops {
        if d.energy < 15.0 { continue; }
        let urg = if d.energy >= 100.0 { clamp01(0.4 + d.energy / 300.0) } else { clamp01(d.energy / 200.0) };
        out.push(mk(d.id.clone(), 1, 0, d.room, d.x, d.y, 1, clamp01(d.energy / 500.0), urg, d.energy, field_ctx.sample(d.room, d.x, d.y, None)));
    }
    for t in tombs {
        if t.energy >= 15.0 { out.push(mk(t.id.clone(), 1, 0, t.room, t.x, t.y, 1, clamp01(t.energy / 500.0), 0.7, t.energy, field_ctx.sample(t.room, t.x, t.y, None))); }
    }
    for r in ruins {
        if r.energy >= 15.0 { out.push(mk(r.id.clone(), 1, 0, r.room, r.x, r.y, 1, clamp01(r.energy / 500.0), 0.5, r.energy, field_ctx.sample(r.room, r.x, r.y, None))); }
    }
    for s in structs {
        let in_home = s.room == home_room;
        if s.struct_type == "container" || s.struct_type == "storage" {
            let sf = field_ctx.sample(s.room, s.x, s.y, None);
            let adj_src = sf[0] <= 1.0 / 25.0 + 1e-9;
            let in_ctrl = in_home && sf[1] <= 3.0 / 25.0 + 1e-9;
            if s.energy >= 20.0 {
                let mut c = mk(format!("take:{}", s.id), 1, 0, s.room, s.x, s.y, 1, clamp01(s.energy / 500.0), if adj_src { 0.45 } else { 0.1 }, s.energy, sf);
                c.is_container = s.struct_type == "container";
                out.push(c);
            }
            let free = s.energy_free();
            if in_home && free > 0.0 && (in_ctrl || s.struct_type == "storage") {
                out.push(mk(format!("put:{}", s.id), 2, 0, s.room, s.x, s.y, 1, clamp01(free / 300.0), 0.25, free, sf));
            } else if s.struct_type == "container" && free > 0.0 {
                out.push(mk(format!("buf:{}", s.id), 8, 0, s.room, s.x, s.y, 1, clamp01(free / 300.0), 0.25, free, sf));
            }
        }
        if in_home && (s.struct_type == "spawn" || s.struct_type == "extension") && s.energy_free() > 0.0 {
            let free = s.energy_free();
            out.push(mk(format!("put:{}", s.id), 2, 0, s.room, s.x, s.y, 1, clamp01(free / 300.0), 0.55 + 0.45 * e_urg, free, field_ctx.sample(s.room, s.x, s.y, None)));
        }
        if (s.struct_type == "container" || s.struct_type == "road") && s.hits_max > 0.0 && s.hits < s.hits_max * 0.6 {
            let dmg = clamp01(1.0 - s.hits / s.hits_max);
            out.push(mk(format!("rep:{}", s.id), 3, 0, s.room, s.x, s.y, 3, dmg, dmg, 2.0, field_ctx.sample(s.room, s.x, s.y, None)));
        }
    }
    for si in sites {
        let prog_r = clamp01(si.progress / si.progress_total.max(1.0));
        let urg = prog_r;
        out.push(mk(si.id.clone(), 3, 0, si.room, si.x, si.y, 3, 0.2 + 0.8 * prog_r, urg, 3.0, field_ctx.sample(si.room, si.x, si.y, None)));
    }
    if let Some(c) = ctrl {
        let urg = if c.downgrade_ticks < 3000.0 { 1.0 } else { 0.0 };
        out.push(mk(c.id.clone(), 4, 0, c.room, c.x, c.y, 3, 1.0, urg, 6.0, field_ctx.sample(c.room, c.x, c.y, None)));
    }
    for (oi, other) in living.iter().enumerate() {
        if other.spawning || other.work == 0 { continue; }
        let val = clamp01((other.work as f64 * (1.0 - other.energy_ratio())) / 4.0);
        let urg = clamp01(other.work as f64 / 4.0);
        let sf = field_ctx.sample(other.room, other.x, other.y, Some(&other.id));
        let mut fc = mk(format!("feed:{}", other.id), 8, 0, other.room, other.x, other.y, 1, val, urg, 200.0, sf);
        fc.feed_creep_idx = Some(oi);
        out.push(fc);
    }
    let def_sf = [1.0, 1.0, 1.0, 0.0, 0.0];
    let mut next_src_slot = sources.len();
    for (&adj_room, e) in intel {
        if !e.seen {
            out.push(mk(format!("exp:{}", e.name), 6, 1, adj_room, 25, 25, 20, 1.0, 0.6, 1.0, def_sf));
            continue;
        }
        if !e.safe { continue; }
        if !visible_rooms.contains(&adj_room) {
            if e.hostile_until > 0 && now >= e.hostile_until && now.saturating_sub(e.last_seen) >= 1500 {
                out.push(mk(format!("exp:{}", e.name), 6, 1, adj_room, 25, 25, 20, 1.0, 0.6, 1.0, def_sf));
            }
            for rs in &e.sources {
                let sc = e.src_cont_map.get(&rs.id).copied();
                let (px, py, rng) = match sc { Some((cx, cy)) => (cx, cy, 0), None => (rs.x, rs.y, 1) };
                let mut c = mk(rs.id.clone(), 0, 0, adj_room, px, py, rng, 0.9, 0.0, rs.open_adj.max(1) as f64, def_sf);
                c.src_x = rs.x; c.src_y = rs.y; c.open_adj = rs.open_adj.max(1);
                c.source_slot = next_src_slot as u16;
                next_src_slot += 1;
                out.push(c);
                if sc.is_some() || active_remote_rooms.contains(&adj_room) {
                    out.push(mk(format!("remtake:{}", rs.id), 1, 0, adj_room, rs.x, rs.y, 2, if sc.is_some() { 0.75 } else { 0.55 }, 0.45, 500.0, def_sf));
                }
            }
        }
        if let Some(rc) = &e.ctrl {
            if !rc.mine {
                let est = e.estimated_res_ticks(now);
                if est < 4500.0 {
                    out.push(mk(format!("res:{}", e.name), 6, 2, adj_room, rc.x, rc.y, 1, clamp01(1.0 - est / 5000.0), if est < 1000.0 { 0.9 } else { 0.3 }, 2.0, def_sf));
                }
            }
        }
    }
    (out, next_src_slot)
}

pub fn make_tug_candidate(genome: &GenomeV4, pass: &ObjInfo, pass_idx: usize, goal: (RoomIdx, u8, u8, u32), near_spawn: bool) -> FootCandidate {
    let val = clamp01(pass.work as f64 / 5.0);
    let urg = if near_spawn { 1.0 } else { 0.3 };
    let sf = [1.0, 1.0, 1.0, 0.0, 0.0];
    FootCandidate {
        id: format!("tug:{}", pass.id), ctype: 5, sub_kind: 0, room: pass.room, x: pass.x, y: pass.y,
        src_x: pass.x, src_y: pass.y, range: 1, open_adj: 1, source_slot: u16::MAX,
        snap_conts: Vec::new(), has_free_adj_cont: false, is_container: false, supply_field: sf,
        cand_h: genome.precompute_foot_cand(5, val, urg, &sf), claimed_denom: 1.0,
        feed_creep_idx: None, tug_passenger_idx: Some(pass_idx), tug_goal: Some(goal),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn score_and_pick_foot(
    sim: &SimWorld,
    creep: &ObjInfo,
    creep_idx: usize,
    cands: &[FootCandidate],
    spawn: Option<&ObjInfo>,
    genome: &GenomeV4,
    locked_cand_idx: Option<usize>,
    locked_renew: bool,
    claimed_counts: &[f64],
    claimed_energy: &[f64],
    renew_claimed: f64,
    cont_occ: &HashMap<(RoomIdx, u8, u8), usize>,
    sat: &SatInfo,
    near_cont_energy: bool,
    e_avail: i64,
    e_cap: i64,
    renew_gate: f64,
    tug_claimed: &[bool],
    counters: &mut HandCounters,
) -> Option<(usize, RoomIdx, u8, u8, u32)> {
    let self_vec = [
        clamp01(creep.work as f64 / 10.0), clamp01(creep.carry as f64 / 16.0),
        clamp01(creep.move_p as f64 / 16.0), clamp01(creep.claim as f64 / 4.0),
        creep.energy_ratio(), if creep.is_immobile() { 1.0 } else { 0.0 },
    ];
    let creep_h = genome.precompute_foot_creep(&self_vec, clamp01(creep.ttl / 1500.0), clamp01(creep.body_cost() as f64 / e_cap.max(300) as f64));
    let claim_scale = genome.scalars.claim_scale;
    let pure_claim = creep.pure_claim();
    let mut best: Option<(usize, f64, RoomIdx, u8, u8, u32)> = None;

    for (idx, c) in cands.iter().enumerate() {
        if creep.is_immobile() && c.room != creep.room { continue; }
        let (mut tx, mut ty, mut trng) = (c.x, c.y, c.range);
        if c.ctype == 0 && !c.snap_conts.is_empty() {
            if let Some(&(cx, cy)) = c.snap_conts.iter().find(|&&(cx, cy)| cont_occ.get(&(c.room, cx, cy)).is_none_or(|&occ_idx| occ_idx == creep_idx)) {
                tx = cx; ty = cy; trng = 0;
            }
        }
        if pure_claim {
            if !(c.ctype == 6 && c.sub_kind == 2) { continue; }
        } else {
            let skip = match c.ctype {
                0 => {
                    if creep.work == 0 { true } else {
                        let at_src = creep.room == c.room && cheb(creep.x, creep.y, c.src_x, c.src_y) <= 1;
                        let sl = c.source_slot as usize;
                        let sat_bad = !at_src && (sat.seated_work[sl] + sat.claimed_work[sl] >= 6
                            || sat.seated_count[sl] + sat.enroute_counts[sl] >= c.open_adj as usize);
                        sat_bad || (creep.move_p > 0 && creep.carry > 0 && creep.energy_free() <= 0.0 && !(c.has_free_adj_cont && at_src))
                    }
                }
                1 => creep.energy_free() <= 0.0 || (c.is_container && creep.work > 0 && c.supply_field[0] <= 1.0 / 25.0 + 1e-9 && creep.room == c.room && cheb(creep.x, creep.y, c.x, c.y) <= 1),
                2 => creep.energy <= 0.0,
                3 | 4 => creep.work == 0 || (creep.energy <= 0.0 && creep.carry == 0) || (creep.move_p > 0 && creep.energy <= 0.0 && !near_cont_energy),
                5 => creep.move_p == 0 || tug_claimed[idx],
                6 if c.sub_kind == 1 => !(creep.move_p > 0 && creep.energy <= 0.0 && creep.claim == 0 && !creep.is_immobile()),
                6 if c.sub_kind == 2 => creep.claim < 1,
                8 => creep.energy <= 0.0 || c.feed_creep_idx == Some(creep_idx),
                _ => false,
            };
            if skip { continue; }
        }
        let d_norm = norm_world_dist(world_cheb(sim, creep.room, creep.x, creep.y, c.room, tx, ty), sim.mode);
        let cross = if creep.room != c.room { 1.0 } else { 0.0 };
        let raw_claimed = if c.ctype == 1 || c.ctype == 2 || c.ctype == 8 {
            claimed_energy[idx] / c.claimed_denom
        } else {
            claimed_counts[idx] / c.claimed_denom
        };
        let is_locked = if locked_cand_idx == Some(idx) { 1.0 } else { 0.0 };
        let mut s = genome.score_foot_factored(&creep_h, &c.cand_h, d_norm, cross, clamp01(raw_claimed * claim_scale), is_locked);
        counters.foot_evals += 1;
        if is_locked > 0.0 { s += genome.scalars.foot_stickiness; }
        if c.ctype == 5 { s += genome.scalars.tug_priority_bias; }
        if c.ctype == 8 { s += genome.scalars.feed_foot_bias; }
        if best.is_none_or(|(_, bs, _, _, _, _)| s > bs) { best = Some((idx, s, c.room, tx, ty, trng)); }
    }

    if !pure_claim {
        if let Some(sp) = spawn {
            if !(creep.is_immobile() && sp.room != creep.room) && can_physically_renew(sp, creep, e_avail) {
                let rs = creep_renew_score(sp, creep, e_avail, e_cap, genome);
                if rs > 0.0 && rs > renew_gate {
                    let need = clamp01(1.0 - creep.ttl / 1500.0);
                    let ch = genome.precompute_foot_cand(7, need, need, &[1.0, 1.0, 1.0, 0.0, 0.0]);
                    let d_norm = norm_world_dist(world_cheb(sim, creep.room, creep.x, creep.y, sp.room, sp.x, sp.y), sim.mode);
                    let cross = if creep.room != sp.room { 1.0 } else { 0.0 };
                    let cl = renew_claimed / 2.0;
                    let locked = if locked_renew { 1.0 } else { 0.0 };
                    let mut s = genome.score_foot_factored(&creep_h, &ch, d_norm, cross, clamp01(cl * claim_scale), locked) + genome.scalars.renew_foot_bias;
                    if locked > 0.0 { s += genome.scalars.foot_stickiness; }
                    counters.foot_evals += 1;
                    if best.is_none_or(|(_, bs, _, _, _, _)| s > bs) { return Some((usize::MAX, sp.room, sp.x, sp.y, 1)); }
                }
            }
        }
    }
    best.map(|(i, _, r, x, y, rng)| (i, r, x, y, rng))
}
