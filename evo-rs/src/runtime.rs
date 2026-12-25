//! Full `evo-v4` 1,404-dim roleless simulation runner with zero-JSON sensing and COW fork.

use crate::body::{compose_continuous_body, BodyDecision, SpawnAction};
use crate::genome::GenomeV4;
use crate::hands::{
    build_base_candidates, make_tug_candidate, run_creep_hand_slots, score_and_pick_foot,
    HandCounters, HandTickCtx, SatInfo,
};
use crate::infra::{record_heat_map, run_infra_step, select_initial_spawn_pos, RemoteInfraInfo};
use crate::intents::IntentBuilder;
use crate::nav::{NavCache, RoomNav, TrafficCtx};
use crate::runtime_io::{build_spawn_inputs, compute_swamp_ratio, update_metrics_snapshot};
use crate::sense::{
    cheb, open_adj_count, read_room, update_world_intel, world_cheb, ObjInfo, RoomSnap,
};
use crate::supply::{find_spawn_park_tile, pick_renew_candidate, spawn_with_directions, FieldContext};
use crate::world::SimWorld;
use engine::world::RoomIdx;
use pathfinder::PathFinder;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

pub use crate::runtime_io::{EvalRunMetrics, V4Memory};

pub struct SimRunner {
    pub sim: SimWorld,
    pub genome: GenomeV4,
    pub mem: V4Memory,
    pub nav: NavCache,
    pub pf: Option<PathFinder>,
    pub spawn_relocated: bool,
    pub metrics: EvalRunMetrics,
}

impl SimRunner {
    pub fn new(sim: SimWorld, genome: GenomeV4) -> Self {
        let swamp_ratio = compute_swamp_ratio(&sim);
        let (spawn_pos, default_spawn_pos) = (sim.spawn_xy, sim.default_spawn_xy);
        Self {
            sim,
            genome,
            mem: V4Memory { swamp_ratio, ..Default::default() },
            nav: NavCache::default(),
            pf: None,
            spawn_relocated: false,
            metrics: EvalRunMetrics { spawn_pos, default_spawn_pos, swamp_ratio, ..Default::default() },
        }
    }

    pub fn clone_state(&self) -> Self {
        Self {
            sim: self.sim.clone_sim_state(),
            genome: self.genome.clone(),
            mem: self.mem.clone(),
            nav: self.nav.clone(),
            pf: None,
            spawn_relocated: self.spawn_relocated,
            metrics: self.metrics.clone(),
        }
    }

    /// COW fork keeping current tick's world/spawn/memory while swapping the genome.
    pub fn fork_with_genome(&self, genome: GenomeV4) -> Self {
        Self {
            sim: self.sim.clone_sim_state(),
            genome,
            mem: self.mem.clone(),
            nav: self.nav.clone(),
            pf: None,
            spawn_relocated: true,
            metrics: self.metrics.clone(),
        }
    }

    pub fn clone_estimated_bytes(&self) -> usize {
        self.sim.clone_metadata_bytes()
            + std::mem::size_of::<V4Memory>()
            + self.mem.heat.values().map(|m| m.len() * 24).sum::<usize>()
            + self.mem.lt_map.len() * 48
            + self.mem.intel.len() * 128
            + std::mem::size_of::<NavCache>()
    }

    fn home_ctrl_status(&self) -> Option<(u32, bool)> {
        let uid = self.sim.user_id.as_str();
        self.sim.world.rooms[self.sim.room_idx as usize]
            .objects
            .iter()
            .find(|d| d.obj.get(engine::atom!("type")).and_then(engine::doc::Val::as_str) == Some("controller"))
            .map(|d| {
                let lvl = d.obj.get(engine::atom!("level")).and_then(engine::doc::Val::as_f64).unwrap_or(0.0) as u32;
                let mine = d.obj.get(engine::atom!("user")).and_then(engine::doc::Val::as_str) == Some(uid);
                (lvl, mine)
            })
    }

    /// True once home controller reaches RCL 5 (finish line) or permanently drops to RCL 0 / unowned (`time > 2`).
    pub fn is_terminal(&self) -> bool {
        if self.mem.rcl5_tick.is_some() {
            return true;
        }
        if self.sim.world.time > 2 {
            return match self.home_ctrl_status() {
                Some((lvl, mine)) => lvl == 0 || !mine,
                None => true,
            };
        }
        false
    }

    /// Advance up to `n` ticks, stopping early on RCL 5 finish or `RCL 0` loss; returns ticks actually stepped.
    pub fn run_ticks(&mut self, n: u64) -> u64 {
        let mut executed = 0u64;
        for _ in 0..n {
            if self.is_terminal() {
                break;
            }
            if !self.step_one_tick() {
                break;
            }
            executed += 1;
            if self.is_terminal() {
                break;
            }
        }
        self.refresh_metrics();
        executed
    }

    fn maybe_relocate_spawn(&mut self) {
        if self.spawn_relocated || self.sim.world.time > 1 { return; }
        self.spawn_relocated = true;
        let home = read_room(&self.sim, self.sim.room_idx);
        let sources: Vec<(u8, u8)> = home.sources.iter().map(|s| (s.x, s.y)).collect();
        let ctrl = home.ctrl.as_ref().map(|c| (c.x, c.y));
        let (nx, ny) = select_initial_spawn_pos(&self.sim, &self.genome, &sources, ctrl);
        if (nx, ny) != self.sim.spawn_xy && self.sim.relocate_initial_spawn(nx, ny).is_err() {
            self.metrics.errors += 1;
        }
    }

    fn step_one_tick(&mut self) -> bool {
        self.maybe_relocate_spawn();
        let now = self.sim.world.time;
        let t_sense = Instant::now();
        let home = read_room(&self.sim, self.sim.room_idx);
        let Some(ctrl) = home.ctrl.clone() else {
            self.sim.step_tick(IntentBuilder::new().build_intents());
            return true;
        };
        if ctrl.level >= 2 && self.mem.rcl2_tick.is_none() { self.mem.rcl2_tick = Some(now); }
        if ctrl.level >= 3 && self.mem.rcl3_tick.is_none() { self.mem.rcl3_tick = Some(now); }
        if ctrl.level >= 4 && self.mem.rcl4_tick.is_none() { self.mem.rcl4_tick = Some(now); }
        if ctrl.level >= 5 && self.mem.rcl5_tick.is_none() { self.mem.rcl5_tick = Some(now); }
        if self.mem.rcl5_tick.is_some() {
            self.metrics.ns_sense += t_sense.elapsed().as_nanos() as u64;
            return false;
        }

        let mut vis_adj: BTreeSet<RoomIdx> = BTreeSet::new();
        for &adj in &self.sim.adj_rooms {
            let has_own = self.sim.world.rooms[adj as usize].objects.iter().any(|d| {
                d.obj.get(engine::atom!("type")).and_then(engine::doc::Val::as_str) == Some("creep")
                    && d.obj.get(engine::atom!("user")).and_then(engine::doc::Val::as_str) == Some(self.sim.user_id.as_str())
            });
            if has_own { vis_adj.insert(adj); }
        }
        let wi = update_world_intel(&self.sim, &mut self.mem.intel, &vis_adj, now);
        let remote_snaps: Vec<RoomSnap> = wi.visible_safe_rooms.iter().map(|&r| read_room(&self.sim, r)).collect();
        let (mut sources, mut remote_sources) = (home.sources.clone(), Vec::new());
        let (mut structs, mut sites, mut drops) = (home.structs.clone(), home.sites.clone(), home.drops.clone());
        let (mut tombs, mut ruins, mut all_creeps) = (home.tombs.clone(), home.ruins.clone(), home.creeps.clone());
        let mut remote_ctrls: BTreeMap<RoomIdx, &ObjInfo> = BTreeMap::new();
        for ro in &remote_snaps {
            sources.extend(ro.sources.iter().cloned());
            remote_sources.extend(ro.sources.iter().cloned());
            structs.extend(ro.structs.iter().cloned());
            sites.extend(ro.sites.iter().cloned());
            drops.extend(ro.drops.iter().cloned());
            tombs.extend(ro.tombs.iter().cloned());
            ruins.extend(ro.ruins.iter().cloned());
            all_creeps.extend(ro.creeps.iter().cloned());
            if let Some(rc) = &ro.ctrl { remote_ctrls.insert(ro.room, rc); }
        }
        let living: Vec<ObjInfo> = all_creeps.iter().filter(|c| !c.spawning).cloned().collect();
        let live_ids: BTreeSet<String> = all_creeps.iter().map(|c| c.id.clone()).collect();
        self.nav.retain_live(&live_ids);
        self.mem.lt_map.retain(|k, _| live_ids.contains(k));
        self.mem.at_goal_map.retain(|k, _| live_ids.contains(k));
        self.mem.withdrew_struct_map.retain(|k, _| live_ids.contains(k));
        let spawn = home.spawns.first();
        self.metrics.ns_sense += t_sense.elapsed().as_nanos() as u64;

        let mut ib = IntentBuilder::new();
        let mut renew_gate = 0.0f64;
        let t_nn = Instant::now();
        let sp_in = build_spawn_inputs(
            &home, &ctrl, spawn, &remote_sources, &drops, &structs, &sites, &all_creeps, &self.mem, &wi,
        );
        let sp_out = self.genome.forward_spawn_and_infra(&sp_in);
        self.metrics.spawn_infra_calls += 1;
        self.mem.last_infra_out = sp_out.infra_out;
        if let Some(sp) = spawn {
            if !sp.spawning {
                let dec = compose_continuous_body(
                    &sp_out.spawn_out, home.energy_avail, home.energy_cap,
                    wi.reservable_remote_count > 0, self.mem.spawn_wait_ticks,
                    self.genome.scalars.patience_ticks,
                );
                renew_gate = dec.spawn_drive.abs();
                if dec.action == SpawnAction::Idle { self.mem.spawn_wait_ticks = 0; }
                let best_renew = pick_renew_candidate(sp, &living, home.energy_avail, home.energy_cap, &self.genome);
                if let Some((rc, _rs)) = best_renew.filter(|&(_, s)| s > 0.0 && s > renew_gate) {
                    ib.renew_creep(sp.room, &sp.id, &rc.id);
                    self.mem.renew_actions += 1;
                    if dec.action == SpawnAction::Wait { self.mem.spawn_wait_ticks += 1; }
                } else if dec.action == SpawnAction::Spawn {
                    self.issue_spawn(&mut ib, sp, &home, &ctrl, &dec);
                } else if dec.action == SpawnAction::Wait {
                    self.mem.spawn_wait_ticks += 1;
                }
            }
        }
        self.metrics.ns_nn += t_nn.elapsed().as_nanos() as u64;

        let t_inf = Instant::now();
        let mut heat_excl: BTreeMap<RoomIdx, BTreeSet<(u8, u8)>> = BTreeMap::new();
        let mut hx = BTreeSet::new();
        if let Some(sp) = spawn { hx.insert((sp.x, sp.y)); }
        hx.insert((ctrl.x, ctrl.y));
        for s in &home.sources { hx.insert((s.x, s.y)); }
        heat_excl.insert(self.sim.room_idx, hx);
        let mut rem_infos = Vec::with_capacity(remote_snaps.len());
        for ro in &remote_snaps {
            let mut rx = BTreeSet::new();
            for s in &ro.sources { rx.insert((s.x, s.y)); }
            if let Some(rc) = &ro.ctrl { rx.insert((rc.x, rc.y)); }
            heat_excl.insert(ro.room, rx);
            rem_infos.push(RemoteInfraInfo {
                room: ro.room, room_name: &ro.room_name, sources: &ro.sources,
                ctrl: ro.ctrl.as_ref(), structs: &ro.structs,
                has_own_creep: living.iter().any(|c| c.room == ro.room),
            });
        }
        record_heat_map(&mut self.mem.heat, &living, &heat_excl, self.genome.scalars.fatigue_road_weight);
        if now % 5 == 0 {
            if let Some(sp) = spawn {
                let (ep, cp, stp, rp) = run_infra_step(
                    &self.sim, sp, &home.sources, &ctrl, &home.structs, &sites, &self.genome,
                    &self.mem.last_infra_out, &self.mem.heat, &heat_excl, &mut self.mem.site_prog,
                    &mut self.mem.dead_sites, &rem_infos, &mut ib,
                );
                self.mem.ext_placed += ep; self.mem.cont_placed += cp;
                self.mem.storage_placed += stp; self.mem.roads_placed += rp;
            }
        }
        self.metrics.ns_infra += t_inf.elapsed().as_nanos() as u64;

        let t_nn2 = Instant::now();
        let mut src_open = Vec::with_capacity(sources.len());
        let mut src_room: HashMap<&str, RoomIdx> = HashMap::with_capacity(sources.len());
        for s in &sources {
            src_open.push(open_adj_count(&self.sim, s.room, s.x, s.y));
            src_room.insert(s.id.as_str(), s.room);
        }
        let mut cont_occ: HashMap<(RoomIdx, u8, u8), usize> = HashMap::with_capacity(living.len());
        let mut active_remote: BTreeSet<RoomIdx> = BTreeSet::new();
        for (i, c) in living.iter().enumerate() {
            cont_occ.insert((c.room, c.x, c.y), i);
            if c.room != self.sim.room_idx { active_remote.insert(c.room); }
            if let Some(&sr) = self.mem.lt_map.get(&c.id).and_then(|lt| src_room.get(lt.as_str())) {
                if sr != self.sim.room_idx { active_remote.insert(sr); }
            }
        }
        let field_ctx = FieldContext::build(self.sim.room_idx, Some(&ctrl), &sources, &sites, &drops, &structs, &living);
        let (mut cands, num_src_slots) = build_base_candidates(
            self.sim.room_idx, &self.genome, &sources, &drops, &tombs, &ruins, &structs, &sites,
            Some(&ctrl), &living, &self.mem.intel, &wi.visible_room_set, &active_remote,
            &src_open, &field_ctx, home.energy_avail, home.energy_cap, now,
        );
        let mut hand_cnt = HandCounters { foot_candidates_built: cands.len() as u64, ..Default::default() };
        let mut sat = SatInfo::with_slots(num_src_slots);
        let (mut claimed_counts, mut claimed_energy) = (vec![0.0f64; cands.len()], vec![0.0f64; cands.len()]);
        let mut renew_claimed = 0.0f64;
        let renew_id = spawn.map(|sp| format!("renew:{}", sp.id));
        let (mut imm_idx, mut mob_idx) = (Vec::new(), Vec::new());
        for (i, c) in living.iter().enumerate() {
            if c.work > 0 {
                if let Some((si, _)) = sources.iter().enumerate().find(|(_, s)| s.room == c.room && cheb(c.x, c.y, s.x, s.y) <= 1) {
                    sat.seated_work[si] += c.work;
                    sat.seated_count[si] += 1;
                }
            }
            if c.is_immobile() { imm_idx.push(i); } else { mob_idx.push(i); }
        }
        let mut room_nav: BTreeMap<RoomIdx, RoomNav> = BTreeMap::new();
        room_nav.insert(self.sim.room_idx, RoomNav::build(&sources, &structs, self.sim.room_idx));
        for ro in &remote_snaps { room_nav.insert(ro.room, RoomNav::build(&sources, &structs, ro.room)); }
        let mut tc = TrafficCtx::default();
        let mut tug_claimed = vec![false; cands.len()];
        let mut new_tugs = Vec::new();
        if !imm_idx.is_empty() {
            let imm_id_map: HashMap<&str, usize> = cands.iter().enumerate().map(|(idx, c)| (c.id.as_str(), idx)).collect();
            let mut used_parks: BTreeSet<(u8, u8)> = BTreeSet::new();
            for &i in &imm_idx {
                let c = &living[i];
                let prev = self.mem.lt_map.get(&c.id).map(String::as_str);
                let locked_idx = prev.and_then(|plt| imm_id_map.get(plt).copied());
                let locked_renew = prev.is_some() && prev == renew_id.as_deref();
                let pick = score_and_pick_foot(
                    &self.sim, c, i, &cands, spawn, &self.genome, locked_idx, locked_renew,
                    &claimed_counts, &claimed_energy, renew_claimed, &cont_occ, &sat, true,
                    home.energy_avail, home.energy_cap, renew_gate, &tug_claimed, &mut hand_cnt,
                );
                if let Some((ci, gr, gx, gy, grng)) = pick {
                    if ci == usize::MAX {
                        self.mem.lt_map.insert(c.id.clone(), renew_id.as_ref().unwrap().clone());
                        renew_claimed += 1.0;
                    } else {
                        let pc = &cands[ci];
                        self.mem.lt_map.insert(c.id.clone(), pc.id.clone());
                        claimed_counts[ci] += 1.0;
                        if pc.ctype == 0 && world_cheb(&self.sim, c.room, c.x, c.y, pc.room, pc.src_x, pc.src_y) > 1 {
                            let sl = pc.source_slot as usize;
                            sat.claimed_work[sl] += c.work;
                            sat.enroute_counts[sl] += 1;
                        }
                        if pc.ctype == 1 { claimed_energy[ci] += c.energy_free(); }
                        else if pc.ctype == 2 || pc.ctype == 8 { claimed_energy[ci] += c.energy; }
                    }
                    let at_goal = c.room == gr && cheb(c.x, c.y, gx, gy) as u32 <= grng;
                    self.mem.at_goal_map.insert(c.id.clone(), at_goal);
                    if !at_goal {
                        let near_sp = spawn.is_some_and(|sp| c.room == sp.room && cheb(c.x, c.y, sp.x, sp.y) <= 2);
                        new_tugs.push(make_tug_candidate(&self.genome, c, i, (gr, gx, gy, grng), near_sp));
                    }
                } else {
                    self.mem.lt_map.remove(&c.id);
                    self.mem.at_goal_map.insert(c.id.clone(), false);
                    if let Some(sp) = spawn {
                        if c.room == sp.room && cheb(c.x, c.y, sp.x, sp.y) <= 1 {
                            if let Some((px, py)) = find_spawn_park_tile(&self.sim, sp, &home.structs, &home.sources, &living, &used_parks) {
                                used_parks.insert((px, py));
                                new_tugs.push(make_tug_candidate(&self.genome, c, i, (c.room, px, py, 0), true));
                            }
                        }
                    }
                }
            }
        }
        cands.extend(new_tugs);
        claimed_counts.resize(cands.len(), 0.0);
        claimed_energy.resize(cands.len(), 0.0);
        tug_claimed.resize(cands.len(), false);
        let mut moves_to_do = Vec::with_capacity(mob_idx.len());
        if !mob_idx.is_empty() {
            let mob_id_map: HashMap<&str, usize> = cands.iter().enumerate().map(|(idx, c)| (c.id.as_str(), idx)).collect();
            for &i in &mob_idx {
                let c = &living[i];
                let near_ce = structs.iter().any(|s| matches!(s.struct_type.as_str(), "container" | "storage") && s.room == c.room && cheb(c.x, c.y, s.x, s.y) <= 1 && s.energy >= 20.0);
                let prev = self.mem.lt_map.get(&c.id).map(String::as_str);
                let locked_idx = prev.and_then(|plt| mob_id_map.get(plt).copied());
                let locked_renew = prev.is_some() && prev == renew_id.as_deref();
                let pick = score_and_pick_foot(
                    &self.sim, c, i, &cands, spawn, &self.genome, locked_idx, locked_renew,
                    &claimed_counts, &claimed_energy, renew_claimed, &cont_occ, &sat, near_ce,
                    home.energy_avail, home.energy_cap, renew_gate, &tug_claimed, &mut hand_cnt,
                );
                if let Some((ci, _, _, _, _)) = pick {
                    if ci == usize::MAX {
                        self.mem.lt_map.insert(c.id.clone(), renew_id.as_ref().unwrap().clone());
                        renew_claimed += 1.0;
                    } else {
                        let pc = &cands[ci];
                        self.mem.lt_map.insert(c.id.clone(), pc.id.clone());
                        if pc.ctype == 5 { tug_claimed[ci] = true; } else {
                            claimed_counts[ci] += 1.0;
                            if pc.ctype == 0 && world_cheb(&self.sim, c.room, c.x, c.y, pc.room, pc.src_x, pc.src_y) > 1 {
                                let sl = pc.source_slot as usize;
                                sat.claimed_work[sl] += c.work;
                                sat.enroute_counts[sl] += 1;
                            }
                            if pc.ctype == 1 { claimed_energy[ci] += c.energy_free(); }
                            else if pc.ctype == 2 || pc.ctype == 8 { claimed_energy[ci] += c.energy; }
                        }
                    }
                } else { self.mem.lt_map.remove(&c.id); }
                moves_to_do.push((i, pick));
            }
        }
        self.metrics.ns_nn += t_nn2.elapsed().as_nanos() as u64;

        let t_pf = Instant::now();
        for (i, pick) in moves_to_do {
            let Some((ci, gr, gx, gy, grng)) = pick else { continue };
            let c = &living[i];
            if ci != usize::MAX && cands[ci].ctype == 5 {
                let pi = cands[ci].tug_passenger_idx.unwrap();
                let (dr, dx, dy, drng) = cands[ci].tug_goal.unwrap();
                tc.execute_tug_step(&self.sim, &mut self.nav, &mut self.pf, c, &living[pi], (dr, dx, dy), drng, &room_nav, &living);
            } else {
                tc.request_move_to(&self.sim, &mut self.nav, &mut self.pf, c, (gr, gx, gy), grng, &room_nav, &living);
            }
        }
        self.metrics.ns_pf += t_pf.elapsed().as_nanos() as u64;

        let t_nn3 = Instant::now();
        let mut hctx = HandTickCtx::new(&structs, &drops, &tombs, &ruins, &sites, &living, &mut self.mem.withdrew_struct_map);
        let mut hres: Vec<u32> = vec![0; living.len()];
        for i in 0..living.len() {
            let (dual, hcnt) = run_creep_hand_slots(
                &self.sim, i, &self.genome, self.sim.room_idx, &sources, &drops, &tombs, &ruins,
                &structs, &sites, Some(&ctrl), &remote_ctrls, &living, &mut hctx, &field_ctx,
                &mut ib, &mut hand_cnt,
            );
            if dual { self.mem.dual_hand_ticks += 1; }
            hres[i] = hcnt;
        }
        self.metrics.ns_nn += t_nn3.elapsed().as_nanos() as u64;

        let (moved, pulls) = tc.flush(&self.sim, &living, &room_nav, &mut ib);
        self.mem.pull_actions += pulls;
        for (i, c) in living.iter().enumerate() {
            let hc = hres[i];
            if (moved.contains(&c.id) && hc >= 1) || hc >= 2 { self.mem.concurrent_hf_ticks += 1; }
        }
        self.mem.harvested_energy += hand_cnt.harvested_energy;
        self.mem.remote_harvested_energy += hand_cnt.remote_harvested_energy;
        self.mem.delivered_spawn_energy += hand_cnt.delivered_spawn_energy;
        self.mem.reserve_actions += hand_cnt.reserve_actions;
        self.mem.drop_actions += hand_cnt.drop_actions;
        self.metrics.foot_evals += hand_cnt.foot_evals;
        self.metrics.foot_candidates_built += hand_cnt.foot_candidates_built;

        let t_eng = Instant::now();
        self.sim.step_tick(ib.build_intents());
        self.metrics.ns_engine += t_eng.elapsed().as_nanos() as u64;
        if let Some((lvl, mine)) = self.home_ctrl_status() {
            if mine && lvl >= 5 && self.mem.rcl5_tick.is_none() {
                self.mem.rcl5_tick = Some(self.sim.world.time);
            }
        }
        true
    }

    fn issue_spawn(&mut self, ib: &mut IntentBuilder, sp: &ObjInfo, home: &RoomSnap, ctrl: &ObjInfo, dec: &BodyDecision) {
        let body = dec.body_strs();
        if body.is_empty() { return; }
        let tgt = home.sources.first().map_or((ctrl.x, ctrl.y), |s| (s.x, s.y));
        spawn_with_directions(&self.sim, ib, sp, &body, &format!("c{}", self.mem.seq + 1), &home.structs, &home.creeps, tgt);
        self.mem.seq += 1;
        self.mem.spawn_wait_ticks = 0;
        *self.mem.unique_bodies.entry(dec.recipe()).or_insert(0) += 1;
        if dec.move_p == 0 { self.mem.zero_move_spawned += 1; }
    }

    pub fn refresh_metrics(&mut self) {
        update_metrics_snapshot(&self.sim, &self.mem, self.nav.pf_calls, self.nav.pf_cache_hits, &mut self.metrics);
    }

    pub fn creep_fingerprint(&self) -> Vec<(String, RoomIdx, u8, u8, u64)> {
        let mut out = Vec::new();
        for &r in std::iter::once(&self.sim.room_idx).chain(self.sim.adj_rooms.iter()) {
            for c in read_room(&self.sim, r).creeps { out.push((c.id, r, c.x, c.y, c.energy.to_bits())); }
        }
        out.sort();
        out
    }
}
