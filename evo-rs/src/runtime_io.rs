//! Runtime memory state, telemetry structs, 22-dim spawn input builder, and deterministic hashing.

use crate::genome::{clamp01, V4_SPAWN_IN};
use crate::sense::{cheb, fnv_update, read_room, ObjInfo, RoomIntel, RoomSnap, WorldIntelSummary};
use crate::world::{cumulative_rcl_energy, SimWorld};
use engine::world::RoomIdx;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default)]
pub struct V4Memory {
    pub seq: u64,
    pub spawn_wait_ticks: i64,
    pub last_infra_out: [f64; 5],
    pub rcl2_tick: Option<u64>,
    pub rcl3_tick: Option<u64>,
    pub rcl4_tick: Option<u64>,
    pub rcl5_tick: Option<u64>,
    pub swamp_ratio: f64,
    pub unique_bodies: BTreeMap<String, u64>,
    pub zero_move_spawned: u64,
    pub pull_actions: u64,
    pub concurrent_hf_ticks: u64,
    pub dual_hand_ticks: u64,
    pub harvested_energy: f64,
    pub remote_harvested_energy: f64,
    pub delivered_spawn_energy: f64,
    pub reserve_actions: u64,
    pub renew_actions: u64,
    pub drop_actions: u64,
    pub ext_placed: u64,
    pub cont_placed: u64,
    pub storage_placed: u64,
    pub roads_placed: u64,
    pub intel: BTreeMap<RoomIdx, RoomIntel>,
    pub heat: BTreeMap<RoomIdx, BTreeMap<(u8, u8), f64>>,
    pub site_prog: BTreeMap<String, (f64, u64)>,
    pub dead_sites: BTreeMap<(RoomIdx, u8, u8), u64>,
    pub lt_map: BTreeMap<String, String>,
    pub at_goal_map: BTreeMap<String, bool>,
    pub withdrew_struct_map: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default)]
pub struct EvalRunMetrics {
    pub tick: u64,
    pub rcl: u32,
    pub progress: f64,
    pub cum_progress: u64,
    pub rcl2_tick: Option<u64>,
    pub rcl3_tick: Option<u64>,
    pub rcl4_tick: Option<u64>,
    pub rcl5_tick: Option<u64>,
    pub alive_creeps: usize,
    pub total_spawned: u64,
    pub unique_bodies: BTreeMap<String, u64>,
    pub zero_move_spawned: u64,
    pub pull_actions: u64,
    pub concurrent_hf_ticks: u64,
    pub dual_hand_ticks: u64,
    pub harvested_energy: f64,
    pub remote_harvested_energy: f64,
    pub delivered_spawn_energy: f64,
    pub ext_placed: u64,
    pub cont_placed: u64,
    pub storage_placed: u64,
    pub roads_placed: u64,
    pub ext_built: usize,
    pub cont_built: usize,
    pub storage_built: usize,
    pub roads_built: usize,
    pub energy_cap: i64,
    pub remotes_seen: usize,
    pub remotes_reserved: usize,
    pub reserve_actions: u64,
    pub renew_actions: u64,
    pub drop_actions: u64,
    pub spawn_pos: (u8, u8),
    pub default_spawn_pos: (u8, u8),
    pub sites: usize,
    pub swamp_ratio: f64,
    pub spawn_infra_calls: u64,
    pub foot_evals: u64,
    pub foot_candidates_built: u64,
    pub pf_calls: u64,
    pub pf_cache_hits: u64,
    pub ns_sense: u64,
    pub ns_nn: u64,
    pub ns_infra: u64,
    pub ns_pf: u64,
    pub ns_engine: u64,
    pub state_hash: u64,
    pub errors: u64,
}

pub fn compute_swamp_ratio(sim: &SimWorld) -> f64 {
    let t = sim.world.terrain.get(sim.room_idx);
    let (mut walk, mut swamp) = (0usize, 0usize);
    for y in 1..=48u8 {
        for x in 1..=48u8 {
            if t.is_wall(x, y) { continue; }
            walk += 1;
            if t.is_swamp(x, y) { swamp += 1; }
        }
    }
    if walk > 0 { swamp as f64 / walk as f64 } else { 0.0 }
}

fn is_near_any(room: RoomIdx, x: u8, y: u8, list: &[ObjInfo], range: u8) -> bool {
    list.iter().any(|o| o.room == room && cheb(x, y, o.x, o.y) <= range)
}

#[allow(clippy::too_many_arguments)]
pub fn build_spawn_inputs(
    home: &RoomSnap,
    ctrl: &ObjInfo,
    spawn: Option<&ObjInfo>,
    remote_sources: &[ObjInfo],
    all_drops: &[ObjInfo],
    all_structs: &[ObjInfo],
    all_sites: &[ObjInfo],
    all_creeps: &[ObjInfo],
    mem: &V4Memory,
    wi: &WorldIntelSummary,
) -> [f64; V4_SPAWN_IN] {
    let rcl = ctrl.level.max(1);
    let prog_r = if ctrl.progress_total > 0.0 { ctrl.progress / ctrl.progress_total } else { 0.0 };
    let e_avail = home.energy_avail.max(0) as f64;
    let e_cap = home.energy_cap.max(300) as f64;
    let (mut tw, mut tc, mut tm, mut tk) = (0usize, 0usize, 0usize, 0usize);
    let (mut imm, mut sp_imm, mut h_sat, mut r_sat) = (0usize, 0usize, 0usize, 0usize);
    for c in all_creeps {
        tw += c.work; tc += c.carry; tm += c.move_p; tk += c.claim;
        if c.is_immobile() {
            imm += 1;
            if !c.spawning && spawn.is_some_and(|sp| c.room == sp.room && cheb(c.x, c.y, sp.x, sp.y) <= 2)
                && !mem.at_goal_map.get(&c.id).copied().unwrap_or(false)
            { sp_imm += 1; }
        }
        if !c.spawning && c.work > 0 {
            if is_near_any(c.room, c.x, c.y, &home.sources, 1) { h_sat += c.work; }
            else if is_near_any(c.room, c.x, c.y, remote_sources, 1) { r_sat += c.work; }
        }
    }
    let mut ground_and_cont: f64 = all_drops.iter().map(|d| d.energy).sum();
    let (mut maint, mut damaged, mut home_buf) = (0usize, 0usize, 0.0);
    for s in all_structs {
        if s.struct_type == "container" {
            if is_near_any(s.room, s.x, s.y, &home.sources, 1) || is_near_any(s.room, s.x, s.y, remote_sources, 1) {
                ground_and_cont += s.energy;
            }
            maint += 1;
            if s.hits_max > 0.0 && s.hits < s.hits_max * 0.6 { damaged += 1; }
        } else if s.struct_type == "road" {
            maint += 1;
            if s.hits_max > 0.0 && s.hits < s.hits_max * 0.6 { damaged += 1; }
        }
    }
    for s in &home.structs {
        if s.struct_type == "storage" || (s.struct_type == "container" && cheb(s.x, s.y, ctrl.x, ctrl.y) <= 3) {
            home_buf += s.energy;
        }
    }
    let rem_build: f64 = all_sites.iter().map(|si| (si.progress_total - si.progress).max(0.0)).sum();
    let r_safe = wi.remote_safe_sources;
    let total_src = home.sources.len() + r_safe;
    let scale_src = total_src.max(5) as f64;
    [
        clamp01(rcl as f64 / 8.0), clamp01(prog_r), clamp01(e_avail / e_cap), clamp01(e_cap / 1800.0),
        clamp01(mem.swamp_ratio), clamp01(all_creeps.len() as f64 / (scale_src * 6.0)),
        clamp01(tw as f64 / (total_src * 6).max(1) as f64), clamp01(tc as f64 / (scale_src * 10.0)), clamp01(tm as f64 / (scale_src * 10.0)),
        clamp01(imm as f64 / 10.0), clamp01(sp_imm as f64 / 4.0),
        clamp01(h_sat as f64 / (home.sources.len() * 5).max(1) as f64),
        clamp01(ground_and_cont / 3000.0), clamp01((e_cap - e_avail) / e_cap),
        clamp01(rem_build / 6000.0), clamp01(home_buf / 20000.0),
        if maint > 0 { clamp01(damaged as f64 / maint as f64) } else { 0.0 },
        clamp01(wi.unseen_exit_ratio), clamp01(r_safe as f64 / 8.0),
        clamp01(r_sat as f64 / (r_safe * 5).max(1) as f64),
        clamp01(wi.remote_unreserved_ratio),
        clamp01(tk as f64 / (wi.reservable_remote_count * 2).max(1) as f64),
    ]
}

pub fn update_metrics_snapshot(sim: &SimWorld, mem: &V4Memory, pf_calls: u64, pf_cache_hits: u64, m: &mut EvalRunMetrics) {
    let home = read_room(sim, sim.room_idx);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv_update(&mut h, &sim.world.time.to_le_bytes());
    let (mut rcl, mut prog) = (0u32, 0.0);
    if let Some(c) = &home.ctrl {
        rcl = c.level; prog = c.progress;
        fnv_update(&mut h, &rcl.to_le_bytes());
        fnv_update(&mut h, &prog.to_bits().to_le_bytes());
    }
    let ext_built = home.structs.iter().filter(|s| s.struct_type == "extension").count();
    let storage_built = home.structs.iter().filter(|s| s.struct_type == "storage").count();
    let mut cont_built = home.structs.iter().filter(|s| s.struct_type == "container").count();
    let mut roads_built = home.structs.iter().filter(|s| s.struct_type == "road").count();
    let mut sites = home.sites.len();
    let mut alive = home.creeps.len();
    let mut all_creeps = home.creeps.clone();
    for &r in &sim.adj_rooms {
        let rs = read_room(sim, r);
        cont_built += rs.structs.iter().filter(|s| s.struct_type == "container").count();
        roads_built += rs.structs.iter().filter(|s| s.struct_type == "road").count();
        sites += rs.sites.len();
        alive += rs.creeps.len();
        all_creeps.extend(rs.creeps);
    }
    all_creeps.sort_by(|a, b| a.id.cmp(&b.id));
    for c in &all_creeps {
        fnv_update(&mut h, c.id.as_bytes());
        fnv_update(&mut h, &[c.room as u8, c.x, c.y]);
        fnv_update(&mut h, &c.energy.to_bits().to_le_bytes());
        fnv_update(&mut h, &c.ttl.to_bits().to_le_bytes());
    }
    for (k, v) in &mem.lt_map { fnv_update(&mut h, k.as_bytes()); fnv_update(&mut h, v.as_bytes()); }
    for (k, v) in &mem.withdrew_struct_map { fnv_update(&mut h, k.as_bytes()); fnv_update(&mut h, v.as_bytes()); }
    let remotes_seen = mem.intel.values().filter(|e| e.seen && e.safe).count();
    let remotes_reserved = mem.intel.values().filter(|e| e.seen && e.safe && e.ctrl.as_ref().is_some_and(|c| !c.mine) && e.estimated_res_ticks(sim.world.time) > 0.0).count();
    m.tick = sim.world.time; m.rcl = rcl; m.progress = prog;
    m.cum_progress = cumulative_rcl_energy(rcl) + prog.max(0.0) as u64;
    m.rcl2_tick = mem.rcl2_tick; m.rcl3_tick = mem.rcl3_tick;
    m.rcl4_tick = mem.rcl4_tick; m.rcl5_tick = mem.rcl5_tick;
    m.alive_creeps = alive; m.total_spawned = mem.seq;
    m.unique_bodies = mem.unique_bodies.clone();
    m.zero_move_spawned = mem.zero_move_spawned;
    m.pull_actions = mem.pull_actions;
    m.concurrent_hf_ticks = mem.concurrent_hf_ticks;
    m.dual_hand_ticks = mem.dual_hand_ticks;
    m.harvested_energy = mem.harvested_energy;
    m.remote_harvested_energy = mem.remote_harvested_energy;
    m.delivered_spawn_energy = mem.delivered_spawn_energy;
    m.ext_placed = mem.ext_placed; m.cont_placed = mem.cont_placed;
    m.storage_placed = mem.storage_placed; m.roads_placed = mem.roads_placed;
    m.ext_built = ext_built; m.cont_built = cont_built;
    m.storage_built = storage_built; m.roads_built = roads_built;
    m.energy_cap = home.energy_cap; m.remotes_seen = remotes_seen;
    m.remotes_reserved = remotes_reserved; m.reserve_actions = mem.reserve_actions;
    m.renew_actions = mem.renew_actions; m.drop_actions = mem.drop_actions;
    m.spawn_pos = sim.spawn_xy; m.default_spawn_pos = sim.default_spawn_xy;
    m.sites = sites; m.swamp_ratio = mem.swamp_ratio;
    m.pf_calls = pf_calls; m.pf_cache_hits = pf_cache_hits;
    m.state_hash = h;
}
