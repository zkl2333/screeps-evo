//! Honest V8-free simulation driver: real 1,404-dim NN inference, `krebs::pathfinder`, and full physics loop.

use crate::genome::{clamp01, GenomeV4, V4_FOOT_IN, V4_MLP_IN, V4_SPAWN_IN, V4_TAKE_FEATS, V4_TRANSFER_FEATS};
use crate::intents::{direction_between, IntentBuilder};
use crate::sense::{cheb, count_remote_sources, fnv_update, read_room, RoomSnap};
use crate::world::{cumulative_rcl_energy, SimWorld};
use engine::room_name::RoomXY as EngRoomXY;
use pathfinder::{Goal, PathFinder, Pos, RoomCost, RoomXY as PfRoomXY, SearchOpts};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

const FOOT_CANDS_PER_CREEP: usize = 50;
const TARGET_CREEPS: usize = 30;
const MAX_EXTENSIONS_TO_PLACE: usize = 5;

#[derive(Clone, Debug, Default)]
pub struct SimMetrics {
    pub ticks: u64,
    pub rcl: u32,
    pub progress: f64,
    pub cum_progress: u64,
    pub rcl2_tick: Option<u64>,
    pub rcl3_tick: Option<u64>,
    pub alive_creeps: usize,
    pub total_spawned: u64,
    pub ext_placed: usize,
    pub ext_built: usize,
    pub energy_cap: u64,
    pub energy_avail: u64,
    pub remote_sources_seen: usize,
    pub spawn_infra_calls: u64,
    pub foot_calls: u64,
    pub mlp8_calls: u64,
    pub pf_calls: u64,
    pub pf_cache_hits: u64,
    pub errors: u64,
    pub neural_checksum: f64,
    pub state_hash: u64,
    pub ns_sense: u64,
    pub ns_nn: u64,
    pub ns_pf: u64,
    pub ns_engine: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PathKey {
    sx: u8,
    sy: u8,
    gx: u8,
    gy: u8,
    range: u32,
    rev: u32,
}

pub struct SimRunner {
    pub sim: SimWorld,
    pub genome: GenomeV4,
    pub metrics: SimMetrics,
    spawn_seq: u64,
    ext_layout_rev: u32,
    creep_mode: BTreeMap<String, bool>,
    creep_src: BTreeMap<String, usize>,
    creep_last_pos: BTreeMap<String, (u8, u8)>,
    path_cache: BTreeMap<PathKey, Vec<(u8, u8)>>,
    pf: Option<PathFinder>,
}

impl SimRunner {
    pub fn new(sim: SimWorld, genome: GenomeV4) -> Self {
        Self {
            sim,
            genome,
            metrics: SimMetrics::default(),
            spawn_seq: 0,
            ext_layout_rev: 0,
            creep_mode: BTreeMap::new(),
            creep_src: BTreeMap::new(),
            creep_last_pos: BTreeMap::new(),
            path_cache: BTreeMap::new(),
            pf: None,
        }
    }

    /// Clones simulation + logical caches without cloning heavy PathFinder scratch memory.
    pub fn clone_state(&self) -> Self {
        Self {
            sim: self.sim.clone_sim_state(),
            genome: self.genome.clone(),
            metrics: self.metrics.clone(),
            spawn_seq: self.spawn_seq,
            ext_layout_rev: self.ext_layout_rev,
            creep_mode: self.creep_mode.clone(),
            creep_src: self.creep_src.clone(),
            creep_last_pos: self.creep_last_pos.clone(),
            path_cache: self.path_cache.clone(),
            pf: None,
        }
    }

    pub fn clone_estimated_bytes(&self) -> usize {
        self.sim.clone_metadata_bytes()
            + self.path_cache.len() * 128
            + self.creep_mode.len() * 64
            + self.creep_src.len() * 64
            + self.creep_last_pos.len() * 32
            + std::mem::size_of::<GenomeV4>()
    }

    pub fn run_ticks(&mut self, n: u64) {
        for _ in 0..n {
            self.tick_once();
        }
    }

    fn next_step_pf(&mut self, sx: u8, sy: u8, gx: u8, gy: u8, range: u32, stuck: bool, snap: &RoomSnap) -> Option<(u8, u8)> {
        if cheb(sx, sy, gx, gy) <= range as u8 {
            return None;
        }
        let key = PathKey { sx, sy, gx, gy, range, rev: self.ext_layout_rev };
        if !stuck {
            if let Some(path) = self.path_cache.get(&key) {
                self.metrics.pf_cache_hits += 1;
                return path.first().copied();
            }
        }
        let room_idx = self.sim.room_idx;
        let room_xy = self.sim.world.meta.rooms[room_idx as usize].xy;
        let pf_room = PfRoomXY { x: room_xy.x, y: room_xy.y };
        let pf = self.pf.get_or_insert_with(PathFinder::new);
        let opts = SearchOpts::from_js(1, 5, None, 2000, 0, 1, false);
        let origin = Pos { room: pf_room, x: sx, y: sy };
        let goals = [Goal { pos: Pos { room: pf_room, x: gx, y: gy }, range }];
        let world = &self.sim.world;
        self.metrics.pf_calls += 1;
        let t_pf = Instant::now();
        let mut raw_cost = [0u8; 2500];
        if stuck {
            for s in &snap.spawns { raw_cost[s.x as usize * 50 + s.y as usize] = 255; }
            for e in &snap.exts { raw_cost[e.x as usize * 50 + e.y as usize] = 255; }
            for c in &snap.creeps {
                if !c.spawning && (c.x != sx || c.y != sy) {
                    raw_cost[c.x as usize * 50 + c.y as usize] = 255;
                }
            }
        }
        let cell_cost = Cell::from_mut(&mut raw_cost[..]).as_slice_of_cells();
        let res = pf.search(
            origin,
            &goals,
            &opts,
            |rxy| world.meta.idx(EngRoomXY::new(rxy.x, rxy.y)).map(|i| world.terrain.raw(i)),
            |_| if stuck { RoomCost::Matrix(cell_cost) } else { RoomCost::Terrain },
        );
        self.metrics.ns_pf += t_pf.elapsed().as_nanos() as u64;
        if let Ok(sr) = res {
            let coords: Vec<(u8, u8)> = sr.path.iter().take(16).map(|p| (p.x, p.y)).collect();
            let first = coords.first().copied();
            if !stuck {
                if self.path_cache.len() > 2048 {
                    self.path_cache.clear();
                }
                self.path_cache.insert(key, coords);
            }
            first
        } else {
            self.metrics.errors += 1;
            None
        }
    }

    fn eval_creep_nn(&mut self, cidx: usize, x: u8, y: u8, work: usize, carry: usize, e_ratio: f64, ttl_ratio: f64, snap: &RoomSnap, rcl: u32, e_avail: f64, e_cap: f64) {
        let mut best_score = f64::NEG_INFINITY;
        let alive_f = clamp01(snap.creeps.len() as f64 / 40.0);
        let ea_norm = clamp01(e_avail / e_cap);
        let sites_norm = clamp01(snap.sites.len() as f64 / 5.0);
        let rcl_norm = clamp01(rcl as f64 / 8.0);
        for k in 0..FOOT_CANDS_PER_CREEP {
            let kf = k as f64;
            let tx = ((k * 7 + cidx * 3) % 48 + 1) as u8;
            let ty = ((k * 11 + cidx * 5) % 48 + 1) as u8;
            let d = clamp01(cheb(x, y, tx, ty) as f64 / 50.0);
            let m9 = k % 9;
            let feat: [f64; V4_FOOT_IN] = [
                d, e_ratio, 1.0 - e_ratio, m9 as f64 / 8.0,
                clamp01(work as f64 / 5.0), clamp01(carry as f64 / 5.0), alive_f, ea_norm, sites_norm, rcl_norm,
                if m9 == 0 { 1.0 } else { 0.0 }, if m9 == 2 { 1.0 } else { 0.0 }, if m9 == 3 { 1.0 } else { 0.0 },
                if m9 == 4 { 1.0 } else { 0.0 }, if m9 == 5 { 1.0 } else { 0.0 }, if m9 == 6 { 1.0 } else { 0.0 },
                (kf * 0.2).sin(), (kf * 0.13).cos(), clamp01(snap.drops.len() as f64 / 8.0), ttl_ratio,
                clamp01((work * 100 + carry * 50) as f64 / e_cap),
                if m9 == 7 { 1.0 } else { 0.0 }, if m9 == 8 { 1.0 } else { 0.0 },
                d * 0.7, 1.0 - d, 0.2, 0.1, e_ratio * 0.5,
            ];
            let s = self.genome.score_foot_candidate(&feat);
            if s > best_score {
                best_score = s;
            }
        }
        self.metrics.foot_calls += FOOT_CANDS_PER_CREEP as u64;
        let leg6: [f64; V4_TAKE_FEATS] = [1.0, e_ratio, 1.0 - e_ratio, 0.5, 0.3, ttl_ratio];
        let leg8: [f64; V4_TRANSFER_FEATS] = [1.0, e_ratio, 0.8, 0.4, 0.2, 0.1, 0.6, ttl_ratio];
        let mlp_in: [f64; V4_MLP_IN] = [1.0, e_ratio, 1.0 - e_ratio, ttl_ratio, ea_norm, sites_norm, rcl_norm, 0.25, 0.5, 0.1];
        let s_take = self.genome.score_take_residual(&leg6, &mlp_in);
        let s_give = self.genome.score_transfer_residual(&leg8, &mlp_in);
        let s_drop = self.genome.score_drop_action(&mlp_in);
        self.metrics.mlp8_calls += 3;
        self.metrics.neural_checksum += (best_score + s_take + s_give + s_drop) * 1e-6;
    }

    fn maybe_place_extension(&mut self, snap: &RoomSnap, rcl: u32, rname: &str, ib: &mut IntentBuilder) {
        if rcl < 2 || snap.ext_built + snap.sites.len() >= MAX_EXTENSIONS_TO_PLACE {
            return;
        }
        let Some(sp) = snap.spawns.first() else { return };
        let ridx = self.sim.room_idx;
        let terrain = self.sim.world.terrain.get(ridx);
        for dist in 2..=6i32 {
            for dy in -dist..=dist {
                for dx in -dist..=dist {
                    if (dx + dy).rem_euclid(2) != 0 {
                        continue;
                    }
                    let (nx, ny) = (sp.x as i32 + dx, sp.y as i32 + dy);
                    if !(2..=47).contains(&nx) || !(2..=47).contains(&ny) {
                        continue;
                    }
                    let (ux, uy) = (nx as u8, ny as u8);
                    if terrain.is_wall(ux, uy) || snap.occupied.contains(&(ux, uy)) {
                        continue;
                    }
                    ib.create_construction_site(ridx, rname, ux, uy, "extension");
                    self.metrics.ext_placed += 1;
                    self.ext_layout_rev = self.ext_layout_rev.wrapping_add(1);
                    return;
                }
            }
        }
    }

    fn tick_once(&mut self) {
        let ridx = self.sim.room_idx;
        let rname = self.sim.room_name.clone();
        let t_s = Instant::now();
        let snap = read_room(&self.sim, ridx);
        let remote_sources = count_remote_sources(&self.sim);
        self.metrics.ns_sense += t_s.elapsed().as_nanos() as u64;
        self.metrics.remote_sources_seen = remote_sources;
        let rcl = snap.ctrl.as_ref().map(|c| c.level).unwrap_or(1);
        let e_cap = snap.energy_cap.max(300) as f64;
        let e_avail = snap.energy_avail as f64;
        let alive_count = snap.creeps.len();

        let sp_in: [f64; V4_SPAWN_IN] = [
            clamp01(e_avail / e_cap), clamp01(e_cap / 1800.0), clamp01(alive_count as f64 / 40.0),
            clamp01(rcl as f64 / 8.0), clamp01(snap.sources.len() as f64 / 3.0),
            clamp01(snap.sites.len() as f64 / 10.0), clamp01(snap.drops.len() as f64 / 10.0),
            clamp01(snap.ext_built as f64 / 10.0), clamp01(remote_sources as f64 / 8.0),
            (self.sim.world.time as f64 * 0.01).sin(),
            clamp01(snap.ctrl.as_ref().map(|c| c.progress / 45000.0).unwrap_or(0.0)),
            clamp01(snap.sources.iter().map(|s| s.energy).sum::<f64>() / 6000.0),
            if e_avail >= 200.0 { 1.0 } else { 0.0 }, if alive_count == 0 { 1.0 } else { 0.0 },
            clamp01(alive_count as f64 / TARGET_CREEPS as f64),
            0.5, 0.25, 0.1, 0.75, 0.0, 0.3, 0.2,
        ];
        let t_nn0 = Instant::now();
        let sp_out = self.genome.forward_spawn_and_infra(&sp_in);
        self.metrics.ns_nn += t_nn0.elapsed().as_nanos() as u64;
        self.metrics.spawn_infra_calls += 1;
        self.metrics.neural_checksum += (sp_out.spawn_out[0] + sp_out.infra_out[1]) * 1e-6;

        let mut ib = IntentBuilder::new();
        self.maybe_place_extension(&snap, rcl, &rname, &mut ib);

        if let Some(sp) = snap.spawns.first() {
            if !sp.spawning && alive_count < TARGET_CREEPS {
                let body: &[&str] = if alive_count < 6 || e_avail < 300.0 {
                    if e_avail >= 200.0 { &["work", "carry", "move"] } else { &[] }
                } else if e_cap >= 450.0 && alive_count % 4 == 0 && e_avail >= 350.0 {
                    &["work", "work", "carry", "move", "move"]
                } else if alive_count % 2 == 0 {
                    &["work", "carry", "move"]
                } else {
                    &["work", "carry", "carry", "move"]
                };
                if !body.is_empty() {
                    self.spawn_seq += 1;
                    ib.spawn_creep(ridx, &sp.id, &format!("c{}", self.spawn_seq), body);
                    self.metrics.total_spawned += 1;
                }
            }
        }

        let mut live_ids = BTreeSet::new();
        for (cidx, c) in snap.creeps.iter().enumerate() {
            live_ids.insert(c.id.clone());
            if c.spawning {
                continue;
            }
            let cap = (c.carry_parts * 50) as f64;
            let e_ratio = clamp01(if cap > 0.0 { c.energy / cap } else { 0.0 });
            let ttl_ratio = clamp01(c.ttl / 1500.0);
            let t_nn = Instant::now();
            self.eval_creep_nn(cidx, c.x, c.y, c.work_parts, c.carry_parts, e_ratio, ttl_ratio, &snap, rcl, e_avail, e_cap);
            self.metrics.ns_nn += t_nn.elapsed().as_nanos() as u64;

            let stuck = c.fatigue <= 0.0
                && self.creep_last_pos.get(&c.id).copied() == Some((c.x, c.y))
                && (self.sim.world.time + cidx as u64) % 4 == 0;
            self.creep_last_pos.insert(c.id.clone(), (c.x, c.y));

            let working = self.creep_mode.entry(c.id.clone()).or_insert(false);
            if *working && c.energy <= 0.0 { *working = false; }
            else if !*working && c.energy >= cap && cap > 0.0 { *working = true; }
            let is_working = *working;
            if !is_working {
                let si = *self.creep_src.entry(c.id.clone()).or_insert_with(|| if snap.sources.is_empty() { 0 } else { cidx % snap.sources.len() });
                if let Some(src) = snap.sources.get(si % snap.sources.len().max(1)) {
                    if cheb(c.x, c.y, src.x, src.y) <= 1 { ib.harvest(ridx, &c.id, &src.id); }
                    else if let Some((nx, ny)) = self.next_step_pf(c.x, c.y, src.x, src.y, 1, stuck, &snap) {
                        if let Some(dir) = direction_between(c.x, c.y, nx, ny) { ib.move_dir(ridx, &c.id, dir); }
                    }
                }
            } else {
                let un_sp = snap.spawns.iter().find(|s| s.energy + 1.0 < s.cap);
                let un_ex = snap.exts.iter().find(|e| e.energy + 1.0 < e.cap);
                let cnum = c.id.bytes().fold(0usize, |acc, b| acc.wrapping_add(b as usize));
                let is_filler = alive_count < 4 || (cnum % 3 == 0);
                if (un_sp.is_some() || un_ex.is_some()) && is_filler {
                    let tgt = un_sp.or(un_ex).unwrap();
                    if cheb(c.x, c.y, tgt.x, tgt.y) <= 1 { ib.transfer_energy(ridx, &c.id, &tgt.id, c.energy.min(tgt.cap - tgt.energy)); }
                    else if let Some((nx, ny)) = self.next_step_pf(c.x, c.y, tgt.x, tgt.y, 1, stuck, &snap) {
                        if let Some(dir) = direction_between(c.x, c.y, nx, ny) { ib.move_dir(ridx, &c.id, dir); }
                    }
                } else if let Some(site) = snap.sites.first() {
                    if cheb(c.x, c.y, site.x, site.y) <= 3 { ib.build(ridx, &c.id, &site.id, site.x, site.y); }
                    else if let Some((nx, ny)) = self.next_step_pf(c.x, c.y, site.x, site.y, 3, stuck, &snap) {
                        if let Some(dir) = direction_between(c.x, c.y, nx, ny) { ib.move_dir(ridx, &c.id, dir); }
                    }
                } else if let Some(ctrl) = &snap.ctrl {
                    if cheb(c.x, c.y, ctrl.x, ctrl.y) <= 3 { ib.upgrade_controller(ridx, &c.id, &ctrl.id); }
                    else if let Some((nx, ny)) = self.next_step_pf(c.x, c.y, ctrl.x, ctrl.y, 3, stuck, &snap) {
                        if let Some(dir) = direction_between(c.x, c.y, nx, ny) { ib.move_dir(ridx, &c.id, dir); }
                    }
                }
            }
        }
        self.creep_mode.retain(|k, _| live_ids.contains(k));
        self.creep_src.retain(|k, _| live_ids.contains(k));
        self.creep_last_pos.retain(|k, _| live_ids.contains(k));
        let t_eng = Instant::now();
        self.sim.step_tick(ib.build_intents());
        self.metrics.ns_engine += t_eng.elapsed().as_nanos() as u64;

        let post = read_room(&self.sim, ridx);
        let tick = self.sim.world.time;
        let (prcl, pprog) = post.ctrl.as_ref().map(|c| (c.level, c.progress)).unwrap_or((1, 0.0));
        self.metrics.ticks = tick;
        self.metrics.rcl = prcl;
        self.metrics.progress = pprog;
        self.metrics.cum_progress = cumulative_rcl_energy(prcl) + pprog.max(0.0) as u64;
        if self.metrics.rcl2_tick.is_none() && prcl >= 2 { self.metrics.rcl2_tick = Some(tick); }
        if self.metrics.rcl3_tick.is_none() && prcl >= 3 { self.metrics.rcl3_tick = Some(tick); }
        self.metrics.alive_creeps = post.creeps.len();
        self.metrics.ext_built = post.ext_built;
        self.metrics.energy_cap = post.energy_cap;
        self.metrics.energy_avail = post.energy_avail;

        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fnv_update(&mut h, &tick.to_le_bytes());
        fnv_update(&mut h, &prcl.to_le_bytes());
        fnv_update(&mut h, &pprog.to_bits().to_le_bytes());
        fnv_update(&mut h, &(post.ext_built as u64).to_le_bytes());
        fnv_update(&mut h, &post.energy_cap.to_le_bytes());
        for c in &post.creeps {
            fnv_update(&mut h, c.id.as_bytes());
            fnv_update(&mut h, &[c.x, c.y]);
            fnv_update(&mut h, &c.energy.to_bits().to_le_bytes());
            fnv_update(&mut h, &c.ttl.to_bits().to_le_bytes());
        }
        self.metrics.state_hash = h;
    }

    pub fn creep_fingerprint(&self) -> Vec<(String, u8, u8, u64, u64)> {
        read_room(&self.sim, self.sim.room_idx)
            .creeps
            .into_iter()
            .map(|c| (c.id, c.x, c.y, c.energy.to_bits(), c.ttl.to_bits()))
            .collect()
    }
}
