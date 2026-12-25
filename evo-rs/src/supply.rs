//! Continuous local supply-demand field, spawn renew adjudication, and directional spawning.

use crate::genome::{clamp01, GenomeV4};
use crate::intents::{IntentBuilder, DIRS8};
use crate::sense::{cheb, ObjInfo};
use crate::world::SimWorld;
use engine::world::RoomIdx;
use std::collections::{BTreeMap, BTreeSet};

pub struct FieldContext<'a> {
    pub home_room: RoomIdx,
    pub ctrl: Option<&'a ObjInfo>,
    pub sources_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>>,
    pub sites_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>>,
    pub drops_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>>,
    pub conts_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>>,
    pub creeps_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>>,
}

impl<'a> FieldContext<'a> {
    pub fn build(
        home_room: RoomIdx,
        ctrl: Option<&'a ObjInfo>,
        sources: &'a [ObjInfo],
        sites: &'a [ObjInfo],
        drops: &'a [ObjInfo],
        structs: &'a [ObjInfo],
        living_creeps: &'a [ObjInfo],
    ) -> Self {
        let mut sources_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>> = BTreeMap::new();
        let mut sites_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>> = BTreeMap::new();
        let mut drops_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>> = BTreeMap::new();
        let mut conts_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>> = BTreeMap::new();
        let mut creeps_by_room: BTreeMap<RoomIdx, Vec<&'a ObjInfo>> = BTreeMap::new();
        for s in sources { sources_by_room.entry(s.room).or_default().push(s); }
        for si in sites { sites_by_room.entry(si.room).or_default().push(si); }
        for d in drops { drops_by_room.entry(d.room).or_default().push(d); }
        for st in structs {
            if st.struct_type == "container" { conts_by_room.entry(st.room).or_default().push(st); }
        }
        for c in living_creeps {
            if !c.spawning { creeps_by_room.entry(c.room).or_default().push(c); }
        }
        Self { home_room, ctrl, sources_by_room, sites_by_room, drops_by_room, conts_by_room, creeps_by_room }
    }

    /// Pure 5-dim continuous local field: `[dSrc, dCtrl, dSite, hungryWork, localPile]`.
    #[inline]
    pub fn sample(&self, room: RoomIdx, x: u8, y: u8, exclude_id: Option<&str>) -> [f64; 5] {
        let mut min_src = u8::MAX;
        if let Some(list) = self.sources_by_room.get(&room) {
            for s in list {
                let d = cheb(x, y, s.x, s.y);
                if d < min_src { min_src = d; }
            }
        }
        let d_src = if min_src < u8::MAX { clamp01(min_src as f64 / 25.0) } else { 1.0 };

        let d_ctrl = match self.ctrl {
            Some(c) if room == self.home_room => clamp01(cheb(x, y, c.x, c.y) as f64 / 25.0),
            _ => 1.0,
        };

        let mut min_site = u8::MAX;
        if let Some(list) = self.sites_by_room.get(&room) {
            for s in list {
                let d = cheb(x, y, s.x, s.y);
                if d < min_site { min_site = d; }
            }
        }
        let d_site = if min_site < u8::MAX { clamp01(min_site as f64 / 25.0) } else { 1.0 };

        let mut hungry = 0.0;
        if let Some(list) = self.creeps_by_room.get(&room) {
            for c in list {
                if exclude_id == Some(c.id.as_str()) { continue; }
                if cheb(x, y, c.x, c.y) <= 1 && c.work > 0 {
                    hungry += c.work as f64 * (1.0 - c.energy_ratio());
                }
            }
        }
        let hungry_work = clamp01(hungry / 6.0);

        let mut pile = 0.0;
        if let Some(list) = self.drops_by_room.get(&room) {
            for d in list {
                if cheb(x, y, d.x, d.y) <= 1 { pile += d.energy; }
            }
        }
        if let Some(list) = self.conts_by_room.get(&room) {
            for ct in list {
                if cheb(x, y, ct.x, ct.y) <= 1 { pile += ct.energy; }
            }
        }
        let local_pile = clamp01(pile / 1000.0);
        [d_src, d_ctrl, d_site, hungry_work, local_pile]
    }
}

/// Pure Screeps physical legality check for `spawn.renewCreep`.
#[inline]
pub fn can_physically_renew(spawn: &ObjInfo, creep: &ObjInfo, energy_avail: i64) -> bool {
    if spawn.spawning || creep.spawning || creep.claim > 0 { return false; }
    let body_size = creep.work + creep.carry + creep.move_p + creep.claim;
    if body_size == 0 || creep.ttl <= 0.0 { return false; }
    if creep.ttl + (600.0 / body_size as f64).floor() > 1500.0 { return false; }
    let cost = creep.body_cost() as f64;
    let renew_cost = (cost / 2.5 / body_size as f64).ceil() as i64;
    energy_avail >= renew_cost
}

#[inline]
pub fn creep_renew_score(
    _spawn: &ObjInfo,
    creep: &ObjInfo,
    energy_avail: i64,
    energy_cap: i64,
    genome: &GenomeV4,
) -> f64 {
    let cap = energy_cap.max(300) as f64;
    let feats = [
        1.0,
        clamp01(1.0 - creep.ttl / 1500.0),
        clamp01(creep.body_cost() as f64 / cap),
        if creep.is_immobile() { 1.0 } else { 0.0 },
        clamp01(energy_avail as f64 / cap),
        creep.energy_ratio(),
    ];
    genome.score_renew_candidate(&feats)
}

pub fn pick_renew_candidate<'a>(
    spawn: &ObjInfo,
    living_creeps: &'a [ObjInfo],
    energy_avail: i64,
    energy_cap: i64,
    genome: &GenomeV4,
) -> Option<(&'a ObjInfo, f64)> {
    if spawn.spawning { return None; }
    let mut best: Option<(&'a ObjInfo, f64)> = None;
    for c in living_creeps {
        if c.spawning || c.room != spawn.room || cheb(c.x, c.y, spawn.x, spawn.y) > 1 { continue; }
        if !can_physically_renew(spawn, c, energy_avail) { continue; }
        let s = creep_renew_score(spawn, c, energy_avail, energy_cap, genome);
        if best.is_none_or(|(_, bs)| s > bs) {
            best = Some((c, s));
        }
    }
    best
}

pub fn compute_spawn_directions(
    sim: &SimWorld,
    spawn: &ObjInfo,
    home_structs: &[ObjInfo],
    living_creeps: &[ObjInfo],
    target_xy: (u8, u8),
) -> Vec<u32> {
    let terrain = sim.world.terrain.get(spawn.room);
    let mut blocked = BTreeSet::new();
    for s in home_structs {
        if s.struct_type != "road" && s.struct_type != "container" && !(s.struct_type == "rampart" && s.mine) {
            blocked.insert((s.x, s.y));
        }
    }
    let occupied: BTreeSet<(u8, u8)> = living_creeps
        .iter()
        .filter(|c| !c.spawning && c.room == spawn.room)
        .map(|c| (c.x, c.y))
        .collect();
    let mut dirs: Vec<(bool, u8, u32)> = Vec::with_capacity(8);
    for &(dx, dy, code) in &DIRS8 {
        let (nx, ny) = (spawn.x as i32 + dx, spawn.y as i32 + dy);
        if !(1..=48).contains(&nx) || !(1..=48).contains(&ny) { continue; }
        let (ux, uy) = (nx as u8, ny as u8);
        if terrain.is_wall(ux, uy) || blocked.contains(&(ux, uy)) { continue; }
        dirs.push((occupied.contains(&(ux, uy)), cheb(ux, uy, target_xy.0, target_xy.1), code));
    }
    dirs.sort_by_key(|&(occ, d, code)| (occ, d, code));
    dirs.into_iter().map(|(_, _, c)| c).collect()
}

pub fn spawn_with_directions(
    sim: &SimWorld,
    ib: &mut IntentBuilder,
    spawn: &ObjInfo,
    body: &[&str],
    name: &str,
    home_structs: &[ObjInfo],
    living_creeps: &[ObjInfo],
    target_xy: (u8, u8),
) {
    let codes = compute_spawn_directions(sim, spawn, home_structs, living_creeps, target_xy);
    let dir_opt = if codes.is_empty() { None } else { Some(codes.as_slice()) };
    ib.spawn_creep_dirs(spawn.room, &spawn.id, name, body, dir_opt);
}

/// Finds an open non-exit tile at Chebyshev distance 2..=3 from `spawn` to park a jobless
/// immobile creep that would otherwise clog the spawn's immediate 8 tiles.
pub fn find_spawn_park_tile(
    sim: &SimWorld,
    spawn: &ObjInfo,
    home_structs: &[ObjInfo],
    home_sources: &[ObjInfo],
    living_creeps: &[ObjInfo],
    used_parks: &BTreeSet<(u8, u8)>,
) -> Option<(u8, u8)> {
    let terrain = sim.world.terrain.get(spawn.room);
    let mut blocked = BTreeSet::new();
    for s in home_structs {
        if s.room == spawn.room && s.struct_type != "road" && s.struct_type != "container" && !(s.struct_type == "rampart" && s.mine) {
            blocked.insert((s.x, s.y));
        }
    }
    for s in home_sources {
        if s.room == spawn.room { blocked.insert((s.x, s.y)); }
    }
    for c in living_creeps {
        if !c.spawning && c.room == spawn.room { blocked.insert((c.x, c.y)); }
    }
    let mut best: Option<((u8, bool, u8, u8), (u8, u8))> = None;
    for dy in -3..=3i32 {
        for dx in -3..=3i32 {
            let (nx, ny) = (spawn.x as i32 + dx, spawn.y as i32 + dy);
            if !(1..=48).contains(&nx) || !(1..=48).contains(&ny) { continue; }
            let (ux, uy) = (nx as u8, ny as u8);
            let dist = cheb(ux, uy, spawn.x, spawn.y);
            if !(2..=3).contains(&dist) || terrain.is_wall(ux, uy) || blocked.contains(&(ux, uy)) || used_parks.contains(&(ux, uy)) {
                continue;
            }
            let key = (dist, terrain.is_swamp(ux, uy), ux, uy);
            if best.is_none_or(|(bk, _)| key < bk) {
                best = Some((key, (ux, uy)));
            }
        }
    }
    best.map(|(_, xy)| xy)
}
