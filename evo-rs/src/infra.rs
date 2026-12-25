//! BFS connectivity guard, tick-0 spawn relocation, heat-map roads, and focused spatial infra.

use crate::genome::GenomeV4;
use crate::intents::IntentBuilder;
use crate::sense::{cheb, ObjInfo};
use crate::world::SimWorld;
use engine::constants::{self as C, StructureType};
use engine::world::RoomIdx;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const RING8: [(i32, i32); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];

fn exit_tiles(sim: &SimWorld, room: RoomIdx) -> Vec<(u8, u8)> {
    let t = sim.world.terrain.get(room);
    let mut out = Vec::new();
    for i in 0..50u8 {
        if !t.is_wall(i, 0) { out.push((i, 0)); }
        if !t.is_wall(i, 49) { out.push((i, 49)); }
        if !t.is_wall(0, i) { out.push((0, i)); }
        if !t.is_wall(49, i) { out.push((49, i)); }
    }
    out
}

/// Exact port of `safety-v4.js::makeSafetyChecker` using flat `[bool; 2500]` BFS bitmaps.
pub struct SafetyChecker<'a> {
    sim: &'a SimWorld,
    room: RoomIdx,
    exits: Vec<(u8, u8)>,
    occ: [bool; 2500],
    anchors: Vec<(u8, u8)>,
    base_open: Vec<Vec<(u8, u8)>>,
    base_reach: [bool; 2500],
}

impl<'a> SafetyChecker<'a> {
    pub fn new(sim: &'a SimWorld, room: RoomIdx, spawn: (u8, u8), sources: &[(u8, u8)], occupied: &BTreeSet<(u8, u8)>) -> Self {
        let mut occ = [false; 2500];
        for &(x, y) in occupied {
            if x < 50 && y < 50 { occ[y as usize * 50 + x as usize] = true; }
        }
        let exits = exit_tiles(sim, room);
        let mut anchors = Vec::with_capacity(1 + sources.len());
        anchors.push(spawn);
        anchors.extend_from_slice(sources);
        let t = sim.world.terrain.get(room);
        let open_neighbors = |c: (u8, u8)| -> Vec<(u8, u8)> {
            let mut v = Vec::with_capacity(8);
            for &(dx, dy) in &RING8 {
                let (nx, ny) = (c.0 as i32 + dx, c.1 as i32 + dy);
                if !(0..50).contains(&nx) || !(0..50).contains(&ny) { continue; }
                let (ux, uy) = (nx as u8, ny as u8);
                if !t.is_wall(ux, uy) && !occ[uy as usize * 50 + ux as usize] { v.push((ux, uy)); }
            }
            v
        };
        let base_open: Vec<Vec<(u8, u8)>> = anchors.iter().map(|&a| open_neighbors(a)).collect();
        let mut s = Self { sim, room, exits, occ, anchors, base_open, base_reach: [false; 2500] };
        s.base_reach = s.bfs(spawn, None);
        s
    }

    fn bfs(&self, start: (u8, u8), block: Option<(u8, u8)>) -> [bool; 2500] {
        let t = self.sim.world.terrain.get(self.room);
        let mut seen = [false; 2500];
        let mut q = VecDeque::with_capacity(256);
        let sidx = start.1 as usize * 50 + start.0 as usize;
        seen[sidx] = true;
        q.push_back(start);
        while let Some((cx, cy)) = q.pop_front() {
            for &(dx, dy) in &RING8 {
                let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
                if !(0..50).contains(&nx) || !(0..50).contains(&ny) { continue; }
                let (ux, uy) = (nx as u8, ny as u8);
                let idx = uy as usize * 50 + ux as usize;
                if seen[idx] || t.is_wall(ux, uy) || self.occ[idx] || block == Some((ux, uy)) { continue; }
                seen[idx] = true;
                q.push_back((ux, uy));
            }
        }
        seen
    }

    pub fn is_safe(&self, cand: (u8, u8)) -> bool {
        let (cx, cy) = cand;
        if cx <= 2 || cx >= 47 || cy <= 2 || cy >= 47 { return false; }
        let t = self.sim.world.terrain.get(self.room);
        if t.is_wall(cx, cy) || self.occ[cy as usize * 50 + cx as usize] { return false; }
        if self.exits.iter().any(|&(ex, ey)| cheb(cx, cy, ex, ey) <= 2) { return false; }
        let after = self.bfs(self.anchors[0], Some(cand));
        for (i, &a) in self.anchors.iter().enumerate() {
            let mut after_open = 0usize;
            for &(dx, dy) in &RING8 {
                let (nx, ny) = (a.0 as i32 + dx, a.1 as i32 + dy);
                if !(0..50).contains(&nx) || !(0..50).contains(&ny) { continue; }
                let (ux, uy) = (nx as u8, ny as u8);
                if !t.is_wall(ux, uy) && !self.occ[uy as usize * 50 + ux as usize] && (ux, uy) != cand {
                    after_open += 1;
                }
            }
            let base_len = self.base_open[i].len();
            let req = base_len.min(2);
            if after_open < req || (base_len > 0 && after_open < 1) { return false; }
            for &(px, py) in &self.base_open[i] {
                if (px, py) == cand { continue; }
                let idx = py as usize * 50 + px as usize;
                if self.base_reach[idx] && !after[idx] { return false; }
            }
        }
        for &(ex, ey) in &self.exits {
            let idx = ey as usize * 50 + ex as usize;
            if self.base_reach[idx] && !after[idx] { return false; }
        }
        true
    }
}

/// Tick-0 autonomous Spawn1 siting using evolved 7-dim `field_spawn` weights.
pub fn select_initial_spawn_pos(sim: &SimWorld, genome: &GenomeV4, sources: &[(u8, u8)], ctrl: Option<(u8, u8)>) -> (u8, u8) {
    let def = sim.default_spawn_xy;
    if genome.scalars.spawn_relocate_gate < 0.0 { return def; }
    let r = sim.room_idx;
    let t = sim.world.terrain.get(r);
    let mut occ = BTreeSet::new();
    for &s in sources { occ.insert(s); }
    if let Some(c) = ctrl { occ.insert(c); }
    let checker = SafetyChecker::new(sim, r, def, sources, &occ);
    let mut cands: Vec<(f64, u8, u8)> = Vec::new();
    for y in 4..=45u8 {
        for x in 4..=45u8 {
            if occ.contains(&(x, y)) { continue; }
            let mut blocked = false;
            let mut open_plain = 0usize;
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let (nx, ny) = ((x as i32 + dx) as u8, (y as i32 + dy) as u8);
                    if t.is_wall(nx, ny) { blocked = true; break; }
                    if !t.is_swamp(nx, ny) { open_plain += 1; }
                }
                if blocked { break; }
            }
            if blocked { continue; }
            let (d1, d2, d_sum) = if sources.is_empty() {
                (25.0, 25.0, 25.0)
            } else {
                let mut ds: Vec<f64> = sources.iter().map(|&(sx, sy)| cheb(x, y, sx, sy) as f64).collect();
                ds.sort_by(|a, b| a.total_cmp(b));
                let s: f64 = ds.iter().sum::<f64>() / ds.len() as f64;
                (ds[0], *ds.get(1).unwrap_or(&ds[0]), s)
            };
            let d_ctrl = ctrl.map_or(25.0, |(cx, cy)| cheb(x, y, cx, cy) as f64);
            let feats = [-d1 / 25.0, -d2 / 25.0, -d_sum / 25.0, -d_ctrl / 25.0, if d_ctrl <= 4.0 { 1.0 } else { 0.0 }, open_plain as f64 / 9.0, if t.is_swamp(x, y) { -1.0 } else { 0.0 }];
            cands.push((GenomeV4::score_spatial_field(&genome.field_spawn, &feats), x, y));
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    for &(_, x, y) in &cands {
        if checker.is_safe((x, y)) { return (x, y); }
    }
    def
}

pub fn record_heat_map(
    heat: &mut BTreeMap<RoomIdx, BTreeMap<(u8, u8), f64>>,
    living: &[ObjInfo],
    excluded: &BTreeMap<RoomIdx, BTreeSet<(u8, u8)>>,
    fatigue_road_weight: f64,
) {
    for c in living {
        if c.spawning || c.x == 0 || c.x >= 49 || c.y == 0 || c.y >= 49 { continue; }
        if excluded.get(&c.room).is_some_and(|s| s.contains(&(c.x, c.y))) { continue; }
        let inc = 1.0 + fatigue_road_weight * if c.fatigue > 0.0 { 2.0 } else { 0.0 };
        let entry = heat.entry(c.room).or_default().entry((c.x, c.y)).or_insert(0.0);
        *entry = ((*entry + inc) * 1000.0).round() / 1000.0;
    }
}

pub struct RoomInfraScan {
    pub ext_count: usize,
    pub cont_count: usize,
    pub stor_count: usize,
    pub occupied: BTreeSet<(u8, u8)>,
    pub site_blocked: BTreeSet<(u8, u8)>,
    pub road_blocked: BTreeSet<(u8, u8)>,
    pub cont_and_stor: Vec<(u8, u8)>,
}

pub fn scan_room_infra(structs: &[ObjInfo], sites: &[ObjInfo]) -> RoomInfraScan {
    let mut s = RoomInfraScan {
        ext_count: 0, cont_count: 0, stor_count: 0,
        occupied: BTreeSet::new(), site_blocked: BTreeSet::new(), road_blocked: BTreeSet::new(),
        cont_and_stor: Vec::new(),
    };
    for o in structs.iter().chain(sites.iter()) {
        let pos = (o.x, o.y);
        match o.struct_type.as_str() {
            "extension" => s.ext_count += 1,
            "container" => { s.cont_count += 1; s.cont_and_stor.push(pos); }
            "storage" => { s.stor_count += 1; s.cont_and_stor.push(pos); }
            _ => {}
        }
        if o.struct_type == "road" {
            s.road_blocked.insert(pos);
        } else if o.struct_type != "container" && !(o.struct_type == "rampart" && o.mine && o.kind != "constructionSite") {
            s.occupied.insert(pos);
            s.site_blocked.insert(pos);
            s.road_blocked.insert(pos);
        } else {
            s.site_blocked.insert(pos);
        }
    }
    s
}

pub fn cleanup_stale_sites<'a>(
    all_sites: &'a [ObjInfo],
    site_prog: &mut BTreeMap<String, (f64, u64)>,
    dead_sites: &mut BTreeMap<(RoomIdx, u8, u8), u64>,
    now: u64,
    ib: &mut IntentBuilder,
) -> Vec<&'a ObjInfo> {
    dead_sites.retain(|_, &mut exp| exp > now);
    let mut alive = BTreeSet::new();
    let mut kept = Vec::new();
    for si in all_sites {
        let p = si.progress;
        let prev = site_prog.get(&si.id).copied();
        match prev {
            Some((pp, _)) if (pp - p).abs() < 1e-9 => {
                let (_, pt) = prev.unwrap();
                if now.saturating_sub(pt) >= 1500 {
                    dead_sites.insert((si.room, si.x, si.y), now + 4000);
                    ib.remove_construction_site(si.room, &si.id);
                    site_prog.remove(&si.id);
                    continue;
                }
            }
            _ => { site_prog.insert(si.id.clone(), (p, now)); }
        }
        alive.insert(si.id.clone());
        kept.push(si);
    }
    site_prog.retain(|k, _| alive.contains(k));
    kept
}

fn select_spatial_placement(
    sim: &SimWorld,
    room: RoomIdx,
    kind: &str,
    weights: &[f64; 7],
    spawn_xy: (u8, u8),
    sources: &[(u8, u8)],
    ctrl_xy: Option<(u8, u8)>,
    ctrl_mine: bool,
    scan: &RoomInfraScan,
    req_adj: Option<(u8, u8)>,
    dead_sites: &BTreeMap<(RoomIdx, u8, u8), u64>,
    now: u64,
) -> Option<(u8, u8)> {
    let t = sim.world.terrain.get(room);
    let checker = SafetyChecker::new(sim, room, spawn_xy, sources, &scan.occupied);
    let mut cands: Vec<(f64, u8, u8)> = Vec::new();
    for y in 3..=46u8 {
        for x in 3..=46u8 {
            if let Some((ax, ay)) = req_adj { if cheb(x, y, ax, ay) != 1 { continue; } }
            if kind == "container" {
                let near_src = sources.iter().any(|&(sx, sy)| cheb(x, y, sx, sy) <= 1);
                let near_ctrl = ctrl_mine && ctrl_xy.is_some_and(|(cx, cy)| cheb(x, y, cx, cy) <= 3);
                if !near_src && !near_ctrl { continue; }
            }
            if dead_sites.get(&(room, x, y)).is_some_and(|&exp| exp > now) { continue; }
            if t.is_wall(x, y) || scan.site_blocked.contains(&(x, y)) { continue; }
            if sources.contains(&(x, y)) || ctrl_xy == Some((x, y)) || (x, y) == spawn_xy { continue; }
            let d_sp = cheb(x, y, spawn_xy.0, spawn_xy.1) as f64;
            let d_src = sources.iter().map(|&(sx, sy)| cheb(x, y, sx, sy)).min().unwrap_or(25) as f64;
            let d_ctrl = ctrl_xy.map_or(25.0, |(cx, cy)| cheb(x, y, cx, cy) as f64);
            let d_cont = scan.cont_and_stor.iter().map(|&(cx, cy)| cheb(x, y, cx, cy)).min().unwrap_or(8) as f64;
            let parity = if ((x + y) & 1) == ((spawn_xy.0 + spawn_xy.1) & 1) { 1.0 } else { 0.0 };
            let swamp = if t.is_swamp(x, y) { 1.0 } else { 0.0 };
            let feats = [-d_sp / 25.0, -d_src / 25.0, if d_src == 1.0 { 1.0 } else { 0.0 }, -d_ctrl / 25.0, if d_ctrl <= 3.0 { 1.0 } else { 0.0 }, (d_cont / 8.0).min(1.0), parity - swamp * 0.5];
            cands.push((GenomeV4::score_spatial_field(weights, &feats), x, y));
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    for &(_, x, y) in &cands {
        if checker.is_safe((x, y)) { return Some((x, y)); }
    }
    None
}

pub struct RemoteInfraInfo<'a> {
    pub room: RoomIdx,
    pub room_name: &'a str,
    pub sources: &'a [ObjInfo],
    pub ctrl: Option<&'a ObjInfo>,
    pub structs: &'a [ObjInfo],
    pub has_own_creep: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn run_infra_step(
    sim: &SimWorld,
    spawn: &ObjInfo,
    home_sources: &[ObjInfo],
    ctrl: &ObjInfo,
    home_structs: &[ObjInfo],
    all_sites: &[ObjInfo],
    genome: &GenomeV4,
    infra_out: &[f64; 5],
    heat: &BTreeMap<RoomIdx, BTreeMap<(u8, u8), f64>>,
    heat_excl: &BTreeMap<RoomIdx, BTreeSet<(u8, u8)>>,
    site_prog: &mut BTreeMap<String, (f64, u64)>,
    dead_sites: &mut BTreeMap<(RoomIdx, u8, u8), u64>,
    remote_infos: &[RemoteInfraInfo<'_>],
    ib: &mut IntentBuilder,
) -> (u64, u64, u64, u64) {
    let rcl = ctrl.level as usize;
    if rcl < 2 { return (0, 0, 0, 0); }
    let now = sim.world.time;
    let kept = cleanup_stale_sites(all_sites, site_prog, dead_sites, now, ib);
    let ext_or_stor_sites = kept.iter().filter(|s| s.struct_type == "extension" || s.struct_type == "storage").count();
    let cont_sites = kept.iter().filter(|s| s.struct_type == "container").count();
    let road_sites = kept.iter().filter(|s| s.struct_type == "road").count();
    let home_sites_owned: Vec<ObjInfo> = kept.iter().filter(|s| s.room == sim.room_idx).map(|&s| s.clone()).collect();
    let hs = scan_room_infra(home_structs, &home_sites_owned);
    let lim = |st: StructureType| C::controller_structures(st, rcl).unwrap_or(0) as usize;
    let home_src_xy: Vec<(u8, u8)> = home_sources.iter().map(|s| (s.x, s.y)).collect();
    let home_cont_cap = lim(StructureType::Container).min(home_sources.len() + 1);
    let home_src_missing_cont = home_src_xy.iter().any(|&(sx, sy)| !hs.cont_and_stor.iter().any(|&(cx, cy)| cheb(sx, sy, cx, cy) <= 1));

    let mut rem_cont: Option<(&RemoteInfraInfo<'_>, RoomInfraScan, (u8, u8))> = None;
    if !home_src_missing_cont {
        for ri in remote_infos {
            if !ri.has_own_creep { continue; }
            let rsites: Vec<ObjInfo> = kept.iter().filter(|s| s.room == ri.room).map(|&s| s.clone()).collect();
            let rs = scan_room_infra(ri.structs, &rsites);
            if let Some(src) = ri.sources.iter().find(|s| !rs.cont_and_stor.iter().any(|&(cx, cy)| cheb(s.x, s.y, cx, cy) <= 1)) {
                rem_cont = Some((ri, rs, (src.x, src.y)));
                break;
            }
        }
    }

    let can_build = [
        true,
        ext_or_stor_sites < 2 && hs.ext_count < lim(StructureType::Extension),
        cont_sites < 1 && (hs.cont_count < home_cont_cap || rem_cont.is_some()),
        ext_or_stor_sites < 2 && hs.stor_count < lim(StructureType::Storage),
        road_sites < 4,
    ];
    let mut best_a = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for i in 0..5 {
        if can_build[i] && infra_out[i] > best_v { best_v = infra_out[i]; best_a = i; }
    }
    if can_build[1] && ext_or_stor_sites == 0 && (best_a == 2 || best_a == 4) { best_a = 1; }
    if best_a == 0 { return (0, 0, 0, 0); }

    if best_a == 4 {
        let min_h = genome.scalars.road_heat_threshold.max(6) as f64;
        let mut pooled: Vec<(f64, RoomIdx, String, u8, u8)> = Vec::new();
        let push_room = |r: RoomIdx, rname: &str, structs: &[ObjInfo], sites_r: &[ObjInfo], out: &mut Vec<_>| {
            let Some(bucket) = heat.get(&r) else { return };
            let t = sim.world.terrain.get(r);
            let st = scan_room_infra(structs, sites_r);
            let excl = heat_excl.get(&r);
            let mut items: Vec<(f64, u8, u8)> = bucket.iter()
                .filter(|&(&(x, y), &h)| h >= min_h && x > 0 && x < 49 && y > 0 && y < 49 && !t.is_wall(x, y) && !st.road_blocked.contains(&(x, y)) && !excl.is_some_and(|e| e.contains(&(x, y))))
                .map(|(&(x, y), &h)| (h, x, y)).collect();
            items.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            for (h, x, y) in items.into_iter().take(4) { out.push((h, r, rname.to_string(), x, y)); }
        };
        push_room(sim.room_idx, &sim.room_name, home_structs, &home_sites_owned, &mut pooled);
        for ri in remote_infos {
            let rsites: Vec<ObjInfo> = kept.iter().filter(|s| s.room == ri.room).map(|&s| s.clone()).collect();
            push_room(ri.room, ri.room_name, ri.structs, &rsites, &mut pooled);
        }
        pooled.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)).then(a.4.cmp(&b.4)));
        let cap = 2usize.min(4 - road_sites);
        let mut placed = 0u64;
        for (_, r, rn, x, y) in pooled.into_iter().take(cap) {
            ib.create_construction_site(r, &rn, x, y, "road");
            placed += 1;
        }
        return (0, 0, 0, placed);
    }

    if best_a == 2 && !home_src_missing_cont {
        if let Some((ri, rs, src_xy)) = rem_cont {
            let rsrc_xy: Vec<(u8, u8)> = ri.sources.iter().map(|s| (s.x, s.y)).collect();
            let sp = ri.ctrl.map_or(src_xy, |c| (c.x, c.y));
            if let Some((x, y)) = select_spatial_placement(sim, ri.room, "container", &genome.field_container, sp, &rsrc_xy, ri.ctrl.map(|c| (c.x, c.y)), false, &rs, Some(src_xy), dead_sites, now) {
                ib.create_construction_site(ri.room, ri.room_name, x, y, "container");
                return (0, 1, 0, 0);
            }
            return (0, 0, 0, 0);
        }
    }

    let (kind, fw) = match best_a {
        1 => ("extension", &genome.field_ext),
        2 => ("container", &genome.field_container),
        _ => ("storage", &genome.field_storage),
    };
    if let Some((x, y)) = select_spatial_placement(sim, sim.room_idx, kind, fw, (spawn.x, spawn.y), &home_src_xy, Some((ctrl.x, ctrl.y)), true, &hs, None, dead_sites, now) {
        ib.create_construction_site(sim.room_idx, &sim.room_name, x, y, kind);
        return match best_a { 1 => (1, 0, 0, 0), 2 => (0, 1, 0, 0), _ => (0, 0, 1, 0) };
    }
    (0, 0, 0, 0)
}
