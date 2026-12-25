#![allow(dead_code)]
//! Direct zero-JSON room state sensing, creep stats, cross-room intel ledger, and coordinate helpers.

use crate::world::SimWorld;
use engine::atom;
use engine::constants as C;
use engine::doc::{DocRef, Val};
use engine::world::RoomIdx;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub struct ObjInfo {
    pub id: String,
    pub room: RoomIdx,
    pub room_name: String,
    pub kind: String,
    pub x: u8,
    pub y: u8,
    pub energy: f64,
    pub cap: f64,
    pub hits: f64,
    pub hits_max: f64,
    pub progress: f64,
    pub progress_total: f64,
    pub level: u32,
    pub ttl: f64,
    pub regen_ticks: f64,
    pub downgrade_ticks: f64,
    pub fatigue: f64,
    pub spawning: bool,
    pub mine: bool,
    pub owned_by_other: bool,
    pub res_mine: bool,
    pub res_other: bool,
    pub res_ticks: f64,
    pub struct_type: String,
    pub work: usize,
    pub carry: usize,
    pub move_p: usize,
    pub claim: usize,
    pub has_attack: bool,
    pub owner_name: Option<String>,
}

impl ObjInfo {
    #[inline]
    pub fn energy_free(&self) -> f64 {
        (self.cap - self.energy).max(0.0)
    }

    #[inline]
    pub fn is_immobile(&self) -> bool {
        self.move_p == 0
    }

    #[inline]
    pub fn body_cost(&self) -> i64 {
        self.work as i64 * 100 + self.carry as i64 * 50 + self.move_p as i64 * 50 + self.claim as i64 * 600
    }

    #[inline]
    pub fn energy_ratio(&self) -> f64 {
        if self.cap > 0.0 { (self.energy / self.cap).clamp(0.0, 1.0) } else { 0.0 }
    }

    #[inline]
    pub fn pure_claim(&self) -> bool {
        self.claim > 0 && self.work == 0 && self.carry == 0
    }
}

pub struct RoomSnap {
    pub room: RoomIdx,
    pub room_name: String,
    pub sources: Vec<ObjInfo>,
    pub ctrl: Option<ObjInfo>,
    pub spawns: Vec<ObjInfo>,
    pub structs: Vec<ObjInfo>,
    pub sites: Vec<ObjInfo>,
    pub drops: Vec<ObjInfo>,
    pub tombs: Vec<ObjInfo>,
    pub ruins: Vec<ObjInfo>,
    pub creeps: Vec<ObjInfo>,
    pub hostiles: Vec<ObjInfo>,
    pub has_keeper_lair: bool,
    pub energy_avail: i64,
    pub energy_cap: i64,
}

fn read_store_energy(d: &DocRef, kind: &str) -> (f64, f64) {
    let e = d.obj.get(atom!("store"))
        .and_then(|v| match v { Val::Obj(o) => o.get(atom!("energy")).and_then(Val::as_f64), _ => None })
        .unwrap_or(0.0);
    let cap = d.obj.get(atom!("storeCapacityResource"))
        .and_then(|v| match v { Val::Obj(o) => o.get(atom!("energy")).and_then(Val::as_f64), _ => None })
        .or_else(|| d.obj.get(atom!("storeCapacity")).and_then(Val::as_f64))
        .unwrap_or_else(|| match kind {
            "spawn" => C::SPAWN_ENERGY_CAPACITY as f64,
            "extension" => 50.0,
            "container" => C::CONTAINER_CAPACITY as f64,
            "storage" => C::STORAGE_CAPACITY as f64,
            _ => 0.0,
        });
    (e, cap)
}

fn count_parts(d: &DocRef) -> (usize, usize, usize, usize, bool) {
    let (mut w, mut c, mut m, mut k, mut atk) = (0, 0, 0, 0, false);
    if let Some(Val::Arr(parts)) = d.obj.get(atom!("body")) {
        for p in parts {
            let t = match p {
                Val::Obj(o) => o.get(atom!("type")).and_then(Val::as_str),
                Val::Str(s) => Some(s.as_ref()),
                _ => None,
            };
            match t {
                Some("work") => w += 1,
                Some("carry") => c += 1,
                Some("move") => m += 1,
                Some("claim") => k += 1,
                Some("attack") | Some("ranged_attack") => atk = true,
                _ => {}
            }
        }
    }
    (w, c, m, k, atk)
}

fn is_structure_kind(kind: &str) -> bool {
    matches!(
        kind,
        "spawn" | "extension" | "road" | "constructedWall" | "rampart" | "container"
            | "storage" | "tower" | "link" | "observer" | "extractor" | "lab"
            | "terminal" | "nuker" | "powerSpawn" | "factory" | "invaderCore" | "keeperLair"
    )
}

pub fn read_room(sim: &SimWorld, room_idx: RoomIdx) -> RoomSnap {
    let room_name = sim.world.meta.rooms[room_idx as usize].name.to_string();
    let uid = sim.user_id.as_str();
    let gt = sim.world.time as f64;
    let mut snap = RoomSnap {
        room: room_idx,
        room_name: room_name.clone(),
        sources: Vec::new(),
        ctrl: None,
        spawns: Vec::new(),
        structs: Vec::new(),
        sites: Vec::new(),
        drops: Vec::new(),
        tombs: Vec::new(),
        ruins: Vec::new(),
        creeps: Vec::new(),
        hostiles: Vec::new(),
        has_keeper_lair: false,
        energy_avail: 0,
        energy_cap: 0,
    };

    for d in sim.world.rooms[room_idx as usize].objects.iter() {
        let Some(kind) = d.obj.get(atom!("type")).and_then(Val::as_str) else { continue };
        if kind == "keeperLair" { snap.has_keeper_lair = true; }
        let x = d.obj.get(atom!("x")).and_then(Val::as_f64).unwrap_or(0.0) as u8;
        let y = d.obj.get(atom!("y")).and_then(Val::as_f64).unwrap_or(0.0) as u8;
        let user_str = d.obj.get(atom!("user")).and_then(Val::as_str);
        let mine = user_str == Some(uid);
        let owned_by_other = user_str.is_some() && !mine;
        let (store_e, cap) = read_store_energy(d, kind);
        let energy = if kind == "source" || kind == "energy" {
            d.obj.get(atom!("energy")).and_then(Val::as_f64).unwrap_or(0.0)
        } else {
            store_e
        };
        let (work, carry, move_p, claim, has_attack) = if kind == "creep" { count_parts(d) } else { (0, 0, 0, 0, false) };
        let ttl = d.obj.get(atom!("ageTime")).and_then(Val::as_f64).map(|a| (a - gt).max(0.0)).unwrap_or(1500.0);
        let regen_ticks = d.obj.get(atom!("nextRegenerationTime")).and_then(Val::as_f64).map(|r| (r - gt).max(0.0)).unwrap_or(999.0);
        let downgrade_ticks = d.obj.get(atom!("downgradeTime")).and_then(Val::as_f64).map(|t| (t - gt).max(0.0)).unwrap_or(99_999.0);
        let (res_mine, res_other, res_ticks) = match d.obj.get(atom!("reservation")) {
            Some(Val::Obj(o)) => {
                let ru = o.get(atom!("user")).and_then(Val::as_str);
                let end = o.get(atom!("endTime")).and_then(Val::as_f64).unwrap_or(0.0);
                (ru == Some(uid), ru.is_some() && ru != Some(uid), (end - gt).max(0.0))
            }
            _ => (false, false, 0.0),
        };
        let level = d.obj.get(atom!("level")).and_then(Val::as_f64).unwrap_or(0.0) as u32;
        let progress_total = if kind == "controller" {
            C::CONTROLLER_LEVELS.get(level as usize).copied().flatten().unwrap_or(0) as f64
        } else {
            d.obj.get(atom!("progressTotal")).and_then(Val::as_f64).unwrap_or(0.0)
        };
        let struct_type = if kind == "constructionSite" {
            d.obj.get(atom!("structureType")).and_then(Val::as_str).unwrap_or("").to_string()
        } else {
            kind.to_string()
        };
        let info = ObjInfo {
            id: d.id().as_str().to_string(),
            room: room_idx,
            room_name: room_name.clone(),
            kind: kind.to_string(),
            x, y, energy, cap,
            hits: d.obj.get(atom!("hits")).and_then(Val::as_f64).unwrap_or(0.0),
            hits_max: d.obj.get(atom!("hitsMax")).and_then(Val::as_f64).unwrap_or(0.0),
            progress: d.obj.get(atom!("progress")).and_then(Val::as_f64).unwrap_or(0.0),
            progress_total,
            level, ttl, regen_ticks, downgrade_ticks,
            fatigue: d.obj.get(atom!("fatigue")).and_then(Val::as_f64).unwrap_or(0.0),
            spawning: matches!(d.obj.get(atom!("spawning")), Some(Val::Bool(true)) | Some(Val::Obj(_))),
            mine, owned_by_other, res_mine, res_other, res_ticks,
            struct_type, work, carry, move_p, claim, has_attack,
            owner_name: user_str.map(str::to_string),
        };
        match kind {
            "source" => snap.sources.push(info),
            "controller" => snap.ctrl = Some(info),
            "energy" => snap.drops.push(info),
            "tombstone" => snap.tombs.push(info),
            "ruin" => snap.ruins.push(info),
            "constructionSite" if mine => snap.sites.push(info),
            "creep" if mine => snap.creeps.push(info),
            "creep" if !mine => snap.hostiles.push(info),
            _ if is_structure_kind(kind) => {
                if mine && matches!(kind, "spawn" | "extension") {
                    snap.energy_avail += info.energy as i64;
                    snap.energy_cap += info.cap as i64;
                }
                if mine && kind == "spawn" { snap.spawns.push(info.clone()); }
                snap.structs.push(info);
            }
            _ => {}
        }
    }
    snap.sources.sort_by(|a, b| a.id.cmp(&b.id));
    snap.spawns.sort_by(|a, b| a.id.cmp(&b.id));
    snap.structs.sort_by(|a, b| a.id.cmp(&b.id));
    snap.sites.sort_by(|a, b| a.id.cmp(&b.id));
    snap.drops.sort_by(|a, b| a.id.cmp(&b.id));
    snap.tombs.sort_by(|a, b| a.id.cmp(&b.id));
    snap.ruins.sort_by(|a, b| a.id.cmp(&b.id));
    snap.creeps.sort_by(|a, b| a.id.cmp(&b.id));
    snap
}

#[derive(Clone, Debug)]
pub struct IntelSource {
    pub id: String,
    pub x: u8,
    pub y: u8,
    pub open_adj: u32,
}

#[derive(Clone, Debug)]
pub struct IntelCtrl {
    pub id: String,
    pub x: u8,
    pub y: u8,
    pub mine: bool,
}

#[derive(Clone, Debug)]
pub struct RoomIntel {
    pub room: RoomIdx,
    pub name: String,
    pub seen: bool,
    pub safe: bool,
    pub perm_unsafe: bool,
    pub hostile_until: u64,
    pub sources: Vec<IntelSource>,
    pub src_cont_map: BTreeMap<String, (u8, u8)>,
    pub ctrl: Option<IntelCtrl>,
    pub res_mine: bool,
    pub res_ticks: f64,
    pub last_seen: u64,
}

impl RoomIntel {
    pub fn estimated_res_ticks(&self, now: u64) -> f64 {
        if !self.seen || !self.res_mine { return 0.0; }
        (self.res_ticks - now.saturating_sub(self.last_seen) as f64).max(0.0)
    }
}

pub struct WorldIntelSummary {
    pub visible_safe_rooms: Vec<RoomIdx>,
    pub visible_room_set: BTreeSet<RoomIdx>,
    pub unseen_exit_ratio: f64,
    pub remote_safe_sources: usize,
    pub reservable_remote_count: usize,
    pub remotes_reserved: usize,
    pub remote_unreserved_ratio: f64,
    pub remotes_seen: usize,
}

pub fn open_adj_count(sim: &SimWorld, room: RoomIdx, x: u8, y: u8) -> u32 {
    let t = sim.world.terrain.get(room);
    let mut n = 0u32;
    for dy in -1..=1i32 {
        for dx in -1..=1i32 {
            if dx == 0 && dy == 0 { continue; }
            let (nx, ny) = (x as i32 + dx, y as i32 + dy);
            if (1..=48).contains(&nx) && (1..=48).contains(&ny) && !t.is_wall(nx as u8, ny as u8) { n += 1; }
        }
    }
    n.max(1)
}

pub fn update_world_intel(
    sim: &SimWorld,
    intel: &mut BTreeMap<RoomIdx, RoomIntel>,
    visible_adj: &BTreeSet<RoomIdx>,
    now: u64,
) -> WorldIntelSummary {
    let mut vis_safe = Vec::new();
    let mut vis_set = BTreeSet::new();
    vis_set.insert(sim.room_idx);
    let (mut unseen, mut remote_safe_sources, mut reservable, mut reserved, mut unreserved, mut remotes_seen) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let exits_len = sim.adj_rooms.len();
    for &adj in &sim.adj_rooms {
        let rname = sim.world.meta.rooms[adj as usize].name.to_string();
        let e = intel.entry(adj).or_insert_with(|| RoomIntel {
            room: adj, name: rname, seen: false, safe: true, perm_unsafe: false, hostile_until: 0,
            sources: Vec::new(), src_cont_map: BTreeMap::new(), ctrl: None,
            res_mine: false, res_ticks: 0.0, last_seen: 0,
        });
        if visible_adj.contains(&adj) {
            let snap = read_room(sim, adj);
            let conts: Vec<(u8, u8)> = snap.structs.iter().filter(|s| s.struct_type == "container").map(|s| (s.x, s.y)).collect();
            e.src_cont_map.clear();
            e.sources = snap.sources.iter().map(|s| {
                if let Some(&(cx, cy)) = conts.iter().find(|&&(cx, cy)| cheb(s.x, s.y, cx, cy) <= 1) {
                    e.src_cont_map.insert(s.id.clone(), (cx, cy));
                }
                IntelSource { id: s.id.clone(), x: s.x, y: s.y, open_adj: open_adj_count(sim, adj, s.x, s.y) }
            }).collect();
            e.ctrl = snap.ctrl.as_ref().map(|c| IntelCtrl { id: c.id.clone(), x: c.x, y: c.y, mine: c.mine });
            if let Some(c) = &snap.ctrl {
                e.res_mine = c.res_mine;
                e.res_ticks = if c.res_mine { c.res_ticks } else { 0.0 };
            } else { e.res_mine = false; e.res_ticks = 0.0; }
            let ctrl_bad = snap.ctrl.as_ref().is_some_and(|c| c.owned_by_other || c.res_other);
            e.perm_unsafe = ctrl_bad || snap.has_keeper_lair;
            if snap.hostiles.iter().any(|h| h.has_attack) {
                let max_ttl = snap.hostiles.iter()
                    .filter(|h| h.has_attack)
                    .map(|h| if h.ttl.is_finite() && h.ttl > 0.0 { h.ttl.ceil() as u64 } else { 1500 })
                    .max()
                    .unwrap_or(1500)
                    .max(1);
                e.hostile_until = now.saturating_add(max_ttl);
            } else {
                e.hostile_until = 0;
            }
            e.seen = true;
            e.last_seen = now;
        }
        if !e.seen { unseen += 1; continue; }
        e.safe = !e.perm_unsafe && now >= e.hostile_until;
        if !e.safe { continue; }
        remotes_seen += 1;
        remote_safe_sources += e.sources.len();
        if visible_adj.contains(&adj) { vis_safe.push(adj); vis_set.insert(adj); }
        if let Some(c) = &e.ctrl {
            if !c.mine {
                reservable += 1;
                let est = e.estimated_res_ticks(now);
                if est > 0.0 { reserved += 1; }
                if est < 1500.0 { unreserved += 1; }
            }
        }
    }
    WorldIntelSummary {
        visible_safe_rooms: vis_safe,
        visible_room_set: vis_set,
        unseen_exit_ratio: if exits_len > 0 { unseen as f64 / exits_len as f64 } else { 0.0 },
        remote_safe_sources,
        reservable_remote_count: reservable,
        remotes_reserved: reserved,
        remote_unreserved_ratio: if reservable > 0 { unreserved as f64 / reservable as f64 } else { 0.0 },
        remotes_seen,
    }
}

#[inline]
pub fn cheb(x1: u8, y1: u8, x2: u8, y2: u8) -> u8 { x1.abs_diff(x2).max(y1.abs_diff(y2)) }

#[inline]
pub fn world_cheb(sim: &SimWorld, r1: RoomIdx, x1: u8, y1: u8, r2: RoomIdx, x2: u8, y2: u8) -> u32 {
    if r1 == r2 { return cheb(x1, y1, x2, y2) as u32; }
    let c1 = sim.world.meta.rooms[r1 as usize].xy;
    let c2 = sim.world.meta.rooms[r2 as usize].xy;
    let dx = (c1.x * 50 + x1 as i32) - (c2.x * 50 + x2 as i32);
    let dy = (c1.y * 50 + y1 as i32) - (c2.y * 50 + y2 as i32);
    dx.unsigned_abs().max(dy.unsigned_abs())
}

#[inline]
pub fn fnv_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes { *h ^= b as u64; *h = h.wrapping_mul(0x0000_0100_0000_01b3); }
}
