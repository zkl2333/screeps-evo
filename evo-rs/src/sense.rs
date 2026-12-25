//! Direct zero-JSON room state sensing from `krebs::engine::world::World`.

use crate::world::SimWorld;
use engine::atom;
use engine::doc::{DocRef, Val};
use engine::world::RoomIdx;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct ObjInfo {
    pub id: String,
    pub x: u8,
    pub y: u8,
    pub energy: f64,
    pub cap: f64,
    pub progress: f64,
    pub level: u32,
    pub ttl: f64,
    pub fatigue: f64,
    pub spawning: bool,
    pub work_parts: usize,
    pub carry_parts: usize,
}

pub struct RoomSnap {
    pub sources: Vec<ObjInfo>,
    pub ctrl: Option<ObjInfo>,
    pub spawns: Vec<ObjInfo>,
    pub exts: Vec<ObjInfo>,
    pub sites: Vec<ObjInfo>,
    pub drops: Vec<ObjInfo>,
    pub creeps: Vec<ObjInfo>,
    pub occupied: BTreeSet<(u8, u8)>,
    pub ext_built: usize,
    pub energy_avail: u64,
    pub energy_cap: u64,
}

fn read_store_energy(d: &DocRef) -> (f64, f64) {
    let e = d
        .obj
        .get(atom!("store"))
        .and_then(|v| match v {
            Val::Obj(o) => o.get(atom!("energy")).and_then(Val::as_f64),
            _ => None,
        })
        .unwrap_or(0.0);
    let cap = d
        .obj
        .get(atom!("storeCapacityResource"))
        .and_then(|v| match v {
            Val::Obj(o) => o.get(atom!("energy")).and_then(Val::as_f64),
            _ => None,
        })
        .or_else(|| d.obj.get(atom!("storeCapacity")).and_then(Val::as_f64))
        .unwrap_or(0.0);
    (e, cap)
}

fn count_body_parts(d: &DocRef) -> (usize, usize) {
    let mut work = 0usize;
    let mut carry = 0usize;
    if let Some(Val::Arr(parts)) = d.obj.get(atom!("body")) {
        for p in parts {
            let t = match p {
                Val::Obj(o) => o.get(atom!("type")).and_then(Val::as_str),
                Val::Str(s) => Some(s.as_ref()),
                _ => None,
            };
            match t {
                Some("work") => work += 1,
                Some("carry") => carry += 1,
                _ => {}
            }
        }
    }
    (work, carry)
}

pub fn read_room(sim: &SimWorld, room_idx: RoomIdx) -> RoomSnap {
    let mut snap = RoomSnap {
        sources: Vec::new(),
        ctrl: None,
        spawns: Vec::new(),
        exts: Vec::new(),
        sites: Vec::new(),
        drops: Vec::new(),
        creeps: Vec::new(),
        occupied: BTreeSet::new(),
        ext_built: 0,
        energy_avail: 0,
        energy_cap: 0,
    };
    let uid = sim.user_id.as_str();
    for d in sim.world.rooms[room_idx as usize].objects.iter() {
        let Some(kind) = d.obj.get(atom!("type")).and_then(Val::as_str) else { continue };
        let x = d.obj.get(atom!("x")).and_then(Val::as_f64).unwrap_or(0.0) as u8;
        let y = d.obj.get(atom!("y")).and_then(Val::as_f64).unwrap_or(0.0) as u8;
        let mine = d.obj.get(atom!("user")).and_then(Val::as_str) == Some(uid);
        let (store_e, cap) = read_store_energy(d);
        let energy = if kind == "source" || kind == "energy" {
            d.obj.get(atom!("energy")).and_then(Val::as_f64).unwrap_or(0.0)
        } else {
            store_e
        };
        let (work_parts, carry_parts) = if kind == "creep" { count_body_parts(d) } else { (0, 0) };
        let info = ObjInfo {
            id: d.id().as_str().to_string(),
            x,
            y,
            energy,
            cap,
            progress: d.obj.get(atom!("progress")).and_then(Val::as_f64).unwrap_or(0.0),
            level: d.obj.get(atom!("level")).and_then(Val::as_f64).unwrap_or(0.0) as u32,
            ttl: d.obj.get(atom!("ticksToLive")).and_then(Val::as_f64).unwrap_or(1500.0),
            fatigue: d.obj.get(atom!("fatigue")).and_then(Val::as_f64).unwrap_or(0.0),
            spawning: matches!(d.obj.get(atom!("spawning")), Some(Val::Bool(true)) | Some(Val::Obj(_))),
            work_parts,
            carry_parts,
        };
        if matches!(kind, "source" | "spawn" | "extension" | "controller" | "mineral" | "constructionSite") {
            snap.occupied.insert((x, y));
        }
        match kind {
            "source" => snap.sources.push(info),
            "controller" => snap.ctrl = Some(info),
            "spawn" if mine => {
                snap.energy_avail += energy as u64;
                snap.energy_cap += cap as u64;
                snap.spawns.push(info);
            }
            "extension" if mine => {
                snap.ext_built += 1;
                snap.energy_avail += energy as u64;
                snap.energy_cap += cap as u64;
                snap.exts.push(info);
            }
            "constructionSite" if mine => snap.sites.push(info),
            "energy" => snap.drops.push(info),
            "creep" if mine => snap.creeps.push(info),
            _ => {}
        }
    }
    snap.sources.sort_by(|a, b| a.id.cmp(&b.id));
    snap.spawns.sort_by(|a, b| a.id.cmp(&b.id));
    snap.exts.sort_by(|a, b| a.id.cmp(&b.id));
    snap.sites.sort_by(|a, b| a.id.cmp(&b.id));
    snap.drops.sort_by(|a, b| a.id.cmp(&b.id));
    snap.creeps.sort_by(|a, b| a.id.cmp(&b.id));
    snap
}

pub fn count_remote_sources(sim: &SimWorld) -> usize {
    let mut n = 0usize;
    for &adj in &sim.adj_rooms {
        for d in sim.world.rooms[adj as usize].objects.iter() {
            if d.obj.get(atom!("type")).and_then(Val::as_str) == Some("source") {
                n += 1;
            }
        }
    }
    n
}

#[inline]
pub fn cheb(x1: u8, y1: u8, x2: u8, y2: u8) -> u8 {
    x1.abs_diff(x2).max(y1.abs_diff(y2))
}

#[inline]
pub fn fnv_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}
