#![allow(dead_code)]
//! Zero-JSON native `krebs::engine::intents::UserIntents` builders for all `evo-v4` actions.

use engine::atom;
use engine::doc::{Atom, Obj, Val};
use engine::intents::UserIntents;
use engine::world::RoomIdx;
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Default)]
pub struct IntentBuilder {
    rooms: BTreeMap<RoomIdx, Vec<(Box<str>, Obj)>>,
    count: u32,
}

impl IntentBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    fn push_obj(&mut self, room: RoomIdx, obj_id: &str, name: Atom, payload: Val) {
        let list = self.rooms.entry(room).or_default();
        if let Some((_, obj)) = list.iter_mut().find(|(id, _)| id.as_ref() == obj_id) {
            obj.set(name, payload);
        } else {
            let mut obj = Obj::new();
            obj.set(name, payload);
            list.push((obj_id.into(), obj));
        }
        self.count += 1;
    }

    fn push_room_arr(&mut self, room: RoomIdx, key: Atom, item: Val) {
        let list = self.rooms.entry(room).or_default();
        if let Some((_, obj)) = list.iter_mut().find(|(id, _)| id.as_ref() == "room") {
            if let Some(Val::Arr(arr)) = obj.get_mut(key) {
                arr.push(item);
            } else {
                obj.set(key, Val::Arr(vec![item]));
            }
        } else {
            let mut obj = Obj::new();
            obj.set(key, Val::Arr(vec![item]));
            list.push(("room".into(), obj));
        }
        self.count += 1;
    }

    pub fn spawn_creep_dirs(&mut self, room: RoomIdx, spawn_id: &str, name: &str, body: &[&str], dirs: Option<&[u32]>) {
        let mut p = Obj::new();
        p.set(atom!("name"), Val::Str(Arc::from(name)));
        p.set(atom!("body"), Val::Arr(body.iter().map(|&pt| Val::Str(Arc::from(pt))).collect()));
        if let Some(d) = dirs {
            if !d.is_empty() {
                p.set(atom!("directions"), Val::Arr(d.iter().map(|&c| Val::Num(c as f64)).collect()));
            }
        }
        self.push_obj(room, spawn_id, atom!("createCreep"), Val::Obj(p));
    }

    pub fn renew_creep(&mut self, room: RoomIdx, spawn_id: &str, creep_id: &str) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(creep_id)));
        self.push_obj(room, spawn_id, atom!("renewCreep"), Val::Obj(p));
    }

    pub fn move_dir(&mut self, room: RoomIdx, creep_id: &str, dir: u32) {
        let mut p = Obj::new();
        p.set(atom!("direction"), Val::Num(dir as f64));
        self.push_obj(room, creep_id, atom!("move"), Val::Obj(p));
    }

    pub fn move_to_creep(&mut self, room: RoomIdx, creep_id: &str, tug_id: &str) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(tug_id)));
        self.push_obj(room, creep_id, atom!("move"), Val::Obj(p));
    }

    pub fn pull(&mut self, room: RoomIdx, tug_id: &str, passenger_id: &str) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(passenger_id)));
        self.push_obj(room, tug_id, atom!("pull"), Val::Obj(p));
    }

    pub fn harvest(&mut self, room: RoomIdx, creep_id: &str, target_id: &str) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(target_id)));
        self.push_obj(room, creep_id, atom!("harvest"), Val::Obj(p));
    }

    pub fn build(&mut self, room: RoomIdx, creep_id: &str, site_id: &str, x: u8, y: u8) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(site_id)));
        p.set(atom!("x"), Val::Num(x as f64));
        p.set(atom!("y"), Val::Num(y as f64));
        self.push_obj(room, creep_id, atom!("build"), Val::Obj(p));
    }

    pub fn repair(&mut self, room: RoomIdx, creep_id: &str, target_id: &str) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(target_id)));
        self.push_obj(room, creep_id, atom!("repair"), Val::Obj(p));
    }

    pub fn upgrade_controller(&mut self, room: RoomIdx, creep_id: &str, ctrl_id: &str) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(ctrl_id)));
        self.push_obj(room, creep_id, atom!("upgradeController"), Val::Obj(p));
    }

    pub fn reserve_controller(&mut self, room: RoomIdx, creep_id: &str, ctrl_id: &str) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(ctrl_id)));
        self.push_obj(room, creep_id, atom!("reserveController"), Val::Obj(p));
    }

    pub fn transfer_energy(&mut self, room: RoomIdx, creep_id: &str, target_id: &str, amount: f64) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(target_id)));
        p.set(atom!("resourceType"), Val::Str(Arc::from("energy")));
        p.set(atom!("amount"), Val::Num(amount));
        self.push_obj(room, creep_id, atom!("transfer"), Val::Obj(p));
    }

    pub fn withdraw_energy(&mut self, room: RoomIdx, creep_id: &str, target_id: &str, amount: f64) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(target_id)));
        p.set(atom!("resourceType"), Val::Str(Arc::from("energy")));
        p.set(atom!("amount"), Val::Num(amount));
        self.push_obj(room, creep_id, atom!("withdraw"), Val::Obj(p));
    }

    pub fn pickup(&mut self, room: RoomIdx, creep_id: &str, target_id: &str) {
        let mut p = Obj::new();
        p.set(atom!("id"), Val::Str(Arc::from(target_id)));
        self.push_obj(room, creep_id, atom!("pickup"), Val::Obj(p));
    }

    pub fn drop_energy(&mut self, room: RoomIdx, creep_id: &str, amount: f64) {
        let mut p = Obj::new();
        p.set(atom!("resourceType"), Val::Str(Arc::from("energy")));
        p.set(atom!("amount"), Val::Num(amount));
        self.push_obj(room, creep_id, atom!("drop"), Val::Obj(p));
    }

    pub fn create_construction_site(&mut self, room: RoomIdx, room_name: &str, x: u8, y: u8, structure_type: &str) {
        let mut site = Obj::new();
        site.set(atom!("x"), Val::Num(x as f64));
        site.set(atom!("y"), Val::Num(y as f64));
        site.set(atom!("structureType"), Val::Str(Arc::from(structure_type)));
        site.set(atom!("roomName"), Val::Str(Arc::from(room_name)));
        self.push_room_arr(room, atom!("createConstructionSite"), Val::Obj(site));
    }

    pub fn remove_construction_site(&mut self, room: RoomIdx, site_id: &str) {
        let mut item = Obj::new();
        item.set(atom!("id"), Val::Str(Arc::from(site_id)));
        self.push_room_arr(room, atom!("removeConstructionSite"), Val::Obj(item));
    }

    pub fn build_intents(self) -> UserIntents {
        UserIntents {
            rooms: self.rooms.into_iter().collect(),
            global: None,
            notify: Vec::new(),
            count: self.count,
        }
    }
}

#[inline]
pub fn direction_between(x1: u8, y1: u8, x2: u8, y2: u8) -> Option<u32> {
    let dx = (x2 as i32 - x1 as i32).signum();
    let dy = (y2 as i32 - y1 as i32).signum();
    match (dx, dy) {
        (0, -1) => Some(1),
        (1, -1) => Some(2),
        (1, 0) => Some(3),
        (1, 1) => Some(4),
        (0, 1) => Some(5),
        (-1, 1) => Some(6),
        (-1, 0) => Some(7),
        (-1, -1) => Some(8),
        _ => None,
    }
}

pub const DIRS8: [(i32, i32, u32); 8] = [
    (0, -1, 1), (1, -1, 2), (1, 0, 3), (1, 1, 4),
    (0, 1, 5), (-1, 1, 6), (-1, 0, 7), (-1, -1, 8),
];
