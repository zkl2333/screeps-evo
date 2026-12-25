#![allow(dead_code)]
//! Zero-JSON native `krebs::engine::intents::UserIntents` builders.

use engine::atom;
use engine::doc::{Obj, Val};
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

    fn push_obj_intent(&mut self, room: RoomIdx, obj_id: &str, name: engine::doc::Atom, payload: Val) {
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

    pub fn spawn_creep(&mut self, room: RoomIdx, spawn_id: &str, name: &str, body: &[&str]) {
        let mut payload = Obj::new();
        payload.set(atom!("name"), Val::Str(Arc::from(name)));
        let parts = body.iter().map(|&p| Val::Str(Arc::from(p))).collect();
        payload.set(atom!("body"), Val::Arr(parts));
        self.push_obj_intent(room, spawn_id, atom!("createCreep"), Val::Obj(payload));
    }

    pub fn move_dir(&mut self, room: RoomIdx, creep_id: &str, dir: u32) {
        let mut payload = Obj::new();
        payload.set(atom!("direction"), Val::Num(dir as f64));
        self.push_obj_intent(room, creep_id, atom!("move"), Val::Obj(payload));
    }

    pub fn harvest(&mut self, room: RoomIdx, creep_id: &str, target_id: &str) {
        let mut payload = Obj::new();
        payload.set(atom!("id"), Val::Str(Arc::from(target_id)));
        self.push_obj_intent(room, creep_id, atom!("harvest"), Val::Obj(payload));
    }

    pub fn transfer_energy(&mut self, room: RoomIdx, creep_id: &str, target_id: &str, amount: f64) {
        let mut payload = Obj::new();
        payload.set(atom!("id"), Val::Str(Arc::from(target_id)));
        payload.set(atom!("resourceType"), Val::Str(Arc::from("energy")));
        payload.set(atom!("amount"), Val::Num(amount));
        self.push_obj_intent(room, creep_id, atom!("transfer"), Val::Obj(payload));
    }

    pub fn withdraw_energy(&mut self, room: RoomIdx, creep_id: &str, target_id: &str, amount: f64) {
        let mut payload = Obj::new();
        payload.set(atom!("id"), Val::Str(Arc::from(target_id)));
        payload.set(atom!("resourceType"), Val::Str(Arc::from("energy")));
        payload.set(atom!("amount"), Val::Num(amount));
        self.push_obj_intent(room, creep_id, atom!("withdraw"), Val::Obj(payload));
    }

    pub fn pickup(&mut self, room: RoomIdx, creep_id: &str, target_id: &str) {
        let mut payload = Obj::new();
        payload.set(atom!("id"), Val::Str(Arc::from(target_id)));
        self.push_obj_intent(room, creep_id, atom!("pickup"), Val::Obj(payload));
    }

    pub fn build(&mut self, room: RoomIdx, creep_id: &str, site_id: &str, x: u8, y: u8) {
        let mut payload = Obj::new();
        payload.set(atom!("id"), Val::Str(Arc::from(site_id)));
        payload.set(atom!("x"), Val::Num(x as f64));
        payload.set(atom!("y"), Val::Num(y as f64));
        self.push_obj_intent(room, creep_id, atom!("build"), Val::Obj(payload));
    }

    pub fn upgrade_controller(&mut self, room: RoomIdx, creep_id: &str, ctrl_id: &str) {
        let mut payload = Obj::new();
        payload.set(atom!("id"), Val::Str(Arc::from(ctrl_id)));
        self.push_obj_intent(room, creep_id, atom!("upgradeController"), Val::Obj(payload));
    }

    pub fn create_construction_site(
        &mut self,
        room: RoomIdx,
        room_name: &str,
        x: u8,
        y: u8,
        structure_type: &str,
    ) {
        let mut site = Obj::new();
        site.set(atom!("x"), Val::Num(x as f64));
        site.set(atom!("y"), Val::Num(y as f64));
        site.set(atom!("structureType"), Val::Str(Arc::from(structure_type)));
        site.set(atom!("roomName"), Val::Str(Arc::from(room_name)));

        let list = self.rooms.entry(room).or_default();
        if let Some((_, obj)) = list.iter_mut().find(|(id, _)| id.as_ref() == "room") {
            if let Some(Val::Arr(arr)) = obj.get_mut(atom!("createConstructionSite")) {
                arr.push(Val::Obj(site));
            } else {
                obj.set(atom!("createConstructionSite"), Val::Arr(vec![Val::Obj(site)]));
            }
        } else {
            let mut obj = Obj::new();
            obj.set(atom!("createConstructionSite"), Val::Arr(vec![Val::Obj(site)]));
            list.push(("room".into(), obj));
        }
        self.count += 1;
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

/// Exact Screeps direction code (1 = TOP .. 8 = TOP_LEFT) for adjacent or delta steps.
#[inline]
pub fn direction_between(x1: u8, y1: u8, x2: u8, y2: u8) -> Option<u32> {
    let dx = x2 as i32 - x1 as i32;
    let dy = y2 as i32 - y1 as i32;
    match (dx.signum(), dy.signum()) {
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
