//! V8-free world generation, room selection, and initial bot/spawn/controller placement.

use crate::world::{env_mut, refresh_access, SimWorld, WorldMode};
use engine::atom;
use engine::coll::{self, Write};
use engine::constants as C;
use engine::doc::{Id, Obj, Val};
use engine::hooks::EngineHooks;
use engine::mapgen;
use engine::policy::{Compat, Profile, VClock};
use engine::world::{EngineConfig, EnvState, RoomIdx, World};
use std::sync::{Arc, OnceLock};
use util::json::Json;
use util::pool::Pool;

pub const FIXED_BASE_MS: i64 = 1_700_000_000_000;
pub const NOMINAL_TICK_MS: u32 = 1000;
pub const BOT_NAME: &str = "EvoBot";
pub const DEFAULT_CPU: f64 = 100.0;
pub const DEFAULT_BUCKET: f64 = 10_000.0;

fn default_hooks() -> &'static EngineHooks {
    static HOOKS: OnceLock<EngineHooks> = OnceLock::new();
    HOOKS.get_or_init(EngineHooks::default)
}

fn default_engine_config() -> EngineConfig {
    EngineConfig {
        main_loop_min_duration_ms: 0,
        main_loop_reset_interval_ms: 5000,
        cpu_max_per_tick: 500,
        cpu_bucket_size: 10_000,
        history_chunk_size: 20,
        socket_update_throttle_ms: 200,
        history: false,
        // Disable global MMO cronjobs unrelated to single-room + adjacent-remote racing;
        // keep `roomsForceUpdate` (refreshes local sources after creep withdrawal) and `genInvaders`.
        disabled_cronjobs: vec![
            "genPowerBanks".into(),
            "purgeTransactions".into(),
            "recreateNpcOrders".into(),
            "calcMarketStats".into(),
            "deletePowerCreeps".into(),
            "genDeposits".into(),
            "genStrongholds".into(),
            "expandStrongholds".into(),
        ],
    }
}

fn json_obj(j: Json) -> Obj {
    match Val::from_trusted_json(&j) {
        Val::Obj(o) => o,
        _ => Obj::new(),
    }
}

pub fn spawn_spot(w: &World, r: RoomIdx) -> Option<(u8, u8)> {
    let t = w.terrain.get(r);
    let taken: Vec<(f64, f64)> = w.rooms[r as usize]
        .objects
        .iter()
        .filter_map(|d| Some((d.obj.get(atom!("x"))?.as_f64()?, d.obj.get(atom!("y"))?.as_f64()?)))
        .collect();
    let mut best: Option<(u32, u8, u8)> = None;
    for y in 5..45u8 {
        for x in 5..45u8 {
            let free = (x - 1..=x + 1)
                .all(|xx| (y - 1..=y + 1).all(|yy| !t.is_wall(xx, yy) && !taken.contains(&(xx as f64, yy as f64))));
            let d = (x as i32 - 25).unsigned_abs() + (y as i32 - 25).unsigned_abs();
            if free && best.is_none_or(|b| d < b.0) {
                best = Some((d, x, y));
            }
        }
    }
    best.map(|(_, x, y)| (x, y))
}

fn find_home_room(w: &World) -> Option<(RoomIdx, (u8, u8))> {
    for r in 0..w.rooms.len() as RoomIdx {
        if w.meta.rooms[r as usize].removed {
            continue;
        }
        if w.rooms[r as usize].info.get(atom!("status")).and_then(Val::as_str) != Some("normal") {
            continue;
        }
        let objs = &w.rooms[r as usize].objects;
        let has_unowned_ctrl = objs.iter().any(|d| {
            d.obj.get(atom!("type")).and_then(Val::as_str) == Some("controller")
                && d.obj.get(atom!("user")).is_none_or(|u| matches!(u, Val::Null))
        });
        if !has_unowned_ctrl || objs.iter().any(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("keeperLair")) {
            continue;
        }
        if let Some(xy) = spawn_spot(w, r) {
            return Some((r, xy));
        }
    }
    None
}

fn adjacent_normal_rooms(w: &World, home: RoomIdx) -> Vec<RoomIdx> {
    let xy = w.meta.rooms[home as usize].xy;
    let mut out = Vec::new();
    for (dx, dy) in [(0, -1), (1, 0), (0, 1), (-1, 0)] {
        if let Some(r) = w.meta.idx(engine::room_name::RoomXY::new(xy.x + dx, xy.y + dy)) {
            if !w.meta.rooms[r as usize].removed {
                out.push(r);
            }
        }
    }
    out
}

fn freeze_distant_rooms(w: &mut World, home: RoomIdx, adj_rooms: &[RoomIdx]) -> Result<(), String> {
    let home_xy = w.meta.rooms[home as usize].xy;
    let n = w.rooms.len();
    let mut frozen = vec![false; n];
    let mut to_close: Vec<String> = Vec::new();
    let mut removes: Vec<Write> = Vec::new();

    for ri in 0..n as RoomIdx {
        if w.meta.rooms[ri as usize].removed || ri == home || adj_rooms.contains(&ri) {
            continue;
        }
        let xy = w.meta.rooms[ri as usize].xy;
        let outside_3x3 = (xy.x - home_xy.x).abs() > 1 || (xy.y - home_xy.y).abs() > 1;
        let diag_keeper = !outside_3x3
            && w.rooms[ri as usize]
                .objects
                .iter()
                .any(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("keeperLair"));
        if outside_3x3 || diag_keeper {
            frozen[ri as usize] = true;
            to_close.push(w.meta.rooms[ri as usize].name.to_string());
            for d in w.rooms[ri as usize].objects.iter() {
                removes.push(Write::Remove(d.id().as_str().into()));
            }
        }
    }
    for name in &to_close {
        mapgen::close_room(w, name);
    }
    if !removes.is_empty() {
        coll::write(w, "rooms.objects", removes).map_err(|e| format!("clear frozen room objects: {e}"))?;
    }
    let prev_active = w.active.take();
    for ar in prev_active {
        if !frozen[ar as usize] {
            w.active.insert(ar);
        }
    }
    Ok(())
}

pub fn setup_world(
    seed: u64,
    mode: WorldMode,
    spawn_override: Option<(u8, u8)>,
    pool: &Pool,
) -> Result<SimWorld, String> {
    let hooks = default_hooks();
    let mut w = mapgen::generate_world(&mode.world_spec(seed), pool, hooks);
    coll::add_default_users(&mut w);
    w.compat = Arc::new(Compat::new(Profile::Private));
    w.config = Arc::new(default_engine_config());
    w.clock = VClock { base_ms: FIXED_BASE_MS, base_tick: 0, nominal_tick_ms: NOMINAL_TICK_MS };
    w.env = Arc::new(EnvState { paused: false, tick_rate_ms: 0, last_accessible_update: 0, status_dirty: true });

    let (r, default_spawn) = find_home_room(&w)
        .ok_or_else(|| format!("no valid home room for seed {seed} ({})", mode.as_str()))?;
    let (sx, sy) = match spawn_override {
        Some((ox, oy)) if (1..49).contains(&ox) && (1..49).contains(&oy) && !w.terrain.get(r).is_wall(ox, oy) => (ox, oy),
        _ => default_spawn,
    };
    let room_name = w.meta.rooms[r as usize].name.to_string();
    let adj_rooms = adjacent_normal_rooms(&w, r);
    freeze_distant_rooms(&mut w, r, &adj_rooms)?;

    let user_doc = json_obj(Json::Obj(vec![
        ("username".into(), Json::Str(BOT_NAME.into())),
        ("usernameLower".into(), Json::Str(BOT_NAME.to_lowercase())),
        ("cpu".into(), Json::Num(DEFAULT_CPU)),
        ("gcl".into(), Json::Num(0.0)),
        ("cpuAvailable".into(), Json::Num(DEFAULT_BUCKET)),
        ("bot".into(), Json::Str("evo-rs".into())),
        ("active".into(), Json::Num(10_000.0)),
    ]));
    let inserted = coll::write(&mut w, "users", vec![Write::Insert(user_doc)]).map_err(|e| format!("insert user: {e}"))?;
    let user_id = inserted[0].get(atom!("_id")).and_then(Val::as_str).ok_or("user missing _id")?.to_string();
    let user_idx = *w.user_ids.get(&Id::new(&user_id).ok_or("invalid user_id")?).ok_or("user_idx lookup failed")?;

    let code_doc = json_obj(Json::Obj(vec![
        ("user".into(), Json::Str(user_id.clone())),
        ("modules".into(), Json::Obj(Vec::new())),
        ("branch".into(), Json::Str("default".into())),
        ("timestamp".into(), Json::Num(1.0)),
        ("activeWorld".into(), Json::Bool(false)),
        ("activeSim".into(), Json::Bool(false)),
    ]));
    coll::write(&mut w, "users.code", vec![Write::Insert(code_doc)]).map_err(|e| format!("insert code: {e}"))?;
    let _ = coll::env_set(&mut w, &format!("memory:{user_id}"), &Val::Str("{}".into()));

    let spawn_doc = json_obj(Json::Obj(vec![
        ("type".into(), Json::Str("spawn".into())),
        ("room".into(), Json::Str(room_name.clone())),
        ("x".into(), Json::Num(sx as f64)),
        ("y".into(), Json::Num(sy as f64)),
        ("name".into(), Json::Str("Spawn1".into())),
        ("user".into(), Json::Str(user_id.clone())),
        ("store".into(), Json::Obj(vec![("energy".into(), Json::Num(C::SPAWN_ENERGY_START as f64))])),
        ("storeCapacityResource".into(), Json::Obj(vec![("energy".into(), Json::Num(C::SPAWN_ENERGY_CAPACITY as f64))])),
        ("hits".into(), Json::Num(C::SPAWN_HITS as f64)),
        ("hitsMax".into(), Json::Num(C::SPAWN_HITS as f64)),
        ("spawning".into(), Json::Null),
        ("notifyWhenAttacked".into(), Json::Bool(false)),
    ]));

    let g = w.time as f64;
    let ctrl_doc = w.rooms[r as usize]
        .objects
        .iter()
        .find(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("controller"))
        .ok_or("controller missing")?;
    let ctrl_id: Box<str> = ctrl_doc.id().as_str().into();
    let mut updated_ctrl = ctrl_doc.obj.clone();
    for (k, v) in [
        ("user", Val::Str(user_id.as_str().into())),
        ("level", Val::Num(1.0)),
        ("progress", Val::Num(0.0)),
        ("downgradeTime", Val::Null),
        ("safeMode", Val::Num(g + C::SAFE_MODE_DURATION as f64)),
    ] {
        updated_ctrl.set(engine::doc::Atom::intern(k), v);
    }
    coll::write(&mut w, "rooms.objects", vec![Write::Insert(spawn_doc)]).map_err(|e| format!("insert spawn: {e}"))?;
    coll::write(&mut w, "rooms.objects", vec![Write::Replace(ctrl_id, updated_ctrl)]).map_err(|e| format!("claim controller: {e}"))?;
    w.active.insert(r);
    let now0 = w.clock.at(w.time);
    refresh_access(&mut w, now0);
    env_mut(&mut w).last_accessible_update = 0;

    Ok(SimWorld { world: w, mode, seed, room_idx: r, room_name, adj_rooms, user_idx, user_id, spawn_xy: (sx, sy), default_spawn_xy: default_spawn, cron_last: Vec::new(), hooks })
}
