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

fn engine_config_for_mode(mode: WorldMode) -> EngineConfig {
    let mut disabled = vec![
        "genPowerBanks".into(),
        "purgeTransactions".into(),
        "recreateNpcOrders".into(),
        "calcMarketStats".into(),
        "deletePowerCreeps".into(),
        "genDeposits".into(),
        "genStrongholds".into(),
        "expandStrongholds".into(),
    ];
    if mode == WorldMode::Speedrun {
        disabled.push("genInvaders".into());
    }
    EngineConfig {
        main_loop_min_duration_ms: 0,
        main_loop_reset_interval_ms: 5000,
        cpu_max_per_tick: 500,
        cpu_bucket_size: 10_000,
        history_chunk_size: 20,
        socket_update_throttle_ms: 200,
        history: false,
        // Keep `roomsForceUpdate` active in all modes; disable `genInvaders` in `speedrun` mode per official rules.
        disabled_cronjobs: disabled,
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

const SPEEDRUN_HOME_CANDS: [&str; 12] = [
    "E7S3", "E3S7", "E7S7", "E3S3", "E7S2", "E2S7", "E8S3", "E3S8", "E3S2", "E2S3", "E7S8", "E8S7",
];

fn is_valid_home_room(w: &World, r: RoomIdx) -> bool {
    if w.meta.rooms[r as usize].removed {
        return false;
    }
    if w.rooms[r as usize].info.get(atom!("status")).and_then(Val::as_str) != Some("normal") {
        return false;
    }
    let objs = &w.rooms[r as usize].objects;
    let has_unowned_ctrl = objs.iter().any(|d| {
        d.obj.get(atom!("type")).and_then(Val::as_str) == Some("controller")
            && d.obj.get(atom!("user")).is_none_or(|u| matches!(u, Val::Null))
    });
    has_unowned_ctrl && !objs.iter().any(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("keeperLair"))
}

fn room_source_count(w: &World, r: RoomIdx) -> usize {
    w.rooms[r as usize]
        .objects
        .iter()
        .filter(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("source"))
        .count()
}

fn find_home_room(w: &World) -> Option<(RoomIdx, (u8, u8))> {
    for r in 0..w.rooms.len() as RoomIdx {
        if !is_valid_home_room(w, r) {
            continue;
        }
        if let Some(xy) = spawn_spot(w, r) {
            return Some((r, xy));
        }
    }
    None
}

fn find_speedrun_home_room(w: &World) -> Option<(RoomIdx, (u8, u8))> {
    for min_sources in [2usize, 1] {
        for cand in SPEEDRUN_HOME_CANDS {
            let Some(r) = w.meta.rooms.iter().position(|m| &*m.name == cand).map(|i| i as RoomIdx) else {
                continue;
            };
            if is_valid_home_room(w, r) && room_source_count(w, r) >= min_sources {
                if let Some(xy) = spawn_spot(w, r) {
                    return Some((r, xy));
                }
            }
        }
    }
    find_home_room(w)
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

pub(crate) fn has_open_exit(w: &World, a: RoomIdx, b: RoomIdx, dx: i32, dy: i32) -> bool {
    let (ta, tb) = (w.terrain.get(a), w.terrain.get(b));
    match (dx, dy) {
        (0, -1) => (1..49u8).any(|k| !ta.is_wall(k, 0) && !tb.is_wall(k, 49)),
        (1, 0) => (1..49u8).any(|k| !ta.is_wall(49, k) && !tb.is_wall(0, k)),
        (0, 1) => (1..49u8).any(|k| !ta.is_wall(k, 49) && !tb.is_wall(k, 0)),
        (-1, 0) => (1..49u8).any(|k| !ta.is_wall(0, k) && !tb.is_wall(49, k)),
        _ => false,
    }
}

fn is_safe_speedrun_remote(w: &World, r: RoomIdx) -> bool {
    if w.meta.rooms[r as usize].removed {
        return false;
    }
    if w.rooms[r as usize].info.get(atom!("status")).and_then(Val::as_str) != Some("normal") {
        return false;
    }
    let mut sources = 0usize;
    for d in w.rooms[r as usize].objects.iter() {
        match d.obj.get(atom!("type")).and_then(Val::as_str) {
            Some("keeperLair") | Some("invaderCore") => return false,
            Some("source") => sources += 1,
            _ => {}
        }
    }
    sources >= 1
}

fn speedrun_remote_rooms(w: &World, home: RoomIdx) -> Vec<RoomIdx> {
    let mut visited = vec![false; w.rooms.len()];
    visited[home as usize] = true;
    let mut out = Vec::new();
    let mut frontier = vec![home];
    for depth in 1..=3u8 {
        if depth == 3 && out.len() >= 9 {
            break;
        }
        let limit = if depth == 3 { 10 } else { 12 };
        let mut next_frontier = Vec::new();
        for &cur in &frontier {
            let xy = w.meta.rooms[cur as usize].xy;
            for (dx, dy) in [(0, -1), (1, 0), (0, 1), (-1, 0)] {
                let Some(nb) = w.meta.idx(engine::room_name::RoomXY::new(xy.x + dx, xy.y + dy)) else {
                    continue;
                };
                if visited[nb as usize] || !has_open_exit(w, cur, nb, dx, dy) || !is_safe_speedrun_remote(w, nb) {
                    continue;
                }
                visited[nb as usize] = true;
                if out.len() < limit {
                    out.push(nb);
                    next_frontier.push(nb);
                }
            }
        }
        frontier = next_frontier;
        if frontier.is_empty() || out.len() >= limit {
            break;
        }
    }
    out
}

fn freeze_distant_rooms(w: &mut World, mode: WorldMode, home: RoomIdx, adj_rooms: &[RoomIdx]) -> Result<(), String> {
    let home_xy = w.meta.rooms[home as usize].xy;
    let n = w.rooms.len();
    let mut frozen = vec![false; n];
    let mut to_close: Vec<String> = Vec::new();
    let mut removes: Vec<Write> = Vec::new();

    for ri in 0..n as RoomIdx {
        if w.meta.rooms[ri as usize].removed || ri == home || adj_rooms.contains(&ri) {
            continue;
        }
        let should_freeze = if mode == WorldMode::Speedrun {
            true
        } else {
            let xy = w.meta.rooms[ri as usize].xy;
            let outside_3x3 = (xy.x - home_xy.x).abs() > 1 || (xy.y - home_xy.y).abs() > 1;
            let diag_keeper = !outside_3x3
                && w.rooms[ri as usize]
                    .objects
                    .iter()
                    .any(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("keeperLair"));
            outside_3x3 || diag_keeper
        };
        if should_freeze {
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
    w.config = Arc::new(engine_config_for_mode(mode));
    w.clock = VClock { base_ms: FIXED_BASE_MS, base_tick: 0, nominal_tick_ms: NOMINAL_TICK_MS };
    w.env = Arc::new(EnvState { paused: false, tick_rate_ms: 0, last_accessible_update: 0, status_dirty: true });

    let (r, default_spawn) = match mode {
        WorldMode::Speedrun => find_speedrun_home_room(&w),
        _ => find_home_room(&w),
    }
    .ok_or_else(|| format!("no valid home room for seed {seed} ({})", mode.as_str()))?;
    let (sx, sy) = match spawn_override {
        Some((ox, oy)) if (1..49).contains(&ox) && (1..49).contains(&oy) && !w.terrain.get(r).is_wall(ox, oy) => (ox, oy),
        _ => default_spawn,
    };
    let room_name = w.meta.rooms[r as usize].name.to_string();
    let adj_rooms = match mode {
        WorldMode::Speedrun => speedrun_remote_rooms(&w, r),
        _ => adjacent_normal_rooms(&w, r),
    };
    freeze_distant_rooms(&mut w, mode, r, &adj_rooms)?;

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
