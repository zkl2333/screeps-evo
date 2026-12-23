//! 确定性 `1x1` 世界初始化、房间合法性检查与共用的 `P1..P6` 物理结算管线。

use engine::coll::{self, Write};
use engine::constants as C;
use engine::doc::{Atom, Obj, Val};
use engine::hooks::EngineHooks;
use engine::intents::{RoomIntents, UserIntents};
use engine::mapgen::{self, WorldSpec};
use engine::policy::{Compat, Profile, VClock};
use engine::processor::{self, global::GlobalCtx, RoomResult, TickCtx};
use engine::runner::{make, ResetReason, RunJob, RunOutput, RunStatus};
use engine::world::{AccessSnapshot, EngineConfig, EnvState, RoomIdx, UserIdx, World};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, OnceLock};
use util::json::Json;
use util::pool::Pool;

/// 固定虚拟时钟起点，保证 V8 录制与免 V8 回放使用完全一致的时间基准。
pub const FIXED_BASE_MS: i64 = 1_700_000_000_000;
pub const NOMINAL_TICK_MS: u32 = 1000;
pub const BOT_NAME: &str = "ZeroBot";
pub const DEFAULT_CPU: f64 = 100.0;
pub const DEFAULT_BUCKET: f64 = 10_000.0;
pub const DEFAULT_MAX_TICKS: u64 = 10_000;
pub const DEFAULT_POST_RCL3_TICKS: u64 = 300;

pub fn json_obj(j: Json) -> Obj {
    match Val::from_trusted_json(&j) {
        Val::Obj(o) => o,
        _ => Obj::new(),
    }
}

pub fn default_engine_config() -> EngineConfig {
    EngineConfig {
        main_loop_min_duration_ms: 0,
        main_loop_reset_interval_ms: 5000,
        cpu_max_per_tick: 500,
        cpu_bucket_size: 10_000,
        history_chunk_size: 20,
        socket_update_throttle_ms: 200,
        history: false,
        disabled_cronjobs: Vec::new(),
    }
}

/// 寻找距房间边缘至少 4 格、周围 3×3 无天然墙壁且无已有物体的平地，取最靠近中心者作为母巢出生点。
/// 与 `.krebs/crates/server/src/bench.rs::spawn_spot` 保持一致。
pub fn spawn_spot(w: &World, r: RoomIdx) -> Option<(u8, u8)> {
    let t = w.terrain.get(r);
    let taken: Vec<(f64, f64)> = w.rooms[r as usize]
        .objects
        .iter()
        .filter_map(|d| Some((d.obj.get(Atom::intern("x"))?.as_f64()?, d.obj.get(Atom::intern("y"))?.as_f64()?)))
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

#[derive(Clone, Debug)]
pub struct SeedCheck {
    pub seed: u64,
    pub valid: bool,
    pub reason: Option<String>,
    pub room_idx: Option<RoomIdx>,
    pub room_name: Option<String>,
    pub sources: usize,
    pub mineral: Option<String>,
    pub controller_xy: Option<(u8, u8)>,
    pub spawn_xy: Option<(u8, u8)>,
}

/// 按给定 `seed` 生成原始 `1x1` 世界（单个星区 `0..1`，对应 `krebs --world 1x1`）。
/// 全局只读默认引擎钩子单例，避免每次 `reset` 重复 `Box::leak` 造成内存泄漏。
fn default_hooks() -> &'static EngineHooks {
    static HOOKS: OnceLock<EngineHooks> = OnceLock::new();
    HOOKS.get_or_init(EngineHooks::default)
}

pub fn generate_1x1(seed: u64, pool: &Pool) -> World {
    let spec = WorldSpec {
        sectors_x: 0..1,
        sectors_y: 0..1,
        seed,
        wide_coords: false,
        open: true,
        portals: None,
    };
    let mut w = mapgen::generate_world(&spec, pool, default_hooks());
    coll::add_default_users(&mut w);
    w.compat = Arc::new(Compat::new(Profile::Private));
    w.config = Arc::new(default_engine_config());
    w.clock = VClock {
        base_ms: FIXED_BASE_MS,
        base_tick: 0,
        nominal_tick_ms: NOMINAL_TICK_MS,
    };
    w.env = Arc::new(EnvState {
        paused: false,
        tick_rate_ms: 0,
        last_accessible_update: 0,
        status_dirty: true,
    });
    w
}

/// 检查生成的 `1x1` 世界中首个候选房间的合法性。
/// 选择规则与 `bench.rs::place_bots` 一致：`status == "normal"`、有无主控制器、无 `keeperLair` 且能找到合法 `spawn_spot`（母巢出生点）。
pub fn inspect_world(w: &World, seed: u64) -> SeedCheck {
    let kind = |d: &engine::doc::DocRef| d.obj.get(Atom::intern("type")).and_then(Val::as_str).map(str::to_string);
    let mut saw_normal = false;
    let mut saw_controller = false;
    let mut saw_no_keeper = false;
    for r in 0..w.rooms.len() as RoomIdx {
        if w.meta.rooms[r as usize].removed {
            continue;
        }
        if w.rooms[r as usize].info.get(Atom::intern("status")).and_then(Val::as_str) != Some("normal") {
            continue;
        }
        saw_normal = true;
        let objs = &w.rooms[r as usize].objects;
        let ctrl = objs
            .iter()
            .find(|d| kind(d).as_deref() == Some("controller") && d.obj.get(Atom::intern("user")).is_none_or(|u| matches!(u, Val::Null)));
        let Some(ctrl_doc) = ctrl else { continue };
        saw_controller = true;
        if objs.iter().any(|d| kind(d).as_deref() == Some("keeperLair")) {
            continue;
        }
        saw_no_keeper = true;
        let Some(spawn_xy) = spawn_spot(w, r) else { continue };
        let cx = ctrl_doc.obj.get(Atom::intern("x")).and_then(Val::as_f64).unwrap_or(0.0) as u8;
        let cy = ctrl_doc.obj.get(Atom::intern("y")).and_then(Val::as_f64).unwrap_or(0.0) as u8;
        let sources = objs.iter().filter(|d| kind(d).as_deref() == Some("source")).count();
        let mineral = objs
            .iter()
            .find(|d| kind(d).as_deref() == Some("mineral"))
            .and_then(|d| d.obj.get(Atom::intern("mineralType")).and_then(Val::as_str))
            .map(str::to_string);
        return SeedCheck {
            seed,
            valid: true,
            reason: None,
            room_idx: Some(r),
            room_name: Some(w.meta.rooms[r as usize].name.to_string()),
            sources,
            mineral,
            controller_xy: Some((cx, cy)),
            spawn_xy: Some(spawn_xy),
        };
    }
    let reason = if !saw_normal {
        "no_normal_room"
    } else if !saw_controller {
        "no_unowned_controller"
    } else if !saw_no_keeper {
        "only_keeper_lair_rooms"
    } else {
        "no_spawn_spot"
    };
    SeedCheck {
        seed,
        valid: false,
        reason: Some(reason.to_string()),
        room_idx: None,
        room_name: None,
        sources: 0,
        mineral: None,
        controller_xy: None,
        spawn_xy: None,
    }
}

pub struct BotContext {
    pub world: World,
    pub room_idx: RoomIdx,
    pub room_name: String,
    pub user_idx: UserIdx,
    pub user_id: String,
    pub spawn_xy: (u8, u8),
    pub sources: usize,
    pub mineral: Option<String>,
    pub cron_last: Vec<i64>,
    pub hooks: &'static EngineHooks,
}

/// 在首个合法 `1x1` 房间内放置单名玩家，配置与 `bench.rs::place_bots` 对齐。
/// 当 `modules` 为 `None` 时仍插入占位 `users.code` 文档以对齐 `IdGen`，但不启动 V8（免 V8 `gym-pipe` 模式）。
pub fn setup_single_bot(seed: u64, modules: Option<&Json>, pool: &Pool) -> Result<BotContext, String> {
    let mut w = generate_1x1(seed, pool);
    let check = inspect_world(&w, seed);
    if !check.valid {
        return Err(format!("seed {seed} is invalid: {}", check.reason.unwrap_or_default()));
    }
    let r = check.room_idx.unwrap();
    let room_name = check.room_name.unwrap();
    let (sx, sy) = check.spawn_xy.unwrap();

    let user_doc = json_obj(Json::Obj(vec![
        ("username".into(), Json::Str(BOT_NAME.into())),
        ("usernameLower".into(), Json::Str(BOT_NAME.to_lowercase())),
        ("cpu".into(), Json::Num(DEFAULT_CPU)),
        ("gcl".into(), Json::Num(0.0)),
        ("cpuAvailable".into(), Json::Num(DEFAULT_BUCKET)),
        ("bot".into(), Json::Str("bench".into())),
        ("active".into(), Json::Num(10_000.0)),
    ]));
    let inserted = coll::write(&mut w, "users", vec![Write::Insert(user_doc)]).map_err(|e| format!("insert user: {e}"))?;
    let user_id = inserted[0]
        .get(Atom::intern("_id"))
        .and_then(Val::as_str)
        .ok_or("inserted user missing _id")?
        .to_string();
    let uid = engine::doc::Id::new(user_id.as_str()).ok_or("invalid user_id")?;
    let user_idx = *w.user_ids.get(&uid).ok_or("user_idx lookup failed")?;

    let mods_val = modules.cloned().unwrap_or_else(|| Json::Obj(Vec::new()));
    let active_code = modules.is_some();
    let code_doc = json_obj(Json::Obj(vec![
        ("user".into(), Json::Str(user_id.clone())),
        ("modules".into(), mods_val),
        ("branch".into(), Json::Str("default".into())),
        ("timestamp".into(), Json::Num(1.0)),
        ("activeWorld".into(), Json::Bool(active_code)),
        ("activeSim".into(), Json::Bool(active_code)),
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
        .find(|d| d.obj.get(Atom::intern("type")).and_then(Val::as_str) == Some("controller"))
        .ok_or("controller disappeared")?;
    let ctrl_id: Box<str> = ctrl_doc.id().as_str().into();
    let mut updated_ctrl = ctrl_doc.obj.clone();
    for (k, v) in [
        ("user", Val::Str(user_id.as_str().into())),
        ("level", Val::Num(1.0)),
        ("progress", Val::Num(0.0)),
        ("downgradeTime", Val::Null),
        ("safeMode", Val::Num(g + C::SAFE_MODE_DURATION as f64)),
    ] {
        updated_ctrl.set(Atom::intern(k), v);
    }

    coll::write(&mut w, "rooms.objects", vec![Write::Insert(spawn_doc)]).map_err(|e| format!("insert spawn: {e}"))?;
    coll::write(&mut w, "rooms.objects", vec![Write::Replace(ctrl_id, updated_ctrl)])
        .map_err(|e| format!("claim controller: {e}"))?;
    w.active.insert(r);

    // 在 tick 0 开始前刷新可访问房间快照（与 TickLoop::run 保持一致）。
    let now0 = w.clock.at(w.time);
    refresh_access(&mut w, now0);
    env_mut(&mut w).last_accessible_update = 0;

    let hooks: &'static EngineHooks = default_hooks();
    Ok(BotContext {
        world: w,
        room_idx: r,
        room_name,
        user_idx,
        user_id,
        spawn_xy: (sx, sy),
        sources: check.sources,
        mineral: check.mineral,
        cron_last: Vec::new(),
        hooks,
    })
}

fn env_mut(w: &mut World) -> &mut EnvState {
    if Arc::get_mut(&mut w.env).is_none() {
        let e = &*w.env;
        w.env = Arc::new(EnvState {
            paused: e.paused,
            tick_rate_ms: e.tick_rate_ms,
            last_accessible_update: e.last_accessible_update,
            status_dirty: e.status_dirty,
        });
    }
    Arc::get_mut(&mut w.env).unwrap()
}

fn refresh_access(w: &mut World, now: i64) {
    let version = w.access.version + 1;
    w.access = Arc::new(AccessSnapshot::build(&w.meta, &w.rooms, now, version));
}

fn crons(w: &mut World, g: u64, hooks: &EngineHooks, cron_last: &mut Vec<i64>) {
    let now = w.clock.at(g);
    let builtin = engine::cron::JOBS;
    cron_last.resize(builtin.len() + hooks.crons.len(), 0);
    for (i, &(name, period, job)) in builtin.iter().enumerate() {
        if now - cron_last[i] > period as i64 * 1000 {
            cron_last[i] = now;
            if w.config.disabled_cronjobs.iter().any(|d| d == name) {
                continue;
            }
            if let Err(e) = job(w, &mut engine::cron::CronCtx::new(w.seed, g, now, name)) {
                eprintln!("cronjob '{name}' error: {e}");
            }
        }
    }
    for (i, &(name, period, job)) in hooks.crons.iter().enumerate() {
        let last = &mut cron_last[builtin.len() + i];
        if now - *last > period as i64 * 1000 {
            *last = now;
            job(w, &mut engine::cron::CronCtx::new(w.seed, g, now, name));
        }
    }
}

/// `record-teacher`（V8）与 `gym-pipe`（免 V8）共用的单 `tick` `P1..P6` 结算入口。
pub fn step_tick<F>(ctx: &mut BotContext, run_phase: F) -> make::Saved
where
    F: FnOnce(&World, &[RunJob]) -> Vec<RunOutput>,
{
    let w = &mut ctx.world;
    let t = w.time;

    // P1：筛选待运行玩家（users_to_run）-> 执行玩家阶段（run_phase）
    let (jobs, skipped) = make::users_to_run(w, t);
    let mut outs = run_phase(w, &jobs);
    outs.extend(skipped);

    // P2：保存执行结果并激活本 tick 产生意图的房间
    let mut saved = make::save_run(w, outs);
    let mut buckets = std::mem::take(&mut saved.buckets);
    for &r in buckets.keys() {
        w.active.insert(r);
    }

    // P3：处理活跃房间（单线程按 LPT 顺序执行，保证确定性）
    let mut active = w.active.take();
    let cost = |r: RoomIdx| w.index.room_cost_ns.get(r as usize).copied().unwrap_or(0);
    active.sort_by_key(|&r| (std::cmp::Reverse(cost(r)), r));
    let rooms: Vec<_> = active
        .iter()
        .map(|&r| (r, buckets.remove(&r).unwrap_or_else(|| RoomIntents { users: Vec::new() })))
        .collect();

    let tctx = TickCtx {
        time: t,
        vnow: w.clock.at(t),
        seed: w.seed,
        compat: &w.compat,
        config: &w.config,
        meta: &w.meta,
        terrain: &w.terrain,
        access: &w.access,
        users: &w.users,
        user_ids: &w.user_ids,
        hooks: &ctx.hooks.processor,
        order_override: None,
    };
    let mut results: Vec<RoomResult> = rooms
        .into_iter()
        .map(|(r, intents)| {
            catch_unwind(AssertUnwindSafe(|| processor::process_room(&tctx, r, &w.rooms[r as usize], intents)))
                .unwrap_or_else(|_| panic!("room processing panicked in room idx {r} at tick {t}"))
        })
        .collect();

    // P4：按 RoomIdx 升序写回房间结果
    results.sort_by_key(|r| r.room);
    processor::install(w, results);

    // P5：全局阶段结算
    let gctx = GlobalCtx {
        time: t,
        vnow: w.clock.at(t),
        hooks: &ctx.hooks.processor,
        order_override: None,
    };
    processor::global::run(w, &gctx);

    // P6：递增 gameTime、按周期刷新房间状态并执行定时任务（crons）
    let g = t + 1;
    w.time = g;
    if g > w.env.last_accessible_update + 20 {
        if w.env.status_dirty || w.access.status.values().any(|(_, ts)| ts.is_some()) {
            refresh_access(w, w.clock.at(g));
        }
        let env = env_mut(w);
        env.last_accessible_update = g;
        env.status_dirty = false;
    }
    crons(w, g, ctx.hooks, &mut ctx.cron_last);

    saved
}

/// 为免 V8 外部注入的意图构造合成 `RunOutput`。
pub fn synthetic_run_output(user: UserIdx, intents: UserIntents) -> RunOutput {
    RunOutput {
        user,
        status: RunStatus::Done,
        error: None,
        intents: Some(intents),
        memory: None,
        segments: Vec::new(),
        seg_settings: None,
        inter_shard: None,
        console_log: Vec::new(),
        console_results: Vec::new(),
        visuals: Vec::new(),
        used_time: 0,
        used_clean_ms: 0.0,
        used_dirty_ms: 0,
    }
}

/// 计算升至 `level`（从 1 起算）所需的控制器累计能量。
pub fn cumulative_rcl_energy(level: u32) -> u64 {
    let mut sum = 0u64;
    for lvl in 1..level.min(8) {
        if let Some(req) = C::CONTROLLER_LEVELS.get(lvl as usize).copied().flatten() {
            sum += req as u64;
        }
    }
    sum
}

pub fn reset_reason_name(r: ResetReason) -> &'static str {
    match r {
        ResetReason::Halt => "halt",
        ResetReason::Heap => "heap",
        ResetReason::HardTimeout => "hard_timeout",
        ResetReason::Governor => "governor",
    }
}
