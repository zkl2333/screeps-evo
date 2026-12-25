//! V8-free `SimWorld`, COW memory cloning, and deterministic `P1..P6` tick stepping.

use engine::constants as C;
use engine::doc::Id;
use engine::hooks::EngineHooks;
use engine::intents::{RoomIntents, UserIntents};
use engine::mapgen::WorldSpec;
use engine::processor::{self, global::GlobalCtx, RoomResult, TickCtx};
use engine::runner::{make, RunOutput, RunStatus};
use engine::world::{AccessSnapshot, EnvState, RoomIdx, UserIdx, World};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

pub use crate::world_init::setup_world;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldMode {
    OneByOne,
    ThreeByThree,
    Speedrun,
}

impl WorldMode {
    pub fn as_str(self) -> &'static str {
        match self {
            WorldMode::OneByOne => "1x1",
            WorldMode::ThreeByThree => "3x3",
            WorldMode::Speedrun => "speedrun",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "1x1" => Ok(WorldMode::OneByOne),
            "3x3" => Ok(WorldMode::ThreeByThree),
            "speedrun" => Ok(WorldMode::Speedrun),
            other => Err(format!("invalid world mode '{other}' (expected 1x1, 3x3, or speedrun)")),
        }
    }

    pub(crate) fn world_spec(self, seed: u64) -> WorldSpec {
        match self {
            WorldMode::OneByOne | WorldMode::Speedrun => WorldSpec {
                sectors_x: 0..1,
                sectors_y: 0..1,
                seed,
                wide_coords: false,
                open: true,
                portals: None,
            },
            WorldMode::ThreeByThree => WorldSpec {
                sectors_x: -1..2,
                sectors_y: -1..2,
                seed,
                wide_coords: false,
                open: true,
                portals: None,
            },
        }
    }
}

pub struct SimWorld {
    pub world: World,
    pub mode: WorldMode,
    pub seed: u64,
    pub room_idx: RoomIdx,
    pub room_name: String,
    pub adj_rooms: Vec<RoomIdx>,
    pub user_idx: UserIdx,
    pub user_id: String,
    pub spawn_xy: (u8, u8),
    pub default_spawn_xy: (u8, u8),
    pub cron_last: Vec<i64>,
    pub hooks: &'static EngineHooks,
}

pub(crate) fn env_mut(w: &mut World) -> &mut EnvState {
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

pub(crate) fn refresh_access(w: &mut World, now: i64) {
    let version = w.access.version + 1;
    w.access = Arc::new(AccessSnapshot::build(&w.meta, &w.rooms, now, version));
}

impl SimWorld {
    /// Zero-copy COW fork of the `krebs::engine::world::World` plus deterministic metadata.
    pub fn clone_sim_state(&self) -> Self {
        Self {
            world: self.world.fork(),
            mode: self.mode,
            seed: self.seed,
            room_idx: self.room_idx,
            room_name: self.room_name.clone(),
            adj_rooms: self.adj_rooms.clone(),
            user_idx: self.user_idx,
            user_id: self.user_id.clone(),
            spawn_xy: self.spawn_xy,
            default_spawn_xy: self.default_spawn_xy,
            cron_last: self.cron_last.clone(),
            hooks: self.hooks,
        }
    }

    /// Tick-0 in-place initial Spawn1 relocation (when `spawnRelocateGate >= 0`).
    pub fn relocate_initial_spawn(&mut self, nx: u8, ny: u8) -> Result<(), String> {
        if (nx, ny) == self.spawn_xy {
            return Ok(());
        }
        let r = self.room_idx;
        let sp_doc = self.world.rooms[r as usize]
            .objects
            .iter()
            .find(|d| d.obj.get(engine::atom!("type")).and_then(engine::doc::Val::as_str) == Some("spawn"))
            .ok_or("spawn missing for relocation")?;
        let sp_id: Box<str> = sp_doc.id().as_str().into();
        let mut updated = sp_doc.obj.clone();
        updated.set(engine::atom!("x"), engine::doc::Val::Num(nx as f64));
        updated.set(engine::atom!("y"), engine::doc::Val::Num(ny as f64));
        engine::coll::write(&mut self.world, "rooms.objects", vec![engine::coll::Write::Replace(sp_id, updated)])
            .map_err(|e| format!("relocate spawn: {e}"))?;
        self.spawn_xy = (nx, ny);
        self.world.active.insert(r);
        Ok(())
    }

    pub fn clone_metadata_bytes(&self) -> usize {
        self.world.rooms.len() * std::mem::size_of::<Arc<engine::world::RoomSnapshot>>()
            + self.world.users.len() * std::mem::size_of::<Arc<engine::world::UserState>>()
            + self.world.index.objects.len()
                * (std::mem::size_of::<Id>() + std::mem::size_of::<engine::world::ObjLoc>() + 8)
            + self.cron_last.len() * std::mem::size_of::<i64>()
    }

    /// Deterministic V8-free `P1..P6` single-tick advancement.
    pub fn step_tick(&mut self, intents: UserIntents) {
        let w = &mut self.world;
        let t = w.time;
        let bot_user = self.user_idx;

        let (jobs, skipped) = make::users_to_run(w, t);
        let mut ui_opt = Some(intents);
        let mut outs = Vec::with_capacity(jobs.len() + skipped.len());
        for j in jobs {
            if j.user == bot_user {
                let ui = ui_opt.take().unwrap_or_else(|| UserIntents {
                    rooms: Vec::new(),
                    global: None,
                    notify: Vec::new(),
                    count: 0,
                });
                outs.push(RunOutput {
                    user: j.user,
                    status: RunStatus::Done,
                    error: None,
                    intents: Some(ui),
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
                });
            }
        }
        outs.extend(skipped);

        let mut saved = make::save_run(w, outs);
        let mut buckets = std::mem::take(&mut saved.buckets);
        for &r in buckets.keys() {
            w.active.insert(r);
        }

        // Strict RoomIdx sort for 100% determinism across runs and memory clones.
        let mut active = w.active.take();
        active.sort_unstable();
        let rooms: Vec<_> = active
            .into_iter()
            .map(|r| (r, buckets.remove(&r).unwrap_or_else(|| RoomIntents { users: Vec::new() })))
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
            hooks: &self.hooks.processor,
            order_override: None,
        };
        let mut results: Vec<RoomResult> = rooms
            .into_iter()
            .map(|(r, ri)| {
                catch_unwind(AssertUnwindSafe(|| processor::process_room(&tctx, r, &w.rooms[r as usize], ri)))
                    .unwrap_or_else(|_| panic!("process_room panicked in room {r} at tick {t}"))
            })
            .collect();
        results.sort_by_key(|r| r.room);
        processor::install(w, results);

        let gctx = GlobalCtx { time: t, vnow: w.clock.at(t), hooks: &self.hooks.processor, order_override: None };
        processor::global::run(w, &gctx);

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
        run_crons(w, g, self.hooks, &mut self.cron_last);
    }
}

fn run_crons(w: &mut World, g: u64, hooks: &EngineHooks, cron_last: &mut Vec<i64>) {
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
}

pub fn cumulative_rcl_energy(level: u32) -> u64 {
    let mut sum = 0u64;
    for lvl in 1..level.min(8) {
        if let Some(req) = C::CONTROLLER_LEVELS.get(lvl as usize).copied().flatten() {
            sum += req as u64;
        }
    }
    sum
}
