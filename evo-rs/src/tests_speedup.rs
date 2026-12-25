//! Counterexample & invariant tests for 3-cut speedup and 50k RCL 5 finish-line early stop:
//! - RCL 5 finish-line stop + Stage-3 zero-tick resume + v5 speed bonus ordering
//! - RCL 0 / unowned dead-state stop vs RCL 1 low-energy 0-creep passive regen non-stop boundary
//! - 3x3 sandbox room pruning & cronjob filtering invariants
//! - Deterministic cached elite passthrough monotonicity & tick savings across generations
//! - Repeat determinism after O(1) hot-loop array refactoring

use crate::evolve::{run_evolve_summary, EvolveConfig};
use crate::genome::{default_weights_path, load_weights_from_json, GenomeV4, OFF_SPAWN_B2, TOTAL_WEIGHTS};
use crate::runtime::{EvalRunMetrics, SimRunner};
use crate::scoring::{compute_score, ScoreMode};
use crate::sense::read_room;
use crate::world::{setup_world, SimWorld, WorldMode};
use engine::atom;
use engine::coll::{self, Write};
use engine::doc::{Atom, Val};
use engine::world::RoomIdx;
use util::pool::Pool;

fn set_home_ctrl(sim: &mut SimWorld, level: u32, owned: bool) {
    let r = sim.room_idx;
    let doc = sim.world.rooms[r as usize]
        .objects
        .iter()
        .find(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("controller"))
        .expect("home controller")
        .clone();
    let id: Box<str> = doc.id().as_str().into();
    let mut obj = doc.obj.clone();
    obj.set(Atom::intern("level"), Val::Num(level as f64));
    obj.set(Atom::intern("progress"), Val::Num(0.0));
    obj.set(
        Atom::intern("user"),
        if owned { Val::Str(sim.user_id.as_str().into()) } else { Val::Null },
    );
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Replace(id, obj)]).expect("update ctrl");
}

fn set_home_spawn_energy(sim: &mut SimWorld, energy: f64) {
    let r = sim.room_idx;
    let doc = sim.world.rooms[r as usize]
        .objects
        .iter()
        .find(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("spawn"))
        .expect("home spawn")
        .clone();
    let id: Box<str> = doc.id().as_str().into();
    let mut obj = doc.obj.clone();
    let mut store = engine::doc::Obj::new();
    store.set(atom!("energy"), Val::Num(energy));
    obj.set(atom!("store"), Val::Obj(store));
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Replace(id, obj)]).expect("update spawn");
}

/// Counterexample A: RCL 5 finish-line stops within <= 1 tick (0 ticks on subsequent stage calls)
/// and `compute_score` strictly rewards earlier RCL 5 finishers over later ones and non-finishers.
#[test]
fn counterexample_rcl5_early_stop_and_score_ordering() {
    let w = load_weights_from_json(default_weights_path()).expect("load weights");
    let g = GenomeV4::decode(&w).expect("decode");
    let pool = Pool::new(1);
    let sim = setup_world(3, WorldMode::OneByOne, None, &pool).expect("setup_world");
    let mut runner = SimRunner::new(sim, g);
    runner.run_ticks(5);
    let expected_tick = runner.sim.world.time;
    set_home_ctrl(&mut runner.sim, 5, true);

    let ran = runner.run_ticks(5_000);
    assert!(ran <= 1, "RCL 5 finish must stop within 1 tick, ran={ran}");
    assert_eq!(runner.metrics.rcl, 5);
    assert_eq!(runner.metrics.rcl5_tick, Some(expected_tick));
    assert!(runner.metrics.cum_progress >= 585_200, "cum_progress={}", runner.metrics.cum_progress);

    // Entering a later stage after already reaching RCL 5 must immediately return 0 ticks.
    let stage3_ran = runner.run_ticks(35_000);
    assert_eq!(stage3_ran, 0, "Stage 3 after RCL 5 must execute 0 ticks");

    // Score ordering: earlier RCL 5 > later RCL 5 > non-RCL 5.
    let early_r5 = EvalRunMetrics {
        rcl: 5, cum_progress: 585_200, rcl2_tick: Some(3000), rcl3_tick: Some(12_000),
        rcl4_tick: Some(23_000), rcl5_tick: Some(36_000), ..Default::default()
    };
    let late_r5 = EvalRunMetrics {
        rcl: 5, cum_progress: 585_200, rcl2_tick: Some(3000), rcl3_tick: Some(12_000),
        rcl4_tick: Some(23_000), rcl5_tick: Some(47_000), ..Default::default()
    };
    let near_r5 = EvalRunMetrics {
        rcl: 4, cum_progress: 580_000, rcl2_tick: Some(3000), rcl3_tick: Some(12_000),
        rcl4_tick: Some(23_000), rcl5_tick: None, ..Default::default()
    };
    let s_early = compute_score(&early_r5, 50_000, ScoreMode::V5);
    let s_late = compute_score(&late_r5, 50_000, ScoreMode::V5);
    let s_near = compute_score(&near_r5, 50_000, ScoreMode::V5);
    assert_eq!(s_early.rcl5_bonus, (50_000 - 36_000) as f64 * 120.0);
    assert!(s_early.score > s_late.score, "early RCL5 ({}) must beat late RCL5 ({})", s_early.score, s_late.score);
    assert!(s_late.score > s_near.score, "late RCL5 ({}) must beat non-RCL5 ({})", s_late.score, s_near.score);
}

/// Counterexample B: `RCL 0` / unowned controller stops early (`time > 2`), while `RCL 1` with
/// 0 creeps and spawn energy < 50 MUST NOT stop early so passive +1/tick spawn regen works.
#[test]
fn counterexample_rcl0_dead_stop_and_rcl1_regen_boundary() {
    let pool = Pool::new(1);
    let w = load_weights_from_json(default_weights_path()).expect("load weights");
    let g = GenomeV4::decode(&w).expect("decode");

    // 1. RCL 0 / unowned after time > 2 immediately stops with 0 wasted ticks.
    let mut r_dead = SimRunner::new(setup_world(3, WorldMode::OneByOne, None, &pool).unwrap(), g);
    assert_eq!(r_dead.run_ticks(4), 4);
    set_home_ctrl(&mut r_dead.sim, 0, false);
    assert_eq!(r_dead.run_ticks(5_000), 0, "RCL 0 unowned controller must stop immediately");
    assert_eq!(r_dead.metrics.rcl, 0);

    // 2. RCL 1, 0 creeps, low spawn energy (< 50) with idle genome must NOT stop early and must regen +1/tick.
    let mut idle_w = vec![0.0; TOTAL_WEIGHTS];
    idle_w[OFF_SPAWN_B2] = -5.0; // negative spawn_drive => always Idle, 0 creeps spawned
    let g_idle = GenomeV4::decode(&idle_w).expect("decode idle genome");
    let mut r_regen = SimRunner::new(setup_world(3, WorldMode::OneByOne, None, &pool).unwrap(), g_idle);
    set_home_spawn_energy(&mut r_regen.sim, 10.0);
    let ran = r_regen.run_ticks(40);
    assert_eq!(ran, 40, "RCL 1 with 0 creeps & energy < 50 must NEVER stop early");
    let home = read_room(&r_regen.sim, r_regen.sim.room_idx);
    assert_eq!(home.creeps.len(), 0);
    assert_eq!(home.ctrl.as_ref().map(|c| c.level), Some(1));
    assert!(home.energy_avail >= 45, "spawn must passively regen +1/tick from 10, got {}", home.energy_avail);
}

/// Counterexample C: 3x3 sandbox pruning freezes distant rooms & diagonal keeperLair rooms
/// while keeping home, orthogonal adj_rooms, `roomsForceUpdate`, and `genInvaders` intact.
#[test]
fn counterexample_sandbox_pruning_and_cron_filter() {
    let pool = Pool::new(1);
    for mode in [WorldMode::OneByOne, WorldMode::ThreeByThree] {
        let sim = setup_world(3, mode, None, &pool).expect("setup_world");
        let w = &sim.world;
        let home_xy = w.meta.rooms[sim.room_idx as usize].xy;
        assert_eq!(
            w.rooms[sim.room_idx as usize].info.get(atom!("status")).and_then(Val::as_str),
            Some("normal")
        );
        for &adj in &sim.adj_rooms {
            assert_eq!(
                w.rooms[adj as usize].info.get(atom!("status")).and_then(Val::as_str),
                Some("normal")
            );
        }
        let mut frozen_count = 0usize;
        for ri in 0..w.rooms.len() as RoomIdx {
            if w.meta.rooms[ri as usize].removed || ri == sim.room_idx || sim.adj_rooms.contains(&ri) {
                continue;
            }
            let xy = w.meta.rooms[ri as usize].xy;
            let outside = (xy.x - home_xy.x).abs() > 1 || (xy.y - home_xy.y).abs() > 1;
            if outside {
                frozen_count += 1;
                assert_eq!(
                    w.rooms[ri as usize].info.get(atom!("status")).and_then(Val::as_str),
                    Some("out of borders"),
                    "distant room {ri} must be out of borders"
                );
                assert!(w.rooms[ri as usize].objects.is_empty(), "distant room {ri} objects must be cleared");
                assert!(!w.active.contains(ri), "distant room {ri} must not be active");
            }
        }
        assert!(frozen_count >= 110, "expected >= 110 frozen rooms for {}, got {frozen_count}", mode.as_str());
        assert!(!w.config.disabled_cronjobs.iter().any(|c| c == "roomsForceUpdate"));
        assert!(!w.config.disabled_cronjobs.iter().any(|c| c == "genInvaders"));
        assert_eq!(w.config.disabled_cronjobs.len(), 8);
    }
}

/// Counterexample D: cached elite passthrough keeps `best.mean_fitness` strictly non-decreasing
/// across generations and cuts simulation ticks from generation 2 onward.
#[test]
fn counterexample_cached_elite_passthrough_monotonicity() {
    let cfg = EvolveConfig {
        mode: WorldMode::OneByOne,
        seeds: vec![3],
        warm_start_paths: vec![default_weights_path().to_string()],
        pop: 6,
        elites: 2,
        gens: 3,
        rungs: [250, 500, 800],
        slice_ticks: None,
        threads: 2,
        score_mode: ScoreMode::V5,
        rng_seed: 202605,
        sigma: 0.25,
        out_path: None,
        checkpoint_path: None,
    };
    let summary = run_evolve_summary(cfg).expect("run_evolve_summary");
    assert_eq!(summary.gen_best_fitness.len(), 3);
    assert_eq!(summary.total_errors, 0);
    assert!(
        summary.gen_best_fitness[1] >= summary.gen_best_fitness[0],
        "gen2 best ({}) regressed below gen1 ({})",
        summary.gen_best_fitness[1], summary.gen_best_fitness[0]
    );
    assert!(
        summary.gen_best_fitness[2] >= summary.gen_best_fitness[1],
        "gen3 best ({}) regressed below gen2 ({})",
        summary.gen_best_fitness[2], summary.gen_best_fitness[1]
    );
    assert!(
        summary.gen_ticks[1] < summary.gen_ticks[0] && summary.gen_ticks[2] < summary.gen_ticks[0],
        "cached elite passthrough must reduce ticks in gen2/gen3: {:?}",
        summary.gen_ticks
    );
}

/// Counterexample E: O(1) hot-loop refactoring preserves 100% repeat determinism across independent runs.
#[test]
fn counterexample_hot_loop_repeat_determinism() {
    let w = load_weights_from_json(default_weights_path()).expect("load weights");
    let g = GenomeV4::decode(&w).expect("decode");
    let pool = Pool::new(1);
    let mut r1 = SimRunner::new(setup_world(3, WorldMode::OneByOne, None, &pool).unwrap(), g.clone());
    let mut r2 = SimRunner::new(setup_world(3, WorldMode::OneByOne, None, &pool).unwrap(), g);
    let t1 = r1.run_ticks(3_000);
    let t2 = r2.run_ticks(3_000);
    assert_eq!(t1, t2);
    assert_eq!(r1.metrics.state_hash, r2.metrics.state_hash);
    assert_eq!(r1.metrics.foot_evals, r2.metrics.foot_evals);
    assert_eq!(r1.creep_fingerprint(), r2.creep_fingerprint());
}
