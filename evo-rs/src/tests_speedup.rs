//! Counterexample & invariant tests for 3-cut speedup and 50k RCL 5 finish-line early stop:
//! - RCL 5 finish-line stop + Stage-3 zero-tick resume + v5 speed bonus ordering
//! - RCL 0 / unowned dead-state stop vs RCL 1 low-energy 0-creep passive regen non-stop boundary
//! - 3x3 sandbox room pruning & cronjob filtering invariants
//! - Deterministic cached elite passthrough monotonicity & tick savings across generations
//! - Repeat determinism after O(1) hot-loop array refactoring

use crate::evolve::{run_evolve_summary, EvolveConfig};
use crate::genome::{
    default_weights_path, load_weights_from_json, GenomeV4, OFF_EXTRA_SCALARS, OFF_RENEW_LINEAR,
    OFF_SPAWN_B2, TOTAL_WEIGHTS,
};
use crate::hands::{score_and_pick_foot, HandCounters, SatInfo};
use crate::runtime::{EvalRunMetrics, SimRunner};
use crate::scoring::{compute_score, ScoreMode};
use crate::sense::{cheb, read_room};
use crate::world::{setup_world, SimWorld, WorldMode};
use engine::atom;
use engine::coll::{self, Write};
use engine::doc::{Atom, Obj, Val};
use engine::world::RoomIdx;
use std::collections::HashMap;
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
    assert!(s_early.rcl5_bonus > s_late.rcl5_bonus && s_late.rcl5_bonus > s_near.rcl5_bonus);
    assert_eq!(s_near.rcl5_bonus, 0.0);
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

fn insert_test_creep(
    sim: &mut SimWorld,
    id: &str,
    room: RoomIdx,
    x: u8,
    y: u8,
    parts: &[&str],
    age_time: f64,
) {
    let rname = sim.world.meta.rooms[room as usize].name.clone();
    let mut obj = Obj::new();
    obj.set(atom!("_id"), Val::Str(id.into()));
    obj.set(atom!("type"), Val::Str("creep".into()));
    obj.set(atom!("name"), Val::Str(id.into()));
    obj.set(atom!("room"), Val::Str(rname.into()));
    obj.set(atom!("x"), Val::Num(x as f64));
    obj.set(atom!("y"), Val::Num(y as f64));
    obj.set(atom!("user"), Val::Str(sim.user_id.as_str().into()));
    obj.set(atom!("spawning"), Val::Bool(false));
    obj.set(atom!("fatigue"), Val::Num(0.0));
    obj.set(atom!("ageTime"), Val::Num(age_time));
    let body_arr: Vec<Val> = parts
        .iter()
        .map(|&pt| {
            let mut bp = Obj::new();
            bp.set(atom!("type"), Val::Str(pt.into()));
            bp.set(atom!("hits"), Val::Num(100.0));
            Val::Obj(bp)
        })
        .collect();
    let hits = (parts.len() * 100) as f64;
    obj.set(atom!("body"), Val::Arr(body_arr));
    obj.set(atom!("hits"), Val::Num(hits));
    obj.set(atom!("hitsMax"), Val::Num(hits));
    let cap = (parts.iter().filter(|&&p| p == "carry").count() * 50) as f64;
    obj.set(atom!("store"), Val::Obj(Obj::new()));
    obj.set(atom!("storeCapacity"), Val::Num(cap));
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Insert(obj)]).expect("insert creep");
}

fn find_open_tile_at_dist(sim: &SimWorld, cx: u8, cy: u8, min_d: u8, max_d: u8) -> (u8, u8) {
    let terrain = sim.world.terrain.get(sim.room_idx);
    let home = read_room(sim, sim.room_idx);
    for dy in -(max_d as i32)..=(max_d as i32) {
        for dx in -(max_d as i32)..=(max_d as i32) {
            let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
            if !(2..=47).contains(&nx) || !(2..=47).contains(&ny) { continue; }
            let (ux, uy) = (nx as u8, ny as u8);
            let d = cheb(ux, uy, cx, cy);
            if d < min_d || d > max_d || terrain.is_wall(ux, uy) { continue; }
            if home.structs.iter().any(|s| s.x == ux && s.y == uy)
                || home.sources.iter().any(|s| s.x == ux && s.y == uy)
            {
                continue;
            }
            return (ux, uy);
        }
    }
    panic!("no open tile at dist {min_d}..={max_d} from ({cx},{cy})");
}

/// Counterexample F: `ScoreMode::V5` eliminates early-RCL4 stalling inversion and enforces
/// a strict RCL 5 completion step + speed slope above any non-finishing RCL 4 score.
#[test]
fn counterexample_f_v5_debiased_rcl4_and_rcl5_step_monotonicity() {
    let early_rcl4_stalled = EvalRunMetrics {
        rcl: 4, cum_progress: 240_000, rcl2_tick: Some(3_000), rcl3_tick: Some(10_000),
        rcl4_tick: Some(23_000), rcl5_tick: None, ..Default::default()
    };
    let late_rcl4_pusher = EvalRunMetrics {
        rcl: 4, cum_progress: 310_000, rcl2_tick: Some(4_000), rcl3_tick: Some(14_000),
        rcl4_tick: Some(28_000), rcl5_tick: None, ..Default::default()
    };
    let s_stalled = compute_score(&early_rcl4_stalled, 50_000, ScoreMode::V5);
    let s_pusher = compute_score(&late_rcl4_pusher, 50_000, ScoreMode::V5);
    assert!(
        s_pusher.score > s_stalled.score,
        "RCL4 pusher ({}) must strictly beat early-RCL4 staller ({})",
        s_pusher.score, s_stalled.score
    );

    let near_rcl5_extreme = EvalRunMetrics {
        rcl: 4, cum_progress: 585_199, rcl2_tick: Some(1_000), rcl3_tick: Some(5_000),
        rcl4_tick: Some(10_000), rcl5_tick: None, ..Default::default()
    };
    let buzzer_rcl5 = EvalRunMetrics {
        rcl: 5, cum_progress: 585_200, rcl4_tick: Some(48_000), rcl5_tick: Some(50_000),
        ..Default::default()
    };
    let fast_rcl5 = EvalRunMetrics {
        rcl: 5, cum_progress: 585_200, rcl4_tick: Some(25_000), rcl5_tick: Some(35_000),
        ..Default::default()
    };
    let s_near = compute_score(&near_rcl5_extreme, 50_000, ScoreMode::V5);
    let s_buzzer = compute_score(&buzzer_rcl5, 50_000, ScoreMode::V5);
    let s_fast = compute_score(&fast_rcl5, 50_000, ScoreMode::V5);
    assert!(
        s_buzzer.score > s_near.score,
        "buzzer RCL5 ({}) must strictly beat 585,199 non-finisher ({})",
        s_buzzer.score, s_near.score
    );
    assert!(
        s_fast.score > s_buzzer.score,
        "fast RCL5 @35k ({}) must strictly beat buzzer RCL5 @50k ({})",
        s_fast.score, s_buzzer.score
    );
}

/// Counterexample G: global spawn brain's negative `spawn_drive` (`Idle`) raises `renew_gate = |spawn_drive|`,
/// shutting down both spawn-side renew execution and foot-side renew recall (`usize::MAX`).
#[test]
fn counterexample_g_idle_negative_spawn_drive_gates_renew_and_foot() {
    let pool = Pool::new(1);
    let parts = ["work", "carry", "move", "move"];
    let mut base_w = vec![0.0; TOTAL_WEIGHTS];
    base_w[OFF_RENEW_LINEAR] = 0.8; // exact creep_renew_score == +0.8
    base_w[OFF_EXTRA_SCALARS] = 5.0; // strong renew_foot_bias when allowed

    // 1. Mild Idle (spawn_drive = -0.2 -> renew_gate = 0.2 < 0.8): foot recalls & spawn renews.
    let mut w_mild = base_w.clone();
    w_mild[OFF_SPAWN_B2] = -0.2;
    let g_mild = GenomeV4::decode(&w_mild).expect("decode mild idle");
    let mut sim_mild = setup_world(3, WorldMode::OneByOne, None, &pool).expect("setup mild");
    let sp = read_room(&sim_mild, sim_mild.room_idx).spawns[0].clone();
    let (fx, fy) = find_open_tile_at_dist(&sim_mild, sp.x, sp.y, 3, 4);
    let r_mild_idx = sim_mild.room_idx;
    insert_test_creep(&mut sim_mild, "worker_mild", r_mild_idx, fx, fy, &parts, 800.0);
    set_home_spawn_energy(&mut sim_mild, 300.0);
    let home_mild = read_room(&sim_mild, sim_mild.room_idx);
    let c_mild = home_mild.creeps.iter().find(|c| c.id == "worker_mild").expect("worker_mild");
    let mut hc = HandCounters::default();
    let pick_mild = score_and_pick_foot(
        &sim_mild, c_mild, 0, &[], Some(&sp), &g_mild, None, false, &[], &[], 0.0,
        &HashMap::new(), &SatInfo::with_slots(0), false, 300, 300, 0.2, &[], &mut hc,
    );
    assert_eq!(pick_mild.map(|p| p.0), Some(usize::MAX), "mild Idle (gate=0.2 < 0.8) should pick renew");
    let mut r_mild = SimRunner::new(sim_mild, g_mild);
    r_mild.spawn_relocated = true;
    r_mild.run_ticks(12);
    assert!(r_mild.metrics.renew_actions >= 1, "mild Idle must execute renew, got {}", r_mild.metrics.renew_actions);

    // 2. Deep Idle (spawn_drive = -2.0 -> renew_gate = 2.0 > 0.8): foot never recalls & spawn never renews.
    let mut w_deep = base_w;
    w_deep[OFF_SPAWN_B2] = -2.0;
    let g_deep = GenomeV4::decode(&w_deep).expect("decode deep idle");
    let mut sim_deep = setup_world(3, WorldMode::OneByOne, None, &pool).expect("setup deep");
    let (ax, ay) = find_open_tile_at_dist(&sim_deep, sp.x, sp.y, 1, 1);
    let r_deep_idx = sim_deep.room_idx;
    insert_test_creep(&mut sim_deep, "worker_deep", r_deep_idx, ax, ay, &parts, 800.0);
    set_home_spawn_energy(&mut sim_deep, 300.0);
    let home_deep = read_room(&sim_deep, sim_deep.room_idx);
    let c_deep = home_deep.creeps.iter().find(|c| c.id == "worker_deep").expect("worker_deep");
    let pick_deep = score_and_pick_foot(
        &sim_deep, c_deep, 0, &[], Some(&sp), &g_deep, None, false, &[], &[], 0.0,
        &HashMap::new(), &SatInfo::with_slots(0), false, 300, 300, 2.0, &[], &mut hc,
    );
    assert_ne!(
        pick_deep.map(|p| p.0), Some(usize::MAX),
        "deep Idle (gate=2.0 > 0.8) must never recall creep for renew: {pick_deep:?}"
    );
    let mut r_deep = SimRunner::new(sim_deep, g_deep);
    r_deep.spawn_relocated = true;
    r_deep.run_ticks(12);
    assert_eq!(r_deep.metrics.renew_actions, 0, "deep Idle must execute 0 renews");
    let after_deep = read_room(&r_deep.sim, r_deep.sim.room_idx);
    assert!(after_deep.energy_avail >= 300, "spawn energy must not be drained, got {}", after_deep.energy_avail);
}

/// Counterexample H: 4-seed 2-probe lossless funnel evaluates champion on all 4 seeds with 0 errors
/// while cutting simulation ticks strictly below both full-seed brute-force and 4-seed funnel baselines.
#[test]
fn counterexample_h_two_seed_probe_funnel_lossless_and_tick_savings() {
    let cfg = EvolveConfig {
        mode: WorldMode::OneByOne,
        seeds: vec![5, 3, 2, 7],
        warm_start_paths: vec![default_weights_path().to_string()],
        pop: 8,
        elites: 3,
        gens: 2,
        rungs: [120, 240, 360],
        slice_ticks: None,
        threads: 2,
        score_mode: ScoreMode::V5,
        rng_seed: 202606,
        sigma: 0.2,
        out_path: None,
        checkpoint_path: None,
    };
    let summary = run_evolve_summary(cfg).expect("run_evolve_summary");
    assert_eq!(summary.total_errors, 0);
    assert_eq!(summary.champion.seeds.len(), 4, "champion must be evaluated on all 4 seeds");
    let champ_seeds: Vec<u64> = summary.champion.seeds.iter().map(|s| s.seed).collect();
    assert_eq!(champ_seeds, vec![5, 3, 2, 7]);
    // Gen1 4-seed funnel without 2-seed probe = 8*4*120 + 6*4*120 + 5*4*120 = 9,120;
    // Gen2 4-seed funnel without 2-seed probe = 5*4*120 + 3*4*120 + 3*4*120 = 5,280 (sum = 14,400);
    // Full 4-seed brute-force across 2 gens = 2 * 8 * 4 * 360 = 23,040.
    assert!(
        summary.gen_ticks[0] < 9_120 && summary.gen_ticks[1] < 5_280,
        "2-seed probe must reduce per-gen ticks below 4-seed funnel: {:?}",
        summary.gen_ticks
    );
    assert!(
        summary.total_ticks < 14_400,
        "total_ticks ({}) must beat 4-seed funnel baseline (14,400) and brute-force (23,040)",
        summary.total_ticks
    );
}
