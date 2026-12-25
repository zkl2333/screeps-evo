//! Unit tests for multi-RCL5 ecological niche preservation (`sprint` multi-seed + `remote` CLAIM)
//! and real `krebs` 1x1 multi-room replay recording & blind-seed firewall.

use crate::evolve_io::cand_to_json;
use crate::genome::{default_weights_path, load_weights_from_json, GenomeV4, TOTAL_WEIGHTS};
use crate::hands::norm_world_dist;
use crate::nav::{compute_move_physics, NavCache, RoomNav};
use crate::replay::{record_replay_json, ReplayConfig};
use crate::runtime::{EvalRunMetrics, SimRunner};
use crate::scoring::{compute_score, select_ecological_elites, CandidateEval, ScoreMode, SeedEvalResult};
use crate::sense::{cheb, ObjInfo};
use crate::world::{setup_world, WorldMode};
use crate::world_init::{has_open_exit, spawn_spot};
use engine::atom;
use engine::doc::Val;
use engine::room_name::RoomXY;
use engine::world::RoomIdx;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use util::pool::Pool;

#[allow(clippy::too_many_arguments)]
fn make_eval(
    id: usize,
    cums: [u64; 3],
    r5: [Option<u64>; 3],
    r4: [Option<u64>; 3],
    rem_e: f64,
    res_act: u64,
    fit_bias: f64,
) -> CandidateEval {
    let seeds = [3u64, 2, 7]
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            let mut m = EvalRunMetrics::default();
            m.rcl = if r5[i].is_some() { 5 } else if r4[i].is_some() { 4 } else { 3 };
            m.cum_progress = cums[i];
            m.rcl4_tick = r4[i];
            m.rcl5_tick = r5[i];
            m.energy_cap = 300;
            m.state_hash = (id as u64 + 1).wrapping_mul(10_007).wrapping_add(i as u64);
            if i == 0 {
                m.remote_harvested_energy = rem_e;
                m.reserve_actions = res_act;
            }
            let mut sc = compute_score(&m, 50_000, ScoreMode::V5);
            sc.fitness = fit_bias + i as f64;
            SeedEvalResult { seed: s, metrics: m, score: sc }
        })
        .collect();
    CandidateEval::summarize(id, format!("c{id}"), vec![0.0; 4], seeds)
}

#[test]
fn eco_elites_sprint_multi_rcl5_and_remote_claim_protection() {
    let mut pool = Vec::new();
    // 10 high-fitness generalists with massive remote mining but zero CLAIM reserve.
    for i in 0..10usize {
        pool.push(make_eval(
            i,
            [240_000, 220_000, 200_000],
            [None; 3],
            [Some(30_000), Some(32_000), Some(34_000)],
            200_000.0 - i as f64 * 1_000.0,
            0,
            500_000.0 - i as f64 * 1_000.0,
        ));
    }
    // 3 single-seed RCL5 variants with weak 2nd seed (compete for sprint slot 1).
    let peak_fast_idx = pool.len();
    pool.push(make_eval(
        peak_fast_idx,
        [585_200, 120_000, 90_000],
        [Some(46_850), None, None],
        [Some(22_000), None, None],
        50_000.0,
        0,
        120_000.0,
    ));
    let peak_alt_idx = pool.len();
    pool.push(make_eval(
        peak_alt_idx,
        [585_200, 140_000, 95_000],
        [Some(47_200), None, None],
        [Some(22_500), None, None],
        50_000.0,
        0,
        119_000.0,
    ));
    // Multi-map near-RCL5 candidate: slower peak than peak_alt, but huge second_seed_cum = 540,000!
    let multi_near_idx = pool.len();
    pool.push(make_eval(
        multi_near_idx,
        [585_200, 540_000, 210_000],
        [Some(48_500), None, None],
        [Some(24_000), Some(26_000), Some(35_000)],
        60_000.0,
        0,
        115_000.0,
    ));
    // Lone CLAIM reserver with lower total remote energy than non-claimers.
    let claimer_idx = pool.len();
    pool.push(make_eval(
        claimer_idx,
        [180_000, 160_000, 150_000],
        [None; 3],
        [Some(36_000), None, None],
        25_000.0,
        42,
        90_000.0,
    ));

    assert_eq!(pool[peak_fast_idx].rcl5_count, 1);
    assert_eq!(pool[peak_fast_idx].second_seed_cum, 120_000);
    assert_eq!(pool[multi_near_idx].rcl5_count, 1);
    assert_eq!(pool[multi_near_idx].second_seed_cum, 540_000);
    let j = cand_to_json(&pool[multi_near_idx], false);
    assert_eq!(j.get("rcl5Count").and_then(|v| v.as_f64()), Some(1.0));
    assert_eq!(j.get("secondSeedCum").and_then(|v| v.as_f64()), Some(540_000.0));

    let picks = select_ecological_elites(&pool, 12);
    assert_eq!(picks.len(), 12);
    let sprint_ids: Vec<usize> = picks.iter().filter(|p| p.bucket == "sprint").map(|p| p.index).collect();
    assert_eq!(
        sprint_ids,
        vec![peak_fast_idx, peak_alt_idx, multi_near_idx],
        "sprint must preserve top-2 fastest peaks + highest second_seed_cum multi-map candidate: {picks:?}"
    );
    let remote_ids: Vec<usize> = picks.iter().filter(|p| p.bucket == "remote").map(|p| p.index).collect();
    assert!(
        remote_ids.contains(&claimer_idx),
        "remote bucket must preserve CLAIM reserver against high-remote non-claimers: {picks:?}"
    );
}

#[test]
fn replay_records_multiroom_frames_and_enforces_blind_firewall() {
    let blocked = record_replay_json(&ReplayConfig {
        mode: WorldMode::OneByOne,
        seed: 11,
        max_ticks: 20,
        sample_every: 10,
        weights_path: default_weights_path().into(),
        allow_blind: false,
        out_path: String::new(),
    });
    assert!(blocked.is_err(), "blind seed 11 must be rejected without --allow-blind-seed");

    let doc = record_replay_json(&ReplayConfig {
        mode: WorldMode::OneByOne,
        seed: 7,
        max_ticks: 150,
        sample_every: 50,
        weights_path: default_weights_path().into(),
        allow_blind: false,
        out_path: String::new(),
    })
    .expect("short 1x1 replay");

    let rooms = doc.get("rooms").and_then(|v| v.as_array()).expect("rooms array");
    assert!(rooms.len() >= 2, "expected home + adjacent remote rooms, got {}", rooms.len());
    for (i, rm) in rooms.iter().enumerate() {
        let terrain = rm.get("terrain").and_then(|v| v.as_str()).expect("terrain string");
        assert_eq!(terrain.len(), 2500, "room {i} terrain length must be 2500");
        assert!(terrain.bytes().all(|b| matches!(b, b'0' | b'1' | b'2')));
    }
    assert_eq!(rooms[0].get("isHome").and_then(|v| v.as_bool()), Some(true));

    let frames = doc.get("frames").and_then(|v| v.as_array()).expect("frames array");
    assert!(frames.len() >= 4, "expected >= 4 frames (t=1,50,100,150), got {}", frames.len());
    for f in frames {
        let g = f.get("g").and_then(|v| v.as_array()).expect("global metrics");
        assert_eq!(g.len(), 12);
        let rf = f.get("r").and_then(|v| v.as_array()).expect("room frames");
        assert_eq!(rf.len(), rooms.len());
    }
    let summary = doc.get("summary").expect("summary");
    assert_eq!(summary.get("errors").and_then(|v| v.as_f64()), Some(0.0));
}

#[test]
fn counterexample_speedrun_arena_fairness_and_connectivity() {
    let pool = Pool::new(1);
    for seed in [3u64, 2, 7, 5, 10, 13] {
        let sim = setup_world(seed, WorldMode::Speedrun, None, &pool).expect("setup speedrun");
        let w = &sim.world;
        let count_type = |r: RoomIdx, ty: &str| {
            w.rooms[r as usize].objects.iter().filter(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some(ty)).count()
        };
        let home_src = count_type(sim.room_idx, "source");
        assert!(home_src >= 2, "seed {seed} home {} has only {home_src} source(s)", sim.room_name);
        assert!((9..=12).contains(&sim.adj_rooms.len()), "seed {seed} adj_rooms={} out of 9..=12", sim.adj_rooms.len());

        let mut open_set: BTreeSet<RoomIdx> = BTreeSet::new();
        open_set.insert(sim.room_idx);
        let mut total_src = home_src;
        for &adj in &sim.adj_rooms {
            assert_eq!(w.rooms[adj as usize].info.get(atom!("status")).and_then(Val::as_str), Some("normal"));
            assert_eq!(count_type(adj, "keeperLair"), 0, "seed {seed} adj room has keeperLair");
            assert_eq!(count_type(adj, "invaderCore"), 0, "seed {seed} adj room has invaderCore");
            let s = count_type(adj, "source");
            assert!(s >= 1, "seed {seed} adj room {} has 0 sources (highway leak)", w.meta.rooms[adj as usize].name);
            total_src += s;
            open_set.insert(adj);
        }
        assert!(total_src >= 17, "seed {seed} total sources {total_src} < 17");

        // Independent BFS through real non-wall border tiles within open_set must reach every adj_room.
        let mut reached = BTreeSet::new();
        let mut q = VecDeque::new();
        reached.insert(sim.room_idx);
        q.push_back(sim.room_idx);
        while let Some(cur) = q.pop_front() {
            let xy = w.meta.rooms[cur as usize].xy;
            for (dx, dy) in [(0, -1), (1, 0), (0, 1), (-1, 0)] {
                if let Some(nb) = w.meta.idx(RoomXY::new(xy.x + dx, xy.y + dy)) {
                    if open_set.contains(&nb) && !reached.contains(&nb) && has_open_exit(w, cur, nb, dx, dy) {
                        reached.insert(nb);
                        q.push_back(nb);
                    }
                }
            }
        }
        assert_eq!(reached, open_set, "seed {seed} open_set not connected via real exits");

        for ri in 0..w.rooms.len() as RoomIdx {
            if w.meta.rooms[ri as usize].removed || open_set.contains(&ri) {
                continue;
            }
            assert_eq!(w.rooms[ri as usize].info.get(atom!("status")).and_then(Val::as_str), Some("out of borders"));
            assert!(w.rooms[ri as usize].objects.is_empty(), "seed {seed} closed room {ri} still has objects");
            assert!(!w.active.contains(ri), "seed {seed} closed room {ri} still active");
        }
        assert!(w.config.disabled_cronjobs.iter().any(|c| c == "genInvaders"));
        assert!(!w.config.disabled_cronjobs.iter().any(|c| c == "roomsForceUpdate"));
    }
}

#[test]
fn counterexample_speedrun_nav_avoids_keeper_forbidden_rooms() {
    let pool = Pool::new(1);
    let sim = setup_world(7, WorldMode::Speedrun, None, &pool).expect("setup speedrun seed 7");
    let w = &sim.world;
    let open_set: BTreeSet<RoomIdx> = std::iter::once(sim.room_idx).chain(sim.adj_rooms.iter().copied()).collect();

    // Find a diagonal pair of open rooms separated by a forbidden room (e.g. keeperLair E6S4 between E6S3 and E7S4).
    let mut pair: Option<(RoomIdx, RoomIdx)> = None;
    for &a in &open_set {
        let axy = w.meta.rooms[a as usize].xy;
        for (dx, dy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let Some(b) = w.meta.idx(RoomXY::new(axy.x + dx, axy.y + dy)) else { continue };
            if !open_set.contains(&b) { continue; }
            let c1 = w.meta.idx(RoomXY::new(axy.x + dx, axy.y));
            let c2 = w.meta.idx(RoomXY::new(axy.x, axy.y + dy));
            let has_forb = c1.is_some_and(|r| !open_set.contains(&r)) || c2.is_some_and(|r| !open_set.contains(&r));
            let has_open_turn = c1.is_some_and(|r| open_set.contains(&r)) || c2.is_some_and(|r| open_set.contains(&r));
            if has_forb && has_open_turn {
                pair = Some((a, b));
                break;
            }
        }
        if pair.is_some() { break; }
    }
    let (r_a, r_b) = pair.expect("expected diagonal open pair flanking a forbidden room in speedrun seed 7");
    let (ax, ay) = spawn_spot(w, r_a).expect("walkable tile in r_a");
    let (bx, by) = spawn_spot(w, r_b).expect("walkable tile in r_b");

    let mut creep = ObjInfo {
        id: "scout1".into(), room: r_a, room_name: w.meta.rooms[r_a as usize].name.to_string(),
        kind: "creep".into(), x: ax, y: ay, energy: 0.0, cap: 50.0, hits: 100.0, hits_max: 100.0,
        progress: 0.0, progress_total: 0.0, level: 0, ttl: 1500.0, regen_ticks: 0.0, downgrade_ticks: 0.0,
        fatigue: 0.0, spawning: false, mine: true, owned_by_other: false, res_mine: false, res_other: false,
        res_ticks: 0.0, struct_type: String::new(), work: 0, carry: 1, move_p: 1, claim: 0,
        has_attack: false, owner_name: None,
    };
    let tier = compute_move_physics(&creep);
    let room_nav: BTreeMap<RoomIdx, RoomNav> = BTreeMap::new();
    let mut nav = NavCache::default();
    let mut pf = None;
    let mut steps = 0usize;
    let mut reached = false;
    for _ in 0..350 {
        if creep.room == r_b && cheb(creep.x, creep.y, bx, by) <= 1 {
            reached = true;
            break;
        }
        let Some((nr, nx, ny)) = nav.next_step(&sim, &mut pf, &creep, (r_b, bx, by), 1, tier, false, &room_nav, &[]) else {
            break;
        };
        assert!(
            open_set.contains(&nr),
            "path entered forbidden room {} at ({nx},{ny}) on step {steps}",
            w.meta.rooms[nr as usize].name
        );
        creep.room = nr;
        creep.x = nx;
        creep.y = ny;
        steps += 1;
    }
    assert!(steps > 0 && reached, "failed to reach goal across 2-hop bypass (steps={steps}, reached={reached})");
    assert!(nav.pf_cache_hits > 0, "expected cached cross-room path reuse");
}

#[test]
fn counterexample_speedrun_dist_norm_and_determinism_fork() {
    for d in [0u32, 1, 40, 80] {
        assert_eq!(norm_world_dist(d, WorldMode::Speedrun).to_bits(), norm_world_dist(d, WorldMode::OneByOne).to_bits());
    }
    assert!(norm_world_dist(80, WorldMode::Speedrun) < norm_world_dist(100, WorldMode::Speedrun));
    assert!(norm_world_dist(100, WorldMode::Speedrun) < norm_world_dist(200, WorldMode::Speedrun));
    assert!(norm_world_dist(200, WorldMode::Speedrun) < norm_world_dist(250, WorldMode::Speedrun));
    assert_eq!(norm_world_dist(100, WorldMode::OneByOne), 1.0);
    assert_eq!(norm_world_dist(200, WorldMode::OneByOne), 1.0);

    let weights = load_weights_from_json("data/v5-pure-rcl5-50k-6seeds-g30-elite9-rcl5.json")
        .or_else(|_| load_weights_from_json(default_weights_path()))
        .unwrap_or_else(|_| (0..TOTAL_WEIGHTS).map(|i| (((i.wrapping_mul(2_654_435_761)) & 0xff) as f64 / 128.0 - 1.0) * 0.1).collect());
    let g = GenomeV4::decode(&weights).expect("decode weights");
    let pool = Pool::new(1);

    let mut o1 = SimRunner::new(setup_world(3, WorldMode::OneByOne, None, &pool).unwrap(), g.clone());
    let mut o2 = SimRunner::new(setup_world(3, WorldMode::OneByOne, None, &pool).unwrap(), g.clone());
    o1.run_ticks(300);
    o2.run_ticks(300);
    assert_eq!(o1.metrics.state_hash, o2.metrics.state_hash);
    assert_eq!(o1.metrics.errors, 0);

    let mut sp_full = SimRunner::new(setup_world(7, WorldMode::Speedrun, None, &pool).unwrap(), g.clone());
    let mut sp_base = SimRunner::new(setup_world(7, WorldMode::Speedrun, None, &pool).unwrap(), g);
    let ran_full = sp_full.run_ticks(600);
    let ran1 = sp_base.run_ticks(300);
    let mut sp_fork = sp_base.clone_state();
    let ran2 = sp_fork.run_ticks(300);
    assert_eq!(ran_full, 600);
    assert_eq!(ran1 + ran2, 600);
    assert_eq!(sp_full.metrics.tick, sp_fork.metrics.tick);
    assert_eq!(sp_full.metrics.state_hash, sp_fork.metrics.state_hash);
    assert_eq!(sp_full.metrics.errors, 0);
    assert_eq!(sp_fork.metrics.errors, 0);
}
