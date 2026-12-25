//! Phase 2 automated verification suite: neural parity, 3-part factorization counterexample,
//! full-organ funnel resume & fork isolation counterexample, ecological elites / v5 scoring /
//! blind-seed firewall counterexample, real sandbox emergence, and `< 500` line-count gate.

use crate::body::{compose_continuous_body, mutate_gaussian, Rng, SpawnAction};
use crate::cma_es::{generate_offspring, SepCmaEs};
use crate::genome::{
    default_warm_start_paths, default_weights_path, load_warm_start_entries,
    load_weights_from_json, parse_warm_start_entries, GenomeV4, OFF_EXTRA_SCALARS, OFF_INFRA_B,
    OFF_SPAWN_B2, TOTAL_WEIGHTS,
};
use crate::hands::build_base_candidates;
use crate::infra::run_infra_step;
use crate::intents::IntentBuilder;
use crate::runtime::{EvalRunMetrics, SimRunner};
use crate::scoring::{
    check_training_seeds, compute_score, select_ecological_elites, CandidateEval, ScoreMode,
    SeedEvalResult,
};
use crate::sense::read_room;
use crate::supply::FieldContext;
use crate::world::{setup_world, WorldMode};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use util::json::Json;
use util::pool::Pool;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(diff < tol, "{label}: actual={actual} expected={expected} diff={diff} tol={tol}");
}

#[test]
fn neural_parity_with_node_evo_v4() {
    let weights = load_weights_from_json(default_weights_path()).expect("load elite1-infra weights");
    assert_eq!(weights.len(), TOTAL_WEIGHTS);
    let g = GenomeV4::decode(&weights).expect("decode elite1-infra");

    assert_eq!(g.scalars.patience_ticks, 94);
    assert_close(g.scalars.foot_stickiness, 1.082362844493454, 1e-6, "foot_stickiness");
    assert_close(g.scalars.fatigue_road_weight, 0.9814407286456446, 1e-6, "fatigue_road_weight");
    assert_close(g.scalars.claim_scale, 0.6831219480168599, 1e-6, "claim_scale");
    assert_eq!(g.scalars.road_heat_threshold, 9);
    assert_close(g.scalars.tug_priority_bias, -1.47715, 1e-6, "tug_priority_bias");
    assert_close(g.scalars.renew_foot_bias, -0.36478, 1e-6, "renew_foot_bias");
    assert_close(g.scalars.feed_foot_bias, -6.0, 1e-6, "feed_foot_bias");
    assert_close(g.scalars.renew_action_bias, 0.34509, 1e-6, "renew_action_bias");
    assert_close(g.scalars.drop_action_bias, -6.0, 1e-6, "drop_action_bias");
    assert_close(g.scalars.free_transfer_bias, -6.0, 1e-6, "free_transfer_bias");
    assert_close(g.scalars.take_exec_gate, -6.0, 1e-6, "take_exec_gate");
    assert_close(g.scalars.spawn_relocate_gate, 0.71337, 1e-6, "spawn_relocate_gate");

    let sp_in: [f64; 22] = std::array::from_fn(|i| (i as f64 * 0.7 + 0.1).sin() * 0.8);
    let sp = g.forward_spawn_and_infra(&sp_in);
    let exp_spawn_out = [
        -0.7732039240836592, -0.8427607097809502, -1.097328078049444,
        -5.539667080961998, -1.5878972740383632, -0.04579583067214005,
    ];
    let exp_infra_out = [
        1.8154845538480293, 1.7134691476308337, -0.7800027445855531,
        1.9058506310702579, 1.7666347837201628,
    ];
    for (i, &e) in exp_spawn_out.iter().enumerate() {
        assert_close(sp.spawn_out[i], e, 1e-6, &format!("spawn_out[{i}]"));
    }
    for (i, &e) in exp_infra_out.iter().enumerate() {
        assert_close(sp.infra_out[i], e, 1e-6, &format!("infra_out[{i}]"));
    }
    let ft_in: [f64; 28] = std::array::from_fn(|i| (i as f64 * 0.43 - 0.2).cos() * 0.7);
    assert_close(g.score_foot_candidate(&ft_in), -0.07953251973685393, 1e-6, "foot_score");

    let synth: Vec<f64> = (0..TOTAL_WEIGHTS).map(|i| (i as f64 * 0.13 + 0.5).sin() * 0.9).collect();
    let gs = GenomeV4::decode(&synth).expect("decode synthetic genome");
    let m_in: [f64; 10] = std::array::from_fn(|i| ((i * 3 + 1) % 11) as f64 / 10.0 - 0.5);
    assert_close(gs.take_mlp.forward(&m_in), -1.6442927544793846, 1e-6, "take_mlp");
    assert_close(gs.give_mlp.forward(&m_in), -1.6341414545308026, 1e-6, "give_mlp");
    assert_close(gs.drop_mlp.forward(&m_in), -1.6042546261140782, 1e-6, "drop_mlp");
}

/// Counterexample 1: 3-part factored foot scorer matches full 28x16 matmul within < 1e-11
/// across all three g40 warm-start elites plus random synthetic genomes.
#[test]
fn counterexample_factored_foot_math_exact() {
    let mut genomes: Vec<GenomeV4> = Vec::new();
    for p in default_warm_start_paths() {
        let w = load_weights_from_json(p).expect("load warm-start");
        genomes.push(GenomeV4::decode(&w).expect("decode warm-start"));
    }
    let mut rng = Rng::new(42_4242);
    for _ in 0..2 {
        let rw: Vec<f64> = (0..TOTAL_WEIGHTS).map(|_| rng.gauss() * 1.5).collect();
        genomes.push(GenomeV4::decode(&rw).expect("decode random"));
    }
    let mut max_err = 0.0f64;
    for (gi, g) in genomes.iter().enumerate() {
        for ctype in 0..=8u8 {
            let self_vec: [f64; 6] = std::array::from_fn(|_| rng.next_u01());
            let ttl_r = rng.next_u01();
            let cost_r = rng.next_u01();
            let val_n = rng.next_u01();
            let urg = rng.next_u01();
            let sf: [f64; 5] = std::array::from_fn(|_| rng.next_u01());
            let dist_n = rng.next_u01();
            let cross = if ctype % 2 == 0 { 1.0 } else { 0.0 };
            let claimed = rng.next_u01();
            let locked = if ctype % 3 == 0 { 1.0 } else { 0.0 };

            let mut full_in = [0.0f64; 28];
            full_in[0..6].copy_from_slice(&self_vec);
            if ctype <= 6 { full_in[6 + ctype as usize] = 1.0; }
            else if ctype == 7 { full_in[21] = 1.0; }
            else { full_in[22] = 1.0; }
            full_in[13] = dist_n;
            full_in[14] = cross;
            full_in[15] = val_n;
            full_in[16] = claimed;
            full_in[17] = urg;
            full_in[18] = locked;
            full_in[19] = ttl_r;
            full_in[20] = cost_r;
            full_in[23..28].copy_from_slice(&sf);

            let ref_s = g.score_foot_candidate(&full_in);
            let cr_h = g.precompute_foot_creep(&self_vec, ttl_r, cost_r);
            let ca_h = g.precompute_foot_cand(ctype, val_n, urg, &sf);
            let fac_s = g.score_foot_factored(&cr_h, &ca_h, dist_n, cross, claimed, locked);
            let err = (ref_s - fac_s).abs();
            if err > max_err { max_err = err; }
            assert!(err < 1e-11, "g={gi} ctype={ctype}: ref={ref_s} fac={fac_s} err={err}");
        }
    }
    assert!(max_err < 1e-11);
}

/// Counterexample 2: Full-organ 0->4000->10000 in-memory resume is bit-exact to continuous 0->10000,
/// and forking two mutated children from the 4000-tick mother never mutates the mother's state hash.
#[test]
fn counterexample_full_organ_resume_and_fork_isolation() {
    let w = load_weights_from_json(default_weights_path()).expect("load elite1");
    let g = GenomeV4::decode(&w).expect("decode elite1");
    let pool = Pool::new(1);

    let mut cont = SimRunner::new(setup_world(2, WorldMode::OneByOne, None, &pool).unwrap(), g.clone());
    cont.run_ticks(10_000);

    let mut mother = SimRunner::new(setup_world(2, WorldMode::OneByOne, None, &pool).unwrap(), g);
    mother.run_ticks(4_000);
    let mother_hash_before = mother.metrics.state_hash;
    let mother_fp_before = mother.creep_fingerprint();

    // Fork two children with distinct genomes and advance them.
    let mut rng = Rng::new(777);
    let wc1: Vec<f64> = w.iter().map(|&x| (x + rng.gauss() * 0.25).clamp(-6.0, 6.0)).collect();
    let wc2: Vec<f64> = w.iter().map(|&x| (x + rng.gauss() * 0.35).clamp(-6.0, 6.0)).collect();
    let mut ch1 = mother.fork_with_genome(GenomeV4::decode(&wc1).unwrap());
    let mut ch2 = mother.fork_with_genome(GenomeV4::decode(&wc2).unwrap());
    ch1.run_ticks(400);
    ch2.run_ticks(400);

    // Mother snapshot must remain bit-identical after children execute.
    mother.refresh_metrics();
    assert_eq!(mother.metrics.state_hash, mother_hash_before, "mother hash corrupted by child fork");
    assert_eq!(mother.creep_fingerprint(), mother_fp_before, "mother creeps corrupted by child fork");

    // Resume from mother to 10,000 ticks must match continuous 0->10,000 bit-for-bit.
    let mut resumed = mother.clone_state();
    resumed.run_ticks(6_000);
    assert_eq!(cont.metrics.state_hash, resumed.metrics.state_hash);
    assert_eq!(cont.metrics.rcl, resumed.metrics.rcl);
    assert_eq!(cont.metrics.progress.to_bits(), resumed.metrics.progress.to_bits());
    assert_eq!(cont.metrics.cum_progress, resumed.metrics.cum_progress);
    assert_eq!(cont.metrics.alive_creeps, resumed.metrics.alive_creeps);
    assert_eq!(cont.metrics.ext_built, resumed.metrics.ext_built);
    assert_eq!(cont.metrics.pf_calls, resumed.metrics.pf_calls);
    assert_eq!(cont.creep_fingerprint(), resumed.creep_fingerprint());
}

fn mock_cand(id: usize, rcl: u32, cum: u64, cap: i64, res: u64, rem_e: f64, fit_by_seed: [f64; 3]) -> CandidateEval {
    let seeds = [3u64, 2, 7].into_iter().enumerate().map(|(i, s)| {
        let mut m = EvalRunMetrics::default();
        m.rcl = rcl; m.cum_progress = cum; m.energy_cap = cap;
        m.reserve_actions = if i == 0 { res } else { 0 };
        m.remote_harvested_energy = if i == 0 { rem_e } else { 0.0 };
        let mut sc = compute_score(&m, 25_000, ScoreMode::V5);
        sc.fitness = fit_by_seed[i];
        SeedEvalResult { seed: s, metrics: m, score: sc }
    }).collect();
    CandidateEval::summarize(id, format!("mock{id}"), vec![0.0; 4], seeds)
}

/// Counterexample 3: eco elites preserve high-cap infra + remote-reserve + floor specialists;
/// v5 scoring prefers higher final progress / RCL4 over early-RCL3 low stamina; blind seeds blocked.
#[test]
fn counterexample_eco_elites_v5_scoring_and_blind_firewall() {
    let mut pop = Vec::new();
    for i in 0..8 {
        pop.push(mock_cand(i, 3, 60_000, 300, 0, 0.0, [200_000.0 - i as f64 * 100.0; 3]));
    }
    pop.push(mock_cand(8, 2, 40_000, 550, 0, 0.0, [40_000.0; 3])); // high-cap infra specialist
    pop.push(mock_cand(9, 2, 35_000, 300, 4, 800.0, [35_000.0; 3])); // remote reserve specialist
    pop.push(mock_cand(10, 3, 55_000, 300, 0, 0.0, [199_999.0, 199_999.0, 199_999.0])); // worst-seed floor?

    let picks = select_ecological_elites(&pop, 8);
    let ids: Vec<usize> = picks.iter().map(|p| p.index).collect();
    assert!(ids.contains(&8), "infra 550-cap specialist must survive: {ids:?}");
    assert!(ids.contains(&9), "remote reserve specialist must survive: {ids:?}");

    // Smoothed infra niche: without any 550-cap candidate, a 350-cap (1 ext) seed must survive.
    let mut pop350: Vec<CandidateEval> = (0..8)
        .map(|i| mock_cand(i, 3, 60_000, 300, 0, 0.0, [200_000.0 - i as f64 * 100.0; 3]))
        .collect();
    let mut seed350 = mock_cand(8, 2, 40_000, 350, 0, 0.0, [40_000.0; 3]);
    seed350.total_ext_built = 1;
    pop350.push(seed350.clone());
    let ids350: Vec<usize> = select_ecological_elites(&pop350, 8).iter().map(|p| p.index).collect();
    assert!(ids350.contains(&8), "350-cap (1 ext) infra seed must survive without 550-cap rivals: {ids350:?}");

    // When both 550-cap and 350-cap exist and quota is tight (elites=4 -> q_infra=1), 550 ranks ahead of 350.
    let mut pop_both = pop350.clone();
    let mut seed550 = mock_cand(9, 2, 38_000, 550, 0, 0.0, [38_000.0; 3]);
    seed550.total_ext_built = 5;
    pop_both.push(seed550);
    let picks_tight = select_ecological_elites(&pop_both, 4);
    let infra_picks: Vec<usize> = picks_tight.iter().filter(|p| p.bucket == "infra").map(|p| p.index).collect();
    assert_eq!(infra_picks, vec![9], "550-cap must outrank 350-cap in infra bucket: {picks_tight:?}");

    // Early funnel mapping check: when CandidateEval.id != slice index, mapping via cands[p.index].id preserves infra & remote seeds.
    let mut stage2_slice = vec![
        mock_cand(100, 3, 60_000, 300, 0, 0.0, [200_000.0; 3]),
        mock_cand(101, 3, 59_000, 300, 0, 0.0, [199_000.0; 3]),
        mock_cand(102, 3, 58_000, 300, 0, 0.0, [198_000.0; 3]),
        mock_cand(103, 3, 57_000, 300, 0, 0.0, [197_000.0; 3]),
        mock_cand(104, 3, 56_000, 300, 0, 0.0, [196_000.0; 3]),
        mock_cand(105, 3, 55_000, 300, 0, 0.0, [195_000.0; 3]),
        mock_cand(142, 2, 12_000, 350, 0, 0.0, [12_000.0; 3]), // low early-rung infra seed
        mock_cand(177, 2, 10_000, 300, 2, 300.0, [10_000.0; 3]), // low early-rung remote seed
    ];
    stage2_slice[6].total_ext_built = 1;
    let mapped_ids: Vec<usize> = select_ecological_elites(&stage2_slice, 6)
        .into_iter()
        .map(|p| stage2_slice[p.index].id)
        .collect();
    assert!(mapped_ids.contains(&142) && mapped_ids.contains(&177), "mapped ids must keep infra(142) & remote(177): {mapped_ids:?}");

    // v5 scoring: high cum_progress / RCL4 beats early RCL3 low stamina.
    let early_r3 = EvalRunMetrics { rcl: 3, cum_progress: 50_000, rcl2_tick: Some(2500), rcl3_tick: Some(12_000), ..Default::default() };
    let high_prog = EvalRunMetrics { rcl: 3, cum_progress: 90_000, rcl2_tick: Some(4000), rcl3_tick: Some(19_000), ..Default::default() };
    let rcl4_hit = EvalRunMetrics { rcl: 4, cum_progress: 185_000, rcl2_tick: Some(5000), rcl3_tick: Some(18_000), rcl4_tick: Some(24_000), ..Default::default() };
    assert!(compute_score(&high_prog, 25_000, ScoreMode::V5).fitness > compute_score(&early_r3, 25_000, ScoreMode::V5).fitness);
    assert!(compute_score(&rcl4_hit, 25_000, ScoreMode::V5).fitness > compute_score(&high_prog, 25_000, ScoreMode::V5).fitness);

    // Blind-seed firewall rejects 11 and 19, accepts training seeds.
    assert!(check_training_seeds(&[3, 2, 7]).is_ok());
    assert!(check_training_seeds(&[3, 11, 7]).is_err());
    assert!(check_training_seeds(&[19]).is_err());
}

/// Counterexample 4: pure cyber-Mendel zero-crutch invariants (B, A1, A2/A3, C1).
#[test]
fn counterexample_zero_crutch_pure_mendel_invariants() {
    // B-tier: negative spawn_drive => Idle even with zero creeps (no forced 1W1C1M).
    let idle = compose_continuous_body(&[-0.2, 1.0, 1.0, 1.0, 0.0, 0.0], 300, 300, false, 0, 50);
    assert_eq!(idle.action, SpawnAction::Idle);
    assert_eq!((idle.work, idle.carry, idle.move_p, idle.claim), (0, 0, 0, 0));

    // B-tier: w_move == 0 & w_work > 0 => pure 0-MOVE WORK body (no forced MOVE).
    let zero_m_work = compose_continuous_body(&[1.0, 1.0, -1.0, -1.0, -1.0, 20.0], 300, 300, false, 0, 50);
    assert_eq!(zero_m_work.action, SpawnAction::Spawn);
    assert_eq!((zero_m_work.work, zero_m_work.carry, zero_m_work.move_p, zero_m_work.claim), (3, 0, 0, 0));

    // B-tier: pure CARRY positive weight => pure CARRY body (no forced MOVE, no Wait block).
    let pure_c = compose_continuous_body(&[1.0, -1.0, 1.0, -1.0, -1.0, 20.0], 300, 300, false, 0, 50);
    assert_eq!(pure_c.action, SpawnAction::Spawn);
    assert_eq!((pure_c.work, pure_c.carry, pure_c.move_p, pure_c.claim), (0, 6, 0, 0));

    // B-tier: CLAIM without MOVE weight => pure CLAIM body (no pre-seeded 1 MOVE).
    let pure_k = compose_continuous_body(&[1.0, -1.0, -1.0, -1.0, 1.0, 20.0], 600, 600, true, 0, 50);
    assert_eq!(pure_k.action, SpawnAction::Spawn);
    assert_eq!((pure_k.work, pure_k.carry, pure_k.move_p, pure_k.claim), (0, 0, 0, 1));

    // A1-tier: at RCL 2 with 0 extensions & 0 sites, container/road winning infra_out never hijacks to extension.
    let pool = Pool::new(1);
    let sim = setup_world(2, WorldMode::OneByOne, None, &pool).expect("setup_world");
    let home = read_room(&sim, sim.room_idx);
    let spawn = &home.spawns[0];
    let mut ctrl = home.ctrl.clone().expect("controller");
    ctrl.level = 2;
    let w = load_weights_from_json(default_weights_path()).expect("load weights");
    let g = GenomeV4::decode(&w).expect("decode");
    let mut heat: BTreeMap<_, BTreeMap<(u8, u8), f64>> = BTreeMap::new();
    let t = sim.world.terrain.get(sim.room_idx);
    let mut hot_tile = None;
    for y in 4..46u8 {
        for x in 4..46u8 {
            if !t.is_wall(x, y) && (x, y) != (spawn.x, spawn.y) && (x, y) != (ctrl.x, ctrl.y)
                && !home.sources.iter().any(|s| (s.x, s.y) == (x, y))
            {
                hot_tile = Some((x, y));
                break;
            }
        }
        if hot_tile.is_some() { break; }
    }
    heat.entry(sim.room_idx).or_default().insert(hot_tile.expect("open tile"), 100.0);
    let excl = BTreeMap::new();
    let (mut sp_prog, mut dead) = (BTreeMap::new(), BTreeMap::new());
    let mut ib = IntentBuilder::new();
    let (ep_c, cp_c, _, _) = run_infra_step(
        &sim, spawn, &home.sources, &ctrl, &home.structs, &[], &g, &[0.0, 1.0, 2.5, 0.0, 0.5],
        &heat, &excl, &mut sp_prog, &mut dead, &[], &mut ib,
    );
    assert_eq!((ep_c, cp_c), (0, 1), "container winner must not be hijacked to extension");
    let (ep_r, _, _, rp_r) = run_infra_step(
        &sim, spawn, &home.sources, &ctrl, &home.structs, &[], &g, &[0.0, 1.0, 0.0, 0.0, 2.5],
        &heat, &excl, &mut sp_prog, &mut dead, &[], &mut ib,
    );
    assert_eq!(ep_r, 0, "road winner must not be hijacked to extension");
    assert!(rp_r >= 1, "road winner must place road site");
    let (ep_e, _, _, _) = run_infra_step(
        &sim, spawn, &home.sources, &ctrl, &home.structs, &[], &g, &[0.0, 3.0, 1.0, 0.0, 2.0],
        &heat, &excl, &mut sp_prog, &mut dead, &[], &mut ib,
    );
    assert_eq!(ep_e, 1, "extension winner must place extension site");

    // A2/A3-tier: mutate_gaussian has zero -5.5 wakeup; generate_offspring emits only "cma"/"xover".
    let mut gated = vec![0.0; TOTAL_WEIGHTS];
    for slot in &mut gated[OFF_EXTRA_SCALARS..] { *slot = -5.8; }
    let mut rng = Rng::new(909);
    let unchanged = mutate_gaussian(&gated, &mut rng, 0.0, 0.5);
    assert!(unchanged[OFF_EXTRA_SCALARS..].iter().all(|&v| v == -5.8), "rate=0 must keep -5.8 untouched");

    let elites: Vec<Vec<f64>> = (0..4).map(|k| vec![k as f64 * 0.1; TOTAL_WEIGHTS]).collect();
    let cma = SepCmaEs::new(&elites[0], 0.2);
    let kids = generate_offspring(&cma, &elites, 200, &mut rng);
    let (mut n_cma, mut n_organ, mut n_xover) = (0usize, 0usize, 0usize);
    for (orig, kw) in &kids {
        assert_eq!(kw.len(), TOTAL_WEIGHTS);
        match orig.as_str() {
            "cma" => n_cma += 1,
            "organ" => n_organ += 1,
            "xover" => n_xover += 1,
            other => panic!("unexpected offspring origin '{other}'"),
        }
    }
    assert!(
        n_cma > 0 && n_organ > 0 && n_xover > 0,
        "expected cma ({n_cma}), organ ({n_organ}), and xover ({n_xover})"
    );

    // C1-tier: same tile & progress extension vs container construction sites produce identical cand_h.
    let mut s_ext = spawn.clone();
    s_ext.id = "site_ext".into(); s_ext.kind = "constructionSite".into();
    s_ext.struct_type = "extension".into(); s_ext.x = 20; s_ext.y = 20;
    s_ext.progress = 600.0; s_ext.progress_total = 3000.0;
    let mut s_cont = s_ext.clone();
    s_cont.id = "site_cont".into(); s_cont.struct_type = "container".into();
    let sites = vec![s_ext, s_cont];
    let fctx = FieldContext::build(sim.room_idx, Some(&ctrl), &home.sources, &sites, &[], &home.structs, &[]);
    let (cands, _) = build_base_candidates(
        sim.room_idx, &g, &[], &[], &[], &[], &[], &sites, None, &[], &BTreeMap::new(),
        &BTreeSet::new(), &BTreeSet::new(), &[], &fctx, 300, 300, 10,
    );
    let ce = cands.iter().find(|c| c.id == "site_ext").expect("ext site cand");
    let cc = cands.iter().find(|c| c.id == "site_cont").expect("cont site cand");
    assert_eq!(ce.cand_h, cc.cand_h, "extension vs container site must have zero type urgency bias");
}

/// Counterexample 5: checkpoint multi-elite warm-start loader deduplicates and keeps champion first.
#[test]
fn counterexample_multi_elite_warm_start_dedup() {
    let mk_arr = |v: f64| Json::Arr(vec![Json::Num(v); TOTAL_WEIGHTS]);
    let ckpt = Json::Obj(vec![
        ("champion".into(), Json::Obj(vec![("weights".into(), mk_arr(0.1))])),
        ("elites".into(), Json::Arr(vec![
            Json::Obj(vec![("weights".into(), mk_arr(0.2))]),
            Json::Obj(vec![("weights".into(), mk_arr(0.1))]), // duplicate of champion
            Json::Obj(vec![("weights".into(), mk_arr(0.3))]),
        ])),
    ]);
    let entries = parse_warm_start_entries(&ckpt.stringify(), "ckpt.json").expect("parse ckpt");
    assert_eq!(entries.len(), 3, "expected 3 unique entries");
    assert_eq!(entries[0].0, "ckpt.json#champ");
    assert_eq!(entries[1].0, "ckpt.json#elite0");
    assert_eq!(entries[2].0, "ckpt.json#elite2");
    assert_eq!(entries[0].1[0], 0.1);
    assert_eq!(entries[1].1[0], 0.2);
    assert_eq!(entries[2].1[0], 0.3);
    assert!(entries.iter().all(|(_, w)| w.len() == TOTAL_WEIGHTS));

    // Single-genome fallback path still works.
    let single = load_warm_start_entries(default_weights_path()).expect("load single warm-start");
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].1.len(), TOTAL_WEIGHTS);
}

#[test]
fn real_sandbox_emergence_and_source_line_gate() {
    let mut weights = load_weights_from_json(default_weights_path()).expect("load elite1-infra");
    // Pure zero-crutch genome: activate real neural carry/move/extension output biases instead of relying on removed crutches.
    weights[OFF_SPAWN_B2 + 2] += 1.0;
    weights[OFF_SPAWN_B2 + 3] += 2.0;
    weights[OFF_INFRA_B + 1] += 4.0;
    let g = GenomeV4::decode(&weights).expect("decode zero-crutch genome");
    let pool = Pool::new(1);
    let mut runner = SimRunner::new(setup_world(2, WorldMode::ThreeByThree, None, &pool).unwrap(), g);
    runner.run_ticks(12_000);
    let m = &runner.metrics;
    assert_eq!(m.errors, 0, "expected 0 errors");
    assert_ne!(m.spawn_pos, m.default_spawn_pos, "expected tick-0 spawn relocation");
    assert!(m.rcl >= 2, "expected RCL >= 2, got {}", m.rcl);
    assert!(m.energy_cap > 300, "expected energy_cap > 300, got {}", m.energy_cap);
    assert!(m.ext_built >= 1, "expected ext_built >= 1, got {}", m.ext_built);
    assert!(m.total_spawned >= 10, "expected spawning activity, got {}", m.total_spawned);
    assert!(m.concurrent_hf_ticks > 0, "expected concurrent hand-foot activity");

    // Source file size gate: every evo-rs/src/*.rs strictly < 500 lines.
    for entry in fs::read_dir("src").expect("read src dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let lines = fs::read_to_string(&path).expect("read rs").lines().count();
            assert!(lines < 500, "{} has {lines} lines (must be < 500)", path.display());
        }
    }
}
