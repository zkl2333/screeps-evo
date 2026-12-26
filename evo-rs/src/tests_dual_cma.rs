//! Reverse-counterexample regression suite for Dual-CMA speedrun fine hill-climbing,
//! Gen-1 warm-start direct full-horizon passthrough, sprint niche expansion, and
//! `RCL 0` extinction survival-rate fitness discounting.

use crate::body::Rng;
use crate::cma_es::{generate_offspring_dual, step_sprint_cma, SepCmaEs};
use crate::evolve::{run_evolve_summary, EvolveConfig};
use crate::evolve_funnel::eval_funnel_in_memory;
use crate::genome::{
    default_weights_path, load_weights_from_json, unseal_dormant_biases, OFF_HAND_WORK,
    OFF_INFRA_B, OFF_SPAWN_B1, OFF_SPAWN_B2, OFF_SPAWN_W1, OFF_SPAWN_W2, ORGAN_BLOCKS,
    TOTAL_WEIGHTS, V4_SPAWN_IN,
};
use crate::runtime::EvalRunMetrics;
use crate::scoring::{
    compute_score, select_ecological_elites, CandidateEval, ScoreMode, SeedEvalResult,
};
use crate::world::WorldMode;
use std::fs;
use std::path::PathBuf;
use util::json::Json;

fn linf_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max)
}

fn write_weights_json(path: &PathBuf, weights: &[f64]) {
    let arr = Json::Arr(weights.iter().map(|&v| Json::Num(v)).collect());
    let doc = Json::Obj(vec![("weights".into(), arr)]);
    fs::write(path, doc.stringify()).expect("write temp weights json");
}

/// Counterexample I:
/// - Sprint elite sitting at `elites[9]` (`+3.0`, outside `elites[0..top_n]` which are `-3.0`)
///   receives tight fine hill-climb (`"cma"`) and fine 1-2 organ surgical (`"organ"`) offspring
///   even under high stagnation `boost = 1.6`, plus cross-bucket `"xover"` hybrids.
/// - After 4 stagnant sprint generations, `step_sprint_cma` re-anchors `sprint_cma.mean` back
///   to `sprint_best` and cycles `sigma` across 3 tiers (`0.055`, `0.11`, `0.18`).
#[test]
fn counterexample_i_dual_cma_sprint_hill_climb_and_periodic_annealing() {
    let mut elites: Vec<Vec<f64>> = (0..9).map(|_| vec![-3.0; TOTAL_WEIGHTS]).collect();
    let sprint_anchor = vec![3.0; TOTAL_WEIGHTS];
    elites.push(sprint_anchor.clone()); // index 9 (0% fine hill-climb under legacy single-CMA)

    let general_cma = SepCmaEs::new(&elites[0], 0.28);
    let sprint_cma = SepCmaEs::new(&sprint_anchor, 0.12);
    let mut rng = Rng::new(20261226);

    let kids = generate_offspring_dual(
        &general_cma,
        &sprint_cma,
        &elites,
        &[sprint_anchor.clone()],
        240,
        &mut rng,
        1.6,
    );
    assert_eq!(kids.len(), 240);

    let mut fine_sprint_cma = 0usize;
    let mut fine_sprint_organ = 0usize;
    let mut cross_bucket_xover = 0usize;
    for (tag, w) in &kids {
        assert_eq!(w.len(), TOTAL_WEIGHTS);
        match tag.as_str() {
            "cma" => {
                // Fine sprint hill-climb: scale in 0.12..0.28 * sigma 0.12 => std <= 0.034 (unaffected by boost=1.6).
                if linf_dist(w, &sprint_anchor) < 0.25 {
                    fine_sprint_cma += 1;
                }
            }
            "organ" => {
                let untouched_eq_sprint = ORGAN_BLOCKS
                    .iter()
                    .filter(|&&(s, l)| (s..s + l).all(|i| w[i].to_bits() == sprint_anchor[i].to_bits()))
                    .count();
                let changed = ORGAN_BLOCKS.len() - untouched_eq_sprint;
                if (1..=2).contains(&changed) && linf_dist(w, &sprint_anchor) < 1.2 {
                    fine_sprint_organ += 1;
                }
            }
            "xover" => {
                let mut has_pos_block = false;
                let mut has_neg_block = false;
                for &(s, l) in &ORGAN_BLOCKS {
                    let mean: f64 = w[s..s + l].iter().sum::<f64>() / l as f64;
                    if mean > 1.5 { has_pos_block = true; }
                    if mean < -1.5 { has_neg_block = true; }
                }
                if has_pos_block && has_neg_block {
                    cross_bucket_xover += 1;
                }
            }
            other => panic!("unexpected offspring origin '{other}'"),
        }
    }
    assert!(
        fine_sprint_cma >= 10,
        "elites[9] sprint anchor must receive fine CMA hill-climb samples under boost=1.6, got {fine_sprint_cma}"
    );
    assert!(
        fine_sprint_organ >= 10,
        "elites[9] sprint anchor must receive fine 1-2 organ mutations, got {fine_sprint_organ}"
    );
    assert!(
        cross_bucket_xover >= 10,
        "expected cross-bucket hybrids mixing sprint (+3) and generalist (-3) organs, got {cross_bucket_xover}"
    );

    // Periodic stagnation annealing: recover from drifted mean (0.0) & high sigma (0.32).
    let mut s_cma = SepCmaEs::new(&vec![0.0; TOTAL_WEIGHTS], 0.32);
    let decoy = vec![-1.5; TOTAL_WEIGHTS];
    let order: Vec<&[f64]> = vec![sprint_anchor.as_slice(), decoy.as_slice()];
    let mut stagnant = 0usize;
    for g in 1..=3 {
        step_sprint_cma(&mut s_cma, &order, &sprint_anchor, false, &mut stagnant);
        assert_eq!(stagnant, g);
        assert!(s_cma.sigma <= 0.28 + 1e-12, "sprint sigma must not stay locked at 0.32, got {}", s_cma.sigma);
    }
    // 4th stagnant gen => re-anchor mean to sprint_best and switch to ultra-fine sigma 0.055.
    step_sprint_cma(&mut s_cma, &order, &sprint_anchor, false, &mut stagnant);
    assert_eq!(stagnant, 4);
    assert_eq!(s_cma.mean, sprint_anchor, "4th stagnant gen must re-anchor sprint_cma.mean to sprint_best");
    assert!((s_cma.sigma - 0.055).abs() < 1e-12, "4th stagnant gen must anneal sigma to 0.055, got {}", s_cma.sigma);

    // 4 more stagnant gens (total 8) => re-anchor mean again and switch to fine sigma 0.11.
    for _ in 0..4 {
        step_sprint_cma(&mut s_cma, &order, &sprint_anchor, false, &mut stagnant);
    }
    assert_eq!(stagnant, 8);
    assert_eq!(s_cma.mean, sprint_anchor);
    assert!((s_cma.sigma - 0.11).abs() < 1e-12, "8th stagnant gen must switch sigma to 0.11, got {}", s_cma.sigma);

    // 4 more stagnant gens (total 12) => re-anchor mean again and switch to medium sigma 0.18.
    for _ in 0..4 {
        step_sprint_cma(&mut s_cma, &order, &sprint_anchor, false, &mut stagnant);
    }
    assert_eq!(stagnant, 12);
    assert_eq!(s_cma.mean, sprint_anchor);
    assert!((s_cma.sigma - 0.18).abs() < 1e-12, "12th stagnant gen must switch sigma to 0.18, got {}", s_cma.sigma);

    // Sprint improvement resets stagnation counter to 0.
    step_sprint_cma(&mut s_cma, &order, &sprint_anchor, true, &mut stagnant);
    assert_eq!(stagnant, 0);
}

/// Counterexample J:
/// A late-blooming warm-start parent that trails at `r1` (so a naive `r1/r2` funnel eliminates it)
/// dominates at `r3`, and survives 100% intact into Gen-1 finals & champion via direct `r3` passthrough.
#[test]
fn counterexample_j_gen1_warm_start_direct_bypass_prevents_early_cull() {
    let base = load_weights_from_json(default_weights_path()).expect("load default weights");
    let mut w_late = base.clone();
    w_late[OFF_SPAWN_B2 + 2] += 1.0;
    w_late[OFF_SPAWN_B2 + 3] += 2.0;
    w_late[OFF_INFRA_B + 1] += 4.0;
    unseal_dormant_biases(&mut w_late);

    // Early sprinter: spawns tiny fast 200e creeps aggressively at RCL 1 (beating w_late at r1),
    // then shuts down spawning via `sp_in[0]` (RCL) once RCL >= 2 so w_late dominates by r3.
    let mut w_early = base;
    for slot in &mut w_early[OFF_SPAWN_W1..OFF_SPAWN_B2 + 6] { *slot = 0.0; }
    for h in 0..2 {
        w_early[OFF_SPAWN_W1 + h * V4_SPAWN_IN] = 6.0; // sp_in[0] = rcl / 8.0
        w_early[OFF_SPAWN_B1 + h] = -1.1; // neg at RCL1 (0.125), pos at RCL2 (0.25)
        w_early[OFF_SPAWN_W2 + h] = -6.0; // spawn_drive: +4 at RCL1, -4.5 at RCL2
    }
    w_early[OFF_SPAWN_B2 + 1] = 1.0; // WORK
    w_early[OFF_SPAWN_B2 + 2] = 1.0; // CARRY
    w_early[OFF_SPAWN_B2 + 3] = 1.0; // MOVE
    w_early[OFF_SPAWN_B2 + 4] = -5.0; // no CLAIM
    w_early[OFF_SPAWN_B2 + 5] = -5.0; // tiny fast-spawning 1W1C1M creeps
    w_early[OFF_INFRA_B + 1] = -6.0; // zero infra investment
    w_early[OFF_HAND_WORK + 12] = 6.0; // immediate upgrade bias
    unseal_dormant_biases(&mut w_early);

    let tmp_dir = std::env::temp_dir();
    let p_early = tmp_dir.join(format!("evo_rs_test_j_early_{}.json", std::process::id()));
    let p_late = tmp_dir.join(format!("evo_rs_test_j_late_{}.json", std::process::id()));
    let p_ckpt = tmp_dir.join(format!("evo_rs_test_j_ckpt_{}.json", std::process::id()));
    write_weights_json(&p_early, &w_early);
    write_weights_json(&p_late, &w_late);

    let cfg = EvolveConfig {
        mode: WorldMode::OneByOne,
        seeds: vec![2],
        warm_start_paths: vec![
            p_early.to_string_lossy().into_owned(),
            p_late.to_string_lossy().into_owned(),
        ],
        pop: 8,
        elites: 2,
        gens: 1,
        rungs: [220, 440, 2_500],
        slice_ticks: None,
        threads: 2,
        score_mode: ScoreMode::V5,
        rng_seed: 20261226,
        sigma: 0.02,
        out_path: None,
        checkpoint_path: Some(p_ckpt.to_string_lossy().into_owned()),
    };

    // Confirm real counterexample precondition: putting 5 distinct-phenotype early-sprinter variants
    // + w_late through a tight r1/r2 funnel (keep1=3, keep2=2) drops w_late before r3.
    let early_tweaks: [(f64, f64, f64, f64); 5] = [
        (1.0, 1.0, 1.0, -5.0),
        (0.8, 1.2, 1.4, -2.5),
        (1.4, 0.8, 1.2, -2.5),
        (1.1, 1.3, 0.9, -4.0),
        (0.9, 0.9, 1.6, -1.5),
    ];
    let mut legacy_items: Vec<(String, Vec<f64>)> = early_tweaks
        .into_iter()
        .enumerate()
        .map(|(k, (ww, wc, wm, sz))| {
            let mut w = w_early.clone();
            w[OFF_SPAWN_B2 + 1] = ww;
            w[OFF_SPAWN_B2 + 2] = wc;
            w[OFF_SPAWN_B2 + 3] = wm;
            w[OFF_SPAWN_B2 + 5] = sz;
            (format!("early#{k}"), w)
        })
        .collect();
    legacy_items.push(("late_parent".into(), w_late.clone()));
    let (legacy_finals, _) = eval_funnel_in_memory(&legacy_items, &cfg, 3, 2);
    let legacy_kept_late = legacy_finals.iter().any(|c| c.weights == w_late);

    // Run real Gen-1 evolution with direct warm-start r3 passthrough.
    let summary = run_evolve_summary(cfg).expect("run_evolve_summary gen1");
    let ckpt_text = fs::read_to_string(&p_ckpt).expect("read checkpoint");
    let _ = fs::remove_file(&p_early);
    let _ = fs::remove_file(&p_late);
    let _ = fs::remove_file(&p_ckpt);

    assert_eq!(summary.total_errors, 0);
    assert!(
        !legacy_kept_late,
        "precondition failed: legacy r1/r2 funnel did not eliminate late_parent at r1=220"
    );
    assert_eq!(
        summary.champion.weights, w_late,
        "Gen-1 direct warm-start passthrough must preserve late-bloomer parent as Gen-1 champion"
    );
    let legacy_best = legacy_finals.iter().map(|c| c.mean_fitness).fold(0.0f64, f64::max);
    assert!(
        summary.champion.mean_fitness > legacy_best,
        "direct passthrough champion ({}) must strictly beat legacy funnel best ({legacy_best})",
        summary.champion.mean_fitness
    );
    assert!(
        ckpt_text.contains("warm:"),
        "Gen-1 checkpoint elites must preserve warm-start parent origin"
    );
}

fn make_six_seed_cand(id: usize, specs: [(u32, u64, f64); 6]) -> CandidateEval {
    let seeds = [3u64, 2, 7, 5, 10, 13]
        .into_iter()
        .enumerate()
        .map(|(i, seed)| {
            let (rcl, cum, fit) = specs[i];
            let mut m = EvalRunMetrics::default();
            m.rcl = rcl;
            m.cum_progress = cum;
            m.energy_cap = if rcl >= 4 { 1_300 } else { 300 };
            m.state_hash = (id as u64 + 1).wrapping_mul(100_003).wrapping_add(i as u64);
            let mut sc = compute_score(&m, 50_000, ScoreMode::V5);
            sc.fitness = fit;
            SeedEvalResult { seed, metrics: m, score: sc }
        })
        .collect();
    CandidateEval::summarize(id, format!("c{id}"), vec![0.0; 4], seeds)
}

/// Counterexample K:
/// - 6-seed candidate A (5 high-scoring maps + 1 RCL 0 extinction with `cum_progress=0`) has a 2%
///   higher raw arithmetic mean than candidate B (6/6 alive, higher `mean_cum_progress`), yet after
///   survival-rate discounting B strictly outranks A.
/// - 6/6 alive candidates keep exact bit-identical `mean_fitness`, and legacy mocks with `rcl=0`
///   but `cum_progress > 0` are not misclassified as extinct.
/// - `select_ecological_elites` with `target=12` preserves 2 peak + 1 multi sprint elites even with
///   a 3rd single-seed peak rival competing.
#[test]
fn counterexample_k_rcl0_extinction_survival_discount_and_sprint_quota() {
    // Candidate A: 5 maps @ 1,200,000 + 1 map RCL0 extinction (cum=0, fit=0) => raw mean = 1,000,000.
    let cand_a = make_six_seed_cand(0, [
        (0, 0, 0.0),
        (4, 290_000, 1_200_000.0),
        (4, 290_000, 1_200_000.0),
        (4, 290_000, 1_200_000.0),
        (4, 290_000, 1_200_000.0),
        (4, 290_000, 1_200_000.0),
    ]);
    // Candidate B: 6/6 alive @ 980,000 (2% below A's raw arithmetic mean) with higher mean_cum=298,182.
    let cand_b = make_six_seed_cand(1, [(4, 298_182, 980_000.0); 6]);

    let raw_mean_a = 5.0 * 1_200_000.0 / 6.0;
    let raw_mean_b = 980_000.0;
    assert!(raw_mean_a > raw_mean_b, "raw arithmetic mean of A ({raw_mean_a}) must exceed B ({raw_mean_b})");
    assert!(cand_b.mean_cum_progress > cand_a.mean_cum_progress);
    assert!(
        (cand_a.mean_fitness - raw_mean_a * (5.0 / 6.0)).abs() < 1e-6,
        "A must be discounted by 5/6: got {}",
        cand_a.mean_fitness
    );
    assert_eq!(
        cand_b.mean_fitness.to_bits(),
        raw_mean_b.to_bits(),
        "6/6 alive candidate must keep bit-identical mean_fitness"
    );
    assert!(
        cand_b.mean_fitness > cand_a.mean_fitness,
        "6/6 alive B ({}) must strictly outrank 5/6 extinct A ({})",
        cand_b.mean_fitness, cand_a.mean_fitness
    );

    // Mock compatibility: rcl=0 with cum_progress > 0 must NOT be penalized as extinct.
    let mock_unfilled_rcl = make_six_seed_cand(2, [(0, 50_000, 123_456.0); 6]);
    assert_eq!(mock_unfilled_rcl.mean_fitness.to_bits(), 123_456.0f64.to_bits());

    // Sprint bucket quota at target=12: 2 peak + 1 multi, even with 3 peak rivals.
    let mut pool: Vec<CandidateEval> = (0..10)
        .map(|i| make_six_seed_cand(i, [(4, 260_000 - i as u64 * 1_000, 900_000.0 - i as f64 * 1_000.0); 6]))
        .collect();
    let mk_sprint = |id: usize, r5_tick: u64, second_cum: u64, fit: f64| {
        let mut c = make_six_seed_cand(id, [
            (5, 585_200, fit),
            (4, second_cum, fit),
            (3, 120_000, fit),
            (3, 110_000, fit),
            (3, 100_000, fit),
            (3, 95_000, fit),
        ]);
        c.seeds[0].metrics.rcl5_tick = Some(r5_tick);
        CandidateEval::summarize(id, format!("sp{id}"), vec![0.0; 4], c.seeds)
    };
    let p1 = pool.len(); pool.push(mk_sprint(p1, 46_000, 140_000, 200_000.0));
    let p2 = pool.len(); pool.push(mk_sprint(p2, 46_800, 150_000, 199_000.0));
    let p3 = pool.len(); pool.push(mk_sprint(p3, 47_500, 160_000, 198_000.0));
    let multi = pool.len(); pool.push(mk_sprint(multi, 49_200, 540_000, 195_000.0));
    let picks = select_ecological_elites(&pool, 12);
    let sprint_ids: Vec<usize> = picks.iter().filter(|p| p.bucket == "sprint").map(|p| p.index).collect();
    assert_eq!(sprint_ids, vec![p1, p2, multi], "target=12 sprint bucket must take top-2 peak + 1 multi: {picks:?}");
}
