//! Reverse-counterexample suite (L, M, N) for multi-RCL5 sprint niche protection,
//! surgical 1-2 organ cross-lineage grafting, lossless 6-seed 3-probe funneling,
//! 3-tier stagnation annealing (`0.055 / 0.11 / 0.18`), and zero-drift weight JSON precision.

use crate::body::{graft_organs, Rng};
use crate::cma_es::{generate_offspring_dual, mutate_organs_fine, step_sprint_cma, SepCmaEs};
use crate::evolve::{select_sprint_anchors, EvolveConfig};
use crate::evolve_funnel::{eval_full_horizon, eval_funnel_in_memory};
use crate::evolve_io::cand_to_json;
use crate::genome::{default_weights_path, load_weights_from_json, ORGAN_BLOCKS, TOTAL_WEIGHTS};
use crate::runtime::EvalRunMetrics;
use crate::scoring::{
    compute_score, select_ecological_elites, CandidateEval, ScoreMode, SeedEvalResult,
};
use crate::world::WorldMode;
use std::cmp::Reverse;
use util::json::Json;

fn make_cand_6(
    id: usize,
    cums: [u64; 6],
    r5_ticks: [Option<u64>; 6],
    r4_ticks: [Option<u64>; 6],
    fit: f64,
    weights: Vec<f64>,
) -> CandidateEval {
    let seeds = [5u64, 13, 7, 2, 10, 3]
        .into_iter()
        .enumerate()
        .map(|(i, seed)| {
            let mut m = EvalRunMetrics::default();
            m.rcl = if r5_ticks[i].is_some() { 5 } else if cums[i] >= 180_200 { 4 } else { 3 };
            m.cum_progress = cums[i];
            m.rcl5_tick = r5_ticks[i];
            m.rcl4_tick = r4_ticks[i];
            m.energy_cap = if m.rcl >= 4 { 1_300 } else { 550 };
            m.state_hash = (id as u64 + 1).wrapping_mul(1_000_003).wrapping_add(i as u64);
            let mut sc = compute_score(&m, 50_000, ScoreMode::V5);
            sc.fitness = fit;
            SeedEvalResult { seed, metrics: m, score: sc }
        })
        .collect();
    CandidateEval::summarize(id, format!("cand{id}"), weights, seeds)
}

/// Counterexample L:
/// 1) A 3rd single-map RCL5 specialist (`rcl5_count=1`, `second_seed_cum=200k`) must NOT crowd out
///    a 0-RCL5 two-map pioneer (`seed1=540k`, `seed2=450k`) from the 3rd `sprint` elite slot or 3rd
///    `sprint_anchors` slot.
/// 2) Once true 2-map RCL5 finishers (`rcl5_count >= 2`) appear, they strictly outrank `rcl5_count <= 1`
///    and shorter `second_rcl5_tick` ranks ahead.
/// 3) `cand_to_json` exports `secondRcl5Tick` and preserves full weight precision (zero 5-decimal drift).
#[test]
fn counterexample_l_sprint_multi_slot_and_second_rcl5_tick_priority() {
    let mut pool: Vec<CandidateEval> = (0..10)
        .map(|i| {
            make_cand_6(
                i,
                [260_000 - i as u64 * 1_000; 6],
                [None; 6],
                [Some(28_000); 6],
                900_000.0 - i as f64 * 1_000.0,
                vec![0.1 * i as f64; 4],
            )
        })
        .collect();

    // 3 single-map RCL5 specialists with weak 2nd map (200k).
    let s1 = pool.len();
    pool.push(make_cand_6(
        s1,
        [585_200, 200_000, 120_000, 110_000, 100_000, 90_000],
        [Some(46_066), None, None, None, None, None],
        [Some(20_892), Some(32_000), None, None, None, None],
        210_000.0,
        vec![1.0; 4],
    ));
    let s2 = pool.len();
    pool.push(make_cand_6(
        s2,
        [585_200, 200_000, 120_000, 110_000, 100_000, 90_000],
        [Some(46_800), None, None, None, None, None],
        [Some(21_100), Some(33_000), None, None, None, None],
        208_000.0,
        vec![2.0; 4],
    ));
    let s3 = pool.len();
    pool.push(make_cand_6(
        s3,
        [585_200, 200_000, 120_000, 110_000, 100_000, 90_000],
        [Some(47_500), None, None, None, None, None],
        [Some(21_500), Some(34_000), None, None, None, None],
        206_000.0,
        vec![3.0; 4],
    ));
    // Two-map pioneer: rcl5_count = 0, seed1 = 540k, seed2 = 450k.
    let pioneer = pool.len();
    pool.push(make_cand_6(
        pioneer,
        [540_000, 450_000, 260_000, 220_000, 210_000, 200_000],
        [None; 6],
        [Some(23_000), Some(25_000), Some(30_000), None, None, None],
        205_000.0,
        vec![4.0; 4],
    ));

    assert_eq!(pool[s1].second_rcl5_tick, None);
    assert_eq!(pool[pioneer].second_rcl5_tick, None);

    let picks = select_ecological_elites(&pool, 12);
    let sprint_ids: Vec<usize> = picks.iter().filter(|p| p.bucket == "sprint").map(|p| p.index).collect();
    assert_eq!(
        sprint_ids,
        vec![s1, s2, pioneer],
        "3rd sprint slot must preserve 450k two-map pioneer over 3rd single-map RCL5 specialist: {picks:?}"
    );

    // Heterogeneous sprint_anchors must also place pioneer in slot 3 alongside s1 & s2.
    let mut sprint_ranked: Vec<&CandidateEval> = pool.iter().collect();
    sprint_ranked.sort_by(|a, b| {
        (b.rcl5_count, Reverse(b.min_rcl5_tick.unwrap_or(u64::MAX)), b.max_seed_cum, b.second_seed_cum)
            .cmp(&(a.rcl5_count, Reverse(a.min_rcl5_tick.unwrap_or(u64::MAX)), a.max_seed_cum, a.second_seed_cum))
            .then_with(|| b.mean_fitness.total_cmp(&a.mean_fitness))
            .then_with(|| a.id.cmp(&b.id))
    });
    let anchors = select_sprint_anchors(&pool, &sprint_ranked);
    assert_eq!(anchors, vec![pool[s1].weights.clone(), pool[s2].weights.clone(), pool[pioneer].weights.clone()]);

    // Part 2: Once true 2-map RCL5 candidates exist, they outrank 0/1-map and sort by second_rcl5_tick asc.
    let m_peak1 = pool.len();
    pool.push(make_cand_6(
        m_peak1,
        [585_200, 585_200, 200_000, 180_000, 170_000, 160_000],
        [Some(44_000), Some(49_500), None, None, None, None],
        [Some(20_000), Some(22_000), None, None, None, None],
        204_000.0,
        vec![5.0; 4],
    ));
    let m_peak2 = pool.len();
    pool.push(make_cand_6(
        m_peak2,
        [585_200, 585_200, 200_000, 180_000, 170_000, 160_000],
        [Some(44_500), Some(49_200), None, None, None, None],
        [Some(20_100), Some(22_100), None, None, None, None],
        203_000.0,
        vec![6.0; 4],
    ));
    let m_slow2 = pool.len();
    pool.push(make_cand_6(
        m_slow2,
        [585_200, 585_200, 250_000, 200_000, 180_000, 170_000],
        [Some(46_200), Some(48_900), None, None, None, None],
        [Some(20_500), Some(22_500), None, None, None, None],
        202_000.0,
        vec![7.0; 4],
    ));
    let m_fast2 = pool.len();
    let precise_w = vec![0.34708123456789, -1.936187654321, 0.000001234567, -0.000009876543];
    pool.push(make_cand_6(
        m_fast2,
        [585_200, 585_200, 210_000, 190_000, 180_000, 170_000],
        [Some(47_100), Some(46_100), None, None, None, None], // unsorted order -> min=46100, second=47100
        [Some(20_400), Some(22_400), None, None, None, None],
        201_000.0,
        precise_w.clone(),
    ));

    assert_eq!(pool[m_fast2].min_rcl5_tick, Some(46_100));
    assert_eq!(pool[m_fast2].second_rcl5_tick, Some(47_100));
    assert_eq!(pool[m_slow2].second_rcl5_tick, Some(48_900));

    let picks2 = select_ecological_elites(&pool, 12);
    let sprint_ids2: Vec<usize> = picks2.iter().filter(|p| p.bucket == "sprint").map(|p| p.index).collect();
    assert_eq!(
        sprint_ids2,
        vec![m_peak1, m_peak2, m_fast2],
        "2-map RCL5 with shorter second_rcl5_tick (47,100) must win 3rd sprint slot over 48,900 & 0-RCL5 pioneer: {picks2:?}"
    );

    // JSON export checks: secondRcl5Tick + full-precision weight round-trip (zero 5-decimal drift).
    let j = cand_to_json(&pool[m_fast2], true);
    assert_eq!(j.get("secondRcl5Tick").and_then(Json::as_f64), Some(47_100.0));
    let reparsed = Json::parse(&j.stringify_pretty(2)).expect("reparse json");
    let got_w: Vec<f64> = reparsed
        .get("weights")
        .and_then(Json::as_array)
        .expect("weights array")
        .iter()
        .map(|v| v.as_f64().expect("weight num"))
        .collect();
    assert_eq!(got_w, precise_w, "weight JSON round-trip must preserve full precision with zero drift");
}

/// Counterexample M:
/// `graft_organs(host, donor, &mut rng)` strictly replaces only 1 or 2 `ORGAN_BLOCKS` with exact
/// bit-identical `donor` weights while keeping the remaining 7 or 8 blocks bit-identical to `host`.
/// Also checks identical-block skipping and bidirectional zero-noise grafting in `generate_offspring_dual`.
#[test]
fn counterexample_m_graft_organs_surgical_invariants() {
    let host: Vec<f64> = (0..TOTAL_WEIGHTS).map(|i| -2.0 + (i as f64) * 1e-4).collect();
    let donor: Vec<f64> = (0..TOTAL_WEIGHTS).map(|i| 2.0 + (i as f64) * 1e-4).collect();
    let mut rng = Rng::new(20261226);

    let mut cnt_1 = 0usize;
    let mut cnt_2 = 0usize;
    for _ in 0..240 {
        let child = graft_organs(&host, &donor, &mut rng);
        assert_eq!(child.len(), TOTAL_WEIGHTS);
        let mut from_host = 0usize;
        let mut from_donor = 0usize;
        for &(s, l) in &ORGAN_BLOCKS {
            let eq_h = (s..s + l).all(|i| child[i].to_bits() == host[i].to_bits());
            let eq_d = (s..s + l).all(|i| child[i].to_bits() == donor[i].to_bits());
            assert!(eq_h ^ eq_d, "block ({s},{l}) must be bit-identical to either host or donor");
            if eq_h { from_host += 1; } else { from_donor += 1; }
        }
        assert!((1..=2).contains(&from_donor), "expected 1..=2 grafted blocks, got {from_donor}");
        assert_eq!(from_host + from_donor, ORGAN_BLOCKS.len());
        if from_donor == 1 { cnt_1 += 1; } else { cnt_2 += 1; }
    }
    assert!(cnt_1 >= 120 && cnt_2 >= 35, "expected ~70%/30% 1-vs-2 block split, got 1={cnt_1}, 2={cnt_2}");

    // Partial equality: only block 5 differs -> must skip identical blocks and always graft block 5.
    let mut donor_one = host.clone();
    let (s5, l5) = ORGAN_BLOCKS[5];
    for i in s5..s5 + l5 { donor_one[i] = 3.25; }
    for _ in 0..30 {
        let child = graft_organs(&host, &donor_one, &mut rng);
        assert!((s5..s5 + l5).all(|i| child[i].to_bits() == donor_one[i].to_bits()));
        for (bi, &(s, l)) in ORGAN_BLOCKS.iter().enumerate() {
            if bi != 5 {
                assert!((s..s + l).all(|i| child[i].to_bits() == host[i].to_bits()));
            }
        }
    }

    // All identical: returns host unchanged.
    assert_eq!(graft_organs(&host, &host, &mut rng), host);

    // Dual-CMA generator emits bidirectional pure (0-noise) surgical grafts in the u >= 0.78 band.
    let elites: Vec<Vec<f64>> = (0..6).map(|_| host.clone()).collect();
    let s_anchors = vec![donor.clone()];
    let g_cma = SepCmaEs::new(&host, 0.22);
    let s_cma = SepCmaEs::new(&donor, 0.11);
    let kids = generate_offspring_dual(&g_cma, &s_cma, &elites, &s_anchors, 400, &mut rng, 1.0);
    let mut pure_sprint_host = 0usize;
    let mut pure_gen_host = 0usize;
    for (tag, w) in &kids {
        if tag != "xover" { continue; }
        let eq_h = ORGAN_BLOCKS.iter().filter(|&&(s, l)| (s..s + l).all(|i| w[i].to_bits() == host[i].to_bits())).count();
        let eq_d = ORGAN_BLOCKS.iter().filter(|&&(s, l)| (s..s + l).all(|i| w[i].to_bits() == donor[i].to_bits())).count();
        if eq_h + eq_d == ORGAN_BLOCKS.len() {
            if (1..=2).contains(&eq_h) { pure_sprint_host += 1; }
            if (1..=2).contains(&eq_d) { pure_gen_host += 1; }
        }
    }
    assert!(pure_sprint_host >= 3, "expected pure sprint-host surgical grafts, got {pure_sprint_host}");
    assert!(pure_gen_host >= 3, "expected pure generalist-host surgical grafts, got {pure_gen_host}");
}

/// Counterexample N:
/// 1) 6-seed `eval_funnel_in_memory` uses `probe_n = 3` and produces bit-identical 6-seed results
///    matching independent full `0 -> r3` evaluation for every finalist.
/// 2) `reanchor_anneal` and `step_sprint_cma` cover the 3-tier cycle `0.055 / 0.11 / 0.18`, and
///    `mutate_organs_fine` honors the relaxed lower bound down to `0.03` (`std_lo = 0.015`).
#[test]
fn counterexample_n_six_seed_three_probe_funnel_and_three_tier_anneal() {
    let base = load_weights_from_json(default_weights_path()).expect("load default weights");
    let mut rng = Rng::new(777);
    let items: Vec<(String, Vec<f64>)> = (0..5)
        .map(|k| {
            let mut w = base.clone();
            if k > 0 {
                for slot in &mut w[..16] { *slot = (*slot + rng.gauss() * 0.15).clamp(-6.0, 6.0); }
            }
            (format!("cand#{k}"), w)
        })
        .collect();

    let cfg = EvolveConfig {
        mode: WorldMode::OneByOne,
        seeds: vec![5, 13, 7, 2, 10, 3],
        warm_start_paths: vec![default_weights_path().to_string()],
        pop: 5,
        elites: 2,
        gens: 1,
        rungs: [80, 160, 240],
        slice_ticks: None,
        threads: 2,
        score_mode: ScoreMode::V5,
        rng_seed: 202612,
        sigma: 0.11,
        out_path: None,
        checkpoint_path: None,
    };

    let (finals, funnel_ticks) = eval_funnel_in_memory(&items, &cfg, 4, 2);
    assert_eq!(finals.len(), 2);
    // Exact 3-probe tick budget (n=5, keep1=4, keep2=2, r1=80, r2=160, r3=240):
    // Stage1: 5*3*80=1200, Stage2: 4*3*80=960, Stage3: 2*3*240 (seeds[3..6]) + 2*3*80 (seeds[0..3]) = 1920 => 4080.
    // (Strictly > 2-probe 3680 and strictly < 6-seed funnel 5280.)
    assert_eq!(
        funnel_ticks, 4_080,
        "6-seed funnel must use probe_n=3 (expected 4,080 ticks, got {funnel_ticks})"
    );

    // Verify lossless bit-identical match against independent full 0 -> r3 runs on all 6 seeds.
    let fin_items: Vec<(String, Vec<f64>)> = finals.iter().map(|c| (c.origin.clone(), c.weights.clone())).collect();
    let (direct, _) = eval_full_horizon(&fin_items, &cfg);
    assert_eq!(direct.len(), finals.len());
    for (f, d) in finals.iter().zip(direct.iter()) {
        assert_eq!(f.seeds.len(), 6);
        assert_eq!(f.total_errors, 0);
        for (fs, ds) in f.seeds.iter().zip(d.seeds.iter()) {
            assert_eq!(fs.seed, ds.seed);
            assert_eq!(fs.metrics.state_hash, ds.metrics.state_hash, "seed {} state_hash mismatch", fs.seed);
            assert_eq!(fs.metrics.cum_progress, ds.metrics.cum_progress);
            assert_eq!(fs.metrics.rcl, ds.metrics.rcl);
            assert_eq!(fs.score.fitness.to_bits(), ds.score.fitness.to_bits());
        }
    }

    // 3-tier stagnation annealing: cycle 1 -> 0.055, cycle 2 -> 0.11, cycle 3 -> 0.18, then repeats.
    let anchor = vec![1.25; TOTAL_WEIGHTS];
    let decoy = vec![-0.75; TOTAL_WEIGHTS];
    let mut cma = SepCmaEs::new(&vec![0.0; TOTAL_WEIGHTS], 0.25);
    for (cycle, expected) in [(1, 0.055), (2, 0.11), (3, 0.18), (4, 0.055), (5, 0.11), (6, 0.18)] {
        cma.reanchor_anneal(&anchor, cycle);
        assert_eq!(cma.mean, anchor);
        assert!(cma.p_sigma.iter().all(|&v| v == 0.0));
        assert!(cma.p_c.iter().all(|&v| v == 0.0));
        assert!((cma.sigma - expected).abs() < 1e-12, "cycle {cycle}: expected {expected}, got {}", cma.sigma);
    }

    let mut s_cma = SepCmaEs::new(&vec![0.0; TOTAL_WEIGHTS], 0.25);
    let order: Vec<&[f64]> = vec![anchor.as_slice(), decoy.as_slice()];
    let mut stagnant = 0usize;
    for expected in [0.055, 0.11, 0.18] {
        for _ in 0..4 {
            step_sprint_cma(&mut s_cma, &order, &anchor, false, &mut stagnant);
        }
        assert!((s_cma.sigma - expected).abs() < 1e-12, "stagnant={stagnant}: expected {expected}, got {}", s_cma.sigma);
    }

    // Fine surgical organ mutation works cleanly at ultra-fine sigma=0.055 with 1..=2 modified blocks.
    s_cma.reanchor_anneal(&anchor, 1);
    let fine_kid = mutate_organs_fine(&s_cma, &anchor, &mut rng);
    let changed = ORGAN_BLOCKS
        .iter()
        .filter(|&&(s, l)| (s..s + l).any(|i| fine_kid[i].to_bits() != anchor[i].to_bits()))
        .count();
    assert!((1..=2).contains(&changed), "mutate_organs_fine must modify 1..=2 blocks, got {changed}");
}
