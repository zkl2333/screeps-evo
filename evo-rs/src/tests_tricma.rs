//! Reverse-counterexample suite (O, P, Q) for Tri-CMA periodic re-anchor annealing,
//! 28k-tick midgame infra/RCL4 sprint funnel protection, and sprint x multi surgical grafting.

use crate::body::Rng;
use crate::cma_es::{generate_offspring_tri, step_annealed_cma, SepCmaEs};
use crate::evolve_funnel::{seed_mid_potential, select_funnel_survivors};
use crate::evolve_io::cand_to_json;
use crate::genome::{ORGAN_BLOCKS, TOTAL_WEIGHTS};
use crate::runtime::EvalRunMetrics;
use crate::scoring::{compute_score, CandidateEval, ScoreMode, SeedEvalResult};
use std::collections::BTreeSet;
use util::json::Json;

fn linf_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max)
}

fn is_fine_around(w: &[f64], anchor: &[f64]) -> bool {
    if linf_dist(w, anchor) < 0.6 {
        return true;
    }
    let untouched = ORGAN_BLOCKS
        .iter()
        .filter(|&&(s, l)| (s..s + l).all(|i| w[i].to_bits() == anchor[i].to_bits()))
        .count();
    let changed = ORGAN_BLOCKS.len() - untouched;
    (1..=2).contains(&changed)
}

/// Counterexample O:
/// - `general_cma`, `sprint_cma`, and `multi_cma` never deadlock at `sigma >= 0.30` across 16
///   stagnant generations, re-anchoring every 4th stagnant gen to their own `best_weights`,
///   clearing `p_sigma`/`p_c`, and cycling their 3 configured compression tiers.
/// - When `champ_improved = false && sprint_improved = false && multi_improved = true`,
///   `multi_stagnant_gens` resets to 0 and updates along `multi_order` without spurious re-anchor.
#[test]
fn counterexample_o_tri_cma_anneal_no_lock_and_multi_reset() {
    let g_best = vec![1.0; TOTAL_WEIGHTS];
    let s_best = vec![2.0; TOTAL_WEIGHTS];
    let m_best = vec![-2.0; TOTAL_WEIGHTS];
    let decoy = vec![-0.5; TOTAL_WEIGHTS];

    let g_tiers = [0.06, 0.12, 0.20];
    let s_tiers = [0.045, 0.095, 0.16];
    let m_tiers = [0.055, 0.11, 0.18];

    let mut general_cma = SepCmaEs::new(&vec![0.0; TOTAL_WEIGHTS], 0.32);
    let mut sprint_cma = SepCmaEs::new(&vec![0.0; TOTAL_WEIGHTS], 0.32);
    let mut multi_cma = SepCmaEs::new(&vec![0.0; TOTAL_WEIGHTS], 0.32);

    let g_order: Vec<&[f64]> = vec![g_best.as_slice(), decoy.as_slice()];
    let s_order: Vec<&[f64]> = vec![s_best.as_slice(), decoy.as_slice()];
    let m_order: Vec<&[f64]> = vec![m_best.as_slice(), decoy.as_slice()];

    let (mut g_stag, mut s_stag, mut m_stag) = (0usize, 0usize, 0usize);

    for step in 1..=16usize {
        step_annealed_cma(&mut general_cma, &g_order, &g_best, false, &mut g_stag, g_tiers, 0.26);
        step_annealed_cma(&mut sprint_cma, &s_order, &s_best, false, &mut s_stag, s_tiers, 0.24);
        step_annealed_cma(&mut multi_cma, &m_order, &m_best, false, &mut m_stag, m_tiers, 0.26);

        assert!(general_cma.sigma < 0.30, "general_cma deadlocked at gen {step}: {}", general_cma.sigma);
        assert!(sprint_cma.sigma < 0.30, "sprint_cma deadlocked at gen {step}: {}", sprint_cma.sigma);
        assert!(multi_cma.sigma < 0.30, "multi_cma deadlocked at gen {step}: {}", multi_cma.sigma);

        if step % 4 == 0 {
            let cycle = step / 4;
            let tier_idx = match cycle % 3 {
                1 => 0,
                2 => 1,
                _ => 2,
            };
            for (name, cma, best, expected_sig) in [
                ("general", &general_cma, &g_best, g_tiers[tier_idx]),
                ("sprint", &sprint_cma, &s_best, s_tiers[tier_idx]),
                ("multi", &multi_cma, &m_best, m_tiers[tier_idx]),
            ] {
                assert_eq!(cma.mean, *best, "{name} did not re-anchor mean at step {step}");
                assert!(cma.p_sigma.iter().all(|&v| v == 0.0), "{name} p_sigma not cleared at step {step}");
                assert!(cma.p_c.iter().all(|&v| v == 0.0), "{name} p_c not cleared at step {step}");
                assert!(
                    (cma.sigma - expected_sig).abs() < 1e-12,
                    "{name} cycle {cycle} expected sigma {expected_sig}, got {}",
                    cma.sigma
                );
            }
        }
    }

    // Advance 3 stagnant gens (total 19 -> next stagnant would trigger cycle 5 re-anchor),
    // then trigger `multi_improved = true` while `champ_improved = false && sprint_improved = false`.
    for _ in 0..3 {
        step_annealed_cma(&mut general_cma, &g_order, &g_best, false, &mut g_stag, g_tiers, 0.26);
        step_annealed_cma(&mut sprint_cma, &s_order, &s_best, false, &mut s_stag, s_tiers, 0.24);
        step_annealed_cma(&mut multi_cma, &m_order, &m_best, false, &mut m_stag, m_tiers, 0.26);
    }
    let m_gen_before = multi_cma.gen;
    let m_alt = vec![-1.2; TOTAL_WEIGHTS];
    let m_order_imp: Vec<&[f64]> = vec![m_alt.as_slice(), m_best.as_slice()];

    step_annealed_cma(&mut general_cma, &g_order, &g_best, false, &mut g_stag, g_tiers, 0.26);
    step_annealed_cma(&mut sprint_cma, &s_order, &s_best, false, &mut s_stag, s_tiers, 0.24);
    step_annealed_cma(&mut multi_cma, &m_order_imp, &m_alt, true, &mut m_stag, m_tiers, 0.26);

    assert_eq!(g_stag, 20);
    assert_eq!(s_stag, 20);
    assert_eq!(general_cma.mean, g_best);
    assert_eq!(sprint_cma.mean, s_best);
    assert_eq!(m_stag, 0, "multi_improved=true must reset multi_stagnant_gens to 0");
    assert_eq!(multi_cma.gen, m_gen_before + 1, "multi_cma must run gradient update, not re-anchor");
    assert!(
        multi_cma.p_sigma.iter().any(|&v| v != 0.0),
        "multi_cma must retain updated evolution path rather than clearing it"
    );
    assert!(
        linf_dist(&multi_cma.mean, &m_alt) > 1e-6,
        "multi_cma.mean should move by weighted multi_order, not hard re-anchor to m_alt"
    );
}

#[derive(Clone, Copy)]
struct MidSeedSpec {
    rcl: u32,
    rcl4_tick: Option<u64>,
    cum: u64,
    ext: usize,
    remote: f64,
    delivered: f64,
}

fn make_mid_cand(id: usize, origin: &str, specs: [MidSeedSpec; 3], horizon: u64) -> CandidateEval {
    let seeds = [5u64, 13, 7]
        .into_iter()
        .enumerate()
        .map(|(si, seed)| {
            let sp = specs[si];
            let mut m = EvalRunMetrics::default();
            m.rcl = sp.rcl;
            m.rcl4_tick = sp.rcl4_tick;
            m.cum_progress = sp.cum;
            m.ext_built = sp.ext;
            m.energy_cap = 300 + (sp.ext as i64) * 50;
            m.remote_harvested_energy = sp.remote;
            m.delivered_spawn_energy = sp.delivered;
            m.state_hash = (id as u64 + 1).wrapping_mul(1_000_033).wrapping_add(si as u64);
            let sc = compute_score(&m, horizon, ScoreMode::V5);
            SeedEvalResult { seed, metrics: m, score: sc }
        })
        .collect();
    CandidateEval::summarize(id, origin.into(), vec![id as f64 * 0.01; 4], seeds)
}

/// Counterexample P:
/// At `horizon = 28_000`, `select_funnel_survivors(&pool, 15, 28_000)` must advance ALL 3
/// early-RCL4 + 20-ext single-map sprinters and ALL 3 dual-map early-RCL4 infra pioneers
/// despite lower raw `cum_progress` than 15 blind-rushing mediocres, while eliminating BOTH
/// RCL2 empty-mining parasites.
#[test]
fn counterexample_p_midgame_28k_funnel_protects_infra_sprinters_and_blocks_parasites() {
    let horizon = 28_000u64;
    let mut pool: Vec<CandidateEval> = Vec::with_capacity(30);

    // 15 mediocres: higher raw cum_progress (196k) on seed 0, late RCL4 (27,600), only 4 ext, 0 remote.
    for k in 0..15 {
        let id = pool.len();
        let s0 = MidSeedSpec { rcl: 4, rcl4_tick: Some(27_600 + k as u64), cum: 196_000 - k as u64 * 100, ext: 4, remote: 0.0, delivered: 15_000.0 };
        let s1 = MidSeedSpec { rcl: 4, rcl4_tick: Some(27_700 + k as u64), cum: 190_000 - k as u64 * 100, ext: 4, remote: 0.0, delivered: 15_000.0 };
        let s2 = MidSeedSpec { rcl: 3, rcl4_tick: None, cum: 130_000, ext: 4, remote: 0.0, delivered: 10_000.0 };
        pool.push(make_mid_cand(id, "mediocre", [s0, s1, s2], horizon));
    }

    // 3 single-map 20-ext sprinters: lower raw cum_progress (183.5k), fast RCL4 (18,900), 20 ext, 110k remote.
    let mut sprinter_ids = Vec::new();
    for k in 0..3 {
        let id = pool.len();
        sprinter_ids.push(id);
        let s0 = MidSeedSpec { rcl: 4, rcl4_tick: Some(18_900 + k as u64 * 50), cum: 183_500 - k as u64 * 100, ext: 20, remote: 110_000.0, delivered: 40_000.0 };
        let s1 = MidSeedSpec { rcl: 3, rcl4_tick: None, cum: 115_000, ext: 5, remote: 0.0, delivered: 12_000.0 };
        let s2 = MidSeedSpec { rcl: 3, rcl4_tick: None, cum: 110_000, ext: 5, remote: 0.0, delivered: 12_000.0 };
        pool.push(make_mid_cand(id, "sprinter_20ext", [s0, s1, s2], horizon));
    }

    // 3 dual-map early-RCL4 infra pioneers: both seeds RCL4 (21,500 & 25,800), cum 182k, 16 ext.
    let mut multi_ids = Vec::new();
    for k in 0..3 {
        let id = pool.len();
        multi_ids.push(id);
        let s0 = MidSeedSpec { rcl: 4, rcl4_tick: Some(21_500 + k as u64 * 50), cum: 182_000 - k as u64 * 100, ext: 16, remote: 0.0, delivered: 25_000.0 };
        let s1 = MidSeedSpec { rcl: 4, rcl4_tick: Some(25_800 + k as u64 * 50), cum: 182_000 - k as u64 * 100, ext: 16, remote: 0.0, delivered: 25_000.0 };
        let s2 = MidSeedSpec { rcl: 3, rcl4_tick: None, cum: 112_000, ext: 8, remote: 0.0, delivered: 12_000.0 };
        pool.push(make_mid_cand(id, "multi_pioneer", [s0, s1, s2], horizon));
    }

    // 2 RCL2 empty-mining parasites: rcl=2, cum=1,200, delivered=0, remote=5,000,000.
    let mut parasite_ids = Vec::new();
    for k in 0..2 {
        let id = pool.len();
        parasite_ids.push(id);
        let sp = MidSeedSpec { rcl: 2, rcl4_tick: None, cum: 1_200 - k as u64 * 50, ext: 0, remote: 5_000_000.0, delivered: 0.0 };
        pool.push(make_mid_cand(id, "parasite", [sp, sp, sp], horizon));
    }

    // 7 mid-tier fillers to make a 30-candidate pool.
    for k in 0..7 {
        let id = pool.len();
        let sp = MidSeedSpec { rcl: 3, rcl4_tick: None, cum: 145_000 - k as u64 * 1_000, ext: 5, remote: 0.0, delivered: 12_000.0 };
        pool.push(make_mid_cand(id, "filler", [sp, sp, sp], horizon));
    }
    assert_eq!(pool.len(), 30);

    // Check CandidateEval dual-RCL4 metadata & JSON export.
    assert_eq!(pool[multi_ids[0]].rcl4_count, 2);
    assert_eq!(pool[multi_ids[0]].second_rcl4_tick, Some(25_800));
    assert_eq!(pool[sprinter_ids[0]].rcl4_count, 1);
    assert_eq!(pool[sprinter_ids[0]].second_rcl4_tick, None);
    let mj = cand_to_json(&pool[multi_ids[0]], false);
    assert_eq!(mj.get("secondRcl4Tick").and_then(Json::as_f64), Some(25_800.0));

    // Zero-progress, zero-delivered parasite gets 0.0 effective remote potential.
    let mut zero_m = EvalRunMetrics::default();
    zero_m.rcl = 2;
    zero_m.remote_harvested_energy = 5_000_000.0;
    let zero_sr = SeedEvalResult { seed: 5, score: compute_score(&zero_m, horizon, ScoreMode::V5), metrics: zero_m };
    assert_eq!(seed_mid_potential(&zero_sr, horizon), 0.0);

    let survivors = select_funnel_survivors(&pool, 15, horizon);
    assert_eq!(survivors.len(), 15);
    let surv_set: BTreeSet<usize> = survivors.iter().copied().collect();
    assert_eq!(surv_set.len(), 15, "survivors must be unique");

    for &id in &sprinter_ids {
        assert!(surv_set.contains(&id), "20-ext early-RCL4 sprinter {id} must survive 28k funnel: {survivors:?}");
    }
    for &id in &multi_ids {
        assert!(surv_set.contains(&id), "dual-map early-RCL4 pioneer {id} must survive 28k funnel: {survivors:?}");
    }
    for &id in &parasite_ids {
        assert!(!surv_set.contains(&id), "RCL2 empty-mining parasite {id} must be eliminated: {survivors:?}");
    }
}

/// Counterexample Q:
/// With mutually distant `general_anchor`, `sprint_anchor`, and `multi_anchor` (every weight
/// differs by >= 2.0), `generate_offspring_tri(..., 120, &mut rng)` produces:
/// - >= 18% fine offspring around `multi_anchor`;
/// - >= 18% fine offspring around `sprint_anchor`;
/// - exact zero-noise `graft_organs` offspring combining `sprint_anchor` and `multi_anchor`
///   (7-8 blocks bit-identical to one, 1-2 blocks bit-identical to the other).
#[test]
fn counterexample_q_tri_offspring_ratios_and_sprint_multi_graft() {
    let general_anchor = vec![-2.0; TOTAL_WEIGHTS];
    let sprint_anchor = vec![0.0; TOTAL_WEIGHTS];
    let multi_anchor = vec![2.0; TOTAL_WEIGHTS];

    let elites: Vec<Vec<f64>> = (0..8).map(|_| general_anchor.clone()).collect();
    let sprint_anchors = vec![sprint_anchor.clone()];
    let multi_anchors = vec![multi_anchor.clone()];

    let general_cma = SepCmaEs::new(&general_anchor, 0.12);
    let sprint_cma = SepCmaEs::new(&sprint_anchor, 0.095);
    let multi_cma = SepCmaEs::new(&multi_anchor, 0.11);

    let mut rng = Rng::new(20261226);
    let kids = generate_offspring_tri(
        &general_cma,
        &sprint_cma,
        &multi_cma,
        &elites,
        &sprint_anchors,
        &multi_anchors,
        120,
        &mut rng,
    );
    assert_eq!(kids.len(), 120);

    let mut near_multi = 0usize;
    let mut near_sprint = 0usize;
    let mut pure_sprint_multi_graft = 0usize;

    for (_, w) in &kids {
        assert_eq!(w.len(), TOTAL_WEIGHTS);
        if is_fine_around(w, &multi_anchor) {
            near_multi += 1;
        }
        if is_fine_around(w, &sprint_anchor) {
            near_sprint += 1;
        }
        let eq_s = ORGAN_BLOCKS
            .iter()
            .filter(|&&(s, l)| (s..s + l).all(|i| w[i].to_bits() == sprint_anchor[i].to_bits()))
            .count();
        let eq_m = ORGAN_BLOCKS
            .iter()
            .filter(|&&(s, l)| (s..s + l).all(|i| w[i].to_bits() == multi_anchor[i].to_bits()))
            .count();
        if eq_s + eq_m == ORGAN_BLOCKS.len() && ((1..=2).contains(&eq_s) || (1..=2).contains(&eq_m)) {
            pure_sprint_multi_graft += 1;
        }
    }

    assert!(
        near_multi * 100 >= 120 * 18,
        "expected >= 18% fine offspring around multi_anchor, got {near_multi}/120"
    );
    assert!(
        near_sprint * 100 >= 120 * 18,
        "expected >= 18% fine offspring around sprint_anchor, got {near_sprint}/120"
    );
    assert!(
        pure_sprint_multi_graft >= 1,
        "expected exact zero-noise sprint <-> multi surgical graft offspring, got {pure_sprint_multi_graft}"
    );
}
