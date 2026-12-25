//! Unit tests for multi-RCL5 ecological niche preservation (`sprint` multi-seed + `remote` CLAIM)
//! and real `krebs` 1x1 multi-room replay recording & blind-seed firewall.

use crate::evolve_io::cand_to_json;
use crate::genome::default_weights_path;
use crate::replay::{record_replay_json, ReplayConfig};
use crate::runtime::EvalRunMetrics;
use crate::scoring::{compute_score, select_ecological_elites, CandidateEval, ScoreMode, SeedEvalResult};
use crate::world::WorldMode;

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
        vec![peak_fast_idx, multi_near_idx],
        "sprint must preserve fastest peak + highest second_seed_cum multi-map candidate: {picks:?}"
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
