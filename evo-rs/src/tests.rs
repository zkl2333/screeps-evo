//! Automated verification tests: neural parity, physics & capacity unlock, clone determinism, and line-count gate.

use crate::driver::SimRunner;
use crate::genome::{default_weights_path, load_weights_from_json, GenomeV4, TOTAL_WEIGHTS};
use crate::world::{setup_world, WorldMode};
use std::fs;
use util::pool::Pool;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff < tol,
        "{label}: actual={actual} expected={expected} diff={diff} tol={tol}"
    );
}

#[test]
fn neural_parity_with_node_evo_v4() {
    let weights = load_weights_from_json(default_weights_path()).expect("load elite1-infra weights");
    assert_eq!(weights.len(), TOTAL_WEIGHTS);
    let g = GenomeV4::decode(&weights).expect("decode elite1-infra");

    // Scalar decoding parity against Node evo-v4/src/genome-v4.js
    assert_eq!(g.scalars.patience_ticks, 94);
    assert_close(g.scalars.foot_stickiness, 1.082362844493454, 1e-6, "foot_stickiness");
    assert_close(g.scalars.fatigue_road_weight, 0.9814407286456446, 1e-6, "fatigue_road_weight");
    assert_close(g.scalars.claim_scale, 0.6831219480168599, 1e-6, "claim_scale");
    assert_eq!(g.scalars.road_heat_threshold, 9);
    assert_close(g.scalars.tug_priority_bias, -1.47715, 1e-6, "tug_priority_bias");
    assert_close(g.scalars.renew_foot_bias, -0.36478, 1e-6, "renew_foot_bias");
    assert_close(g.scalars.feed_foot_bias, -30.0, 1e-6, "feed_foot_bias");
    assert_close(g.scalars.renew_action_bias, 0.34509, 1e-6, "renew_action_bias");
    assert_close(g.scalars.drop_action_bias, -30.0, 1e-6, "drop_action_bias");
    assert_close(g.scalars.free_transfer_bias, -30.0, 1e-6, "free_transfer_bias");
    assert_close(g.scalars.take_exec_gate, -9.0, 1e-6, "take_exec_gate");
    assert_close(g.scalars.spawn_relocate_gate, 0.71337, 1e-6, "spawn_relocate_gate");

    // forwardSpawnAndInfra & scoreFootCandidate parity
    let sp_in: [f64; 22] = std::array::from_fn(|i| (i as f64 * 0.7 + 0.1).sin() * 0.8);
    let sp = g.forward_spawn_and_infra(&sp_in);
    let exp_spawn_out = [
        -0.7732039240836592,
        -0.8427607097809502,
        -1.097328078049444,
        -5.539667080961998,
        -1.5878972740383632,
        -0.04579583067214005,
    ];
    let exp_infra_out = [
        1.8154845538480293,
        1.7134691476308337,
        -0.7800027445855531,
        1.9058506310702579,
        1.7666347837201628,
    ];
    for (i, &e) in exp_spawn_out.iter().enumerate() {
        assert_close(sp.spawn_out[i], e, 1e-6, &format!("spawn_out[{i}]"));
    }
    for (i, &e) in exp_infra_out.iter().enumerate() {
        assert_close(sp.infra_out[i], e, 1e-6, &format!("infra_out[{i}]"));
    }
    let ft_in: [f64; 28] = std::array::from_fn(|i| (i as f64 * 0.43 - 0.2).cos() * 0.7);
    assert_close(g.score_foot_candidate(&ft_in), -0.07953251973685393, 1e-6, "foot_score");

    // Non-zero MLP8 parity against Node evo-v4/src/supply-v4.js
    let synth: Vec<f64> = (0..TOTAL_WEIGHTS).map(|i| (i as f64 * 0.13 + 0.5).sin() * 0.9).collect();
    let gs = GenomeV4::decode(&synth).expect("decode synthetic genome");
    let m_in: [f64; 10] = std::array::from_fn(|i| ((i * 3 + 1) % 11) as f64 / 10.0 - 0.5);
    assert_close(gs.take_mlp.forward(&m_in), -1.6442927544793846, 1e-6, "take_mlp");
    assert_close(gs.give_mlp.forward(&m_in), -1.6341414545308026, 1e-6, "give_mlp");
    assert_close(gs.drop_mlp.forward(&m_in), -1.6042546261140782, 1e-6, "drop_mlp");
}

#[test]
fn real_physics_and_capacity_unlock_4000_ticks() {
    let weights = load_weights_from_json(default_weights_path()).expect("load weights");
    let g = GenomeV4::decode(&weights).expect("decode weights");
    let pool = Pool::new(1);
    let sim = setup_world(2, WorldMode::ThreeByThree, None, &pool).expect("setup world");
    let mut runner = SimRunner::new(sim, g);
    runner.run_ticks(4_000);
    let m = &runner.metrics;
    assert_eq!(m.errors, 0, "expected 0 errors, got {}", m.errors);
    assert!(m.rcl >= 2, "expected RCL >= 2, got {}", m.rcl);
    assert!(m.energy_cap > 300, "expected energy_cap > 300, got {}", m.energy_cap);
    assert!(m.alive_creeps >= 15, "expected alive_creeps >= 15, got {}", m.alive_creeps);
    assert!(m.ext_built >= 1, "expected ext_built >= 1, got {}", m.ext_built);
    assert!(m.foot_calls > 1_000_000, "expected real NN foot load, got {}", m.foot_calls);
    assert!(m.pf_calls > 0, "expected real pathfinder calls, got {}", m.pf_calls);
}

#[test]
fn clone_resume_bit_exact_and_source_size_gate() {
    let weights = load_weights_from_json(default_weights_path()).expect("load weights");
    let g = GenomeV4::decode(&weights).expect("decode weights");
    let pool = Pool::new(1);

    let mut cont = SimRunner::new(setup_world(2, WorldMode::OneByOne, None, &pool).unwrap(), g.clone());
    cont.run_ticks(10_000);

    let mut prefix = SimRunner::new(setup_world(2, WorldMode::OneByOne, None, &pool).unwrap(), g);
    prefix.run_ticks(4_000);
    let mut resumed = prefix.clone_state();
    resumed.run_ticks(6_000);

    assert_eq!(cont.metrics.state_hash, resumed.metrics.state_hash);
    assert_eq!(cont.metrics.rcl, resumed.metrics.rcl);
    assert_eq!(cont.metrics.progress.to_bits(), resumed.metrics.progress.to_bits());
    assert_eq!(cont.metrics.cum_progress, resumed.metrics.cum_progress);
    assert_eq!(cont.metrics.alive_creeps, resumed.metrics.alive_creeps);
    assert_eq!(cont.metrics.ext_built, resumed.metrics.ext_built);
    assert_eq!(cont.metrics.pf_calls, resumed.metrics.pf_calls);
    assert_eq!(
        cont.metrics.neural_checksum.to_bits(),
        resumed.metrics.neural_checksum.to_bits()
    );
    assert_eq!(cont.creep_fingerprint(), resumed.creep_fingerprint());

    // Source file size gate: every evo-rs/src/*.rs strictly < 400 lines.
    for entry in fs::read_dir("src").expect("read src dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let lines = fs::read_to_string(&path).expect("read rs").lines().count();
            assert!(lines < 400, "{} has {lines} lines (must be < 400)", path.display());
        }
    }
}
