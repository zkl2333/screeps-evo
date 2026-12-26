//! Compact JSON serialization and disk persistence for `evolve.rs` reports and checkpoints.

use crate::scoring::{CandidateEval, SeedEvalResult};
use std::fs;
use std::path::Path;
use util::json::Json;

pub fn jnum(v: f64) -> Json {
    Json::Num(if v.is_finite() { v } else { 0.0 })
}

/// Full-precision JSON number for neural network weights (zero quantization drift on reload).
pub fn jweight(v: f64) -> Json {
    Json::Num(if v.is_finite() { v } else { 0.0 })
}

pub fn jopt_u64(v: Option<u64>) -> Json {
    v.map_or(Json::Null, |x| Json::Num(x as f64))
}

pub fn eval_metrics_to_json(sr: &SeedEvalResult) -> Json {
    let m = &sr.metrics;
    let s = &sr.score;
    Json::Obj(vec![
        ("seed".into(), Json::Num(sr.seed as f64)),
        ("rcl".into(), Json::Num(m.rcl as f64)),
        ("progress".into(), jnum(m.progress)),
        ("cumProgress".into(), Json::Num(m.cum_progress as f64)),
        ("fitness".into(), jnum(s.fitness)),
        ("rcl2Tick".into(), jopt_u64(m.rcl2_tick)),
        ("rcl3Tick".into(), jopt_u64(m.rcl3_tick)),
        ("rcl4Tick".into(), jopt_u64(m.rcl4_tick)),
        ("rcl5Tick".into(), jopt_u64(m.rcl5_tick)),
        ("aliveCreeps".into(), Json::Num(m.alive_creeps as f64)),
        ("totalSpawned".into(), Json::Num(m.total_spawned as f64)),
        ("zeroMoveSpawned".into(), Json::Num(m.zero_move_spawned as f64)),
        ("pullActions".into(), Json::Num(m.pull_actions as f64)),
        ("renewActions".into(), Json::Num(m.renew_actions as f64)),
        ("dropActions".into(), Json::Num(m.drop_actions as f64)),
        ("extBuilt".into(), Json::Num(m.ext_built as f64)),
        ("contBuilt".into(), Json::Num(m.cont_built as f64)),
        ("storageBuilt".into(), Json::Num(m.storage_built as f64)),
        ("roadsBuilt".into(), Json::Num(m.roads_built as f64)),
        ("energyCap".into(), Json::Num(m.energy_cap as f64)),
        ("remotesSeen".into(), Json::Num(m.remotes_seen as f64)),
        ("remotesReserved".into(), Json::Num(m.remotes_reserved as f64)),
        ("reserveActions".into(), Json::Num(m.reserve_actions as f64)),
        ("remoteHarvestedEnergy".into(), jnum(m.remote_harvested_energy)),
        ("harvestedEnergy".into(), jnum(m.harvested_energy)),
        ("deliveredSpawnEnergy".into(), jnum(m.delivered_spawn_energy)),
        ("concurrentHFTicks".into(), Json::Num(m.concurrent_hf_ticks as f64)),
        ("dualHandTicks".into(), Json::Num(m.dual_hand_ticks as f64)),
        ("spawnPos".into(), Json::Arr(vec![Json::Num(m.spawn_pos.0 as f64), Json::Num(m.spawn_pos.1 as f64)])),
        ("defaultSpawnPos".into(), Json::Arr(vec![Json::Num(m.default_spawn_pos.0 as f64), Json::Num(m.default_spawn_pos.1 as f64)])),
        ("errors".into(), Json::Num(m.errors as f64)),
    ])
}

pub fn cand_to_json(c: &CandidateEval, include_weights: bool) -> Json {
    let mut fields = vec![
        ("origin".into(), Json::Str(c.origin.clone())),
        ("meanFitness".into(), jnum(c.mean_fitness)),
        ("minSeedFitness".into(), jnum(c.min_seed_fitness)),
        ("meanCumProgress".into(), jnum(c.mean_cum_progress)),
        ("maxSeedCum".into(), Json::Num(c.max_seed_cum as f64)),
        ("secondSeedCum".into(), Json::Num(c.second_seed_cum as f64)),
        ("rcl4Count".into(), Json::Num(c.rcl4_count as f64)),
        ("rcl5Count".into(), Json::Num(c.rcl5_count as f64)),
        ("minRcl4Tick".into(), jopt_u64(c.min_rcl4_tick)),
        ("secondRcl4Tick".into(), jopt_u64(c.second_rcl4_tick)),
        ("minRcl5Tick".into(), jopt_u64(c.min_rcl5_tick)),
        ("secondRcl5Tick".into(), jopt_u64(c.second_rcl5_tick)),
        ("maxRcl".into(), Json::Num(c.max_rcl as f64)),
        ("maxEnergyCap".into(), Json::Num(c.max_energy_cap as f64)),
        ("meanEnergyCap".into(), jnum(c.mean_energy_cap)),
        ("totalExtBuilt".into(), Json::Num(c.total_ext_built as f64)),
        ("totalContBuilt".into(), Json::Num(c.total_cont_built as f64)),
        ("totalStorageBuilt".into(), Json::Num(c.total_storage_built as f64)),
        ("totalReserveActions".into(), Json::Num(c.total_reserve_actions as f64)),
        ("totalRemoteEnergy".into(), jnum(c.total_remote_energy)),
        ("totalErrors".into(), Json::Num(c.total_errors as f64)),
        ("seeds".into(), Json::Arr(c.seeds.iter().map(eval_metrics_to_json).collect())),
    ];
    if include_weights {
        fields.push((
            "weights".into(),
            Json::Arr(c.weights.iter().map(|&w| jweight(w)).collect()),
        ));
    }
    Json::Obj(fields)
}

pub fn write_json(path: &str, val: &Json) -> Result<(), String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, val.stringify_pretty(2)).map_err(|e| format!("write {path}: {e}"))
}
