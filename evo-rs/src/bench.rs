//! Benchmarks 1 (single-core), 2 (multicore pool), and 3 (in-memory clone resume)
//! driving the FULL `evo-v4` 1,404-dim zero-role runtime organs.

use crate::genome::{perturb_weights, GenomeV4};
use crate::runtime::SimRunner;
use crate::world::{setup_world, WorldMode};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use util::pool::Pool;

pub const V8_BASELINE_TICKS_PER_SEC: f64 = 661.1;

pub fn run_single_bench(weights: &[f64], seed: u64, mode: WorldMode, ticks: u64) -> Result<(), String> {
    let genome = GenomeV4::decode(weights)?;
    let pool = Pool::new(1);
    let t_init = Instant::now();
    let sim = setup_world(seed, mode, None, &pool)?;
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
    let room_count = sim.world.rooms.len();
    let adj_count = sim.adj_rooms.len();
    let mut runner = SimRunner::new(sim, genome);

    let t0 = Instant::now();
    let executed = runner.run_ticks(ticks);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tps = (executed as f64) / (elapsed_ms / 1000.0);
    let speedup = tps / V8_BASELINE_TICKS_PER_SEC;
    let m = &runner.metrics;

    println!(
        "[bench-single] world={} ({} rooms, {} adj) seed={} ticks={}/{} init={:.1}ms elapsed={:.1}ms throughput={:.1} ticks/s speedup_vs_v8={:.2}x",
        mode.as_str(), room_count, adj_count, seed, executed, ticks, init_ms, elapsed_ms, tps, speedup
    );
    println!(
        "  metrics: rcl={} cumProgress={} rcl2={:?} rcl3={:?} rcl4={:?} rcl5={:?} alive={} spawned={} extBuilt={}/{} cont={} rd={} energyCap={} reloc={} renew={} pull={} res={} remE={:.0} errors={}",
        m.rcl, m.cum_progress, m.rcl2_tick, m.rcl3_tick, m.rcl4_tick, m.rcl5_tick, m.alive_creeps, m.total_spawned,
        m.ext_built, m.ext_placed, m.cont_built, m.roads_built, m.energy_cap,
        m.spawn_pos != m.default_spawn_pos, m.renew_actions, m.pull_actions,
        m.reserve_actions, m.remote_harvested_energy, m.errors
    );
    println!(
        "  workload: spawnInfraCalls={} footEvals={} candsBuilt={} pfCalls={} pfCacheHits={} remotesSeen={} hash={:#018x}",
        m.spawn_infra_calls, m.foot_evals, m.foot_candidates_built, m.pf_calls, m.pf_cache_hits,
        m.remotes_seen, m.state_hash
    );
    let tf = executed.max(1) as f64;
    println!(
        "  breakdown (ms/tick): sense={:.4} nn={:.4} infra={:.4} pf={:.4} engine={:.4}",
        m.ns_sense as f64 / 1e6 / tf,
        m.ns_nn as f64 / 1e6 / tf,
        m.ns_infra as f64 / 1e6 / tf,
        m.ns_pf as f64 / 1e6 / tf,
        m.ns_engine as f64 / 1e6 / tf
    );
    Ok(())
}

pub fn run_pool_bench(
    weights: &[f64],
    mode: WorldMode,
    seeds: &[u64],
    variants: usize,
    ticks: u64,
    threads: usize,
) -> Result<(), String> {
    let mut jobs: Vec<(u64, usize, Vec<f64>)> = Vec::with_capacity(seeds.len() * variants);
    for &seed in seeds {
        for v in 0..variants {
            let w = if v == 0 { weights.to_vec() } else { perturb_weights(weights, seed.wrapping_mul(1000) + v as u64, 0.05) };
            jobs.push((seed, v, w));
        }
    }
    let total_jobs = jobs.len();
    let total_ticks = std::sync::atomic::AtomicU64::new(0);
    let next_idx = AtomicUsize::new(0);
    let results_mutex = std::sync::Mutex::new(Vec::with_capacity(total_jobs));

    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let pool = Pool::new(1);
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= total_jobs { break; }
                    let (seed, variant, ref w) = jobs[i];
                    let g = GenomeV4::decode(w).expect("decode perturbed genome");
                    let sim = setup_world(seed, mode, None, &pool).expect("setup_world");
                    let mut runner = SimRunner::new(sim, g);
                    let ran = runner.run_ticks(ticks);
                    total_ticks.fetch_add(ran, Ordering::Relaxed);
                    results_mutex.lock().unwrap().push((seed, variant, runner.metrics));
                }
            });
        }
    });
    let elapsed_s = t0.elapsed().as_secs_f64();
    let total_ticks = total_ticks.load(Ordering::Relaxed);
    let agg_tps = total_ticks as f64 / elapsed_s;
    let results = results_mutex.into_inner().unwrap();

    let (mut min_rcl, mut max_rcl) = (u32::MAX, 0u32);
    let (mut sum_cum, mut sum_ext, mut sum_alive, mut sum_foot, mut sum_pf, mut total_errors) = (0u64, 0usize, 0usize, 0u64, 0u64, 0u64);
    for (_, _, m) in &results {
        min_rcl = min_rcl.min(m.rcl);
        max_rcl = max_rcl.max(m.rcl);
        sum_cum += m.cum_progress;
        sum_ext += m.ext_built;
        sum_alive += m.alive_creeps;
        sum_foot += m.foot_evals;
        sum_pf += m.pf_calls;
        total_errors += m.errors;
    }
    let n = results.len() as f64;
    println!(
        "[bench-pool] world={} threads={} jobs={} ({} seeds x {} variants) ticks/job={} total_ticks={} elapsed={:.2}s agg_throughput={:.1} ticks/s speedup_vs_single_v8={:.2}x",
        mode.as_str(), threads, total_jobs, seeds.len(), variants, ticks, total_ticks,
        elapsed_s, agg_tps, agg_tps / V8_BASELINE_TICKS_PER_SEC
    );
    println!(
        "  summary: rcl_range={}..{} mean_cumProgress={:.0} mean_extBuilt={:.2} mean_alive={:.1} total_footEvals={} total_pfCalls={} total_errors={}",
        min_rcl, max_rcl, sum_cum as f64 / n, sum_ext as f64 / n, sum_alive as f64 / n,
        sum_foot, sum_pf, total_errors
    );
    Ok(())
}

pub fn run_clone_bench(weights: &[f64], mode: WorldMode, seed: u64, split: u64, total_ticks: u64) -> Result<(), String> {
    if split >= total_ticks { return Err(format!("split ({split}) must be < ticks ({total_ticks})")); }
    let g1 = GenomeV4::decode(weights)?;
    let g2 = g1.clone();
    let pool = Pool::new(1);

    let t_cont = Instant::now();
    let mut r_a = SimRunner::new(setup_world(seed, mode, None, &pool)?, g1);
    r_a.run_ticks(total_ticks);
    let cont_ms = t_cont.elapsed().as_secs_f64() * 1000.0;

    let mut r_b = SimRunner::new(setup_world(seed, mode, None, &pool)?, g2);
    r_b.run_ticks(split);
    let clone_est_bytes = r_b.clone_estimated_bytes();
    let t_clone = Instant::now();
    let mut r_resumed = r_b.clone_state();
    let clone_us = t_clone.elapsed().as_secs_f64() * 1_000_000.0;
    let t_tail = Instant::now();
    r_resumed.run_ticks(total_ticks - split);
    let tail_ms = t_tail.elapsed().as_secs_f64() * 1000.0;

    let (ma, mb) = (&r_a.metrics, &r_resumed.metrics);
    let exact = ma.state_hash == mb.state_hash
        && ma.rcl == mb.rcl
        && ma.progress.to_bits() == mb.progress.to_bits()
        && ma.cum_progress == mb.cum_progress
        && ma.alive_creeps == mb.alive_creeps
        && ma.ext_built == mb.ext_built
        && ma.pf_calls == mb.pf_calls
        && ma.foot_evals == mb.foot_evals
        && r_a.creep_fingerprint() == r_resumed.creep_fingerprint();

    println!(
        "[bench-clone] world={} seed={} split={} total_ticks={} clone_time={:.1}us ({:.3}ms) est_clone_mem={:.1}KB cont_ms={:.1}ms resume_tail_ms={:.1}ms bit_exact={}",
        mode.as_str(), seed, split, total_ticks, clone_us, clone_us / 1000.0,
        clone_est_bytes as f64 / 1024.0, cont_ms, tail_ms, exact
    );
    println!(
        "  continuous: rcl={} cum={} alive={} extBuilt={} pfCalls={} hash={:#018x}",
        ma.rcl, ma.cum_progress, ma.alive_creeps, ma.ext_built, ma.pf_calls, ma.state_hash
    );
    println!(
        "  resumed:    rcl={} cum={} alive={} extBuilt={} pfCalls={} hash={:#018x}",
        mb.rcl, mb.cum_progress, mb.alive_creeps, mb.ext_built, mb.pf_calls, mb.state_hash
    );
    if !exact { return Err("clone-resume mismatch detected!".into()); }
    Ok(())
}
