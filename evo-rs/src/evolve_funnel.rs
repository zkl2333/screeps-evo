//! Parallel multi-seed simulation batching, mid-game mother-fork screening,
//! and lossless 2/3-seed probe-map in-memory 3-rung funnel evaluation.

use crate::evolve::EvolveConfig;
use crate::genome::GenomeV4;
use crate::runtime::{EvalRunMetrics, SimRunner};
use crate::scoring::{
    compute_score, select_ecological_elites, CandidateEval, ScoreMode, SeedEvalResult,
};
use crate::world::setup_world;
use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use util::pool::Pool;

/// Anti-parasite midgame seed potential blending controller progress, built infrastructure,
/// progress-capped remote energy, and milestone lead ticks for Rung-1/Rung-2 screening.
pub fn seed_mid_potential(sr: &SeedEvalResult, horizon: u64) -> f64 {
    let m = &sr.metrics;
    let eff_rem = if m.cum_progress == 0 && m.delivered_spawn_energy <= 0.0 {
        0.0
    } else {
        let cap = (m.cum_progress as f64) * 2.5 + m.delivered_spawn_energy * 2.0;
        m.remote_harvested_energy.min(cap).max(0.0)
    };
    let infra_invested = if m.rcl >= 2 {
        (m.ext_built.min(30) as f64) * 4_200.0
            + (m.cont_built.min(8) as f64) * 2_500.0
            + (m.storage_built.min(1) as f64) * 15_000.0
    } else {
        0.0
    };
    let bonus = |tick: Option<u64>, mult: f64| match tick {
        Some(t) => horizon.saturating_sub(t) as f64 * mult,
        None => 0.0,
    };
    let milestone_lead = bonus(m.rcl5_tick, 400.0)
        + bonus(m.rcl4_tick, 18.0)
        + bonus(m.rcl3_tick, 2.5);
    let rcl5_clear = if m.rcl >= 5 || m.rcl5_tick.is_some() { 800_000.0 } else { 0.0 };
    m.cum_progress as f64 + infra_invested + eff_rem * 0.35 + milestone_lead + rcl5_clear
}

/// Dedicated Rung-1 / Rung-2 midgame survivor selector protecting early-RCL4 + high-infra
/// single-map sprinters and dual-map pioneers while keeping ecological niche coverage.
/// Returns the selected candidates' `CandidateEval::id` values.
pub fn select_funnel_survivors(cands: &[CandidateEval], keep: usize, horizon: u64) -> Vec<usize> {
    let target = keep.min(cands.len());
    if target == 0 {
        return Vec::new();
    }
    let pots: Vec<(f64, f64)> = cands
        .iter()
        .map(|c| {
            let mut ps: Vec<f64> = c.seeds.iter().map(|sr| seed_mid_potential(sr, horizon)).collect();
            ps.sort_by(|a, b| b.total_cmp(a));
            let peak = ps.first().copied().unwrap_or(0.0);
            let second = ps.get(1).copied().unwrap_or(peak);
            (peak, second)
        })
        .collect();

    let mut order_peak: Vec<usize> = (0..cands.len()).collect();
    order_peak.sort_by(|&a, &b| {
        let (ca, cb) = (&cands[a], &cands[b]);
        (cb.rcl5_count > 0)
            .cmp(&(ca.rcl5_count > 0))
            .then_with(|| Reverse(cb.min_rcl5_tick.unwrap_or(u64::MAX)).cmp(&Reverse(ca.min_rcl5_tick.unwrap_or(u64::MAX))))
            .then_with(|| pots[b].0.total_cmp(&pots[a].0))
            .then_with(|| cb.mean_fitness.total_cmp(&ca.mean_fitness))
            .then_with(|| a.cmp(&b))
    });

    let mut order_multi: Vec<usize> = (0..cands.len()).collect();
    order_multi.sort_by(|&a, &b| {
        let (ca, cb) = (&cands[a], &cands[b]);
        (cb.rcl5_count >= 2)
            .cmp(&(ca.rcl5_count >= 2))
            .then_with(|| Reverse(cb.second_rcl5_tick.unwrap_or(u64::MAX)).cmp(&Reverse(ca.second_rcl5_tick.unwrap_or(u64::MAX))))
            .then_with(|| (cb.rcl4_count >= 2).cmp(&(ca.rcl4_count >= 2)))
            .then_with(|| pots[b].1.total_cmp(&pots[a].1))
            .then_with(|| cb.mean_fitness.total_cmp(&ca.mean_fitness))
            .then_with(|| a.cmp(&b))
    });

    let eco_order: Vec<usize> = select_ecological_elites(cands, target)
        .into_iter()
        .map(|p| p.index)
        .collect();

    let phenos: Vec<_> = cands.iter().map(CandidateEval::phenotype_key).collect();
    let mut picked: Vec<usize> = Vec::with_capacity(target);
    let mut seen = BTreeSet::new();
    let mut seen_pheno = BTreeSet::new();

    let mut take = |order: &[usize], quota: usize, dedup_pheno: bool| {
        let mut added = 0usize;
        for &idx in order {
            if added >= quota || picked.len() >= target { break; }
            if seen.contains(&idx) { continue; }
            if dedup_pheno && seen_pheno.contains(&phenos[idx]) { continue; }
            seen.insert(idx);
            seen_pheno.insert(phenos[idx].clone());
            picked.push(idx);
            added += 1;
        }
    };

    let q_peak = (target * 30 / 100).max(2).min(target);
    let q_multi = (target * 27 / 100).max(2).min(target);
    take(&order_peak, q_peak, true);
    take(&order_multi, q_multi, true);
    take(&eco_order, target, true);
    take(&eco_order, target, false);
    take(&order_peak, target, false);
    picked.into_iter().map(|idx| cands[idx].id).collect()
}

pub(crate) fn run_batch_parallel<F>(jobs: usize, threads: usize, f: F)
where
    F: Fn(usize, &Pool) + Sync,
{
    if jobs == 0 { return; }
    let next = AtomicUsize::new(0);
    let t = threads.max(1).min(jobs);
    std::thread::scope(|s| {
        for _ in 0..t {
            s.spawn(|| {
                let pool = Pool::new(1);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs { break; }
                    f(i, &pool);
                }
            });
        }
    });
}

pub(crate) fn summarize_runners(
    items: &[(String, Vec<f64>)],
    runners: &mut [Option<SimRunner>],
    seeds: &[u64],
    indices: &[usize],
    horizon: u64,
    mode: ScoreMode,
) -> Vec<CandidateEval> {
    let ns = seeds.len();
    indices.iter().map(|&ci| {
        let mut sr = Vec::with_capacity(ns);
        for (si, &seed) in seeds.iter().enumerate() {
            let m: EvalRunMetrics = runners[ci * ns + si].as_ref().expect("runner slot").metrics.clone();
            let sc = compute_score(&m, horizon, mode);
            sr.push(SeedEvalResult { seed, metrics: m, score: sc });
        }
        CandidateEval::summarize(ci, items[ci].0.clone(), items[ci].1.clone(), sr)
    }).collect()
}

pub(crate) fn eval_slice_then_full(
    items: &[(String, Vec<f64>)],
    ref_weights: &[f64],
    cfg: &EvolveConfig,
    slice_t: u64,
    keep2: usize,
) -> (Vec<CandidateEval>, u64) {
    let ns = cfg.seeds.len();
    let r2 = cfg.rungs[1];
    let r3 = cfg.rungs[2];
    let tail_r2 = r2.saturating_sub(slice_t);
    let ran_ticks = AtomicU64::new(0);
    let mothers_m: Mutex<Vec<(usize, SimRunner)>> = Mutex::new(Vec::with_capacity(ns));
    let rg = GenomeV4::decode(ref_weights).expect("ref genome");
    run_batch_parallel(ns, cfg.threads, |si, pool| {
        let sim = setup_world(cfg.seeds[si], cfg.mode, None, pool).expect("setup mother");
        let mut r = SimRunner::new(sim, rg.clone());
        ran_ticks.fetch_add(r.run_ticks(slice_t), Ordering::Relaxed);
        mothers_m.lock().unwrap().push((si, r));
    });
    let mut mothers_v = mothers_m.into_inner().unwrap();
    mothers_v.sort_by_key(|(si, _)| *si);
    let mothers: Vec<SimRunner> = mothers_v.into_iter().map(|(_, r)| r).collect();

    let n = items.len();
    let screen_slots: Vec<Mutex<Option<SimRunner>>> = (0..n * ns).map(|_| Mutex::new(None)).collect();
    run_batch_parallel(n * ns, cfg.threads, |job, _| {
        let (ci, si) = (job / ns, job % ns);
        let g = GenomeV4::decode(&items[ci].1).expect("decode");
        let mut child = mothers[si].fork_with_genome(g);
        ran_ticks.fetch_add(child.run_ticks(tail_r2), Ordering::Relaxed);
        *screen_slots[job].lock().unwrap() = Some(child);
    });
    let mut runners: Vec<Option<SimRunner>> = screen_slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let all_idx: Vec<usize> = (0..n).collect();
    let ranked = summarize_runners(items, &mut runners, &cfg.seeds, &all_idx, r2, cfg.score_mode);
    let fin_ids: Vec<usize> = select_ecological_elites(&ranked, keep2.min(n))
        .into_iter()
        .map(|p| ranked[p.index].id)
        .collect();
    drop(runners);

    let full_slots: Vec<Mutex<Option<SimRunner>>> = (0..fin_ids.len() * ns).map(|_| Mutex::new(None)).collect();
    run_batch_parallel(fin_ids.len() * ns, cfg.threads, |job, pool| {
        let (fi, si) = (job / ns, job % ns);
        let ci = fin_ids[fi];
        let g = GenomeV4::decode(&items[ci].1).expect("decode");
        let sim = setup_world(cfg.seeds[si], cfg.mode, None, pool).expect("setup_world");
        let mut r = SimRunner::new(sim, g);
        ran_ticks.fetch_add(r.run_ticks(r3), Ordering::Relaxed);
        *full_slots[job].lock().unwrap() = Some(r);
    });
    let mut full_r: Vec<Option<SimRunner>> = full_slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let fin_items: Vec<(String, Vec<f64>)> = fin_ids.iter().map(|&ci| items[ci].clone()).collect();
    let fidx: Vec<usize> = (0..fin_items.len()).collect();
    let finals = summarize_runners(&fin_items, &mut full_r, &cfg.seeds, &fidx, r3, cfg.score_mode);
    (finals, ran_ticks.load(Ordering::Relaxed))
}

pub(crate) fn eval_funnel_in_memory(
    items: &[(String, Vec<f64>)],
    cfg: &EvolveConfig,
    keep1: usize,
    keep2: usize,
) -> (Vec<CandidateEval>, u64) {
    let [r1, r2, r3] = cfg.rungs;
    let n = items.len();
    if n == 0 { return (Vec::new(), 0); }
    let ns = cfg.seeds.len();
    let probe_n = if ns >= 6 && n > keep2 {
        3
    } else if ns >= 4 && n > keep2 {
        2
    } else {
        ns
    };
    let probe_seeds = &cfg.seeds[..probe_n];
    let ran_ticks = AtomicU64::new(0);

    // Stage 1: 0 -> r1 on probe seeds (`cfg.seeds[0..probe_n]`)
    let slots: Vec<Mutex<Option<SimRunner>>> = (0..n * probe_n).map(|_| Mutex::new(None)).collect();
    run_batch_parallel(n * probe_n, cfg.threads, |job, pool| {
        let (ci, si) = (job / probe_n, job % probe_n);
        let g = GenomeV4::decode(&items[ci].1).expect("decode");
        let sim = setup_world(probe_seeds[si], cfg.mode, None, pool).expect("setup_world");
        let mut r = SimRunner::new(sim, g);
        ran_ticks.fetch_add(r.run_ticks(r1), Ordering::Relaxed);
        *slots[job].lock().unwrap() = Some(r);
    });
    let mut runners: Vec<Option<SimRunner>> = slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let all_idx: Vec<usize> = (0..n).collect();
    let s1 = summarize_runners(items, &mut runners, probe_seeds, &all_idx, r1, cfg.score_mode);
    let surv1 = select_funnel_survivors(&s1, keep1.min(n), r1);

    // Stage 2: resume in memory r1 -> r2 on probe seeds (zero replay)
    if r2 > r1 {
        let d2 = r2 - r1;
        let mut s2_slots: Vec<Mutex<Option<SimRunner>>> = Vec::with_capacity(surv1.len() * probe_n);
        for &ci in &surv1 {
            for si in 0..probe_n { s2_slots.push(Mutex::new(runners[ci * probe_n + si].take())); }
        }
        run_batch_parallel(s2_slots.len(), cfg.threads, |job, _| {
            let mut opt = s2_slots[job].lock().unwrap();
            if let Some(r) = opt.as_mut() { ran_ticks.fetch_add(r.run_ticks(d2), Ordering::Relaxed); }
        });
        for (k, &ci) in surv1.iter().enumerate() {
            for si in 0..probe_n { runners[ci * probe_n + si] = s2_slots[k * probe_n + si].lock().unwrap().take(); }
        }
    }
    let s2 = summarize_runners(items, &mut runners, probe_seeds, &surv1, r2, cfg.score_mode);
    let surv2 = select_funnel_survivors(&s2, keep2.min(surv1.len()), r2);

    // Stage 3: lossless full-seed completion to r3.
    // Dispatch longer 0->r3 runs (seeds[probe_n..ns]) first, then r2->r3 in-memory resumes (seeds[0..probe_n]).
    let nf = surv2.len();
    let final_slots: Vec<Mutex<Option<SimRunner>>> = (0..nf * ns).map(|_| Mutex::new(None)).collect();
    for (fi, &ci) in surv2.iter().enumerate() {
        for si in 0..probe_n {
            *final_slots[fi * ns + si].lock().unwrap() = runners[ci * probe_n + si].take();
        }
    }
    drop(runners);

    let d3 = r3.saturating_sub(r2);
    let mut stage3_jobs: Vec<(usize, usize)> = Vec::with_capacity(nf * ns);
    for fi in 0..nf {
        for si in probe_n..ns { stage3_jobs.push((fi, si)); }
    }
    if d3 > 0 {
        for fi in 0..nf {
            for si in 0..probe_n { stage3_jobs.push((fi, si)); }
        }
    }
    run_batch_parallel(stage3_jobs.len(), cfg.threads, |job_idx, pool| {
        let (fi, si) = stage3_jobs[job_idx];
        let slot_idx = fi * ns + si;
        if si < probe_n {
            let mut opt = final_slots[slot_idx].lock().unwrap();
            if let Some(r) = opt.as_mut() { ran_ticks.fetch_add(r.run_ticks(d3), Ordering::Relaxed); }
        } else {
            let ci = surv2[fi];
            let g = GenomeV4::decode(&items[ci].1).expect("decode");
            let sim = setup_world(cfg.seeds[si], cfg.mode, None, pool).expect("setup_world");
            let mut r = SimRunner::new(sim, g);
            ran_ticks.fetch_add(r.run_ticks(r3), Ordering::Relaxed);
            *final_slots[slot_idx].lock().unwrap() = Some(r);
        }
    });
    let mut final_runners: Vec<Option<SimRunner>> = final_slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let fin_items: Vec<(String, Vec<f64>)> = surv2.iter().map(|&ci| items[ci].clone()).collect();
    let fidx: Vec<usize> = (0..fin_items.len()).collect();
    let finals = summarize_runners(&fin_items, &mut final_runners, &cfg.seeds, &fidx, r3, cfg.score_mode);
    (finals, ran_ticks.load(Ordering::Relaxed))
}

/// Evaluates every candidate directly on all configured seeds through full `cfg.rungs[2]` ticks
/// without early-rung elimination (used for Gen-1 warm-start parent passthrough).
pub(crate) fn eval_full_horizon(
    items: &[(String, Vec<f64>)],
    cfg: &EvolveConfig,
) -> (Vec<CandidateEval>, u64) {
    let n = items.len();
    if n == 0 { return (Vec::new(), 0); }
    let ns = cfg.seeds.len();
    let r3 = cfg.rungs[2];
    let ran_ticks = AtomicU64::new(0);
    let slots: Vec<Mutex<Option<SimRunner>>> = (0..n * ns).map(|_| Mutex::new(None)).collect();
    run_batch_parallel(n * ns, cfg.threads, |job, pool| {
        let (ci, si) = (job / ns, job % ns);
        let g = GenomeV4::decode(&items[ci].1).expect("decode");
        let sim = setup_world(cfg.seeds[si], cfg.mode, None, pool).expect("setup_world");
        let mut r = SimRunner::new(sim, g);
        ran_ticks.fetch_add(r.run_ticks(r3), Ordering::Relaxed);
        *slots[job].lock().unwrap() = Some(r);
    });
    let mut runners: Vec<Option<SimRunner>> = slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let all_idx: Vec<usize> = (0..n).collect();
    let evals = summarize_runners(items, &mut runners, &cfg.seeds, &all_idx, r3, cfg.score_mode);
    (evals, ran_ticks.load(Ordering::Relaxed))
}
