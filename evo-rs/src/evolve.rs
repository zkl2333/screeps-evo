//! Zero-copy 3-rung in-memory funnel evolution with deterministic cached elite passthrough,
//! optional mid-game mother-fork screening, and parallel multi-seed evaluation.

use crate::body::Rng;
use crate::cma_es::{generate_offspring_tri, step_annealed_cma, SepCmaEs};
use crate::evolve_funnel::{
    eval_full_horizon, eval_funnel_in_memory, eval_slice_then_full, run_batch_parallel,
};
use crate::evolve_io::{cand_to_json, jnum, jopt_u64, write_json};
use crate::genome::{load_warm_start_entries, load_weights_from_json, unseal_dormant_biases, GenomeV4};
use crate::runtime::SimRunner;
use crate::scoring::{
    check_training_seeds, compute_score, select_ecological_elites, CandidateEval, ScoreMode,
    SeedEvalResult,
};
use crate::world::{setup_world, WorldMode};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use util::json::Json;

pub struct EvolveConfig {
    pub mode: WorldMode,
    pub seeds: Vec<u64>,
    pub warm_start_paths: Vec<String>,
    pub pop: usize,
    pub elites: usize,
    pub gens: usize,
    pub rungs: [u64; 3],
    pub slice_ticks: Option<u64>,
    pub threads: usize,
    pub score_mode: ScoreMode,
    pub rng_seed: u64,
    pub sigma: f64,
    pub out_path: Option<String>,
    pub checkpoint_path: Option<String>,
}

#[allow(dead_code)]
pub struct EvolveSummary {
    pub gen_best_fitness: Vec<f64>,
    pub gen_ticks: Vec<u64>,
    pub total_ticks: u64,
    pub total_errors: u64,
    pub champion: CandidateEval,
}

type SprintKey = (usize, Reverse<u64>, u64, u64);

fn sprint_rank_key(c: &CandidateEval) -> SprintKey {
    (c.rcl5_count, Reverse(c.min_rcl5_tick.unwrap_or(u64::MAX)), c.max_seed_cum, c.second_seed_cum)
}

type MultiSprintKey = (bool, usize, Reverse<u64>, u64);

fn multi_sprint_key(c: &CandidateEval) -> MultiSprintKey {
    let multi = c.rcl5_count >= 2;
    (multi, if multi { c.rcl5_count } else { 0 }, Reverse(c.second_rcl5_tick.unwrap_or(u64::MAX)), c.second_seed_cum)
}

fn new_funnel_keeps(elites: usize, count: usize) -> (usize, usize) {
    let floor1 = elites.max((elites + 4).min(count * 65 / 100));
    let floor2 = elites.max((elites + 3).min(count * 45 / 100));
    let k1 = floor1.max((count as f64 * 0.55).ceil() as usize).min(count);
    let k2 = floor2.max((count as f64 * 0.34).ceil() as usize).min(k1);
    (k1, k2)
}

fn top_distinct_slices<'a>(ranked: &[&'a CandidateEval], limit: usize) -> Vec<&'a [f64]> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(limit);
    for e in ranked {
        if out.len() >= limit { break; }
        if seen.insert(e.phenotype_key()) {
            out.push(e.weights.as_slice());
        }
    }
    out
}

fn top_distinct_weights(ranked: &[&CandidateEval], limit: usize) -> Vec<Vec<f64>> {
    top_distinct_slices(ranked, limit).into_iter().map(|s| s.to_vec()).collect()
}

fn reanchor_mean_if_changed(cma: &mut SepCmaEs, weights: &[f64]) {
    if weights != cma.mean.as_slice() {
        cma.mean.copy_from_slice(weights);
        cma.p_sigma.fill(0.0);
        cma.p_c.fill(0.0);
    }
}

/// Legacy test helper: builds up to 3 heterogeneous speedrun anchors (top-2 sprint + #1 multi).
#[cfg(test)]
pub(crate) fn select_sprint_anchors(
    finals: &[CandidateEval],
    sprint_ranked: &[&CandidateEval],
) -> Vec<Vec<f64>> {
    let mut seen_pheno = BTreeSet::new();
    let mut anchors: Vec<Vec<f64>> = Vec::with_capacity(3);
    for e in sprint_ranked {
        if anchors.len() >= 2 { break; }
        if seen_pheno.insert(e.phenotype_key()) {
            anchors.push(e.weights.clone());
        }
    }
    if anchors.len() < 3 {
        let mut multi_ranked: Vec<&CandidateEval> = finals.iter().collect();
        multi_ranked.sort_by(|a, b| {
            multi_sprint_key(b)
                .cmp(&multi_sprint_key(a))
                .then_with(|| b.mean_fitness.total_cmp(&a.mean_fitness))
                .then_with(|| a.id.cmp(&b.id))
        });
        for e in multi_ranked {
            if seen_pheno.insert(e.phenotype_key()) {
                anchors.push(e.weights.clone());
                break;
            }
        }
    }
    if anchors.len() < 3 {
        for e in sprint_ranked {
            if anchors.len() >= 3 { break; }
            if seen_pheno.insert(e.phenotype_key()) {
                anchors.push(e.weights.clone());
            }
        }
    }
    anchors
}

pub fn eval_weights_parallel(
    weights: &[f64],
    origin: String,
    mode: WorldMode,
    seeds: &[u64],
    ticks: u64,
    threads: usize,
    score_mode: ScoreMode,
) -> Result<(CandidateEval, u64), String> {
    let g = GenomeV4::decode(weights)?;
    let ran_ticks = AtomicU64::new(0);
    let results: Mutex<Vec<(usize, SeedEvalResult)>> = Mutex::new(Vec::with_capacity(seeds.len()));
    run_batch_parallel(seeds.len(), threads, |si, pool| {
        let seed = seeds[si];
        let sim = setup_world(seed, mode, None, pool).expect("setup_world");
        let mut r = SimRunner::new(sim, g.clone());
        ran_ticks.fetch_add(r.run_ticks(ticks), Ordering::Relaxed);
        let sc = compute_score(&r.metrics, ticks, score_mode);
        results.lock().unwrap().push((si, SeedEvalResult { seed, metrics: r.metrics, score: sc }));
    });
    let mut rows = results.into_inner().unwrap();
    rows.sort_by_key(|(i, _)| *i);
    let srs = rows.into_iter().map(|(_, s)| s).collect();
    Ok((CandidateEval::summarize(0, origin, weights.to_vec(), srs), ran_ticks.load(Ordering::Relaxed)))
}

pub fn run_eval_cli(
    paths: &[String],
    mode: WorldMode,
    seeds: &[u64],
    ticks: u64,
    threads: usize,
    score_mode: ScoreMode,
    allow_blind: bool,
) -> Result<(), String> {
    if !allow_blind {
        check_training_seeds(seeds)?;
    }
    for p in paths {
        let w = load_weights_from_json(p)?;
        let t0 = Instant::now();
        let (ev, tot_ticks) = eval_weights_parallel(&w, p.clone(), mode, seeds, ticks, threads, score_mode)?;
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "[eval] world={} score={} ticks={} simTicks={} elapsed={:.2}s agg_tps={:.1} meanFit={:.1} minFit={:.1} meanCum={:.0} maxRcl={} maxCap={} meanCap={:.0} ext={} res={} remE={:.0} errs={} weights={}",
            mode.as_str(), score_mode.as_str(), ticks, tot_ticks, dt, tot_ticks as f64 / dt.max(1e-6),
            ev.mean_fitness, ev.min_seed_fitness, ev.mean_cum_progress, ev.max_rcl, ev.max_energy_cap,
            ev.mean_energy_cap, ev.total_ext_built, ev.total_reserve_actions, ev.total_remote_energy, ev.total_errors, p
        );
        for sr in &ev.seeds {
            let m = &sr.metrics;
            let reloc = m.spawn_pos != m.default_spawn_pos;
            println!(
                "  seed={:<2} rcl={} cum={:<7} fit={:<9.1} r2={:?} r3={:?} r4={:?} r5={:?} cap={:<4} ext={}/{} cont={} rd={} sp={} reloc={} alive={} spawned={} 0M={} pull={} renew={} drop={} res={} remE={:.0} err={}",
                sr.seed, m.rcl, m.cum_progress, sr.score.fitness, m.rcl2_tick, m.rcl3_tick, m.rcl4_tick, m.rcl5_tick,
                m.energy_cap, m.ext_built, m.ext_placed, m.cont_built, m.roads_built,
                format!("{},{}", m.spawn_pos.0, m.spawn_pos.1), reloc, m.alive_creeps, m.total_spawned,
                m.zero_move_spawned, m.pull_actions, m.renew_actions, m.drop_actions,
                m.reserve_actions, m.remote_harvested_energy, m.errors
            );
        }
    }
    Ok(())
}

pub(crate) fn merge_cached_and_new_finals(cached_elites: &[CandidateEval], new_finals: Vec<CandidateEval>) -> Vec<CandidateEval> {
    let mut merged = Vec::with_capacity(cached_elites.len() + new_finals.len());
    let mut seen_phenos = BTreeSet::new();
    for (k, elite) in cached_elites.iter().enumerate() {
        let mut c = elite.clone();
        c.id = k;
        c.origin = format!("elite#{k}");
        seen_phenos.insert(c.phenotype_key());
        merged.push(c);
    }
    for mut cand in new_finals {
        let pkey = cand.phenotype_key();
        if merged.iter().all(|e| e.weights != cand.weights) && seen_phenos.insert(pkey) {
            cand.id = merged.len();
            merged.push(cand);
        }
    }
    merged
}

pub fn run_evolve(cfg: EvolveConfig) -> Result<(), String> {
    run_evolve_summary(cfg).map(|_| ())
}

pub fn run_evolve_summary(cfg: EvolveConfig) -> Result<EvolveSummary, String> {
    check_training_seeds(&cfg.seeds)?;
    if !(cfg.rungs[0] <= cfg.rungs[1] && cfg.rungs[1] <= cfg.rungs[2] && cfg.rungs[2] > 0) {
        return Err(format!("invalid rungs {:?}; expected 0 < r1 <= r2 <= r3", cfg.rungs));
    }
    if let Some(st) = cfg.slice_ticks {
        if st >= cfg.rungs[1] {
            return Err(format!("slice-ticks ({st}) must be < rung2 ({})", cfg.rungs[1]));
        }
    }
    let mut warm: Vec<(String, Vec<f64>)> = Vec::new();
    for p in &cfg.warm_start_paths {
        for (tag, mut w) in load_warm_start_entries(p)? {
            unseal_dormant_biases(&mut w);
            if warm.iter().all(|(_, ew)| ew != &w) { warm.push((tag, w)); }
        }
    }
    if warm.len() > cfg.pop { warm.truncate(cfg.pop); }
    if warm.is_empty() { return Err("at least one warm-start JSON required".into()); }
    let mut rng = Rng::new(cfg.rng_seed);
    let mut cma = SepCmaEs::new(&warm[0].1, cfg.sigma);
    let mut sprint_cma = SepCmaEs::new(&warm[0].1, cfg.sigma);
    let mut multi_cma = SepCmaEs::new(&warm[0].1, cfg.sigma);
    let mut elite_weights: Vec<Vec<f64>> = warm.iter().map(|(_, w)| w.clone()).collect();
    let mut sprint_anchors: Vec<Vec<f64>> = warm.iter().take(2).map(|(_, w)| w.clone()).collect();
    let mut multi_anchors: Vec<Vec<f64>> = warm.iter().take(2).map(|(_, w)| w.clone()).collect();
    let keep1 = (cfg.elites * 2).max((cfg.pop as f64 * 0.45).ceil() as usize).min(cfg.pop);
    let keep2 = (cfg.elites + 2).max((cfg.elites as f64 * 1.6).ceil() as usize).min(keep1);

    let mut history_json = Vec::new();
    let mut gen_best_fitness = Vec::with_capacity(cfg.gens);
    let mut gen_ticks_hist = Vec::with_capacity(cfg.gens);
    let mut champion: Option<CandidateEval> = None;
    let mut best_sprint_key: Option<SprintKey> = None;
    let mut best_multi_key: Option<MultiSprintKey> = None;
    let mut last_elites: Vec<CandidateEval> = Vec::new();
    let mut stagnant_gens = 0usize;
    let mut sprint_stagnant_gens = 0usize;
    let mut multi_stagnant_gens = 0usize;
    let mut grand_ticks = 0u64;
    let mut grand_errors = 0u64;
    let t_all = Instant::now();

    for gen in 1..=cfg.gens {
        let t_gen = Instant::now();
        let (finals, gen_ticks, gen_errs) = if cfg.slice_ticks.is_none() && gen == 1 {
            // Gen-1 warm-start parent direct full-horizon passthrough (no r1/r2 early elimination).
            let direct_n = warm.len().min(cfg.elites + 6);
            let warm_direct: Vec<(String, Vec<f64>)> = warm[..direct_n]
                .iter()
                .map(|(p, w)| (format!("warm:{p}"), w.clone()))
                .collect();
            let (warm_finals, warm_ticks) = eval_full_horizon(&warm_direct, &cfg);
            let mut funnel_items: Vec<(String, Vec<f64>)> = warm[direct_n..]
                .iter()
                .map(|(p, w)| (format!("warm:{p}"), w.clone()))
                .collect();
            let need = cfg.pop.saturating_sub(direct_n + funnel_items.len());
            funnel_items.extend(generate_offspring_tri(
                &cma, &sprint_cma, &multi_cma, &elite_weights, &sprint_anchors, &multi_anchors, need, &mut rng,
            ));
            let (new_finals, new_ticks) = if funnel_items.is_empty() {
                (Vec::new(), 0)
            } else {
                let (keep1_new, keep2_new) = new_funnel_keeps(cfg.elites, funnel_items.len());
                eval_funnel_in_memory(&funnel_items, &cfg, keep1_new, keep2_new)
            };
            let mut merged = merge_cached_and_new_finals(&warm_finals, new_finals);
            for (k, wf) in warm_finals.iter().enumerate() {
                merged[k].origin = wf.origin.clone();
            }
            let errs: u64 = merged.iter().map(|c| c.total_errors).sum();
            (merged, warm_ticks + new_ticks, errs)
        } else if cfg.slice_ticks.is_none() && gen >= 2 && !last_elites.is_empty() {
            // Deterministic cached elite passthrough: evaluate only fresh offspring through the 3-rung funnel.
            let new_count = cfg.pop.saturating_sub(last_elites.len());
            let new_items = generate_offspring_tri(
                &cma, &sprint_cma, &multi_cma, &elite_weights, &sprint_anchors, &multi_anchors, new_count, &mut rng,
            );
            let (keep1_new, keep2_new) = new_funnel_keeps(cfg.elites, new_count);
            let (new_finals, ticks) = eval_funnel_in_memory(&new_items, &cfg, keep1_new, keep2_new);
            let errs: u64 = new_finals.iter().map(|c| c.total_errors).sum();
            let merged = merge_cached_and_new_finals(&last_elites, new_finals);
            (merged, ticks, errs)
        } else {
            let mut items: Vec<(String, Vec<f64>)> = Vec::with_capacity(cfg.pop);
            if gen == 1 {
                for (p, w) in &warm { items.push((format!("warm:{p}"), w.clone())); }
            } else {
                for (k, w) in elite_weights.iter().enumerate() {
                    if items.len() < cfg.pop { items.push((format!("elite#{k}"), w.clone())); }
                }
            }
            let need = cfg.pop.saturating_sub(items.len());
            items.extend(generate_offspring_tri(
                &cma, &sprint_cma, &multi_cma, &elite_weights, &sprint_anchors, &multi_anchors, need, &mut rng,
            ));
            let (finals, ticks) = match cfg.slice_ticks {
                Some(st) => eval_slice_then_full(&items, &elite_weights[0], &cfg, st, keep2),
                None => eval_funnel_in_memory(&items, &cfg, keep1, keep2),
            };
            let errs: u64 = finals.iter().map(|c| c.total_errors).sum();
            (finals, ticks, errs)
        };

        let picks = select_ecological_elites(&finals, cfg.elites);
        let mut bucket_counts: BTreeMap<&str, usize> = BTreeMap::new();
        let mut new_elites = Vec::with_capacity(picks.len());
        for p in &picks {
            *bucket_counts.entry(p.bucket).or_insert(0) += 1;
            new_elites.push(finals[p.index].clone());
        }
        // Rank finals by generalist mean_fitness, single-map sprint_rank_key, and multi-map pioneer key.
        let mut fit_ranked: Vec<&CandidateEval> = finals.iter().collect();
        fit_ranked.sort_by(|a, b| b.mean_fitness.total_cmp(&a.mean_fitness).then(a.id.cmp(&b.id)));
        let mut sprint_ranked: Vec<&CandidateEval> = finals.iter().collect();
        sprint_ranked.sort_by(|a, b| {
            sprint_rank_key(b)
                .cmp(&sprint_rank_key(a))
                .then_with(|| b.mean_fitness.total_cmp(&a.mean_fitness))
                .then_with(|| a.id.cmp(&b.id))
        });
        let mut multi_ranked: Vec<&CandidateEval> = finals.iter().collect();
        multi_ranked.sort_by(|a, b| {
            multi_sprint_key(b)
                .cmp(&multi_sprint_key(a))
                .then_with(|| b.mean_fitness.total_cmp(&a.mean_fitness))
                .then_with(|| a.id.cmp(&b.id))
        });
        let sprint_best = sprint_ranked[0];
        let multi_best = multi_ranked[0];

        let mu_fit = (cfg.elites / 2).max(2).min(fit_ranked.len());
        let mut seen_cma_pheno = BTreeSet::new();
        let mut cma_order: Vec<&[f64]> = Vec::with_capacity(mu_fit);
        for lead in [fit_ranked[0], sprint_best, multi_best] {
            if cma_order.len() < mu_fit && seen_cma_pheno.insert(lead.phenotype_key()) {
                cma_order.push(lead.weights.as_slice());
            }
        }
        for e in &fit_ranked {
            if cma_order.len() >= mu_fit { break; }
            if seen_cma_pheno.insert(e.phenotype_key()) {
                cma_order.push(e.weights.as_slice());
            }
        }
        let sprint_order = top_distinct_slices(&sprint_ranked, 4);
        let multi_order = top_distinct_slices(&multi_ranked, 4);
        sprint_anchors = top_distinct_weights(&sprint_ranked, 2);
        multi_anchors = top_distinct_weights(&multi_ranked, 2);
        elite_weights = new_elites.iter().map(|e| e.weights.clone()).collect();

        let best = fit_ranked[0].clone();
        let champ_improved = champion.as_ref().is_none_or(|c| best.mean_fitness > c.mean_fitness + 1e-6);
        if champ_improved { champion = Some(best.clone()); }
        let cur_sprint_key = sprint_rank_key(sprint_best);
        let sprint_improved = best_sprint_key.is_none_or(|k| cur_sprint_key > k);
        if sprint_improved { best_sprint_key = Some(cur_sprint_key); }
        let cur_multi_key = multi_sprint_key(multi_best);
        let multi_improved = best_multi_key.is_none_or(|k| cur_multi_key > k);
        if multi_improved { best_multi_key = Some(cur_multi_key); }

        if gen == 1 {
            reanchor_mean_if_changed(&mut sprint_cma, &sprint_best.weights);
            reanchor_mean_if_changed(&mut multi_cma, &multi_best.weights);
        }
        let general_best = &champion.as_ref().unwrap().weights;
        step_annealed_cma(&mut cma, &cma_order, general_best, champ_improved, &mut stagnant_gens, [0.06, 0.12, 0.20], 0.26);
        step_annealed_cma(&mut sprint_cma, &sprint_order, &sprint_best.weights, sprint_improved, &mut sprint_stagnant_gens, [0.045, 0.095, 0.16], 0.24);
        step_annealed_cma(&mut multi_cma, &multi_order, &multi_best.weights, multi_improved, &mut multi_stagnant_gens, [0.055, 0.11, 0.18], 0.26);

        grand_ticks += gen_ticks;
        grand_errors += gen_errs;
        gen_best_fitness.push(best.mean_fitness);
        gen_ticks_hist.push(gen_ticks);
        let dt = t_gen.elapsed().as_secs_f64();
        println!(
            "[gen {gen}/{}] elapsed={dt:.2}s agg_tps={:.1} best_fit={:.1} best_rcl={} best_cum={:.0} max_cap={} res={} remE={:.0} errs={gen_errs} sigma={:.4} s_sigma={:.4} m_sigma={:.4} mean_std={:.4} buckets=[top={},infra={},remote={},sprint={},floor={}]",
            cfg.gens, gen_ticks as f64 / dt.max(1e-6), best.mean_fitness, best.max_rcl, best.mean_cum_progress,
            best.max_energy_cap, best.total_reserve_actions, best.total_remote_energy, cma.sigma, sprint_cma.sigma, multi_cma.sigma, cma.mean_std(),
            bucket_counts.get("top").copied().unwrap_or(0) + bucket_counts.get("top_fill").copied().unwrap_or(0),
            bucket_counts.get("infra").copied().unwrap_or(0),
            bucket_counts.get("remote").copied().unwrap_or(0),
            bucket_counts.get("sprint").copied().unwrap_or(0),
            bucket_counts.get("floor").copied().unwrap_or(0)
        );
        history_json.push(Json::Obj(vec![
            ("gen".into(), Json::Num(gen as f64)),
            ("elapsedSec".into(), jnum(dt)),
            ("totalTicks".into(), Json::Num(gen_ticks as f64)),
            ("aggTps".into(), jnum(gen_ticks as f64 / dt.max(1e-6))),
            ("sigma".into(), jnum(cma.sigma)),
            ("sprintSigma".into(), jnum(sprint_cma.sigma)),
            ("multiSigma".into(), jnum(multi_cma.sigma)),
            ("best".into(), cand_to_json(&best, false)),
        ]));
        last_elites = new_elites;
        if let Some(ref cp) = cfg.checkpoint_path {
            let ckpt = Json::Obj(vec![
                ("gen".into(), Json::Num(gen as f64)),
                ("sigma".into(), jnum(cma.sigma)),
                ("sprintSigma".into(), jnum(sprint_cma.sigma)),
                ("multiSigma".into(), jnum(multi_cma.sigma)),
                ("champion".into(), cand_to_json(champion.as_ref().unwrap(), true)),
                ("elites".into(), Json::Arr(last_elites.iter().map(|e| cand_to_json(e, true)).collect())),
            ]);
            write_json(cp, &ckpt)?;
        }
    }

    let total_dt = t_all.elapsed().as_secs_f64();
    let champ = champion.expect("at least one generation");
    println!(
        "[evolve-done] gens={} total_ticks={} total_elapsed={:.2}s agg_tps={:.1} total_errors={} champ_fit={:.1} champ_rcl={} champ_cum={:.0}",
        cfg.gens, grand_ticks, total_dt, grand_ticks as f64 / total_dt.max(1e-6), grand_errors,
        champ.mean_fitness, champ.max_rcl, champ.mean_cum_progress
    );
    if let Some(ref op) = cfg.out_path {
        let report = Json::Obj(vec![
            ("config".into(), Json::Obj(vec![
                ("world".into(), Json::Str(cfg.mode.as_str().into())),
                ("scoreMode".into(), Json::Str(cfg.score_mode.as_str().into())),
                ("seeds".into(), Json::Arr(cfg.seeds.iter().map(|&s| Json::Num(s as f64)).collect())),
                ("pop".into(), Json::Num(cfg.pop as f64)),
                ("elites".into(), Json::Num(cfg.elites as f64)),
                ("gens".into(), Json::Num(cfg.gens as f64)),
                ("rungs".into(), Json::Arr(cfg.rungs.iter().map(|&r| Json::Num(r as f64)).collect())),
                ("sliceTicks".into(), jopt_u64(cfg.slice_ticks)),
                ("threads".into(), Json::Num(cfg.threads as f64)),
            ])),
            ("totalTicks".into(), Json::Num(grand_ticks as f64)),
            ("totalElapsedSec".into(), jnum(total_dt)),
            ("aggTps".into(), jnum(grand_ticks as f64 / total_dt.max(1e-6))),
            ("totalErrors".into(), Json::Num(grand_errors as f64)),
            ("champion".into(), cand_to_json(&champ, true)),
            ("elites".into(), Json::Arr(last_elites.iter().map(|e| cand_to_json(e, true)).collect())),
            ("history".into(), Json::Arr(history_json)),
        ]);
        write_json(op, &report)?;
    }
    Ok(EvolveSummary { gen_best_fitness, gen_ticks: gen_ticks_hist, total_ticks: grand_ticks, total_errors: grand_errors, champion: champ })
}
