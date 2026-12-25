//! Zero-copy 3-rung in-memory funnel evolution, optional mid-game mother-fork screening,
//! parallel multi-seed evaluation, and JSON report/checkpoint persistence.

use crate::body::Rng;
use crate::cma_es::{generate_offspring, SepCmaEs};
use crate::genome::{load_warm_start_entries, load_weights_from_json, GenomeV4};
use crate::runtime::{EvalRunMetrics, SimRunner};
use crate::scoring::{
    check_training_seeds, compute_score, select_ecological_elites, CandidateEval, ScoreMode,
    SeedEvalResult,
};
use crate::world::{setup_world, WorldMode};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use util::json::Json;
use util::pool::Pool;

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

fn jnum(v: f64) -> Json { Json::Num(if v.is_finite() { v } else { 0.0 }) }
fn jopt_u64(v: Option<u64>) -> Json { v.map_or(Json::Null, |x| Json::Num(x as f64)) }

fn eval_metrics_to_json(sr: &SeedEvalResult) -> Json {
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

fn cand_to_json(c: &CandidateEval, include_weights: bool) -> Json {
    let mut fields = vec![
        ("origin".into(), Json::Str(c.origin.clone())),
        ("meanFitness".into(), jnum(c.mean_fitness)),
        ("minSeedFitness".into(), jnum(c.min_seed_fitness)),
        ("meanCumProgress".into(), jnum(c.mean_cum_progress)),
        ("maxRcl".into(), Json::Num(c.max_rcl as f64)),
        ("maxEnergyCap".into(), Json::Num(c.max_energy_cap as f64)),
        ("meanEnergyCap".into(), jnum(c.mean_energy_cap)),
        ("totalExtBuilt".into(), Json::Num(c.total_ext_built as f64)),
        ("totalReserveActions".into(), Json::Num(c.total_reserve_actions as f64)),
        ("totalRemoteEnergy".into(), jnum(c.total_remote_energy)),
        ("totalErrors".into(), Json::Num(c.total_errors as f64)),
        ("seeds".into(), Json::Arr(c.seeds.iter().map(eval_metrics_to_json).collect())),
    ];
    if include_weights {
        fields.push(("weights".into(), Json::Arr(c.weights.iter().map(|&w| jnum((w * 100_000.0).round() / 100_000.0)).collect())));
    }
    Json::Obj(fields)
}

fn write_json(path: &str, val: &Json) -> Result<(), String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, val.stringify_pretty(2)).map_err(|e| format!("write {path}: {e}"))
}

fn summarize_runners(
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

fn run_batch_parallel<F>(jobs: usize, threads: usize, f: F)
where
    F: Fn(usize, &Pool) + Sync,
{
    let next = AtomicUsize::new(0);
    let t = threads.max(1).min(jobs.max(1));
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

pub fn eval_weights_parallel(
    weights: &[f64],
    origin: String,
    mode: WorldMode,
    seeds: &[u64],
    ticks: u64,
    threads: usize,
    score_mode: ScoreMode,
) -> Result<CandidateEval, String> {
    let g = GenomeV4::decode(weights)?;
    let results: Mutex<Vec<(usize, SeedEvalResult)>> = Mutex::new(Vec::with_capacity(seeds.len()));
    run_batch_parallel(seeds.len(), threads, |si, pool| {
        let seed = seeds[si];
        let sim = setup_world(seed, mode, None, pool).expect("setup_world");
        let mut r = SimRunner::new(sim, g.clone());
        r.run_ticks(ticks);
        let sc = compute_score(&r.metrics, ticks, score_mode);
        results.lock().unwrap().push((si, SeedEvalResult { seed, metrics: r.metrics, score: sc }));
    });
    let mut rows = results.into_inner().unwrap();
    rows.sort_by_key(|(i, _)| *i);
    let srs = rows.into_iter().map(|(_, s)| s).collect();
    Ok(CandidateEval::summarize(0, origin, weights.to_vec(), srs))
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
        let ev = eval_weights_parallel(&w, p.clone(), mode, seeds, ticks, threads, score_mode)?;
        let dt = t0.elapsed().as_secs_f64();
        let tot_ticks = seeds.len() as u64 * ticks;
        println!(
            "[eval] world={} score={} ticks={} elapsed={:.2}s agg_tps={:.1} meanFit={:.1} minFit={:.1} meanCum={:.0} maxRcl={} maxCap={} meanCap={:.0} ext={} res={} remE={:.0} errs={} weights={}",
            mode.as_str(), score_mode.as_str(), ticks, dt, tot_ticks as f64 / dt.max(1e-6),
            ev.mean_fitness, ev.min_seed_fitness, ev.mean_cum_progress, ev.max_rcl, ev.max_energy_cap,
            ev.mean_energy_cap, ev.total_ext_built, ev.total_reserve_actions, ev.total_remote_energy, ev.total_errors, p
        );
        for sr in &ev.seeds {
            let m = &sr.metrics;
            let reloc = m.spawn_pos != m.default_spawn_pos;
            println!(
                "  seed={:<2} rcl={} cum={:<7} fit={:<9.1} r2={:?} r3={:?} r4={:?} cap={:<4} ext={}/{} cont={} rd={} sp={} reloc={} alive={} spawned={} 0M={} pull={} renew={} drop={} res={} remE={:.0} err={}",
                sr.seed, m.rcl, m.cum_progress, sr.score.fitness, m.rcl2_tick, m.rcl3_tick, m.rcl4_tick,
                m.energy_cap, m.ext_built, m.ext_placed, m.cont_built, m.roads_built,
                format!("{},{}", m.spawn_pos.0, m.spawn_pos.1), reloc, m.alive_creeps, m.total_spawned,
                m.zero_move_spawned, m.pull_actions, m.renew_actions, m.drop_actions,
                m.reserve_actions, m.remote_harvested_energy, m.errors
            );
        }
    }
    Ok(())
}

fn eval_slice_then_full(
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
    let mothers_m: Mutex<Vec<(usize, SimRunner)>> = Mutex::new(Vec::with_capacity(ns));
    let rg = GenomeV4::decode(ref_weights).expect("ref genome");
    run_batch_parallel(ns, cfg.threads, |si, pool| {
        let sim = setup_world(cfg.seeds[si], cfg.mode, None, pool).expect("setup mother");
        let mut r = SimRunner::new(sim, rg.clone());
        r.run_ticks(slice_t);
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
        child.run_ticks(tail_r2);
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
        r.run_ticks(r3);
        *full_slots[job].lock().unwrap() = Some(r);
    });
    let mut full_r: Vec<Option<SimRunner>> = full_slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let fin_items: Vec<(String, Vec<f64>)> = fin_ids.iter().map(|&ci| items[ci].clone()).collect();
    let fidx: Vec<usize> = (0..fin_items.len()).collect();
    let finals = summarize_runners(&fin_items, &mut full_r, &cfg.seeds, &fidx, r3, cfg.score_mode);
    let total_ticks = ns as u64 * slice_t + (n * ns) as u64 * tail_r2 + (fin_ids.len() * ns) as u64 * r3;
    (finals, total_ticks)
}

fn eval_funnel_in_memory(items: &[(String, Vec<f64>)], cfg: &EvolveConfig, keep1: usize, keep2: usize) -> (Vec<CandidateEval>, u64) {
    let [r1, r2, r3] = cfg.rungs;
    let n = items.len();
    let ns = cfg.seeds.len();
    let slots: Vec<Mutex<Option<SimRunner>>> = (0..n * ns).map(|_| Mutex::new(None)).collect();

    // Stage 1: 0 -> r1
    run_batch_parallel(n * ns, cfg.threads, |job, pool| {
        let (ci, si) = (job / ns, job % ns);
        let g = GenomeV4::decode(&items[ci].1).expect("decode");
        let sim = setup_world(cfg.seeds[si], cfg.mode, None, pool).expect("setup_world");
        let mut r = SimRunner::new(sim, g);
        r.run_ticks(r1);
        *slots[job].lock().unwrap() = Some(r);
    });
    let mut runners: Vec<Option<SimRunner>> = slots.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let all_idx: Vec<usize> = (0..n).collect();
    let s1 = summarize_runners(items, &mut runners, &cfg.seeds, &all_idx, r1, cfg.score_mode);
    let surv1: Vec<usize> = select_ecological_elites(&s1, keep1.min(n))
        .into_iter()
        .map(|p| s1[p.index].id)
        .collect();
    let mut total_ticks = (n * ns) as u64 * r1;

    // Stage 2: resume in memory r1 -> r2 (zero replay!)
    if r2 > r1 {
        let d2 = r2 - r1;
        let mut s2_slots: Vec<Mutex<Option<SimRunner>>> = Vec::with_capacity(surv1.len() * ns);
        for &ci in &surv1 {
            for si in 0..ns {
                s2_slots.push(Mutex::new(runners[ci * ns + si].take()));
            }
        }
        run_batch_parallel(s2_slots.len(), cfg.threads, |job, _| {
            let mut opt = s2_slots[job].lock().unwrap();
            if let Some(r) = opt.as_mut() { r.run_ticks(d2); }
        });
        for (k, &ci) in surv1.iter().enumerate() {
            for si in 0..ns { runners[ci * ns + si] = s2_slots[k * ns + si].lock().unwrap().take(); }
        }
        total_ticks += (surv1.len() * ns) as u64 * d2;
    }
    let s2 = summarize_runners(items, &mut runners, &cfg.seeds, &surv1, r2, cfg.score_mode);
    let surv2: Vec<usize> = select_ecological_elites(&s2, keep2.min(surv1.len()))
        .into_iter()
        .map(|p| s2[p.index].id)
        .collect();

    // Stage 3: resume in memory r2 -> r3 (zero replay!)
    if r3 > r2 {
        let d3 = r3 - r2;
        let mut s3_slots: Vec<Mutex<Option<SimRunner>>> = Vec::with_capacity(surv2.len() * ns);
        for &ci in &surv2 {
            for si in 0..ns {
                s3_slots.push(Mutex::new(runners[ci * ns + si].take()));
            }
        }
        run_batch_parallel(s3_slots.len(), cfg.threads, |job, _| {
            let mut opt = s3_slots[job].lock().unwrap();
            if let Some(r) = opt.as_mut() { r.run_ticks(d3); }
        });
        for (k, &ci) in surv2.iter().enumerate() {
            for si in 0..ns { runners[ci * ns + si] = s3_slots[k * ns + si].lock().unwrap().take(); }
        }
        total_ticks += (surv2.len() * ns) as u64 * d3;
    }
    let finals = summarize_runners(items, &mut runners, &cfg.seeds, &surv2, r3, cfg.score_mode);
    (finals, total_ticks)
}

pub fn run_evolve(cfg: EvolveConfig) -> Result<(), String> {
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
        for (tag, w) in load_warm_start_entries(p)? {
            if warm.iter().all(|(_, ew)| ew != &w) { warm.push((tag, w)); }
        }
    }
    if warm.len() > cfg.pop { warm.truncate(cfg.pop); }
    if warm.is_empty() { return Err("at least one warm-start JSON required".into()); }
    let mut rng = Rng::new(cfg.rng_seed);
    let mut cma = SepCmaEs::new(&warm[0].1, cfg.sigma);
    let mut elite_weights: Vec<Vec<f64>> = warm.iter().map(|(_, w)| w.clone()).collect();
    let keep1 = (cfg.elites * 2).max((cfg.pop as f64 * 0.45).ceil() as usize).min(cfg.pop);
    let keep2 = (cfg.elites + 2).max((cfg.elites as f64 * 1.6).ceil() as usize).min(keep1);

    let mut history_json = Vec::new();
    let mut champion: Option<CandidateEval> = None;
    let mut last_elites: Vec<CandidateEval> = Vec::new();
    let mut grand_ticks = 0u64;
    let mut grand_errors = 0u64;
    let t_all = Instant::now();

    for gen in 1..=cfg.gens {
        let t_gen = Instant::now();
        let mut items: Vec<(String, Vec<f64>)> = Vec::with_capacity(cfg.pop);
        if gen == 1 {
            for (p, w) in &warm { items.push((format!("warm:{p}"), w.clone())); }
        } else {
            for (k, w) in elite_weights.iter().enumerate() {
                if items.len() < cfg.pop { items.push((format!("elite#{k}"), w.clone())); }
            }
        }
        let need = cfg.pop.saturating_sub(items.len());
        items.extend(generate_offspring(&cma, &elite_weights, need, &mut rng));

        let (finals, gen_ticks) = match cfg.slice_ticks {
            Some(st) => eval_slice_then_full(&items, &elite_weights[0], &cfg, st, keep2),
            None => eval_funnel_in_memory(&items, &cfg, keep1, keep2),
        };
        let picks = select_ecological_elites(&finals, cfg.elites);
        let mut bucket_counts: BTreeMap<&str, usize> = BTreeMap::new();
        let mut new_elites = Vec::with_capacity(picks.len());
        for p in &picks {
            *bucket_counts.entry(p.bucket).or_insert(0) += 1;
            new_elites.push(finals[p.index].clone());
        }
        let mut cma_order: Vec<&[f64]> = new_elites.iter().map(|e| e.weights.as_slice()).collect();
        cma_order.sort_by(|a, b| {
            let fa = new_elites.iter().find(|e| e.weights.as_slice() == *a).map_or(0.0, |e| e.mean_fitness);
            let fb = new_elites.iter().find(|e| e.weights.as_slice() == *b).map_or(0.0, |e| e.mean_fitness);
            fb.total_cmp(&fa)
        });
        cma.update(&cma_order);
        elite_weights = new_elites.iter().map(|e| e.weights.clone()).collect();

        let best = finals.iter().max_by(|a, b| a.mean_fitness.total_cmp(&b.mean_fitness)).expect("non-empty finals").clone();
        if champion.as_ref().is_none_or(|c| best.mean_fitness > c.mean_fitness) { champion = Some(best.clone()); }
        let gen_errs: u64 = finals.iter().map(|c| c.total_errors).sum();
        grand_ticks += gen_ticks;
        grand_errors += gen_errs;
        let dt = t_gen.elapsed().as_secs_f64();
        println!(
            "[gen {gen}/{}] elapsed={dt:.2}s agg_tps={:.1} best_fit={:.1} best_rcl={} best_cum={:.0} max_cap={} res={} remE={:.0} errs={gen_errs} sigma={:.4} mean_std={:.4} buckets=[top={},infra={},remote={},floor={}]",
            cfg.gens, gen_ticks as f64 / dt.max(1e-6), best.mean_fitness, best.max_rcl, best.mean_cum_progress,
            best.max_energy_cap, best.total_reserve_actions, best.total_remote_energy, cma.sigma, cma.mean_std(),
            bucket_counts.get("top").copied().unwrap_or(0) + bucket_counts.get("top_fill").copied().unwrap_or(0),
            bucket_counts.get("infra").copied().unwrap_or(0),
            bucket_counts.get("remote").copied().unwrap_or(0),
            bucket_counts.get("floor").copied().unwrap_or(0)
        );
        history_json.push(Json::Obj(vec![
            ("gen".into(), Json::Num(gen as f64)),
            ("elapsedSec".into(), jnum(dt)),
            ("totalTicks".into(), Json::Num(gen_ticks as f64)),
            ("aggTps".into(), jnum(gen_ticks as f64 / dt.max(1e-6))),
            ("sigma".into(), jnum(cma.sigma)),
            ("best".into(), cand_to_json(&best, false)),
        ]));
        last_elites = new_elites;
        if let Some(ref cp) = cfg.checkpoint_path {
            let ckpt = Json::Obj(vec![
                ("gen".into(), Json::Num(gen as f64)),
                ("sigma".into(), jnum(cma.sigma)),
                ("champion".into(), cand_to_json(champion.as_ref().unwrap(), true)),
                ("elites".into(), Json::Arr(last_elites.iter().map(|e| cand_to_json(e, true)).collect())),
            ]);
            write_json(cp, &ckpt)?;
        }
    }

    let total_dt = t_all.elapsed().as_secs_f64();
    println!(
        "[evolve-done] gens={} total_ticks={} total_elapsed={:.2}s agg_tps={:.1} total_errors={} champ_fit={:.1} champ_rcl={} champ_cum={:.0}",
        cfg.gens, grand_ticks, total_dt, grand_ticks as f64 / total_dt.max(1e-6), grand_errors,
        champion.as_ref().map_or(0.0, |c| c.mean_fitness),
        champion.as_ref().map_or(0, |c| c.max_rcl),
        champion.as_ref().map_or(0.0, |c| c.mean_cum_progress)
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
            ("champion".into(), cand_to_json(champion.as_ref().unwrap(), true)),
            ("elites".into(), Json::Arr(last_elites.iter().map(|e| cand_to_json(e, true)).collect())),
            ("history".into(), Json::Arr(history_json)),
        ]);
        write_json(op, &report)?;
    }
    Ok(())
}
