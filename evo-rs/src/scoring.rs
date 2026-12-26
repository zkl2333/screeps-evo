//! Dual-mode result scoring (`v5` de-biased for RCL 4/5 vs `v4` historical parity),
//! 4-bucket ecological niche elite preservation, and blind-seed training firewall.

use crate::runtime::EvalRunMetrics;
use std::collections::BTreeSet;

pub const BLIND_SEEDS: [u64; 2] = [11, 19];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreMode {
    V5,
    V4,
}

impl ScoreMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ScoreMode::V5 => "v5",
            ScoreMode::V4 => "v4",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "v5" => Ok(ScoreMode::V5),
            "v4" => Ok(ScoreMode::V4),
            other => Err(format!("invalid score mode '{other}' (expected v5 or v4)")),
        }
    }
}

/// Hard firewall blocking frozen blind seeds (11, 19) from entering training loops.
pub fn check_training_seeds(seeds: &[u64]) -> Result<(), String> {
    for &s in seeds {
        if BLIND_SEEDS.contains(&s) {
            return Err(format!(
                "blind seed {s} is forbidden in training; use `eval --allow-blind-seed` for read-only evaluation"
            ));
        }
    }
    Ok(())
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct ScoreBreakdown {
    pub cum_progress: u64,
    pub rcl2_bonus: f64,
    pub rcl3_bonus: f64,
    pub rcl4_bonus: f64,
    pub rcl5_bonus: f64,
    pub score: f64,
    pub fitness: f64,
}

pub fn compute_score(m: &EvalRunMetrics, max_ticks: u64, mode: ScoreMode) -> ScoreBreakdown {
    let bonus = |tick: Option<u64>, mult: f64| match tick {
        Some(t) if t <= max_ticks => (max_ticks - t) as f64 * mult,
        _ => 0.0,
    };
    let (m2, m3, m4) = match mode {
        ScoreMode::V4 => (0.05, 12.0, 35.0),
        ScoreMode::V5 => (0.02, 0.5, 6.0),
    };
    let rcl2_bonus = bonus(m.rcl2_tick, m2);
    let rcl3_bonus = bonus(m.rcl3_tick, m3);
    let rcl4_bonus = bonus(m.rcl4_tick, m4);
    let rcl5_bonus = match mode {
        ScoreMode::V4 => bonus(m.rcl5_tick, 100.0),
        ScoreMode::V5 => match m.rcl5_tick {
            Some(t5) if t5 <= max_ticks => 600_000.0 + (max_ticks - t5) as f64 * 250.0,
            _ => 0.0,
        },
    };
    let cum = m.cum_progress;
    let above_rcl4 = if mode == ScoreMode::V5 { cum.saturating_sub(180_200) as f64 * 5.0 } else { 0.0 };
    let score = cum as f64 + above_rcl4 + rcl2_bonus + rcl3_bonus + rcl4_bonus + rcl5_bonus;
    let fitness = if cum > 0 {
        score
    } else {
        (m.harvested_energy * 0.0005 + m.delivered_spawn_energy * 0.002).min(0.99)
    };
    ScoreBreakdown { cum_progress: cum, rcl2_bonus, rcl3_bonus, rcl4_bonus, rcl5_bonus, score, fitness }
}

#[derive(Clone, Debug)]
pub struct SeedEvalResult {
    pub seed: u64,
    pub metrics: EvalRunMetrics,
    pub score: ScoreBreakdown,
}

#[derive(Clone, Debug)]
pub struct CandidateEval {
    pub id: usize,
    pub origin: String,
    pub weights: Vec<f64>,
    pub seeds: Vec<SeedEvalResult>,
    pub mean_fitness: f64,
    pub min_seed_fitness: f64,
    pub mean_cum_progress: f64,
    pub max_seed_cum: u64,
    pub second_seed_cum: u64,
    pub rcl4_count: usize,
    pub rcl5_count: usize,
    pub min_rcl4_tick: Option<u64>,
    pub second_rcl4_tick: Option<u64>,
    pub min_rcl5_tick: Option<u64>,
    pub second_rcl5_tick: Option<u64>,
    pub max_rcl: u32,
    pub max_energy_cap: i64,
    pub mean_energy_cap: f64,
    pub total_ext_built: usize,
    pub total_cont_built: usize,
    pub total_storage_built: usize,
    pub total_reserve_actions: u64,
    pub total_remote_energy: f64,
    pub total_errors: u64,
}

impl CandidateEval {
    pub fn summarize(id: usize, origin: String, weights: Vec<f64>, seeds: Vec<SeedEvalResult>) -> Self {
        let n = seeds.len().max(1) as f64;
        let mut sum_fit = 0.0;
        let mut min_fit = f64::INFINITY;
        let mut sum_cum = 0.0;
        let mut max_seed_cum = 0u64;
        let mut cums_desc: Vec<u64> = Vec::with_capacity(seeds.len());
        let mut rcl4_ticks: Vec<u64> = Vec::new();
        let mut rcl5_ticks: Vec<u64> = Vec::new();
        let mut rcl4_count = 0usize;
        let mut max_rcl = 0u32;
        let mut max_cap = 0i64;
        let mut sum_cap = 0.0;
        let mut tot_ext = 0usize;
        let mut tot_cont = 0usize;
        let mut tot_stor = 0usize;
        let mut tot_res = 0u64;
        let mut tot_rem = 0.0;
        let mut tot_err = 0u64;
        for sr in &seeds {
            sum_fit += sr.score.fitness;
            if sr.score.fitness < min_fit { min_fit = sr.score.fitness; }
            sum_cum += sr.metrics.cum_progress as f64;
            max_seed_cum = max_seed_cum.max(sr.metrics.cum_progress);
            cums_desc.push(sr.metrics.cum_progress);
            if let Some(t4) = sr.metrics.rcl4_tick {
                rcl4_ticks.push(t4);
            }
            if sr.metrics.rcl >= 4 || sr.metrics.rcl4_tick.is_some() {
                rcl4_count += 1;
            }
            if let Some(t5) = sr.metrics.rcl5_tick {
                rcl5_ticks.push(t5);
            }
            max_rcl = max_rcl.max(sr.metrics.rcl);
            max_cap = max_cap.max(sr.metrics.energy_cap);
            sum_cap += sr.metrics.energy_cap as f64;
            tot_ext += sr.metrics.ext_built;
            tot_cont += sr.metrics.cont_built;
            tot_stor += sr.metrics.storage_built;
            tot_res += sr.metrics.reserve_actions;
            tot_rem += sr.metrics.remote_harvested_energy;
            tot_err += sr.metrics.errors;
        }
        if !min_fit.is_finite() { min_fit = 0.0; }
        cums_desc.sort_unstable_by(|a, b| b.cmp(a));
        let second_seed_cum = cums_desc.get(1).copied().unwrap_or(max_seed_cum);
        rcl4_ticks.sort_unstable();
        let min_rcl4_tick = rcl4_ticks.first().copied();
        let second_rcl4_tick = rcl4_ticks.get(1).copied();
        rcl5_ticks.sort_unstable();
        let rcl5_count = rcl5_ticks.len();
        let min_rcl5_tick = rcl5_ticks.first().copied();
        let second_rcl5_tick = rcl5_ticks.get(1).copied();
        let is_alive = |s: &SeedEvalResult| s.metrics.rcl >= 1 || s.metrics.cum_progress > 0;
        let alive_count = seeds.iter().filter(|s| is_alive(s)).count();
        let survival_factor = if seeds.len() >= 2 && alive_count < seeds.len() {
            (alive_count as f64) / (seeds.len() as f64)
        } else {
            1.0
        };
        Self {
            id, origin, weights, seeds,
            mean_fitness: (sum_fit / n) * survival_factor,
            min_seed_fitness: min_fit,
            mean_cum_progress: sum_cum / n,
            max_seed_cum,
            second_seed_cum,
            rcl4_count,
            rcl5_count,
            min_rcl4_tick,
            second_rcl4_tick,
            min_rcl5_tick,
            second_rcl5_tick,
            max_rcl,
            max_energy_cap: max_cap,
            mean_energy_cap: sum_cap / n,
            total_ext_built: tot_ext,
            total_cont_built: tot_cont,
            total_storage_built: tot_stor,
            total_reserve_actions: tot_res,
            total_remote_energy: tot_rem,
            total_errors: tot_err,
        }
    }

    pub fn phenotype_key(&self) -> Vec<(u64, u64, u64, u32, u64)> {
        self.seeds.iter().map(|s| (
            s.seed,
            s.metrics.state_hash,
            s.metrics.cum_progress,
            s.metrics.rcl,
            s.score.fitness.to_bits(),
        )).collect()
    }
}

#[derive(Clone, Debug)]
pub struct EcoElitePick {
    pub index: usize,
    pub bucket: &'static str,
}

/// 5-bucket ecological niche elite preservation with phenotype clone deduplication:
/// - overall mean fitness leaderboard (`top`)
/// - ~22% high-capacity infra (`infra`)
/// - ~17% remote reserve/mining (`remote`)
/// - ~15% peak single-seed progress / fastest RCL 5/4 sprint (`sprint`, when `target >= 8`)
/// - ~8%  worst-seed floor (`floor`)
/// Deduplicates identical phenotypes across buckets and fills remaining slots from the leaderboard.
pub fn select_ecological_elites(cands: &[CandidateEval], elite_count: usize) -> Vec<EcoElitePick> {
    let target = elite_count.min(cands.len());
    if target == 0 { return Vec::new(); }

    let q_infra = ((target as f64 * 0.22).round() as usize).max(usize::from(target >= 4));
    let q_remote = ((target as f64 * 0.17).round() as usize).max(usize::from(target >= 6));
    let q_sprint = if target >= 10 {
        ((target as f64 * 0.15).round() as usize).max(3)
    } else if target >= 8 {
        ((target as f64 * 0.15).round() as usize).max(1)
    } else {
        0
    };
    let q_floor = ((target as f64 * 0.08).round() as usize).max(usize::from(target >= 8));
    let q_top = target.saturating_sub(q_infra + q_remote + q_sprint + q_floor).max(1);

    let mut order_fit: Vec<usize> = (0..cands.len()).collect();
    order_fit.sort_by(|&a, &b| cands[b].mean_fitness.total_cmp(&cands[a].mean_fitness).then(a.cmp(&b)));
    let best_fit = order_fit.first().map_or(0.0, |&i| cands[i].mean_fitness);
    let healthy_floor = best_fit * 0.25;

    let infra_score = |c: &CandidateEval| -> i64 {
        c.max_energy_cap + (c.total_storage_built as i64) * 500 + (c.total_cont_built as i64) * 40
    };
    let mut order_infra: Vec<usize> = (0..cands.len())
        .filter(|&i| {
            cands[i].max_rcl >= 2
                && (cands[i].max_energy_cap > 300
                    || cands[i].total_ext_built > 0
                    || cands[i].total_cont_built > 0
                    || cands[i].total_storage_built > 0)
        })
        .collect();
    order_infra.sort_by(|&a, &b| {
        infra_score(&cands[b]).cmp(&infra_score(&cands[a]))
            .then(cands[b].mean_energy_cap.total_cmp(&cands[a].mean_energy_cap))
            .then(cands[b].total_ext_built.cmp(&cands[a].total_ext_built))
            .then(cands[b].mean_fitness.total_cmp(&cands[a].mean_fitness))
            .then(a.cmp(&b))
    });

    let remote_econ = |c: &CandidateEval| -> f64 {
        let eff_rem: f64 = c.seeds.iter().map(|sr| {
            if c.mean_cum_progress > 0.0 || sr.metrics.delivered_spawn_energy > 0.0 {
                let cap = (sr.metrics.cum_progress as f64) * 2.5 + sr.metrics.delivered_spawn_energy * 2.0;
                sr.metrics.remote_harvested_energy.min(cap)
            } else {
                sr.metrics.remote_harvested_energy
            }
        }).sum();
        eff_rem + (c.total_reserve_actions.min(4_000) as f64) * 15.0
    };
    let mut order_remote: Vec<usize> = (0..cands.len())
        .filter(|&i| {
            cands[i].max_rcl >= 2
                && cands[i].mean_fitness >= healthy_floor
                && (cands[i].total_reserve_actions > 0 || cands[i].total_remote_energy > 0.0)
        })
        .collect();
    if order_remote.is_empty() {
        order_remote = (0..cands.len())
            .filter(|&i| cands[i].max_rcl >= 2 && (cands[i].total_reserve_actions > 0 || cands[i].total_remote_energy > 0.0))
            .collect();
    }
    if order_remote.is_empty() {
        order_remote = (0..cands.len())
            .filter(|&i| cands[i].total_reserve_actions > 0 || cands[i].total_remote_energy > 0.0)
            .collect();
    }
    order_remote.sort_by(|&a, &b| {
        remote_econ(&cands[b]).total_cmp(&remote_econ(&cands[a]))
            .then(cands[b].mean_fitness.total_cmp(&cands[a].mean_fitness))
            .then(a.cmp(&b))
    });

    let mut order_remote_claim: Vec<usize> = (0..cands.len())
        .filter(|&i| cands[i].max_rcl >= 2 && cands[i].mean_fitness >= healthy_floor && cands[i].total_reserve_actions > 0)
        .collect();
    if order_remote_claim.is_empty() {
        order_remote_claim = (0..cands.len())
            .filter(|&i| cands[i].max_rcl >= 2 && cands[i].total_reserve_actions > 0)
            .collect();
    }
    order_remote_claim.sort_by(|&a, &b| {
        remote_econ(&cands[b]).total_cmp(&remote_econ(&cands[a]))
            .then(cands[b].mean_fitness.total_cmp(&cands[a].mean_fitness))
            .then(a.cmp(&b))
    });

    let mut sprint_pool: Vec<usize> = (0..cands.len()).filter(|&i| cands[i].max_rcl >= 3).collect();
    if sprint_pool.is_empty() {
        sprint_pool = (0..cands.len()).filter(|&i| cands[i].max_seed_cum > 0).collect();
    }
    let cmp_opt_tick = |a: Option<u64>, b: Option<u64>| match (a, b) {
        (Some(ta), Some(tb)) => ta.cmp(&tb),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    };
    let mut order_sprint_peak = sprint_pool.clone();
    order_sprint_peak.sort_by(|&a, &b| {
        cands[b].rcl5_count.cmp(&cands[a].rcl5_count)
            .then(cmp_opt_tick(cands[a].min_rcl5_tick, cands[b].min_rcl5_tick))
            .then(cands[b].max_seed_cum.cmp(&cands[a].max_seed_cum))
            .then(cmp_opt_tick(cands[a].min_rcl4_tick, cands[b].min_rcl4_tick))
            .then(cands[b].mean_fitness.total_cmp(&cands[a].mean_fitness))
            .then(a.cmp(&b))
    });
    let mut order_sprint_multi = sprint_pool;
    order_sprint_multi.sort_by(|&a, &b| {
        let (ca, cb) = (&cands[a], &cands[b]);
        let (multi_a, multi_b) = (ca.rcl5_count >= 2, cb.rcl5_count >= 2);
        multi_b.cmp(&multi_a)
            .then_with(|| {
                if multi_a && multi_b {
                    cb.rcl5_count.cmp(&ca.rcl5_count)
                        .then(cmp_opt_tick(ca.second_rcl5_tick, cb.second_rcl5_tick))
                        .then(cmp_opt_tick(ca.min_rcl5_tick, cb.min_rcl5_tick))
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then(cb.second_seed_cum.cmp(&ca.second_seed_cum))
            .then(cmp_opt_tick(ca.min_rcl4_tick, cb.min_rcl4_tick))
            .then(cb.mean_fitness.total_cmp(&ca.mean_fitness))
            .then(a.cmp(&b))
    });

    let mut order_floor: Vec<usize> = (0..cands.len()).collect();
    order_floor.sort_by(|&a, &b| {
        cands[b].min_seed_fitness.total_cmp(&cands[a].min_seed_fitness)
            .then(cands[b].mean_fitness.total_cmp(&cands[a].mean_fitness))
            .then(a.cmp(&b))
    });

    let phenos: Vec<Vec<(u64, u64, u64, u32, u64)>> = cands.iter().map(CandidateEval::phenotype_key).collect();
    let mut picked: Vec<EcoElitePick> = Vec::with_capacity(target);
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut seen_pheno: BTreeSet<Vec<(u64, u64, u64, u32, u64)>> = BTreeSet::new();
    let take_from = |order: &[usize], quota: usize, bucket: &'static str, dedup_pheno: bool,
                     picked: &mut Vec<EcoElitePick>, seen: &mut BTreeSet<usize>,
                     seen_pheno: &mut BTreeSet<Vec<(u64, u64, u64, u32, u64)>>| -> usize {
        let mut added = 0usize;
        for &idx in order {
            if added >= quota || picked.len() >= target { break; }
            if seen.contains(&idx) { continue; }
            if dedup_pheno && seen_pheno.contains(&phenos[idx]) { continue; }
            seen.insert(idx);
            seen_pheno.insert(phenos[idx].clone());
            picked.push(EcoElitePick { index: idx, bucket });
            added += 1;
        }
        added
    };
    take_from(&order_fit, q_top, "top", true, &mut picked, &mut seen, &mut seen_pheno);
    take_from(&order_infra, q_infra, "infra", true, &mut picked, &mut seen, &mut seen_pheno);
    if q_remote >= 2 && !order_remote_claim.is_empty() {
        let claimed = take_from(&order_remote_claim, 1, "remote", true, &mut picked, &mut seen, &mut seen_pheno);
        take_from(&order_remote, q_remote.saturating_sub(claimed), "remote", true, &mut picked, &mut seen, &mut seen_pheno);
    } else {
        take_from(&order_remote, q_remote, "remote", true, &mut picked, &mut seen, &mut seen_pheno);
    }
    if q_sprint >= 1 {
        let peak_quota = if target >= 10 && q_sprint >= 3 { 2 } else { 1 };
        let peak_taken = take_from(&order_sprint_peak, peak_quota, "sprint", true, &mut picked, &mut seen, &mut seen_pheno);
        if q_sprint > peak_taken {
            take_from(&order_sprint_multi, q_sprint - peak_taken, "sprint", true, &mut picked, &mut seen, &mut seen_pheno);
        }
    }
    take_from(&order_floor, q_floor, "floor", true, &mut picked, &mut seen, &mut seen_pheno);
    take_from(&order_fit, target, "top_fill", true, &mut picked, &mut seen, &mut seen_pheno);
    if picked.len() < target {
        take_from(&order_fit, target, "top_fill", false, &mut picked, &mut seen, &mut seen_pheno);
    }
    picked
}
