//! O(N) `Sep-CMA-ES` diagonal natural gradient optimizer + mixed ecological offspring generator.

use crate::body::{crossover_organs, graft_organs, mutate_gaussian, Rng};
use crate::genome::{ORGAN_BLOCKS, TOTAL_WEIGHTS};

const C_MIN: f64 = 0.04;
const C_MAX: f64 = 16.0;
const W_MIN: f64 = -6.0;
const W_MAX: f64 = 6.0;

#[derive(Clone, Debug)]
pub struct SepCmaEs {
    pub dim: usize,
    pub mean: Vec<f64>,
    pub sigma: f64,
    pub diag_c: Vec<f64>,
    pub p_sigma: Vec<f64>,
    pub p_c: Vec<f64>,
    pub gen: usize,
    chi_n: f64,
}

impl SepCmaEs {
    pub fn new(init_mean: &[f64], sigma: f64) -> Self {
        let dim = init_mean.len();
        let nf = dim as f64;
        let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));
        Self {
            dim,
            mean: init_mean.to_vec(),
            sigma: sigma.clamp(0.02, 1.5),
            diag_c: vec![1.0; dim],
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            gen: 0,
            chi_n,
        }
    }

    pub fn sample(&self, rng: &mut Rng, scale: f64) -> Vec<f64> {
        self.sample_around(&self.mean, rng, scale)
    }

    pub fn sample_around(&self, anchor: &[f64], rng: &mut Rng, scale: f64) -> Vec<f64> {
        let eff_sigma = self.sigma * scale;
        let mut out = vec![0.0; self.dim];
        for i in 0..self.dim {
            let std_i = self.diag_c[i].sqrt() * eff_sigma;
            out[i] = (anchor[i] + rng.gauss() * std_i).clamp(W_MIN, W_MAX);
        }
        out
    }

    pub fn update(&mut self, elites: &[&[f64]]) {
        let mu = elites.len();
        if mu == 0 { return; }
        let n = self.dim as f64;
        let raw_w: Vec<f64> = (0..mu).map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(0.0)).collect();
        let w_sum: f64 = raw_w.iter().sum::<f64>().max(1e-12);
        let weights: Vec<f64> = raw_w.into_iter().map(|v| v / w_sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>().max(1e-12);

        let c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n);
        let c_1 = 2.0 / ((n + 1.3).powi(2) + mu_eff);
        let c_mu = (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0).powi(2) + mu_eff));
        let sep_scale = ((n + 2.0) / 3.0).min(12.0);
        let c_1_s = (c_1 * sep_scale).min(0.35);
        let c_mu_s = (c_mu * sep_scale).min((1.0 - c_1_s).max(0.0));

        let old_mean = self.mean.clone();
        let mut new_mean = vec![0.0; self.dim];
        for (wi, e) in weights.iter().zip(elites.iter()) {
            for i in 0..self.dim { new_mean[i] += wi * e[i]; }
        }
        let inv_sig = 1.0 / self.sigma.max(1e-6);
        let sqrt_cs = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let mut ps_norm_sq = 0.0;
        for i in 0..self.dim {
            let step = (new_mean[i] - old_mean[i]) * inv_sig;
            let y_i = step / self.diag_c[i].sqrt().max(1e-6);
            self.p_sigma[i] = (1.0 - c_sigma) * self.p_sigma[i] + sqrt_cs * y_i;
            ps_norm_sq += self.p_sigma[i] * self.p_sigma[i];
        }
        let ps_norm = ps_norm_sq.sqrt();
        let gen_f = (self.gen + 1) as f64;
        let h_sigma = if ps_norm / (1.0 - (1.0 - c_sigma).powf(2.0 * gen_f)).sqrt().max(1e-9)
            < (1.4 + 2.0 / (n + 1.0)) * self.chi_n
        { 1.0 } else { 0.0 };

        let sqrt_cc = (c_c * (2.0 - c_c) * mu_eff).sqrt();
        let delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c);
        for i in 0..self.dim {
            let m_step = (new_mean[i] - old_mean[i]) * inv_sig;
            self.p_c[i] = (1.0 - c_c) * self.p_c[i] + h_sigma * sqrt_cc * m_step;
            let mut rank_mu = 0.0;
            for (wi, e) in weights.iter().zip(elites.iter()) {
                let d = (e[i] - old_mean[i]) * inv_sig;
                rank_mu += wi * d * d;
            }
            let c_new = (1.0 - c_1_s - c_mu_s) * self.diag_c[i]
                + c_1_s * (self.p_c[i] * self.p_c[i] + delta_h * self.diag_c[i])
                + c_mu_s * rank_mu;
            self.diag_c[i] = c_new.clamp(C_MIN, C_MAX);
        }

        let ratio = (ps_norm / self.chi_n) - 1.0;
        self.sigma = (self.sigma * ((c_sigma / d_sigma) * ratio).exp()).clamp(0.02, 1.2);
        self.mean = new_mean.into_iter().map(|v| v.clamp(W_MIN, W_MAX)).collect();
        self.gen += 1;
    }

    pub fn mean_std(&self) -> f64 {
        let sum: f64 = self.diag_c.iter().map(|c| c.sqrt()).sum();
        self.sigma * sum / self.dim.max(1) as f64
    }

    /// Re-anchors mean to `best_weights`, clears evolution paths, and cycles `sigma` across
    /// 3 caller-supplied compression tiers (`cycle % 3`: `1 -> tiers[0]`, `2 -> tiers[1]`, `0 -> tiers[2]`).
    pub fn reanchor_anneal_tiers(&mut self, best_weights: &[f64], cycle: usize, tiers: [f64; 3]) {
        self.mean.copy_from_slice(best_weights);
        self.p_sigma.fill(0.0);
        self.p_c.fill(0.0);
        self.sigma = match cycle % 3 {
            1 => tiers[0],
            2 => tiers[1],
            _ => tiers[2],
        };
    }

    /// Re-anchors mean to `best_weights`, clears evolution paths, and cycles `sigma` across
    /// the default 3 compression tiers (`0.055`, `0.11`, `0.18`).
    #[allow(dead_code)]
    pub fn reanchor_anneal(&mut self, best_weights: &[f64], cycle: usize) {
        self.reanchor_anneal_tiers(best_weights, cycle, [0.055, 0.11, 0.18]);
    }
}

/// Unified stagnation-annealed CMA progression: updates along `order` normally (clamping
/// `sigma` within `0.035..=clamp_hi`), resetting `stagnant_gens` on improvement and triggering
/// 3-tier periodic re-anchor annealing every 4 stagnant generations.
pub fn step_annealed_cma(
    cma: &mut SepCmaEs,
    order: &[&[f64]],
    best_weights: &[f64],
    improved: bool,
    stagnant_gens: &mut usize,
    tiers: [f64; 3],
    clamp_hi: f64,
) {
    if improved {
        *stagnant_gens = 0;
        cma.update(order);
        cma.sigma = cma.sigma.clamp(0.035, clamp_hi);
    } else {
        *stagnant_gens += 1;
        if *stagnant_gens % 4 == 0 {
            cma.reanchor_anneal_tiers(best_weights, *stagnant_gens / 4, tiers);
        } else {
            cma.update(order);
            cma.sigma = cma.sigma.clamp(0.035, clamp_hi);
        }
    }
}

/// Thin wrapper over `step_annealed_cma` retaining legacy `sprint_cma` defaults (`[0.055, 0.11, 0.18]`, `0.28`).
#[allow(dead_code)]
pub fn step_sprint_cma(
    sprint_cma: &mut SepCmaEs,
    sprint_order: &[&[f64]],
    sprint_best_weights: &[f64],
    sprint_improved: bool,
    sprint_stagnant_gens: &mut usize,
) {
    step_annealed_cma(
        sprint_cma,
        sprint_order,
        sprint_best_weights,
        sprint_improved,
        sprint_stagnant_gens,
        [0.055, 0.11, 0.18],
        0.28,
    );
}

fn mutate_organs_inner(cma: &SepCmaEs, base: &[f64], rng: &mut Rng, boost: f64, fine: bool) -> Vec<f64> {
    let mut out = base.to_vec();
    let n_blocks = ORGAN_BLOCKS.len();
    let k_blocks = if rng.next_u01() < if fine { 0.75 } else { 0.70 } { 1 } else { 2 };
    let b1 = rng.usize_range(n_blocks);
    let b2 = if k_blocks == 2 {
        let j = rng.usize_range(n_blocks - 1);
        if j >= b1 { j + 1 } else { j }
    } else {
        b1
    };
    let (eff_sigma, std_lo, std_hi) = if fine {
        let scale = 0.45 + rng.next_u01() * 0.75;
        ((cma.sigma * scale).clamp(0.03, 0.20), 0.015, 0.26)
    } else {
        let scale = (0.75 + rng.next_u01() * 1.25) * boost.max(0.5);
        ((cma.sigma * scale).clamp(0.12, 0.50), 0.05, 0.60)
    };
    let mut apply_block = |block_idx: usize| {
        let (start, len) = ORGAN_BLOCKS[block_idx];
        for i in start..start + len {
            let std_i = (cma.diag_c[i].sqrt() * eff_sigma).clamp(std_lo, std_hi);
            out[i] = (out[i] + rng.gauss() * std_i).clamp(W_MIN, W_MAX);
        }
    };
    apply_block(b1);
    if k_blocks == 2 { apply_block(b2); }
    out
}

/// Surgical 1- or 2-organ mutation: mutates only 1 (70%) or 2 (30%) of the 9 organ blocks
/// using diagonal CMA std, leaving the remaining 7-8 co-adapted organs bit-identical.
pub fn mutate_organs(cma: &SepCmaEs, base: &[f64], rng: &mut Rng, boost: f64) -> Vec<f64> {
    mutate_organs_inner(cma, base, rng, boost, false)
}

/// Fine surgical 1- or 2-organ mutation for speedrun anchors (`eff_sigma` bounded to `0.03..=0.20`).
pub fn mutate_organs_fine(cma: &SepCmaEs, base: &[f64], rng: &mut Rng) -> Vec<f64> {
    mutate_organs_inner(cma, base, rng, 1.0, true)
}

/// Generates next-generation offspring with 4-way complementary pure cyber-Mendel operators.
#[allow(dead_code)]
pub fn generate_offspring(
    cma: &SepCmaEs,
    elites: &[Vec<f64>],
    count: usize,
    rng: &mut Rng,
) -> Vec<(String, Vec<f64>)> {
    generate_offspring_with_boost(cma, elites, count, rng, 1.0)
}

#[allow(dead_code)]
pub fn generate_offspring_with_boost(
    cma: &SepCmaEs,
    elites: &[Vec<f64>],
    count: usize,
    rng: &mut Rng,
    boost: f64,
) -> Vec<(String, Vec<f64>)> {
    generate_offspring_dual(cma, cma, elites, &[], count, rng, boost)
}

fn pick_distinct<'a>(pool: &'a [Vec<f64>], avoid: &[f64], rng: &mut Rng) -> &'a [f64] {
    let mut idx = rng.usize_range(pool.len());
    if pool.len() > 1 && pool[idx].as_slice() == avoid {
        idx = (idx + 1) % pool.len();
    }
    pool[idx].as_slice()
}

/// Legacy dual-center entry point forwarding directly to `generate_offspring_tri`.
#[allow(dead_code)]
pub fn generate_offspring_dual(
    general_cma: &SepCmaEs,
    sprint_cma: &SepCmaEs,
    elites: &[Vec<f64>],
    sprint_anchors: &[Vec<f64>],
    count: usize,
    rng: &mut Rng,
    _boost: f64,
) -> Vec<(String, Vec<f64>)> {
    generate_offspring_tri(
        general_cma,
        sprint_cma,
        general_cma,
        elites,
        sprint_anchors,
        sprint_anchors,
        count,
        rng,
    )
}

/// Tri-center offspring generator pairing generalist (`general_cma`), single-map speedrun
/// (`sprint_cma` / `sprint_anchors`), and multi-map pioneer (`multi_cma` / `multi_anchors`):
/// - 36% fine hill-climb (12% sprint `0.10..0.26`, 12% multi `0.12..0.30`, 12% general `0.22`)
/// - 24% standard CMA gradient sampling (8% sprint `0.70`, 8% multi `0.75`, 8% general `0.80`)
/// - 20% surgical 1-2 organ mutation (40% fine sprint, 40% fine multi, 20% general)
/// - 20% cross-lineage recombination: 60% bidirectional 1-2 organ `graft_organs` (half sprint<->multi,
///   half (sprint|multi)<->general; 50% pure zero-noise, 50% 0.015 seam noise) + 40% 9-organ `crossover_organs`.
pub fn generate_offspring_tri(
    general_cma: &SepCmaEs,
    sprint_cma: &SepCmaEs,
    multi_cma: &SepCmaEs,
    elites: &[Vec<f64>],
    sprint_anchors: &[Vec<f64>],
    multi_anchors: &[Vec<f64>],
    count: usize,
    rng: &mut Rng,
) -> Vec<(String, Vec<f64>)> {
    if elites.is_empty() || count == 0 {
        return Vec::new();
    }
    let top_n = (elites.len() / 2).max(1);
    let s_anchors = if sprint_anchors.is_empty() { elites } else { sprint_anchors };
    let m_anchors = if multi_anchors.is_empty() { elites } else { multi_anchors };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let u = rng.next_u01();
        if u < 0.36 {
            let w = match rng.usize_range(3) {
                0 => {
                    let a = &s_anchors[rng.usize_range(s_anchors.len())];
                    let scale = 0.10 + rng.next_u01() * 0.16;
                    sprint_cma.sample_around(a, rng, scale)
                }
                1 => {
                    let a = &m_anchors[rng.usize_range(m_anchors.len())];
                    let scale = 0.12 + rng.next_u01() * 0.18;
                    multi_cma.sample_around(a, rng, scale)
                }
                _ => {
                    let a = &elites[rng.usize_range(top_n)];
                    general_cma.sample_around(a, rng, 0.22)
                }
            };
            out.push(("cma".into(), w));
        } else if u < 0.60 {
            let (cma, pool, scale) = match rng.usize_range(3) {
                0 => (sprint_cma, s_anchors, 0.70),
                1 => (multi_cma, m_anchors, 0.75),
                _ => (general_cma, elites, 0.80),
            };
            let w = if i % 2 == 0 {
                cma.sample(rng, scale)
            } else {
                cma.sample_around(&pool[rng.usize_range(pool.len())], rng, scale)
            };
            out.push(("cma".into(), w));
        } else if u < 0.80 {
            let r = rng.next_u01();
            let w = if r < 0.40 {
                mutate_organs_fine(sprint_cma, &s_anchors[rng.usize_range(s_anchors.len())], rng)
            } else if r < 0.80 {
                mutate_organs_fine(multi_cma, &m_anchors[rng.usize_range(m_anchors.len())], rng)
            } else {
                mutate_organs(general_cma, &elites[rng.usize_range(elites.len())], rng, 1.0)
            };
            out.push(("organ".into(), w));
        } else if rng.next_u01() < 0.60 {
            let (a, b) = if rng.next_u01() < 0.50 {
                let sa = s_anchors[rng.usize_range(s_anchors.len())].as_slice();
                let ma = m_anchors[rng.usize_range(m_anchors.len())].as_slice();
                if sa != ma { (sa, ma) } else { (sa, pick_distinct(&elites[..top_n], sa, rng)) }
            } else {
                let spec = if rng.next_u01() < 0.50 {
                    s_anchors[rng.usize_range(s_anchors.len())].as_slice()
                } else {
                    m_anchors[rng.usize_range(m_anchors.len())].as_slice()
                };
                (spec, pick_distinct(&elites[..top_n], spec, rng))
            };
            let (host, donor) = if rng.next_u01() < 0.50 { (a, b) } else { (b, a) };
            let grafted = graft_organs(host, donor, rng);
            let child = if rng.next_u01() < 0.50 {
                grafted
            } else {
                let mut_sig = (sprint_cma.sigma.min(multi_cma.sigma) * 0.30).clamp(0.02, 0.06);
                mutate_gaussian(&grafted, rng, 0.015, mut_sig)
            };
            out.push(("xover".into(), child));
        } else {
            let (pa, pb) = match rng.usize_range(3) {
                0 => {
                    let sa = s_anchors[rng.usize_range(s_anchors.len())].as_slice();
                    let ma = m_anchors[rng.usize_range(m_anchors.len())].as_slice();
                    if sa != ma { (sa, ma) } else { (sa, pick_distinct(elites, sa, rng)) }
                }
                1 => {
                    let sa = s_anchors[rng.usize_range(s_anchors.len())].as_slice();
                    (sa, pick_distinct(elites, sa, rng))
                }
                _ => {
                    let ma = m_anchors[rng.usize_range(m_anchors.len())].as_slice();
                    (ma, pick_distinct(elites, ma, rng))
                }
            };
            let crossed = crossover_organs(pa, pb, rng);
            let mut_rate = 0.02 + rng.next_u01() * 0.03;
            let mut_sig = (general_cma.sigma * 0.30).clamp(0.02, 0.14);
            out.push(("xover".into(), mutate_gaussian(&crossed, rng, mut_rate, mut_sig)));
        }
    }
    debug_assert!(out.iter().all(|(_, w)| w.len() == TOTAL_WEIGHTS));
    out
}
