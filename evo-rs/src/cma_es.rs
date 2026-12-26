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
    /// 3 compression tiers (`0.055` ultra-fine, `0.11` fine, `0.18` medium) to escape plateaus.
    pub fn reanchor_anneal(&mut self, best_weights: &[f64], cycle: usize) {
        self.mean.copy_from_slice(best_weights);
        self.p_sigma.fill(0.0);
        self.p_c.fill(0.0);
        self.sigma = match cycle % 3 {
            1 => 0.055,
            2 => 0.11,
            _ => 0.18,
        };
    }
}

/// Advances the speedrun-focused `sprint_cma` with periodic stagnation annealing every 4 gens.
pub fn step_sprint_cma(
    sprint_cma: &mut SepCmaEs,
    sprint_order: &[&[f64]],
    sprint_best_weights: &[f64],
    sprint_improved: bool,
    sprint_stagnant_gens: &mut usize,
) {
    if sprint_improved {
        *sprint_stagnant_gens = 0;
        sprint_cma.update(sprint_order);
        sprint_cma.sigma = sprint_cma.sigma.clamp(0.04, 0.28);
    } else {
        *sprint_stagnant_gens += 1;
        if *sprint_stagnant_gens % 4 == 0 {
            sprint_cma.reanchor_anneal(sprint_best_weights, *sprint_stagnant_gens / 4);
        } else {
            sprint_cma.update(sprint_order);
            sprint_cma.sigma = sprint_cma.sigma.clamp(0.04, 0.28);
        }
    }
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

/// Dual-center offspring generator pairing a generalist multi-map `SepCmaEs` with a dedicated
/// speedrun `sprint_cma` and `sprint_anchors`:
/// - 30% fine hill-climb (half around `sprint_anchors` with `0.12..0.28` scale, half around `elites[0..top_n]`)
/// - 25% standard CMA exploration (half sprint `0.75`, half general `0.85 * boost`)
/// - 23% surgical 1-2 organ mutation (half fine sprint `0.05..0.22`, half general `mutate_organs`)
/// - 22% cross-lineage recombination: half surgical 1-2 organ bidirectional `graft_organs`
///   (50% zero-noise pure graft, 50% ultra-light seam noise), half 9-organ `crossover_organs`
pub fn generate_offspring_dual(
    general_cma: &SepCmaEs,
    sprint_cma: &SepCmaEs,
    elites: &[Vec<f64>],
    sprint_anchors: &[Vec<f64>],
    count: usize,
    rng: &mut Rng,
    boost: f64,
) -> Vec<(String, Vec<f64>)> {
    if elites.is_empty() || count == 0 {
        return Vec::new();
    }
    let boost = boost.max(1.0);
    let top_n = (elites.len() / 2).max(1);
    let s_anchors = if sprint_anchors.is_empty() { elites } else { sprint_anchors };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let u = rng.next_u01();
        if u < 0.30 {
            if rng.next_u01() < 0.50 {
                let anchor = &s_anchors[rng.usize_range(s_anchors.len())];
                let scale = 0.12 + rng.next_u01() * 0.16;
                out.push(("cma".into(), sprint_cma.sample_around(anchor, rng, scale)));
            } else {
                let anchor = &elites[rng.usize_range(top_n)];
                out.push(("cma".into(), general_cma.sample_around(anchor, rng, 0.28)));
            }
        } else if u < 0.55 {
            let w = if rng.next_u01() < 0.50 {
                if i % 2 == 0 {
                    sprint_cma.sample(rng, 0.75)
                } else {
                    let anchor = &s_anchors[rng.usize_range(s_anchors.len())];
                    sprint_cma.sample_around(anchor, rng, 0.75)
                }
            } else if i % 2 == 0 {
                general_cma.sample(rng, 0.85 * boost)
            } else {
                let anchor = &elites[rng.usize_range(elites.len())];
                general_cma.sample_around(anchor, rng, 0.85 * boost)
            };
            out.push(("cma".into(), w));
        } else if u < 0.78 {
            if rng.next_u01() < 0.50 {
                let anchor = &s_anchors[rng.usize_range(s_anchors.len())];
                out.push(("organ".into(), mutate_organs_fine(sprint_cma, anchor, rng)));
            } else {
                let anchor = &elites[rng.usize_range(elites.len())];
                out.push(("organ".into(), mutate_organs(general_cma, anchor, rng, boost)));
            }
        } else if rng.next_u01() < 0.50 {
            let (host, donor) = if rng.next_u01() < 0.50 {
                let h = &s_anchors[rng.usize_range(s_anchors.len())];
                let mut di = rng.usize_range(elites.len());
                if elites.len() > 1 && elites[di] == *h {
                    di = (di + 1) % elites.len();
                }
                (h.as_slice(), elites[di].as_slice())
            } else {
                let h = &elites[rng.usize_range(top_n)];
                let mut di = rng.usize_range(s_anchors.len());
                if s_anchors.len() > 1 && s_anchors[di] == *h {
                    di = (di + 1) % s_anchors.len();
                }
                (h.as_slice(), s_anchors[di].as_slice())
            };
            let grafted = graft_organs(host, donor, rng);
            let child = if rng.next_u01() < 0.50 {
                grafted
            } else {
                let mut_sig = (sprint_cma.sigma * 0.30).clamp(0.02, 0.06);
                mutate_gaussian(&grafted, rng, 0.015, mut_sig)
            };
            out.push(("xover".into(), child));
        } else if rng.next_u01() < 0.55 {
            let pa = &s_anchors[rng.usize_range(s_anchors.len())];
            let mut bi = rng.usize_range(elites.len());
            if elites.len() > 1 && elites[bi] == *pa {
                bi = (bi + 1) % elites.len();
            }
            let crossed = crossover_organs(pa, &elites[bi], rng);
            let mut_rate = 0.02 + rng.next_u01() * 0.03;
            let mut_sig = (sprint_cma.sigma * 0.30).clamp(0.02, 0.14);
            out.push(("xover".into(), mutate_gaussian(&crossed, rng, mut_rate, mut_sig)));
        } else {
            let ai = rng.usize_range(elites.len());
            let bi = if elites.len() > 1 {
                let mut j = rng.usize_range(elites.len());
                if j == ai { j = (ai + 1) % elites.len(); }
                j
            } else { ai };
            let crossed = crossover_organs(&elites[ai], &elites[bi], rng);
            let mut_rate = 0.03 + rng.next_u01() * 0.04;
            let mut_sig = (general_cma.sigma * 0.35 * boost).clamp(0.03, 0.18);
            out.push(("xover".into(), mutate_gaussian(&crossed, rng, mut_rate, mut_sig)));
        }
    }
    debug_assert!(out.iter().all(|(_, w)| w.len() == TOTAL_WEIGHTS));
    out
}
