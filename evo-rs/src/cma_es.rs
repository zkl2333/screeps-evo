//! O(N) `Sep-CMA-ES` diagonal natural gradient optimizer + mixed ecological offspring generator.

use crate::body::{crossover_organs, mutate_with_gate_wakeup, unlock_elite_organs, Rng};
use crate::genome::TOTAL_WEIGHTS;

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
}

/// Generates next-generation offspring with ~55% Sep-CMA-ES, ~30% 8-block organ crossover,
/// and ~15% discrete organ-unlock immigrants.
pub fn generate_offspring(
    cma: &SepCmaEs,
    elites: &[Vec<f64>],
    count: usize,
    rng: &mut Rng,
) -> Vec<(String, Vec<f64>)> {
    if elites.is_empty() || count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let u = rng.next_u01();
        if u < 0.55 {
            // Alternate between global mean & ecological elite anchors to prevent single-mode collapse.
            let w = if i % 3 == 0 {
                cma.sample(rng, 1.0)
            } else {
                let anchor = &elites[rng.usize_range(elites.len())];
                cma.sample_around(anchor, rng, 0.85)
            };
            out.push(("cma".into(), w));
        } else if u < 0.85 {
            let a = &elites[rng.usize_range(elites.len())];
            let b = if elites.len() > 1 {
                let mut bi = rng.usize_range(elites.len());
                if bi == 0 && a.as_ptr() == elites[0].as_ptr() { bi = 1; }
                &elites[bi]
            } else { a };
            let crossed = crossover_organs(a, b, rng);
            let mut_rate = 0.06 + rng.next_u01() * 0.08;
            let mut_sig = (cma.sigma * 0.8).clamp(0.05, 0.35);
            out.push(("xover".into(), mutate_with_gate_wakeup(&crossed, rng, mut_rate, mut_sig)));
        } else {
            let base = &elites[rng.usize_range(elites.len())];
            let unlocked = unlock_elite_organs(base, rng, None);
            out.push(("unlock".into(), mutate_with_gate_wakeup(&unlocked, rng, 0.04, 0.10)));
        }
    }
    debug_assert!(out.iter().all(|(_, w)| w.len() == TOTAL_WEIGHTS));
    out
}
