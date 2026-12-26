//! Continuous body assembly, 9-organ block crossover, and pure symmetric Gaussian mutation.

use crate::genome::{sigmoid, ORGAN_BLOCKS, TOTAL_WEIGHTS, V4_SPAWN_OUT};
use std::f64::consts::TAU;

pub const PART_COST_WORK: i64 = 100;
pub const PART_COST_CARRY: i64 = 50;
pub const PART_COST_MOVE: i64 = 50;
pub const PART_COST_CLAIM: i64 = 600;

#[derive(Clone, Debug)]
pub struct Rng {
    state: u32,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: (seed ^ (seed >> 32)) as u32 }
    }

    #[inline]
    pub fn next_u01(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = self.state;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        ((t ^ (t >> 14)) as f64) / 4_294_967_296.0
    }

    #[inline]
    pub fn gauss(&mut self) -> f64 {
        let u1 = self.next_u01().max(1e-12);
        let u2 = self.next_u01();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

    #[inline]
    pub fn usize_range(&mut self, n: usize) -> usize {
        if n <= 1 { 0 } else { (self.next_u01() * n as f64) as usize % n }
    }
}

#[inline]
fn clamp_w(v: f64) -> f64 {
    if v.is_finite() { v.clamp(-6.0, 6.0) } else { 0.0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnAction {
    Idle,
    Wait,
    Spawn,
}

#[derive(Clone, Debug)]
pub struct BodyDecision {
    pub action: SpawnAction,
    pub work: usize,
    pub carry: usize,
    pub claim: usize,
    pub move_p: usize,
    pub spawn_drive: f64,
}

impl BodyDecision {
    pub fn body_strs(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(self.work + self.carry + self.claim + self.move_p);
        for _ in 0..self.work { out.push("work"); }
        for _ in 0..self.carry { out.push("carry"); }
        for _ in 0..self.claim { out.push("claim"); }
        for _ in 0..self.move_p { out.push("move"); }
        out
    }

    pub fn recipe(&self) -> String {
        format_body_recipe(self.work, self.carry, self.claim, self.move_p)
    }
}

pub fn format_body_recipe(w: usize, c: usize, k: usize, m: usize) -> String {
    let mut s = String::new();
    if w > 0 { s.push_str(&format!("{w}W")); }
    if c > 0 { s.push_str(&format!("{c}C")); }
    if k > 0 { s.push_str(&format!("{k}K")); }
    if m > 0 { s.push_str(&format!("{m}M")); }
    if s.is_empty() { "EMPTY".into() } else { s }
}

/// Zero-crutch continuous body decoder using unified D'Hondt proportional allocation.
pub fn compose_continuous_body(
    out: &[f64; V4_SPAWN_OUT],
    energy_avail: i64,
    energy_cap: i64,
    can_spawn_claim: bool,
    wait_ticks: i64,
    patience_ticks: i64,
) -> BodyDecision {
    let avail = energy_avail.max(0);
    let cap = energy_cap.max(100);
    let spawn_drive = out[0];
    let mk = |action, w, c, k, m| BodyDecision { action, work: w, carry: c, claim: k, move_p: m, spawn_drive };
    if spawn_drive < 0.0 { return mk(SpawnAction::Idle, 0, 0, 0, 0); }

    let w_work = (out[1] + 0.35).max(0.0);
    let w_carry = (out[2] + 0.35).max(0.0);
    let w_move = (out[3] + 0.35).max(0.0);
    let w_claim = if can_spawn_claim && cap >= PART_COST_CLAIM { (out[4] - 0.15).max(0.0) } else { 0.0 };
    let budget_ratio = 0.15 + 0.85 * sigmoid(out[5]);
    let target_budget = ((cap as f64) * budget_ratio).round().max(150.0) as i64;
    if avail < target_budget && wait_ticks < patience_ticks {
        return mk(SpawnAction::Wait, 0, 0, 0, 0);
    }
    let budget = avail.min(target_budget);
    let wsum = w_work + w_carry + w_move + w_claim;
    if wsum <= 0.0 { return mk(SpawnAction::Idle, 0, 0, 0, 0); }

    let (mut work, mut carry, mut claim, mut move_p) = (0usize, 0usize, 0usize, 0usize);
    let mut spent = 0i64;
    let mut total = 0usize;
    while total < 50 {
        let rem = budget - spent;
        let mut best: Option<(usize, f64)> = None;
        let entries = [
            (0, w_work, PART_COST_WORK, work),
            (1, w_carry, PART_COST_CARRY, carry),
            (2, w_move, PART_COST_MOVE, move_p),
            (3, w_claim, PART_COST_CLAIM, claim),
        ];
        for (idx, w, cost, cnt) in entries {
            if w <= 0.0 || cost > rem { continue; }
            let ratio = (cnt as f64 + 0.5) / (w / wsum);
            if best.is_none_or(|(_, br)| ratio < br) { best = Some((idx, ratio)); }
        }
        match best {
            Some((0, _)) => { work += 1; spent += PART_COST_WORK; }
            Some((1, _)) => { carry += 1; spent += PART_COST_CARRY; }
            Some((2, _)) => { move_p += 1; spent += PART_COST_MOVE; }
            Some((3, _)) => { claim += 1; spent += PART_COST_CLAIM; }
            _ => break,
        }
        total += 1;
    }
    if total == 0 {
        mk(SpawnAction::Wait, 0, 0, 0, 0)
    } else {
        mk(SpawnAction::Spawn, work, carry, claim, move_p)
    }
}

/// 9-block whole-organ crossover keeping co-adapted organs intact across parents.
pub fn crossover_organs(a: &[f64], b: &[f64], rng: &mut Rng) -> Vec<f64> {
    let mut child = vec![0.0; TOTAL_WEIGHTS];
    for &(start, len) in &ORGAN_BLOCKS {
        let src = if rng.next_u01() < 0.5 { a } else { b };
        child[start..start + len].copy_from_slice(&src[start..start + len]);
    }
    child
}

/// Surgical 1- (70%) or 2-organ (30%) cross-lineage graft: keeps 7-8 `host` organ blocks
/// bit-identical while replacing 1-2 differing organ blocks with `donor` weights.
pub fn graft_organs(host: &[f64], donor: &[f64], rng: &mut Rng) -> Vec<f64> {
    debug_assert!(host.len() >= TOTAL_WEIGHTS && donor.len() >= TOTAL_WEIGHTS);
    let mut child = host.to_vec();
    let n = ORGAN_BLOCKS.len();
    let k = if rng.next_u01() < 0.70 { 1 } else { 2 };
    let mut chosen = [usize::MAX; 2];
    let mut picked = 0usize;
    for step in 0..k {
        let start_idx = if step == 0 {
            rng.usize_range(n)
        } else {
            let j = rng.usize_range(n - 1);
            if j >= chosen[0] { j + 1 } else { j }
        };
        for off in 0..n {
            let bi = (start_idx + off) % n;
            if picked > 0 && chosen[0] == bi { continue; }
            let (s, l) = ORGAN_BLOCKS[bi];
            if (s..s + l).any(|i| host[i].to_bits() != donor[i].to_bits()) {
                child[s..s + l].copy_from_slice(&donor[s..s + l]);
                chosen[picked] = bi;
                picked += 1;
                break;
            }
        }
        if picked <= step { break; }
    }
    child
}

/// Pure symmetric per-weight Gaussian mutation clamped to `[-6.0, 6.0]`.
pub fn mutate_gaussian(w: &[f64], rng: &mut Rng, rate: f64, sigma: f64) -> Vec<f64> {
    let mut out = w.to_vec();
    for slot in &mut out {
        if rng.next_u01() < rate {
            *slot = clamp_w(*slot + rng.gauss() * sigma);
        }
    }
    out
}
