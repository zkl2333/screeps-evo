#![allow(dead_code)]
//! Continuous body assembly, 7-organ block crossover, gate-wakeup mutation, and organ unlock.

use crate::genome::{
    sigmoid, GenomeV4, OFF_DROP_MLP, OFF_EXTRA_SCALARS, OFF_FIELD_EXT, OFF_FIELD_SPAWN,
    OFF_FOOT_W1, OFF_GIVE_MLP, OFF_HAND_WORK, OFF_RENEW_LINEAR, OFF_SPAWN_B2, OFF_SPAWN_W2,
    OFF_TAKE_MLP, ORGAN_BLOCKS, TOTAL_WEIGHTS, V4_FOOT_HID, V4_FOOT_IN, V4_MLP_SIZE,
    V4_RENEW_FEATS, V4_SPAWN_OUT,
};
use std::f64::consts::TAU;

pub const PART_COST_WORK: i64 = 100;
pub const PART_COST_CARRY: i64 = 50;
pub const PART_COST_MOVE: i64 = 50;
pub const PART_COST_CLAIM: i64 = 600;
pub const UNLOCK_GROUPS: [&str; 4] = ["supply", "renew", "spawnSite", "extScale"];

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
    pub cost: i64,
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

/// Exact port of `composeContinuousBody` in `evo-v4/src/genome-v4.js`.
pub fn compose_continuous_body(
    out: &[f64; V4_SPAWN_OUT],
    energy_avail: i64,
    energy_cap: i64,
    has_self_mobile_helper: bool,
    can_spawn_claim: bool,
    wait_ticks: i64,
    patience_ticks: i64,
    spawn_near_immobile: usize,
) -> BodyDecision {
    let avail = energy_avail.max(0);
    let cap = energy_cap.max(100);
    let spawn_drive = out[0];
    let mut w_work = (out[1] + 0.35).max(0.0);
    let w_carry = (out[2] + 0.35).max(0.0);
    let w_move = (out[3] + 0.35).max(0.0);
    let mut w_claim = if can_spawn_claim && cap >= 650 { (out[4] - 0.15).max(0.0) } else { 0.0 };
    let budget_ratio = 0.15 + 0.85 * sigmoid(out[5]);
    let target_budget = ((cap as f64) * budget_ratio).round().max(150.0) as i64;

    let (mut work, mut carry, mut claim, mut move_p) = (0usize, 0usize, 0usize, 0usize);
    let mut emergency = false;
    let budget: i64;
    let mk = |action, w, c, k, m, cost| BodyDecision { action, work: w, carry: c, claim: k, move_p: m, cost, spawn_drive };

    if !has_self_mobile_helper {
        emergency = true;
        w_claim = 0.0;
        budget = avail;
        if cap < 200 {
            if avail < 100 { return mk(SpawnAction::Wait, 0, 0, 0, 0, 0); }
            carry = 1; move_p = 1;
        } else {
            if avail < 200 { return mk(SpawnAction::Wait, 0, 0, 0, 0, 0); }
            work = 1; carry = 1; move_p = 1;
        }
    } else {
        if spawn_drive < 0.0 { return mk(SpawnAction::Idle, 0, 0, 0, 0, 0); }
        if avail < target_budget && wait_ticks < patience_ticks { return mk(SpawnAction::Wait, 0, 0, 0, 0, 0); }
        budget = avail.min(target_budget);
        if w_work + w_carry + w_move + w_claim <= 0.0 { return mk(SpawnAction::Idle, 0, 0, 0, 0, 0); }
    }

    let pure_carry_need_move = !emergency && w_work <= 0.0 && w_claim <= 0.0 && w_carry > 0.0;
    let spawn_jammed_need_move = !emergency && spawn_near_immobile >= 2;
    if emergency && cap >= 200 && w_work <= 0.0 { w_work = 0.35; }
    let aw_carry = if w_carry > 0.0 { w_carry } else if emergency { 0.35 } else { 0.0 };
    let aw_move = if w_move > 0.0 { w_move } else if emergency || pure_carry_need_move || spawn_jammed_need_move { 0.35 } else { 0.0 };
    let aw_claim = if !emergency { w_claim } else { 0.0 };
    let wsum = w_work + aw_carry + aw_move + aw_claim;

    if !emergency && aw_claim > 0.0 && budget >= 650 && wsum > 0.0 {
        let share_enough = (aw_claim / wsum) * (budget as f64) >= PART_COST_CLAIM as f64;
        let dominant_claim = aw_claim >= w_work && aw_claim >= aw_carry;
        if share_enough || dominant_claim { claim = 1; move_p = 1; }
    }
    if pure_carry_need_move && claim == 0 {
        if budget < 100 { return mk(SpawnAction::Wait, 0, 0, 0, 0, 0); }
        carry = 1; move_p = 1;
    } else if spawn_jammed_need_move && move_p == 0 {
        if budget < 50 { return mk(SpawnAction::Wait, 0, 0, 0, 0, 0); }
        move_p = 1;
    }

    let mut spent = work as i64 * 100 + carry as i64 * 50 + move_p as i64 * 50 + claim as i64 * 600;
    let mut total = work + carry + move_p + claim;
    while total < 50 && wsum > 0.0 {
        let rem = budget - spent;
        let mut best: Option<(usize, f64)> = None;
        let entries = [
            (0, w_work, PART_COST_WORK, work),
            (1, aw_carry, PART_COST_CARRY, carry),
            (2, aw_move, PART_COST_MOVE, move_p),
            (3, aw_claim, PART_COST_CLAIM, claim),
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
    if !emergency && move_p == 0 && work == 0 && claim == 0 {
        return mk(SpawnAction::Wait, 0, 0, 0, 0, 0);
    }
    if total == 0 { mk(SpawnAction::Wait, 0, 0, 0, 0, 0) } else { mk(SpawnAction::Spawn, work, carry, claim, move_p, spent) }
}

fn add_noise(w: &mut [f64], start: usize, len: usize, rng: &mut Rng, scale: f64) {
    for i in start..start + len {
        w[i] = clamp_w(w[i] + rng.gauss() * scale);
    }
}

pub fn apply_unlock_group(w: &mut [f64], rng: &mut Rng, group: &str) {
    let ex = OFF_EXTRA_SCALARS;
    match group {
        "supply" => {
            w[ex + 1] = clamp_w(0.2 + rng.gauss() * 0.35);
            w[ex + 3] = clamp_w(-0.1 + rng.gauss() * 0.3);
            w[ex + 4] = clamp_w(rng.gauss() * 0.35);
            if w[ex + 5] <= -5.5 { w[ex + 5] = clamp_w(-1.2 + rng.gauss() * 0.3); }
            for j in 0..V4_FOOT_HID {
                for c in 22..28 {
                    let idx = OFF_FOOT_W1 + j * V4_FOOT_IN + c;
                    w[idx] = clamp_w(w[idx] + rng.gauss() * 0.18);
                }
            }
            add_noise(w, OFF_TAKE_MLP, V4_MLP_SIZE, rng, 0.18);
            add_noise(w, OFF_GIVE_MLP, V4_MLP_SIZE, rng, 0.18);
            add_noise(w, OFF_DROP_MLP, V4_MLP_SIZE, rng, 0.18);
        }
        "renew" => {
            w[ex] = clamp_w(0.2 + rng.gauss() * 0.35);
            w[ex + 2] = clamp_w(rng.gauss() * 0.3);
            for j in 0..V4_FOOT_HID {
                for c in 19..=21 {
                    let idx = OFF_FOOT_W1 + j * V4_FOOT_IN + c;
                    w[idx] = clamp_w(w[idx] + rng.gauss() * 0.22);
                }
            }
            add_noise(w, OFF_RENEW_LINEAR, V4_RENEW_FEATS, rng, 0.22);
        }
        "spawnSite" => {
            w[ex + 6] = clamp_w(0.3 + (rng.gauss() * 0.4).abs());
            for i in 0..7 { w[OFF_FIELD_SPAWN + i] = clamp_w(rng.gauss() * 0.35); }
        }
        "extScale" => {
            for j in 0..V4_FOOT_HID {
                let i9 = OFF_FOOT_W1 + j * V4_FOOT_IN + 9;
                let i16 = OFF_FOOT_W1 + j * V4_FOOT_IN + 16;
                w[i9] = clamp_w(w[i9] + rng.gauss() * 0.35);
                w[i16] = clamp_w(w[i16] + rng.gauss() * 0.3);
            }
            add_noise(w, OFF_HAND_WORK + 4, 4, rng, 0.25);
            add_noise(w, OFF_FIELD_EXT, 7, rng, 0.35);
            w[OFF_SPAWN_B2 + 5] = clamp_w(0.8 + rng.gauss() * 0.5);
            add_noise(w, OFF_SPAWN_W2 + 5 * 16, 16, rng, 0.25);
        }
        _ => {}
    }
}

pub fn unlock_elite_organs(base: &[f64], rng: &mut Rng, group: Option<&str>) -> Vec<f64> {
    let mut w = base.to_vec();
    if let Some(g) = group {
        apply_unlock_group(&mut w, rng, g);
    } else {
        let i1 = rng.usize_range(UNLOCK_GROUPS.len());
        apply_unlock_group(&mut w, rng, UNLOCK_GROUPS[i1]);
        if rng.next_u01() < 0.3 {
            let i2 = (i1 + 1 + rng.usize_range(UNLOCK_GROUPS.len() - 1)) % UNLOCK_GROUPS.len();
            apply_unlock_group(&mut w, rng, UNLOCK_GROUPS[i2]);
        }
    }
    w
}

/// 8-block whole-organ crossover keeping co-adapted organs intact across parents.
pub fn crossover_organs(a: &[f64], b: &[f64], rng: &mut Rng) -> Vec<f64> {
    let mut child = vec![0.0; TOTAL_WEIGHTS];
    for &(start, len) in &ORGAN_BLOCKS {
        let src = if rng.next_u01() < 0.5 { a } else { b };
        child[start..start + len].copy_from_slice(&src[start..start + len]);
    }
    child
}

pub fn mutate_with_gate_wakeup(w: &[f64], rng: &mut Rng, rate: f64, sigma: f64) -> Vec<f64> {
    let mut out = w.to_vec();
    for (i, slot) in out.iter_mut().enumerate() {
        if i >= OFF_EXTRA_SCALARS && *slot <= -5.5 && rng.next_u01() < 0.12 {
            *slot = if i == OFF_EXTRA_SCALARS + 5 {
                clamp_w(-1.2 + rng.gauss() * 0.3)
            } else {
                clamp_w(-0.1 + rng.gauss() * 0.35)
            };
            continue;
        }
        if rng.next_u01() < rate {
            *slot = clamp_w(*slot + rng.gauss() * sigma);
        }
    }
    out
}

pub fn ensure_genome_ok(w: &[f64]) -> GenomeV4 {
    GenomeV4::decode(w).expect("valid 1404-dim genome")
}
