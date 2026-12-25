#![allow(dead_code)]
//! Exact Rust port of `evo-v4/src/genome-v4.js` (1,404-dim genome) with 3-part factored foot scoring.

use std::fs;
use util::json::Json;

pub const V4_SPAWN_IN: usize = 22;
pub const V4_SPAWN_HID: usize = 16;
pub const V4_SPAWN_OUT: usize = 6;
pub const V4_INFRA_OUT: usize = 5;
pub const V4_LEGACY_FOOT_IN: usize = 19;
pub const V4_FOOT_IN: usize = 28;
pub const V4_FOOT_HID: usize = 16;
pub const V4_WORK_FEATS: usize = 4;
pub const V4_WORK_ACTIONS: usize = 4;
pub const V4_TAKE_FEATS: usize = 6;
pub const V4_TRANSFER_FEATS: usize = 8;
pub const V4_MLP_IN: usize = 10;
pub const V4_MLP_HID: usize = 8;
pub const V4_MLP_SIZE: usize = V4_MLP_IN * V4_MLP_HID + V4_MLP_HID + V4_MLP_HID + 1; // 97
pub const V4_RENEW_FEATS: usize = 6;
pub const V4_FIELD_DIMS: usize = 7;
pub const V4_SCALAR_COUNT: usize = 6;
pub const V4_EXTRA_SCALAR_COUNT: usize = 7;
pub const LEGACY_V4_WEIGHTS: usize = 949;
pub const TOTAL_WEIGHTS: usize = 1404;

// Exact V4_SLICES offsets matching evo-v4/src/genome-v4.js.
pub const OFF_SPAWN_W1: usize = 0; // 352
pub const OFF_SPAWN_B1: usize = 352; // 16
pub const OFF_SPAWN_W2: usize = 368; // 96
pub const OFF_SPAWN_B2: usize = 464; // 6
pub const OFF_INFRA_W: usize = 470; // 80
pub const OFF_INFRA_B: usize = 550; // 5
pub const OFF_FOOT_W1: usize = 555; // 448
pub const OFF_FOOT_B1: usize = 1003; // 16
pub const OFF_FOOT_W2: usize = 1019; // 16
pub const OFF_FOOT_B2: usize = 1035; // 1
pub const OFF_HAND_WORK: usize = 1036; // 16
pub const OFF_HAND_TAKE: usize = 1052; // 6
pub const OFF_HAND_TRANSFER: usize = 1058; // 8
pub const OFF_FIELD_EXT: usize = 1066; // 7
pub const OFF_FIELD_CONTAINER: usize = 1073; // 7
pub const OFF_FIELD_STORAGE: usize = 1080; // 7
pub const OFF_SCALARS: usize = 1087; // 6
pub const OFF_TAKE_MLP: usize = 1093; // 97
pub const OFF_GIVE_MLP: usize = 1190; // 97
pub const OFF_DROP_MLP: usize = 1287; // 97
pub const OFF_RENEW_LINEAR: usize = 1384; // 6
pub const OFF_FIELD_SPAWN: usize = 1390; // 7
pub const OFF_EXTRA_SCALARS: usize = 1397; // 7

// Foot feature partition indices for mathematically exact 3-part factorization:
// Creep-only (8):  0..=5, 19, 20
// Cand-only  (16): 6..=12, 15, 17, 21..=22, 23..=27
// Pair cross (4):  13 (dist), 14 (cross_room), 16 (claimed_scaled), 18 (is_locked)
pub const FOOT_CREEP_IDX: [usize; 8] = [0, 1, 2, 3, 4, 5, 19, 20];
pub const FOOT_CAND_IDX: [usize; 16] = [6, 7, 8, 9, 10, 11, 12, 15, 17, 21, 22, 23, 24, 25, 26, 27];

pub const ORGAN_BLOCKS: [(usize, usize); 8] = [
    (OFF_SPAWN_W1, 470),      // spawn brain
    (OFF_INFRA_W, 85),        // infra head
    (OFF_FOOT_W1, 481),       // foot brain
    (OFF_HAND_WORK, 51),      // hand linear + ext/cont/stor fields
    (OFF_TAKE_MLP, 97),       // takeMlp
    (OFF_GIVE_MLP, 97),       // giveMlp
    (OFF_DROP_MLP, 97),       // dropMlp
    (OFF_RENEW_LINEAR, 20),   // renew + fieldSpawn + extraScalars
];

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 20.0 { 1.0 } else if x <= -20.0 { 0.0 } else { 1.0 / (1.0 + (-x).exp()) }
}

#[inline]
pub fn clamp01(x: f64) -> f64 {
    if !x.is_finite() { 0.0 } else if x <= 0.0 { 0.0 } else if x >= 1.0 { 1.0 } else { x }
}

#[inline]
fn finite(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn copy_arr<const N: usize>(src: &[f64], off: usize) -> [f64; N] {
    let mut out = [0.0; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = finite(src[off + i]);
    }
    out
}

#[derive(Clone, Debug)]
pub struct Mlp8 {
    pub w1: [f64; V4_MLP_IN * V4_MLP_HID],
    pub b1: [f64; V4_MLP_HID],
    pub w2: [f64; V4_MLP_HID],
    pub b2: f64,
}

impl Mlp8 {
    fn decode(src: &[f64], off: usize) -> Self {
        let w1_len = V4_MLP_IN * V4_MLP_HID;
        Self {
            w1: copy_arr(src, off),
            b1: copy_arr(src, off + w1_len),
            w2: copy_arr(src, off + w1_len + V4_MLP_HID),
            b2: finite(src[off + w1_len + V4_MLP_HID * 2]),
        }
    }

    #[inline]
    pub fn forward(&self, feats: &[f64; V4_MLP_IN]) -> f64 {
        let mut score = self.b2;
        for j in 0..V4_MLP_HID {
            let mut sum = self.b1[j];
            let row = j * V4_MLP_IN;
            for i in 0..V4_MLP_IN {
                sum += feats[i] * self.w1[row + i];
            }
            score += sum.tanh() * self.w2[j];
        }
        score
    }
}

#[derive(Clone, Debug)]
pub struct GenomeScalars {
    pub patience_ticks: i64,
    pub foot_stickiness: f64,
    pub fatigue_road_weight: f64,
    pub claim_scale: f64,
    pub road_heat_threshold: i64,
    pub tug_priority_bias: f64,
    pub renew_foot_bias: f64,
    pub feed_foot_bias: f64,
    pub renew_action_bias: f64,
    pub drop_action_bias: f64,
    pub free_transfer_bias: f64,
    pub take_exec_gate: f64,
    pub spawn_relocate_gate: f64,
}

#[derive(Clone, Debug)]
pub struct SpawnInfraOut {
    pub hidden: [f64; V4_SPAWN_HID],
    pub spawn_out: [f64; V4_SPAWN_OUT],
    pub infra_out: [f64; V4_INFRA_OUT],
}

#[derive(Clone, Debug)]
pub struct GenomeV4 {
    pub spawn_w1: [f64; V4_SPAWN_IN * V4_SPAWN_HID],
    pub spawn_b1: [f64; V4_SPAWN_HID],
    pub spawn_w2: [f64; V4_SPAWN_HID * V4_SPAWN_OUT],
    pub spawn_b2: [f64; V4_SPAWN_OUT],
    pub infra_w: [f64; V4_SPAWN_HID * V4_INFRA_OUT],
    pub infra_b: [f64; V4_INFRA_OUT],
    pub foot_w1: [f64; V4_FOOT_IN * V4_FOOT_HID],
    pub foot_b1: [f64; V4_FOOT_HID],
    pub foot_w2: [f64; V4_FOOT_HID],
    pub foot_b2: f64,
    // Pre-extracted pair cross-weight columns for fast factored scoring.
    pub foot_w1_c13: [f64; V4_FOOT_HID],
    pub foot_w1_c14: [f64; V4_FOOT_HID],
    pub foot_w1_c16: [f64; V4_FOOT_HID],
    pub foot_w1_c18: [f64; V4_FOOT_HID],
    pub hand_work: [f64; V4_WORK_ACTIONS * V4_WORK_FEATS],
    pub hand_take: [f64; V4_TAKE_FEATS],
    pub hand_transfer: [f64; V4_TRANSFER_FEATS],
    pub field_ext: [f64; V4_FIELD_DIMS],
    pub field_container: [f64; V4_FIELD_DIMS],
    pub field_storage: [f64; V4_FIELD_DIMS],
    pub field_spawn: [f64; V4_FIELD_DIMS],
    pub take_mlp: Mlp8,
    pub give_mlp: Mlp8,
    pub drop_mlp: Mlp8,
    pub renew_linear: [f64; V4_RENEW_FEATS],
    pub scalars: GenomeScalars,
}

impl GenomeV4 {
    pub fn decode(raw: &[f64]) -> Result<Self, String> {
        let upgraded;
        let weights = if raw.len() == LEGACY_V4_WEIGHTS {
            upgraded = upgrade_legacy_949(raw);
            &upgraded[..]
        } else if raw.len() == TOTAL_WEIGHTS {
            raw
        } else {
            return Err(format!("decode_genome: expected {TOTAL_WEIGHTS} (or {LEGACY_V4_WEIGHTS}), got {}", raw.len()));
        };
        let sc: [f64; V4_SCALAR_COUNT] = copy_arr(weights, OFF_SCALARS);
        let ex: [f64; V4_EXTRA_SCALAR_COUNT] = copy_arr(weights, OFF_EXTRA_SCALARS);
        let foot_w1: [f64; V4_FOOT_IN * V4_FOOT_HID] = copy_arr(weights, OFF_FOOT_W1);
        let mut foot_w1_c13 = [0.0; V4_FOOT_HID];
        let mut foot_w1_c14 = [0.0; V4_FOOT_HID];
        let mut foot_w1_c16 = [0.0; V4_FOOT_HID];
        let mut foot_w1_c18 = [0.0; V4_FOOT_HID];
        for j in 0..V4_FOOT_HID {
            let row = j * V4_FOOT_IN;
            foot_w1_c13[j] = foot_w1[row + 13];
            foot_w1_c14[j] = foot_w1[row + 14];
            foot_w1_c16[j] = foot_w1[row + 16];
            foot_w1_c18[j] = foot_w1[row + 18];
        }
        let safe_bias = |v: f64| if v <= -5.5 { -30.0 } else { v };
        Ok(Self {
            spawn_w1: copy_arr(weights, OFF_SPAWN_W1),
            spawn_b1: copy_arr(weights, OFF_SPAWN_B1),
            spawn_w2: copy_arr(weights, OFF_SPAWN_W2),
            spawn_b2: copy_arr(weights, OFF_SPAWN_B2),
            infra_w: copy_arr(weights, OFF_INFRA_W),
            infra_b: copy_arr(weights, OFF_INFRA_B),
            foot_w1,
            foot_b1: copy_arr(weights, OFF_FOOT_B1),
            foot_w2: copy_arr(weights, OFF_FOOT_W2),
            foot_b2: finite(weights[OFF_FOOT_B2]),
            foot_w1_c13,
            foot_w1_c14,
            foot_w1_c16,
            foot_w1_c18,
            hand_work: copy_arr(weights, OFF_HAND_WORK),
            hand_take: copy_arr(weights, OFF_HAND_TAKE),
            hand_transfer: copy_arr(weights, OFF_HAND_TRANSFER),
            field_ext: copy_arr(weights, OFF_FIELD_EXT),
            field_container: copy_arr(weights, OFF_FIELD_CONTAINER),
            field_storage: copy_arr(weights, OFF_FIELD_STORAGE),
            field_spawn: copy_arr(weights, OFF_FIELD_SPAWN),
            take_mlp: Mlp8::decode(weights, OFF_TAKE_MLP),
            give_mlp: Mlp8::decode(weights, OFF_GIVE_MLP),
            drop_mlp: Mlp8::decode(weights, OFF_DROP_MLP),
            renew_linear: copy_arr(weights, OFF_RENEW_LINEAR),
            scalars: GenomeScalars {
                patience_ticks: (20.0 + 280.0 * sigmoid(sc[0])).round() as i64,
                foot_stickiness: 0.15 + 1.85 * sigmoid(sc[1]),
                fatigue_road_weight: 0.2 + 2.8 * sigmoid(sc[2]),
                claim_scale: 0.2 + 1.8 * sigmoid(sc[3]),
                road_heat_threshold: (6.0 + 18.0 * sigmoid(sc[4])).round().max(6.0) as i64,
                tug_priority_bias: sc[5],
                renew_foot_bias: safe_bias(ex[0]),
                feed_foot_bias: safe_bias(ex[1]),
                renew_action_bias: safe_bias(ex[2]),
                drop_action_bias: safe_bias(ex[3]),
                free_transfer_bias: safe_bias(ex[4]),
                take_exec_gate: if ex[5] <= -5.5 { -9.0 } else { ex[5].clamp(-4.0, 4.0) },
                spawn_relocate_gate: ex[6],
            },
        })
    }

    #[inline]
    pub fn forward_spawn_and_infra(&self, inputs: &[f64; V4_SPAWN_IN]) -> SpawnInfraOut {
        let mut hidden = [0.0; V4_SPAWN_HID];
        for j in 0..V4_SPAWN_HID {
            let mut sum = self.spawn_b1[j];
            let row = j * V4_SPAWN_IN;
            for i in 0..V4_SPAWN_IN { sum += inputs[i] * self.spawn_w1[row + i]; }
            hidden[j] = sum.tanh();
        }
        let mut spawn_out = [0.0; V4_SPAWN_OUT];
        for k in 0..V4_SPAWN_OUT {
            let mut sum = self.spawn_b2[k];
            let row = k * V4_SPAWN_HID;
            for j in 0..V4_SPAWN_HID { sum += hidden[j] * self.spawn_w2[row + j]; }
            spawn_out[k] = sum;
        }
        let mut infra_out = [0.0; V4_INFRA_OUT];
        for k in 0..V4_INFRA_OUT {
            let mut sum = self.infra_b[k];
            let row = k * V4_SPAWN_HID;
            for j in 0..V4_SPAWN_HID { sum += hidden[j] * self.infra_w[row + j]; }
            infra_out[k] = sum;
        }
        SpawnInfraOut { hidden, spawn_out, infra_out }
    }

    #[inline]
    pub fn score_foot_candidate(&self, inputs: &[f64; V4_FOOT_IN]) -> f64 {
        let mut score = self.foot_b2;
        for j in 0..V4_FOOT_HID {
            let mut sum = self.foot_b1[j];
            let row = j * V4_FOOT_IN;
            for i in 0..V4_FOOT_IN { sum += inputs[i] * self.foot_w1[row + i]; }
            score += sum.tanh() * self.foot_w2[j];
        }
        score
    }

    /// Precomputes the 16 candidate-only features + `foot_b1` once per candidate per tick.
    #[inline]
    pub fn precompute_foot_cand(&self, ctype: u8, value_norm: f64, urgency: f64, sf: &[f64; 5]) -> [f64; V4_FOOT_HID] {
        let mut out = self.foot_b1;
        let t_idx = if ctype <= 6 { Some(6 + ctype as usize) } else if ctype == 7 { Some(21) } else if ctype == 8 { Some(22) } else { None };
        for j in 0..V4_FOOT_HID {
            let row = j * V4_FOOT_IN;
            let mut s = out[j];
            if let Some(ti) = t_idx { s += self.foot_w1[row + ti]; }
            s += value_norm * self.foot_w1[row + 15];
            s += urgency * self.foot_w1[row + 17];
            s += sf[0] * self.foot_w1[row + 23];
            s += sf[1] * self.foot_w1[row + 24];
            s += sf[2] * self.foot_w1[row + 25];
            s += sf[3] * self.foot_w1[row + 26];
            s += sf[4] * self.foot_w1[row + 27];
            out[j] = s;
        }
        out
    }

    /// Precomputes the 8 creep-only features once per creep per tick.
    #[inline]
    pub fn precompute_foot_creep(&self, self_vec: &[f64; 6], ttl_ratio: f64, cost_ratio: f64) -> [f64; V4_FOOT_HID] {
        let mut out = [0.0; V4_FOOT_HID];
        for j in 0..V4_FOOT_HID {
            let row = j * V4_FOOT_IN;
            out[j] = self_vec[0] * self.foot_w1[row]
                + self_vec[1] * self.foot_w1[row + 1]
                + self_vec[2] * self.foot_w1[row + 2]
                + self_vec[3] * self.foot_w1[row + 3]
                + self_vec[4] * self.foot_w1[row + 4]
                + self_vec[5] * self.foot_w1[row + 5]
                + ttl_ratio * self.foot_w1[row + 19]
                + cost_ratio * self.foot_w1[row + 20];
        }
        out
    }

    /// Exact factored inner loop: only 4 pair-dependent weights per neuron. Error < 1e-11 vs full 28x16.
    #[inline]
    pub fn score_foot_factored(
        &self,
        creep_h: &[f64; V4_FOOT_HID],
        cand_h: &[f64; V4_FOOT_HID],
        dist_norm: f64,
        cross_room: f64,
        claimed_scaled: f64,
        is_locked: f64,
    ) -> f64 {
        let mut score = self.foot_b2;
        for j in 0..V4_FOOT_HID {
            let s = creep_h[j]
                + cand_h[j]
                + dist_norm * self.foot_w1_c13[j]
                + cross_room * self.foot_w1_c14[j]
                + claimed_scaled * self.foot_w1_c16[j]
                + is_locked * self.foot_w1_c18[j];
            score += s.tanh() * self.foot_w2[j];
        }
        score
    }

    #[inline]
    pub fn score_work_option(&self, action_idx: usize, feats: &[f64; V4_WORK_FEATS]) -> f64 {
        let off = action_idx * V4_WORK_FEATS;
        self.hand_work[off] * feats[0] + self.hand_work[off + 1] * feats[1]
            + self.hand_work[off + 2] * feats[2] + self.hand_work[off + 3] * feats[3]
    }

    #[inline]
    pub fn score_take_residual(&self, leg: &[f64; V4_TAKE_FEATS], mlp_in: &[f64; V4_MLP_IN]) -> f64 {
        let mut dot = 0.0;
        for i in 0..V4_TAKE_FEATS { dot += self.hand_take[i] * leg[i]; }
        dot + self.take_mlp.forward(mlp_in)
    }

    #[inline]
    pub fn score_transfer_residual(&self, leg: &[f64; V4_TRANSFER_FEATS], mlp_in: &[f64; V4_MLP_IN]) -> f64 {
        let mut dot = 0.0;
        for i in 0..V4_TRANSFER_FEATS { dot += self.hand_transfer[i] * leg[i]; }
        dot + self.give_mlp.forward(mlp_in)
    }

    #[inline]
    pub fn score_drop_action(&self, mlp_in: &[f64; V4_MLP_IN]) -> f64 {
        self.drop_mlp.forward(mlp_in) + self.scalars.drop_action_bias
    }

    #[inline]
    pub fn score_renew_candidate(&self, feats: &[f64; V4_RENEW_FEATS]) -> f64 {
        let mut dot = self.scalars.renew_action_bias;
        for i in 0..V4_RENEW_FEATS { dot += self.renew_linear[i] * feats[i]; }
        dot
    }

    #[inline]
    pub fn score_spatial_field(w: &[f64; V4_FIELD_DIMS], f: &[f64; V4_FIELD_DIMS]) -> f64 {
        let mut s = 0.0;
        for i in 0..V4_FIELD_DIMS { s += w[i] * f[i]; }
        s
    }
}

pub fn upgrade_legacy_949(old: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; TOTAL_WEIGHTS];
    for i in 0..555 { out[i] = finite(old[i]); }
    for j in 0..V4_FOOT_HID {
        for i in 0..V4_LEGACY_FOOT_IN {
            out[OFF_FOOT_W1 + j * V4_FOOT_IN + i] = finite(old[555 + j * V4_LEGACY_FOOT_IN + i]);
        }
    }
    for i in 0..90 { out[OFF_FOOT_B1 + i] = finite(old[859 + i]); }
    for i in 0..V4_EXTRA_SCALAR_COUNT { out[OFF_EXTRA_SCALARS + i] = -6.0; }
    out
}

fn decode_weight_array(arr: &[Json], label: &str) -> Result<Vec<f64>, String> {
    let out: Vec<f64> = arr.iter().map(|v| finite(v.as_f64().unwrap_or(0.0))).collect();
    if out.len() == LEGACY_V4_WEIGHTS {
        Ok(upgrade_legacy_949(&out))
    } else if out.len() == TOTAL_WEIGHTS {
        Ok(out)
    } else {
        Err(format!("{label}: expected {TOTAL_WEIGHTS} (or {LEGACY_V4_WEIGHTS}) weights, got {}", out.len()))
    }
}

fn extract_single_weights(json: &Json, label: &str) -> Result<Vec<f64>, String> {
    let arr = json.get("champion").and_then(|c| c.get("weights")).or_else(|| json.get("weights")).unwrap_or(json)
        .as_array().ok_or_else(|| format!("{label}: expected weights array"))?;
    decode_weight_array(arr, label)
}

pub fn load_weights_from_json(path: &str) -> Result<Vec<f64>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let json = Json::parse(&text).map_err(|e| format!("parse {path}: {e}"))?;
    extract_single_weights(&json, path)
}

pub fn parse_warm_start_entries(text: &str, label: &str) -> Result<Vec<(String, Vec<f64>)>, String> {
    let json = Json::parse(text).map_err(|e| format!("parse {label}: {e}"))?;
    let Some(elites) = json.get("elites").and_then(Json::as_array) else {
        return Ok(vec![(label.to_string(), extract_single_weights(&json, label)?)]);
    };
    let mut entries: Vec<(String, Vec<f64>)> = Vec::new();
    let mut push_unique = |tag: String, w: Vec<f64>| {
        if entries.iter().all(|(_, ew)| ew != &w) { entries.push((tag, w)); }
    };
    if let Some(arr) = json.get("champion").and_then(|c| c.get("weights")).and_then(Json::as_array) {
        push_unique(format!("{label}#champ"), decode_weight_array(arr, &format!("{label}#champ"))?);
    }
    for (idx, item) in elites.iter().enumerate() {
        if let Some(arr) = item.get("weights").and_then(Json::as_array) {
            let tag = format!("{label}#elite{idx}");
            push_unique(tag.clone(), decode_weight_array(arr, &tag)?);
        }
    }
    if entries.is_empty() {
        return Err(format!("{label}: no valid weights in champion/elites"));
    }
    Ok(entries)
}

pub fn load_warm_start_entries(path: &str) -> Result<Vec<(String, Vec<f64>)>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    parse_warm_start_entries(&text, path)
}

pub fn default_weights_path() -> &'static str {
    "../evo-v4/data/v4-128c-6seeds-g40-elite1-infra.json"
}

pub fn default_warm_start_paths() -> &'static [&'static str] {
    &[
        "../evo-v4/data/v4-128c-6seeds-g40.json",
        "../evo-v4/data/v4-128c-6seeds-g40-elite1-infra.json",
        "../evo-v4/data/v4-128c-6seeds-g40-elite4-blind.json",
    ]
}

pub fn perturb_weights(base: &[f64], seed: u64, sigma: f64) -> Vec<f64> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut u01 = || -> f64 {
        s = s.wrapping_mul(0x2545_f491_4f6c_dd1d).wrapping_add(1);
        let x = s ^ (s >> 12);
        let y = x ^ (x << 25);
        let z = y ^ (y >> 27);
        (((z.wrapping_mul(0x2545_f491_4f6c_dd1d)) >> 11) as f64) / ((1u64 << 53) as f64)
    };
    base.iter().map(|&w| {
        let g = (-2.0 * u01().max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * u01()).cos();
        (w + g * sigma).clamp(-6.0, 6.0)
    }).collect()
}
