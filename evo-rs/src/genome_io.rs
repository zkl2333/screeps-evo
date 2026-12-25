#![allow(dead_code)]
//! Weight JSON loading, multi-elite warm-start parsing, and deterministic perturbation helpers.

use crate::genome::{upgrade_legacy_949, LEGACY_V4_WEIGHTS, OFF_EXTRA_SCALARS, TOTAL_WEIGHTS};
use std::fs;
use util::json::Json;

#[inline]
fn finite(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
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

pub fn unseal_dormant_biases(w: &mut [f64]) {
    if w.len() >= TOTAL_WEIGHTS {
        if w[OFF_EXTRA_SCALARS + 3] < -2.0 { w[OFF_EXTRA_SCALARS + 3] = -0.35; }
        if w[OFF_EXTRA_SCALARS + 4] < -2.0 { w[OFF_EXTRA_SCALARS + 4] = -0.35; }
    }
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
