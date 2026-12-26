//! CLI entry point for `evo-rs` (zero V8, zero external crates.io dependencies).

mod bench;
mod body;
mod cma_es;
mod evolve;
mod evolve_funnel;
mod evolve_io;
mod genome;
mod genome_io;
mod hands;
mod hands_slots;
mod infra;
mod intents;
mod nav;
mod replay;
mod runtime;
mod runtime_io;
mod scoring;
mod sense;
mod supply;
mod world;
mod world_init;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_dual_cma;
#[cfg(test)]
mod tests_multi_rcl5;
#[cfg(test)]
mod tests_polish;
#[cfg(test)]
mod tests_rcl5;
#[cfg(test)]
mod tests_replay;
#[cfg(test)]
mod tests_speedup;
#[cfg(test)]
mod tests_tricma;

use evolve::EvolveConfig;
use genome::{default_warm_start_paths, default_weights_path, load_weights_from_json};
use scoring::ScoreMode;
use std::env;
use world::WorldMode;

fn flag_val<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name { return Some(args[i + 1].as_str()); }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_csv_u64(s: &str, label: &str) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            out.push(t.parse::<u64>().map_err(|e| format!("bad {label} '{t}': {e}"))?);
        }
    }
    if out.is_empty() { return Err(format!("{label} list is empty")); }
    Ok(out)
}

fn parse_csv_str(s: &str) -> Vec<String> {
    s.split(',').map(str::trim).filter(|t| !t.is_empty()).map(str::to_string).collect()
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        eprintln!("Usage:");
        eprintln!("  evo-rs eval         [--weights p1,p2,...] [--world 1x1|3x3|speedrun] [--seeds 3,2,7] [--ticks N] [--score-mode v5|v4] [--threads N] [--allow-blind-seed]");
        eprintln!("  evo-rs evolve       [--world 1x1|3x3|speedrun] [--seeds 3,2,7] [--warm-start p1,p2,p3] [--pop N] [--elites E] [--gens G] [--rungs 4000,10000,25000] [--slice-ticks T] [--score-mode v5|v4] [--sigma S] [--rng-seed N] [--threads N] [--out JSON] [--checkpoint-out JSON]");
        eprintln!("  evo-rs bench-single [--world 1x1|3x3|speedrun|both] [--seed N] [--ticks N] [--weights PATH]");
        eprintln!("  evo-rs bench-pool   [--world 1x1|3x3|speedrun] [--seeds 3,2,7,5,10,13] [--variants 8] [--ticks N] [--threads N] [--weights PATH]");
        eprintln!("  evo-rs bench-clone  [--world 1x1|3x3|speedrun] [--seed N] [--split N] [--ticks N] [--weights PATH]");
        eprintln!("  evo-rs replay       [--world 1x1|3x3|speedrun] [--seed N] [--ticks N] [--sample-every N] [--weights PATH] [--allow-blind-seed] --out JSON");
        return;
    }

    let default_threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cmd = args[0].as_str();
    let res = match cmd {
        "eval" => {
            let paths = flag_val(&args, "--weights").map(parse_csv_str)
                .unwrap_or_else(|| default_warm_start_paths().iter().map(|s| s.to_string()).collect());
            let mode = WorldMode::parse(flag_val(&args, "--world").unwrap_or("3x3"));
            let seeds = parse_csv_u64(flag_val(&args, "--seeds").unwrap_or("3,2,7"), "seed");
            let score = ScoreMode::parse(flag_val(&args, "--score-mode").unwrap_or("v5"));
            let ticks = flag_val(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(25_000);
            let threads = flag_val(&args, "--threads").and_then(|s| s.parse().ok()).unwrap_or(default_threads);
            let allow_blind = has_flag(&args, "--allow-blind-seed");
            mode.and_then(|m| seeds.and_then(|ss| score.and_then(|sm| evolve::run_eval_cli(&paths, m, &ss, ticks, threads, sm, allow_blind))))
        }
        "evolve" => {
            let mode = WorldMode::parse(flag_val(&args, "--world").unwrap_or("1x1"));
            let seeds = parse_csv_u64(flag_val(&args, "--seeds").unwrap_or("3,2,7"), "seed");
            let score = ScoreMode::parse(flag_val(&args, "--score-mode").unwrap_or("v5"));
            let rungs_res = parse_csv_u64(flag_val(&args, "--rungs").unwrap_or("4000,10000,25000"), "rung");
            let warm = flag_val(&args, "--warm-start").map(parse_csv_str)
                .unwrap_or_else(|| default_warm_start_paths().iter().map(|s| s.to_string()).collect());
            mode.and_then(|m| seeds.and_then(|ss| score.and_then(|sm| rungs_res.and_then(|rv| {
                if rv.len() != 3 { return Err(format!("--rungs requires 3 values, got {}", rv.len())); }
                let cfg = EvolveConfig {
                    mode: m,
                    seeds: ss,
                    warm_start_paths: warm,
                    pop: flag_val(&args, "--pop").and_then(|s| s.parse().ok()).unwrap_or(36),
                    elites: flag_val(&args, "--elites").and_then(|s| s.parse().ok()).unwrap_or(8),
                    gens: flag_val(&args, "--gens").and_then(|s| s.parse().ok()).unwrap_or(6),
                    rungs: [rv[0], rv[1], rv[2]],
                    slice_ticks: flag_val(&args, "--slice-ticks").and_then(|s| s.parse().ok()),
                    threads: flag_val(&args, "--threads").and_then(|s| s.parse().ok()).unwrap_or(default_threads),
                    score_mode: sm,
                    rng_seed: flag_val(&args, "--rng-seed").and_then(|s| s.parse().ok()).unwrap_or(202604),
                    sigma: flag_val(&args, "--sigma").and_then(|s| s.parse().ok()).unwrap_or(0.18),
                    out_path: flag_val(&args, "--out").map(str::to_string),
                    checkpoint_path: flag_val(&args, "--checkpoint-out").map(str::to_string),
                };
                evolve::run_evolve(cfg)
            }))))
        }
        "bench-single" => {
            let weights_path = flag_val(&args, "--weights").unwrap_or(default_weights_path());
            let seed = flag_val(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(2);
            let ticks = flag_val(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(10_000);
            let world_arg = flag_val(&args, "--world").unwrap_or("both");
            load_weights_from_json(weights_path).and_then(|w| match world_arg {
                "both" => bench::run_single_bench(&w, seed, WorldMode::ThreeByThree, ticks)
                    .and_then(|_| bench::run_single_bench(&w, seed, WorldMode::OneByOne, ticks)),
                other => WorldMode::parse(other).and_then(|m| bench::run_single_bench(&w, seed, m, ticks)),
            })
        }
        "bench-pool" => {
            let weights_path = flag_val(&args, "--weights").unwrap_or(default_weights_path());
            let mode = WorldMode::parse(flag_val(&args, "--world").unwrap_or("3x3"));
            let seeds = parse_csv_u64(flag_val(&args, "--seeds").unwrap_or("3,2,7,5,10,13"), "seed");
            let variants = flag_val(&args, "--variants").and_then(|s| s.parse().ok()).unwrap_or(8);
            let ticks = flag_val(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(10_000);
            let threads = flag_val(&args, "--threads").and_then(|s| s.parse().ok()).unwrap_or(default_threads);
            load_weights_from_json(weights_path).and_then(|w| mode.and_then(|m| seeds.and_then(|ss| bench::run_pool_bench(&w, m, &ss, variants, ticks, threads))))
        }
        "bench-clone" => {
            let weights_path = flag_val(&args, "--weights").unwrap_or(default_weights_path());
            let mode = WorldMode::parse(flag_val(&args, "--world").unwrap_or("3x3"));
            let seed = flag_val(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(2);
            let split = flag_val(&args, "--split").and_then(|s| s.parse().ok()).unwrap_or(4_000);
            let ticks = flag_val(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(10_000);
            load_weights_from_json(weights_path).and_then(|w| mode.and_then(|m| bench::run_clone_bench(&w, m, seed, split, ticks)))
        }
        "replay" => {
            let mode = WorldMode::parse(flag_val(&args, "--world").unwrap_or("1x1"));
            let seed = flag_val(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(7);
            let max_ticks = flag_val(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(50_000);
            let sample_every = flag_val(&args, "--sample-every").and_then(|s| s.parse().ok()).unwrap_or(50);
            let weights_path = flag_val(&args, "--weights").unwrap_or(default_weights_path()).to_string();
            let allow_blind = has_flag(&args, "--allow-blind-seed");
            let out_path = flag_val(&args, "--out").map(str::to_string).ok_or_else(|| "replay requires --out <path>".to_string());
            mode.and_then(|m| out_path.and_then(|out| replay::run_replay_cli(&replay::ReplayConfig {
                mode: m, seed, max_ticks, sample_every, weights_path, allow_blind, out_path: out,
            })))
        }
        other => Err(format!("unknown subcommand '{other}'")),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
