//! CLI entry point for `evo-rs` (zero external crates.io dependencies, zero V8).

mod bench;
mod driver;
mod genome;
mod intents;
mod sense;
mod world;
mod world_init;
#[cfg(test)]
mod tests;

use genome::{default_weights_path, load_weights_from_json};
use std::env;
use world::WorldMode;

fn flag_val<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn parse_seeds(s: &str) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            out.push(t.parse::<u64>().map_err(|e| format!("bad seed '{t}': {e}"))?);
        }
    }
    if out.is_empty() {
        return Err("seed list is empty".into());
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        eprintln!("Usage:");
        eprintln!("  evo-rs bench-single [--world 1x1|3x3|both] [--seed N] [--ticks N] [--weights PATH]");
        eprintln!("  evo-rs bench-pool   [--world 1x1|3x3] [--seeds 3,2,7,5,10,13] [--variants 8] [--ticks N] [--threads N] [--weights PATH]");
        eprintln!("  evo-rs bench-clone  [--world 1x1|3x3] [--seed N] [--split N] [--ticks N] [--weights PATH]");
        return;
    }

    let weights_path = flag_val(&args, "--weights").unwrap_or(default_weights_path());
    let weights = load_weights_from_json(weights_path).unwrap_or_else(|e| {
        eprintln!("error loading weights: {e}");
        std::process::exit(1);
    });

    let cmd = args[0].as_str();
    let res = match cmd {
        "bench-single" => {
            let world_arg = flag_val(&args, "--world").unwrap_or("both");
            let seed = flag_val(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(2);
            let ticks = flag_val(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(10_000);
            match world_arg {
                "both" => bench::run_single_bench(&weights, seed, WorldMode::ThreeByThree, ticks)
                    .and_then(|_| bench::run_single_bench(&weights, seed, WorldMode::OneByOne, ticks)),
                other => WorldMode::parse(other)
                    .and_then(|m| bench::run_single_bench(&weights, seed, m, ticks)),
            }
        }
        "bench-pool" => {
            let mode = WorldMode::parse(flag_val(&args, "--world").unwrap_or("3x3")).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
            let seeds = parse_seeds(flag_val(&args, "--seeds").unwrap_or("3,2,7,5,10,13")).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
            let variants = flag_val(&args, "--variants").and_then(|s| s.parse().ok()).unwrap_or(8);
            let ticks = flag_val(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(10_000);
            let default_threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let threads = flag_val(&args, "--threads").and_then(|s| s.parse().ok()).unwrap_or(default_threads);
            bench::run_pool_bench(&weights, mode, &seeds, variants, ticks, threads)
        }
        "bench-clone" => {
            let mode = WorldMode::parse(flag_val(&args, "--world").unwrap_or("3x3")).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
            let seed = flag_val(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(2);
            let split = flag_val(&args, "--split").and_then(|s| s.parse().ok()).unwrap_or(4_000);
            let ticks = flag_val(&args, "--ticks").and_then(|s| s.parse().ok()).unwrap_or(10_000);
            bench::run_clone_bench(&weights, mode, seed, split, ticks)
        }
        other => Err(format!("unknown subcommand '{other}'")),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
