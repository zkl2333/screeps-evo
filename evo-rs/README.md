# evo-rs

Full 1,404-dim `evo-v4` pure-Rust, V8-free direct-to-`krebs` simulation and `Sep-CMA-ES` evolution engine.

- **Zero V8 dependency**: depends only on `krebs` crates `util`, `pathfinder`, and `engine` (not `runtime` or `v8`).
- **Zero external crates.io dependencies**: compiles offline using only Rust `std` and `krebs`.
- **Single-process multicore pool**: uses `std::thread::scope` + `AtomicUsize` work queue.
- **Bit-exact in-memory clone resume**: forks `krebs::engine::world::World` via COW `Arc` snapshots and clones deterministic driver state.
- **Exact 3-part factored foot scoring**: precomputes candidate (16-dim) and creep (8-dim) projections once per tick; inner loop evaluates only 4 pair-dependent weights (`< 1e-11` error vs full `28x16`).
- **Pure cyber-Mendel zero-crutch evolution**: zero hand-coded spawn emergencies, zero infra-head overrides, zero organ-unlock biases or `-5.5` gate wakeups, and neutral progress-only construction-site urgency; offspring come purely from 60% `Sep-CMA-ES` + 40% 8-organ block crossover with symmetric Gaussian mutation.
- **Zero-loss 3-cut speedup & 50,000-tick RCL 5 finish-line stop**:
  - **Cached elite passthrough**: from generation 2 onward (in 3-rung funnel mode), previous-generation elites carry their deterministic full-horizon (`r3`) evaluations straight into the final pool without re-simulation, guaranteeing monotonic `best.mean_fitness` and ~35% fewer ticks per generation.
  - **Early finish & dead-state stop**: `SimRunner::run_ticks` stops immediately upon reaching RCL 5 (preserving the `(max_ticks - rcl5_tick) * 120.0` speed bonus) or permanent `RCL 0` / unowned controller loss (`time > 2`), while never stopping early at `RCL >= 1` so passive spawn energy regen remains intact.
  - **Local 3x3 sandbox pruning & O(1) hot loops**: freezes distant non-3x3 rooms (plus diagonal `keeperLair` rooms) to `"out of borders"`, disables 8 unrelated global MMO cronjobs (keeping `roomsForceUpdate` and `genInvaders`), and replaces per-tick hot-loop `BTreeMap<String>` / `BTreeSet` lookups with dense indexed arrays.
- **Multi-elite checkpoint warm-start**: `--warm-start data/ckpt.json` automatically expands `champion` (first, as initial `Sep-CMA-ES` mean) plus all unique `elites` into generation 1, while remaining compatible with single-genome JSON files.

## Setup

Link the local `krebs` checkout (ignored by git):

```bash
./scripts/link-krebs.sh
```

The script checks `KREBS_ROOT` first, then falls back to relative paths `../../krebs`, `../../../krebs`, and `../krebs`.

## Commands

For maximum native CPU throughput (with `[profile.release]` fat LTO + single codegen unit), prefix builds/runs with `RUSTFLAGS="-C target-cpu=native"`:

```bash
# Run unit & invariant tests (incl. factorization, resume/fork isolation, eco elites, blind firewall, <500-line gate)
RUSTFLAGS="-C target-cpu=native" cargo test --release

# 50,000-tick RCL 5 finish-line evolution with cached elite passthrough
RUSTFLAGS="-C target-cpu=native" cargo run --release -- evolve --world 1x1 --seeds 3,2,7,5,10,13 --warm-start data/v5-mendel-6seeds-g25.json --pop 64 --elites 12 --gens 20 --rungs 5000,15000,50000 --score-mode v5 --threads 10 --out data/v5-50k.json --checkpoint-out data/v5-50k-ckpt.json

# Evaluate one or more weight JSON files across seeds (blind seeds 11/19 require --allow-blind-seed)
cargo run --release -- eval --world 3x3 --seeds 3,2,7 --ticks 25000 --score-mode v5
cargo run --release -- eval --world 3x3 --seeds 3,2,7 --ticks 25000 --score-mode v4 --weights ../evo-v4/data/v4-128c-6seeds-g40.json

# Multi-generation evolution with 3-rung in-memory funnel, 4-bucket eco elites, and Sep-CMA-ES
cargo run --release -- evolve --world 1x1 --seeds 3,2,7 --pop 36 --elites 8 --gens 6 --rungs 4000,10000,25000 --score-mode v5 --threads 10 --out data/v5-run.json

# Seamless whole-pack warm-start from a previous checkpoint (loads champion + all unique elites into gen 1)
cargo run --release -- evolve --world 3x3 --seeds 3,2,7,5,10,13 --warm-start data/v5-m4-6seeds-g25-ckpt.json --pop 48 --elites 12 --gens 20 --rungs 4000,10000,25000 --score-mode v5 --threads 10 --out data/v5-mendel.json --checkpoint-out data/v5-mendel-ckpt.json

# Optional mid-game mother-fork screening followed by full 0->rung3 finalist confirmation
cargo run --release -- evolve --world 3x3 --seeds 3,2,7,5,10,13 --pop 48 --elites 12 --gens 20 --rungs 4000,10000,25000 --slice-ticks 9000 --score-mode v5 --threads 10 --out data/v5-slice.json --checkpoint-out data/v5-slice-ckpt.json

# Single-core benchmark (1x1 and 3x3 worlds)
cargo run --release -- bench-single --world both --seed 2 --ticks 10000
cargo run --release -- bench-single --world both --seed 2 --ticks 25000

# Multicore pool benchmark (6 seeds x 8 perturbed genomes = 48 games)
/usr/bin/time -l cargo run --release -- bench-pool --world 3x3 --ticks 10000

# Memory clone resume determinism check (0->4000 clone->10000 vs 0->10000)
cargo run --release -- bench-clone --world 3x3 --seed 2 --split 4000 --ticks 10000
```
