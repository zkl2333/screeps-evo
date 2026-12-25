# evo-rs

Pure Rust, V8-free direct-to-`krebs` simulation and neural benchmark skeleton for `evo-v4` (1,404-dim genome).

- **Zero V8 dependency**: depends only on `krebs` crates `util`, `pathfinder`, and `engine` (not `runtime` or `v8`).
- **Zero external crates.io dependencies**: compiles offline using only Rust `std` and `krebs`.
- **Single-process multicore pool**: uses `std::thread::scope` + `AtomicUsize` work queue.
- **Bit-exact in-memory clone resume**: forks `krebs::engine::world::World` via COW `Arc` snapshots and clones deterministic driver state.

## Setup

Link the local `krebs` checkout (ignored by git):

```bash
./scripts/link-krebs.sh
```

The script checks `KREBS_ROOT` first, then falls back to relative paths `../../krebs`, `../../../krebs`, and `../krebs`.

## Commands

```bash
# Run unit & invariant tests
cargo test --release

# Single-core benchmark (1x1 and 3x3 worlds)
cargo run --release -- bench-single --world both --seed 2 --ticks 10000
cargo run --release -- bench-single --world both --seed 2 --ticks 25000

# Multicore pool benchmark (6 seeds x 8 perturbed genomes = 48 games)
/usr/bin/time -l cargo run --release -- bench-pool --world 3x3 --ticks 10000

# Memory clone resume determinism check (0->4000 clone->10000 vs 0->10000)
cargo run --release -- bench-clone --world 3x3 --seed 2 --split 4000 --ticks 10000
```
