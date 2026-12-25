//! Counterexample regression suite for `CREEP_ACTIONS` timing alignment, buffer-container
//! anti-pingpong persistence, phenotype clone dedup, `"sprint"` niche, and `V5` RCL 4->5 slope.

use crate::evolve::merge_cached_and_new_finals;
use crate::genome::{
    unseal_dormant_biases, GenomeV4, OFF_DROP_MLP, OFF_EXTRA_SCALARS, OFF_FOOT_W1, OFF_FOOT_W2,
    OFF_GIVE_MLP, OFF_HAND_TAKE, OFF_HAND_TRANSFER, OFF_HAND_WORK, OFF_SPAWN_B2, TOTAL_WEIGHTS,
    V4_MLP_SIZE,
};
use crate::intents::DIRS8;
use crate::runtime::{EvalRunMetrics, SimRunner};
use crate::scoring::{
    compute_score, select_ecological_elites, CandidateEval, ScoreMode, SeedEvalResult,
};
use crate::sense::{cheb, read_room};
use crate::world::{setup_world, SimWorld, WorldMode};
use engine::atom;
use engine::coll::{self, Write};
use engine::doc::{Obj, Val};
use engine::world::RoomIdx;
use std::collections::BTreeSet;
use util::pool::Pool;

fn insert_creep(
    sim: &mut SimWorld,
    id: &str,
    room: RoomIdx,
    x: u8,
    y: u8,
    user: &str,
    parts: &[&str],
    energy: f64,
) {
    let rname = sim.world.meta.rooms[room as usize].name.clone();
    let mut obj = Obj::new();
    obj.set(atom!("_id"), Val::Str(id.into()));
    obj.set(atom!("type"), Val::Str("creep".into()));
    obj.set(atom!("name"), Val::Str(id.into()));
    obj.set(atom!("room"), Val::Str(rname.into()));
    obj.set(atom!("x"), Val::Num(x as f64));
    obj.set(atom!("y"), Val::Num(y as f64));
    obj.set(atom!("user"), Val::Str(user.into()));
    obj.set(atom!("spawning"), Val::Bool(false));
    obj.set(atom!("fatigue"), Val::Num(0.0));
    obj.set(atom!("ageTime"), Val::Num(1500.0));
    let body_arr: Vec<Val> = parts
        .iter()
        .map(|&pt| {
            let mut bp = Obj::new();
            bp.set(atom!("type"), Val::Str(pt.into()));
            bp.set(atom!("hits"), Val::Num(100.0));
            Val::Obj(bp)
        })
        .collect();
    let hits = (parts.len() * 100) as f64;
    obj.set(atom!("body"), Val::Arr(body_arr));
    obj.set(atom!("hits"), Val::Num(hits));
    obj.set(atom!("hitsMax"), Val::Num(hits));
    let cap = (parts.iter().filter(|&&p| p == "carry").count() * 50) as f64;
    let mut store = Obj::new();
    if energy > 0.0 {
        store.set(atom!("energy"), Val::Num(energy));
    }
    obj.set(atom!("store"), Val::Obj(store));
    obj.set(atom!("storeCapacity"), Val::Num(cap));
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Insert(obj)]).expect("insert creep");
}

fn insert_container(sim: &mut SimWorld, id: &str, room: RoomIdx, x: u8, y: u8, energy: f64) {
    let rname = sim.world.meta.rooms[room as usize].name.clone();
    let mut obj = Obj::new();
    obj.set(atom!("_id"), Val::Str(id.into()));
    obj.set(atom!("type"), Val::Str("container".into()));
    obj.set(atom!("room"), Val::Str(rname.into()));
    obj.set(atom!("x"), Val::Num(x as f64));
    obj.set(atom!("y"), Val::Num(y as f64));
    obj.set(atom!("hits"), Val::Num(250_000.0));
    obj.set(atom!("hitsMax"), Val::Num(250_000.0));
    obj.set(atom!("nextDecayTime"), Val::Num(5000.0));
    let mut store = Obj::new();
    if energy > 0.0 {
        store.set(atom!("energy"), Val::Num(energy));
    }
    obj.set(atom!("store"), Val::Obj(store));
    obj.set(atom!("storeCapacity"), Val::Num(2000.0));
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Insert(obj)])
        .expect("insert container");
}

fn insert_ext_site(sim: &mut SimWorld, id: &str, room: RoomIdx, x: u8, y: u8, user: &str) {
    let rname = sim.world.meta.rooms[room as usize].name.clone();
    let mut obj = Obj::new();
    obj.set(atom!("_id"), Val::Str(id.into()));
    obj.set(atom!("type"), Val::Str("constructionSite".into()));
    obj.set(atom!("structureType"), Val::Str("extension".into()));
    obj.set(atom!("room"), Val::Str(rname.into()));
    obj.set(atom!("x"), Val::Num(x as f64));
    obj.set(atom!("y"), Val::Num(y as f64));
    obj.set(atom!("user"), Val::Str(user.into()));
    obj.set(atom!("progress"), Val::Num(0.0));
    obj.set(atom!("progressTotal"), Val::Num(3000.0));
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Insert(obj)]).expect("insert site");
}

fn set_spawn_energy(sim: &mut SimWorld, energy: f64) {
    let r = sim.room_idx;
    let doc = sim.world.rooms[r as usize]
        .objects
        .iter()
        .find(|d| d.obj.get(atom!("type")).and_then(Val::as_str) == Some("spawn"))
        .expect("home spawn")
        .clone();
    let id: Box<str> = doc.id().as_str().into();
    let mut obj = doc.obj.clone();
    let mut store = Obj::new();
    store.set(atom!("energy"), Val::Num(energy));
    obj.set(atom!("store"), Val::Obj(store));
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Replace(id, obj)])
        .expect("set spawn energy");
}

fn open_adj(sim: &SimWorld, room: RoomIdx, cx: u8, cy: u8, blocked: &BTreeSet<(u8, u8)>) -> Vec<(u8, u8)> {
    let t = sim.world.terrain.get(room);
    let mut out = Vec::new();
    for &(dx, dy, _) in &DIRS8 {
        let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
        if !(2..=47).contains(&nx) || !(2..=47).contains(&ny) { continue; }
        let (ux, uy) = (nx as u8, ny as u8);
        if !t.is_wall(ux, uy) && !blocked.contains(&(ux, uy)) {
            out.push((ux, uy));
        }
    }
    out
}

/// Counterexample 1: empty hauler never emits phantom `#2 transfer` stealing `rem_need`,
/// while full hauler executes legal same-tick `#2 transfer(50)` + `#3 withdraw(50)` relay.
#[test]
fn counterexample_1_same_tick_relay_and_no_phantom_transfer() {
    let pool = Pool::new(1);
    let mut sim = setup_world(2, WorldMode::OneByOne, None, &pool).expect("setup 1x1");
    set_spawn_energy(&mut sim, 100.0);
    let r = sim.room_idx;
    let uid = sim.user_id.clone();
    let home = read_room(&sim, r);
    let sp = home.spawns[0].clone();
    let mut blocked: BTreeSet<(u8, u8)> = home.structs.iter().map(|s| (s.x, s.y)).collect();
    for s in &home.sources { blocked.insert((s.x, s.y)); }
    if let Some(c) = &home.ctrl { blocked.insert((c.x, c.y)); }

    let sp_adj = open_adj(&sim, r, sp.x, sp.y, &blocked);
    let (cont_xy, e_xy, f_xy) = sp_adj
        .iter()
        .find_map(|&(cx, cy)| {
            let common: Vec<(u8, u8)> = sp_adj
                .iter()
                .copied()
                .filter(|&(x, y)| (x, y) != (cx, cy) && cheb(x, y, cx, cy) <= 1)
                .collect();
            if common.len() >= 2 { Some(((cx, cy), common[0], common[1])) } else { None }
        })
        .expect("spawn-container layout with 2 shared adjacent tiles");

    insert_container(&mut sim, "cont_relay", r, cont_xy.0, cont_xy.1, 200.0);
    // Put empty hauler BEFORE full hauler to exercise the worst-case order.
    insert_creep(&mut sim, "c_empty", r, e_xy.0, e_xy.1, &uid, &["carry", "move"], 0.0);
    insert_creep(&mut sim, "c_full", r, f_xy.0, f_xy.1, &uid, &["carry", "move"], 50.0);

    let mut w = vec![0.0; TOTAL_WEIGHTS];
    w[OFF_SPAWN_B2] = -5.0; // idle spawn
    w[OFF_HAND_TRANSFER] = 5.0; // prefer spawn/extension transfer
    w[OFF_HAND_TAKE + 2] = 2.0; // prefer container withdraw
    w[OFF_EXTRA_SCALARS + 3] = -6.0; // no drop
    w[OFF_EXTRA_SCALARS + 5] = -6.0; // take gate open
    let mut runner = SimRunner::new(sim, GenomeV4::decode(&w).expect("decode"));
    runner.spawn_relocated = true;
    runner.run_ticks(1);

    assert_eq!(runner.metrics.errors, 0);
    assert!(
        (runner.metrics.delivered_spawn_energy - 50.0).abs() < 1e-6,
        "expected delivered_spawn_energy == 50.0 (zero phantom transfer), got {}",
        runner.metrics.delivered_spawn_energy
    );
    let after = read_room(&runner.sim, r);
    let sp_after = after.spawns.first().expect("spawn");
    let cont_after = after.structs.iter().find(|s| s.id == "cont_relay").expect("container");
    let empty_after = after.creeps.iter().find(|c| c.id == "c_empty").expect("c_empty");
    let full_after = after.creeps.iter().find(|c| c.id == "c_full").expect("c_full");
    assert!(sp_after.energy >= 150.0, "spawn energy should reach >= 150, got {}", sp_after.energy);
    assert_eq!(empty_after.energy, 50.0, "c_empty should withdraw 50");
    assert_eq!(full_after.energy, 50.0, "c_full should transfer 50 and withdraw 50 in 1 tick");
    assert_eq!(cont_after.energy, 100.0, "container should drop 200 -> 100, got {}", cont_after.energy);
}

/// Counterexample 2: builder reserves `#12 build` energy before `#2 transfer` so transferring
/// surplus energy to a peer never starves its own same-tick build intent.
#[test]
fn counterexample_2_builder_work_reserve_not_cannibalized_by_transfer() {
    let pool = Pool::new(1);
    let mut sim = setup_world(2, WorldMode::OneByOne, None, &pool).expect("setup 1x1");
    let r = sim.room_idx;
    let uid = sim.user_id.clone();
    let home = read_room(&sim, r);
    let sp = home.spawns[0].clone();
    let ctrl = home.ctrl.clone().expect("ctrl");
    let t = sim.world.terrain.get(r);

    let mut chosen = None;
    'outer: for sy in 6..=43u8 {
        for sx in 6..=43u8 {
            if t.is_wall(sx, sy) || cheb(sx, sy, sp.x, sp.y) <= 4 || cheb(sx, sy, ctrl.x, ctrl.y) <= 5 {
                continue;
            }
            if home.sources.iter().any(|s| cheb(sx, sy, s.x, s.y) <= 4) { continue; }
            let mut blk = BTreeSet::new();
            blk.insert((sx, sy));
            let ring = open_adj(&sim, r, sx, sy, &blk);
            for (i, &(bx, by)) in ring.iter().enumerate() {
                for &(px, py) in ring.iter().skip(i + 1) {
                    if cheb(bx, by, px, py) <= 1 {
                        chosen = Some(((sx, sy), (bx, by), (px, py)));
                        break 'outer;
                    }
                }
            }
        }
    }
    let ((sx, sy), (bx, by), (px, py)) = chosen.expect("open site + 2 adjacent builder tiles");
    insert_ext_site(&mut sim, "site_ext_1", r, sx, sy, &uid);
    insert_creep(&mut sim, "builder", r, bx, by, &uid, &["work", "work", "carry", "move"], 50.0);
    insert_creep(&mut sim, "peer", r, px, py, &uid, &["work", "carry", "move"], 0.0);

    let mut w = vec![0.0; TOTAL_WEIGHTS];
    w[OFF_SPAWN_B2] = -5.0; // idle spawn
    w[OFF_HAND_WORK + 4] = 5.0; // strongly prefer build (action 1)
    w[OFF_HAND_TRANSFER + 3] = 5.0; // strongly prefer transfer to peer creep
    w[OFF_EXTRA_SCALARS + 3] = -6.0; // no drop
    let mut runner = SimRunner::new(sim, GenomeV4::decode(&w).expect("decode"));
    runner.spawn_relocated = true;
    runner.run_ticks(1);

    assert_eq!(runner.metrics.errors, 0);
    let after = read_room(&runner.sim, r);
    let site_after = after.sites.iter().find(|s| s.id == "site_ext_1").expect("site");
    let b_after = after.creeps.iter().find(|c| c.id == "builder").expect("builder");
    let p_after = after.creeps.iter().find(|c| c.id == "peer").expect("peer");
    assert!(
        site_after.progress >= 10.0,
        "builder must preserve >= 10 build progress (got {})",
        site_after.progress
    );
    assert_eq!(b_after.energy, 0.0, "builder should spend 10 building and transfer 40");
    assert!(p_after.energy <= 40.0, "peer must receive <= 40 surplus, got {}", p_after.energy);
}

/// Counterexample 3: solo upgrader next to a controller buffer container never re-deposits
/// leftover energy back into the same container across ticks (zero pingpong).
#[test]
fn counterexample_3_buffer_container_no_withdraw_deposit_pingpong() {
    let pool = Pool::new(1);
    let mut sim = setup_world(2, WorldMode::OneByOne, None, &pool).expect("setup 1x1");
    let r = sim.room_idx;
    let uid = sim.user_id.clone();
    let home = read_room(&sim, r);
    let sp = home.spawns[0].clone();
    let ctrl = home.ctrl.clone().expect("ctrl");
    let t = sim.world.terrain.get(r);
    let mut blocked: BTreeSet<(u8, u8)> = home.structs.iter().map(|s| (s.x, s.y)).collect();
    blocked.insert((ctrl.x, ctrl.y));
    for s in &home.sources { blocked.insert((s.x, s.y)); }

    let mut layout = None;
    'find: for dy in -2..=2i32 {
        for dx in -2..=2i32 {
            let (cx, cy) = (ctrl.x as i32 + dx, ctrl.y as i32 + dy);
            if !(2..=47).contains(&cx) || !(2..=47).contains(&cy) { continue; }
            let (cx, cy) = (cx as u8, cy as u8);
            if t.is_wall(cx, cy) || blocked.contains(&(cx, cy)) || cheb(cx, cy, sp.x, sp.y) <= 2 { continue; }
            if home.sources.iter().any(|s| cheb(cx, cy, s.x, s.y) <= 2) { continue; }
            let mut b2 = blocked.clone();
            b2.insert((cx, cy));
            for (ux, uy) in open_adj(&sim, r, cx, cy, &b2) {
                if cheb(ux, uy, ctrl.x, ctrl.y) <= 3 && cheb(ux, uy, sp.x, sp.y) > 1
                    && home.sources.iter().all(|s| cheb(ux, uy, s.x, s.y) > 1)
                {
                    layout = Some(((cx, cy), (ux, uy)));
                    break 'find;
                }
            }
        }
    }
    let ((cx, cy), (ux, uy)) = layout.expect("buffer container + upgrader layout near controller");
    insert_container(&mut sim, "ctrl_buf", r, cx, cy, 500.0);
    insert_creep(&mut sim, "upgrader", r, ux, uy, &uid, &["work", "work", "carry", "carry", "move", "move"], 0.0);

    let mut w = vec![0.0; TOTAL_WEIGHTS];
    w[OFF_SPAWN_B2] = -5.0; // idle spawn
    w[OFF_HAND_WORK + 12] = 5.0; // strongly prefer upgradeController (action 3)
    w[OFF_HAND_TAKE + 2] = 2.0; // prefer taking from buffer container
    w[OFF_GIVE_MLP + V4_MLP_SIZE - 1] = -2.5; // realistic negative give_mlp bias (relative argmax)
    w[OFF_FOOT_W1 + 10] = 5.0; // foot prefers controller (ctype=4 -> feat 10) so upgrader stays in range
    w[OFF_FOOT_W2] = 5.0;
    w[OFF_EXTRA_SCALARS + 3] = -6.0; // no drop
    w[OFF_EXTRA_SCALARS + 5] = -6.0; // take gate open

    let init_prog = ctrl.progress;
    let mut runner = SimRunner::new(sim, GenomeV4::decode(&w).expect("decode"));
    runner.spawn_relocated = true;
    let mut prev_cont_e = 500.0;
    for _ in 0..10 {
        runner.run_ticks(1);
        let snap = read_room(&runner.sim, r);
        let ce = snap.structs.iter().find(|s| s.id == "ctrl_buf").expect("buf").energy;
        assert!(ce <= prev_cont_e, "container energy increased {prev_cont_e} -> {ce} (pingpong deposit!)");
        prev_cont_e = ce;
    }

    assert_eq!(runner.metrics.errors, 0);
    let after = read_room(&runner.sim, r);
    let delta_prog = after.ctrl.expect("ctrl").progress - init_prog;
    let cont_e = after.structs.iter().find(|s| s.id == "ctrl_buf").expect("buf").energy;
    let up_e = after.creeps.iter().find(|c| c.id == "upgrader").expect("upgrader").energy;
    assert!(delta_prog >= 18.0, "expected >= 18 upgrade progress in 10 ticks, got {delta_prog}");
    assert!(
        (cont_e + up_e - (500.0 - delta_prog)).abs() < 1e-6,
        "energy conservation violated: cont={cont_e} up={up_e} delta_prog={delta_prog}"
    );
}

fn make_cand(id: usize, w: Vec<f64>, rcl: u32, cums: [u64; 3], hash: u64, fits: [f64; 3]) -> CandidateEval {
    let seeds = [3u64, 2, 7]
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            let mut m = EvalRunMetrics::default();
            m.rcl = if i == 0 { rcl } else { rcl.min(3) };
            m.cum_progress = cums[i];
            m.state_hash = hash.wrapping_add(i as u64);
            m.energy_cap = 300;
            let mut sc = compute_score(&m, 50_000, ScoreMode::V5);
            sc.fitness = fits[i];
            SeedEvalResult { seed: s, metrics: m, score: sc }
        })
        .collect();
    CandidateEval::summarize(id, format!("cand{id}"), w, seeds)
}

/// Counterexample 4: phenotype dedup stops dormant-weight clones from dominating elite/merge pools,
/// `"sprint"` preserves high single-seed peak progress spearhead, `V5` is strictly monotonic across
/// RCL 4->5 boundary, and `unseal_dormant_biases` touches only `ex[3]` & `ex[4]` (never `ex[5]`).
#[test]
fn counterexample_4_phenotype_dedup_sprint_niche_and_v5_rcl5_slope() {
    // 4 clones differing only in dormant OFF_DROP_MLP weights, identical phenotype_key().
    let mut clones: Vec<CandidateEval> = (0..4)
        .map(|k| {
            let mut w = vec![0.0; TOTAL_WEIGHTS];
            w[OFF_DROP_MLP + k] = 0.25 * (k + 1) as f64;
            make_cand(k, w, 3, [200_000; 3], 0xDEAD_BEEF, [250_000.0; 3])
        })
        .collect();

    // merge_cached_and_new_finals must reject clones[1..4] against cached clones[0].
    let mut unique_new_w = vec![0.0; TOTAL_WEIGHTS];
    unique_new_w[0] = 1.0;
    let unique_new = make_cand(99, unique_new_w, 3, [190_000; 3], 0xCAFE_0001, [240_000.0; 3]);
    let merged = merge_cached_and_new_finals(
        &clones[..1],
        vec![clones[1].clone(), clones[2].clone(), clones[3].clone(), unique_new],
    );
    assert_eq!(merged.len(), 2, "merge must drop all 3 phenotype clones: len={}", merged.len());

    // Build pool: 4 high-fitness clones + 12 distinct normals + 1 low-mean 480k sprint spearhead.
    let mut pool = Vec::new();
    pool.append(&mut clones);
    for i in 0..12usize {
        let mut w = vec![0.0; TOTAL_WEIGHTS];
        w[i] = 0.5;
        let fit = 220_000.0 - i as f64 * 1_000.0;
        pool.push(make_cand(4 + i, w, 3, [160_000 - i as u64 * 100; 3], 1000 + i as u64 * 17, [fit; 3]));
    }
    let sprint_idx = pool.len();
    let mut w_sprint = vec![0.0; TOTAL_WEIGHTS];
    w_sprint[42] = 1.5;
    pool.push(make_cand(
        sprint_idx,
        w_sprint,
        4,
        [480_000, 25_000, 25_000],
        0x5914_7777,
        [480_000.0, 25_000.0, 25_000.0],
    ));

    let picks = select_ecological_elites(&pool, 12);
    assert_eq!(picks.len(), 12);
    let clone_picks = picks.iter().filter(|p| p.index < 4).count();
    assert_eq!(clone_picks, 1, "at most 1 of 4 phenotype clones may occupy elite slots: {picks:?}");
    let sprint_pick = picks.iter().find(|p| p.index == sprint_idx);
    assert!(
        sprint_pick.is_some_and(|p| p.bucket == "sprint"),
        "480k sprint spearhead must be preserved in 'sprint' bucket: {picks:?}"
    );

    // V5 monotonicity around RCL 5 (585,200) boundary at max_ticks = 50,000.
    let m4 = EvalRunMetrics {
        rcl: 4, cum_progress: 585_199, rcl2_tick: Some(3000), rcl3_tick: Some(12_000),
        rcl4_tick: Some(25_000), rcl5_tick: None, ..Default::default()
    };
    let m5_50k = EvalRunMetrics {
        rcl: 5, cum_progress: 585_200, rcl2_tick: Some(3000), rcl3_tick: Some(12_000),
        rcl4_tick: Some(25_000), rcl5_tick: Some(50_000), ..Default::default()
    };
    let m5_49999 = EvalRunMetrics {
        rcl: 5, cum_progress: 585_200, rcl2_tick: Some(3000), rcl3_tick: Some(12_000),
        rcl4_tick: Some(25_000), rcl5_tick: Some(49_999), ..Default::default()
    };
    let s4 = compute_score(&m4, 50_000, ScoreMode::V5);
    let s5_50k = compute_score(&m5_50k, 50_000, ScoreMode::V5);
    let s5_49999 = compute_score(&m5_49999, 50_000, ScoreMode::V5);
    assert!(s4.score < s5_50k.score, "RCL 4 585,199 ({}) must be < RCL 5 @50k ({})", s4.score, s5_50k.score);
    assert!(s5_50k.score < s5_49999.score, "RCL 5 @50k ({}) must be < RCL 5 @49,999 ({})", s5_50k.score, s5_49999.score);

    // unseal_dormant_biases unseals only ex[3] and ex[4] (< -2.0 -> -0.35), never ex[5] or others.
    let mut w_seal = vec![-6.0; TOTAL_WEIGHTS];
    w_seal[OFF_EXTRA_SCALARS] = -4.0;
    w_seal[OFF_EXTRA_SCALARS + 3] = -6.0;
    w_seal[OFF_EXTRA_SCALARS + 4] = -3.2;
    w_seal[OFF_EXTRA_SCALARS + 5] = -6.0;
    unseal_dormant_biases(&mut w_seal);
    assert_eq!(w_seal[OFF_EXTRA_SCALARS + 3], -0.35);
    assert_eq!(w_seal[OFF_EXTRA_SCALARS + 4], -0.35);
    assert_eq!(w_seal[OFF_EXTRA_SCALARS + 5], -6.0, "ex[5] take_exec_gate must never be touched");
    assert_eq!(w_seal[OFF_EXTRA_SCALARS], -4.0, "ex[0] must never be touched");

    let mut w_active = vec![0.0; TOTAL_WEIGHTS];
    w_active[OFF_EXTRA_SCALARS + 3] = -1.5;
    w_active[OFF_EXTRA_SCALARS + 4] = 0.2;
    unseal_dormant_biases(&mut w_active);
    assert_eq!(w_active[OFF_EXTRA_SCALARS + 3], -1.5);
    assert_eq!(w_active[OFF_EXTRA_SCALARS + 4], 0.2);
}

/// Counterexample A: RCL 2 9M empty-digging remote parasite is blocked from `remote` bucket
/// (and excluded from all elites) while healthy multi-remote RCL 4 candidate wins `remote`.
#[test]
fn counterexample_a_remote_bucket_blocks_rcl2_empty_dig_parasite() {
    let mk_cand = |id: usize, rcl: u32, fit: f64, cum: u64, deliv: f64, rem_e: f64| {
        let seeds = [3u64, 2, 7]
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let mut m = EvalRunMetrics::default();
                m.rcl = rcl;
                m.energy_cap = if rcl >= 4 { 1_300 } else { 300 };
                m.ext_built = if rcl >= 4 && i == 0 { 20 } else { 0 };
                m.cum_progress = cum;
                m.delivered_spawn_energy = deliv;
                m.remote_harvested_energy = if i == 0 { rem_e } else { 0.0 };
                m.state_hash = (id as u64 + 1).wrapping_mul(1000) + i as u64;
                let mut sc = compute_score(&m, 50_000, ScoreMode::V5);
                sc.fitness = fit;
                SeedEvalResult { seed: s, metrics: m, score: sc }
            })
            .collect();
        CandidateEval::summarize(id, format!("p{id}"), vec![0.0; 4], seeds)
    };
    let mut pop: Vec<CandidateEval> = (0..14)
        .map(|i| mk_cand(i, 4, 1_200_000.0 - i as f64 * 10_000.0, 420_000 - i as u64 * 2_000, 350_000.0, 0.0))
        .collect();
    let parasite_idx = pop.len();
    pop.push(mk_cand(parasite_idx, 2, 45_000.0, 9_500, 20_000.0, 9_000_000.0));
    let healthy_idx = pop.len();
    pop.push(mk_cand(healthy_idx, 4, 950_000.0, 350_000, 300_000.0, 1_400_000.0));

    let picks = select_ecological_elites(&pop, 12);
    assert_eq!(picks.len(), 12);
    let rem_picks: Vec<usize> = picks.iter().filter(|p| p.bucket == "remote").map(|p| p.index).collect();
    assert_eq!(rem_picks, vec![healthy_idx], "remote bucket must pick healthy multi-remote candidate: {picks:?}");
    assert!(
        picks.iter().all(|p| p.index != parasite_idx),
        "RCL 2 empty-dig parasite must never appear in any elite slot: {picks:?}"
    );
}
