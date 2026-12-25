//! Counterexample regression suite for the 5 RCL-5 polish fixes:
//! 1. Lossless 9-organ block coverage & crossover integrity (no zeroed `OFF_SCALARS`).
//! 2. Zero-MOVE cross-room ban, spawn doorway unblocking + direction ordering, and same-tick `harvest + drop`.
//! 3. Remote hostile TTL expiry vs permanent `keeperLair` lock + anti-parasite `remote` / container `infra` buckets.
//! 4. Surgical 1-2 organ mutation isolation (bit-exact preservation of untouched >= 7 organs).

use crate::body::{crossover_organs, Rng};
use crate::cma_es::{generate_offspring, mutate_organs, SepCmaEs};
use crate::genome::{
    GenomeV4, OFF_EXTRA_SCALARS, OFF_SCALARS, OFF_SPAWN_B2, ORGAN_BLOCKS, TOTAL_WEIGHTS,
    V4_SCALAR_COUNT,
};
use crate::hands::{
    build_base_candidates, score_and_pick_foot, FootCandidate, HandCounters, SatInfo,
};
use crate::intents::DIRS8;
use crate::runtime::{EvalRunMetrics, SimRunner};
use crate::scoring::{
    compute_score, select_ecological_elites, CandidateEval, ScoreMode, SeedEvalResult,
};
use crate::sense::{cheb, read_room, update_world_intel, ObjInfo, RoomIntel};
use crate::supply::{compute_spawn_directions, find_spawn_park_tile, FieldContext};
use crate::world::{setup_world, SimWorld, WorldMode};
use engine::atom;
use engine::coll::{self, Write};
use engine::doc::{Obj, Val};
use engine::world::RoomIdx;
use std::collections::{BTreeMap, BTreeSet, HashMap};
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
    age_time: f64,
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
    obj.set(atom!("ageTime"), Val::Num(age_time));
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
    let carry_cap = (parts.iter().filter(|&&p| p == "carry").count() * 50) as f64;
    let mut store = Obj::new();
    if energy > 0.0 {
        store.set(atom!("energy"), Val::Num(energy));
    }
    obj.set(atom!("store"), Val::Obj(store));
    obj.set(atom!("storeCapacity"), Val::Num(carry_cap));
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Insert(obj)])
        .expect("insert creep");
}

fn insert_keeper_lair(sim: &mut SimWorld, id: &str, room: RoomIdx, x: u8, y: u8) {
    let rname = sim.world.meta.rooms[room as usize].name.clone();
    let mut obj = Obj::new();
    obj.set(atom!("_id"), Val::Str(id.into()));
    obj.set(atom!("type"), Val::Str("keeperLair".into()));
    obj.set(atom!("room"), Val::Str(rname.into()));
    obj.set(atom!("x"), Val::Num(x as f64));
    obj.set(atom!("y"), Val::Num(y as f64));
    coll::write(&mut sim.world, "rooms.objects", vec![Write::Insert(obj)])
        .expect("insert keeperLair");
}

fn open_tiles_around(sim: &SimWorld, room: RoomIdx, cx: u8, cy: u8, blocked: &BTreeSet<(u8, u8)>) -> Vec<(u8, u8, u32)> {
    let t = sim.world.terrain.get(room);
    let mut out = Vec::new();
    for &(dx, dy, code) in &DIRS8 {
        let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
        if !(1..=48).contains(&nx) || !(1..=48).contains(&ny) { continue; }
        let (ux, uy) = (nx as u8, ny as u8);
        if !t.is_wall(ux, uy) && !blocked.contains(&(ux, uy)) {
            out.push((ux, uy, code));
        }
    }
    out
}

/// Counterexample 1: 9-organ partition covers `0..TOTAL_WEIGHTS` with zero gaps/overlaps,
/// and 100 crossovers never zero out `OFF_SCALARS` (`1087..1093`) or any other index.
#[test]
fn counterexample_1_nine_organ_lossless_crossover() {
    let mut sorted = ORGAN_BLOCKS.to_vec();
    sorted.sort_by_key(|&(s, _)| s);
    let mut cur = 0usize;
    for &(start, len) in &sorted {
        assert!(len > 0, "organ block at {start} must be non-empty");
        assert_eq!(start, cur, "gap or overlap before block ({start}, {len}), expected {cur}");
        cur += len;
    }
    assert_eq!(cur, TOTAL_WEIGHTS, "ORGAN_BLOCKS must cover 0..{TOTAL_WEIGHTS}");
    assert!(
        ORGAN_BLOCKS.contains(&(OFF_SCALARS, V4_SCALAR_COUNT)),
        "ORGAN_BLOCKS must include OFF_SCALARS ({OFF_SCALARS}, {V4_SCALAR_COUNT})"
    );

    let a: Vec<f64> = (0..TOTAL_WEIGHTS).map(|i| 1.0 + i as f64 * 0.001).collect();
    let b: Vec<f64> = (0..TOTAL_WEIGHTS).map(|i| -2.0 - i as f64 * 0.001).collect();
    let mut rng = Rng::new(20261225);
    let (mut sc_from_a, mut sc_from_b) = (0usize, 0usize);
    for _ in 0..100 {
        let child = crossover_organs(&a, &b, &mut rng);
        assert_eq!(child.len(), TOTAL_WEIGHTS);
        for (i, &v) in child.iter().enumerate() {
            assert_ne!(v, 0.0, "crossover zeroed weight index {i}");
        }
        for &(start, len) in &ORGAN_BLOCKS {
            let sl = &child[start..start + len];
            let eq_a = sl == &a[start..start + len];
            let eq_b = sl == &b[start..start + len];
            assert!(eq_a || eq_b, "block {start}..{} corrupted during crossover", start + len);
            if start == OFF_SCALARS {
                if eq_a { sc_from_a += 1; } else { sc_from_b += 1; }
            }
        }
    }
    assert!(sc_from_a > 0 && sc_from_b > 0, "OFF_SCALARS must inherit from both parents: a={sc_from_a}, b={sc_from_b}");
}

/// Counterexample 2:
/// - 0-MOVE creeps never pick cross-room foot candidates.
/// - Spawn direction ordering puts unoccupied tiles strictly before creep-occupied tiles.
/// - Jobless 0-MOVE creep at spawn doorway (`cheb <= 1`) gets a same-room park tug candidate and is pulled clear.
/// - Real `krebs` sandbox allows same-tick `harvest + drop` with `drop_actions > 0` and `errors == 0`.
#[test]
fn counterexample_2_immobile_locks_and_same_tick_harvest_drop() {
    let pool = Pool::new(1);

    // (a) 0-MOVE cross-room ban
    let sim3 = setup_world(3, WorldMode::ThreeByThree, None, &pool).expect("setup 3x3");
    let home_r = sim3.room_idx;
    let adj_r = sim3.adj_rooms[0];
    let g = GenomeV4::decode(&vec![0.0; TOTAL_WEIGHTS]).expect("decode zero genome");
    let imm_creep = ObjInfo {
        id: "imm0".into(), room: home_r, room_name: "home".into(), kind: "creep".into(),
        x: 25, y: 25, energy: 0.0, cap: 0.0, hits: 300.0, hits_max: 300.0, progress: 0.0,
        progress_total: 0.0, level: 0, ttl: 1400.0, regen_ticks: 0.0, downgrade_ticks: 0.0,
        fatigue: 0.0, spawning: false, mine: true, owned_by_other: false, res_mine: false,
        res_other: false, res_ticks: 0.0, struct_type: "creep".into(),
        work: 3, carry: 0, move_p: 0, claim: 0, has_attack: false, owner_name: Some("u".into()),
    };
    let mk_src_cand = |id: &str, room: RoomIdx, x: u8, y: u8, slot: u16| FootCandidate {
        id: id.into(), ctype: 0, sub_kind: 0, room, x, y, src_x: x, src_y: y, range: 1,
        open_adj: 3, source_slot: slot, snap_conts: Vec::new(), has_free_adj_cont: false,
        is_container: false, supply_field: [0.5; 5],
        cand_h: g.precompute_foot_cand(0, 1.0, 1.0, &[0.5; 5]),
        claimed_denom: 3.0, feed_creep_idx: None, tug_passenger_idx: None, tug_goal: None,
    };
    let remote_only = vec![mk_src_cand("rem_src", adj_r, 25, 25, 0)];
    let sat1 = SatInfo::with_slots(2);
    let mut hc = HandCounters::default();
    let pick_none = score_and_pick_foot(
        &sim3, &imm_creep, 0, &remote_only, None, &g, None, false,
        &[0.0], &[0.0], 0.0, &HashMap::new(), &sat1, true, 300, 300, 0.0, &[false], &mut hc,
    );
    assert!(pick_none.is_none(), "0M creep must never pick a remote-room candidate: {pick_none:?}");
    let both = vec![mk_src_cand("rem_src", adj_r, 25, 25, 0), mk_src_cand("home_src", home_r, 10, 10, 1)];
    let pick_home = score_and_pick_foot(
        &sim3, &imm_creep, 0, &both, None, &g, None, false,
        &[0.0, 0.0], &[0.0, 0.0], 0.0, &HashMap::new(), &sat1, true, 300, 300, 0.0, &[false, false], &mut hc,
    ).expect("0M creep should pick home source");
    assert_eq!(pick_home.1, home_r, "0M creep must stay in home room");

    // (b) Spawn direction ordering + jobless 0M doorway unblocking in real krebs sandbox
    let mut sim_door = setup_world(2, WorldMode::OneByOne, None, &pool).expect("setup 1x1");
    let home = read_room(&sim_door, sim_door.room_idx);
    let sp = home.spawns[0].clone();
    let blocked_s: BTreeSet<(u8, u8)> = home.structs.iter().map(|s| (s.x, s.y)).collect();
    let sp_adj = open_tiles_around(&sim_door, sim_door.room_idx, sp.x, sp.y, &blocked_s);
    assert!(sp_adj.len() >= 2, "expected >= 2 open spawn-adjacent tiles");
    let tgt = home.sources[0].clone();
    let base_dirs = compute_spawn_directions(&sim_door, &sp, &home.structs, &[], (tgt.x, tgt.y));
    let first_code = base_dirs[0];
    let &(occ_x, occ_y, _) = sp_adj.iter().find(|&&(_, _, c)| c == first_code).expect("first dir tile");
    let mut blocker = imm_creep.clone();
    blocker.id = "blk".into(); blocker.room = sim_door.room_idx; blocker.x = occ_x; blocker.y = occ_y;
    let reordered = compute_spawn_directions(&sim_door, &sp, &home.structs, &[blocker], (tgt.x, tgt.y));
    assert_ne!(reordered[0], first_code, "occupied tile dir {first_code} must not rank first: {reordered:?}");
    assert_eq!(*reordered.last().unwrap(), first_code, "occupied tile dir {first_code} must move behind unoccupied dirs");

    // Fill every home source open tile with seated 6W miners so a new 3W 0C 0M at spawn doorway has no job.
    let door_r = sim_door.room_idx;
    let uid = sim_door.user_id.clone();
    let mut occupied_all: BTreeSet<(u8, u8)> = blocked_s.clone();
    occupied_all.insert((occ_x, occ_y));
    let mut seq = 0usize;
    for s in &home.sources {
        let mut src_blk = blocked_s.clone();
        src_blk.insert((s.x, s.y));
        for (sx, sy, _) in open_tiles_around(&sim_door, door_r, s.x, s.y, &src_blk) {
            if occupied_all.insert((sx, sy)) {
                seq += 1;
                insert_creep(&mut sim_door, &format!("sat_{seq}"), door_r, sx, sy, &uid, &["work"; 6], 0.0, 1500.0);
            }
        }
    }
    insert_creep(&mut sim_door, "door_imm", door_r, occ_x, occ_y, &uid, &["work", "work", "work"], 0.0, 1500.0);
    // Place a mobile tug adjacent to the doorway 0M (not blocking the park tile).
    let &(tug_x, tug_y, _) = sp_adj.iter().find(|&&(x, y, _)| (x, y) != (occ_x, occ_y) && cheb(x, y, occ_x, occ_y) <= 1)
        .or_else(|| sp_adj.iter().find(|&&(x, y, _)| (x, y) != (occ_x, occ_y)))
        .expect("tug start tile");
    insert_creep(&mut sim_door, "tug_helper", door_r, tug_x, tug_y, &uid, &["move", "move", "move", "move"], 0.0, 1500.0);

    let snap_before = read_room(&sim_door, sim_door.room_idx);
    let park = find_spawn_park_tile(&sim_door, &sp, &snap_before.structs, &snap_before.sources, &snap_before.creeps, &BTreeSet::new())
        .expect("expected valid park tile at cheb 2..=3");
    let pd = cheb(park.0, park.1, sp.x, sp.y);
    assert!((2..=3).contains(&pd), "park tile distance must be 2..=3, got {pd}");

    let mut w_tug = vec![0.0; TOTAL_WEIGHTS];
    w_tug[OFF_SPAWN_B2] = -5.0; // idle spawn
    w_tug[OFF_SCALARS + 5] = 6.0; // strong positive tug_priority_bias
    let mut runner_door = SimRunner::new(sim_door, GenomeV4::decode(&w_tug).expect("decode tug genome"));
    runner_door.spawn_relocated = true;
    runner_door.run_ticks(20);
    assert_eq!(runner_door.metrics.errors, 0);
    assert!(runner_door.metrics.pull_actions > 0, "expected pull_actions > 0 to clear spawn doorway");
    let after = read_room(&runner_door.sim, runner_door.sim.room_idx);
    let moved_imm = after.creeps.iter().find(|c| c.id == "door_imm").expect("door_imm alive");
    assert!(
        cheb(moved_imm.x, moved_imm.y, sp.x, sp.y) >= 2,
        "0M creep must be tugged away from spawn doorway (cheb >= 2), still at ({}, {}) vs spawn ({}, {})",
        moved_imm.x, moved_imm.y, sp.x, sp.y
    );

    // (c) Real krebs sandbox: same-tick harvest + drop for a miner carrying energy
    let mut sim_drop = setup_world(2, WorldMode::OneByOne, None, &pool).expect("setup drop sim");
    let home_d = read_room(&sim_drop, sim_drop.room_idx);
    let src = &home_d.sources[0];
    let mut sb = BTreeSet::new();
    sb.insert((src.x, src.y));
    let (mx, my, _) = open_tiles_around(&sim_drop, sim_drop.room_idx, src.x, src.y, &sb)[0];
    let drop_r = sim_drop.room_idx;
    let uid_d = sim_drop.user_id.clone();
    insert_creep(&mut sim_drop, "miner_drop", drop_r, mx, my, &uid_d, &["work", "work", "carry", "move"], 50.0, 1500.0);
    let mut w_drop = vec![0.0; TOTAL_WEIGHTS];
    w_drop[OFF_SPAWN_B2] = -5.0; // idle spawn
    w_drop[OFF_EXTRA_SCALARS + 3] = 5.0; // strong positive drop_action_bias
    w_drop[OFF_EXTRA_SCALARS + 5] = 4.0; // high take_exec_gate so miner does not immediately re-pickup
    let mut runner_drop = SimRunner::new(sim_drop, GenomeV4::decode(&w_drop).expect("decode drop genome"));
    runner_drop.spawn_relocated = true;
    runner_drop.run_ticks(3);
    assert_eq!(runner_drop.metrics.errors, 0);
    assert!(runner_drop.metrics.harvested_energy > 0.0, "miner must harvest energy");
    assert!(runner_drop.metrics.drop_actions > 0, "miner must execute same-tick harvest + drop");
    let after_d = read_room(&runner_drop.sim, runner_drop.sim.room_idx);
    assert!(
        after_d.drops.iter().any(|d| d.energy > 0.0),
        "expected dropped energy pile on the ground after same-tick harvest+drop"
    );
}

fn mock_eval(
    id: usize,
    rcl: u32,
    cap: i64,
    ext: usize,
    cont: usize,
    res: u64,
    rem_e: f64,
    fit: f64,
) -> CandidateEval {
    let seeds = [3u64, 2, 7]
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            let mut m = EvalRunMetrics::default();
            m.rcl = rcl;
            m.energy_cap = cap;
            m.ext_built = if i == 0 { ext } else { 0 };
            m.cont_built = if i == 0 { cont } else { 0 };
            m.reserve_actions = if i == 0 { res } else { 0 };
            m.remote_harvested_energy = if i == 0 { rem_e } else { 0.0 };
            let mut sc = compute_score(&m, 50_000, ScoreMode::V5);
            sc.fitness = fit;
            SeedEvalResult { seed: s, metrics: m, score: sc }
        })
        .collect();
    CandidateEval::summarize(id, format!("c{id}"), vec![0.0; 4], seeds)
}

/// Counterexample 3: temporary invader hostile lock expires after TTL while `keeperLair`
/// stays permanently locked; `remote` bucket rejects pure-CLAIM parasites in favor of real remote economy.
#[test]
fn counterexample_3_remote_intel_ttl_expiry_and_anti_parasite_bucket() {
    let pool = Pool::new(1);
    let mut sim = setup_world(3, WorldMode::ThreeByThree, None, &pool).expect("setup 3x3");
    assert!(sim.adj_rooms.len() >= 2, "expected >= 2 adjacent rooms");
    let adj_temp = sim.adj_rooms[0];
    let adj_lair = sim.adj_rooms[1];
    sim.world.time = 100;
    insert_creep(&mut sim, "invader_1", adj_temp, 25, 25, "Invader", &["attack", "move"], 0.0, 220.0);
    insert_keeper_lair(&mut sim, "lair_1", adj_lair, 20, 20);

    let mut intel: BTreeMap<RoomIdx, RoomIntel> = BTreeMap::new();
    let vis_both: BTreeSet<RoomIdx> = [adj_temp, adj_lair].into_iter().collect();
    update_world_intel(&sim, &mut intel, &vis_both, 100);
    assert!(!intel[&adj_temp].safe && !intel[&adj_temp].perm_unsafe && intel[&adj_temp].hostile_until == 220);
    assert!(!intel[&adj_lair].safe && intel[&adj_lair].perm_unsafe);

    // Lose vision in both rooms.
    let vis_none = BTreeSet::new();
    update_world_intel(&sim, &mut intel, &vis_none, 150);
    assert!(!intel[&adj_temp].safe, "adj_temp must still be unsafe at t0+50");
    assert!(!intel[&adj_lair].safe, "adj_lair must stay unsafe at t0+50");

    update_world_intel(&sim, &mut intel, &vis_none, 230);
    assert!(intel[&adj_temp].safe, "adj_temp must auto-unlock at t0+130 after TTL=120");
    assert!(!intel[&adj_lair].safe, "adj_lair must remain unsafe at t0+130");

    update_world_intel(&sim, &mut intel, &vis_none, 10_100);
    assert!(!intel[&adj_lair].safe, "keeperLair room must remain permanently unsafe even after 10,000 ticks");
    assert!(intel[&adj_temp].safe, "adj_temp must stay safe after 10,000 ticks");

    // Verify re-scout & remote candidates resume for adj_temp once unlocked and stale (>= 1500 ticks unseen).
    let g = GenomeV4::decode(&vec![0.0; TOTAL_WEIGHTS]).expect("decode");
    let fctx = FieldContext::build(sim.room_idx, None, &[], &[], &[], &[], &[]);
    let (cands, _) = build_base_candidates(
        sim.room_idx, &g, &[], &[], &[], &[], &[], &[], None, &[], &intel,
        &BTreeSet::from([sim.room_idx]), &BTreeSet::new(), &[], &fctx, 300, 300, 10_100,
    );
    let exp_id = format!("exp:{}", intel[&adj_temp].name);
    assert!(cands.iter().any(|c| c.id == exp_id), "stale unlocked remote room must emit re-scout candidate");
    assert!(cands.iter().all(|c| c.room != adj_lair), "keeperLair room must emit zero candidates");

    // Anti-parasite remote bucket: healthy remote miner beats pure-CLAIM parasite under tight quota (q_remote=1).
    let mut pop: Vec<CandidateEval> = (0..6)
        .map(|i| mock_eval(i, 3, 550, 5, 0, 0, 0.0, 200_000.0 - i as f64 * 100.0))
        .collect();
    pop.push(mock_eval(6, 2, 300, 0, 0, 15_000, 5_000.0, 20_000.0));   // pure-CLAIM parasite
    pop.push(mock_eval(7, 2, 300, 0, 0, 800, 120_000.0, 90_000.0));    // healthy remote economy
    let picks = select_ecological_elites(&pop, 6);
    let rem_picks: Vec<usize> = picks.iter().filter(|p| p.bucket == "remote").map(|p| p.index).collect();
    assert_eq!(rem_picks, vec![7], "healthy remote miner must beat pure-CLAIM parasite: {picks:?}");

    // Early container builder survives in infra bucket even before extensions are built.
    let mut pop_cont: Vec<CandidateEval> = (0..6)
        .map(|i| mock_eval(i, 3, 300, 0, 0, 0, 0.0, 200_000.0 - i as f64 * 100.0))
        .collect();
    pop_cont.push(mock_eval(6, 2, 300, 0, 2, 0, 0.0, 30_000.0)); // container infra seed
    let picks_cont = select_ecological_elites(&pop_cont, 6);
    let infra_picks: Vec<usize> = picks_cont.iter().filter(|p| p.bucket == "infra").map(|p| p.index).collect();
    assert_eq!(infra_picks, vec![6], "early container builder must survive in infra bucket: {picks_cont:?}");
}

/// Counterexample 4: surgical `"organ"` mutation modifies strictly 1-2 organ blocks
/// and preserves all remaining >= 7 organ blocks bit-for-bit.
#[test]
fn counterexample_4_single_organ_surgical_mutation_isolation() {
    let base: Vec<f64> = (0..TOTAL_WEIGHTS).map(|i| (i as f64 * 0.17).sin() * 2.5).collect();
    let cma = SepCmaEs::new(&base, 0.20);
    let mut rng = Rng::new(987654);
    let (mut one_block, mut two_blocks) = (0usize, 0usize);
    let mut touched_any = [false; 9];

    for _ in 0..150 {
        let child = mutate_organs(&cma, &base, &mut rng, 1.0);
        assert_eq!(child.len(), TOTAL_WEIGHTS);
        let mut changed_blocks = 0usize;
        for (bi, &(start, len)) in ORGAN_BLOCKS.iter().enumerate() {
            let block_changed = (start..start + len).any(|i| child[i].to_bits() != base[i].to_bits());
            if block_changed {
                changed_blocks += 1;
                touched_any[bi] = true;
            } else {
                for i in start..start + len {
                    assert_eq!(child[i].to_bits(), base[i].to_bits(), "untouched organ {bi} mutated at {i}");
                }
            }
        }
        assert!((1..=2).contains(&changed_blocks), "expected 1..=2 mutated blocks, got {changed_blocks}");
        if changed_blocks == 1 { one_block += 1; } else { two_blocks += 1; }
    }
    assert!(one_block > 0 && two_blocks > 0, "expected both 1-organ ({one_block}) and 2-organ ({two_blocks}) mutations");
    assert!(touched_any.iter().all(|&t| t), "all 9 organ blocks should be reachable: {touched_any:?}");

    // Also verify every "organ" offspring from generate_offspring honors the same 1..=2 block isolation against elites.
    let elites = vec![base.clone()];
    let kids = generate_offspring(&cma, &elites, 120, &mut rng);
    let mut organ_seen = 0usize;
    for (tag, kw) in &kids {
        if tag != "organ" { continue; }
        organ_seen += 1;
        let changed = ORGAN_BLOCKS.iter().filter(|&&(s, l)| (s..s + l).any(|i| kw[i].to_bits() != base[i].to_bits())).count();
        assert!((1..=2).contains(&changed), "generate_offspring organ child changed {changed} blocks");
    }
    assert!(organ_seen > 0, "expected organ offspring from generate_offspring");
}

/// Counterexample B: during `SpawnAction::Wait`, low-priority renew (`0 < s <= spawn_drive`)
/// cannot hijack the spawn or freeze `spawn_wait_ticks`, so reaching `patience_ticks` always spawns;
/// high-priority renew (`s > spawn_drive`) may preempt in `Wait` while still incrementing `spawn_wait_ticks`.
#[test]
fn counterexample_b_spawn_wait_renew_hijack_and_timer_progression() {
    let pool = Pool::new(1);
    let setup_wait_case = |renew_bias: f64| -> SimRunner {
        let mut sim = setup_world(3, WorldMode::OneByOne, None, &pool).expect("setup 1x1 seed 3");
        let (r, uid) = (sim.room_idx, sim.user_id.clone());
        let rname = sim.world.meta.rooms[r as usize].name.clone();
        let home = read_room(&sim, r);
        let sp = home.spawns[0].clone();
        let mut blk: BTreeSet<(u8, u8)> = home.structs.iter().map(|s| (s.x, s.y)).collect();
        for s in &home.sources { blk.insert((s.x, s.y)); }
        if let Some(c) = &home.ctrl { blk.insert((c.x, c.y)); }
        let sp_adj = open_tiles_around(&sim, r, sp.x, sp.y, &blk);
        let &(cx, cy, _) = sp_adj.iter().find(|&&(x, y, _)| home.sources.iter().all(|s| cheb(x, y, s.x, s.y) > 1)).unwrap_or(&sp_adj[0]);
        let &(ex, ey, _) = sp_adj.iter().find(|&&(x, y, _)| (x, y) != (cx, cy)).expect("2nd open tile");

        // 1 empty owned extension -> energy_cap = 350, energy_avail = 300.
        let mut ext = Obj::new();
        for (k, v) in [
            (atom!("_id"), Val::Str("ext_wait_1".into())), (atom!("type"), Val::Str("extension".into())),
            (atom!("room"), Val::Str(rname.into())), (atom!("user"), Val::Str(uid.as_str().into())),
            (atom!("x"), Val::Num(ex as f64)), (atom!("y"), Val::Num(ey as f64)),
            (atom!("hits"), Val::Num(1000.0)), (atom!("hitsMax"), Val::Num(1000.0)),
            (atom!("store"), Val::Obj(Obj::new())), (atom!("storeCapacity"), Val::Num(50.0)),
        ] { ext.set(k, v); }
        coll::write(&mut sim.world, "rooms.objects", vec![Write::Insert(ext)]).expect("insert ext");
        insert_creep(&mut sim, "aged_bystander", r, cx, cy, &uid, &["work", "carry", "move"], 0.0, 200.0);

        let mut w = vec![0.0; TOTAL_WEIGHTS];
        (w[OFF_SPAWN_B2], w[OFF_SPAWN_B2 + 1], w[OFF_SPAWN_B2 + 2], w[OFF_SPAWN_B2 + 3], w[OFF_SPAWN_B2 + 5]) = (2.0, 1.0, 1.0, 1.0, 10.0);
        (w[OFF_EXTRA_SCALARS], w[OFF_EXTRA_SCALARS + 2]) = (6.0, renew_bias);
        let mut g = GenomeV4::decode(&w).expect("decode wait genome");
        g.scalars.patience_ticks = 5;
        let mut runner = SimRunner::new(sim, g);
        runner.spawn_relocated = true;
        runner
    };

    // Part 1: low-priority renew (0.5 <= spawn_drive 2.0) must NOT hijack Wait; tick 6 spawns.
    let mut r_low = setup_wait_case(0.5);
    let init = read_room(&r_low.sim, r_low.sim.room_idx);
    assert_eq!((init.energy_cap, init.energy_avail), (350, 300));
    for t in 1..=5i64 {
        r_low.run_ticks(1);
        let snap = read_room(&r_low.sim, r_low.sim.room_idx);
        assert_eq!(r_low.mem.renew_actions, 0, "low-score renew hijacked Wait at tick {t}");
        assert_eq!(snap.energy_avail, 300, "Wait energy drained at tick {t}");
        assert_eq!(r_low.mem.spawn_wait_ticks, t, "spawn_wait_ticks must increment at tick {t}");
        assert_eq!(r_low.mem.seq, 0, "must stay in Wait before patience_ticks at tick {t}");
    }
    r_low.run_ticks(1);
    assert_eq!((r_low.metrics.errors, r_low.mem.seq, r_low.mem.spawn_wait_ticks), (0, 1, 0));

    // Part 2: high-priority renew (4.0 > spawn_drive 2.0) preempts Wait, yet wait timer still advances.
    let mut r_hi = setup_wait_case(4.0);
    for t in 1..=3i64 {
        r_hi.run_ticks(1);
        assert_eq!(r_hi.mem.renew_actions, t as u64, "high-score renew should run at tick {t}");
        assert_eq!(r_hi.mem.spawn_wait_ticks, t, "wait timer must still increment under renew at tick {t}");
    }
    assert_eq!(r_hi.metrics.errors, 0);
}
