//! Read-only multi-room 2D replay recorder (`evo-rs replay`).
//! Zero runtime strategy changes: steps `SimRunner::run_ticks(1)` and emits compact JSON.

use crate::evolve_io::{jnum, jopt_u64};
use crate::genome::{load_weights_from_json, GenomeV4};
use crate::runtime::SimRunner;
use crate::scoring::BLIND_SEEDS;
use crate::sense::read_room;
use crate::world::{setup_world, SimWorld, WorldMode};
use engine::atom;
use engine::doc::Val;
use engine::world::RoomIdx;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use util::json::Json;
use util::pool::Pool;

pub struct ReplayConfig {
    pub mode: WorldMode,
    pub seed: u64,
    pub max_ticks: u64,
    pub sample_every: u64,
    pub weights_path: String,
    pub allow_blind: bool,
    pub out_path: String,
}

#[inline]
fn ja(vals: &[f64]) -> Json {
    Json::Arr(vals.iter().map(|&v| Json::Num(v)).collect())
}

fn struct_type_code(s: &str) -> Option<u8> {
    match s {
        "spawn" => Some(0),
        "extension" => Some(1),
        "container" => Some(2),
        "storage" => Some(3),
        "road" => Some(4),
        "tower" => Some(5),
        _ => None,
    }
}

fn encode_terrain(sim: &SimWorld, room: RoomIdx) -> String {
    let t = sim.world.terrain.get(room);
    let mut s = String::with_capacity(2500);
    for y in 0..50u8 {
        for x in 0..50u8 {
            s.push(if t.is_wall(x, y) { '1' } else if t.is_swamp(x, y) { '2' } else { '0' });
        }
    }
    s
}

fn extract_mineral(sim: &SimWorld, room: RoomIdx) -> Json {
    for d in sim.world.rooms[room as usize].objects.iter() {
        if d.obj.get(atom!("type")).and_then(Val::as_str) == Some("mineral") {
            let x = d.obj.get(atom!("x")).and_then(Val::as_f64).unwrap_or(0.0);
            let y = d.obj.get(atom!("y")).and_then(Val::as_f64).unwrap_or(0.0);
            let mt = d.obj.get(atom!("mineralType")).and_then(Val::as_str).unwrap_or("?");
            return Json::Arr(vec![Json::Num(x), Json::Num(y), Json::Str(mt.into())]);
        }
    }
    Json::Null
}

fn extract_room_static(sim: &SimWorld, room: RoomIdx, is_home: bool) -> Json {
    let snap = read_room(sim, room);
    let sources = snap.sources.iter().map(|s| ja(&[s.x as f64, s.y as f64])).collect();
    let ctrl = snap.ctrl.as_ref().map_or(Json::Null, |c| ja(&[c.x as f64, c.y as f64]));
    let init_sp = if is_home { ja(&[sim.spawn_xy.0 as f64, sim.spawn_xy.1 as f64]) } else { Json::Null };
    let def_sp = if is_home { ja(&[sim.default_spawn_xy.0 as f64, sim.default_spawn_xy.1 as f64]) } else { Json::Null };
    Json::Obj(vec![
        ("name".into(), Json::Str(snap.room_name)),
        ("isHome".into(), Json::Bool(is_home)),
        ("terrain".into(), Json::Str(encode_terrain(sim, room))),
        ("sources".into(), Json::Arr(sources)),
        ("controller".into(), ctrl),
        ("mineral".into(), extract_mineral(sim, room)),
        ("initialSpawn".into(), init_sp),
        ("defaultSpawn".into(), def_sp),
    ])
}

fn encode_room_frame(sim: &SimWorld, room: RoomIdx) -> Json {
    let snap = read_room(sim, room);
    let mut structs = Vec::new();
    for s in &snap.structs {
        let Some(code) = struct_type_code(&s.struct_type) else { continue };
        if code == 4 {
            structs.push(ja(&[4.0, s.x as f64, s.y as f64]));
        } else {
            structs.push(ja(&[code as f64, s.x as f64, s.y as f64, s.energy.round(), s.cap.round()]));
        }
    }
    let mut sites = Vec::new();
    for si in &snap.sites {
        let Some(code) = struct_type_code(&si.struct_type) else { continue };
        let pct = if si.progress_total > 0.0 { (si.progress / si.progress_total * 100.0).round().clamp(0.0, 100.0) } else { 0.0 };
        sites.push(ja(&[code as f64, si.x as f64, si.y as f64, pct]));
    }
    let mut drop_map: BTreeMap<(u8, u8), f64> = BTreeMap::new();
    for d in snap.drops.iter().chain(snap.tombs.iter()) {
        if d.energy >= 1.0 { *drop_map.entry((d.x, d.y)).or_insert(0.0) += d.energy; }
    }
    let drops: Vec<Json> = drop_map.into_iter().map(|((x, y), e)| ja(&[x as f64, y as f64, e.round()])).collect();
    let creeps: Vec<Json> = snap.creeps.iter().filter(|c| !c.spawning).map(|c| {
        ja(&[c.x as f64, c.y as f64, c.work as f64, c.carry as f64, c.move_p as f64, c.claim as f64, c.energy.round(), c.cap.round()])
    }).collect();
    let hostiles: Vec<Json> = snap.hostiles.iter()
        .map(|h| ja(&[h.x as f64, h.y as f64, h.hits.round(), h.hits_max.round()]))
        .collect();
    let mut fields = vec![("s".into(), Json::Arr(structs)), ("c".into(), Json::Arr(creeps))];
    if !sites.is_empty() { fields.push(("cs".into(), Json::Arr(sites))); }
    if !drops.is_empty() { fields.push(("d".into(), Json::Arr(drops))); }
    if !hostiles.is_empty() { fields.push(("e".into(), Json::Arr(hostiles))); }
    Json::Obj(fields)
}

fn capture_frame(runner: &SimRunner, room_ids: &[RoomIdx]) -> Json {
    let m = &runner.metrics;
    let home = read_room(&runner.sim, runner.sim.room_idx);
    let g = ja(&[
        m.tick as f64, m.rcl as f64, m.progress.round(), m.cum_progress as f64,
        home.energy_avail as f64, m.energy_cap as f64, m.alive_creeps as f64,
        m.harvested_energy.round(), m.remote_harvested_energy.round(),
        m.delivered_spawn_energy.round(), m.drop_actions as f64, m.reserve_actions as f64,
    ]);
    let rooms = room_ids.iter().map(|&rid| encode_room_frame(&runner.sim, rid)).collect();
    Json::Obj(vec![("g".into(), g), ("r".into(), Json::Arr(rooms))])
}

fn make_event(tick: u64, kind: &str, label: String) -> Json {
    Json::Obj(vec![("tick".into(), Json::Num(tick as f64)), ("kind".into(), Json::Str(kind.into())), ("label".into(), Json::Str(label))])
}

pub fn record_replay_json(cfg: &ReplayConfig) -> Result<Json, String> {
    if !cfg.allow_blind && BLIND_SEEDS.contains(&cfg.seed) {
        return Err(format!("blind seed {} is blocked; pass --allow-blind-seed for read-only replay", cfg.seed));
    }
    let weights = load_weights_from_json(&cfg.weights_path)?;
    let genome = GenomeV4::decode(&weights)?;
    let pool = Pool::new(1);
    let sim = setup_world(cfg.seed, cfg.mode, None, &pool)?;
    let mut runner = SimRunner::new(sim, genome);
    let mut room_ids = vec![runner.sim.room_idx];
    room_ids.extend_from_slice(&runner.sim.adj_rooms);
    let sample_every = cfg.sample_every.max(1);

    let (mut events, mut frames) = (Vec::new(), Vec::new());
    let mut rooms_static: Option<Vec<Json>> = None;
    let mut last_sampled_tick: Option<u64> = None;
    let mut seen_rcl = [false; 6];
    let (mut seen_ext, mut seen_cont, mut seen_stor) = (false, false, false);

    for _ in 0..cfg.max_ticks {
        if runner.is_terminal() || runner.run_ticks(1) == 0 { break; }
        let t = runner.sim.world.time;
        if rooms_static.is_none() {
            if runner.sim.spawn_xy != runner.sim.default_spawn_xy {
                let ((ox, oy), (nx, ny)) = (runner.sim.default_spawn_xy, runner.sim.spawn_xy);
                events.push(make_event(t, "spawn_relocate", format!("母巢迁址 ({ox},{oy})→({nx},{ny})")));
            }
            rooms_static = Some(room_ids.iter().enumerate().map(|(i, &rid)| extract_room_static(&runner.sim, rid, i == 0)).collect());
        }
        let m = &runner.metrics;
        let mut milestone = false;
        for lvl in 2..=5u32 {
            if !seen_rcl[lvl as usize] && m.rcl >= lvl {
                seen_rcl[lvl as usize] = true;
                events.push(make_event(t, &format!("rcl{lvl}"), format!("升至 {lvl} 级")));
                milestone = true;
            }
        }
        if !seen_ext && m.ext_built > 0 { seen_ext = true; events.push(make_event(t, "first_ext", "首座扩展建成".into())); milestone = true; }
        if !seen_cont && m.cont_built > 0 { seen_cont = true; events.push(make_event(t, "first_cont", "首座容器建成".into())); milestone = true; }
        if !seen_stor && m.storage_built > 0 { seen_stor = true; events.push(make_event(t, "first_storage", "首座仓库建成".into())); milestone = true; }
        if t == 1 || t % sample_every == 0 || milestone {
            frames.push(capture_frame(&runner, &room_ids));
            last_sampled_tick = Some(t);
        }
    }
    runner.refresh_metrics();
    let final_t = runner.sim.world.time;
    if rooms_static.is_none() {
        rooms_static = Some(room_ids.iter().enumerate().map(|(i, &rid)| extract_room_static(&runner.sim, rid, i == 0)).collect());
    }
    if last_sampled_tick != Some(final_t) { frames.push(capture_frame(&runner, &room_ids)); }
    let m = &runner.metrics;
    let summary = Json::Obj(vec![
        ("tick".into(), Json::Num(m.tick as f64)), ("rcl".into(), Json::Num(m.rcl as f64)),
        ("cumProgress".into(), Json::Num(m.cum_progress as f64)),
        ("rcl2Tick".into(), jopt_u64(m.rcl2_tick)), ("rcl3Tick".into(), jopt_u64(m.rcl3_tick)),
        ("rcl4Tick".into(), jopt_u64(m.rcl4_tick)), ("rcl5Tick".into(), jopt_u64(m.rcl5_tick)),
        ("energyCap".into(), Json::Num(m.energy_cap as f64)),
        ("extBuilt".into(), Json::Num(m.ext_built as f64)), ("contBuilt".into(), Json::Num(m.cont_built as f64)),
        ("storageBuilt".into(), Json::Num(m.storage_built as f64)), ("roadsBuilt".into(), Json::Num(m.roads_built as f64)),
        ("totalSpawned".into(), Json::Num(m.total_spawned as f64)), ("zeroMoveSpawned".into(), Json::Num(m.zero_move_spawned as f64)),
        ("renewActions".into(), Json::Num(m.renew_actions as f64)), ("dropActions".into(), Json::Num(m.drop_actions as f64)),
        ("reserveActions".into(), Json::Num(m.reserve_actions as f64)),
        ("harvestedEnergy".into(), jnum(m.harvested_energy.round())),
        ("remoteHarvestedEnergy".into(), jnum(m.remote_harvested_energy.round())),
        ("deliveredSpawnEnergy".into(), jnum(m.delivered_spawn_energy.round())),
        ("errors".into(), Json::Num(m.errors as f64)),
    ]);
    Ok(Json::Obj(vec![
        ("world".into(), Json::Str(cfg.mode.as_str().into())), ("seed".into(), Json::Num(cfg.seed as f64)),
        ("maxTicks".into(), Json::Num(cfg.max_ticks as f64)), ("sampleEvery".into(), Json::Num(sample_every as f64)),
        ("rooms".into(), Json::Arr(rooms_static.unwrap_or_default())),
        ("events".into(), Json::Arr(events)), ("frames".into(), Json::Arr(frames)), ("summary".into(), summary),
    ]))
}

pub fn run_replay_cli(cfg: &ReplayConfig) -> Result<(), String> {
    let doc = record_replay_json(cfg)?;
    if let Some(parent) = Path::new(&cfg.out_path).parent() {
        if !parent.as_os_str().is_empty() { fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?; }
    }
    let body = doc.stringify();
    fs::write(&cfg.out_path, &body).map_err(|e| format!("write {}: {e}", cfg.out_path))?;
    let s = doc.get("summary");
    let gn = |k: &str| s.and_then(|o| o.get(k)).and_then(Json::as_f64).unwrap_or(0.0);
    let nf = doc.get("frames").and_then(Json::as_array).map_or(0, Vec::len);
    println!(
        "[replay] world={} seed={} frames={} bytes={} rcl={} cum={} r4={:?} r5={:?} cap={} ext={} cont={} stor={} remE={} err={} out={}",
        cfg.mode.as_str(), cfg.seed, nf, body.len(), gn("rcl") as u32, gn("cumProgress") as u64,
        s.and_then(|o| o.get("rcl4Tick")).and_then(Json::as_f64).map(|v| v as u64),
        s.and_then(|o| o.get("rcl5Tick")).and_then(Json::as_f64).map(|v| v as u64),
        gn("energyCap") as i64, gn("extBuilt") as usize, gn("contBuilt") as usize,
        gn("storageBuilt") as usize, gn("remoteHarvestedEnergy") as u64, gn("errors") as u64, cfg.out_path
    );
    Ok(())
}
