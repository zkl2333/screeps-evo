//! 提取结构化房间状态快照 $S_t$ 与物理指标，供观测编码和逐帧回放校验使用。

use crate::world::{cumulative_rcl_energy, BotContext};
use engine::constants::{self as C, StructureType};
use engine::doc::{Atom, Obj, Val};
use std::str::FromStr;
use util::json::Json;

fn get_str(o: &Obj, k: &str) -> Option<String> {
    o.get(Atom::intern(k)).and_then(Val::as_str).map(str::to_string)
}

fn get_f64(o: &Obj, k: &str) -> Option<f64> {
    o.get(Atom::intern(k)).and_then(Val::as_f64)
}

fn get_bool(o: &Obj, k: &str) -> bool {
    matches!(o.get(Atom::intern(k)), Some(Val::Bool(true)))
}

fn get_store_num(o: &Obj, field: &str, res: &str) -> u64 {
    o.get(Atom::intern(field))
        .and_then(Val::as_obj)
        .and_then(|s| s.get(Atom::intern(res)))
        .and_then(Val::as_f64)
        .unwrap_or(0.0)
        .max(0.0) as u64
}

fn get_energy(o: &Obj) -> u64 {
    get_store_num(o, "store", "energy")
}

fn get_energy_capacity(o: &Obj) -> u64 {
    let from_res = get_store_num(o, "storeCapacityResource", "energy");
    if from_res > 0 {
        return from_res;
    }
    get_f64(o, "storeCapacity").unwrap_or(0.0).max(0.0) as u64
}

pub fn terrain_db_string(ctx: &BotContext) -> String {
    ctx.world.terrain.get(ctx.room_idx).to_db_string()
}

#[allow(dead_code)]
pub struct RoomMetrics {
    pub tick: u64,
    pub rcl: u32,
    pub ctrl_progress: u64,
    pub ctrl_cumulative: u64,
    pub energy_available: u64,
    pub energy_capacity: u64,
    pub structure_energy_total: u64,
    pub alive_work_parts: u64,
    pub creep_count: usize,
    pub site_count: usize,
    pub structure_count: usize,
}

fn is_active_structure(kind: &str, rcl: u32, same_type_count: usize, max_by_rcl: u32) -> bool {
    let _ = kind;
    rcl >= 1 && same_type_count <= max_by_rcl as usize
}

/// 为首名玩家所在房间提取确定性结构化快照 $S_t$ 及轻量汇总指标。
pub fn extract_snapshot(ctx: &BotContext) -> (Json, RoomMetrics) {
    let t = ctx.world.time;
    let snap = &ctx.world.rooms[ctx.room_idx as usize];
    let owner = ctx.user_id.as_str();

    let mut ctrl_level = 0u32;
    let mut ctrl_progress = 0u64;
    let mut ctrl_json = Json::Null;

    let mut creeps: Vec<(String, Json)> = Vec::new();
    let mut structures: Vec<(String, Json)> = Vec::new();
    let mut sites: Vec<(String, Json)> = Vec::new();
    let mut resources: Vec<(String, Json)> = Vec::new();
    let mut tombstones: Vec<(String, Json)> = Vec::new();
    let mut ruins: Vec<(String, Json)> = Vec::new();
    let mut sources: Vec<(String, Json)> = Vec::new();
    let mut minerals: Vec<(String, Json)> = Vec::new();

    let mut spawn_exts: Vec<(String, String, u64, u64)> = Vec::new();
    let mut structure_energy_total = 0u64;
    let mut alive_work_parts = 0u64;

    for d in snap.objects.iter() {
        let o = &d.obj;
        let id = d.id().as_str().to_string();
        let Some(kind) = get_str(o, "type") else { continue };
        let x = get_f64(o, "x").unwrap_or(0.0) as i32;
        let y = get_f64(o, "y").unwrap_or(0.0) as i32;
        let user = get_str(o, "user");
        let is_mine = user.as_deref() == Some(owner);

        match kind.as_str() {
            "controller" => {
                ctrl_level = get_f64(o, "level").unwrap_or(0.0) as u32;
                ctrl_progress = get_f64(o, "progress").unwrap_or(0.0) as u64;
                let progress_total = C::CONTROLLER_LEVELS
                    .get(ctrl_level as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(0) as u64;
                let downgrade = get_f64(o, "downgradeTime").map(|v| Json::Num(v)).unwrap_or(Json::Null);
                let safe_mode = get_f64(o, "safeMode").map(|v| Json::Num(v)).unwrap_or(Json::Null);
                ctrl_json = Json::Obj(vec![
                    ("id".into(), Json::Str(id)),
                    ("x".into(), Json::Num(x as f64)),
                    ("y".into(), Json::Num(y as f64)),
                    ("user".into(), user.map(Json::Str).unwrap_or(Json::Null)),
                    ("level".into(), Json::Num(ctrl_level as f64)),
                    ("progress".into(), Json::Num(ctrl_progress as f64)),
                    ("progressTotal".into(), Json::Num(progress_total as f64)),
                    ("downgradeTime".into(), downgrade),
                    ("safeMode".into(), safe_mode),
                ]);
            }
            "creep" => {
                let hits = get_f64(o, "hits").unwrap_or(0.0) as u64;
                let hits_max = get_f64(o, "hitsMax").unwrap_or(0.0) as u64;
                let energy = get_energy(o);
                let cap = get_energy_capacity(o);
                let fatigue = get_f64(o, "fatigue").unwrap_or(0.0) as u64;
                let spawning = get_bool(o, "spawning");
                let age_time = get_f64(o, "ageTime");
                let ttl = age_time.map(|at| ((at - t as f64).max(0.0)) as u64);
                let name = get_str(o, "name").unwrap_or_default();
                let mut body_arr = Vec::new();
                if let Some(Val::Arr(parts)) = o.get(Atom::intern("body")) {
                    for p in parts {
                        if let Some(po) = p.as_obj() {
                            let pt = get_str(po, "type").unwrap_or_default();
                            let ph = get_f64(po, "hits").unwrap_or(0.0) as u64;
                            if is_mine && !spawning && ph > 0 && pt == "work" {
                                alive_work_parts += 1;
                            }
                            body_arr.push(Json::Obj(vec![
                                ("type".into(), Json::Str(pt)),
                                ("hits".into(), Json::Num(ph as f64)),
                            ]));
                        }
                    }
                }
                creeps.push((
                    id.clone(),
                    Json::Obj(vec![
                        ("id".into(), Json::Str(id)),
                        ("name".into(), Json::Str(name)),
                        ("user".into(), user.map(Json::Str).unwrap_or(Json::Null)),
                        ("x".into(), Json::Num(x as f64)),
                        ("y".into(), Json::Num(y as f64)),
                        ("hits".into(), Json::Num(hits as f64)),
                        ("hitsMax".into(), Json::Num(hits_max as f64)),
                        ("energy".into(), Json::Num(energy as f64)),
                        ("storeCapacity".into(), Json::Num(cap as f64)),
                        ("ttl".into(), ttl.map(|v| Json::Num(v as f64)).unwrap_or(Json::Null)),
                        ("ageTime".into(), age_time.map(Json::Num).unwrap_or(Json::Null)),
                        ("fatigue".into(), Json::Num(fatigue as f64)),
                        ("spawning".into(), Json::Bool(spawning)),
                        ("body".into(), Json::Arr(body_arr)),
                    ]),
                ));
            }
            "constructionSite" => {
                let st = get_str(o, "structureType").unwrap_or_default();
                let progress = get_f64(o, "progress").unwrap_or(0.0) as u64;
                let progress_total = get_f64(o, "progressTotal").unwrap_or(0.0) as u64;
                sites.push((
                    id.clone(),
                    Json::Obj(vec![
                        ("id".into(), Json::Str(id)),
                        ("structureType".into(), Json::Str(st)),
                        ("user".into(), user.map(Json::Str).unwrap_or(Json::Null)),
                        ("x".into(), Json::Num(x as f64)),
                        ("y".into(), Json::Num(y as f64)),
                        ("progress".into(), Json::Num(progress as f64)),
                        ("progressTotal".into(), Json::Num(progress_total as f64)),
                    ]),
                ));
            }
            "energy" => {
                let res_type = get_str(o, "resourceType").unwrap_or_else(|| "energy".into());
                let amount = get_f64(o, &res_type).or_else(|| get_f64(o, "energy")).unwrap_or(0.0) as u64;
                resources.push((
                    id.clone(),
                    Json::Obj(vec![
                        ("id".into(), Json::Str(id)),
                        ("x".into(), Json::Num(x as f64)),
                        ("y".into(), Json::Num(y as f64)),
                        ("resourceType".into(), Json::Str(res_type)),
                        ("amount".into(), Json::Num(amount as f64)),
                    ]),
                ));
            }
            "tombstone" => {
                let energy = get_energy(o);
                let death_time = get_f64(o, "deathTime").unwrap_or(0.0);
                tombstones.push((
                    id.clone(),
                    Json::Obj(vec![
                        ("id".into(), Json::Str(id)),
                        ("x".into(), Json::Num(x as f64)),
                        ("y".into(), Json::Num(y as f64)),
                        ("energy".into(), Json::Num(energy as f64)),
                        ("deathTime".into(), Json::Num(death_time)),
                    ]),
                ));
            }
            "ruin" => {
                let energy = get_energy(o);
                let destroy_time = get_f64(o, "destroyTime").unwrap_or(0.0);
                ruins.push((
                    id.clone(),
                    Json::Obj(vec![
                        ("id".into(), Json::Str(id)),
                        ("x".into(), Json::Num(x as f64)),
                        ("y".into(), Json::Num(y as f64)),
                        ("energy".into(), Json::Num(energy as f64)),
                        ("destroyTime".into(), Json::Num(destroy_time)),
                    ]),
                ));
            }
            "source" => {
                let energy = get_f64(o, "energy").unwrap_or(0.0) as u64;
                let cap = get_f64(o, "energyCapacity").unwrap_or(C::SOURCE_ENERGY_CAPACITY as f64) as u64;
                let next_regen = get_f64(o, "nextRegenerationTime");
                let ticks_regen = next_regen.map(|nr| ((nr - t as f64).max(0.0)) as u64);
                sources.push((
                    id.clone(),
                    Json::Obj(vec![
                        ("id".into(), Json::Str(id)),
                        ("x".into(), Json::Num(x as f64)),
                        ("y".into(), Json::Num(y as f64)),
                        ("energy".into(), Json::Num(energy as f64)),
                        ("energyCapacity".into(), Json::Num(cap as f64)),
                        (
                            "ticksToRegeneration".into(),
                            ticks_regen.map(|v| Json::Num(v as f64)).unwrap_or(Json::Null),
                        ),
                    ]),
                ));
            }
            "mineral" => {
                let mtype = get_str(o, "mineralType").unwrap_or_default();
                let amount = get_f64(o, "mineralAmount").unwrap_or(0.0) as u64;
                minerals.push((
                    id.clone(),
                    Json::Obj(vec![
                        ("id".into(), Json::Str(id)),
                        ("x".into(), Json::Num(x as f64)),
                        ("y".into(), Json::Num(y as f64)),
                        ("mineralType".into(), Json::Str(mtype)),
                        ("mineralAmount".into(), Json::Num(amount as f64)),
                    ]),
                ));
            }
            other => {
                if StructureType::from_str(other).is_ok() {
                    let hits = get_f64(o, "hits").unwrap_or(0.0) as u64;
                    let hits_max = get_f64(o, "hitsMax").unwrap_or(0.0) as u64;
                    let energy = get_energy(o);
                    let cap = get_energy_capacity(o);
                    let cooldown = get_f64(o, "cooldown").unwrap_or(0.0) as u64;
                    let is_public = get_bool(o, "isPublic");
                    let decay_time = get_f64(o, "decayTime");
                    let spawning = match o.get(Atom::intern("spawning")) {
                        Some(Val::Obj(ref sp)) => {
                            let need = get_f64(sp, "needTime").unwrap_or(0.0);
                            let spawn_time = get_f64(sp, "spawnTime").unwrap_or(0.0);
                            let remaining = (spawn_time - t as f64).max(0.0);
                            Json::Obj(vec![
                                ("needTime".into(), Json::Num(need)),
                                ("remainingTime".into(), Json::Num(remaining)),
                                ("spawnTime".into(), Json::Num(spawn_time)),
                            ])
                        }
                        _ => Json::Null,
                    };
                    if is_mine {
                        if matches!(other, "spawn" | "extension" | "container" | "storage" | "link" | "tower" | "terminal" | "factory" | "powerSpawn" | "nuker" | "lab") {
                            structure_energy_total += energy;
                        }
                        if matches!(other, "spawn" | "extension") {
                            spawn_exts.push((id.clone(), other.to_string(), energy, cap));
                        }
                    }
                    structures.push((
                        id.clone(),
                        Json::Obj(vec![
                            ("id".into(), Json::Str(id)),
                            ("type".into(), Json::Str(other.to_string())),
                            ("user".into(), user.map(Json::Str).unwrap_or(Json::Null)),
                            ("x".into(), Json::Num(x as f64)),
                            ("y".into(), Json::Num(y as f64)),
                            ("hits".into(), Json::Num(hits as f64)),
                            ("hitsMax".into(), Json::Num(hits_max as f64)),
                            ("energy".into(), Json::Num(energy as f64)),
                            ("energyCapacity".into(), Json::Num(cap as f64)),
                            ("cooldown".into(), Json::Num(cooldown as f64)),
                            ("isPublic".into(), Json::Bool(is_public)),
                            ("decayTime".into(), decay_time.map(Json::Num).unwrap_or(Json::Null)),
                            ("spawning".into(), spawning),
                        ]),
                    ));
                }
            }
        }
    }

    creeps.sort_by(|a, b| a.0.cmp(&b.0));
    structures.sort_by(|a, b| a.0.cmp(&b.0));
    sites.sort_by(|a, b| a.0.cmp(&b.0));
    resources.sort_by(|a, b| a.0.cmp(&b.0));
    tombstones.sort_by(|a, b| a.0.cmp(&b.0));
    ruins.sort_by(|a, b| a.0.cmp(&b.0));
    sources.sort_by(|a, b| a.0.cmp(&b.0));
    minerals.sort_by(|a, b| a.0.cmp(&b.0));

    // 按 RCL 配额上限计算房间实际可用的 energyAvailable / energyCapacityAvailable。
    spawn_exts.sort_by(|a, b| a.0.cmp(&b.0));
    let max_spawns = C::controller_structures(StructureType::Spawn, ctrl_level as usize).unwrap_or(0);
    let max_exts = C::controller_structures(StructureType::Extension, ctrl_level as usize).unwrap_or(0);
    let (mut n_sp, mut n_ex) = (0usize, 0usize);
    let (mut energy_available, mut energy_capacity) = (0u64, 0u64);
    for (_, st, en, cap) in spawn_exts {
        let active = match st.as_str() {
            "spawn" => {
                n_sp += 1;
                is_active_structure("spawn", ctrl_level, n_sp, max_spawns)
            }
            "extension" => {
                n_ex += 1;
                is_active_structure("extension", ctrl_level, n_ex, max_exts)
            }
            _ => false,
        };
        if active {
            energy_available += en;
            energy_capacity += cap;
        }
    }

    let metrics = RoomMetrics {
        tick: t,
        rcl: ctrl_level,
        ctrl_progress,
        ctrl_cumulative: cumulative_rcl_energy(ctrl_level) + ctrl_progress,
        energy_available,
        energy_capacity,
        structure_energy_total,
        alive_work_parts,
        creep_count: creeps.len(),
        site_count: sites.len(),
        structure_count: structures.len(),
    };

    let json = Json::Obj(vec![
        ("tick".into(), Json::Num(t as f64)),
        ("room".into(), Json::Str(ctx.room_name.clone())),
        ("userId".into(), Json::Str(ctx.user_id.clone())),
        ("energyAvailable".into(), Json::Num(energy_available as f64)),
        ("energyCapacityAvailable".into(), Json::Num(energy_capacity as f64)),
        ("structureEnergyTotal".into(), Json::Num(structure_energy_total as f64)),
        ("aliveWorkParts".into(), Json::Num(alive_work_parts as f64)),
        ("controller".into(), ctrl_json),
        ("sources".into(), Json::Arr(sources.into_iter().map(|(_, v)| v).collect())),
        ("minerals".into(), Json::Arr(minerals.into_iter().map(|(_, v)| v).collect())),
        ("structures".into(), Json::Arr(structures.into_iter().map(|(_, v)| v).collect())),
        ("constructionSites".into(), Json::Arr(sites.into_iter().map(|(_, v)| v).collect())),
        ("creeps".into(), Json::Arr(creeps.into_iter().map(|(_, v)| v).collect())),
        ("resources".into(), Json::Arr(resources.into_iter().map(|(_, v)| v).collect())),
        ("tombstones".into(), Json::Arr(tombstones.into_iter().map(|(_, v)| v).collect())),
        ("ruins".into(), Json::Arr(ruins.into_iter().map(|(_, v)| v).collect())),
    ]);
    (json, metrics)
}
