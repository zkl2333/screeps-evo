//! 模式 A：通过 V8 运行现役老师机器人并导出紧凑 JSONL 轨迹。

use crate::intents::serialize_all_intents;
use crate::snapshot::{extract_snapshot, terrain_db_string};
use crate::world::{reset_reason_name, setup_single_bot, step_tick};
use engine::doc::{Atom, Val};
use engine::runner::RunStatus;
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use util::json::Json;
use util::pool::Pool;

pub struct TeacherArgs {
    pub seed: u64,
    pub bot_path: String,
    pub max_ticks: u64,
    pub post_rcl3_ticks: u64,
    pub trace_path: Option<String>,
    pub stop_after_post: bool,
    pub console: bool,
}

fn load_bot_modules(path: &str) -> Result<Json, String> {
    let p = Path::new(path);
    if !p.is_dir() {
        let code = std::fs::read_to_string(p).map_err(|e| format!("{path}: {e}"))?;
        return Ok(Json::Obj(vec![("main".into(), Json::Str(code))]));
    }
    let mut files: Vec<_> = std::fs::read_dir(p)
        .map_err(|e| format!("{path}: {e}"))?
        .flatten()
        .map(|e| e.path())
        .collect();
    files.sort();
    let mut modules = Vec::new();
    for f in files {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        if let Some(m) = name.strip_suffix(".js") {
            let key = m.replace('.', "$DOT$").replace('/', "$SLASH$").replace('\\', "$BACKSLASH$");
            let code = std::fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))?;
            modules.push((key, Json::Str(code)));
        }
    }
    Ok(Json::Obj(modules))
}

fn count_intents(intents_json: &Json, counts: &mut BTreeMap<String, u64>) {
    let Some(objs) = intents_json.as_object() else { return };
    for (obj_id, val) in objs {
        let Some(actions) = val.as_object() else { continue };
        for (name, payload) in actions {
            if obj_id == "room" {
                let n = payload.as_array().map_or(1, |a| a.len()) as u64;
                *counts.entry(format!("room.{name}")).or_insert(0) += n;
            } else {
                *counts.entry(name.clone()).or_insert(0) += 1;
            }
        }
    }
}

pub fn run_record_teacher(args: &TeacherArgs) -> Result<(), String> {
    runtime::init_v8();
    let modules = load_bot_modules(&args.bot_path)?;
    let pool = Pool::new(std::thread::available_parallelism().map_or(1, |n| n.get()).min(4));
    let mut ctx = setup_single_bot(args.seed, Some(&modules), &pool)?;

    let rcfg = runtime::RuntimeConfig {
        runner_threads: 1,
        heap_mb: 256,
        semi_space_mb: 0,
        setup_list: false,
        heap_budget_mb: 0,
        meter: runtime::Meter::Thread,
        hard_timeout_ms: 5000,
        idle_evict_s: 180,
        watchdog_poll_us: 500,
        profile: engine::policy::Profile::Private,
        shard_name: "shard0".into(),
    };
    let rt = Arc::new(runtime::Runtime::new(
        rcfg,
        runtime::Bundle {
            files: runtime::bundle::FILES,
            mod_game_js: Vec::new(),
            custom_intent_types: Vec::new(),
        },
    ));

    let mut trace_writer: Option<BufWriter<std::fs::File>> = match &args.trace_path {
        Some(path) => {
            let p = Path::new(path);
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| format!("create trace dir: {e}"))?;
                }
            }
            let f = std::fs::File::create(p).map_err(|e| format!("create trace {path}: {e}"))?;
            Some(BufWriter::with_capacity(64 * 1024, f))
        }
        None => None,
    };

    if let Some(w) = &mut trace_writer {
        let header = Json::Obj(vec![
            ("type".into(), Json::Str("header".into())),
            ("seed".into(), Json::Num(args.seed as f64)),
            ("room".into(), Json::Str(ctx.room_name.clone())),
            ("userId".into(), Json::Str(ctx.user_id.clone())),
            ("sources".into(), Json::Num(ctx.sources as f64)),
            ("mineral".into(), ctx.mineral.clone().map(Json::Str).unwrap_or(Json::Null)),
            ("spawnXY".into(), Json::Arr(vec![Json::Num(ctx.spawn_xy.0 as f64), Json::Num(ctx.spawn_xy.1 as f64)])),
            ("terrain".into(), Json::Str(terrain_db_string(&ctx))),
        ]);
        writeln!(w, "{}", header.stringify()).map_err(|e| e.to_string())?;
    }

    let mut t_rcl2: Option<u64> = None;
    let mut t_rcl3: Option<u64> = None;
    let mut ctrl_cum_at_rcl3: u64 = 0;
    let mut struct_energy_at_rcl3: u64 = 0;
    let mut final_post_metrics = None;
    let mut max_rcl: u32 = 1;
    let mut min_bucket: f64 = 10_000.0;
    let mut max_used_cpu: u32 = 0;
    let mut total_used_cpu: f64 = 0.0;
    let mut bucket_empty_ticks: u64 = 0;
    let mut error_count: u64 = 0;
    let mut first_error: Option<String> = None;
    let mut reset_count: u64 = 0;
    let mut intent_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut global_intent_counts: BTreeMap<String, u64> = BTreeMap::new();

    let bot_user_idx = ctx.user_idx;
    let room_idx = ctx.room_idx;
    let started = Instant::now();
    let mut ticks_run = 0u64;

    for _ in 0..args.max_ticks {
        let (snap_before, _) = if trace_writer.is_some() {
            let (s, m) = extract_snapshot(&ctx);
            (Some(s), Some(m))
        } else {
            (None, None)
        };

        let mut captured_intents = Json::Obj(Vec::new());
        let mut captured_all_rooms = Json::Obj(Vec::new());
        let mut captured_global: Vec<String> = Vec::new();
        let mut captured_cpu_used = 0u32;
        let mut captured_status = "done".to_string();
        let mut captured_error: Option<String> = None;

        let tick_num = ctx.world.time;
        let saved = step_tick(&mut ctx, |w, jobs| {
            let outs = rt.run_phase(&pool, w, jobs);
            for o in &outs {
                if o.user == bot_user_idx {
                    captured_cpu_used = o.used_time;
                    captured_status = match o.status {
                        RunStatus::Done => "done".to_string(),
                        RunStatus::PartialError => "partial_error".to_string(),
                        RunStatus::TotalError => "total_error".to_string(),
                        RunStatus::Skipped => "skipped".to_string(),
                        RunStatus::Deactivated => "deactivated".to_string(),
                        RunStatus::Reset(r) => {
                            reset_count += 1;
                            format!("reset:{}", reset_reason_name(r))
                        }
                    };
                    if let Some(err) = &o.error {
                        if !err.is_empty() {
                            captured_error = Some(err.clone());
                        }
                    }
                    if let Some(ui) = &o.intents {
                        let (ij, ar, gk) = serialize_all_intents(ui, room_idx, &w.meta);
                        captured_intents = ij;
                        captured_all_rooms = ar;
                        captured_global = gk;
                    }
                }
            }
            outs
        });
        rt.after_phase(&ctx.world);
        ticks_run += 1;

        if args.console {
            for (_, log, _, err) in &saved.console {
                for line in log.iter().chain(err) {
                    eprintln!("[bot @{tick_num}] {line}");
                }
            }
        }

        let bucket = ctx.world.users[bot_user_idx as usize]
            .doc
            .get(Atom::intern("cpuAvailable"))
            .and_then(Val::as_f64)
            .unwrap_or(0.0);
        if bucket < min_bucket {
            min_bucket = bucket;
        }
        if bucket <= 0.0 || captured_error.as_deref().is_some_and(|e| e.contains("bucket is empty")) {
            bucket_empty_ticks += 1;
        }
        if captured_cpu_used > max_used_cpu {
            max_used_cpu = captured_cpu_used;
        }
        total_used_cpu += captured_cpu_used as f64;
        if let Some(err) = &captured_error {
            error_count += 1;
            if first_error.is_none() {
                first_error = Some(err.lines().next().unwrap_or(err).to_string());
            }
        }

        count_intents(&captured_intents, &mut intent_counts);
        for k in &captured_global {
            *global_intent_counts.entry(k.clone()).or_insert(0) += 1;
        }

        let (snap_after, m) = extract_snapshot(&ctx);
        if m.rcl > max_rcl {
            max_rcl = m.rcl;
        }
        if t_rcl2.is_none() && m.rcl >= 2 {
            t_rcl2 = Some(m.tick);
        }
        if t_rcl3.is_none() && m.rcl >= 3 {
            t_rcl3 = Some(m.tick);
            ctrl_cum_at_rcl3 = m.ctrl_cumulative;
            struct_energy_at_rcl3 = m.structure_energy_total;
        }

        if let Some(w) = &mut trace_writer {
            let line = Json::Obj(vec![
                ("type".into(), Json::Str("tick".into())),
                ("tick".into(), Json::Num(tick_num as f64)),
                ("snapshot".into(), snap_before.unwrap()),
                ("afterSnapshot".into(), snap_after),
                ("intents".into(), captured_intents),
                ("allRoomIntents".into(), captured_all_rooms),
                ("globalIntents".into(), Json::Arr(captured_global.into_iter().map(Json::Str).collect())),
                (
                    "cpu".into(),
                    Json::Obj(vec![
                        ("used".into(), Json::Num(captured_cpu_used as f64)),
                        ("bucket".into(), Json::Num(bucket)),
                        ("status".into(), Json::Str(captured_status)),
                    ]),
                ),
            ]);
            writeln!(w, "{}", line.stringify()).map_err(|e| e.to_string())?;
        }

        if let Some(r3) = t_rcl3 {
            if m.tick >= r3 + args.post_rcl3_ticks {
                final_post_metrics = Some(m);
                if args.stop_after_post {
                    break;
                }
            }
        }
    }

    let wall_s = started.elapsed().as_secs_f64();
    let (_, end_metrics) = extract_snapshot(&ctx);

    let (steady_checked, steady_passed, post_work, post_ctrl_delta, post_energy_delta) = match (t_rcl3, final_post_metrics) {
        (Some(_), Some(pm)) => {
            let work = pm.alive_work_parts;
            let ctrl_delta = pm.ctrl_cumulative as i64 - ctrl_cum_at_rcl3 as i64;
            let en_delta = pm.structure_energy_total as i64 - struct_energy_at_rcl3 as i64;
            let ok = work >= 2 && (ctrl_delta >= 600 || en_delta >= 600);
            (true, ok, work, ctrl_delta, en_delta)
        }
        _ => (false, false, end_metrics.alive_work_parts, 0, 0),
    };

    let intent_json = Json::Obj(
        intent_counts
            .into_iter()
            .map(|(k, v)| (k, Json::Num(v as f64)))
            .collect(),
    );
    let global_intent_json = Json::Obj(
        global_intent_counts
            .into_iter()
            .map(|(k, v)| (k, Json::Num(v as f64)))
            .collect(),
    );

    let summary = Json::Obj(vec![
        ("type".into(), Json::Str("summary".into())),
        ("seed".into(), Json::Num(args.seed as f64)),
        ("room".into(), Json::Str(ctx.room_name)),
        ("sources".into(), Json::Num(ctx.sources as f64)),
        ("mineral".into(), ctx.mineral.map(Json::Str).unwrap_or(Json::Null)),
        ("spawnXY".into(), Json::Arr(vec![Json::Num(ctx.spawn_xy.0 as f64), Json::Num(ctx.spawn_xy.1 as f64)])),
        ("ticksRun".into(), Json::Num(ticks_run as f64)),
        ("endTick".into(), Json::Num(ctx.world.time as f64)),
        ("maxRcl".into(), Json::Num(max_rcl as f64)),
        ("tRcl2".into(), t_rcl2.map(|v| Json::Num(v as f64)).unwrap_or(Json::Null)),
        ("tRcl3".into(), t_rcl3.map(|v| Json::Num(v as f64)).unwrap_or(Json::Null)),
        ("steadyChecked".into(), Json::Bool(steady_checked)),
        ("steadyPassed".into(), Json::Bool(steady_passed)),
        ("postWorkParts".into(), Json::Num(post_work as f64)),
        ("postCtrlDelta".into(), Json::Num(post_ctrl_delta as f64)),
        ("postEnergyDelta".into(), Json::Num(post_energy_delta as f64)),
        ("endCtrlLevel".into(), Json::Num(end_metrics.rcl as f64)),
        ("endCtrlProgress".into(), Json::Num(end_metrics.ctrl_progress as f64)),
        ("wallSeconds".into(), Json::Num((wall_s * 1000.0).round() / 1000.0)),
        ("msPerTick".into(), Json::Num(((wall_s * 1000.0 / ticks_run.max(1) as f64) * 1000.0).round() / 1000.0)),
        ("avgCpu".into(), Json::Num(((total_used_cpu / ticks_run.max(1) as f64) * 100.0).round() / 100.0)),
        ("maxCpu".into(), Json::Num(max_used_cpu as f64)),
        ("minBucket".into(), Json::Num(min_bucket)),
        ("bucketEmptyTicks".into(), Json::Num(bucket_empty_ticks as f64)),
        ("errorCount".into(), Json::Num(error_count as f64)),
        ("resetCount".into(), Json::Num(reset_count as f64)),
        ("firstError".into(), first_error.map(Json::Str).unwrap_or(Json::Null)),
        ("intentCounts".into(), intent_json),
        ("globalIntentCounts".into(), global_intent_json),
    ]);

    if let Some(mut w) = trace_writer {
        writeln!(w, "{}", summary.stringify()).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
    }

    println!("{}", summary.stringify());
    rt.reset_all("zero-sim record-teacher end");
    Ok(())
}
