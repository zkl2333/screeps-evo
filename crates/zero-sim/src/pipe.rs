//! 模式 B：免 V8 外部直连标准输入输出 JSONL 管道。
//! 本模式绝不调用 `runtime::init_v8()`，也不会创建任何 V8 虚拟机实例。

use crate::intents::deserialize_intents;
use crate::snapshot::{extract_snapshot, terrain_db_string, RoomMetrics};
use crate::world::{setup_single_bot, step_tick, synthetic_run_output, BotContext};
use engine::runner::make;
use std::io::{self, BufRead, Write};
use util::json::Json;
use util::pool::Pool;

pub struct PipeArgs {
    pub seed: u64,
    pub max_ticks: u64,
    pub post_rcl3_ticks: u64,
}

struct EpisodeState {
    t_rcl3: Option<u64>,
    ctrl_cum_at_rcl3: u64,
    struct_energy_at_rcl3: u64,
    max_ticks: u64,
    post_rcl3_ticks: u64,
}

impl EpisodeState {
    fn new(max_ticks: u64, post_rcl3_ticks: u64) -> Self {
        Self {
            t_rcl3: None,
            ctrl_cum_at_rcl3: 0,
            struct_energy_at_rcl3: 0,
            max_ticks,
            post_rcl3_ticks,
        }
    }

    fn update(&mut self, m: &RoomMetrics) -> (bool, bool, Option<Json>) {
        if self.t_rcl3.is_none() && m.rcl >= 3 {
            self.t_rcl3 = Some(m.tick);
            self.ctrl_cum_at_rcl3 = m.ctrl_cumulative;
            self.struct_energy_at_rcl3 = m.structure_energy_total;
        }
        let mut done = false;
        let mut passed = false;
        let mut steady = None;
        if let Some(r3) = self.t_rcl3 {
            if m.tick >= r3 + self.post_rcl3_ticks {
                done = true;
                let ctrl_delta = m.ctrl_cumulative as i64 - self.ctrl_cum_at_rcl3 as i64;
                let en_delta = m.structure_energy_total as i64 - self.struct_energy_at_rcl3 as i64;
                passed = m.alive_work_parts >= 2 && (ctrl_delta >= 600 || en_delta >= 600);
                steady = Some(Json::Obj(vec![
                    ("tRcl3".into(), Json::Num(r3 as f64)),
                    ("passed".into(), Json::Bool(passed)),
                    ("postWorkParts".into(), Json::Num(m.alive_work_parts as f64)),
                    ("postCtrlDelta".into(), Json::Num(ctrl_delta as f64)),
                    ("postEnergyDelta".into(), Json::Num(en_delta as f64)),
                ]));
            }
        }
        if !done && m.tick >= self.max_ticks {
            done = true;
        }
        (done, passed, steady)
    }
}

fn write_line(out: &mut impl Write, j: &Json) -> Result<(), String> {
    writeln!(out, "{}", j.stringify()).map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())
}

fn emit_reset_obs(out: &mut impl Write, ctx: &BotContext, seed: u64) -> Result<(), String> {
    let (snap, m) = extract_snapshot(ctx);
    let msg = Json::Obj(vec![
        ("type".into(), Json::Str("reset".into())),
        ("seed".into(), Json::Num(seed as f64)),
        ("tick".into(), Json::Num(m.tick as f64)),
        ("room".into(), Json::Str(ctx.room_name.clone())),
        ("userId".into(), Json::Str(ctx.user_id.clone())),
        ("sources".into(), Json::Num(ctx.sources as f64)),
        ("mineral".into(), ctx.mineral.clone().map(Json::Str).unwrap_or(Json::Null)),
        ("spawnXY".into(), Json::Arr(vec![Json::Num(ctx.spawn_xy.0 as f64), Json::Num(ctx.spawn_xy.1 as f64)])),
        ("terrain".into(), Json::Str(terrain_db_string(ctx))),
        ("snapshot".into(), snap),
    ]);
    write_line(out, &msg)
}

pub fn run_gym_pipe(args: &PipeArgs) -> Result<(), String> {
    // 刻意不调用 runtime::init_v8()，保证 gym-pipe 全程免 V8 运行。
    let pool = Pool::new(1);
    let mut current_seed = args.seed;
    let mut ctx = setup_single_bot(current_seed, None, &pool)?;
    let mut ep = EpisodeState::new(args.max_ticks, args.post_rcl3_ticks);

    let stdin = io::stdin();
    let mut stdout = io::BufWriter::with_capacity(64 * 1024, io::stdout());
    emit_reset_obs(&mut stdout, &ctx, current_seed)?;

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = Json::parse(trimmed).map_err(|e| format!("bad JSON request: {e}"))?;
        let cmd = req.get("cmd").and_then(Json::as_str).unwrap_or("");
        match cmd {
            "close" => break,
            "reset" => {
                if let Some(s) = req.get("seed").and_then(Json::as_f64) {
                    current_seed = s as u64;
                }
                let max_t = req.get("maxTicks").and_then(Json::as_f64).map(|v| v as u64).unwrap_or(args.max_ticks);
                let post_t = req
                    .get("postRcl3Ticks")
                    .and_then(Json::as_f64)
                    .map(|v| v as u64)
                    .unwrap_or(args.post_rcl3_ticks);
                ctx = setup_single_bot(current_seed, None, &pool)?;
                ep = EpisodeState::new(max_t, post_t);
                emit_reset_obs(&mut stdout, &ctx, current_seed)?;
            }
            "step" => {
                let empty = Json::Obj(Vec::new());
                let intents_json = req.get("intents").unwrap_or(&empty);
                let rooms_json = req.get("rooms");
                let strip = req.get("stripNonPhysical").and_then(Json::as_bool).unwrap_or(true);
                let bot_user = ctx.user_idx;
                let room_idx = ctx.room_idx;
                let user_intents = deserialize_intents(intents_json, rooms_json, room_idx, &ctx.world.meta, strip);
                let mut ui_opt = Some(user_intents);

                let _saved: make::Saved = step_tick(&mut ctx, |w, jobs| {
                    let mut outs = Vec::with_capacity(jobs.len());
                    for j in jobs {
                        if j.user == bot_user {
                            let ui = ui_opt.take().unwrap_or_else(|| deserialize_intents(&empty, None, room_idx, &w.meta, true));
                            outs.push(synthetic_run_output(j.user, ui));
                        }
                    }
                    outs
                });

                let (snap, m) = extract_snapshot(&ctx);
                let (done, passed, steady) = ep.update(&m);
                let msg = Json::Obj(vec![
                    ("type".into(), Json::Str("step".into())),
                    ("tick".into(), Json::Num(m.tick as f64)),
                    ("done".into(), Json::Bool(done)),
                    ("passed".into(), Json::Bool(passed)),
                    ("tRcl3".into(), ep.t_rcl3.map(|v| Json::Num(v as f64)).unwrap_or(Json::Null)),
                    ("steady".into(), steady.unwrap_or(Json::Null)),
                    ("snapshot".into(), snap),
                ]);
                write_line(&mut stdout, &msg)?;
            }
            other => {
                let err = Json::Obj(vec![
                    ("type".into(), Json::Str("error".into())),
                    ("message".into(), Json::Str(format!("unknown cmd: {other}"))),
                ]);
                write_line(&mut stdout, &err)?;
            }
        }
    }
    Ok(())
}
