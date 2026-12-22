//! `zero-sim`：基于 `krebs` 的无头桥接引擎，用于录制现役老师轨迹，
//! 以及通过标准输入输出 JSONL 管道向免 V8 外部策略提供步进环境。

mod intents;
mod pipe;
mod snapshot;
mod teacher;
mod world;

use std::process::exit;
use util::json::Json;
use util::pool::Pool;

const USAGE: &str = "用法:
  zero-sim inspect-seeds --start <N> --count <K> [--max-scan <M>]
  zero-sim record-teacher --seed <N> --bot <main.js|dir> [--max-ticks 10000] [--post-rcl3-ticks 300] [--trace <out.jsonl>] [--no-stop-after-post] [--console]
  zero-sim gym-pipe --seed <N> [--max-ticks 10000] [--post-rcl3-ticks 300]";

struct Args {
    cmd: String,
    flags: Vec<(String, String)>,
}

impl Args {
    fn parse(raw: &[String]) -> Result<Self, String> {
        const SWITCHES: &[&str] = &["no-stop-after-post", "console", "help"];
        let mut cmd = String::new();
        let mut flags = Vec::new();
        let mut it = raw.iter();
        while let Some(a) = it.next() {
            if let Some(k) = a.strip_prefix("--") {
                if let Some((k, v)) = k.split_once('=') {
                    flags.push((k.to_string(), v.to_string()));
                } else if SWITCHES.contains(&k) {
                    flags.push((k.to_string(), "true".to_string()));
                } else {
                    let v = it.next().ok_or_else(|| format!("missing value for --{k}"))?;
                    flags.push((k.to_string(), v.clone()));
                }
            } else if cmd.is_empty() {
                cmd = a.clone();
            } else {
                return Err(format!("unexpected positional arg: {a}"));
            }
        }
        Ok(Self { cmd, flags })
    }

    fn flag(&self, k: &str) -> Option<&str> {
        self.flags.iter().rev().find(|(f, _)| f == k).map(|(_, v)| v.as_str())
    }

    fn u64_flag(&self, k: &str, default: u64) -> Result<u64, String> {
        match self.flag(k) {
            None => Ok(default),
            Some(v) => v.parse::<u64>().map_err(|_| format!("invalid --{k}: {v}")),
        }
    }
}

fn run_inspect_seeds(args: &Args) -> Result<(), String> {
    let start = args.u64_flag("start", 1)?;
    let count = args.u64_flag("count", 16)? as usize;
    let max_scan = args.u64_flag("max-scan", (count as u64).saturating_mul(10).max(100))?;
    let pool = Pool::new(std::thread::available_parallelism().map_or(1, |n| n.get()).min(4));

    let mut valid_seeds = Vec::new();
    let mut skipped = Vec::new();
    let mut seed = start;
    let end = start.saturating_add(max_scan);

    while valid_seeds.len() < count && seed < end {
        let w = world::generate_1x1(seed, &pool);
        let c = world::inspect_world(&w, seed);
        if c.valid {
            valid_seeds.push(Json::Obj(vec![
                ("seed".into(), Json::Num(c.seed as f64)),
                ("room".into(), Json::Str(c.room_name.unwrap_or_default())),
                ("sources".into(), Json::Num(c.sources as f64)),
                ("mineral".into(), c.mineral.map(Json::Str).unwrap_or(Json::Null)),
                (
                    "controllerXY".into(),
                    c.controller_xy
                        .map(|(x, y)| Json::Arr(vec![Json::Num(x as f64), Json::Num(y as f64)]))
                        .unwrap_or(Json::Null),
                ),
                (
                    "spawnXY".into(),
                    c.spawn_xy
                        .map(|(x, y)| Json::Arr(vec![Json::Num(x as f64), Json::Num(y as f64)]))
                        .unwrap_or(Json::Null),
                ),
            ]));
        } else {
            skipped.push(Json::Obj(vec![
                ("seed".into(), Json::Num(c.seed as f64)),
                ("reason".into(), Json::Str(c.reason.unwrap_or_default())),
            ]));
        }
        seed += 1;
    }

    if valid_seeds.len() < count {
        return Err(format!("only found {}/{count} valid seeds in [{start}, {end})", valid_seeds.len()));
    }

    let out = Json::Obj(vec![
        ("start".into(), Json::Num(start as f64)),
        ("count".into(), Json::Num(count as f64)),
        ("lastScanned".into(), Json::Num((seed - 1) as f64)),
        ("valid".into(), Json::Arr(valid_seeds)),
        ("skipped".into(), Json::Arr(skipped)),
    ]);
    println!("{}", out.stringify());
    Ok(())
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let args = match Args::parse(&raw) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("zero-sim: {e}\n{USAGE}");
            exit(2);
        }
    };
    if args.cmd.is_empty() || args.flag("help").is_some() {
        println!("{USAGE}");
        return;
    }

    let res = match args.cmd.as_str() {
        "inspect-seeds" => run_inspect_seeds(&args),
        "record-teacher" => (|| -> Result<(), String> {
            let seed = args.u64_flag("seed", 1)?;
            let bot_path = args.flag("bot").ok_or("missing --bot <main.js|dir>")?.to_string();
            let max_ticks = args.u64_flag("max-ticks", world::DEFAULT_MAX_TICKS)?;
            let post_rcl3_ticks = args.u64_flag("post-rcl3-ticks", world::DEFAULT_POST_RCL3_TICKS)?;
            let trace_path = args.flag("trace").map(str::to_string);
            let stop_after_post = args.flag("no-stop-after-post").is_none();
            let console = args.flag("console").is_some();
            teacher::run_record_teacher(&teacher::TeacherArgs {
                seed,
                bot_path,
                max_ticks,
                post_rcl3_ticks,
                trace_path,
                stop_after_post,
                console,
            })
        })(),
        "gym-pipe" => (|| -> Result<(), String> {
            let seed = args.u64_flag("seed", 1)?;
            let max_ticks = args.u64_flag("max-ticks", world::DEFAULT_MAX_TICKS)?;
            let post_rcl3_ticks = args.u64_flag("post-rcl3-ticks", world::DEFAULT_POST_RCL3_TICKS)?;
            pipe::run_gym_pipe(&pipe::PipeArgs {
                seed,
                max_ticks,
                post_rcl3_ticks,
            })
        })(),
        other => Err(format!("unknown subcommand: {other}")),
    };

    if let Err(e) = res {
        eprintln!("zero-sim: {e}");
        exit(1);
    }
}
