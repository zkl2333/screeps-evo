import {spawnSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve} from 'node:path';
import {ALL_SEEDS, BASELINE_BOT, SEEDS, computeScore, KREBS_BIN, MAX_TICKS, PROJECT_ROOT} from '../config.mjs';

const SCRATCH_ROOT = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'baseline-tmp')
  : resolve(tmpdir(), 'screeps-baseline-tmp');
mkdirSync(SCRATCH_ROOT, {recursive: true});

function parseArgs(argv) {
  const opts = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--')) continue;
    const eqIdx = arg.indexOf('=');
    if (eqIdx !== -1) {
      opts[arg.slice(2, eqIdx)] = arg.slice(eqIdx + 1);
    } else {
      const key = arg.slice(2);
      if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) {
        opts[key] = argv[++i];
      } else {
        opts[key] = true;
      }
    }
  }
  return opts;
}

function printUsage() {
  console.log(`用法: node scripts/run-baseline.mjs --bot <path> [--label <name>] [--ticks <n>] [--out <file>]
  或通过环境变量指定: BASELINE_BOT=/path/to/bot/main.js npm run baseline

参数说明:
  --bot <path>    外部对照 Bot 的入口 JS 文件路径（必填，或通过 BASELINE_BOT 传入）
  --label <name>  写入报告的匿名标签（默认 "reference-rule-bot"，不记录绝对路径）
  --ticks <n>     单局评估时长 tick（默认 ${MAX_TICKS}）
  --out <file>    输出 JSON 路径（默认 data/baseline.json）`);
}

function extractStanding(dbPath) {
  const db = JSON.parse(readFileSync(dbPath, 'utf8'));
  const objects = db.collections.find(c => c.name === 'rooms.objects')?.data || [];
  const users = db.collections.find(c => c.name === 'users')?.data || [];
  const npc = new Set(['Invader', 'Source Keeper', 'Screeps']);
  const player = users.find(u => u && !npc.has(u.username));
  const pid = player?._id;
  let rcl = 0;
  let progress = 0;
  let extensions = 0;
  let creeps = 0;
  let spawns = 0;
  let containers = 0;
  let sites = 0;
  let storedEnergy = 0;
  for (const o of objects) {
    if (o.room !== 'E1S1') continue;
    if (o.type === 'controller' && o.user === pid) {
      rcl = o.level ?? 0;
      progress = o.progress ?? 0;
    } else if (o.user === pid) {
      if (o.type === 'extension') extensions++;
      else if (o.type === 'creep') creeps++;
      else if (o.type === 'spawn') spawns++;
      else if (o.type === 'constructionSite') sites++;
    } else if (o.type === 'container') {
      containers++;
    }
    if (o.user === pid && ['spawn', 'extension', 'storage', 'tower'].includes(o.type)) {
      storedEnergy += o.store?.energy ?? o.energy ?? 0;
    }
  }
  return {username: player?.username || 'unknown', rcl, progress, extensions, creeps, spawns, containers, sites, storedEnergy};
}

function parseConsoleMilestones(stdout) {
  let rcl2Tick = null;
  let rcl3Tick = null;
  const interesting = [];
  for (const line of stdout.split('\n')) {
    const tickMatch = line.match(/@(\d+)\]/);
    const t = tickMatch ? Number(tickMatch[1]) : null;
    if (/(RCL|level|upgrade.*2|upgrade.*3|等级)/i.test(line)) {
      if (interesting.length < 30) interesting.push(line.slice(0, 180));
      if (t !== null && rcl2Tick === null && /(RCL\s*2|level\s*(?:->|:|=|to)?\s*2\b|升[到至]?\s*2)/i.test(line)) rcl2Tick = t;
      if (t !== null && rcl3Tick === null && /(RCL\s*3|level\s*(?:->|:|=|to)?\s*3\b|升[到至]?\s*3)/i.test(line)) rcl3Tick = t;
    }
  }
  return {rcl2Tick, rcl3Tick, interesting};
}

function runSerialSeed(seedMeta, botPath, botLabel, maxTicks) {
  const dir = mkdtempSync(resolve(SCRATCH_ROOT, `s${seedMeta.seed}-`));
  const saveDir = resolve(dir, 'save');
  const dbPath = resolve(dir, 'db.json');
  const t0 = Date.now();
  try {
    console.log(`[串行对照] 运行 ${botLabel} -> ${seedMeta.label} (seed=${seedMeta.seed}, ${maxTicks} tick)...`);
    const res = spawnSync(KREBS_BIN, [
      'bench',
      '--bots', '1',
      '--world', '1x1',
      '--seed', String(seedMeta.seed),
      '--ticks', String(maxTicks),
      '--warmup', '0',
      '--bot', botPath,
      '--save', saveDir,
      '--console',
    ], {
      encoding: 'utf8',
      env: {...process.env, TMPDIR: dir},
      maxBuffer: 128 * 1024 * 1024,
    });
    if (res.status !== 0) {
      throw new Error(`baseline failed seed=${seedMeta.seed}: ${(res.stderr || res.stdout).slice(0, 500)}`);
    }
    const wallSec = Number(((Date.now() - t0) / 1000).toFixed(2));
    const stdout = res.stdout || '';
    const measMatch = stdout.match(/measured:\s+(\d+) ticks in ([\d.]+) s = ([\d.]+) ticks\/s \(([\d.]+) ms\/tick\)/);
    const cpuMatch = stdout.match(/bot CPU ([\d.]+) ms/);
    const errMatch = stdout.match(/(\d+) runs ended in an error; the first: (.*)/);

    const exp = spawnSync(KREBS_BIN, ['--data', saveDir, 'export', dbPath], {
      encoding: 'utf8',
      env: {...process.env, TMPDIR: dir},
      maxBuffer: 64 * 1024 * 1024,
    });
    if (exp.status !== 0) throw new Error(`export failed seed=${seedMeta.seed}: ${exp.stderr}`);

    const standing = extractStanding(dbPath);
    const milestones = parseConsoleMilestones(stdout);
    const scoreInfo = computeScore({
      rcl: standing.rcl,
      progress: standing.progress,
      rcl2Tick: milestones.rcl2Tick,
      rcl3Tick: milestones.rcl3Tick,
      maxTicks,
    });
    const out = {
      seed: seedMeta.seed,
      label: seedMeta.label,
      ...standing,
      ...scoreInfo,
      rcl2Tick: milestones.rcl2Tick,
      rcl3Tick: milestones.rcl3Tick,
      rcl2TickSource: milestones.rcl2Tick !== null ? 'console' : (standing.rcl >= 2 ? 'unlogged' : 'not_reached'),
      rcl3TickSource: milestones.rcl3Tick !== null ? 'console' : (standing.rcl >= 3 ? 'unlogged' : 'not_reached'),
      wallSec,
      benchWallSec: measMatch ? Number(measMatch[2]) : null,
      ticksPerSec: measMatch ? Number(measMatch[3]) : null,
      botCpuMsPerTick: cpuMatch ? Number(cpuMatch[1]) : null,
      errors: errMatch ? Number(errMatch[1]) : 0,
      firstError: errMatch ? errMatch[2] : null,
      milestoneLogSample: milestones.interesting.slice(0, 8),
    };
    console.log(
      `  完成 seed=${seedMeta.seed}: RCL${out.rcl} | progress=${out.progress} | cum=${out.cumProgress} | ` +
      `score(不含未记录竞速)=${out.score} | ext=${out.extensions} | creeps=${out.creeps} | ` +
      `CPU=${out.botCpuMsPerTick ?? '?'}ms/t | wall=${out.wallSec}s | errors=${out.errors}`
    );
    return out;
  } finally {
    rmSync(dir, {recursive: true, force: true});
  }
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    printUsage();
    return;
  }

  const botPath = args.bot ? resolve(process.cwd(), String(args.bot)) : BASELINE_BOT;
  if (!botPath) {
    console.error('错误: 未指定外部对照 Bot 路径。');
    printUsage();
    process.exitCode = 1;
    return;
  }

  const botLabel = args.label ? String(args.label) : 'reference-rule-bot';
  const maxTicks = args.ticks !== undefined ? Number(args.ticks) : MAX_TICKS;
  if (!Number.isInteger(maxTicks) || maxTicks <= 0) {
    throw new Error(`Invalid --ticks: expected positive integer, got ${args.ticks}`);
  }
  const outPath = resolve(PROJECT_ROOT, args.out || 'data/baseline.json');

  const results = [];
  for (const s of ALL_SEEDS) {
    results.push(runSerialSeed(s, botPath, botLabel, maxTicks));
  }
  const trainRuns = results.slice(0, SEEDS.train.length);
  const blindRun = results.find(r => r.seed === SEEDS.blind.seed) || results[trainRuns.length];
  const trainMeanCum = Number((trainRuns.reduce((a, b) => a + b.cumProgress, 0) / trainRuns.length).toFixed(2));
  const trainMeanScore = Number((trainRuns.reduce((a, b) => a + b.score, 0) / trainRuns.length).toFixed(2));
  mkdirSync(resolve(outPath, '..'), {recursive: true});
  const payload = {
    meta: {
      createdAt: new Date().toISOString(),
      bot: botLabel,
      botLabel,
      maxTicks,
      mode: 'strict_serial',
    },
    runs: results,
    summary: {
      trainMeanCumProgress: trainMeanCum,
      trainMeanScore,
      blindCumProgress: blindRun.cumProgress,
      blindScore: blindRun.score,
    },
  };
  writeFileSync(outPath, JSON.stringify(payload, null, 2) + '\n', 'utf8');
  console.log(`\n外部对照 Bot (${botLabel}) 串行评估完成！已写入 ${outPath}`);
}

main();
