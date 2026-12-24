import {execFileSync, spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {KREBS_BIN, NET, PROJECT_ROOT, SEEDS, buildBotBundle, computeScore} from '../config.mjs';
import {extractChampion, loadCheckpoint, saveCheckpoint} from '../src/checkpoint.js';

const SCRATCH = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'benchmark-tmp')
  : resolve(PROJECT_ROOT, 'tmp/benchmark-tmp');

function stripExports(src) {
  return src
    .replace(/^module\.exports\s*=\s*\{[\s\S]*?\};?\s*$/gm, '')
    .replace(/^export\s+\{[\s\S]*?\};?\s*$/gm, '');
}

function buildV2FromRef(ref, checkpointPath, maxTicks) {
  const champ = extractChampion(loadCheckpoint(checkpointPath), NET);
  const files = ['src/planner-v2.js', 'src/worker-roles.js', 'src/remote-workers.js', 'src/commander-bot.js'];
  const parts = files.map(f => stripExports(execFileSync('git', ['show', `${ref}:evo/${f}`], {
    cwd: resolve(PROJECT_ROOT, '..'), encoding: 'utf8', maxBuffer: 32 * 1024 * 1024,
  })));
  return [
    `const __NET_SPEC = ${JSON.stringify(champ.topology)};`,
    `const __WEIGHTS = ${JSON.stringify(champ.weights)};`,
    `const __CFG = ${JSON.stringify({maxTicks, record: false, sampleEvery: 50})};`,
    ...parts,
  ].join('\n\n');
}

function runEval(bundle, seed, maxTicks) {
  return new Promise((resolvePromise, rejectPromise) => {
    mkdirSync(SCRATCH, {recursive: true});
    const dir = mkdtempSync(resolve(SCRATCH, 'run-'));
    const botFile = resolve(dir, 'main.js');
    writeFileSync(botFile, bundle, 'utf8');
    const child = spawn(KREBS_BIN, [
      'bench', '--bots', '1', '--world', '3x3', '--seed', String(seed),
      '--ticks', String(maxTicks), '--warmup', '0', '--bot', botFile, '--console',
    ], {env: {...process.env, TMPDIR: dir}, stdio: ['ignore', 'pipe', 'pipe']});
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', c => { stdout += c.toString('utf8'); });
    child.stderr.on('data', c => { stderr += c.toString('utf8'); });
    child.on('error', err => {
      rmSync(dir, {recursive: true, force: true});
      rejectPromise(err);
    });
    child.on('close', code => {
      rmSync(dir, {recursive: true, force: true});
      if (code !== 0) {
        rejectPromise(new Error(`krebs failed (seed=${seed}): ${(stderr || stdout).slice(-400)}`));
        return;
      }
      const errMatch = stdout.match(/(\d+) runs ended in an error; the first: (.*)/);
      let end = null;
      for (const line of stdout.split('\n')) {
        const idx = line.indexOf('EVO_END:');
        if (idx !== -1) end = JSON.parse(line.slice(idx + 8));
      }
      if (!end) {
        rejectPromise(new Error(`missing EVO_END (seed=${seed}): ${stdout.slice(-400)}`));
        return;
      }
      resolvePromise({...end, errors: errMatch ? Number(errMatch[1]) : 0, firstError: errMatch ? errMatch[2] : null});
    });
  });
}

async function runPool(tasks, concurrency) {
  const out = new Array(tasks.length);
  let next = 0;
  async function worker() {
    while (next < tasks.length) {
      const i = next++;
      out[i] = await tasks[i]();
    }
  }
  const n = Math.min(concurrency, tasks.length);
  await Promise.all(Array.from({length: n}, () => worker()));
  return out;
}

function meanOrNull(runs, key) {
  const vals = runs.map(r => r[key]).filter(v => v !== null && v !== undefined);
  return vals.length === 0 ? null : Math.round((vals.reduce((a, b) => a + b, 0) / vals.length) * 10) / 10;
}

function compactRun(r) {
  return {
    seed: r.seed, rcl: r.rcl, progress: r.progress, cumProgress: r.cumProgress,
    rcl2Tick: r.rcl2Tick ?? null, rcl3Tick: r.rcl3Tick ?? null,
    rcl4Tick: r.rcl4Tick ?? null, rcl5Tick: r.rcl5Tick ?? null, score: r.score,
    ext: r.ext ?? 0, extPlaced: r.extPlaced ?? 0, containers: r.containers ?? 0,
    sourceContainers: r.sourceContainers ?? 0, upgradeContainer: r.upgradeContainer ?? 0,
    hasStorage: r.hasStorage ?? 0, roadsBuilt: r.roadsBuilt ?? 0, roadPlanLen: r.roadPlanLen ?? 0,
    swampRatio: r.swampRatio ?? 0, remotesActive: r.remotesActive ?? 0,
    remoteEnergyDelivered: r.remoteEnergyDelivered ?? 0, damagedRatio: r.damagedRatio ?? 0,
    creeps: r.creeps ?? 0, totalSpawned: r.totalSpawned ?? 0,
    spawnsByAction: r.spawnsByAction ?? [], actionTicks: r.actionTicks ?? [],
    roleCounts: r.roleCounts ?? {}, errors: r.errors ?? 0, policyInfo: r.policyInfo ?? null,
  };
}

function summarizeInto(target, runs, ticksEvaluated) {
  const meanScore = runs.reduce((s, r) => s + r.score, 0) / runs.length;
  const meanCum = runs.reduce((s, r) => s + r.cumProgress, 0) / runs.length;
  target.meanScore = Math.round(meanScore * 100) / 100;
  target.meanCumProgress = Math.round(meanCum * 100) / 100;
  target.maxRcl = Math.max(...runs.map(r => r.rcl));
  target.meanRcl2Tick = meanOrNull(runs, 'rcl2Tick');
  target.rcl2Hits = runs.filter(r => r.rcl2Tick !== null && r.rcl2Tick !== undefined).length;
  target.meanRcl3Tick = meanOrNull(runs, 'rcl3Tick');
  target.rcl3Hits = runs.filter(r => r.rcl3Tick !== null && r.rcl3Tick !== undefined).length;
  target.meanRcl4Tick = meanOrNull(runs, 'rcl4Tick');
  target.meanRcl5Tick = meanOrNull(runs, 'rcl5Tick');
  target.ticksEvaluated = ticksEvaluated;
}

async function main() {
  const args = process.argv.slice(2);
  const opt = {};
  for (let i = 0; i < args.length; i += 2) opt[args[i].replace(/^--/, '')] = args[i + 1];
  const v2Ref = opt['v2-ref'] || 'f14cc42f210412d54486367513b8498b69043f03';
  const evoPath = resolve(PROJECT_ROOT, opt.input || 'data/evolution.json');
  const evo = JSON.parse(readFileSync(evoPath, 'utf8'));
  const topology = evo.meta.topology;
  const maxTicks = evo.meta.maxTicks || 10000;
  const longTicks = 15000;
  const seed = SEEDS.blind.seed;
  const extraSeed = SEEDS.extraBlind.seed;
  const trainSeeds = SEEDS.train.map(s => s.seed);

  const champ = extractChampion(loadCheckpoint(resolve(PROJECT_ROOT, 'checkpoints/v3-step1-champion.json')), topology);
  const v2ChampPath = resolve(PROJECT_ROOT, 'checkpoints/v2-longrun-gen19.json');
  const champBundle = buildBotBundle(champ.weights, {maxTicks, record: false}, topology);
  const champLongBundle = buildBotBundle(champ.weights, {maxTicks: longTicks, record: false}, topology);
  const gen1 = evo.gen1Typical;
  const gen1Bundle = gen1 ? buildBotBundle(gen1.weights, {maxTicks, record: false}, topology) : null;

  const v2Tasks = [
    () => runEval(buildV2FromRef(v2Ref, v2ChampPath, 10000), seed, 10000),
    () => runEval(buildV2FromRef(v2Ref, v2ChampPath, longTicks), seed, longTicks),
  ];
  const champTasks = [
    ...trainSeeds.map(s => () => runEval(champBundle, s, maxTicks)),
    () => runEval(champBundle, seed, maxTicks),
    () => runEval(champBundle, extraSeed, maxTicks),
    () => runEval(champLongBundle, seed, longTicks),
  ];
  const gen1Tasks = gen1 ? trainSeeds.map(s => () => runEval(gen1Bundle, s, maxTicks)) : [];
  const allTasks = [...v2Tasks, ...champTasks, ...gen1Tasks];
  const results = await runPool(allTasks, 8);

  const v2At10k = results[0];
  const v2At15k = results[1];
  const cOffset = 2;
  const cTrainRaw = results.slice(cOffset, cOffset + trainSeeds.length);
  const cBlind = results[cOffset + trainSeeds.length];
  const cExtra = results[cOffset + trainSeeds.length + 1];
  const cLong = results[cOffset + trainSeeds.length + 2];
  const g1Raw = results.slice(cOffset + champTasks.length);

  const totalFreshErrors = [...results.slice(2)].reduce((s, r) => s + (r.errors || 0), 0);
  summarizeInto(evo.best, cTrainRaw, maxTicks);
  evo.best.trainRuns = cTrainRaw.map(compactRun);
  evo.best.blindRun = compactRun(cBlind);
  evo.best.blindExtraRun = compactRun(cExtra);
  evo.best.blindRun15k = compactRun(cLong);
  evo.best.policyInfo = cBlind.policyInfo || null;
  if (gen1) {
    summarizeInto(gen1, g1Raw, maxTicks);
    gen1.runs = g1Raw.map(compactRun);
  }
  evo.meta.postReviewRefresh = {
    createdAt: new Date().toISOString(),
    note: 'R1 复审修复后用最新运行时在原权重上重评 best 与 gen1Typical；history、meta.totalRuns 与 totalWallSec 保留 16 代训练期原始记录。',
    freshRuns: champTasks.length + gen1Tasks.length,
    freshErrors: totalFreshErrors,
  };
  saveCheckpoint(evoPath, evo, true);

  const champPath = resolve(PROJECT_ROOT, 'checkpoints/v3-step1-champion.json');
  const champDoc = loadCheckpoint(champPath);
  champDoc.metrics = {
    gen: evo.best.gen,
    meanScore: evo.best.meanScore,
    meanCumProgress: evo.best.meanCumProgress,
    meanRcl2Tick: evo.best.meanRcl2Tick,
    meanRcl3Tick: evo.best.meanRcl3Tick,
    trainRuns: evo.best.trainRuns,
    blindRun: evo.best.blindRun,
    blindRun15k: evo.best.blindRun15k,
    blindExtraRun: evo.best.blindExtraRun,
    refreshedAfterR1Review: true,
  };
  saveCheckpoint(champPath, champDoc, true);

  const human = {
    label: '人类 RCL 5 无市场全自动竞速世界纪录',
    rcl: 5, rcl2Tick: 578, rcl3Tick: 2081, rcl4Tick: 4143, rcl5Tick: 8918,
    cumProgress: 585200,
    scoreAt15000: computeScore({rcl: 5, progress: 0, rcl2Tick: 578, rcl3Tick: 2081, rcl4Tick: 4143, rcl5Tick: 8918, maxTicks: 15000}).score,
  };
  const payload = {
    createdAt: new Date().toISOString(), seed, v2GitRef: v2Ref,
    humanWorldRecord: human,
    v2Champion: {at10000: v2At10k, at15000: v2At15k},
    v3Step1Champion: {
      refreshedWithCurrentRuntime: true,
      trainRuns: evo.best.trainRuns,
      blind10k: evo.best.blindRun,
      blindExtra10k: evo.best.blindExtraRun,
      blind15k: evo.best.blindRun15k,
    },
    postReviewRefresh: evo.meta.postReviewRefresh,
  };
  const outPath = resolve(PROJECT_ROOT, opt.out || 'data/v3-step1-benchmarks.json');
  writeFileSync(outPath, JSON.stringify(payload, null, 2) + '\n', 'utf8');
  console.log(`基线与当前运行时重评已写入 ${outPath}（v2 报错=${v2At10k.errors + v2At15k.errors}，v3 重评报错=${totalFreshErrors}）`);
  for (const [k, r] of [['v2@10k', v2At10k], ['v2@15k', v2At15k], ['v3@10k', cBlind], ['v3@15k', cLong], ['v3-extra@10k', cExtra]]) {
    console.log(`${k}: RCL${r.rcl} cum=${r.cumProgress} R2=${r.rcl2Tick} R3=${r.rcl3Tick} 外矿=${r.remoteEnergyDelivered} err=${r.errors}`);
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
