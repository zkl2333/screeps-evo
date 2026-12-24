import {execFileSync, spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve} from 'node:path';
import {buildBotBundle, computeScore, GENE_COUNT, KREBS_BIN, NET, PROJECT_ROOT, SEEDS, netWeightCount} from '../config.mjs';
import {loadCheckpoint, saveCheckpoint} from '../src/checkpoint.js';
import {buildBodyFromRecipe, decodeGenome} from '../src/genome.js';

const SCRATCH = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'benchmark-tmp')
  : resolve(tmpdir(), 'evo-v3-step2-benchmark-tmp');

function stripExports(src) {
  return src
    .replace(/^module\.exports\s*=\s*\{[\s\S]*?\};?\s*$/gm, '')
    .replace(/^export\s+\{[\s\S]*?\};?\s*$/gm, '');
}

function buildV2FromRef(ref, checkpointPath, maxTicks) {
  const champ = loadCheckpoint(checkpointPath);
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
      const errors = errMatch ? Number(errMatch[1]) : 0;
      resolvePromise(withComparable({seed, ...end, errors, firstError: errMatch ? errMatch[2] : null}, maxTicks));
    });
  });
}

function withComparable(r, maxTicks) {
  const horizon = r.tick || maxTicks;
  const s = computeScore({
    rcl: r.rcl, progress: r.progress, rcl2Tick: r.rcl2Tick ?? null, rcl3Tick: r.rcl3Tick ?? null,
    rcl4Tick: r.rcl4Tick ?? null, rcl5Tick: r.rcl5Tick ?? null, maxTicks: horizon,
  });
  return {...r, scoreCurrentFormula: s.score};
}

function compact(r) {
  return {
    seed: r.seed, tick: r.tick, rcl: r.rcl, progress: r.progress, cumProgress: r.cumProgress,
    rcl2Tick: r.rcl2Tick ?? null, rcl3Tick: r.rcl3Tick ?? null, rcl4Tick: r.rcl4Tick ?? null, rcl5Tick: r.rcl5Tick ?? null,
    score: r.score, scoreCurrentFormula: r.scoreCurrentFormula ?? r.score,
    ext: r.ext ?? 0, extPlaced: r.extPlaced ?? 0, containers: r.containers ?? 0,
    sourceContainers: r.sourceContainers ?? 0, upgradeContainer: r.upgradeContainer ?? 0,
    hasStorage: r.hasStorage ?? 0, roadsBuilt: r.roadsBuilt ?? 0, roadPlanLen: r.roadPlanLen ?? 0,
    remotesActive: r.remotesActive ?? 0, remoteEnergyDelivered: r.remoteEnergyDelivered ?? 0,
    creeps: r.creeps ?? 0, totalSpawned: r.totalSpawned ?? 0, roleCounts: r.roleCounts ?? {},
    spawnsByAction: r.spawnsByAction ?? [], actionTicks: r.actionTicks ?? [],
    errors: r.errors ?? 0, policyInfo: r.policyInfo ?? null,
  };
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
  await Promise.all(Array.from({length: Math.min(concurrency, tasks.length)}, () => worker()));
  return out;
}

function mean(values) {
  const vals = values.filter(v => v !== null && v !== undefined);
  return vals.length ? Math.round((vals.reduce((a, b) => a + b, 0) / vals.length) * 10) / 10 : null;
}

async function main() {
  const args = process.argv.slice(2);
  const opt = {};
  for (let i = 0; i < args.length; i += 2) opt[args[i].replace(/^--/, '')] = args[i + 1];
  const evoPath = resolve(PROJECT_ROOT, opt.input || 'data/v3-step2-evolution.json');
  const evo = JSON.parse(readFileSync(evoPath, 'utf8'));
  const topology = evo.meta.topology;
  const maxTicks = evo.meta.maxTicks || 10000;
  const longTicks = 15000;
  const trainSeeds = SEEDS.train.map(s => s.seed);
  const seed = SEEDS.blind.seed;
  const extraSeed = SEEDS.extraBlind.seed;

  const w = evo.best.weights;
  const champBundle = buildBotBundle(w, {maxTicks, record: false}, topology);
  const champLong = buildBotBundle(w, {maxTicks: longTicks, record: false}, topology);
  const v2Path = resolve(PROJECT_ROOT, 'checkpoints/v2-longrun-gen19.json');
  const v2Ref = 'f14cc42f210412d54486367513b8498b69043f03';
  const cTasks = [
    ...trainSeeds.map(s => () => runEval(champBundle, s, maxTicks)),
    () => runEval(champBundle, seed, maxTicks),
    () => runEval(champBundle, extraSeed, maxTicks),
    () => runEval(champLong, seed, longTicks),
    () => runEval(buildV2FromRef(v2Ref, v2Path, 10000), seed, 10000),
    () => runEval(buildV2FromRef(v2Ref, v2Path, longTicks), seed, longTicks),
  ];
  const all = await runPool(cTasks, 8);
  const cTrain = all.slice(0, 3).map(compact);
  const cBlind = compact(all[3]);
  const cExtra = compact(all[4]);
  const cLong = compact(all[5]);
  const v2At10k = compact(all[6]);
  const v2At15k = compact(all[7]);
  const freshErrors = all.reduce((s, r) => s + (r.errors || 0), 0);
  if (freshErrors > 0) throw new Error(`fresh benchmark runs had ${freshErrors} errors`);

  const deterministicMatch = evo.best.blindRun && evo.best.blindRun.cumProgress === cBlind.cumProgress && evo.best.blindRun.score === cBlind.score;
  if (!deterministicMatch) throw new Error('champion blind evaluation is not bit-reproducible after evolution');

  const meanCum = (runs) => Math.round((runs.reduce((s, r) => s + r.cumProgress, 0) / runs.length) * 100) / 100;
  const meanScore = (runs) => Math.round((runs.reduce((s, r) => s + r.score, 0) / runs.length) * 100) / 100;
  evo.best.trainRuns = cTrain;
  evo.best.meanScore = meanScore(cTrain);
  evo.best.meanCumProgress = meanCum(cTrain);
  evo.best.blindRun = cBlind;
  evo.best.blindExtraRun = cExtra;
  evo.best.blindRun15k = cLong;
  evo.best.policyInfo = all[3].policyInfo || null;
  saveCheckpoint(evoPath, evo, true);

  const mlpCount = netWeightCount(topology);
  const decodedFull = decodeGenome(w, topology);
  const {mlpWeights, ...decodedPolicy} = decodedFull;
  const budgets = [200, 300, 550, 800, 1300, 1800];
  const sampleBodies = {};
  for (const role of ['harvester', 'remoteHarvester', 'hauler', 'remoteHauler', 'upgrader', 'builder']) {
    sampleBodies[role] = Object.fromEntries(budgets.map(b => {
      const body = buildBodyFromRecipe(role, b, decodedFull.recipes[role]);
      return [b, body ? {parts: body.length, work: body.filter(p => p === 'work').length, carry: body.filter(p => p === 'carry').length, move: body.filter(p => p === 'move').length, cost: body.reduce((s, p) => s + ({work: 100, carry: 50, move: 50, claim: 600}[p] || 0), 0)} : null];
    }));
  }
  const champDoc = {
    version: 3,
    name: 'v3-step2-champion',
    topology,
    geneCount: GENE_COUNT,
    maxTicks,
    source: '纯随机白板起步（无 warm-start），双物理通道温度采样 + 蓄力锁，Stage1/2 同一纯 computeScore',
    lineage: {generation: evo.best.gen, trainSeeds, config: evo.meta.config, totalRuns: evo.meta.totalRuns, totalErrors: evo.meta.totalErrors, totalWallSec: evo.meta.totalWallSec, warmStartFrom: evo.meta.warmStartFrom},
    strategyGeneValues: w.slice(mlpCount),
    decodedPolicy: {...decodedPolicy, mlpWeightCount: mlpWeights.length},
    sampleBodies,
    metrics: {
      gen: evo.best.gen, meanScore: evo.best.meanScore, meanCumProgress: evo.best.meanCumProgress,
      meanRcl2Tick: mean(cTrain.map(r => r.rcl2Tick)), meanRcl3Tick: mean(cTrain.map(r => r.rcl3Tick)),
      trainRuns: cTrain, blindRun: cBlind, blindRun15k: cLong, blindExtraRun: cExtra,
    },
    weights: w,
  };
  saveCheckpoint(resolve(PROJECT_ROOT, 'checkpoints/v3-step2-champion.json'), champDoc, true);

  const s1Doc = loadCheckpoint(resolve(PROJECT_ROOT, 'checkpoints/v3-step1-champion.json'));
  const sm = s1Doc.metrics;
  const step1 = {
    source: 'v3-step1-champion.json 原运行时归档（R1 复审后同权重重评），scoreCurrentFormula 为按 step2 新公式事后统一折算',
    trainRuns: (sm.trainRuns || []).map(r => withComparable(r, 10000)),
    blind10k: withComparable(sm.blindRun, 10000),
    blindExtra10k: withComparable(sm.blindExtraRun, 10000),
    blind15k: withComparable(sm.blindRun15k, 15000),
  };
  const human = {
    label: '人类 RCL 5 无市场全自动竞速世界纪录（异图参考标尺）',
    rcl: 5, rcl2Tick: 578, rcl3Tick: 2081, rcl4Tick: 4143, rcl5Tick: 8918, cumProgress: 585200,
    scoreAt15000: computeScore({rcl: 5, progress: 0, rcl2Tick: 578, rcl3Tick: 2081, rcl4Tick: 4143, rcl5Tick: 8918, maxTicks: 15000}).score,
  };
  const payload = {
    createdAt: new Date().toISOString(), seed, v2GitRef: v2Ref,
    scoringFormula: 'cumProgress + R2*0.05 + R3*12 + R4*35 + R5*100（maxTicks 按各场时长）',
    deterministicMatchAfterEvolution: deterministicMatch,
    freshErrors,
    humanWorldRecord: human,
    v2Champion: {at10000: v2At10k, at15000: v2At15k},
    v3Step1Champion: step1,
    v3Step2Champion: {gen: evo.best.gen, trainRuns: cTrain, blind10k: cBlind, blindExtra10k: cExtra, blind15k: cLong},
  };
  writeFileSync(resolve(PROJECT_ROOT, 'data/v3-step2-benchmarks.json'), JSON.stringify(payload, null, 2) + '\n', 'utf8');
  for (const [label, r] of [['s2@10k', cBlind], ['s2@15k', cLong], ['s2-extra@10k', cExtra], ['v2@10k', v2At10k], ['v2@15k', v2At15k]]) {
    console.log(`${label}: RCL${r.rcl} cum=${r.cumProgress} R2=${r.rcl2Tick} R3=${r.rcl3Tick} ext=${r.ext} 外矿=${r.remotesActive}(运回${r.remoteEnergyDelivered}) err=${r.errors}`);
  }
  console.log(`v3-step2 冠军归档、统一对照与 benchmarks 已写入，deterministicMatch=${deterministicMatch}`);
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
