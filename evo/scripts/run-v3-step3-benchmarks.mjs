import {execFileSync, spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve} from 'node:path';
import {buildBotBundle, computeScore, GENE_COUNT, KREBS_BIN, NET, PROJECT_ROOT, SEEDS, netWeightCount} from '../config.mjs';
import {loadCheckpoint, saveCheckpoint} from '../src/checkpoint.js';
import {buildBodyFromRecipe, decodeGenome} from '../src/genome.js';

const SCRATCH = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'benchmark-tmp')
  : resolve(tmpdir(), 'evo-v3-step3-benchmark-tmp');

const REFS = {
  v2: 'f14cc42f210412d54486367513b8498b69043f03',
  v3step1: 'ce0d170c84be101dffddebd8e91fc2dd3257b68e',
  v3step2: '0af64a57b5fd709a3562393817204418c304ff00',
};

function stripExports(src) {
  return src
    .replace(/^module\.exports\s*=\s*\{[\s\S]*?\};?\s*$/gm, '')
    .replace(/^export\s+\{[\s\S]*?\};?\s*$/gm, '');
}

function buildFromRef(ref, checkpointPath, maxTicks, files) {
  const champ = loadCheckpoint(checkpointPath);
  const parts = files.map(f => stripExports(execFileSync('git', ['show', `${ref}:evo/${f}`], {
    cwd: resolve(PROJECT_ROOT, '..'), encoding: 'utf8', maxBuffer: 32 * 1024 * 1024,
  })));
  return [
    `const __NET_SPEC = ${JSON.stringify(champ.topology || NET)};`,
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
      resolvePromise(compact({seed, ...end, errors}, maxTicks));
    });
  });
}

function compact(r, maxTicks) {
  const horizon = r.tick || maxTicks;
  const s = computeScore({
    rcl: r.rcl, progress: r.progress, rcl2Tick: r.rcl2Tick ?? null, rcl3Tick: r.rcl3Tick ?? null,
    rcl4Tick: r.rcl4Tick ?? null, rcl5Tick: r.rcl5Tick ?? null, maxTicks: horizon,
  });
  return {
    seed: r.seed, tick: r.tick, rcl: r.rcl, progress: r.progress, cumProgress: r.cumProgress,
    rcl2Tick: r.rcl2Tick ?? null, rcl3Tick: r.rcl3Tick ?? null, rcl4Tick: r.rcl4Tick ?? null, rcl5Tick: r.rcl5Tick ?? null,
    score: s.score, scoreRaw: r.score, scoreCurrentFormula: s.score,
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
  const evoPath = resolve(PROJECT_ROOT, opt.input || 'data/v3-step3-evolution.json');
  const evo = JSON.parse(readFileSync(evoPath, 'utf8'));
  const topology = evo.meta.topology || NET;
  const maxTicks = evo.meta.maxTicks || 10000;
  const longTicks = 15000;
  const trainSeeds = SEEDS.train.map(s => s.seed);
  const seed = SEEDS.blind.seed;
  const extraSeed = SEEDS.extraBlind.seed;

  const step2Doc = loadCheckpoint(resolve(PROJECT_ROOT, 'checkpoints/v3-step2-champion.json'));
  const step1Doc = loadCheckpoint(resolve(PROJECT_ROOT, 'checkpoints/v3-step1-champion.json'));
  const v2Files = ['src/planner-v2.js', 'src/worker-roles.js', 'src/remote-workers.js', 'src/commander-bot.js'];
  const s1Files = ['src/genome.js', 'src/placement.js', 'src/planner-v2.js', 'src/worker-roles.js', 'src/remote-workers.js', 'src/commander-bot.js'];
  const s2Files = ['src/genome.js', 'src/action-mask.js', 'src/placement.js', 'src/planner-v2.js', 'src/worker-roles.js', 'src/remote-workers.js', 'src/commander-bot.js'];

  const w = evo.best.weights;
  const champB10 = buildBotBundle(w, {maxTicks, record: false}, topology);
  const champB15 = buildBotBundle(w, {maxTicks: longTicks, record: false}, topology);

  const tasks = [
    ...trainSeeds.map(s => () => runEval(champB10, s, maxTicks)),
    () => runEval(champB10, seed, maxTicks),
    () => runEval(champB10, extraSeed, maxTicks),
    () => runEval(champB15, seed, longTicks),
    () => runEval(buildFromRef(REFS.v2, resolve(PROJECT_ROOT, 'checkpoints/v2-longrun-gen19.json'), maxTicks, v2Files), seed, maxTicks),
    () => runEval(buildFromRef(REFS.v2, resolve(PROJECT_ROOT, 'checkpoints/v2-longrun-gen19.json'), longTicks, v2Files), seed, longTicks),
    () => runEval(buildFromRef(REFS.v2, resolve(PROJECT_ROOT, 'checkpoints/v2-longrun-gen19.json'), maxTicks, v2Files), extraSeed, maxTicks),
    () => runEval(buildFromRef(REFS.v3step1, resolve(PROJECT_ROOT, 'checkpoints/v3-step1-champion.json'), maxTicks, s1Files), seed, maxTicks),
    () => runEval(buildFromRef(REFS.v3step1, resolve(PROJECT_ROOT, 'checkpoints/v3-step1-champion.json'), longTicks, s1Files), seed, longTicks),
    () => runEval(buildFromRef(REFS.v3step1, resolve(PROJECT_ROOT, 'checkpoints/v3-step1-champion.json'), maxTicks, s1Files), extraSeed, maxTicks),
    () => runEval(buildFromRef(REFS.v3step2, resolve(PROJECT_ROOT, 'checkpoints/v3-step2-champion.json'), maxTicks, s2Files), seed, maxTicks),
    () => runEval(buildFromRef(REFS.v3step2, resolve(PROJECT_ROOT, 'checkpoints/v3-step2-champion.json'), longTicks, s2Files), seed, longTicks),
    () => runEval(buildFromRef(REFS.v3step2, resolve(PROJECT_ROOT, 'checkpoints/v3-step2-champion.json'), maxTicks, s2Files), extraSeed, maxTicks),
  ];
  const all = await runPool(tasks, 8);
  const cTrain = all.slice(0, 3);
  const cBlind = all[3], cExtra = all[4], cLong = all[5];
  const v2At10k = all[6], v2At15k = all[7], v2Extra = all[8];
  const s1At10k = all[9], s1At15k = all[10], s1Extra = all[11];
  const s2At10k = all[12], s2At15k = all[13], s2Extra = all[14];

  const freshErrors = all.reduce((s, r) => s + (r.errors || 0), 0);
  if (freshErrors > 0) throw new Error(`fresh benchmark runs had ${freshErrors} errors`);

  const deterministicMatch = Boolean(
    evo.best.blindRun && evo.best.blindRun.cumProgress === cBlind.cumProgress && evo.best.blindRun.score === cBlind.score &&
    evo.best.blindExtraRun && evo.best.blindExtraRun.cumProgress === cExtra.cumProgress &&
    evo.best.blindRun15k && evo.best.blindRun15k.cumProgress === cLong.cumProgress
  );
  if (!deterministicMatch) throw new Error('v3-step3 champion blind evaluation is not bit-reproducible after evolution');

  const s2Archived = step2Doc.metrics && step2Doc.metrics.blindRun;
  const s2ArchiveMatch = Boolean(s2Archived && s2Archived.cumProgress === s2At10k.cumProgress);
  const s1Archived = step1Doc.metrics && step1Doc.metrics.blindRun;
  const s1ArchiveMatch = Boolean(s1Archived && s1Archived.cumProgress === s1At10k.cumProgress);

  const meanCum = (runs) => Math.round((runs.reduce((s, r) => s + r.cumProgress, 0) / runs.length) * 100) / 100;
  const meanScore = (runs) => Math.round((runs.reduce((s, r) => s + r.score, 0) / runs.length) * 100) / 100;
  evo.best.trainRuns = cTrain;
  evo.best.meanScore = meanScore(cTrain);
  evo.best.meanCumProgress = meanCum(cTrain);
  evo.best.blindRun = cBlind;
  evo.best.blindExtraRun = cExtra;
  evo.best.blindRun15k = cLong;
  evo.best.policyInfo = cBlind.policyInfo || null;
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
  saveCheckpoint(resolve(PROJECT_ROOT, 'checkpoints/v3-step3-champion.json'), {
    version: 3,
    name: 'v3-step3-champion',
    topology,
    geneCount: GENE_COUNT,
    maxTicks,
    source: '纯随机白板起步（无 warm-start），27 策略基因 + 纯物理交通/双槽/容量底座，Stage1/2 同一纯 computeScore',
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
  }, true);

  const human = {
    label: '人类 RCL 5 无市场全自动竞速世界纪录（异图参考标尺）',
    rcl: 5, rcl2Tick: 578, rcl3Tick: 2081, rcl4Tick: 4143, rcl5Tick: 8918, cumProgress: 585200,
    scoreAt15000: computeScore({rcl: 5, progress: 0, rcl2Tick: 578, rcl3Tick: 2081, rcl4Tick: 4143, rcl5Tick: 8918, maxTicks: 15000}).score,
    scoreAt10000: computeScore({rcl: 4, progress: 0, rcl2Tick: 578, rcl3Tick: 2081, rcl4Tick: 4143, maxTicks: 10000}).score,
  };
  const payload = {
    createdAt: new Date().toISOString(), seed, extraSeed, gitRefs: REFS,
    scoringFormula: 'cumProgress + R2*0.05 + R3*12 + R4*35 + R5*100（maxTicks 按各场时长）',
    deterministicMatch,
    deterministicMatchAfterEvolution: deterministicMatch,
    freshErrors,
    errors: freshErrors,
    archiveCrossCheck: {v3Step2ArchiveMatch: s2ArchiveMatch, v3Step1ArchiveMatch: s1ArchiveMatch},
    humanWorldRecord: human,
    v2Champion: {at10000: v2At10k, at15000: v2At15k, extraAt10000: v2Extra},
    v3Step1Champion: {blind10k: s1At10k, blind15k: s1At15k, blindExtra10k: s1Extra},
    v3Step2Champion: {blind10k: s2At10k, blind15k: s2At15k, blindExtra10k: s2Extra, archivedBlind10kMatch: s2ArchiveMatch},
    v3Step3Champion: {gen: evo.best.gen, trainRuns: cTrain, blind10k: cBlind, blindExtra10k: cExtra, blind15k: cLong},
  };
  writeFileSync(resolve(PROJECT_ROOT, 'data/v3-step3-benchmarks.json'), JSON.stringify(payload, null, 2) + '\n', 'utf8');
  for (const [label, r] of [['s3@10k', cBlind], ['s3@15k', cLong], ['s3-extra@10k', cExtra], ['s2@10k', s2At10k], ['s1@10k', s1At10k], ['v2@10k', v2At10k]]) {
    console.log(`${label}: RCL${r.rcl} cum=${r.cumProgress} score=${r.score} R2=${r.rcl2Tick} R3=${r.rcl3Tick} ext=${r.ext} 容器=${r.containers} 外矿=${r.remotesActive}(运回${r.remoteEnergyDelivered}) err=${r.errors}`);
  }
  console.log(`v3-step3 冠军归档与四代统一对照已写入，deterministicMatch=${deterministicMatch}, archiveCrossCheck=${JSON.stringify(payload.archiveCrossCheck)}`);
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
