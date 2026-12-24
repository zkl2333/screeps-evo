/**
 * evo-v4 neuroevolution driver for local krebs sandbox.
 * Supports elites, tournament selection, uniform/arithmetic crossover, adaptive Gaussian mutation,
 * immigrants, two-stage elimination, blind-seed isolation, and lossless checkpoint resume.
 */
import {spawn} from 'node:child_process';
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, resolve} from 'node:path';
import {
  buildBotBundle,
  createRng,
  crossoverV4,
  DEFAULT_STAGE1_KEEP,
  DEFAULT_STAGE1_TICKS,
  DEFAULT_WORLD,
  KREBS_BIN,
  MAX_TICKS,
  mutateV4,
  PROJECT_ROOT,
  randomWeights,
  SEEDS,
  TOTAL_WEIGHTS,
} from '../config.mjs';
import {prepareWorldCache, writePatchedSnapshot} from './world-cache.mjs';

const SCRATCH_ROOT = resolve(tmpdir(), 'screeps-evo-v4-tmp');
mkdirSync(SCRATCH_ROOT, {recursive: true});

function parseArgs(argv) {
  const opts = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    const eq = a.indexOf('=');
    if (eq !== -1) opts[a.slice(2, eq)] = a.slice(eq + 1);
    else if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) opts[a.slice(2)] = argv[++i];
    else opts[a.slice(2)] = true;
  }
  return opts;
}

function parseSeeds(raw, allowBlind = false) {
  const parts = String(raw).split(',').map(s => s.trim()).filter(Boolean);
  if (!parts.length) throw new Error('Invalid --seeds: empty list');
  const seen = new Set();
  const out = [];
  for (const p of parts) {
    if (!/^[0-9]+$/.test(p)) throw new Error(`Invalid --seeds token: ${p}`);
    const n = Number(p);
    if (!Number.isSafeInteger(n) || n <= 0) throw new Error(`Invalid --seeds value: ${p}`);
    if (seen.has(n)) throw new Error(`Duplicate seed in --seeds: ${n}`);
    if (!allowBlind && SEEDS.blinds.includes(n)) {
      throw new Error(`Blind seed ${n} is strictly isolated and cannot be used in training`);
    }
    seen.add(n);
    out.push(n);
  }
  return out;
}

function runOneEval(bundle, seed, maxTicks, world, worldCache) {
  return new Promise((resolvePromise, rejectPromise) => {
    const dir = mkdtempSync(resolve(SCRATCH_ROOT, 'run-'));
    const botFile = resolve(dir, 'main.js');
    let args;
    try {
      writeFileSync(botFile, bundle, 'utf8');
      const tpl = worldCache ? worldCache.getTemplate(seed) : null;
      if (tpl) {
        const snapDir = resolve(dir, 'snap');
        writePatchedSnapshot(tpl, bundle, snapDir);
        args = ['bench', '--bots', '1', '--load', snapDir, '--world', world, '--seed', String(seed),
          '--ticks', String(maxTicks), '--warmup', '0', '--bot', botFile, '--runner-threads', '1', '--console'];
      } else {
        args = ['bench', '--bots', '1', '--world', world, '--seed', String(seed),
          '--ticks', String(maxTicks), '--warmup', '0', '--bot', botFile, '--runner-threads', '1', '--console'];
      }
    } catch (err) {
      rmSync(dir, {recursive: true, force: true});
      return rejectPromise(err);
    }
    const child = spawn(KREBS_BIN, args, {env: {...process.env, TMPDIR: dir}, stdio: ['ignore', 'pipe', 'pipe']});
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', c => { stdout += c.toString('utf8'); });
    child.stderr.on('data', c => { stderr += c.toString('utf8'); });
    child.on('error', err => { rmSync(dir, {recursive: true, force: true}); rejectPromise(err); });
    child.on('close', code => {
      rmSync(dir, {recursive: true, force: true});
      if (code !== 0) return rejectPromise(new Error(`krebs exit ${code} (seed=${seed}): ${(stderr || stdout).slice(0, 400)}`));
      const lines = stdout.split('\n');
      let endObj = null;
      for (let i = lines.length - 1; i >= 0; i--) {
        const idx = lines[i].indexOf('EVO_END:');
        if (idx !== -1) { endObj = JSON.parse(lines[i].slice(idx + 8)); break; }
      }
      const errMatch = stdout.match(/(\d+) runs ended in an error; the first: (.*)/);
      const errors = errMatch ? Number(errMatch[1]) : 0;
      if (!endObj) return rejectPromise(new Error(`missing EVO_END (seed=${seed}, errors=${errors}): ${errMatch ? errMatch[2] : stdout.slice(-400)}`));
      resolvePromise({seed, ...endObj, errors});
    });
  });
}

async function runPool(tasks, concurrency) {
  const results = new Array(tasks.length);
  let next = 0;
  let stopped = false;
  let firstErr = null;
  async function worker() {
    while (!stopped) {
      const idx = next++;
      if (idx >= tasks.length) return;
      try { results[idx] = await tasks[idx](); } catch (err) {
        if (!stopped) { stopped = true; firstErr = err; }
        return;
      }
    }
  }
  const ws = [];
  for (let i = 0; i < Math.min(concurrency, tasks.length); i++) ws.push(worker());
  await Promise.allSettled(ws);
  if (stopped) throw firstErr;
  return results;
}

function summarizeCandidate(weights, runs, stage, ticksEvaluated) {
  const n = runs.length;
  const meanScore = runs.reduce((s, r) => s + (r.score || 0), 0) / n;
  const meanFitness = runs.reduce((s, r) => s + (r.fitness ?? r.score ?? 0), 0) / n;
  const meanCum = runs.reduce((s, r) => s + (r.cumProgress || 0), 0) / n;
  const maxRcl = Math.max(...runs.map(r => r.rcl || 1));
  const totalPulls = runs.reduce((s, r) => s + (r.pullActions || 0), 0);
  const totalConcurrent = runs.reduce((s, r) => s + (r.concurrentHandFootTicks || 0), 0);
  const totalErrors = runs.reduce((s, r) => s + (r.errors || 0), 0);
  const mergedBodies = {};
  for (const r of runs) {
    for (const [k, v] of Object.entries(r.uniqueBodies || {})) {
      mergedBodies[k] = (mergedBodies[k] || 0) + v;
    }
  }
  return {
    weights,
    runs,
    stage,
    ticksEvaluated,
    meanScore: Number(meanScore.toFixed(4)),
    meanFitness: Number(meanFitness.toFixed(4)),
    meanCumProgress: Number(meanCum.toFixed(2)),
    maxRcl,
    totalPulls,
    totalConcurrent,
    totalErrors,
    uniqueBodies: mergedBodies,
  };
}

function rankCandidates(cands) {
  return cands.slice().sort((a, b) => {
    if ((b.stage || 1) !== (a.stage || 1)) return (b.stage || 1) - (a.stage || 1);
    if (b.meanFitness !== a.meanFitness) return b.meanFitness - a.meanFitness;
    return b.meanScore - a.meanScore;
  });
}

function tournamentPick(ranked, rng, k = 3) {
  const cap = Math.min(ranked.length, Math.max(4, Math.ceil(ranked.length * 0.75)));
  let best = ranked[Math.floor(rng() * cap)];
  for (let i = 1; i < k; i++) {
    const c = ranked[Math.floor(rng() * cap)];
    if ((c.stage || 1) > (best.stage || 1) || ((c.stage || 1) === (best.stage || 1) && c.meanFitness > best.meanFitness)) {
      best = c;
    }
  }
  return best;
}

function saveJson(filePath, obj) {
  mkdirSync(dirname(filePath), {recursive: true});
  writeFileSync(filePath, JSON.stringify(obj, null, 2), 'utf8');
}

function compactSummary(c) {
  return {
    stage: c.stage,
    ticksEvaluated: c.ticksEvaluated,
    meanScore: c.meanScore,
    meanFitness: c.meanFitness,
    meanCumProgress: c.meanCumProgress,
    maxRcl: c.maxRcl,
    totalPulls: c.totalPulls,
    totalConcurrent: c.totalConcurrent,
    totalErrors: c.totalErrors,
    uniqueBodies: c.uniqueBodies,
    runs: c.runs.map(r => ({
      seed: r.seed, rcl: r.rcl, progress: r.progress, cumProgress: r.cumProgress,
      score: r.score, fitness: r.fitness, rcl2Tick: r.rcl2Tick, rcl3Tick: r.rcl3Tick,
      creeps: r.creeps, totalSpawned: r.totalSpawned, uniqueBodies: r.uniqueBodies,
      zeroMoveSpawned: r.zeroMoveSpawned, pullActions: r.pullActions,
      concurrentHandFootTicks: r.concurrentHandFootTicks, dualHandTicks: r.dualHandTicks,
      harvestedEnergy: r.harvestedEnergy, deliveredSpawnEnergy: r.deliveredSpawnEnergy,
      extPlaced: r.extPlaced, contPlaced: r.contPlaced, storagePlaced: r.storagePlaced,
      roadsPlaced: r.roadsPlaced, errors: r.errors,
    })),
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const trainSeeds = args.seeds ? parseSeeds(args.seeds, Boolean(args['allow-blind-seed'])) : SEEDS.train.map(s => s.seed);
  const world = String(args.world || DEFAULT_WORLD);
  const gens = Number(args.gens || 6);
  const popSize = Number(args.pop || 24);
  const elites = Math.min(Number(args.elites ?? 4), Math.max(1, Math.floor(popSize / 2)));
  const immigrants = Math.min(Number(args.immigrants ?? 4), Math.max(0, popSize - elites - 1));
  const maxTicks = Number(args.ticks || MAX_TICKS);
  const stage1Ticks = args['stage1-ticks'] !== undefined ? Number(args['stage1-ticks']) : (maxTicks > 2500 ? DEFAULT_STAGE1_TICKS : 0);
  const stage1Keep = Math.min(popSize, Number(args['stage1-keep'] || DEFAULT_STAGE1_KEEP));
  const workers = Math.max(1, Number(args.workers || 8));
  const rngSeed = Number(args.seed || 20261224);
  const outPath = resolve(process.cwd(), args.out || resolve(PROJECT_ROOT, 'data/v4-pilot.json'));
  const ckptPath = resolve(process.cwd(), args['checkpoint-out'] || resolve(PROJECT_ROOT, 'data/v4-pilot-ckpt.json'));

  let rng = createRng(rngSeed);
  let pop = [];
  let startGen = 1;
  let history = [];
  let bestEver = null;
  let totalErrors = 0;
  let stagnant = 0;
  let lastBestFit = -Infinity;

  if (args.resume && existsSync(resolve(process.cwd(), args.resume))) {
    const ckpt = JSON.parse(readFileSync(resolve(process.cwd(), args.resume), 'utf8'));
    rng = createRng(ckpt.rngSeed || rngSeed, ckpt.rngState);
    pop = ckpt.population;
    startGen = (ckpt.generation || 0) + 1;
    history = ckpt.history || [];
    bestEver = ckpt.bestEver || null;
    totalErrors = ckpt.totalErrors || 0;
    console.log(`[evo-v4] resumed from ${args.resume} at gen ${startGen}`);
  } else {
    for (let i = 0; i < popSize; i++) pop.push(randomWeights(rng, 0.7, TOTAL_WEIGHTS));
  }

  let worldCache = null;
  const tStart = Date.now();
  try {
    if (!args['no-world-cache']) {
      worldCache = await prepareWorldCache({
        seeds: trainSeeds, world, krebsBin: KREBS_BIN, rootDir: SCRATCH_ROOT, concurrency: Math.min(4, trainSeeds.length),
      });
    }
    console.log(`[evo-v4] weights=${TOTAL_WEIGHTS} seeds=[${trainSeeds.join(',')}] pop=${popSize} gens=${gens} ticks=${maxTicks} stage1=${stage1Ticks} keep=${stage1Keep} workers=${workers}`);

    for (let gen = startGen; gen <= gens; gen++) {
      const gStart = Date.now();
      const useTwoStage = stage1Ticks > 0 && stage1Ticks < maxTicks && stage1Keep < pop.length;
      const evalTicks1 = useTwoStage ? stage1Ticks : maxTicks;

      const stage1Tasks = pop.map((w, idx) => async () => {
        const bundle = buildBotBundle(w, {maxTicks: evalTicks1});
        const runs = [];
        for (const seed of trainSeeds) runs.push(await runOneEval(bundle, seed, evalTicks1, world, worldCache));
        return {idx, ...summarizeCandidate(w, runs, useTwoStage ? 1 : 2, evalTicks1)};
      });
      const stage1Results = await runPool(stage1Tasks, workers);

      let finalPool = stage1Results;
      if (useTwoStage) {
        const sorted1 = rankCandidates(stage1Results);
        const promoted = sorted1.slice(0, stage1Keep);
        const stage2Tasks = promoted.map(c => async () => {
          const bundle = buildBotBundle(c.weights, {maxTicks});
          const runs = [];
          for (const seed of trainSeeds) runs.push(await runOneEval(bundle, seed, maxTicks, world, worldCache));
          return {idx: c.idx, ...summarizeCandidate(c.weights, runs, 2, maxTicks)};
        });
        const stage2Results = await runPool(stage2Tasks, workers);
        const byIdx = new Map(stage2Results.map(r => [r.idx, r]));
        finalPool = stage1Results.map(c => byIdx.get(c.idx) || c);
      }

      const ranked = rankCandidates(finalPool);
      const genErrors = ranked.reduce((s, c) => s + c.totalErrors, 0);
      totalErrors += genErrors;
      const best = ranked[0];
      const stage2Only = ranked.filter(c => c.stage === 2);
      const statPool = stage2Only.length ? stage2Only : ranked;
      const meanFit = Number((statPool.reduce((s, c) => s + c.meanFitness, 0) / statPool.length).toFixed(4));
      const meanScr = Number((statPool.reduce((s, c) => s + c.meanScore, 0) / statPool.length).toFixed(4));

      if (!bestEver || best.meanFitness > bestEver.meanFitness || (best.meanFitness === bestEver.meanFitness && best.meanScore > bestEver.meanScore)) {
        bestEver = {gen, ...compactSummary(best), weights: best.weights};
      }
      if (best.meanFitness > lastBestFit + 1e-3) { stagnant = 0; lastBestFit = best.meanFitness; }
      else stagnant++;

      const bodySample = Object.entries(best.uniqueBodies || {}).slice(0, 6).map(([k, v]) => `${k}x${v}`).join(',');
      const genSec = ((Date.now() - gStart) / 1000).toFixed(1);
      console.log(
        `[gen ${gen}/${gens}] bestFit=${best.meanFitness} bestScore=${best.meanScore} bestCum=${best.meanCumProgress} ` +
        `maxRCL=${best.maxRcl} meanFit=${meanFit} meanScore=${meanScr} pulls=${best.totalPulls} ` +
        `conc=${best.totalConcurrent} err=${genErrors} bodies=[${bodySample}] (${genSec}s)`
      );

      history.push({
        gen,
        bestFitness: best.meanFitness,
        bestScore: best.meanScore,
        bestCumProgress: best.meanCumProgress,
        meanFitness: meanFit,
        meanScore: meanScr,
        maxRcl: best.maxRcl,
        pulls: best.totalPulls,
        concurrent: best.totalConcurrent,
        errors: genErrors,
        uniqueBodies: best.uniqueBodies,
        wallSec: Number(genSec),
      });

      const nextPop = [];
      for (let i = 0; i < elites && i < ranked.length; i++) nextPop.push(ranked[i].weights.slice());
      for (let i = 0; i < immigrants; i++) nextPop.push(randomWeights(rng, 0.7, TOTAL_WEIGHTS));
      const rate = Math.min(0.22, 0.08 + stagnant * 0.03);
      const sigma = Math.min(0.85, 0.35 + stagnant * 0.12);
      while (nextPop.length < popSize) {
        const p1 = tournamentPick(ranked, rng, 3).weights;
        const p2 = tournamentPick(ranked, rng, 3).weights;
        const child = rng() < 0.75 ? crossoverV4(p1, p2, rng) : p1.slice();
        nextPop.push(mutateV4(child, rng, rate, sigma));
      }

      saveJson(ckptPath, {
        generation: gen,
        rngSeed,
        rngState: rng.getState(),
        population: nextPop,
        history,
        bestEver,
        totalErrors,
      });
      pop = nextPop;
    }

    const totalSec = Number(((Date.now() - tStart) / 1000).toFixed(1));
    saveJson(outPath, {
      version: 'evo-v4-prototype',
      weightsCount: TOTAL_WEIGHTS,
      seeds: trainSeeds,
      world,
      gens,
      popSize,
      elites,
      immigrants,
      maxTicks,
      stage1Ticks,
      stage1Keep,
      totalErrors,
      totalWallSec: totalSec,
      history,
      champion: bestEver,
    });
    console.log(`[evo-v4] done in ${totalSec}s | totalErrors=${totalErrors} | saved ${outPath}`);
  } finally {
    if (worldCache) worldCache.cleanup();
  }
}

main().catch(err => {
  console.error('[evo-v4] fatal:', err);
  process.exit(1);
});
