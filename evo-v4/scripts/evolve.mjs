/**
 * evo-v4 neuroevolution driver for local krebs sandbox.
 * Supports 3-rung successive halving funnel, RCL-3 auto-horizon (12k->25k),
 * blind-seed isolation, tick-0 spawn relocation, and lossless 949->TOTAL resume.
 */
import {spawn, spawnSync} from 'node:child_process';
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {cpus, tmpdir} from 'node:os';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  BOOTSTRAP_FUNNEL, buildBotBundle, createRng, DEFAULT_WORLD,
  KREBS_BIN, LEGACY_V4_WEIGHTS, LONG_FUNNEL, MAX_TICKS, mutateV4,
  PROJECT_ROOT, randomWeights, SEEDS, TOTAL_WEIGHTS, upgradeLegacyWeightsV4,
} from '../config.mjs';
import {decodeGenomeV4} from '../src/genome-v4.js';
import {crossoverWithDiscreteGatesV4, injectBoostPopulationV4, mutateWithGateWakeupV4, unlockEliteOrgansV4} from '../src/seed-v4.js';
import {selectInitialSpawnPos} from '../src/supply-v4.js';
import {prepareWorldCache, writePatchedSnapshot} from './world-cache.mjs';

function resolveScratchRoot() {
  if (process.env.SCREEPS_EVO_TMP) return resolve(process.env.SCREEPS_EVO_TMP, 'screeps-evo-v4-tmp');
  if (process.platform === 'linux' && existsSync('/dev/shm')) {
    const shm = '/dev/shm/screeps-evo-v4-tmp';
    try { mkdirSync(shm, {recursive: true}); return shm; } catch { /* fallback */ }
  }
  return resolve(tmpdir(), 'screeps-evo-v4-tmp');
}
const SCRATCH_ROOT = resolveScratchRoot();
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
    if (!allowBlind && SEEDS.blinds.includes(n)) throw new Error(`Blind seed ${n} is strictly isolated and cannot be used in training`);
    seen.add(n);
    out.push(n);
  }
  return out;
}

function getFunnelConfig(horizonMode = 'bootstrap', fixedTicks = MAX_TICKS, autoHorizon = true) {
  if (!autoHorizon) {
    const r3 = Math.max(1, Number(fixedTicks) || MAX_TICKS);
    if (r3 >= 6000) return {mode: 'fixed', rung1: Math.max(100, Math.round(r3 * 0.3)), rung2: Math.max(200, Math.round(r3 * 0.625)), rung3: r3};
    return {mode: 'fixed', rung1: 0, rung2: 0, rung3: r3};
  }
  return horizonMode === 'long' ? {...LONG_FUNNEL} : {...BOOTSTRAP_FUNNEL};
}

function computePromotionCounts(newcomerCount) {
  const n = Math.max(0, newcomerCount);
  const keep1 = Math.min(n, Math.max(1, Math.ceil(n * 0.5)));
  const keep2 = Math.min(keep1, Math.max(6, Math.ceil(n * 0.25)));
  return {keep1, keep2};
}

function rankCandidates(cands) {
  return cands.slice().sort((a, b) => {
    if ((b.stage || 1) !== (a.stage || 1)) return (b.stage || 1) - (a.stage || 1);
    if ((b.ticksEvaluated || 0) !== (a.ticksEvaluated || 0)) return (b.ticksEvaluated || 0) - (a.ticksEvaluated || 0);
    if (b.meanFitness !== a.meanFitness) return b.meanFitness - a.meanFitness;
    return b.meanScore - a.meanScore;
  });
}

function buildWarmStartPopulation(priorWeights, popSize, rng, totalWeights = TOTAL_WEIGHTS) {
  const validLen = Array.isArray(priorWeights) && (priorWeights.length === totalWeights || priorWeights.length === LEGACY_V4_WEIGHTS);
  if (!validLen || !priorWeights.every(v => typeof v === 'number' && Number.isFinite(v))) {
    throw new Error(`Invalid warm-start weights: expected ${totalWeights} (or ${LEGACY_V4_WEIGHTS}) finite numbers`);
  }
  const isLegacy = priorWeights.length === LEGACY_V4_WEIGHTS && totalWeights === TOTAL_WEIGHTS;
  const warmCount = Math.max(1, Math.floor(popSize * 0.25));
  const safeBase = isLegacy ? upgradeLegacyWeightsV4(priorWeights, {activateExploration: false}) : priorWeights.slice();
  const pop = [safeBase];
  for (let i = 1; i < warmCount; i++) {
    const seedW = isLegacy ? upgradeLegacyWeightsV4(priorWeights, {rng, activateExploration: true}) : priorWeights;
    pop.push(mutateV4(seedW, rng, 0.25, 0.5));
  }
  while (pop.length < popSize) pop.push(randomWeights(rng, 0.7, totalWeights));
  return {pop, warmCount, freshCount: pop.length - warmCount, upgradedFromLegacy: isLegacy};
}

function upgradeLegacyCheckpoint(ckpt, elites, rng) {
  let upgraded = 0;
  const pop = (ckpt.population || []).map((w, i) => {
    if (Array.isArray(w) && w.length === LEGACY_V4_WEIGHTS) {
      upgraded++;
      if (i < elites) return upgradeLegacyWeightsV4(w, {activateExploration: false});
      return mutateV4(upgradeLegacyWeightsV4(w, {rng, activateExploration: true}), rng, 0.10, 0.35);
    }
    return w;
  });
  const eliteCache = (ckpt.eliteCache || []).map(e => {
    if (e && Array.isArray(e.weights) && e.weights.length === LEGACY_V4_WEIGHTS) {
      return {...e, weights: upgradeLegacyWeightsV4(e.weights, {activateExploration: false})};
    }
    return e;
  });
  let bestEver = ckpt.bestEver || null;
  if (bestEver && Array.isArray(bestEver.weights) && bestEver.weights.length === LEGACY_V4_WEIGHTS) {
    bestEver = {...bestEver, weights: upgradeLegacyWeightsV4(bestEver.weights, {activateExploration: false})};
  }
  return {population: pop, eliteCache, bestEver, upgraded};
}

function assertSameScaleFinalists(cands, expectedTicks) {
  for (const c of cands) {
    if ((c.stage || 1) === 3 && c.ticksEvaluated !== expectedTicks) {
      throw new Error(`Horizon mismatch among stage-3 finalists: got ${c.ticksEvaluated}, expected ${expectedTicks}`);
    }
  }
}

function tournamentPick(ranked, rng, k = 3) {
  const cap = Math.min(ranked.length, Math.max(4, Math.ceil(ranked.length * 0.75)));
  let best = ranked[Math.floor(rng() * cap)];
  for (let i = 1; i < k; i++) {
    const c = ranked[Math.floor(rng() * cap)];
    if ((c.stage || 1) > (best.stage || 1) || ((c.stage || 1) === (best.stage || 1) && c.meanFitness > best.meanFitness)) best = c;
  }
  return best;
}

function resolveKrebsSpawnCommand(krebsBin, args, {platform = process.platform, tasksetAvailable = false, pinCores = true, workerSlot = null, cpuCount = 1} = {}) {
  const hasRT = args.some(a => a === '--runner-threads' || (typeof a === 'string' && a.startsWith('--runner-threads=')));
  const krebsArgs = hasRT ? args.slice() : [...args, '--runner-threads', '1'];
  if (pinCores && platform === 'linux' && tasksetAvailable && Number.isInteger(workerSlot) && workerSlot >= 0 && cpuCount > 1) {
    return {command: 'taskset', args: ['-c', String(workerSlot % cpuCount), krebsBin, ...krebsArgs]};
  }
  return {command: krebsBin, args: krebsArgs};
}

function runOneEval(bundle, seed, maxTicks, world, worldCache, pinOpts = {}, spawnPos = null) {
  return new Promise((resolvePromise, rejectPromise) => {
    const dir = mkdtempSync(resolve(SCRATCH_ROOT, 'run-'));
    const botFile = resolve(dir, 'main.js');
    let args;
    try {
      writeFileSync(botFile, bundle, 'utf8');
      const tpl = worldCache ? worldCache.getTemplate(seed) : null;
      if (tpl) {
        const snapDir = resolve(dir, 'snap');
        writePatchedSnapshot(tpl, bundle, snapDir, spawnPos);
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
    const cmd = resolveKrebsSpawnCommand(KREBS_BIN, args, pinOpts);
    const child = spawn(cmd.command, cmd.args, {env: {...process.env, TMPDIR: dir}, stdio: ['ignore', 'pipe', 'pipe']});
    let stdout = '', stderr = '';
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
  if (!tasks.length) return [];
  const results = new Array(tasks.length);
  let next = 0, stopped = false, firstErr = null;
  async function worker(slot) {
    while (!stopped) {
      const idx = next++;
      if (idx >= tasks.length) return;
      try { results[idx] = await tasks[idx](slot); } catch (err) {
        if (!stopped) { stopped = true; firstErr = err; }
        return;
      }
    }
  }
  const ws = [];
  for (let i = 0; i < Math.min(Math.max(1, concurrency), tasks.length); i++) ws.push(worker(i));
  await Promise.allSettled(ws);
  if (stopped) throw firstErr;
  return results;
}

function summarizeCandidate(weights, runs, stage, ticksEvaluated) {
  const n = runs.length;
  const sum = (fn) => runs.reduce((s, r) => s + (fn(r) || 0), 0);
  const mergedBodies = {};
  for (const r of runs) {
    for (const [k, v] of Object.entries(r.uniqueBodies || {})) mergedBodies[k] = (mergedBodies[k] || 0) + v;
  }
  return {
    weights, runs, stage, ticksEvaluated,
    meanScore: Number((sum(r => r.score) / n).toFixed(4)),
    meanFitness: Number((sum(r => r.fitness ?? r.score) / n).toFixed(4)),
    meanCumProgress: Number((sum(r => r.cumProgress) / n).toFixed(2)),
    maxRcl: Math.max(...runs.map(r => r.rcl || 1)),
    totalPulls: sum(r => r.pullActions),
    totalConcurrent: sum(r => r.concurrentHandFootTicks),
    totalErrors: sum(r => r.errors),
    totalReserveActions: sum(r => r.reserveActions),
    totalRenewActions: sum(r => r.renewActions),
    totalDropActions: sum(r => r.dropActions),
    totalRemoteEnergy: sum(r => r.remoteHarvestedEnergy),
    uniqueBodies: mergedBodies,
  };
}

function saveJson(filePath, obj) {
  mkdirSync(dirname(filePath), {recursive: true});
  writeFileSync(filePath, JSON.stringify(obj, null, 2), 'utf8');
}

function compactSummary(c) {
  return {
    stage: c.stage, ticksEvaluated: c.ticksEvaluated,
    meanScore: c.meanScore, meanFitness: c.meanFitness, meanCumProgress: c.meanCumProgress,
    maxRcl: c.maxRcl, totalPulls: c.totalPulls, totalConcurrent: c.totalConcurrent,
    totalReserveActions: c.totalReserveActions || 0,
    totalRenewActions: c.totalRenewActions || 0, totalDropActions: c.totalDropActions || 0,
    totalRemoteEnergy: c.totalRemoteEnergy || 0, totalErrors: c.totalErrors, uniqueBodies: c.uniqueBodies,
    runs: c.runs.map(r => ({
      seed: r.seed, rcl: r.rcl, progress: r.progress, cumProgress: r.cumProgress,
      score: r.score, fitness: r.fitness, rcl2Tick: r.rcl2Tick, rcl3Tick: r.rcl3Tick,
      rcl4Tick: r.rcl4Tick, creeps: r.creeps, totalSpawned: r.totalSpawned,
      uniqueBodies: r.uniqueBodies, zeroMoveSpawned: r.zeroMoveSpawned,
      pullActions: r.pullActions, concurrentHandFootTicks: r.concurrentHandFootTicks,
      dualHandTicks: r.dualHandTicks, harvestedEnergy: r.harvestedEnergy,
      remoteHarvestedEnergy: r.remoteHarvestedEnergy || 0, deliveredSpawnEnergy: r.deliveredSpawnEnergy,
      extPlaced: r.extPlaced, contPlaced: r.contPlaced, storagePlaced: r.storagePlaced, roadsPlaced: r.roadsPlaced,
      extBuilt: r.extBuilt || 0, contBuilt: r.contBuilt || 0, storageBuilt: r.storageBuilt || 0,
      roadsBuilt: r.roadsBuilt || 0, energyCap: r.energyCap || 0,
      remotesSeen: r.remotesSeen || 0, remotesReserved: r.remotesReserved || 0,
      reserveActions: r.reserveActions || 0, renewActions: r.renewActions || 0, dropActions: r.dropActions || 0,
      spawnPos: r.spawnPos || null, errors: r.errors,
    })),
  };
}

async function evalBatch(items, ticks, stage, trainSeeds, world, worldCache, workers, opts = {}) {
  if (!items.length) return [];
  const evalRunner = opts.evalRunner || runOneEval;
  const pinOpts = opts.pinOpts || {};
  const bundles = items.map(it => buildBotBundle(it.weights, {maxTicks: ticks}));
  const genomes = worldCache && typeof worldCache.getRoomGeo === 'function' ? items.map(it => decodeGenomeV4(it.weights)) : null;
  const numSeeds = trainSeeds.length;
  const flatTasks = [];
  for (let i = 0; i < items.length; i++) {
    for (let s = 0; s < numSeeds; s++) {
      const bundle = bundles[i], seed = trainSeeds[s];
      const spawnPos = genomes ? selectInitialSpawnPos(genomes[i], worldCache.getRoomGeo(seed)) : null;
      flatTasks.push(workerSlot => evalRunner(bundle, seed, ticks, world, worldCache, {...pinOpts, workerSlot}, spawnPos));
    }
  }
  const flatResults = await runPool(flatTasks, workers);
  return items.map((it, i) => ({
    idx: it.idx,
    ...summarizeCandidate(it.weights, flatResults.slice(i * numSeeds, (i + 1) * numSeeds), stage, ticks),
  }));
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const trainSeeds = args.seeds ? parseSeeds(args.seeds, Boolean(args['allow-blind-seed'])) : SEEDS.train.map(s => s.seed);
  const world = String(args.world || DEFAULT_WORLD);
  const gens = Number(args.gens || 8);
  const popSize = Number(args.pop || 20);
  const elites = Math.min(Number(args.elites ?? 4), Math.max(1, Math.floor(popSize / 2)));
  const immigrants = Math.min(Number(args.immigrants ?? 3), Math.max(0, popSize - elites - 1));
  const autoHorizon = !args['no-auto-horizon'];
  const fixedTicks = Number(args.ticks || MAX_TICKS);
  const workers = Math.max(1, Number(args.workers || 8));
  const cpuCount = Math.max(1, cpus().length || 1);
  const pinCores = !args['no-pin-cores'];
  const tasksetAvailable = process.platform === 'linux' && pinCores && spawnSync('taskset', ['--version'], {stdio: 'ignore'}).status === 0;
  const pinOpts = {platform: process.platform, tasksetAvailable, pinCores, cpuCount};
  const rngSeed = Number(args.seed || 20261224);
  const outPath = resolve(process.cwd(), args.out || resolve(PROJECT_ROOT, 'data/v4-phase4-pilot.json'));
  const ckptPath = resolve(process.cwd(), args['checkpoint-out'] || resolve(PROJECT_ROOT, 'data/v4-phase4-pilot-ckpt.json'));

  let rng = createRng(rngSeed);
  let pop = [], startGen = 1, history = [], bestEver = null, eliteCache = [];
  let horizonMode = 'bootstrap', currentFinalTicks = getFunnelConfig('bootstrap', fixedTicks, autoHorizon).rung3;
  let totalErrors = 0, stagnant = 0, lastBestFit = -Infinity;

  if (args.resume && existsSync(resolve(process.cwd(), args.resume))) {
    const ckpt = JSON.parse(readFileSync(resolve(process.cwd(), args.resume), 'utf8'));
    rng = createRng(ckpt.rngSeed || rngSeed, ckpt.rngState);
    const up = upgradeLegacyCheckpoint(ckpt, elites, rng);
    pop = up.population; eliteCache = up.eliteCache; bestEver = up.bestEver;
    startGen = (ckpt.generation || 0) + 1;
    history = ckpt.history || [];
    horizonMode = ckpt.horizonMode || 'bootstrap';
    currentFinalTicks = ckpt.currentFinalTicks || getFunnelConfig(horizonMode, fixedTicks, autoHorizon).rung3;
    totalErrors = ckpt.totalErrors || 0;
    console.log(`[evo-v4] resumed ${args.resume} at gen ${startGen} (mode=${horizonMode}, finalTicks=${currentFinalTicks}, upgraded=${up.upgraded})`);
    if (args['boost-priors']) {
      const b = injectBoostPopulationV4(pop, eliteCache, elites, rng);
      pop = b.population;
      console.log(`[evo-v4] boost-priors injected: priors=${b.priorCount}+${b.siblingCount}, unlocked=${b.unlockedCount}, preservedElites=${b.preservedElites}`);
    }
  } else if (args['warm-start']) {
    const wsPath = resolve(process.cwd(), String(args['warm-start']));
    if (!existsSync(wsPath)) throw new Error(`Warm-start file not found: ${wsPath}`);
    const wsData = JSON.parse(readFileSync(wsPath, 'utf8'));
    const prior = (wsData.champion && wsData.champion.weights) || (wsData.bestEver && wsData.bestEver.weights) || null;
    const built = buildWarmStartPopulation(prior, popSize, rng, TOTAL_WEIGHTS);
    pop = built.pop;
    console.log(`[evo-v4] warm-start ${args['warm-start']} loaded (prior=${built.warmCount}, fresh=${built.freshCount}, legacy=${built.upgradedFromLegacy})`);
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
    const initF = getFunnelConfig(horizonMode, fixedTicks, autoHorizon);
    console.log(`[evo-v4] weights=${TOTAL_WEIGHTS} seeds=[${trainSeeds.join(',')}] pop=${popSize} gens=${gens} autoHorizon=${autoHorizon} mode=${horizonMode} rungs=[${initF.rung1},${initF.rung2},${initF.rung3}] workers=${workers}`);
    console.log(`[evo-v4] scratch=${SCRATCH_ROOT} cpus=${cpuCount} pinCores=${pinCores} taskset=${tasksetAvailable}`);

    for (let gen = startGen; gen <= gens; gen++) {
      const gStart = Date.now();
      const funnel = getFunnelConfig(horizonMode, fixedTicks, autoHorizon);
      currentFinalTicks = funnel.rung3;
      const validElites = [], newcomerItems = [];
      for (let i = 0; i < pop.length; i++) {
        if (i < eliteCache.length && eliteCache[i] && eliteCache[i].ticksEvaluated === funnel.rung3 && eliteCache[i].stage === 3) {
          validElites.push({idx: i, ...eliteCache[i], weights: pop[i]});
        } else newcomerItems.push({idx: i, weights: pop[i]});
      }
      const useFunnel = funnel.rung1 > 0 && funnel.rung2 > funnel.rung1 && funnel.rung3 > funnel.rung2 && newcomerItems.length > 0;
      let finalNewcomers;
      if (useFunnel) {
        const {keep1, keep2} = computePromotionCounts(newcomerItems.length);
        const r1 = await evalBatch(newcomerItems, funnel.rung1, 1, trainSeeds, world, worldCache, workers, {pinOpts});
        const r2 = await evalBatch(rankCandidates(r1).slice(0, keep1), funnel.rung2, 2, trainSeeds, world, worldCache, workers, {pinOpts});
        const r3 = await evalBatch(rankCandidates(r2).slice(0, keep2), funnel.rung3, 3, trainSeeds, world, worldCache, workers, {pinOpts});
        const byIdx = new Map(r1.map(c => [c.idx, c]));
        for (const c of r2) byIdx.set(c.idx, c);
        for (const c of r3) byIdx.set(c.idx, c);
        finalNewcomers = Array.from(byIdx.values());
      } else {
        finalNewcomers = await evalBatch(newcomerItems, funnel.rung3, 3, trainSeeds, world, worldCache, workers, {pinOpts});
      }
      let finalPool = validElites.concat(finalNewcomers);
      assertSameScaleFinalists(finalPool, funnel.rung3);
      let ranked = rankCandidates(finalPool);
      const genErrors = finalNewcomers.reduce((s, c) => s + (c.totalErrors || 0), 0);
      totalErrors += genErrors;

      let expandedThisGen = false;
      if (autoHorizon && horizonMode === 'bootstrap' && finalPool.some(c => (c.maxRcl || 1) >= 3)) {
        horizonMode = 'long';
        currentFinalTicks = getFunnelConfig('long', fixedTicks, true).rung3;
        expandedThisGen = true;
        console.log(`[evo-v4] RCL >= 3 reached in gen ${gen}! Expanding horizon 12000 -> ${currentFinalTicks} and re-evaluating top ${elites} elites...`);
        const reevaled = await evalBatch(ranked.slice(0, elites).map((c, i) => ({idx: i, weights: c.weights})), currentFinalTicks, 3, trainSeeds, world, worldCache, workers, {pinOpts});
        totalErrors += reevaled.reduce((s, c) => s + (c.totalErrors || 0), 0);
        ranked = rankCandidates(reevaled);
        bestEver = {gen, ...compactSummary(ranked[0]), weights: ranked[0].weights};
        lastBestFit = ranked[0].meanFitness; stagnant = 0;
      } else {
        const best = ranked[0];
        const sameScaleBest = !bestEver || bestEver.ticksEvaluated !== currentFinalTicks;
        if (sameScaleBest || best.meanFitness > bestEver.meanFitness || (best.meanFitness === bestEver.meanFitness && best.meanScore > bestEver.meanScore)) {
          bestEver = {gen, ...compactSummary(best), weights: best.weights};
        }
        if (best.meanFitness > lastBestFit + 1e-3) { stagnant = 0; lastBestFit = best.meanFitness; }
        else stagnant++;
      }

      const best = ranked[0];
      const stage3Only = ranked.filter(c => c.stage === 3 && c.ticksEvaluated === currentFinalTicks);
      const statPool = stage3Only.length ? stage3Only : ranked;
      const meanFit = Number((statPool.reduce((s, c) => s + c.meanFitness, 0) / statPool.length).toFixed(4));
      const meanScr = Number((statPool.reduce((s, c) => s + c.meanScore, 0) / statPool.length).toFixed(4));
      const bodySample = Object.entries(best.uniqueBodies || {}).slice(0, 6).map(([k, v]) => `${k}x${v}`).join(',');
      const genSec = ((Date.now() - gStart) / 1000).toFixed(1);
      const builtStr = `ext=${best.runs.map(r => r.extBuilt || 0).join('/')} cont=${best.runs.map(r => r.contBuilt || 0).join('/')} rd=${best.runs.map(r => r.roadsBuilt || 0).join('/')}`;
      console.log(
        `[gen ${gen}/${gens}] mode=${horizonMode}(${currentFinalTicks}) bestFit=${best.meanFitness} bestCum=${best.meanCumProgress} ` +
        `maxRCL=${best.maxRcl} meanFit=${meanFit} ${builtStr} remE=${best.totalRemoteEnergy} res=${best.totalReserveActions} ` +
        `ren=${best.totalRenewActions} drp=${best.totalDropActions} pulls=${best.totalPulls} err=${genErrors} bodies=[${bodySample}] (${genSec}s)`
      );
      history.push({
        gen, horizonMode, finalTicks: currentFinalTicks, expandedThisGen,
        bestFitness: best.meanFitness, bestScore: best.meanScore, bestCumProgress: best.meanCumProgress,
        meanFitness: meanFit, meanScore: meanScr, maxRcl: best.maxRcl,
        pulls: best.totalPulls, concurrent: best.totalConcurrent,
        remoteEnergy: best.totalRemoteEnergy, reserveActions: best.totalReserveActions,
        renewActions: best.totalRenewActions, dropActions: best.totalDropActions,
        errors: genErrors, uniqueBodies: best.uniqueBodies, wallSec: Number(genSec),
      });
      const nextPop = [], nextEliteCache = [];
      for (let i = 0; i < elites && i < ranked.length; i++) {
        nextPop.push(ranked[i].weights.slice()); nextEliteCache.push({...ranked[i]});
      }
      const useUnlockedImm = ranked.length > 0 && ranked[0].meanFitness > 1000;
      const unlockedImm = useUnlockedImm ? Math.ceil(immigrants * 0.67) : 0;
      const donorPool = Math.min(4, elites, ranked.length);
      for (let i = 0; i < unlockedImm; i++) nextPop.push(unlockEliteOrgansV4(ranked[Math.floor(rng() * donorPool)].weights, rng, 'auto'));
      for (let i = unlockedImm; i < immigrants; i++) nextPop.push(randomWeights(rng, 0.7, TOTAL_WEIGHTS));
      const rate = Math.min(0.22, 0.08 + stagnant * 0.03);
      const sigma = Math.min(0.85, 0.35 + stagnant * 0.12);
      while (nextPop.length < popSize) {
        const p1 = tournamentPick(ranked, rng, 3).weights, p2 = tournamentPick(ranked, rng, 3).weights;
        nextPop.push(mutateWithGateWakeupV4(rng() < 0.75 ? crossoverWithDiscreteGatesV4(p1, p2, rng) : p1.slice(), rng, rate, sigma));
      }
      saveJson(ckptPath, {generation: gen, rngSeed, rngState: rng.getState(), horizonMode, currentFinalTicks, population: nextPop, eliteCache: nextEliteCache, history, bestEver, totalErrors});
      pop = nextPop; eliteCache = nextEliteCache;
    }

    const totalSec = Number(((Date.now() - tStart) / 1000).toFixed(1));
    saveJson(outPath, {version: 'evo-v4-phase4', weightsCount: TOTAL_WEIGHTS, seeds: trainSeeds, world, gens, popSize, elites, immigrants, autoHorizon, horizonMode, finalTicks: currentFinalTicks, totalErrors, totalWallSec: totalSec, history, champion: bestEver});
    console.log(`[evo-v4] done in ${totalSec}s | mode=${horizonMode}(${currentFinalTicks}) | totalErrors=${totalErrors} | saved ${outPath}`);
  } finally {
    if (worldCache) worldCache.cleanup();
  }
}

export {assertSameScaleFinalists, buildWarmStartPopulation, computePromotionCounts, evalBatch, getFunnelConfig, rankCandidates, resolveKrebsSpawnCommand, runPool, upgradeLegacyCheckpoint};

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(err => { console.error('[evo-v4] fatal:', err); process.exit(1); });
}
