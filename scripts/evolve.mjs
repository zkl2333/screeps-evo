import {spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {basename, resolve} from 'node:path';
import {
  buildBotBundle,
  createRng,
  crossoverUniform,
  EVO_CONFIG,
  KREBS_BIN,
  MAX_TICKS,
  mutateGaussian,
  NET,
  netWeightCount,
  PROJECT_ROOT,
  randomWeights,
  SEEDS,
} from '../config.mjs';
import {
  extractChampion,
  loadCheckpoint,
  saveCheckpoint,
  seedPopulationFromWarmStart,
  widenWeights,
} from '../src/checkpoint.js';

const SCRATCH_ROOT = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'evo-tmp')
  : resolve(tmpdir(), 'screeps-evo-tmp');
mkdirSync(SCRATCH_ROOT, {recursive: true});

function parseArgs(argv) {
  const opts = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--')) continue;
    const eqIdx = arg.indexOf('=');
    let key;
    let val;
    if (eqIdx !== -1) {
      key = arg.slice(2, eqIdx);
      val = arg.slice(eqIdx + 1);
    } else {
      key = arg.slice(2);
      if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) {
        val = argv[++i];
      } else {
        val = true;
      }
    }
    opts[key] = val;
  }
  return opts;
}

function parsePositiveInt(val, name) {
  const n = Number(val);
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error(`Invalid --${name}: expected positive integer, got ${val}`);
  }
  return n;
}

function printUsage() {
  console.log(`用法: node scripts/evolve.mjs [选项]
  --gens <n>              目标总代数（默认 ${EVO_CONFIG.generations}）
  --pop <n>               每代种群规模（默认 ${EVO_CONFIG.population}）
  --ticks <n>             单局评估时长 tick（默认 ${MAX_TICKS}）
  --workers <n>           并发 worker 数（默认 ${EVO_CONFIG.workers}）
  --seed <n>              随机数种子（默认 ${EVO_CONFIG.rngSeed}）
  --out <file>            进化结果输出路径（默认 data/evolution.json）
  --checkpoint-out <file> 每代完整种群断点输出路径（默认 data/checkpoint-latest.json）
  --warm-start <file>     从已有权重/进化结果热启动（拓扑扩张时自动无损扩维）
  --resume <file>         从完整种群断点无损续训
  --help                  显示帮助信息`);
}

function runOneEval(bundle, seed, maxTicks) {
  return new Promise((resolvePromise, rejectPromise) => {
    const dir = mkdtempSync(resolve(SCRATCH_ROOT, 'run-'));
    const botFile = resolve(dir, 'main.js');
    writeFileSync(botFile, bundle, 'utf8');
    const args = [
      'bench',
      '--bots', '1',
      '--world', '1x1',
      '--seed', String(seed),
      '--ticks', String(maxTicks),
      '--warmup', '0',
      '--bot', botFile,
      '--console',
    ];
    const child = spawn(KREBS_BIN, args, {
      env: {...process.env, TMPDIR: dir},
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', chunk => { stdout += chunk.toString('utf8'); });
    child.stderr.on('data', chunk => { stderr += chunk.toString('utf8'); });
    child.on('error', err => {
      rmSync(dir, {recursive: true, force: true});
      rejectPromise(err);
    });
    child.on('close', code => {
      rmSync(dir, {recursive: true, force: true});
      if (code !== 0) {
        return rejectPromise(new Error(`krebs exit ${code} (seed=${seed}): ${stderr.slice(0, 400) || stdout.slice(0, 400)}`));
      }
      const lines = stdout.split('\n');
      let endObj = null;
      for (let i = lines.length - 1; i >= 0; i--) {
        const idx = lines[i].indexOf('EVO_END:');
        if (idx !== -1) {
          endObj = JSON.parse(lines[i].slice(idx + 8));
          break;
        }
      }
      const errMatch = stdout.match(/(\d+) runs ended in an error; the first: (.*)/);
      const errors = errMatch ? Number(errMatch[1]) : 0;
      const measMatch = stdout.match(/measured:\s+(\d+) ticks in ([\d.]+) s = ([\d.]+) ticks\/s \(([\d.]+) ms\/tick\)/);
      if (!endObj) {
        return rejectPromise(new Error(`missing EVO_END (seed=${seed}, errors=${errors}): ${errMatch ? errMatch[2] : stdout.slice(-400)}`));
      }
      resolvePromise({
        seed,
        ...endObj,
        errors,
        wallSec: measMatch ? Number(measMatch[2]) : null,
      });
    });
  });
}

async function runPool(tasks, concurrency) {
  const results = new Array(tasks.length);
  let next = 0;
  async function worker() {
    while (true) {
      const idx = next++;
      if (idx >= tasks.length) return;
      results[idx] = await tasks[idx]();
    }
  }
  const pool = [];
  for (let i = 0; i < Math.min(concurrency, tasks.length); i++) pool.push(worker());
  await Promise.all(pool);
  return results;
}

function tournamentPick(ranked, rng, k = 3) {
  const poolCap = Math.min(ranked.length, 16);
  let best = ranked[Math.floor(rng() * poolCap)];
  for (let i = 1; i < k; i++) {
    const cand = ranked[Math.floor(rng() * poolCap)];
    if (cand.meanScore > best.meanScore) best = cand;
  }
  return best;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    printUsage();
    return;
  }
  if (args.resume && args['warm-start']) {
    throw new Error('--resume 与 --warm-start 不能同时使用');
  }

  const outPath = resolve(PROJECT_ROOT, args.out || 'data/evolution.json');
  const ckptPath = resolve(PROJECT_ROOT, args['checkpoint-out'] || 'data/checkpoint-latest.json');
  const trainSeeds = SEEDS.train.map(s => s.seed);
  const blindSeed = SEEDS.blind.seed;

  let topology = {...NET};
  let maxTicks = args.ticks !== undefined ? parsePositiveInt(args.ticks, 'ticks') : MAX_TICKS;
  let generations = args.gens !== undefined ? parsePositiveInt(args.gens, 'gens') : EVO_CONFIG.generations;
  let population = args.pop !== undefined ? parsePositiveInt(args.pop, 'pop') : EVO_CONFIG.population;
  let workers = args.workers !== undefined ? parsePositiveInt(args.workers, 'workers') : EVO_CONFIG.workers;
  let rngSeed = args.seed !== undefined ? parsePositiveInt(args.seed, 'seed') : EVO_CONFIG.rngSeed;
  let elites = Math.min(EVO_CONFIG.elites, Math.max(1, Math.floor(population / 2)));
  let immigrants = Math.min(EVO_CONFIG.immigrants, Math.max(0, population - elites - 1));

  let rng = createRng(rngSeed);
  let pop = null;
  let startGen = 1;
  let history = [];
  let gen1Typical = null;
  let globalBest = null;
  let stagnantGens = 0;
  let lastBestScore = -Infinity;
  let totalRuns = 0;
  let totalErrors = 0;
  let priorElapsedSec = 0;
  let warmStartLabel = null;
  let resumedFromLabel = null;

  if (args.resume) {
    const resumeFile = resolve(process.cwd(), args.resume);
    const ckpt = loadCheckpoint(resumeFile);
    if (!Array.isArray(ckpt.population) || ckpt.population.length === 0) {
      throw new Error(`Invalid resume checkpoint: missing population array in ${args.resume}`);
    }
    topology = ckpt.topology || {...NET};
    maxTicks = args.ticks !== undefined ? parsePositiveInt(args.ticks, 'ticks') : (ckpt.maxTicks ?? MAX_TICKS);
    population = ckpt.population.length;
    generations = args.gens !== undefined ? parsePositiveInt(args.gens, 'gens') : (ckpt.config?.generations ?? EVO_CONFIG.generations);
    elites = Math.min(ckpt.config?.elites ?? EVO_CONFIG.elites, Math.max(1, Math.floor(population / 2)));
    immigrants = Math.min(ckpt.config?.immigrants ?? EVO_CONFIG.immigrants, Math.max(0, population - elites - 1));
    rngSeed = ckpt.config?.rngSeed ?? rngSeed;
    rng = createRng(rngSeed, ckpt.rngState ?? null);
    pop = ckpt.population.map(w => w.slice());
    startGen = (ckpt.generation || 0) + 1;
    history = Array.isArray(ckpt.history) ? ckpt.history : [];
    gen1Typical = ckpt.gen1Typical ?? null;
    globalBest = ckpt.globalBest ?? null;
    stagnantGens = ckpt.stagnantGens ?? 0;
    lastBestScore = ckpt.lastBestScore ?? -Infinity;
    totalRuns = ckpt.totalRuns ?? 0;
    totalErrors = ckpt.totalErrors ?? 0;
    priorElapsedSec = ckpt.elapsedSec ?? 0;
    warmStartLabel = ckpt.warmStartFrom ?? null;
    resumedFromLabel = basename(resumeFile);
    console.log(`已从断点恢复: ${resumedFromLabel}（已完成第 ${startGen - 1} 代 -> 续训至第 ${generations} 代，种群 ${population}，拓扑 ${topology.inSize}->${topology.hiddenSize}->${topology.outSize}）`);
  } else if (args['warm-start']) {
    const wsFile = resolve(process.cwd(), args['warm-start']);
    const parsed = loadCheckpoint(wsFile);
    const champ = extractChampion(parsed, NET);
    let seedWeights = champ.weights;
    if (
      champ.topology.inSize !== topology.inSize ||
      champ.topology.hiddenSize !== topology.hiddenSize ||
      champ.topology.outSize !== topology.outSize
    ) {
      console.log(
        `检测到拓扑变化 ${champ.topology.inSize}->${champ.topology.hiddenSize}->${champ.topology.outSize} ` +
        `=> ${topology.inSize}->${topology.hiddenSize}->${topology.outSize}，执行无损零初始化扩维...`
      );
      seedWeights = widenWeights(champ.weights, champ.topology, topology);
    }
    pop = seedPopulationFromWarmStart(seedWeights, population, rng, {
      immigrants: Math.min(immigrants, Math.max(0, population - 2)),
    });
    warmStartLabel = champ.name || basename(wsFile);
    console.log(`已从 ${warmStartLabel} 热启动初始化种群（规模 ${population}，含 1 名原始精英 + 扰动变体 + 随机新血）`);
  } else {
    const wCount = netWeightCount(topology);
    pop = Array.from({length: population}, () => randomWeights(rng, 0.7, wCount));
  }

  const evoConfig = {
    generations,
    population,
    elites,
    immigrants,
    workers,
    rngSeed,
  };

  console.log(
    `启动进化训练: 第 ${startGen}..${generations} 代 × ${population} 个体 × ${trainSeeds.length} 训练图 ` +
    `| 并发 ${workers} workers | 单局 ${maxTicks} tick | 拓扑 ${topology.inSize}->${topology.hiddenSize}->${topology.outSize}`
  );
  console.log(`训练种子: [${trainSeeds.join(', ')}] | 盲测种子: ${blindSeed} | krebs: ${KREBS_BIN}`);

  const tStart = Date.now();
  const wCount = netWeightCount(topology);

  for (let gen = startGen; gen <= generations; gen++) {
    const gStart = Date.now();
    const tasks = [];
    const bundles = pop.map(w => buildBotBundle(w, {maxTicks, record: false}, topology));
    for (let i = 0; i < population; i++) {
      for (const seed of trainSeeds) {
        tasks.push(() => runOneEval(bundles[i], seed, maxTicks));
      }
    }

    const evals = await runPool(tasks, workers);
    totalRuns += evals.length;

    const scored = [];
    for (let i = 0; i < population; i++) {
      const runs = evals.slice(i * trainSeeds.length, (i + 1) * trainSeeds.length);
      for (const r of runs) totalErrors += r.errors || 0;
      const meanScore = runs.reduce((s, r) => s + r.score, 0) / runs.length;
      const meanCum = runs.reduce((s, r) => s + r.cumProgress, 0) / runs.length;
      const maxRcl = Math.max(...runs.map(r => r.rcl));
      const rcl2Ticks = runs.map(r => r.rcl2Tick).filter(v => v !== null);
      const rcl3Ticks = runs.map(r => r.rcl3Tick).filter(v => v !== null);
      scored.push({
        idx: i,
        weights: pop[i],
        runs,
        meanScore: Math.round(meanScore * 100) / 100,
        meanCumProgress: Math.round(meanCum * 100) / 100,
        maxRcl,
        meanRcl2Tick: rcl2Ticks.length > 0 ? Math.round((rcl2Ticks.reduce((a, b) => a + b, 0) / rcl2Ticks.length) * 10) / 10 : null,
        rcl2Hits: rcl2Ticks.length,
        meanRcl3Tick: rcl3Ticks.length > 0 ? Math.round((rcl3Ticks.reduce((a, b) => a + b, 0) / rcl3Ticks.length) * 10) / 10 : null,
        rcl3Hits: rcl3Ticks.length,
      });
    }

    scored.sort((a, b) => b.meanScore - a.meanScore);

    if (gen === 1 && !gen1Typical) {
      const medIdx = Math.floor(scored.length * 0.6);
      const med = scored[medIdx];
      gen1Typical = {
        gen: 1,
        rank: medIdx + 1,
        meanScore: med.meanScore,
        meanCumProgress: med.meanCumProgress,
        runs: med.runs,
        weights: med.weights,
      };
    }

    const best = scored[0];
    const eliteAvg = Math.round((scored.slice(0, elites).reduce((s, x) => s + x.meanScore, 0) / elites) * 100) / 100;
    const popAvg = Math.round((scored.reduce((s, x) => s + x.meanScore, 0) / scored.length) * 100) / 100;
    const popCumAvg = Math.round((scored.reduce((s, x) => s + x.meanCumProgress, 0) / scored.length) * 100) / 100;

    if (best.meanScore > lastBestScore + 1) {
      lastBestScore = best.meanScore;
      stagnantGens = 0;
    } else {
      stagnantGens++;
    }

    if (!globalBest || best.meanScore > globalBest.meanScore) {
      globalBest = {gen, ...best};
    }

    // Adaptive mutation schedule
    const progress = (gen - 1) / Math.max(1, generations - 1);
    const baseRate = 0.14 - 0.08 * progress;
    const baseSigma = 0.45 - 0.27 * progress;
    const boost = stagnantGens >= 3 ? Math.min(1.8, 1 + (stagnantGens - 2) * 0.25) : 1;
    const mutRate = Math.min(0.25, Number((baseRate * (boost > 1 ? 1.2 : 1)).toFixed(4)));
    const mutSigma = Math.min(0.75, Number((baseSigma * boost).toFixed(4)));

    const gSec = ((Date.now() - gStart) / 1000).toFixed(1);
    console.log(
      `Gen ${String(gen).padStart(2, '0')}/${generations} | ` +
      `最高分 ${best.meanScore.toFixed(0).padStart(6)} (累计进度 ${best.meanCumProgress.toFixed(0)}, RCL${best.maxRcl}, RCL2=${best.meanRcl2Tick ?? '-'}, RCL3=${best.meanRcl3Tick ?? '-'}) | ` +
      `Top${elites}均分 ${eliteAvg.toFixed(0).padStart(6)} | 群体均分 ${popAvg.toFixed(0).padStart(6)} | ` +
      `mut=(${mutRate},${mutSigma}) | ${gSec}s`
    );

    history.push({
      gen,
      bestScore: best.meanScore,
      bestCumProgress: best.meanCumProgress,
      eliteAvg,
      popAvg,
      popCumAvg,
      maxRcl: best.maxRcl,
      bestRcl2Tick: best.meanRcl2Tick,
      bestRcl2Hits: best.rcl2Hits,
      bestRcl3Tick: best.meanRcl3Tick,
      bestRcl3Hits: best.rcl3Hits,
      bestRuns: best.runs.map(r => ({
        seed: r.seed,
        rcl: r.rcl,
        progress: r.progress,
        cumProgress: r.cumProgress,
        rcl2Tick: r.rcl2Tick,
        rcl3Tick: r.rcl3Tick,
        score: r.score,
        ext: r.ext,
        extPlaced: r.extPlaced,
        creeps: r.creeps,
        totalSpawned: r.totalSpawned,
        spawnsByAction: r.spawnsByAction,
        roleCounts: r.roleCounts,
      })),
      mutationRate: mutRate,
      mutationSigma: mutSigma,
      bestWeights: best.weights,
    });

    // Breed next population (even after last target gen so --resume --gens <higher> is lossless)
    const nextPop = [];
    for (let i = 0; i < elites; i++) nextPop.push(scored[i].weights.slice());
    for (let i = 0; i < immigrants; i++) nextPop.push(randomWeights(rng, 0.7, wCount));
    while (nextPop.length < population) {
      const p1 = tournamentPick(scored, rng, 3);
      const p2 = tournamentPick(scored, rng, 3);
      const child = crossoverUniform(p1.weights, p2.weights, rng);
      nextPop.push(mutateGaussian(child, rng, mutRate, mutSigma));
    }
    pop = nextPop;

    // Persist full population checkpoint after every generation
    const elapsedSec = Number((priorElapsedSec + (Date.now() - tStart) / 1000).toFixed(2));
    saveCheckpoint(ckptPath, {
      version: 1,
      kind: 'population-checkpoint',
      updatedAt: new Date().toISOString(),
      generation: gen,
      topology,
      maxTicks,
      config: evoConfig,
      seeds: SEEDS,
      rngState: rng.getState(),
      stagnantGens,
      lastBestScore,
      totalRuns,
      totalErrors,
      elapsedSec,
      warmStartFrom: warmStartLabel,
      resumedFrom: resumedFromLabel,
      population: pop,
      globalBest,
      gen1Typical,
      history,
    });
  }

  if (!globalBest) {
    console.log('未产生新的评估结果，已跳过盲测与输出覆盖。');
    return;
  }

  // Blind test the final global best individual on the unseen seed
  console.log(`\n运行盲测泛化验证: 全局最强 (来自第 ${globalBest.gen} 代) -> 盲测图 Seed ${blindSeed} (${maxTicks} tick)...`);
  const bestBundle = buildBotBundle(globalBest.weights, {maxTicks, record: false}, topology);
  const blindRun = await runOneEval(bestBundle, blindSeed, maxTicks);
  totalRuns += 1;
  totalErrors += blindRun.errors || 0;
  console.log(
    `盲测结果 Seed ${blindSeed}: RCL${blindRun.rcl} | 累计进度 ${blindRun.cumProgress} | ` +
    `RCL2=${blindRun.rcl2Tick ?? '-'} | RCL3=${blindRun.rcl3Tick ?? '-'} | 扩展=${blindRun.ext} | 总分=${blindRun.score}`
  );

  const totalWallSec = Number((priorElapsedSec + (Date.now() - tStart) / 1000).toFixed(2));
  const payload = {
    meta: {
      createdAt: new Date().toISOString(),
      topology,
      maxTicks,
      config: evoConfig,
      seeds: SEEDS,
      warmStartFrom: warmStartLabel,
      resumedFrom: resumedFromLabel,
      totalRuns,
      totalErrors,
      totalWallSec,
    },
    history,
    gen1Typical,
    best: {
      gen: globalBest.gen,
      meanScore: globalBest.meanScore,
      meanCumProgress: globalBest.meanCumProgress,
      maxRcl: globalBest.maxRcl,
      meanRcl2Tick: globalBest.meanRcl2Tick,
      meanRcl3Tick: globalBest.meanRcl3Tick,
      trainRuns: globalBest.runs,
      blindRun,
      weights: globalBest.weights,
    },
  };

  saveCheckpoint(outPath, payload, true);
  console.log(`\n进化完成！总对局=${totalRuns}，总错误=${totalErrors}，总耗时=${totalWallSec}s`);
  console.log(`结果已写入: ${outPath}`);
  console.log(`断点已保存: ${ckptPath}`);
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
