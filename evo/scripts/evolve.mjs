import {spawn, spawnSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {availableParallelism, tmpdir} from 'node:os';
import {basename, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  buildBotBundle,
  createRng,
  crossoverGenome,
  DEFAULT_STAGE1_KEEP,
  DEFAULT_STAGE1_TICKS,
  DEFAULT_WORLD,
  EXTENDED_TRAIN_SEEDS,
  EVO_CONFIG,
  GENE_COUNT,
  computeStage1Score,
  KREBS_BIN,
  MAX_TICKS,
  mutateGenome,
  NET,
  netWeightCount,
  PROJECT_ROOT,
  randomWeights,
  rankTwoStageCandidates,
  SEEDS,
  selectGen1Typical,
} from '../config.mjs';
import {
  describeTrainMetaMismatch,
  extractChampion,
  extractTrainSeeds,
  loadCheckpoint,
  saveCheckpoint,
  seedPopulationFromWarmStart,
  validateWeights,
  widenWeights,
} from '../src/checkpoint.js';
import {
  buildNewcomerEvalList,
  finalizeGenerationRanked,
  pickNextCarriedElites,
  resolveCarriedElites,
  selectNewcomerPromotions,
} from '../src/selection.js';
import {parseNonNegInt, parsePositiveInt, parseTrainSeeds} from './evo-options.mjs';
import {guardTempDirCleanup, prepareWorldCache, writePatchedSnapshot} from './world-cache.mjs';

const SCRATCH_ROOT = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'evo-tmp')
  : resolve(tmpdir(), 'screeps-evo-tmp');
mkdirSync(SCRATCH_ROOT, {recursive: true});

export function parseArgs(argv) {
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
  const extSeeds = EXTENDED_TRAIN_SEEDS.map(s => s.seed).join(',');
  const newOnly = EXTENDED_TRAIN_SEEDS.slice(SEEDS.train.length);
  console.log(`用法: node scripts/evolve.mjs [选项]
  --world <WxH>           沙盒世界大小（默认 ${DEFAULT_WORLD}）
  --gens <n>              目标总代数（默认 ${EVO_CONFIG.generations}）
  --pop <n>               每代种群规模（默认 ${EVO_CONFIG.population}）
  --ticks <n>             完整单局评估时长 tick（默认 ${MAX_TICKS}）
  --stage1-ticks <n>      两段式淘汰第 1 关时长（长局默认 ${DEFAULT_STAGE1_TICKS}，设 0 关闭）
  --stage1-keep <n>       两段式淘汰晋级名额（默认 ${DEFAULT_STAGE1_KEEP}）
  --workers <n>           并发 worker 数（默认 ${EVO_CONFIG.workers}）
  --seed <n>              随机数种子（默认 ${EVO_CONFIG.rngSeed}）
  --seeds <s1,s2,...>     训练图种子有序列表（默认 ${SEEDS.train.map(s => s.seed).join(',')}；拒绝空/重复/非正整数与盲测种子）
  --allow-blind-seed      显式放行盲测种子混入 --seeds（仅调试用，日常严禁开启，破坏盲测隔离）
  --elites <n>            精英直通数量（默认 ${EVO_CONFIG.elites}，支持 0 表示无精英直通，按种群规模封顶）
  --immigrants <n>        每代随机新血数量（默认 ${EVO_CONFIG.immigrants}）
  --no-world-cache        关闭 tick-0 世界快照缓存，回退纯 --world --seed 造图模式（A/B 对照用）
  --no-pin-cores          关闭 Linux 多核并发下按槽位 taskset 单核绑定（A/B 对照用，默认仍传 --runner-threads 1）
  --out <file>            进化结果输出路径（默认 data/v3-step3-evolution.json）
  --checkpoint-out <file> 每代完整种群断点输出路径（默认 data/checkpoint-latest.json）
  --warm-start <file>     从已有权重/进化结果热启动（拓扑扩张时自动无损扩维）
  --resume <file>         从完整种群断点无损续训（图集/world/maxTicks 不一致时自动放弃旧精英分数缓存重评）
  --help                  显示帮助信息

推荐 6 图差异化训练命令（默认 3 图不变）:
  node scripts/evolve.mjs --seeds ${extSeeds} --pop 48 --elites 8 --immigrants 6 --gens 16 --workers 8 --ticks 10000 --stage1-ticks 4500 --stage1-keep 8 --out data/v3-step4-6seeds.json --checkpoint-out data/v3-step4-6seeds-ckpt.json

6 图预设（EXTENDED_TRAIN_SEEDS）特征:
${EXTENDED_TRAIN_SEEDS.map(s => `  Seed ${s.seed}: ${s.desc}`).join('\n')}
新增互补图: ${newOnly.map(s => s.seed).join(', ')}（全程未触碰盲测 ${SEEDS.blinds.map(s => s.seed).join(', ')}）`);
}

/**
 * Resolve the krebs spawn command and arguments. Always ensures `--runner-threads 1`
 * is present (without duplicating an existing `--runner-threads` flag), and only wraps
 * with `taskset -c <core>` when pinning is explicitly enabled on Linux with taskset available.
 */
export function resolveKrebsSpawnCommand({
  krebsBin,
  args = [],
  cpuSlot = null,
  cpuCount = 0,
  platform = process.platform,
  tasksetAvailable = false,
  pinCores = true,
} = {}) {
  const hasRunnerThreads = args.some(
    a => a === '--runner-threads' || (typeof a === 'string' && a.startsWith('--runner-threads=')),
  );
  const krebsArgs = hasRunnerThreads ? args.slice() : [...args, '--runner-threads', '1'];
  const shouldPin = (
    pinCores === true &&
    platform === 'linux' &&
    tasksetAvailable === true &&
    Number.isInteger(cpuSlot) &&
    cpuSlot >= 0 &&
    Number.isInteger(cpuCount) &&
    cpuCount > 0
  );
  if (shouldPin) {
    const core = cpuSlot % cpuCount;
    return {
      command: 'taskset',
      args: ['-c', String(core), krebsBin, ...krebsArgs],
      pinnedCore: core,
    };
  }
  return {
    command: krebsBin,
    args: krebsArgs,
    pinnedCore: null,
  };
}

/**
 * Run a single krebs evaluation. When worldCache has a template for seed, load a per-run patched
 * snapshot via --load (krebs reads code from snapshot users.code, so template main module is
 * replaced in an isolated copy while the shared snapshot dirs stay read-only). Otherwise falls
 * back to fresh --world/--seed generation. botFile is shared read-only across all seeds of one individual.
 */
export function runOneEval(bundle, seed, maxTicks, world = DEFAULT_WORLD, runOpts = {}) {
  return new Promise((resolvePromise, rejectPromise) => {
    const rootScratch = runOpts.scratchDir || SCRATCH_ROOT;
    mkdirSync(rootScratch, {recursive: true});
    const dir = mkdtempSync(resolve(rootScratch, 'run-'));
    const botFile = runOpts.botFile || resolve(dir, 'main.js');
    let args;
    try {
      if (!runOpts.botFile) writeFileSync(botFile, bundle, 'utf8');
      const tpl = runOpts.worldCache ? runOpts.worldCache.getTemplate(seed) : null;
      if (tpl) {
        const snapDir = resolve(dir, 'snap');
        writePatchedSnapshot(tpl, bundle, snapDir);
        args = [
          'bench', '--bots', '1',
          '--load', snapDir,
          '--world', world,
          '--seed', String(seed),
          '--ticks', String(maxTicks),
          '--warmup', '0',
          '--bot', botFile,
          '--console',
        ];
      } else {
        if (!runOpts.botFile) writeFileSync(botFile, bundle, 'utf8');
        args = [
          'bench', '--bots', '1',
          '--world', world,
          '--seed', String(seed),
          '--ticks', String(maxTicks),
          '--warmup', '0',
          '--bot', botFile,
          '--console',
        ];
      }
    } catch (err) {
      rmSync(dir, {recursive: true, force: true});
      rejectPromise(err);
      return;
    }
    const {command, args: spawnArgs} = resolveKrebsSpawnCommand({
      krebsBin: KREBS_BIN,
      args,
      cpuSlot: runOpts.cpuSlot,
      cpuCount: runOpts.cpuCount,
      platform: runOpts.platform,
      tasksetAvailable: runOpts.tasksetAvailable,
      pinCores: runOpts.pinCores,
    });
    const child = spawn(command, spawnArgs, {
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

export async function runPool(tasks, concurrency) {
  const results = new Array(tasks.length);
  let next = 0;
  let stopped = false;
  let firstError = null;
  async function worker(slot) {
    while (!stopped) {
      const idx = next++;
      if (idx >= tasks.length) return;
      try {
        results[idx] = await tasks[idx](slot);
      } catch (err) {
        if (!stopped) { stopped = true; firstError = err; }
        return;
      }
    }
  }
  const pool = [];
  for (let i = 0; i < Math.min(concurrency, tasks.length); i++) pool.push(worker(i));
  await Promise.allSettled(pool);
  if (stopped) throw firstError;
  return results;
}

function meanOrNull(runs, key) {
  const vals = runs.map(r => r[key]).filter(v => v !== null && v !== undefined);
  if (vals.length === 0) return null;
  return Math.round((vals.reduce((a, b) => a + b, 0) / vals.length) * 10) / 10;
}

function summarizeCandidate(idx, weights, runs, stage, ticksEvaluated) {
  const scoreOf = r => (stage === 1 ? computeStage1Score(r) : r.score);
  const meanScore = runs.reduce((s, r) => s + scoreOf(r), 0) / runs.length;
  const meanRawScore = runs.reduce((s, r) => s + r.score, 0) / runs.length;
  const meanCum = runs.reduce((s, r) => s + r.cumProgress, 0) / runs.length;
  const maxRcl = Math.max(...runs.map(r => r.rcl));
  return {
    idx,
    weights,
    runs,
    stage,
    ticksEvaluated,
    meanScore: Math.round(meanScore * 100) / 100,
    meanRawScore: Math.round(meanRawScore * 100) / 100,
    meanCumProgress: Math.round(meanCum * 100) / 100,
    maxRcl,
    meanRcl2Tick: meanOrNull(runs, 'rcl2Tick'),
    rcl2Hits: runs.filter(r => r.rcl2Tick !== null && r.rcl2Tick !== undefined).length,
    meanRcl3Tick: meanOrNull(runs, 'rcl3Tick'),
    rcl3Hits: runs.filter(r => r.rcl3Tick !== null && r.rcl3Tick !== undefined).length,
    meanRcl4Tick: meanOrNull(runs, 'rcl4Tick'),
    rcl4Hits: runs.filter(r => r.rcl4Tick !== null && r.rcl4Tick !== undefined).length,
    meanRcl5Tick: meanOrNull(runs, 'rcl5Tick'),
    rcl5Hits: runs.filter(r => r.rcl5Tick !== null && r.rcl5Tick !== undefined).length,
  };
}

function tournamentPick(ranked, rng, k = 3) {
  const poolCap = Math.min(ranked.length, 16);
  let best = ranked[Math.floor(rng() * poolCap)];
  for (let i = 1; i < k; i++) {
    const cand = ranked[Math.floor(rng() * poolCap)];
    const bestStage = best.stage ?? 1;
    const candStage = cand.stage ?? 1;
    if (candStage > bestStage || (candStage === bestStage && cand.meanScore > best.meanScore)) {
      best = cand;
    }
  }
  return best;
}

function compactRun(r) {
  return {
    seed: r.seed,
    rcl: r.rcl,
    progress: r.progress,
    cumProgress: r.cumProgress,
    rcl2Tick: r.rcl2Tick ?? null,
    rcl3Tick: r.rcl3Tick ?? null,
    rcl4Tick: r.rcl4Tick ?? null,
    rcl5Tick: r.rcl5Tick ?? null,
    score: r.score,
    ext: r.ext ?? 0,
    extPlaced: r.extPlaced ?? 0,
    containers: r.containers ?? 0,
    sourceContainers: r.sourceContainers ?? 0,
    upgradeContainer: r.upgradeContainer ?? 0,
    hasStorage: r.hasStorage ?? 0,
    roadsBuilt: r.roadsBuilt ?? 0,
    roadPlanLen: r.roadPlanLen ?? 0,
    swampRatio: r.swampRatio ?? 0,
    remotesActive: r.remotesActive ?? 0,
    remoteEnergyDelivered: r.remoteEnergyDelivered ?? 0,
    damagedRatio: r.damagedRatio ?? 0,
    creeps: r.creeps ?? 0,
    totalSpawned: r.totalSpawned ?? 0,
    spawnsByAction: r.spawnsByAction ?? [],
    actionTicks: r.actionTicks ?? [],
    roleCounts: r.roleCounts ?? {},
    errors: r.errors ?? 0,
    policyInfo: r.policyInfo ?? null,
  };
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

  const outPath = resolve(PROJECT_ROOT, args.out || 'data/v3-step3-evolution.json');
  const ckptPath = resolve(PROJECT_ROOT, args['checkpoint-out'] || 'data/checkpoint-latest.json');
  const blindSeeds = SEEDS.blinds.map(b => b.seed);
  const allowBlind = Boolean(args['allow-blind-seed']);
  const defaultTrainSeeds = SEEDS.train.map(s => s.seed);
  const parseSeedList = (raw) => parseTrainSeeds(raw, {blindSeeds, allowBlind});
  let trainSeeds = args.seeds !== undefined ? parseSeedList(args.seeds) : defaultTrainSeeds.slice();
  const blindSeed = SEEDS.blind.seed;
  const extraBlindSeed = SEEDS.extraBlind.seed;

  let topology = {...NET};
  let world = args.world ? String(args.world) : DEFAULT_WORLD;
  let maxTicks = args.ticks !== undefined ? parsePositiveInt(args.ticks, 'ticks') : MAX_TICKS;
  let defaultStage1 = maxTicks > 3000 ? DEFAULT_STAGE1_TICKS : 0;
  let stage1Ticks = args['stage1-ticks'] !== undefined ? parseNonNegInt(args['stage1-ticks'], 'stage1-ticks') : defaultStage1;
  let stage1Keep = args['stage1-keep'] !== undefined ? parsePositiveInt(args['stage1-keep'], 'stage1-keep') : DEFAULT_STAGE1_KEEP;
  let generations = args.gens !== undefined ? parsePositiveInt(args.gens, 'gens') : EVO_CONFIG.generations;
  let population = args.pop !== undefined ? parsePositiveInt(args.pop, 'pop') : EVO_CONFIG.population;
  let workers = args.workers !== undefined ? parsePositiveInt(args.workers, 'workers') : EVO_CONFIG.workers;
  let rngSeed = args.seed !== undefined ? parsePositiveInt(args.seed, 'seed') : EVO_CONFIG.rngSeed;
  const eliteRaw = args.elites !== undefined ? parseNonNegInt(args.elites, 'elites') : EVO_CONFIG.elites;
  const immRaw = args.immigrants !== undefined ? parseNonNegInt(args.immigrants, 'immigrants') : EVO_CONFIG.immigrants;
  let elites = Math.min(eliteRaw, Math.max(1, Math.floor(population / 2)));
  let immigrants = Math.min(immRaw, Math.max(0, population - elites - 1));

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
  let carriedState = null;

  if (args.resume) {
    const resumeFile = resolve(process.cwd(), args.resume);
    const ckpt = loadCheckpoint(resumeFile);
    if (!Array.isArray(ckpt.population) || ckpt.population.length === 0) {
      throw new Error(`Invalid resume checkpoint: missing population array in ${args.resume}`);
    }
    if (args.seeds === undefined) {
      const ckptSeeds = extractTrainSeeds(ckpt, null);
      if (ckptSeeds) trainSeeds = parseSeedList(ckptSeeds.join(','));
    }
    topology = ckpt.topology || {...NET};
    world = args.world ? String(args.world) : (ckpt.world ?? ckpt.config?.world ?? DEFAULT_WORLD);
    maxTicks = args.ticks !== undefined ? parsePositiveInt(args.ticks, 'ticks') : (ckpt.maxTicks ?? MAX_TICKS);
    stage1Ticks = args['stage1-ticks'] !== undefined ? parseNonNegInt(args['stage1-ticks'], 'stage1-ticks') : (ckpt.stage1Ticks ?? ckpt.config?.stage1Ticks ?? 0);
    stage1Keep = args['stage1-keep'] !== undefined ? parsePositiveInt(args['stage1-keep'], 'stage1-keep') : (ckpt.stage1Keep ?? ckpt.config?.stage1Keep ?? DEFAULT_STAGE1_KEEP);
    population = ckpt.population.length;
    generations = args.gens !== undefined ? parsePositiveInt(args.gens, 'gens') : (ckpt.config?.generations ?? EVO_CONFIG.generations);
    const ckElites = args.elites !== undefined ? parseNonNegInt(args.elites, 'elites') : (ckpt.config?.elites ?? EVO_CONFIG.elites);
    const ckImm = args.immigrants !== undefined ? parseNonNegInt(args.immigrants, 'immigrants') : (ckpt.config?.immigrants ?? EVO_CONFIG.immigrants);
    elites = Math.min(ckElites, Math.max(1, Math.floor(population / 2)));
    immigrants = Math.min(ckImm, Math.max(0, population - elites - 1));
    rngSeed = ckpt.config?.rngSeed ?? rngSeed;
    rng = createRng(rngSeed, ckpt.rngState ?? null);
    const expectedGeneLen = netWeightCount(topology) + GENE_COUNT;
    const oldLens = new Set();
    let expandedCount = 0;
    pop = ckpt.population.map((w, idx) => {
      try {
        validateWeights(w, topology);
      } catch (err) {
        throw new Error(`Invalid resume checkpoint population[${idx}]: ${err.message}`);
      }
      if (w.length < expectedGeneLen) {
        oldLens.add(w.length);
        expandedCount++;
        const padded = w.slice();
        while (padded.length < expectedGeneLen) padded.push(0);
        return padded;
      }
      return w.slice();
    });
    if (expandedCount > 0) {
      console.log(
        `[evo] 续训种群策略基因扩维：${expandedCount}/${pop.length} 个个体由旧长度 [${[...oldLens].sort((a, b) => a - b).join(',')}] 尾部补 0 对齐至 ${expectedGeneLen}（MLP+${GENE_COUNT} 基因）`
      );
    }
    startGen = (ckpt.generation || 0) + 1;
    history = Array.isArray(ckpt.history) ? ckpt.history : [];
    gen1Typical = ckpt.gen1Typical ?? null;
    const ckWorld = ckpt.world ?? ckpt.config?.world ?? DEFAULT_WORLD;
    const ckMaxTicks = ckpt.maxTicks ?? MAX_TICKS;
    const ckTrainSeeds = extractTrainSeeds(ckpt, defaultTrainSeeds);
    const popLenChanged = expandedCount > 0;
    const ckGeneMeta = ckpt.geneCount ?? ckpt.carriedMeta?.geneCount ?? ckpt.config?.geneCount ?? null;
    const sameGeneCount = !popLenChanged && (ckGeneMeta === null || ckGeneMeta === GENE_COUNT);
    const sameRunConfig = ckWorld === world && ckMaxTicks === maxTicks && Array.isArray(ckTrainSeeds)
      && ckTrainSeeds.length === trainSeeds.length && ckTrainSeeds.every((s, i) => s === trainSeeds[i]);
    if (sameRunConfig && sameGeneCount) {
      globalBest = ckpt.globalBest ?? null;
      stagnantGens = ckpt.stagnantGens ?? 0;
      lastBestScore = ckpt.lastBestScore ?? -Infinity;
    } else {
      globalBest = null;
      stagnantGens = 0;
      lastBestScore = -Infinity;
      const reason = !sameGeneCount
        ? `基因长度/版本变更（旧 len=${ckpt.population[0]?.length ?? '?'}, geneMeta=${ckGeneMeta ?? 'none'} -> 新 len=${expectedGeneLen}, geneCount=${GENE_COUNT}）`
        : `续训配置不一致或无法确认一致（断点 world/maxTicks/trainSeeds = ${ckWorld}/${ckMaxTicks}/[${(ckTrainSeeds || []).join(',')}] -> 当前 ${world}/${maxTicks}/[${trainSeeds.join(',')}]）`;
      console.log(
        `[evo] 精英直通缓存失效重评：${reason}：已清空 carriedElites 并清零重置 globalBest/lastBestScore，全局最强在新配置重评产生。`
      );
    }
    totalRuns = ckpt.totalRuns ?? 0;
    totalErrors = ckpt.totalErrors ?? 0;
    priorElapsedSec = ckpt.elapsedSec ?? 0;
    warmStartLabel = ckpt.warmStartFrom ?? null;
    resumedFromLabel = basename(resumeFile);
    if (sameRunConfig && sameGeneCount && Array.isArray(ckpt.carriedElites)) {
      carriedState = {elites: ckpt.carriedElites, meta: ckpt.carriedMeta || null};
    }
    console.log(
      `已从断点恢复: ${resumedFromLabel}（已完成第 ${startGen - 1} 代 -> 续训至第 ${generations} 代，` +
      `世界 ${world}，种群 ${population}，拓扑 ${topology.inSize}->${topology.hiddenSize}->${topology.outSize}）`
    );
  } else if (args['warm-start']) {
    const wsFile = resolve(process.cwd(), args['warm-start']);
    const parsed = loadCheckpoint(wsFile);
    const champ = extractChampion(parsed, {inSize: 13, hiddenSize: 16, outSize: 8});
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
    const wsMlp = netWeightCount(topology);
    if (seedWeights.length < wsMlp + GENE_COUNT) {
      const wsTail = seedWeights.slice(wsMlp);
      const oldGeneLen = wsTail.length;
      while (wsTail.length < GENE_COUNT) wsTail.push(0);
      seedWeights = seedWeights.slice(0, wsMlp).concat(wsTail);
      console.log(`检测到策略基因扩维 ${oldGeneLen} -> ${GENE_COUNT}，已尾部补 0 无损对齐`);
    }
    pop = seedPopulationFromWarmStart(seedWeights, population, rng, {
      immigrants: Math.min(immigrants, Math.max(0, population - 2)),
    });
    warmStartLabel = champ.name || basename(wsFile);
    console.log(`已从 ${warmStartLabel} 热启动初始化种群（规模 ${population}，含 1 名原始精英 + 扰动变体 + 随机新血）`);
  } else {
    const initCount = netWeightCount(topology) + GENE_COUNT;
    pop = Array.from({length: population}, () => randomWeights(rng, 0.7, initCount));
  }

  const mlpWeightCount = netWeightCount(topology);
  const wCount = mlpWeightCount + GENE_COUNT;
  pop = pop.map(w => {
    validateWeights(w, topology);
    const tail = w.slice(mlpWeightCount);
    while (tail.length < GENE_COUNT) tail.push(0);
    return w.slice(0, mlpWeightCount).concat(tail);
  });

  const useTwoStage = stage1Ticks > 0 && stage1Ticks < maxTicks && stage1Keep < population;
  const effectiveKeep = useTwoStage ? Math.min(stage1Keep, population) : population;
  const evoConfig = {
    world,
    geneCount: GENE_COUNT,
    generations,
    population,
    elites,
    immigrants,
    workers,
    rngSeed,
    trainSeeds: trainSeeds.slice(),
    stage1Ticks: useTwoStage ? stage1Ticks : 0,
    stage1Keep: effectiveKeep,
  };

  const pinCores = !args['no-pin-cores'];
  const cpuCount = availableParallelism();
  let tasksetAvailable = false;
  if (process.platform === 'linux' && pinCores && workers > 1) {
    const probe = spawnSync('taskset', ['--version'], {stdio: 'ignore'});
    tasksetAvailable = probe.status === 0;
  }
  const pinOpts = {cpuCount, pinCores, tasksetAvailable};

  console.log(
    `启动进化训练: 第 ${startGen}..${generations} 代 × ${population} 个体 × ${trainSeeds.length} 训练图 ` +
    `| 世界 ${world} | 并发 ${workers} workers | 单局 ${maxTicks} tick | 拓扑 ${topology.inSize}->${topology.hiddenSize}->${topology.outSize}` +
    (useTwoStage ? ` | 两段式淘汰: ${stage1Ticks}t -> Top ${effectiveKeep} 跑满 ${maxTicks}t` : ' | 全量直跑')
  );
  console.log(`训练种子: [${trainSeeds.join(', ')}] | 盲测种子: ${blindSeed} | krebs: ${KREBS_BIN}`);
  if (pinCores && process.platform === 'linux' && tasksetAvailable && workers > 1 && cpuCount > 0) {
    console.log(`CPU 单核绑定已启用: Linux taskset 按 worker 槽位绑定单核（--runner-threads 1，可用核数 ${cpuCount}），避免多进程线程池抢锁`);
  }

  const sessionTmp = mkdtempSync(resolve(SCRATCH_ROOT, 'evo-session-'));
  const guard = guardTempDirCleanup(sessionTmp);
  try {
    let worldCache = null;
    let worldPregenSec = 0;
    if (!args['no-world-cache']) {
      const pStart = Date.now();
      worldCache = await prepareWorldCache({
        seeds: trainSeeds,
        world,
        krebsBin: KREBS_BIN,
        rootDir: sessionTmp,
        concurrency: Math.min(workers, trainSeeds.length),
      });
      worldPregenSec = Number(((Date.now() - pStart) / 1000).toFixed(2));
      console.log(`世界快照缓存已就绪: ${trainSeeds.length} 张训练图 tick-0 快照预生成完成，耗时 ${worldPregenSec}s（--load 只读复用，退出自动清理）`);
    } else {
      console.log('世界快照缓存已关闭（--no-world-cache）：使用纯 --world --seed 造图模式');
    }

    const tStart = Date.now();
    for (let gen = startGen; gen <= generations; gen++) {
      const gStart = Date.now();
      const currentMeta = {world, maxTicks, trainSeeds, geneCount: GENE_COUNT};
      const carriedResolved = resolveCarriedElites({
        pop, elites, carriedElites: carriedState && carriedState.elites,
        carriedMeta: carriedState && carriedState.meta, currentMeta,
      });
      const carried = carriedResolved || [];
      if (gen === startGen && carriedState && Array.isArray(carriedState.elites) && carriedState.elites.length > 0 && carried.length === 0) {
        const why = describeTrainMetaMismatch(carriedState.meta, currentMeta) || '断点精英权重/阶段与当前种群前缀不一致';
        console.log(`[evo] 精英直通缓存失效重评：${why}。旧分数绝不与新配置均分混排，本批精英全部在 [${trainSeeds.join(', ')}] 重新评测。`);
      }
      const newcomers = buildNewcomerEvalList(pop, carried);
      let ranked;

      if (useTwoStage) {
        const s1Bundles = newcomers.map(n => buildBotBundle(n.weights, {maxTicks: stage1Ticks, record: false}, topology));
        const s1BotFiles = writeStageBotFiles(s1Bundles, resolve(sessionTmp, 'bots', `g${gen}-s1`));
        const s1Tasks = [];
        for (let i = 0; i < newcomers.length; i++) {
          for (const seed of trainSeeds) s1Tasks.push(slot => runOneEval(s1Bundles[i], seed, stage1Ticks, world, {worldCache, botFile: s1BotFiles[i], scratchDir: sessionTmp, ...pinOpts, cpuSlot: slot}));
        }
        const s1Evals = await runPool(s1Tasks, workers);
        totalRuns += s1Evals.length;

        const s1Scored = [];
        for (let i = 0; i < newcomers.length; i++) {
          const runs = s1Evals.slice(i * trainSeeds.length, (i + 1) * trainSeeds.length);
          for (const r of runs) totalErrors += r.errors || 0;
          s1Scored.push(summarizeCandidate(i, newcomers[i].weights, runs, 1, stage1Ticks));
        }
        s1Scored.sort((a, b) => b.meanScore - a.meanScore);

        const {promoted, eliminated} = selectNewcomerPromotions(s1Scored, Math.min(effectiveKeep, newcomers.length));
        const s2Bundles = promoted.map(pr => buildBotBundle(pr.weights, {maxTicks, record: false}, topology));
        const s2BotFiles = writeStageBotFiles(s2Bundles, resolve(sessionTmp, 'bots', `g${gen}-s2`));
        const s2Tasks = [];
        for (let p = 0; p < promoted.length; p++) {
          for (const seed of trainSeeds) s2Tasks.push(slot => runOneEval(s2Bundles[p], seed, maxTicks, world, {worldCache, botFile: s2BotFiles[p], scratchDir: sessionTmp, ...pinOpts, cpuSlot: slot}));
        }
        const s2Evals = await runPool(s2Tasks, workers);
        totalRuns += s2Evals.length;

        const s2Scored = [];
        for (let p = 0; p < promoted.length; p++) {
          const runs = s2Evals.slice(p * trainSeeds.length, (p + 1) * trainSeeds.length);
          for (const r of runs) totalErrors += r.errors || 0;
          s2Scored.push(summarizeCandidate(promoted[p].idx, promoted[p].weights, runs, 2, maxTicks));
        }
        ranked = finalizeGenerationRanked({
          carried, fullHorizonScored: s2Scored, stage1Eliminated: eliminated, rankTwoStage: rankTwoStageCandidates,
        });
      } else {
        const bundles = newcomers.map(n => buildBotBundle(n.weights, {maxTicks, record: false}, topology));
        const botFiles = writeStageBotFiles(bundles, resolve(sessionTmp, 'bots', `g${gen}-all`));
        const tasks = [];
        for (let i = 0; i < newcomers.length; i++) {
          for (const seed of trainSeeds) tasks.push(slot => runOneEval(bundles[i], seed, maxTicks, world, {worldCache, botFile: botFiles[i], scratchDir: sessionTmp, ...pinOpts, cpuSlot: slot}));
        }
        const evals = await runPool(tasks, workers);
        totalRuns += evals.length;

        const freshScored = [];
        for (let i = 0; i < newcomers.length; i++) {
          const runs = evals.slice(i * trainSeeds.length, (i + 1) * trainSeeds.length);
          for (const r of runs) totalErrors += r.errors || 0;
          freshScored.push(summarizeCandidate(i, newcomers[i].weights, runs, 2, maxTicks));
        }
        ranked = finalizeGenerationRanked({
          carried, fullHorizonScored: freshScored, stage1Eliminated: [], rankTwoStage: rankTwoStageCandidates,
        });
      }

      if (gen === 1 && !gen1Typical) {
        gen1Typical = selectGen1Typical(ranked);
      }

      const best = ranked[0];
      const stage2Pool = ranked.filter(x => x.stage === 2);
      const elitePool = ranked.slice(0, elites);
      const eliteAvg = elitePool.length ? Math.round((elitePool.reduce((s, x) => s + x.meanScore, 0) / elitePool.length) * 100) / 100 : null;
      const eliteAvgText = eliteAvg === null ? '-' : eliteAvg.toFixed(0);
      const popAvg = Math.round((stage2Pool.reduce((s, x) => s + x.meanScore, 0) / Math.max(1, stage2Pool.length)) * 100) / 100;
      const popCumAvg = Math.round((stage2Pool.reduce((s, x) => s + x.meanCumProgress, 0) / Math.max(1, stage2Pool.length)) * 100) / 100;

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
      const baseRate = 0.12 - 0.07 * progress;
      const baseSigma = 0.40 - 0.24 * progress;
      const boost = stagnantGens >= 3 ? Math.min(1.8, 1 + (stagnantGens - 2) * 0.25) : 1;
      const mutRate = Math.min(0.24, Number((baseRate * (boost > 1 ? 1.2 : 1)).toFixed(4)));
      const mutSigma = Math.min(0.7, Number((baseSigma * boost).toFixed(4)));

      const maxRoads = Math.max(...best.runs.map(r => r.roadsBuilt || 0));
      const maxConts = Math.max(...best.runs.map(r => r.containers || 0));
      const maxRem = Math.max(...best.runs.map(r => r.remotesActive || 0));
      const gSec = ((Date.now() - gStart) / 1000).toFixed(1);
      console.log(
        `Gen ${String(gen).padStart(2, '0')}/${generations} | ` +
        `直通 ${carried.length}/新人 ${newcomers.length} | ` +
        `最高 ${best.meanScore.toFixed(0).padStart(7)} (进度 ${best.meanCumProgress.toFixed(0)}, RCL${best.maxRcl}, ` +
        `R3=${best.meanRcl3Tick ?? '-'}, R4=${best.meanRcl4Tick ?? '-'}, R5=${best.meanRcl5Tick ?? '-'}) | ` +
        `Top${elites}=${eliteAvgText.padStart(7)} | 基建(容${maxConts}/路${maxRoads}/外${maxRem}) | ` +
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
        bestRcl4Tick: best.meanRcl4Tick,
        bestRcl4Hits: best.rcl4Hits,
        bestRcl5Tick: best.meanRcl5Tick,
        bestRcl5Hits: best.rcl5Hits,
        bestRuns: best.runs.map(compactRun),
        mutationRate: mutRate,
        mutationSigma: mutSigma,
        bestWeights: best.weights,
      });

      // Breed next population (lossless resume safe): carriedElites 与 nextPop 精英前缀严格一一对应
      const nextCarried = pickNextCarriedElites(ranked, elites);
      carriedState = {elites: nextCarried.map(e => ({...e})), meta: {world, maxTicks, trainSeeds: trainSeeds.slice(), geneCount: GENE_COUNT}};
      const nextPop = [];
      for (let i = 0; i < elites; i++) nextPop.push((nextCarried[i] || ranked[i]).weights.slice());
      for (let i = 0; i < immigrants; i++) nextPop.push(randomWeights(rng, 0.7, wCount));
      while (nextPop.length < population) {
        const p1 = tournamentPick(ranked, rng, 3);
        const p2 = tournamentPick(ranked, rng, 3);
        const child = crossoverGenome(p1.weights, p2.weights, rng, topology);
        nextPop.push(mutateGenome(child, rng, mutRate, mutSigma, topology));
      }
      pop = nextPop;

      const elapsedSec = Number((priorElapsedSec + (Date.now() - tStart) / 1000).toFixed(2));
      saveCheckpoint(ckptPath, {
        version: 2,
        kind: 'population-checkpoint',
        updatedAt: new Date().toISOString(),
        generation: gen,
        geneCount: GENE_COUNT,
        topology,
        world,
        maxTicks,
        trainSeeds: trainSeeds.slice(),
        stage1Ticks: useTwoStage ? stage1Ticks : 0,
        stage1Keep: effectiveKeep,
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
        carriedElites: carriedState ? carriedState.elites : null,
        carriedMeta: carriedState ? carriedState.meta : null,
      });
    }

    if (!globalBest) {
      console.log('未产生新的评估结果，已跳过盲测与输出覆盖。');
      return;
    }

    const trainEndMs = Date.now();
    console.log(`\n运行盲测终考: 全局最强 (来自第 ${globalBest.gen} 代) -> Seed ${blindSeed} (${maxTicks}t)、Seed ${extraBlindSeed} (${maxTicks}t)、Seed ${blindSeed} (15000t)...`);
    const bestBundle = buildBotBundle(globalBest.weights, {maxTicks, record: false}, topology);
    const bestLongBundle = buildBotBundle(globalBest.weights, {maxTicks: 15000, record: false}, topology);
    const bestBotFile = writeStageBotFiles([bestBundle, bestLongBundle], resolve(sessionTmp, 'bots', 'final'));
    const blindRun = await runOneEval(bestBundle, blindSeed, maxTicks, world, {botFile: bestBotFile[0], scratchDir: sessionTmp, ...pinOpts, cpuSlot: null});
    const blindExtraRun = await runOneEval(bestBundle, extraBlindSeed, maxTicks, world, {botFile: bestBotFile[0], scratchDir: sessionTmp, ...pinOpts, cpuSlot: null});
    const blindRun15k = maxTicks === 15000 ? blindRun : await runOneEval(bestLongBundle, blindSeed, 15000, world, {botFile: bestBotFile[1], scratchDir: sessionTmp, ...pinOpts, cpuSlot: null});
    const finalRuns = [blindRun, blindExtraRun, blindRun15k];
    totalRuns += maxTicks === 15000 ? 2 : 3;
    totalErrors += finalRuns.reduce((s, r) => s + (r.errors || 0), 0);
    for (const br of finalRuns) {
      console.log(
        `盲测 Seed ${br.seed} @${br.tick}t: RCL${br.rcl} | 累计进度 ${br.cumProgress} | ` +
        `R2=${br.rcl2Tick ?? '-'} | R3=${br.rcl3Tick ?? '-'} | R4=${br.rcl4Tick ?? '-'} | R5=${br.rcl5Tick ?? '-'} | ` +
        `扩展=${br.ext} | 容器=${br.containers ?? 0} | 外矿=${br.remotesActive ?? 0} 运回=${br.remoteEnergyDelivered ?? 0} | 报错=${br.errors} | 总分=${br.score}`
      );
    }

    const totalWallSec = Number((priorElapsedSec + (Date.now() - tStart) / 1000).toFixed(2));
    const trainWallSec = Number(((trainEndMs - tStart) / 1000).toFixed(2));
    const payload = {
      meta: {
        version: 3,
        geneCount: GENE_COUNT,
        createdAt: new Date().toISOString(),
        topology,
        world,
        maxTicks,
        trainSeeds: trainSeeds.slice(),
        stage1Ticks: useTwoStage ? stage1Ticks : 0,
        stage1Keep: effectiveKeep,
        config: evoConfig,
        seeds: SEEDS,
        warmStartFrom: warmStartLabel,
        resumedFrom: resumedFromLabel,
        totalRuns,
        totalErrors,
        totalWallSec,
        trainWallSec,
        worldCacheEnabled: Boolean(worldCache),
        worldPregenSec,
      },
      trainSeeds: trainSeeds.slice(),
      history,
      gen1Typical,
      best: {
        gen: globalBest.gen,
        meanScore: globalBest.meanScore,
        meanCumProgress: globalBest.meanCumProgress,
        maxRcl: globalBest.maxRcl,
        meanRcl2Tick: globalBest.meanRcl2Tick,
        meanRcl3Tick: globalBest.meanRcl3Tick,
        meanRcl4Tick: globalBest.meanRcl4Tick ?? null,
        meanRcl5Tick: globalBest.meanRcl5Tick ?? null,
        trainRuns: globalBest.runs.map(compactRun),
        blindRun: compactRun(blindRun),
        blindExtraRun: compactRun(blindExtraRun),
        blindRun15k: compactRun(blindRun15k),
        policyInfo: blindRun.policyInfo || null,
        weights: globalBest.weights,
      },
    };

    saveCheckpoint(outPath, payload, true);
    console.log(`\n进化完成！总对局=${totalRuns}，总错误=${totalErrors}，总耗时=${totalWallSec}s`);
    console.log(`结果已写入: ${outPath}`);
    console.log(`断点已保存: ${ckptPath}`);
  } finally {
    guard.cleanup();
  }
}

function writeStageBotFiles(bundles, dir) {
  mkdirSync(dir, {recursive: true});
  return bundles.map((bundle, i) => {
    const file = resolve(dir, `main-${i}.js`);
    writeFileSync(file, bundle, 'utf8');
    return file;
  });
}

export {main};

const isMain = process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1]);
if (isMain) {
  main().catch(err => {
    console.error(err);
    process.exitCode = 1;
  });
}
