import {existsSync, readFileSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {GENE_COUNT} from './src/genome.js';
export {GENE_COUNT};

export const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)));

function resolveKrebsBin() {
  if (process.env.KREBS_BIN) return process.env.KREBS_BIN;
  const candidates = [
    resolve(PROJECT_ROOT, '../../krebs/target/fast/release/krebs'),
    resolve(PROJECT_ROOT, '../../../krebs/target/fast/release/krebs'),
    resolve(PROJECT_ROOT, '../krebs/target/fast/release/krebs'),
  ];
  for (const bin of candidates) {
    if (existsSync(bin)) return bin;
  }
  return 'krebs';
}

export const KREBS_BIN = resolveKrebsBin();
export const BASELINE_BOT = process.env.BASELINE_BOT || '';

export const MAX_TICKS = 10000;
export const DEFAULT_WORLD = '3x3';
export const DEFAULT_STAGE1_TICKS = 3500;
export const DEFAULT_STAGE1_KEEP = 6;

export const SEEDS = {
  train: [
    {seed: 3, label: '训练图 1（Seed 3）', shortLabel: '训练图 1 · Seed 3', desc: '3x3 世界 · 单矿主房（控制器东南）+ 邻房 2 矿/1 矿扩张'},
    {seed: 2, label: '训练图 2（Seed 2）', shortLabel: '训练图 2 · Seed 2', desc: '3x3 世界 · 双矿分散主房 + 邻房 2 矿/1 矿扩张'},
    {seed: 7, label: '训练图 3（Seed 7）', shortLabel: '训练图 3 · Seed 7', desc: '3x3 世界 · 单矿偏南、沼泽 4.12%、邻房双 2 矿布局'},
  ],
  blind: {
    seed: 11,
    label: '盲测图 1（Seed 11）',
    shortLabel: '盲测图 1 · Seed 11',
    desc: '3x3 世界 · 纵向对照盲测图（与 v2 同图对比）',
  },
  extraBlind: {
    seed: 19,
    label: '盲测图 2（Seed 19）',
    shortLabel: '盲测图 2 · Seed 19',
    desc: '3x3 世界 · 训练全程零触碰的第二盲测图（单矿主房）',
  },
};

SEEDS.blinds = [SEEDS.blind, SEEDS.extraBlind];
export const ALL_SEEDS = [...SEEDS.train, ...SEEDS.blinds];

// 6 图扩展训练集：保留原 3 图 [3, 2, 7]，新增 5 / 10 / 13（地形与矿点经 krebs tick-0 快照全量导出实测，
// 全程未触碰盲测种子 11 / 19；仅作多图推荐预设，默认 SEEDS.train 仍为 [3, 2, 7]）。
export const EXTENDED_TRAIN_SEEDS = [
  ...SEEDS.train.map(s => ({...s})),
  {seed: 5, label: '训练图 4（Seed 5）', shortLabel: '训练图 4 · Seed 5', desc: '3x3 世界 · 单矿贴控极近（矿距控制器 4 格/距出生点 9 格）+ 0% 沼泽极开阔、低墙 26.6%、邻矿东 1/南 2'},
  {seed: 10, label: '训练图 5（Seed 10）', shortLabel: '训练图 5 · Seed 10', desc: '3x3 世界 · 双矿贴出生点（距出生点 4/5 格）但远离控制器（21/24 格）+ 55.4% 超高墙迷宫、沼泽 5.96%、邻矿东 2/南 1'},
  {seed: 13, label: '训练图 6（Seed 13）', shortLabel: '训练图 6 · Seed 13', desc: '3x3 世界 · 近控（出生点距控 9 格）高沼泽 19.8% 低墙 24.8% + 一近控矿（距控 5 格）一远控矿（距控 25 格）非对称双矿'},
];

// Official Screeps controller upgrade thresholds (progress needed to go from level L to L+1)
export const RCL_UPGRADE_COST = {
  1: 200,
  2: 45000,
  3: 135000,
  4: 405000,
  5: 1215000,
  6: 3645000,
  7: 10935000,
};

export function cumulativeProgress(rcl, progress) {
  let total = Math.max(0, progress || 0);
  for (let lvl = 1; lvl < rcl; lvl++) {
    total += RCL_UPGRADE_COST[lvl] || 0;
  }
  return total;
}

export function computeScore({
  rcl,
  progress,
  rcl2Tick = null,
  rcl3Tick = null,
  rcl4Tick = null,
  rcl5Tick = null,
  maxTicks = MAX_TICKS,
}) {
  const cum = cumulativeProgress(rcl, progress);
  const bonus = (tick, mult) => (tick !== null && tick >= 1 && tick <= maxTicks ? (maxTicks - tick) * mult : 0);
  const rcl2Bonus = bonus(rcl2Tick, 0.05);
  const rcl3Bonus = bonus(rcl3Tick, 12);
  const rcl4Bonus = bonus(rcl4Tick, 35);
  const rcl5Bonus = bonus(rcl5Tick, 100);
  return {
    cumProgress: cum,
    rcl2Bonus,
    rcl3Bonus,
    rcl4Bonus,
    rcl5Bonus,
    score: cum + rcl2Bonus + rcl3Bonus + rcl4Bonus + rcl5Bonus,
  };
}

/**
 * Successive Halving two-stage ranking invariant:
 * Stage-2 promoted individuals (full horizon) ALWAYS rank strictly ahead of
 * stage-1 eliminated individuals, regardless of raw score.
 */
export function rankTwoStageCandidates(candidates) {
  return candidates.slice().sort((a, b) => {
    const sa = a.stage ?? 1;
    const sb = b.stage ?? 1;
    if (sa !== sb) return sb - sa;
    return (b.meanScore ?? 0) - (a.meanScore ?? 0);
  });
}

/**
 * Select the representative gen-1 individual for full-horizon comparison.
 * Under two-stage elimination, prefer the median of the stage-2 pool (evaluated
 * to maxTicks) so report tables never mix 3,000-tick and 15,000-tick metrics.
 * Falls back to the full ranked list only when no stage-2 candidates exist.
 */
export function selectGen1Typical(ranked) {
  if (!Array.isArray(ranked) || ranked.length === 0) return null;
  const stage2Pool = ranked.filter(x => x.stage === 2);
  const pool = stage2Pool.length > 0 ? stage2Pool : ranked;
  const med = pool[Math.floor(pool.length * 0.6)];
  const rank = ranked.indexOf(med) + 1;
  return {
    gen: 1,
    rank,
    meanScore: med.meanScore,
    meanCumProgress: med.meanCumProgress,
    stage: med.stage,
    ticksEvaluated: med.ticksEvaluated,
    runs: med.runs,
    weights: med.weights,
  };
}

// Legacy v1 MLP topology (kept for lossless warm-start widening)
export const V1_NET = {
  inSize: 13,
  hiddenSize: 16,
  outSize: 8,
};

// Default v2 MLP topology: 22 inputs -> 28 hidden (tanh) -> 15 actions (1,079 weights)
export const NET = {
  inSize: 22,
  hiddenSize: 28,
  outSize: 15,
};

export function netWeightCount(net = NET) {
  return net.inSize * net.hiddenSize + net.hiddenSize + net.hiddenSize * net.outSize + net.outSize;
}

export const WEIGHT_COUNT = netWeightCount(NET); // 1079（纯 MLP）
export const GENOME_WEIGHT_COUNT = WEIGHT_COUNT + GENE_COUNT; // 1108（MLP + 29 策略基因）

export function computeStage1Score(run) {
  return run.score || 0;
}

export const ACTION_LABELS = [
  '母巢待命蓄能',
  '现钱孵化 harvester',
  '按容量预算孵化 hauler',
  '现钱孵化 upgrader',
  '按容量预算孵化 builder',
  '按容量预算孵化 harvester',
  '按容量预算孵化 upgrader',
  '放置 1 个扩展工地',
  '放置主房矿点容器工地',
  '铺设一段主干路（≤4格）',
  '放置升级容器 / 仓库',
  '激活 1 个相邻外矿房',
  '孵化外矿采矿兵 remoteHarvester',
  '孵化外矿搬运兵 remoteHauler',
  '孵化外矿预定兵 reserver（≥650）',
];

export const ACTION_SHORT = [
  '待命',
  '小采矿兵',
  '小搬运兵',
  '小升级兵',
  '小建造兵',
  '大采矿兵',
  '大升级兵',
  '放扩展',
  '矿容器',
  '铺主干路',
  '升容/仓库',
  '开外矿',
  '外矿采矿',
  '外矿搬运',
  '外矿预定',
];

// Evolution hyper-parameters
export const EVO_CONFIG = {
  generations: 16,
  population: 20,
  elites: 4,
  immigrants: 2,
  workers: 8,
  rngSeed: 20261224,
};

// Deterministic PRNG (Mulberry32) with inspectable state for lossless resume
export function createRng(seed, initialState = null) {
  let a = (initialState === null || initialState === undefined ? seed : initialState) >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  next.getState = () => a >>> 0;
  return next;
}

export function gaussian(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Pure random blank-slate initialization (no manual hints)
export function randomWeights(rng, scale = 0.7, count = WEIGHT_COUNT) {
  const w = new Array(count);
  for (let i = 0; i < count; i++) {
    w[i] = Number((gaussian(rng) * scale).toFixed(5));
  }
  return w;
}

export function crossoverUniform(a, b, rng) {
  const len = Math.min(a.length, b.length);
  const child = new Array(len);
  for (let i = 0; i < len; i++) {
    child[i] = rng() < 0.5 ? a[i] : b[i];
  }
  return child;
}

export function mutateGaussian(weights, rng, rate, sigma) {
  const out = weights.slice();
  for (let i = 0; i < out.length; i++) {
    if (rng() < rate) {
      out[i] = Math.max(-6, Math.min(6, Number((out[i] + gaussian(rng) * sigma).toFixed(5))));
    }
  }
  return out;
}

export function crossoverGenome(a, b, rng, netSpec = NET) {
  const len = Math.min(a.length, b.length);
  const mlpCount = Math.min(netWeightCount(netSpec), len);
  const child = new Array(len);
  const {inSize, hiddenSize, outSize} = netSpec;
  const b1Off = inSize * hiddenSize;
  const w2Off = b1Off + hiddenSize;
  const b2Off = w2Off + hiddenSize * outSize;
  for (let j = 0; j < hiddenSize; j++) {
    const fromA = rng() < 0.5;
    const src = fromA ? a : b;
    for (let i = 0; i < inSize; i++) {
      const idx = j * inSize + i;
      if (idx < mlpCount) child[idx] = src[idx];
    }
    if (b1Off + j < mlpCount) child[b1Off + j] = src[b1Off + j];
    for (let k = 0; k < outSize; k++) {
      const idx = w2Off + k * hiddenSize + j;
      if (idx < mlpCount) child[idx] = src[idx];
    }
  }
  for (let k = 0; k < outSize && b2Off + k < mlpCount; k++) {
    child[b2Off + k] = (rng() < 0.5 ? a : b)[b2Off + k];
  }
  for (let i = mlpCount; i < len; i++) {
    if (rng() < 0.5) {
      const alpha = -0.15 + 1.3 * rng();
      child[i] = Math.max(-6, Math.min(6, Number((alpha * a[i] + (1 - alpha) * b[i]).toFixed(5))));
    } else {
      child[i] = (rng() < 0.5 ? a : b)[i];
    }
  }
  return child;
}

export function mutateGenome(weights, rng, rate, sigma, netSpec = NET) {
  const out = weights.slice();
  const mlpCount = netWeightCount(netSpec);
  const tailRate = Math.min(0.45, Math.max(0.18, rate * 2.5));
  const tailSigma = Math.max(0.25, sigma * 1.15);
  for (let i = 0; i < out.length; i++) {
    const isGene = i >= mlpCount;
    if (rng() < (isGene ? tailRate : rate)) {
      const s = isGene ? tailSigma : sigma;
      out[i] = Math.max(-6, Math.min(6, Number((out[i] + gaussian(rng) * s).toFixed(5))));
    }
  }
  return out;
}

function stripExports(src) {
  return src
    .replace(/^module\.exports\s*=\s*\{[\s\S]*?\};?\s*$/gm, '')
    .replace(/^export\s+\{[\s\S]*?\};?\s*$/gm, '');
}

const genomeSrc = readFileSync(resolve(PROJECT_ROOT, 'src/genome.js'), 'utf8');
const actionMaskSrc = readFileSync(resolve(PROJECT_ROOT, 'src/action-mask.js'), 'utf8');
const trafficSrc = readFileSync(resolve(PROJECT_ROOT, 'src/traffic.js'), 'utf8');
const placementSrc = readFileSync(resolve(PROJECT_ROOT, 'src/placement.js'), 'utf8');
const plannerSrc = readFileSync(resolve(PROJECT_ROOT, 'src/planner-v2.js'), 'utf8');
const energyFlowSrc = readFileSync(resolve(PROJECT_ROOT, 'src/energy-flow.js'), 'utf8');
const pullTugSrc = readFileSync(resolve(PROJECT_ROOT, 'src/pull-tug.js'), 'utf8');
const workerSrc = readFileSync(resolve(PROJECT_ROOT, 'src/worker-roles.js'), 'utf8');
const remoteWorkerSrc = readFileSync(resolve(PROJECT_ROOT, 'src/remote-workers.js'), 'utf8');
const commanderSrc = readFileSync(resolve(PROJECT_ROOT, 'src/commander-bot.js'), 'utf8');

/**
 * Bundle modular source files + genome weights into a single standalone main.js string for krebs / Screeps.
 */
export function buildBotBundle(weights, cfg = {}, netSpec = NET) {
  const expected = netWeightCount(netSpec);
  const validLengths = [expected, expected + 22, expected + 25, expected + 27, expected + GENE_COUNT];
  if (!Array.isArray(weights) || !validLengths.includes(weights.length)) {
    throw new Error(`weights length mismatch: expected ${validLengths.join(' or ')} for topology ${netSpec.inSize}->${netSpec.hiddenSize}->${netSpec.outSize}, got ${Array.isArray(weights) ? weights.length : typeof weights}`);
  }
  const fullCfg = {
    maxTicks: MAX_TICKS,
    record: false,
    sampleEvery: 50,
    ...cfg,
  };
  return [
    `const __NET_SPEC = ${JSON.stringify(netSpec)};`,
    `const __WEIGHTS = ${JSON.stringify(weights)};`,
    `const __CFG = ${JSON.stringify(fullCfg)};`,
    stripExports(genomeSrc),
    stripExports(actionMaskSrc),
    stripExports(trafficSrc),
    stripExports(placementSrc),
    stripExports(plannerSrc),
    stripExports(energyFlowSrc),
    stripExports(pullTugSrc),
    stripExports(workerSrc),
    stripExports(remoteWorkerSrc),
    commanderSrc,
  ].join('\n\n');
}
