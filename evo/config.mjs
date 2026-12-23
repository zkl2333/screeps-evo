import {existsSync, readFileSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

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

export const MAX_TICKS = 15000;
export const DEFAULT_WORLD = '3x3';
export const DEFAULT_STAGE1_TICKS = 3000;
export const DEFAULT_STAGE1_KEEP = 8;

export const SEEDS = {
  train: [
    {seed: 3, label: '训练图 1（Seed 3）', shortLabel: '训练图 1 · Seed 3', desc: '3x3 世界 · 单矿主房起步 + 相邻外矿扩张'},
    {seed: 2, label: '训练图 2（Seed 2）', shortLabel: '训练图 2 · Seed 2', desc: '3x3 世界 · 双矿沼泽主房 + 相邻外矿扩张'},
  ],
  blind: {
    seed: 11,
    label: '盲测图（Seed 11）',
    shortLabel: '盲测图 · Seed 11',
    desc: '3x3 世界 · 未参与训练的全新地形盲测',
  },
};

export const ALL_SEEDS = [...SEEDS.train, SEEDS.blind];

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
  const rcl2Bonus = bonus(rcl2Tick, 2);
  const rcl3Bonus = bonus(rcl3Tick, 10);
  const rcl4Bonus = bonus(rcl4Tick, 25);
  const rcl5Bonus = bonus(rcl5Tick, 60);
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

export const WEIGHT_COUNT = netWeightCount(NET); // 1079

export const ACTION_LABELS = [
  '按兵不动（攒能量）',
  '孵化小号 harvester（200）',
  '孵化小号 hauler（200）',
  '孵化小号 upgrader（200）',
  '孵化小号 builder（200）',
  '满配孵化大号 harvester（≤1800）',
  '满配孵化大号 upgrader（≤1800）',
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
  generations: 20,
  population: 24,
  elites: 4,
  immigrants: 2,
  workers: 8,
  rngSeed: 20261222,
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

function stripExports(src) {
  return src
    .replace(/^module\.exports\s*=\s*\{[\s\S]*?\};?\s*$/gm, '')
    .replace(/^export\s+\{[\s\S]*?\};?\s*$/gm, '');
}

const plannerSrc = readFileSync(resolve(PROJECT_ROOT, 'src/planner-v2.js'), 'utf8');
const workerSrc = readFileSync(resolve(PROJECT_ROOT, 'src/worker-roles.js'), 'utf8');
const remoteWorkerSrc = readFileSync(resolve(PROJECT_ROOT, 'src/remote-workers.js'), 'utf8');
const commanderSrc = readFileSync(resolve(PROJECT_ROOT, 'src/commander-bot.js'), 'utf8');

/**
 * Bundle modular source files + genome weights into a single standalone main.js string for krebs / Screeps.
 */
export function buildBotBundle(weights, cfg = {}, netSpec = NET) {
  const expected = netWeightCount(netSpec);
  if (!Array.isArray(weights) || weights.length !== expected) {
    throw new Error(`weights length mismatch: expected ${expected} for topology ${netSpec.inSize}->${netSpec.hiddenSize}->${netSpec.outSize}, got ${Array.isArray(weights) ? weights.length : typeof weights}`);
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
    stripExports(plannerSrc),
    stripExports(workerSrc),
    stripExports(remoteWorkerSrc),
    commanderSrc,
  ].join('\n\n');
}
