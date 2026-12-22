import {existsSync, readFileSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

export const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)));

function resolveKrebsBin() {
  if (process.env.KREBS_BIN) return process.env.KREBS_BIN;
  const siblingBin = resolve(PROJECT_ROOT, '../krebs/target/fast/release/krebs');
  if (existsSync(siblingBin)) return siblingBin;
  return 'krebs';
}

export const KREBS_BIN = resolveKrebsBin();
export const BASELINE_BOT = process.env.BASELINE_BOT || '';

export const MAX_TICKS = 3000;

export const SEEDS = {
  train: [
    {seed: 3, label: '训练图 1（开阔平原）', shortLabel: '训练图 1 · Seed 3', desc: '天然墙壁 475 / 沼泽 90 / 平地 1935，控制器近母巢'},
    {seed: 2, label: '训练图 2（沼泽泥泞）', shortLabel: '训练图 2 · Seed 2', desc: '天然墙壁 721 / 沼泽 421 / 平地 1358，能量源近母巢但控制器偏远'},
  ],
  blind: {
    seed: 11,
    label: '盲测图（重墙迷宫）',
    shortLabel: '盲测图 · Seed 11',
    desc: '天然墙壁 1330 / 沼泽 48 / 平地 1122，双能量源远在西侧',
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

export function computeScore({rcl, progress, rcl2Tick = null, rcl3Tick = null, maxTicks = MAX_TICKS}) {
  const cum = cumulativeProgress(rcl, progress);
  const rcl2Bonus = rcl2Tick !== null && rcl2Tick >= 1 && rcl2Tick <= maxTicks ? (maxTicks - rcl2Tick) * 2 : 0;
  const rcl3Bonus = rcl3Tick !== null && rcl3Tick >= 1 && rcl3Tick <= maxTicks ? (maxTicks - rcl3Tick) * 10 : 0;
  return {
    cumProgress: cum,
    rcl2Bonus,
    rcl3Bonus,
    score: cum + rcl2Bonus + rcl3Bonus,
  };
}

// Default MLP topology: 13 inputs -> 16 hidden (tanh) -> 8 actions
export const NET = {
  inSize: 13,
  hiddenSize: 16,
  outSize: 8,
};

export function netWeightCount(net = NET) {
  return net.inSize * net.hiddenSize + net.hiddenSize + net.hiddenSize * net.outSize + net.outSize;
}

export const WEIGHT_COUNT = netWeightCount(NET); // 360

export const ACTION_LABELS = [
  '按兵不动（攒能量）',
  '孵化小号 harvester（200）',
  '孵化小号 hauler（200）',
  '孵化小号 upgrader（200）',
  '孵化小号 builder（200）',
  '满配孵化大号 harvester',
  '满配孵化大号 upgrader',
  '放置 1 个扩展工地',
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
];

// Evolution hyper-parameters
export const EVO_CONFIG = {
  generations: 25,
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

const workerSrc = readFileSync(resolve(PROJECT_ROOT, 'src/worker-roles.js'), 'utf8');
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
    sampleEvery: 10,
    ...cfg,
  };
  return [
    `const __NET_SPEC = ${JSON.stringify(netSpec)};`,
    `const __WEIGHTS = ${JSON.stringify(weights)};`,
    `const __CFG = ${JSON.stringify(fullCfg)};`,
    workerSrc.replace(/^module\.exports\s*=\s*\{[^}]*\};?\s*$/m, ''),
    commanderSrc,
  ].join('\n\n');
}
