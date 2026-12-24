import {existsSync, readFileSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {LEGACY_V4_WEIGHTS, TOTAL_WEIGHTS, upgradeLegacyWeightsV4} from './src/genome-v4.js';

export {LEGACY_V4_WEIGHTS, TOTAL_WEIGHTS, upgradeLegacyWeightsV4};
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
export const DEFAULT_WORLD = '3x3';
export const MAX_TICKS = 12000;
export const DEFAULT_STAGE1_TICKS = 3500;
export const DEFAULT_STAGE1_KEEP = 6;
export const BOOTSTRAP_FUNNEL = {mode: 'bootstrap', rung1: 3500, rung2: 7500, rung3: 12000};
export const LONG_FUNNEL = {mode: 'long', rung1: 4000, rung2: 10000, rung3: 25000};

export const SEEDS = {
  train: [
    {seed: 3, label: 'Seed 3'},
    {seed: 2, label: 'Seed 2'},
    {seed: 7, label: 'Seed 7'},
  ],
  extendedTrain: [
    {seed: 3, label: 'Seed 3'},
    {seed: 2, label: 'Seed 2'},
    {seed: 7, label: 'Seed 7'},
    {seed: 5, label: 'Seed 5'},
    {seed: 10, label: 'Seed 10'},
    {seed: 13, label: 'Seed 13'},
  ],
  blinds: [11, 19],
};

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
  for (let lvl = 1; lvl < rcl; lvl++) total += RCL_UPGRADE_COST[lvl] || 0;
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

export function computeFitness({score, cumProgress, harvestedEnergy = 0, deliveredSpawnEnergy = 0}) {
  if (cumProgress > 0) return score;
  return Math.min(0.99, harvestedEnergy * 0.0005 + deliveredSpawnEnergy * 0.002);
}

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

export function randomWeights(rng, scale = 0.7, count = TOTAL_WEIGHTS) {
  const w = new Array(count);
  for (let i = 0; i < count; i++) {
    w[i] = Number((gaussian(rng) * scale).toFixed(5));
  }
  return w;
}

export function crossoverV4(a, b, rng) {
  const len = Math.min(a.length, b.length);
  const child = new Array(len);
  const arithmetic = rng() < 0.45;
  for (let i = 0; i < len; i++) {
    if (arithmetic) {
      const alpha = -0.1 + 1.2 * rng();
      child[i] = Math.max(-6, Math.min(6, Number((alpha * a[i] + (1 - alpha) * b[i]).toFixed(5))));
    } else {
      child[i] = rng() < 0.5 ? a[i] : b[i];
    }
  }
  return child;
}

export function mutateV4(weights, rng, rate, sigma) {
  const out = weights.slice();
  for (let i = 0; i < out.length; i++) {
    if (rng() < rate) {
      out[i] = Math.max(-6, Math.min(6, Number((out[i] + gaussian(rng) * sigma).toFixed(5))));
    }
  }
  return out;
}

function stripModuleSyntax(src) {
  return src
    .replace(/^import\s+[\s\S]*?\s+from\s+['"][^'"]+['"];?\s*$/gm, '')
    .replace(/^export\s+\{[\s\S]*?\};?\s*$/gm, '');
}

const genomeSrc = readFileSync(resolve(PROJECT_ROOT, 'src/genome-v4.js'), 'utf8');
const safetySrc = readFileSync(resolve(PROJECT_ROOT, 'src/safety-v4.js'), 'utf8');
const worldSrc = readFileSync(resolve(PROJECT_ROOT, 'src/world-v4.js'), 'utf8');
const navSrc = readFileSync(resolve(PROJECT_ROOT, 'src/nav-v4.js'), 'utf8');
const physicsSrc = readFileSync(resolve(PROJECT_ROOT, 'src/physics-v4.js'), 'utf8');
const tugSrc = readFileSync(resolve(PROJECT_ROOT, 'src/tug-v4.js'), 'utf8');
const infraSrc = readFileSync(resolve(PROJECT_ROOT, 'src/infra-v4.js'), 'utf8');
const supplySrc = readFileSync(resolve(PROJECT_ROOT, 'src/supply-v4.js'), 'utf8');
const handsSrc = readFileSync(resolve(PROJECT_ROOT, 'src/hands-v4.js'), 'utf8');
const runtimeSrc = readFileSync(resolve(PROJECT_ROOT, 'src/runtime-v4.js'), 'utf8');

export function buildBotBundle(weights, cfg = {}) {
  if (!Array.isArray(weights) || weights.length !== TOTAL_WEIGHTS) {
    throw new Error(`weights length mismatch: expected ${TOTAL_WEIGHTS}, got ${Array.isArray(weights) ? weights.length : typeof weights}`);
  }
  const fullCfg = {maxTicks: MAX_TICKS, ...cfg};
  return [
    `const __WEIGHTS = ${JSON.stringify(weights)};`,
    `const __CFG = ${JSON.stringify(fullCfg)};`,
    stripModuleSyntax(genomeSrc),
    stripModuleSyntax(safetySrc),
    stripModuleSyntax(worldSrc),
    stripModuleSyntax(navSrc),
    stripModuleSyntax(physicsSrc),
    stripModuleSyntax(tugSrc),
    stripModuleSyntax(infraSrc),
    stripModuleSyntax(supplySrc),
    stripModuleSyntax(handsSrc),
    stripModuleSyntax(runtimeSrc),
    'const __V4_GENOME = decodeGenomeV4(__WEIGHTS);',
    'module.exports.loop = function () { runTickV4(__V4_GENOME, __CFG); };',
  ].join('\n\n');
}
