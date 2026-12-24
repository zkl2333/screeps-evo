import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {dirname} from 'node:path';
import {GENE_COUNT} from './genome.js';

/**
 * Compute total parameter count for a 2-layer MLP:
 * W1 (hidden x in), b1 (hidden), W2 (out x hidden), b2 (out).
 */
export function weightCountForNet(net) {
  validateNetSpec(net);
  return net.inSize * net.hiddenSize + net.hiddenSize + net.hiddenSize * net.outSize + net.outSize;
}

export function validateNetSpec(net) {
  if (!net || typeof net !== 'object') {
    throw new Error('Invalid network topology: expected object');
  }
  const {inSize, hiddenSize, outSize} = net;
  for (const [k, v] of [['inSize', inSize], ['hiddenSize', hiddenSize], ['outSize', outSize]]) {
    if (!Number.isInteger(v) || v <= 0) {
      throw new Error(`Invalid network topology: ${k} must be a positive integer, got ${v}`);
    }
  }
  return {inSize, hiddenSize, outSize};
}

export function validateWeights(weights, net) {
  const expected = weightCountForNet(net);
  const validLengths = [expected, expected + 22, expected + 25, expected + 27, expected + GENE_COUNT];
  if (!Array.isArray(weights) || !validLengths.includes(weights.length)) {
    throw new Error(
      `Weights length mismatch: expected ${validLengths.join(' or ')} for ${net.inSize}->${net.hiddenSize}->${net.outSize}, got ${Array.isArray(weights) ? weights.length : typeof weights}`
    );
  }
  for (let i = 0; i < weights.length; i++) {
    if (typeof weights[i] !== 'number' || !Number.isFinite(weights[i])) {
      throw new Error(`Invalid weight at index ${i}: expected finite number, got ${weights[i]}`);
    }
  }
  return true;
}

function defaultGaussian(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Pure-JS reference MLP forward pass matching src/commander-bot.js (__forward).
 * Returns raw output logits and argmax action index.
 */
export function forwardMlp(inputs, weights, net) {
  const {inSize, hiddenSize, outSize} = validateNetSpec(net);
  validateWeights(weights, net);
  if (!Array.isArray(inputs) || inputs.length < inSize) {
    throw new Error(`Inputs length mismatch: expected at least ${inSize}, got ${Array.isArray(inputs) ? inputs.length : typeof inputs}`);
  }
  const h = new Array(hiddenSize);
  const b1Off = inSize * hiddenSize;
  const w2Off = b1Off + hiddenSize;
  const b2Off = w2Off + hiddenSize * outSize;

  for (let j = 0; j < hiddenSize; j++) {
    let sum = weights[b1Off + j];
    const row = j * inSize;
    for (let i = 0; i < inSize; i++) sum += inputs[i] * weights[row + i];
    h[j] = Math.tanh(sum);
  }

  const logits = new Array(outSize);
  let action = 0;
  let bestVal = -Infinity;
  for (let k = 0; k < outSize; k++) {
    let sum = weights[b2Off + k];
    const row = w2Off + k * hiddenSize;
    for (let j = 0; j < hiddenSize; j++) sum += h[j] * weights[row + j];
    logits[k] = sum;
    if (sum > bestVal) {
      bestVal = sum;
      action = k;
    }
  }
  return {logits, action};
}

/**
 * Lossless zero-initialized network widening.
 * Guarantees that for any input vector whose first oldNet.inSize elements match,
 * every existing output channel k < oldNet.outSize produces bit-identical logits.
 */
export function widenWeights(weights, oldNet, newNet) {
  const oldSpec = validateNetSpec(oldNet);
  const newSpec = validateNetSpec(newNet);
  validateWeights(weights, oldSpec);

  if (
    newSpec.inSize < oldSpec.inSize ||
    newSpec.hiddenSize < oldSpec.hiddenSize ||
    newSpec.outSize < oldSpec.outSize
  ) {
    throw new Error(
      `Cannot shrink network topology: ${oldSpec.inSize}->${oldSpec.hiddenSize}->${oldSpec.outSize} to ${newSpec.inSize}->${newSpec.hiddenSize}->${newSpec.outSize}`
    );
  }

  const oldB1Off = oldSpec.inSize * oldSpec.hiddenSize;
  const oldW2Off = oldB1Off + oldSpec.hiddenSize;
  const oldB2Off = oldW2Off + oldSpec.hiddenSize * oldSpec.outSize;

  const oldTotal = weightCountForNet(oldSpec);
  const oldTailCount = weights.length - oldTotal;
  const hasStrategyGenes = oldTailCount > 0;
  const newTotal = weightCountForNet(newSpec);
  const out = new Array(newTotal + (hasStrategyGenes ? GENE_COUNT : 0)).fill(0);
  const newB1Off = newSpec.inSize * newSpec.hiddenSize;
  const newW2Off = newB1Off + newSpec.hiddenSize;
  const newB2Off = newW2Off + newSpec.hiddenSize * newSpec.outSize;

  // Copy W1 and b1 into top-left block
  for (let j = 0; j < oldSpec.hiddenSize; j++) {
    const oldRow = j * oldSpec.inSize;
    const newRow = j * newSpec.inSize;
    for (let i = 0; i < oldSpec.inSize; i++) {
      out[newRow + i] = weights[oldRow + i];
    }
    out[newB1Off + j] = weights[oldB1Off + j];
  }

  // Copy W2 and b2 into top-left block
  for (let k = 0; k < oldSpec.outSize; k++) {
    const oldRow = oldW2Off + k * oldSpec.hiddenSize;
    const newRow = newW2Off + k * newSpec.hiddenSize;
    for (let j = 0; j < oldSpec.hiddenSize; j++) {
      out[newRow + j] = weights[oldRow + j];
    }
    out[newB2Off + k] = weights[oldB2Off + k];
  }

  if (hasStrategyGenes) {
    for (let i = 0; i < Math.min(oldTailCount, GENE_COUNT); i++) out[newTotal + i] = weights[oldTotal + i];
  }
  return out;
}

/**
 * Build a warm-start initial population from a champion weight vector:
 * - index 0: exact copy of original elite
 * - middle: small Gaussian-perturbed variants
 * - tail: small number of fresh random immigrants for exploration
 */
export function seedPopulationFromWarmStart(weights, popSize, rng, opts = {}) {
  if (!Array.isArray(weights) || weights.length === 0) {
    throw new Error('seedPopulationFromWarmStart requires a non-empty weight array');
  }
  if (!Number.isInteger(popSize) || popSize < 1) {
    throw new Error(`seedPopulationFromWarmStart requires popSize >= 1, got ${popSize}`);
  }
  if (typeof rng !== 'function') {
    throw new Error('seedPopulationFromWarmStart requires an rng function');
  }

  const rate = opts.rate ?? 0.25;
  const sigma = opts.sigma ?? 0.08;
  const minWeight = opts.minWeight ?? -6;
  const maxWeight = opts.maxWeight ?? 6;
  const randomScale = opts.randomScale ?? 0.7;
  const defaultImmigrants = popSize >= 4 ? Math.max(1, Math.min(2, Math.floor(popSize * 0.1))) : 0;
  const maxAllowedImmigrants = Math.max(0, popSize - 2);
  const requestedImmigrants = opts.immigrants !== undefined ? opts.immigrants : defaultImmigrants;
  if (!Number.isInteger(requestedImmigrants) || requestedImmigrants < 0) {
    throw new Error(`Invalid immigrants count: ${requestedImmigrants}`);
  }
  const immigrants = popSize <= 1 ? 0 : Math.min(requestedImmigrants, maxAllowedImmigrants);
  const mutantCount = Math.max(0, popSize - 1 - immigrants);

  const pop = [weights.slice()];
  for (let m = 0; m < mutantCount; m++) {
    const child = weights.slice();
    let changed = false;
    for (let i = 0; i < child.length; i++) {
      if (rng() < rate) {
        const next = Number((child[i] + defaultGaussian(rng) * sigma).toFixed(5));
        const clamped = Math.max(minWeight, Math.min(maxWeight, next));
        if (clamped !== child[i]) changed = true;
        child[i] = clamped;
      }
    }
    // Guarantee non-trivial perturbation when sigma > 0 and rate > 0
    if (!changed && sigma > 0 && rate > 0 && child.length > 0) {
      const idx = Math.floor(rng() * child.length);
      const delta = (defaultGaussian(rng) || 1) * sigma;
      child[idx] = Math.max(minWeight, Math.min(maxWeight, Number((child[idx] + delta).toFixed(5))));
    }
    pop.push(child);
  }

  for (let r = 0; r < immigrants; r++) {
    const fresh = new Array(weights.length);
    for (let i = 0; i < weights.length; i++) {
      fresh[i] = Number((defaultGaussian(rng) * randomScale).toFixed(5));
    }
    pop.push(fresh);
  }

  return pop;
}

/**
 * Infer topology from a parsed checkpoint/archive/evolution object, falling back to fallbackNet.
 */
function inferTopology(obj, weights, fallbackNet) {
  const raw = obj?.topology || obj?.meta?.topology || obj?.net;
  if (raw && typeof raw === 'object') {
    const spec = validateNetSpec(raw);
    validateWeights(weights, spec);
    return spec;
  }
  if (fallbackNet) {
    const spec = validateNetSpec(fallbackNet);
    validateWeights(weights, spec);
    return spec;
  }
  throw new Error('Checkpoint is missing network topology metadata');
}

/**
 * Normalize a parsed JSON object (single champion archive, evolution.json, or population checkpoint)
 * into a unified structure.
 */
export function extractChampion(data, fallbackNet = {inSize: 13, hiddenSize: 16, outSize: 8}) {
  if (!data || typeof data !== 'object') {
    throw new Error('Invalid checkpoint payload: expected JSON object');
  }

  // Case 1: Single champion weight archive { version, name, topology, maxTicks, metrics, weights }
  if (Array.isArray(data.weights)) {
    const topology = inferTopology(data, data.weights, fallbackNet);
    return {
      kind: 'champion',
      name: data.name || 'champion',
      topology,
      maxTicks: data.maxTicks ?? null,
      metrics: data.metrics ?? null,
      weights: data.weights.slice(),
    };
  }

  // Case 2: Full population checkpoint { kind: 'population-checkpoint', globalBest: { weights }, population, ... }
  if (data.kind === 'population-checkpoint' || Array.isArray(data.population)) {
    const best = data.globalBest;
    const weights = Array.isArray(best?.weights) ? best.weights : data.population?.[0];
    if (!Array.isArray(weights)) {
      throw new Error('Population checkpoint does not contain valid globalBest or population weights');
    }
    const topology = inferTopology(data, weights, fallbackNet);
    return {
      kind: 'population-checkpoint',
      name: data.name || `checkpoint-gen${data.generation ?? '?'}`,
      topology,
      maxTicks: data.maxTicks ?? null,
      metrics: best
        ? {
            gen: best.gen ?? data.generation ?? null,
            meanScore: best.meanScore ?? null,
            meanCumProgress: best.meanCumProgress ?? null,
            maxRcl: best.maxRcl ?? null,
            meanRcl2Tick: best.meanRcl2Tick ?? null,
            meanRcl3Tick: best.meanRcl3Tick ?? null,
          }
        : null,
      weights: weights.slice(),
    };
  }

  // Case 3: Evolution output (data/evolution.json) { meta, best: { weights, ... } }
  if (data.best && Array.isArray(data.best.weights)) {
    const topology = inferTopology(data, data.best.weights, fallbackNet);
    return {
      kind: 'evolution',
      name: data.name || `evolution-gen${data.best.gen ?? '?'}`,
      topology,
      maxTicks: data.meta?.maxTicks ?? data.maxTicks ?? null,
      metrics: {
        gen: data.best.gen ?? null,
        meanScore: data.best.meanScore ?? null,
        meanCumProgress: data.best.meanCumProgress ?? null,
        maxRcl: data.best.maxRcl ?? null,
        meanRcl2Tick: data.best.meanRcl2Tick ?? null,
        meanRcl3Tick: data.best.meanRcl3Tick ?? null,
        trainRuns: data.best.trainRuns ?? null,
        blindRun: data.best.blindRun ?? null,
      },
      weights: data.best.weights.slice(),
    };
  }

  throw new Error('Unrecognized checkpoint format: expected weights, best.weights, or population checkpoint');
}

export function serializeCheckpoint(data, pretty = true) {
  if (!data || typeof data !== 'object') {
    throw new Error('serializeCheckpoint requires an object payload');
  }
  return pretty ? JSON.stringify(data, null, 2) + '\n' : JSON.stringify(data);
}

export function saveCheckpoint(filePath, data, pretty = true) {
  mkdirSync(dirname(filePath), {recursive: true});
  writeFileSync(filePath, serializeCheckpoint(data, pretty), 'utf8');
  return filePath;
}

export function loadCheckpoint(filePath) {
  const raw = readFileSync(filePath, 'utf8');
  return JSON.parse(raw);
}

/**
 * Extract ordered trainSeeds metadata from a checkpoint / evolution archive, or fallback when absent.
 */
export function extractTrainSeeds(data, fallback = null) {
  if (!data || typeof data !== 'object') return Array.isArray(fallback) ? fallback.slice() : fallback;
  const candidates = [data.trainSeeds, data.meta?.trainSeeds, data.config?.trainSeeds, data.carriedMeta?.trainSeeds];
  for (const c of candidates) {
    if (Array.isArray(c) && c.length > 0 && c.every(s => Number.isInteger(s))) return c.slice();
  }
  return Array.isArray(fallback) ? fallback.slice() : fallback;
}

/**
 * Describe why carried elite cache metadata cannot be reused on the current run (null when compatible).
 */
export function describeTrainMetaMismatch(prevMeta, currentMeta) {
  if (!prevMeta || typeof prevMeta !== 'object') {
    return '断点缺少 carriedMeta（无法证明旧精英分数来自当前图集/世界/tick），放弃直通并强制重评';
  }
  const diffs = [];
  if (prevMeta.world !== currentMeta.world) diffs.push(`world ${prevMeta.world} -> ${currentMeta.world}`);
  if (prevMeta.maxTicks !== currentMeta.maxTicks) diffs.push(`maxTicks ${prevMeta.maxTicks} -> ${currentMeta.maxTicks}`);
  const a = Array.isArray(prevMeta.trainSeeds) ? prevMeta.trainSeeds : [];
  const b = Array.isArray(currentMeta.trainSeeds) ? currentMeta.trainSeeds : [];
  const sameSeeds = a.length === b.length && a.every((v, i) => v === b[i]);
  if (!sameSeeds) diffs.push(`trainSeeds [${a.join(',')}] -> [${b.join(',')}]`);
  if (prevMeta.geneCount !== undefined && currentMeta.geneCount !== undefined && prevMeta.geneCount !== currentMeta.geneCount) {
    diffs.push(`geneCount ${prevMeta.geneCount} -> ${currentMeta.geneCount}`);
  }
  return diffs.length ? diffs.join('；') : null;
}
