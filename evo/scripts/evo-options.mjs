export function parsePositiveInt(val, name) {
  const n = Number(val);
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error(`Invalid --${name}: expected positive integer, got ${val}`);
  }
  return n;
}

export function parseNonNegInt(val, name) {
  const n = Number(val);
  if (!Number.isInteger(n) || n < 0) {
    throw new Error(`Invalid --${name}: expected non-negative integer, got ${val}`);
  }
  return n;
}

/**
 * Parse and validate --seeds (comma-separated positive integers, order preserved).
 * Blind seeds (default [11, 19]) are rejected unless allowBlind === true.
 */
export function parseTrainSeeds(raw, opts = {}) {
  const blindSeeds = opts.blindSeeds || [11, 19];
  if (typeof raw !== 'string') {
    throw new Error(`Invalid --seeds: expected comma-separated positive integers (e.g. 3,2,7), got ${JSON.stringify(raw)}`);
  }
  if (raw.trim() === '') {
    throw new Error('Invalid --seeds: seed list must not be empty');
  }
  const parts = raw.split(',');
  const nums = parts.map(part => {
    const token = part.trim();
    if (!/^[0-9]+$/.test(token)) {
      throw new Error(`Invalid --seeds: "${part}" is not a positive integer (list: ${raw})`);
    }
    const n = Number(token);
    if (!Number.isSafeInteger(n) || n <= 0) {
      throw new Error(`Invalid --seeds: expected positive integer, got "${part}"`);
    }
    return n;
  });
  const seen = new Set();
  for (const n of nums) {
    if (seen.has(n)) throw new Error(`Invalid --seeds: duplicate seed ${n} (list: ${raw})`);
    seen.add(n);
  }
  if (!opts.allowBlind) {
    const hits = nums.filter(n => blindSeeds.includes(n));
    if (hits.length) {
      throw new Error(
        `Blind seed leak blocked: --seeds contains blind test seed(s) ${hits.join(', ')}. ` +
        `盲测种子（${blindSeeds.join(', ')}）严格隔离，严禁混入训练集；仅在显式传 --allow-blind-seed 时才放行（日常训练禁用）。`
      );
    }
  }
  return nums;
}
