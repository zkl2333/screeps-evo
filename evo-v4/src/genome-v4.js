/**
 * evo-v4 unified genome topology, 949->TOTAL lossless grafting & pure neural inference.
 * Zero role concepts, zero fixed body slots, zero mutable module state.
 */

const V4_PART_COSTS = {work: 100, carry: 50, move: 50, claim: 600};

const V4_SPAWN_IN = 22;
const V4_SPAWN_HID = 16;
const V4_SPAWN_OUT = 6;
const V4_INFRA_OUT = 5; // [skip, ext, container, storage, road]

const V4_LEGACY_FOOT_IN = 19;
const V4_FOOT_IN = 28; // +ttlRatio, costRatio, type7, type8, 5-dim supply field
const V4_FOOT_HID = 16;
const V4_FOOT_OUT = 1;

const V4_WORK_FEATS = 4;
const V4_WORK_ACTIONS = 4;
const V4_TAKE_FEATS = 6;
const V4_TRANSFER_FEATS = 8;
const V4_MLP_IN = 10;
const V4_MLP_HID = 8;
const V4_MLP_SIZE = V4_MLP_IN * V4_MLP_HID + V4_MLP_HID + V4_MLP_HID + 1; // 97
const V4_RENEW_FEATS = 6;
const V4_FIELD_DIMS = 7;
const V4_FIELD_TYPES = 4; // ext, container, storage, spawn
const V4_SCALAR_COUNT = 6;
const V4_EXTRA_SCALAR_COUNT = 7; // [renewFoot, feedFoot, renewAct, dropAct, freeXfer, takeGate, spawnReloc]
const LEGACY_V4_WEIGHTS = 949;

const V4_SLICES = (() => {
  let off = 0;
  const take = (n) => { const start = off; off += n; return [start, n]; };
  const spawnW1 = take(V4_SPAWN_IN * V4_SPAWN_HID); // 352
  const spawnB1 = take(V4_SPAWN_HID); // 16
  const spawnW2 = take(V4_SPAWN_HID * V4_SPAWN_OUT); // 96
  const spawnB2 = take(V4_SPAWN_OUT); // 6
  const infraW = take(V4_SPAWN_HID * V4_INFRA_OUT); // 80
  const infraB = take(V4_INFRA_OUT); // 5
  const footW1 = take(V4_FOOT_IN * V4_FOOT_HID); // 448
  const footB1 = take(V4_FOOT_HID); // 16
  const footW2 = take(V4_FOOT_HID * V4_FOOT_OUT); // 16
  const footB2 = take(V4_FOOT_OUT); // 1
  const handWork = take(V4_WORK_ACTIONS * V4_WORK_FEATS); // 16
  const handTake = take(V4_TAKE_FEATS); // 6
  const handTransfer = take(V4_TRANSFER_FEATS); // 8
  const fieldExt = take(V4_FIELD_DIMS); // 7
  const fieldContainer = take(V4_FIELD_DIMS); // 7
  const fieldStorage = take(V4_FIELD_DIMS); // 7
  const scalars = take(V4_SCALAR_COUNT); // 6
  const takeMlp = take(V4_MLP_SIZE); // 97
  const giveMlp = take(V4_MLP_SIZE); // 97
  const dropMlp = take(V4_MLP_SIZE); // 97
  const renewLinear = take(V4_RENEW_FEATS); // 6
  const fieldSpawn = take(V4_FIELD_DIMS); // 7
  const extraScalars = take(V4_EXTRA_SCALAR_COUNT); // 7
  return {
    spawnW1, spawnB1, spawnW2, spawnB2, infraW, infraB,
    footW1, footB1, footW2, footB2,
    handWork, handTake, handTransfer,
    fieldExt, fieldContainer, fieldStorage, scalars,
    takeMlp, giveMlp, dropMlp, renewLinear, fieldSpawn, extraScalars,
    total: off, // 1404
  };
})();

const TOTAL_WEIGHTS = V4_SLICES.total;

function v4Sigmoid(x) {
  if (x >= 20) return 1;
  if (x <= -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

function v4Clamp01(x) {
  if (!Number.isFinite(x)) return 0;
  return x <= 0 ? 0 : (x >= 1 ? 1 : x);
}

function v4Gauss(rng) {
  const u1 = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * rng());
}

function v4RandVal(rng, scale) {
  return Math.max(-6, Math.min(6, Number((v4Gauss(rng) * scale).toFixed(5))));
}

function v4SliceCopy(weights, pair) {
  const [start, len] = pair;
  const out = new Array(len);
  for (let i = 0; i < len; i++) {
    const v = weights[start + i];
    out[i] = Number.isFinite(v) ? v : 0;
  }
  return out;
}

function v4DecodeMlp8(weights, pair) {
  const [start] = pair;
  const w1Len = V4_MLP_IN * V4_MLP_HID;
  const w1 = v4SliceCopy(weights, [start, w1Len]);
  const b1 = v4SliceCopy(weights, [start + w1Len, V4_MLP_HID]);
  const w2 = v4SliceCopy(weights, [start + w1Len + V4_MLP_HID, V4_MLP_HID]);
  const b2v = weights[start + w1Len + V4_MLP_HID * 2];
  return {inSize: V4_MLP_IN, hiddenSize: V4_MLP_HID, w1, b1, w2, b2: Number.isFinite(b2v) ? b2v : 0};
}

/**
 * Lossless 949 -> TOTAL_WEIGHTS graft.
 * activateExploration=false guarantees mathematically identical behavior to the 949 parent.
 * activateExploration=true initializes new organs near zero for immediate exploration.
 */
function upgradeLegacyWeightsV4(oldWeights, opts = {}) {
  if (!Array.isArray(oldWeights)) {
    throw new Error(`upgradeLegacyWeightsV4: expected array, got ${typeof oldWeights}`);
  }
  if (oldWeights.length === TOTAL_WEIGHTS) return oldWeights.slice();
  if (oldWeights.length !== LEGACY_V4_WEIGHTS) {
    throw new Error(`upgradeLegacyWeightsV4: expected ${LEGACY_V4_WEIGHTS} or ${TOTAL_WEIGHTS}, got ${oldWeights.length}`);
  }
  const explore = Boolean(opts.activateExploration);
  const rng = opts.rng || null;
  if (explore && typeof rng !== 'function') {
    throw new Error('upgradeLegacyWeightsV4: rng required when activateExploration is true');
  }
  const out = new Array(TOTAL_WEIGHTS).fill(0);
  // Copy spawnW1..infraB identically (0..555)
  for (let i = 0; i < 555; i++) out[i] = Number.isFinite(oldWeights[i]) ? oldWeights[i] : 0;
  // Expand footW1 rows: 19 -> 28
  const fwStart = V4_SLICES.footW1[0];
  for (let j = 0; j < V4_FOOT_HID; j++) {
    const oldRow = 555 + j * V4_LEGACY_FOOT_IN;
    const newRow = fwStart + j * V4_FOOT_IN;
    for (let i = 0; i < V4_LEGACY_FOOT_IN; i++) {
      const v = oldWeights[oldRow + i];
      out[newRow + i] = Number.isFinite(v) ? v : 0;
    }
    if (explore) {
      for (let i = V4_LEGACY_FOOT_IN; i < V4_FOOT_IN; i++) out[newRow + i] = v4RandVal(rng, 0.35);
    }
  }
  // Copy footB1..scalars identically (old 859..949 -> new 1003..1093)
  const tailDst = V4_SLICES.footB1[0];
  for (let i = 0; i < 90; i++) {
    const v = oldWeights[859 + i];
    out[tailDst + i] = Number.isFinite(v) ? v : 0;
  }
  // Initialize new Phase 4 organs
  const exStart = V4_SLICES.extraScalars[0];
  if (explore) {
    for (let i = V4_SLICES.takeMlp[0]; i < TOTAL_WEIGHTS; i++) out[i] = v4RandVal(rng, 0.6);
  } else {
    // Silent safe gates: raw -6 decodes to -30 bias / -9 takeExecGate / <0 spawnRelocateGate
    for (let i = 0; i < V4_EXTRA_SCALAR_COUNT; i++) out[exStart + i] = -6;
  }
  return out;
}

function decodeGenomeV4(rawWeights) {
  let weights = rawWeights;
  if (weights && typeof weights.length === 'number' && weights.length === LEGACY_V4_WEIGHTS) {
    weights = upgradeLegacyWeightsV4(weights, {activateExploration: false});
  }
  if (!weights || typeof weights.length !== 'number' || weights.length !== TOTAL_WEIGHTS) {
    throw new Error(`decodeGenomeV4: expected ${TOTAL_WEIGHTS} (or ${LEGACY_V4_WEIGHTS}) weights, got ${weights ? weights.length : typeof weights}`);
  }
  const s = V4_SLICES;
  const sc = v4SliceCopy(weights, s.scalars);
  const ex = v4SliceCopy(weights, s.extraScalars);
  const handTake = v4SliceCopy(weights, s.handTake);
  const handTransfer = v4SliceCopy(weights, s.handTransfer);
  return {
    spawn: {
      inSize: V4_SPAWN_IN, hiddenSize: V4_SPAWN_HID, outSize: V4_SPAWN_OUT,
      w1: v4SliceCopy(weights, s.spawnW1), b1: v4SliceCopy(weights, s.spawnB1),
      w2: v4SliceCopy(weights, s.spawnW2), b2: v4SliceCopy(weights, s.spawnB2),
    },
    infra: {
      inSize: V4_SPAWN_HID, outSize: V4_INFRA_OUT,
      w: v4SliceCopy(weights, s.infraW), b: v4SliceCopy(weights, s.infraB),
      fields: {
        ext: v4SliceCopy(weights, s.fieldExt),
        container: v4SliceCopy(weights, s.fieldContainer),
        storage: v4SliceCopy(weights, s.fieldStorage),
        spawn: v4SliceCopy(weights, s.fieldSpawn),
      },
    },
    foot: {
      inSize: V4_FOOT_IN, hiddenSize: V4_FOOT_HID, outSize: V4_FOOT_OUT,
      w1: v4SliceCopy(weights, s.footW1), b1: v4SliceCopy(weights, s.footB1),
      w2: v4SliceCopy(weights, s.footW2), b2: v4SliceCopy(weights, s.footB2),
    },
    hand: {
      work: v4SliceCopy(weights, s.handWork),
      take: handTake,
      takeLinear: handTake,
      transfer: handTransfer,
      transferLinear: handTransfer,
      takeMlp: v4DecodeMlp8(weights, s.takeMlp),
      giveMlp: v4DecodeMlp8(weights, s.giveMlp),
      dropMlp: v4DecodeMlp8(weights, s.dropMlp),
      renew: v4SliceCopy(weights, s.renewLinear),
    },
    scalars: {
      patienceTicks: Math.round(20 + 280 * v4Sigmoid(sc[0])),
      footStickiness: 0.15 + 1.85 * v4Sigmoid(sc[1]),
      fatigueRoadWeight: 0.2 + 2.8 * v4Sigmoid(sc[2]),
      claimScale: 0.2 + 1.8 * v4Sigmoid(sc[3]),
      roadHeatThreshold: Math.max(6, Math.round(6 + 18 * v4Sigmoid(sc[4]))),
      tugPriorityBias: sc[5],
      renewFootBias: ex[0] <= -5.5 ? -30 : ex[0],
      feedFootBias: ex[1] <= -5.5 ? -30 : ex[1],
      renewActionBias: ex[2] <= -5.5 ? -30 : ex[2],
      dropActionBias: ex[3] <= -5.5 ? -30 : ex[3],
      freeTransferBias: ex[4] <= -5.5 ? -30 : ex[4],
      takeExecGate: ex[5] <= -5.5 ? -9 : Math.max(-4, Math.min(4, ex[5])),
      spawnRelocateGate: ex[6],
    },
  };
}

function forwardSpawnAndInfra(genome, inputs) {
  const sp = genome.spawn;
  const h = new Array(sp.hiddenSize);
  for (let j = 0; j < sp.hiddenSize; j++) {
    let sum = sp.b1[j];
    const row = j * sp.inSize;
    for (let i = 0; i < sp.inSize; i++) sum += (inputs[i] || 0) * sp.w1[row + i];
    h[j] = Math.tanh(sum);
  }
  const spawnOut = new Array(sp.outSize);
  for (let k = 0; k < sp.outSize; k++) {
    let sum = sp.b2[k];
    const row = k * sp.hiddenSize;
    for (let j = 0; j < sp.hiddenSize; j++) sum += h[j] * sp.w2[row + j];
    spawnOut[k] = sum;
  }
  const inf = genome.infra;
  const infraOut = new Array(inf.outSize);
  for (let k = 0; k < inf.outSize; k++) {
    let sum = inf.b[k];
    const row = k * inf.inSize;
    for (let j = 0; j < inf.inSize; j++) sum += h[j] * inf.w[row + j];
    infraOut[k] = sum;
  }
  return {hidden: h, spawnOut, infraOut};
}

function scoreFootCandidate(genome, inputs) {
  const ft = genome.foot;
  const h = new Array(ft.hiddenSize);
  for (let j = 0; j < ft.hiddenSize; j++) {
    let sum = ft.b1[j];
    const row = j * ft.inSize;
    for (let i = 0; i < ft.inSize; i++) sum += (inputs[i] || 0) * ft.w1[row + i];
    h[j] = Math.tanh(sum);
  }
  let score = ft.b2[0];
  for (let j = 0; j < ft.hiddenSize; j++) score += h[j] * ft.w2[j];
  return score;
}

function dotWeights(w, feats, offset = 0) {
  let sum = 0;
  for (let i = 0; i < feats.length; i++) sum += (w[offset + i] || 0) * (feats[i] || 0);
  return sum;
}

function scoreWorkOption(genome, actionIndex, feats) {
  return dotWeights(genome.hand.work, feats, actionIndex * V4_WORK_FEATS);
}
function scoreTakeOption(genome, feats) { return dotWeights(genome.hand.take, feats, 0); }
function scoreTransferOption(genome, feats) { return dotWeights(genome.hand.transfer, feats, 0); }
function scoreSpatialField(fieldWeights, feats) { return dotWeights(fieldWeights, feats, 0); }

function formatBodyRecipe(body) {
  let w = 0, c = 0, k = 0, m = 0;
  for (let i = 0; i < body.length; i++) {
    const p = (body[i] && body[i].type) || body[i];
    if (p === 'work') w++;
    else if (p === 'carry') c++;
    else if (p === 'claim') k++;
    else if (p === 'move') m++;
  }
  let s = '';
  if (w > 0) s += w + 'W';
  if (c > 0) s += c + 'C';
  if (k > 0) s += k + 'K';
  if (m > 0) s += m + 'M';
  return s || 'EMPTY';
}

function bodyCost(body) {
  let total = 0;
  for (let i = 0; i < body.length; i++) {
    const p = (body[i] && body[i].type) || body[i];
    total += V4_PART_COSTS[p] || 0;
  }
  return total;
}

/**
 * Assemble a continuous 1..50 part body strictly within energyAvail.
 * When hasSelfMobileHelper === false, enforces the single physical survival floor.
 */
function composeContinuousBody(out, energyAvail, energyCap, hasSelfMobileHelper, opts = {}) {
  const workT = typeof WORK !== 'undefined' ? WORK : 'work';
  const carryT = typeof CARRY !== 'undefined' ? CARRY : 'carry';
  const moveT = typeof MOVE !== 'undefined' ? MOVE : 'move';
  const claimT = typeof CLAIM !== 'undefined' ? CLAIM : 'claim';
  const avail = Math.max(0, Math.floor(energyAvail || 0));
  const cap = Math.max(100, Math.floor(energyCap || 300));
  const spawnDrive = out[0] || 0;
  const wWork = Math.max(0, (out[1] || 0) + 0.35);
  const wCarry = Math.max(0, (out[2] || 0) + 0.35);
  const wMove = Math.max(0, (out[3] || 0) + 0.35);
  let wClaim = (opts.canSpawnClaim && cap >= 650) ? Math.max(0, (out[4] || 0) - 0.15) : 0;
  const budgetRatio = 0.15 + 0.85 * v4Sigmoid(out[5] || 0);
  const targetBudget = Math.max(150, Math.round(cap * budgetRatio));
  const waitTicks = opts.waitTicks || 0;
  const patienceTicks = opts.patienceTicks !== undefined ? opts.patienceTicks : 120;
  const counts = {work: 0, carry: 0, move: 0, claim: 0};
  let emergency = false;
  let budget = Math.min(avail, targetBudget);
  const ret = (action, body, spent) => ({
    action, body, recipe: body.length ? formatBodyRecipe(body) : 'EMPTY',
    cost: spent, targetBudget, emergency, spawnDrive,
    weights: {wWork, wCarry, wMove, wClaim},
  });

  if (!hasSelfMobileHelper) {
    emergency = true;
    wClaim = 0;
    budget = avail;
    if (cap < 200) {
      if (avail < 100) return ret('wait', [], 0);
      counts.carry = 1; counts.move = 1;
    } else {
      if (avail < 200) return ret('wait', [], 0);
      counts.work = 1; counts.carry = 1; counts.move = 1;
    }
  } else {
    if (spawnDrive < 0) return ret('idle', [], 0);
    if (avail < targetBudget && waitTicks < patienceTicks) return ret('wait', [], 0);
    budget = Math.min(avail, targetBudget);
    if (wWork + wCarry + wMove + wClaim <= 0) return ret('idle', [], 0);
  }

  const pureCarryNeedMove = !emergency && wWork <= 0 && wClaim <= 0 && wCarry > 0;
  const spawnJammedNeedMove = !emergency && (opts.spawnNearImmobile || 0) >= 2;
  const activeWeights = {
    work: wWork > 0 ? wWork : (emergency && cap >= 200 ? 0.35 : 0),
    carry: wCarry > 0 ? wCarry : (emergency ? 0.35 : 0),
    move: wMove > 0 ? wMove : ((emergency || pureCarryNeedMove || spawnJammedNeedMove) ? 0.35 : 0),
    claim: !emergency && wClaim > 0 ? wClaim : 0,
  };
  const weightSum = activeWeights.work + activeWeights.carry + activeWeights.move + activeWeights.claim;

  if (!emergency && activeWeights.claim > 0 && budget >= 650 && weightSum > 0) {
    const shareEnough = (activeWeights.claim / weightSum) * budget >= V4_PART_COSTS.claim;
    const dominantClaim = activeWeights.claim >= activeWeights.work && activeWeights.claim >= activeWeights.carry;
    if (shareEnough || dominantClaim) { counts.claim = 1; counts.move = 1; }
  }
  if (pureCarryNeedMove && counts.claim === 0) {
    if (budget < 100) return ret('wait', [], 0);
    counts.carry = 1; counts.move = 1;
  } else if (spawnJammedNeedMove && counts.move === 0) {
    if (budget < 50) return ret('wait', [], 0);
    counts.move = 1;
  }

  let spent = counts.work * 100 + counts.carry * 50 + counts.move * 50 + counts.claim * 600;
  let totalParts = counts.work + counts.carry + counts.move + counts.claim;
  while (totalParts < 50 && weightSum > 0) {
    const remaining = budget - spent;
    let bestType = null, bestRatio = Infinity;
    for (const type of ['work', 'carry', 'move', 'claim']) {
      const w = activeWeights[type];
      if (w <= 0 || V4_PART_COSTS[type] > remaining) continue;
      const ratio = (counts[type] + 0.5) / (w / weightSum);
      if (ratio < bestRatio) { bestRatio = ratio; bestType = type; }
    }
    if (!bestType) break;
    counts[bestType]++;
    spent += V4_PART_COSTS[bestType];
    totalParts++;
  }
  if (!emergency && counts.move === 0 && counts.work === 0 && counts.claim === 0) return ret('wait', [], 0);
  const body = [];
  for (let i = 0; i < counts.work; i++) body.push(workT);
  for (let i = 0; i < counts.carry; i++) body.push(carryT);
  for (let i = 0; i < counts.claim; i++) body.push(claimT);
  for (let i = 0; i < counts.move; i++) body.push(moveT);
  return body.length ? ret('spawn', body, spent) : ret('wait', [], 0);
}

export {
  LEGACY_V4_WEIGHTS, TOTAL_WEIGHTS, V4_EXTRA_SCALAR_COUNT, V4_FIELD_DIMS, V4_FIELD_TYPES,
  V4_FOOT_HID, V4_FOOT_IN, V4_INFRA_OUT, V4_LEGACY_FOOT_IN, V4_MLP_HID, V4_MLP_IN,
  V4_MLP_SIZE, V4_PART_COSTS, V4_RENEW_FEATS, V4_SCALAR_COUNT, V4_SLICES, V4_SPAWN_HID,
  V4_SPAWN_IN, V4_SPAWN_OUT, V4_TAKE_FEATS, V4_TRANSFER_FEATS, V4_WORK_ACTIONS, V4_WORK_FEATS,
  bodyCost, composeContinuousBody, decodeGenomeV4, dotWeights, formatBodyRecipe,
  forwardSpawnAndInfra, scoreFootCandidate, scoreSpatialField, scoreTakeOption,
  scoreTransferOption, scoreWorkOption, upgradeLegacyWeightsV4, v4Clamp01, v4Sigmoid,
};
