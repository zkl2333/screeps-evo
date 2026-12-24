/**
 * evo-v4 zero-prior organ unlock, calibrated prior-seed synthesis,
 * gate-wakeup mutation, discrete extraScalar crossover, and boost injection.
 * Pure module (no Node fs dependency), zero runtime policy crutches.
 */
import {
  LEGACY_V4_WEIGHTS, TOTAL_WEIGHTS, V4_FOOT_HID, V4_FOOT_IN,
  V4_MLP_HID, V4_MLP_IN, V4_SLICES, decodeGenomeV4,
  scoreFootCandidate, upgradeLegacyWeightsV4,
} from './genome-v4.js';

const UNLOCK_GROUPS = ['supply', 'renew', 'spawnSite', 'extScale'];
const sGauss = (rng) => Math.sqrt(-2 * Math.log(Math.max(1e-12, rng()))) * Math.cos(2 * Math.PI * rng());
const sClamp = (v, lo = -6, hi = 6) => (Number.isFinite(v) ? Number(Math.max(lo, Math.min(hi, v)).toFixed(5)) : 0);
const sAddNoise = (w, start, len, rng, scale) => { for (let i = 0; i < len; i++) w[start + i] = sClamp(w[start + i] + sGauss(rng) * scale); };
const sMutateLight = (weights, rng, rate, sigma) => weights.map(v => (rng() < rate ? sClamp(v + sGauss(rng) * sigma) : v));

function sEnsure1404(raw) {
  if (!Array.isArray(raw)) throw new Error('seed-v4: expected weights array');
  if (raw.length === TOTAL_WEIGHTS) return raw.slice();
  if (raw.length === LEGACY_V4_WEIGHTS) return upgradeLegacyWeightsV4(raw, {activateExploration: false});
  throw new Error(`seed-v4: expected ${TOTAL_WEIGHTS} or ${LEGACY_V4_WEIGHTS} weights, got ${raw.length}`);
}

function sWriteMlpNeuron(w, mlpStart, j, w1Map, b1Val, w2Val) {
  const row = mlpStart + j * V4_MLP_IN;
  for (let i = 0; i < V4_MLP_IN; i++) w[row + i] = 0;
  for (const [col, val] of Object.entries(w1Map)) w[row + Number(col)] = sClamp(val);
  w[mlpStart + V4_MLP_IN * V4_MLP_HID + j] = sClamp(b1Val);
  w[mlpStart + V4_MLP_IN * V4_MLP_HID + V4_MLP_HID + j] = sClamp(w2Val);
}

function sPickWeakFootNeurons(w, count) {
  const w2Start = V4_SLICES.footW2[0];
  return Array.from({length: V4_FOOT_HID}, (_, j) => ({j, mag: Math.abs(w[w2Start + j] || 0)}))
    .sort((a, b) => (a.mag - b.mag) || (a.j - b.j))
    .slice(0, count).map(o => o.j);
}

function sSetFootNeuron(w, j, colMap, b1Val, w2Val) {
  const row = V4_SLICES.footW1[0] + j * V4_FOOT_IN;
  for (let i = 0; i < V4_FOOT_IN; i++) w[row + i] = 0;
  for (const [col, val] of Object.entries(colMap)) w[row + Number(col)] = sClamp(val);
  w[V4_SLICES.footB1[0] + j] = sClamp(b1Val);
  w[V4_SLICES.footW2[0] + j] = sClamp(w2Val);
}

function sMkFootVec(type, opts = {}) {
  const {work = 1, carry = 2, move = 1, eRatio = 1, dist = 0.1, val = 0.5, claimed = 0, urg = 0.5, ttl = 0.8, cost = 0.5} = opts;
  return [
    work / 10, carry / 16, move / 16, 0, eRatio, 0,
    type === 0 ? 1 : 0, type === 1 ? 1 : 0, type === 2 ? 1 : 0, type === 3 ? 1 : 0,
    type === 4 ? 1 : 0, type === 5 ? 1 : 0, type === 6 ? 1 : 0,
    dist, 0, val, claimed, urg, 0, ttl, cost, type === 7 ? 1 : 0, type === 8 ? 1 : 0,
    0.25, 0.25, 0.08, 0, 0,
  ];
}

function sApplyUnlockGroup(w, rng, name) {
  const ex = V4_SLICES.extraScalars[0], fw = V4_SLICES.footW1[0];
  if (name === 'supply') {
    w[ex + 1] = sClamp(0.2 + sGauss(rng) * 0.35);
    w[ex + 3] = sClamp(-0.1 + sGauss(rng) * 0.3);
    w[ex + 4] = sClamp(sGauss(rng) * 0.35);
    if (w[ex + 5] <= -5.5) w[ex + 5] = sClamp(-1.2 + sGauss(rng) * 0.3);
    for (let j = 0; j < V4_FOOT_HID; j++) {
      for (let c = 22; c < 28; c++) w[fw + j * V4_FOOT_IN + c] = sClamp(w[fw + j * V4_FOOT_IN + c] + sGauss(rng) * 0.18);
    }
    sAddNoise(w, V4_SLICES.takeMlp[0], V4_SLICES.takeMlp[1], rng, 0.18);
    sAddNoise(w, V4_SLICES.giveMlp[0], V4_SLICES.giveMlp[1], rng, 0.18);
    sAddNoise(w, V4_SLICES.dropMlp[0], V4_SLICES.dropMlp[1], rng, 0.18);
  } else if (name === 'renew') {
    w[ex + 0] = sClamp(0.2 + sGauss(rng) * 0.35);
    w[ex + 2] = sClamp(sGauss(rng) * 0.3);
    for (let j = 0; j < V4_FOOT_HID; j++) {
      for (let c = 19; c <= 21; c++) w[fw + j * V4_FOOT_IN + c] = sClamp(w[fw + j * V4_FOOT_IN + c] + sGauss(rng) * 0.22);
    }
    sAddNoise(w, V4_SLICES.renewLinear[0], V4_SLICES.renewLinear[1], rng, 0.22);
  } else if (name === 'spawnSite') {
    w[ex + 6] = sClamp(0.3 + Math.abs(sGauss(rng) * 0.4));
    for (let i = 0; i < 7; i++) w[V4_SLICES.fieldSpawn[0] + i] = sClamp(sGauss(rng) * 0.35);
  } else if (name === 'extScale') {
    for (let j = 0; j < V4_FOOT_HID; j++) {
      w[fw + j * V4_FOOT_IN + 9] = sClamp(w[fw + j * V4_FOOT_IN + 9] + sGauss(rng) * 0.35);
      w[fw + j * V4_FOOT_IN + 16] = sClamp(w[fw + j * V4_FOOT_IN + 16] + sGauss(rng) * 0.3);
    }
    sAddNoise(w, V4_SLICES.handWork[0] + 4, 4, rng, 0.25);
    sAddNoise(w, V4_SLICES.fieldExt[0], 7, rng, 0.35);
    w[V4_SLICES.spawnB2[0] + 5] = sClamp(0.8 + sGauss(rng) * 0.5);
    sAddNoise(w, V4_SLICES.spawnW2[0] + 5 * 16, 16, rng, 0.25);
  }
}

function unlockEliteOrgansV4(baseWeights, rng, group = 'auto') {
  const w = sEnsure1404(baseWeights);
  if (group === 'auto') {
    const first = UNLOCK_GROUPS[Math.floor(rng() * UNLOCK_GROUPS.length)];
    sApplyUnlockGroup(w, rng, first);
    if (rng() < 0.3) {
      const rest = UNLOCK_GROUPS.filter(g => g !== first);
      sApplyUnlockGroup(w, rng, rest[Math.floor(rng() * rest.length)]);
    }
  } else if (UNLOCK_GROUPS.includes(group)) {
    sApplyUnlockGroup(w, rng, group);
  } else {
    throw new Error(`unlockEliteOrgansV4: unknown group "${group}"`);
  }
  return w;
}

/**
 * Ablation-verified minimal infra core:
 * Preserves elite t0/t1/t2/t4 economy & native spawn scaling (no forced nPut/pat60/bud+1
 * which starved RCL progress by 2-3x), while adding throttled site build, spawn/ext transfer
 * priority, build>upgrade handWork, and corridor extension siting.
 */
function sApplyInfraCore(w, nSite, {targetLead, extField, enableClaim}) {
  const cs = decodeGenomeV4(w).scalars.claimScale;
  const vCtrl = sMkFootVec(4, {urg: 0, val: 1, claimed: Math.min(1, (2 / 6) * cs)});
  const vSite0 = sMkFootVec(3, {urg: 0.75, val: 0.2, claimed: 0});
  const vSite2 = sMkFootVec(3, {urg: 0.75, val: 0.2, claimed: Math.min(1, (2 / 3) * cs)});
  sSetFootNeuron(w, nSite, {9: 3.4, 16: -6.0, 17: 1.4}, -2.8, 2.0);
  const w2Start = V4_SLICES.footW2[0], b1Start = V4_SLICES.footB1[0];
  for (let step = 0; step < 8; step++) {
    const g = decodeGenomeV4(w);
    const diff = targetLead - (scoreFootCandidate(g, vSite0) - scoreFootCandidate(g, vCtrl));
    if (Math.abs(diff) >= 0.04) w[w2Start + nSite] = sClamp(w[w2Start + nSite] + diff * 0.55, 0.3, 5.8);
    if (scoreFootCandidate(decodeGenomeV4(w), vSite2) >= scoreFootCandidate(decodeGenomeV4(w), vCtrl) - 0.1) {
      w[b1Start + nSite] = sClamp(w[b1Start + nSite] - 0.28, -4.8, -1.5);
    }
  }
  const ht = V4_SLICES.handTransfer[0];
  w[ht + 0] = sClamp(Math.max(w[ht + 0], 2.8));
  w[ht + 5] = sClamp(Math.max(w[ht + 5], 1.6));
  w[V4_SLICES.infraB[0] + 1] = -0.3;

  const hw = V4_SLICES.handWork[0];
  w[hw + 4] = sClamp(w[hw + 4] + 0.5);
  w[hw + 5] = 0.9;
  w[hw + 6] = 0.45;
  if (extField) for (let i = 0; i < 7; i++) w[V4_SLICES.fieldExt[0] + i] = sClamp(extField[i]);
  w[V4_SLICES.spawnB2[0] + 4] = sClamp(enableClaim ? Math.max(w[V4_SLICES.spawnB2[0] + 4], 0.95) : Math.min(w[V4_SLICES.spawnB2[0] + 4], -1.2));
}

function sApplySupplyOrgan(w, feedNeuron) {
  const ex = V4_SLICES.extraScalars[0];
  w[ex + 3] = -0.25; w[ex + 4] = 0.2; w[ex + 5] = -0.2;
  // Gentle feed attraction strictly below controller & spawn/ext refill
  sSetFootNeuron(w, feedNeuron, {22: 3.0, 23: 2.2, 26: 2.8, 4: 1.4, 16: -4.8}, -3.6, 0.55);
  const gF = decodeGenomeV4(w);
  const sCtrl = scoreFootCandidate(gF, sMkFootVec(4, {work: 0, carry: 1, move: 1, urg: 0, val: 1}));
  const vFeed = sMkFootVec(8, {work: 0, carry: 1, move: 1, urg: 0.5, val: 0.5});
  vFeed[23] = 0.28; vFeed[26] = 0.33;
  w[ex + 1] = sClamp(sCtrl - scoreFootCandidate(gF, vFeed) - 0.8, -1.5, 0.5);
  const dm = V4_SLICES.dropMlp[0], tm = V4_SLICES.takeMlp[0];
  for (let i = 0; i < V4_SLICES.dropMlp[1]; i++) w[dm + i] = 0;
  for (let i = 0; i < V4_SLICES.takeMlp[1]; i++) w[tm + i] = 0;
  // dropMlp: strict site-only drop (dSite<=0.12, dSrc>0.16, hungryWork>0, localPile<0.30, mobile 0W)
  sWriteMlpNeuron(w, dm, 0, {0: -6.0, 1: 1.2, 2: 1.0, 3: -4.5, 4: 6.0, 6: -6.0, 7: 6.0, 8: -6.0, 9: 0.8}, -2.4, 3.2);
  sWriteMlpNeuron(w, dm, 1, {0: -6.0, 4: 6.0, 6: -6.0}, -0.75, 2.8);
  sWriteMlpNeuron(w, dm, 2, {3: -4.5, 7: 6.0, 8: -6.0}, -0.1, 2.8);
  w[dm + V4_MLP_IN * V4_MLP_HID + V4_MLP_HID * 2] = -5.65;
  // takeMlp: block 0W carriers from re-picking drops near hungry WORK away from source
  sWriteMlpNeuron(w, tm, 0, {3: 3.4, 4: -4.0, 6: 6.0, 9: 6.0}, -5.2, -3.2);
  sWriteMlpNeuron(w, tm, 1, {0: 6.0}, -0.45, 4.4);
  sWriteMlpNeuron(w, tm, 2, {6: -6.0, 3: 1.2}, -0.1, 3.8);
  w[tm + V4_MLP_IN * V4_MLP_HID + V4_MLP_HID * 2] = 4.65;
}

function sApplyRenewOrgan(w, renewNeuron) {
  const ex = V4_SLICES.extraScalars[0];
  w[ex + 0] = -0.35; w[ex + 2] = 0.0;
  sSetFootNeuron(w, renewNeuron, {19: -6.0, 20: 5.5, 21: 3.6}, -4.4, 0.9);
  // renewLinear: [1, 1-ttl/1500, bodyCost/cap, isImmobile, availRatio, energyRatio]
  [-8.6, 5.6, 3.6, -1.6, 2.2, -0.4].forEach((v, i) => { w[V4_SLICES.renewLinear[0] + i] = v; });
}

function sApplySpawnSiteOrgan(w) {
  w[V4_SLICES.extraScalars[0] + 6] = 1.0;
  // Positive weights because fieldSpawn feats are already negated (-d1,-d2,-dSum,-dCtrl)
  [1.1, 0.9, 1.4, 1.3, 0.5, 1.2, 1.5].forEach((v, i) => { w[V4_SLICES.fieldSpawn[0] + i] = v; });
}

function synthesizePriorSeedsV4(eliteWeightsList, _rng) {
  const list = Array.isArray(eliteWeightsList) ? eliteWeightsList : [eliteWeightsList];
  if (!list.length || !list[0]) throw new Error('synthesizePriorSeedsV4: at least one elite weight vector is required');
  const e0 = sEnsure1404(list[0]), e1 = list[1] ? sEnsure1404(list[1]) : e0.slice();
  const extA = [1.2, 0.15, -0.9, 0.7, 0.3, 0.2, 0.65];
  const extB = [1.05, 0.25, -0.85, 0.85, 0.45, 0.15, 0.7];
  const specs = [
    {base: e0, supply: false, renew: false, claim: false, site: false, lead: 0.15, ext: extA},
    {base: e1, supply: false, renew: false, claim: false, site: false, lead: -0.20, ext: extB},
    {base: e0, supply: true, renew: false, claim: false, site: false, lead: 0.15, ext: extA},
    {base: e1, supply: true, renew: false, claim: false, site: false, lead: 0.15, ext: extB},
    {base: e0, supply: false, renew: true, claim: false, site: false, lead: 0.15, ext: null},
    {base: e1, supply: false, renew: true, claim: false, site: false, lead: 0.15, ext: null},
    {base: e0, supply: true, renew: true, claim: true, site: false, lead: 0.15, ext: extA},
    {base: e1, supply: true, renew: true, claim: true, site: true, lead: -0.20, ext: extB},
  ];
  return specs.map(sp => {
    const w = sp.base.slice();
    const [nSite, nFeed, nRenew] = sPickWeakFootNeurons(w, 3);
    sApplyInfraCore(w, nSite, {targetLead: sp.lead, extField: sp.ext, enableClaim: sp.claim});
    if (sp.supply) sApplySupplyOrgan(w, nFeed);
    if (sp.renew) sApplyRenewOrgan(w, nRenew);
    if (sp.site) sApplySpawnSiteOrgan(w);
    return w;
  });
}

function crossoverWithDiscreteGatesV4(a, b, rng) {
  const len = Math.min(a.length, b.length), exStart = V4_SLICES.extraScalars[0];
  const child = new Array(len), arithmetic = rng() < 0.45;
  for (let i = 0; i < len; i++) {
    if (i >= exStart || !arithmetic) child[i] = rng() < 0.5 ? a[i] : b[i];
    else { const al = -0.1 + 1.2 * rng(); child[i] = sClamp(al * a[i] + (1 - al) * b[i]); }
  }
  return child;
}

function mutateWithGateWakeupV4(weights, rng, rate, sigma) {
  const out = sEnsure1404(weights), exStart = V4_SLICES.extraScalars[0];
  for (let i = 0; i < out.length; i++) {
    if (i >= exStart && out[i] <= -5.5 && rng() < 0.12) {
      out[i] = i === exStart + 5 ? sClamp(-1.2 + sGauss(rng) * 0.3) : sClamp(-0.1 + sGauss(rng) * 0.35);
      continue;
    }
    if (rng() < rate) out[i] = sClamp(out[i] + sGauss(rng) * sigma);
  }
  return out;
}

function injectBoostPopulationV4(ckptOrPop, eliteCache, elites, rng) {
  const rawPop = Array.isArray(ckptOrPop) ? ckptOrPop : (ckptOrPop && ckptOrPop.population) || [];
  const pop = rawPop.map(sEnsure1404);
  const preservedElites = Math.min(Math.max(0, elites), pop.length);
  const elitePool = pop.slice(0, preservedElites).map(w => w.slice());
  if (!elitePool.length && Array.isArray(eliteCache)) {
    for (const e of eliteCache) if (e && Array.isArray(e.weights)) elitePool.push(sEnsure1404(e.weights));
  }
  if (!elitePool.length) return {population: pop, eliteCache, preservedElites, priorCount: 0, siblingCount: 0, unlockedCount: 0};
  const priors = synthesizePriorSeedsV4(elitePool.slice(0, 2), rng);
  const siblings = priors.map(p => sMutateLight(p, rng, 0.08, 0.18));
  const unlocked = [];
  for (let i = 0; i < Math.min(4, elitePool.length); i++) {
    for (const grp of UNLOCK_GROUPS) unlocked.push(unlockEliteOrgansV4(elitePool[i], rng, grp));
  }
  let cursor = preservedElites;
  const place = (items) => { let n = 0; for (const it of items) { if (cursor >= pop.length) break; pop[cursor++] = it; n++; } return n; };
  const priorCount = place(priors), siblingCount = place(siblings), unlockedCount = place(unlocked);
  return {population: pop, eliteCache, preservedElites, priorCount, siblingCount, unlockedCount};
}

export {
  UNLOCK_GROUPS, crossoverWithDiscreteGatesV4, injectBoostPopulationV4,
  mutateWithGateWakeupV4, synthesizePriorSeedsV4, unlockEliteOrgansV4,
};
