import test from 'node:test';
import assert from 'node:assert/strict';
import {readdirSync, readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createRng, LEGACY_V4_WEIGHTS, randomWeights, TOTAL_WEIGHTS, upgradeLegacyWeightsV4} from '../config.mjs';
import {decodeGenomeV4, scoreFootCandidate, scoreWorkOption, V4_SLICES} from '../src/genome-v4.js';
import {scoreRenewCandidate, v4ScoreDropAction, v4ScoreTakeResidual} from '../src/supply-v4.js';
import {
  crossoverWithDiscreteGatesV4, injectBoostPopulationV4,
  mutateWithGateWakeupV4, synthesizePriorSeedsV4, unlockEliteOrgansV4,
} from '../src/seed-v4.js';

function makeLockedElite(seed, {suppressSite = true, lowBudget = true} = {}) {
  const rng = createRng(seed);
  const w = randomWeights(rng, 0.55, LEGACY_V4_WEIGHTS);
  const upgraded = upgradeLegacyWeightsV4(w, {activateExploration: false});
  if (lowBudget) {
    upgraded[V4_SLICES.spawnB2[0] + 5] = -1.6;
    upgraded[V4_SLICES.spawnB2[0] + 3] = -0.6;
  }
  if (suppressSite) {
    const fw = V4_SLICES.footW1[0];
    const w2 = V4_SLICES.footW2[0];
    for (let j = 0; j < 16; j++) {
      const sign = upgraded[w2 + j] >= 0 ? -1 : 1;
      upgraded[fw + j * 28 + 9] = Math.max(-6, Math.min(6, upgraded[fw + j * 28 + 9] + sign * 1.1));
    }
  }
  upgraded[V4_SLICES.handTake[0] + 2] = -0.7;
  return upgraded;
}

function mkFoot(type, opts = {}) {
  const {work = 1, carry = 2, move = 1, eRatio = 1, dist = 0.1, val = 0.5, claimed = 0, urg = 0.5, ttl = 0.8, cost = 0.5} = opts;
  return [
    work / 10, carry / 16, move / 16, 0, eRatio, 0,
    type === 0 ? 1 : 0, type === 1 ? 1 : 0, type === 2 ? 1 : 0, type === 3 ? 1 : 0,
    type === 4 ? 1 : 0, type === 5 ? 1 : 0, type === 6 ? 1 : 0,
    dist, 0, val, claimed, urg, 0,
    ttl, cost, type === 7 ? 1 : 0, type === 8 ? 1 : 0,
    0.25, 0.25, 0.08, 0, 0,
  ];
}

test('seed-v4 module isolation and line-budget lock', () => {
  const seedPath = resolve(import.meta.dirname, '../src/seed-v4.js');
  const seedSrc = readFileSync(seedPath, 'utf8');
  assert.equal(/node:fs/.test(seedSrc), false, 'seed-v4.js must not import node:fs');
  const seedLines = seedSrc.trimEnd().split('\n').length;
  assert.ok(seedLines < 340, `seed-v4.js expected < 340 lines, got ${seedLines}`);

  for (const dir of ['src', 'scripts']) {
    const abs = resolve(import.meta.dirname, '..', dir);
    for (const f of readdirSync(abs).filter(n => n.endsWith('.js') || n.endsWith('.mjs'))) {
      const lines = readFileSync(resolve(abs, f), 'utf8').trimEnd().split('\n').length;
      assert.ok(lines < 475, `${dir}/${f} exceeded 475-line limit: ${lines}`);
    }
  }
});

test('inverse regression 1: injectBoostPopulationV4 preserves elites and eliteCache byte-for-byte', () => {
  const rng = createRng(99);
  const popSize = 96;
  const elites = 12;
  const pop = Array.from({length: popSize}, (_, i) => makeLockedElite(100 + i));
  const eliteCache = pop.slice(0, elites).map((w, i) => ({
    weights: w.slice(), meanFitness: 165000 - i * 1000, stage: 3, ticksEvaluated: 25000,
  }));
  const beforeElites = JSON.stringify(pop.slice(0, elites));
  const beforeCache = JSON.stringify(eliteCache);
  const beforeTail = JSON.stringify(pop.slice(elites + 32));

  const res = injectBoostPopulationV4({population: pop}, eliteCache, elites, rng);
  assert.equal(res.preservedElites, 12);
  assert.equal(res.priorCount, 8);
  assert.equal(res.siblingCount, 8);
  assert.equal(res.unlockedCount, 16);
  assert.equal(JSON.stringify(res.population.slice(0, elites)), beforeElites, 'Elites MUST remain byte-identical');
  assert.equal(JSON.stringify(res.eliteCache), beforeCache, 'eliteCache MUST remain byte-identical');
  assert.equal(JSON.stringify(res.population.slice(elites + 32)), beforeTail, 'Remaining non-elites MUST stay untouched');
  // Non-elite pure infra siblings must keep unused gates locked at -6
  for (let i = elites + 8; i < elites + 10; i++) {
    const ex = res.population[i].slice(V4_SLICES.extraScalars[0]);
    assert.ok(ex.every(v => v <= -5.5), `Pure infra sibling #${i} unexpectedly unlocked gates: ${ex}`);
  }
});

test('inverse regression 2: supply priors prevent carrier drop-pickup loop while allowing workers and source drops', () => {
  const e0 = makeLockedElite(7);
  const e1 = makeLockedElite(13);
  const seeds = synthesizePriorSeedsV4([e0, e1], createRng(77));
  assert.equal(seeds.length, 8);

  for (const idx of [2, 3]) {
    const g = decodeGenomeV4(seeds[idx]);
    assert.ok(g.scalars.dropActionBias > -20, `seed #${idx + 1} dropActionBias should be unlocked`);
    assert.ok(g.scalars.feedFootBias > -20, `seed #${idx + 1} feedFootBias should be unlocked`);

    // Away from source, near site, hungry WORK nearby, low local pile (ctrl-only must NOT trigger drop)
    assert.ok(v4ScoreDropAction(g, [0, 0.4, 1, 0, 0.36, 0.3, 0.04, 0.33, 0.1, 1]) > 0, 'carrier should drop at hungry site');
    assert.ok(v4ScoreDropAction(g, [0, 0.4, 1, 0, 0.36, 0.3, 0.12, 0.33, 0.1, 1]) > 0, 'carrier should drop near site (dSite<=0.12)');
    assert.ok(v4ScoreDropAction(g, [0, 0.4, 1, 0, 0.36, 0.04, 0.4, 0.33, 0.1, 1]) < 0, 'carrier must NOT spam drop at ctrl-only');
    // Negative drop cases
    assert.ok(v4ScoreDropAction(g, [0, 0.4, 1, 0, 0.04, 0.3, 0.4, 0.33, 0.1, 1]) < 0, 'carrier must NOT drop at source');
    assert.ok(v4ScoreDropAction(g, [0, 0.4, 1, 0, 0.12, 0.3, 0.04, 0.33, 0.1, 1]) < 0, 'carrier must NOT drop near source (dSrc<=0.16)');
    assert.ok(v4ScoreDropAction(g, [0, 0.4, 1, 0, 0.36, 0.3, 0.04, 0, 0.1, 1]) < 0, 'carrier must NOT drop with no hungry WORK');
    assert.ok(v4ScoreDropAction(g, [0.33, 0.2, 1, 0, 0.36, 0.3, 0.04, 0.33, 0.1, 1]) < 0, 'worker must NOT drop energy');
    assert.ok(v4ScoreDropAction(g, [0, 0.4, 1, 0, 0.36, 0.3, 0.04, 0.33, 0.35, 1]) < 0, 'carrier must NOT bloat local pile >= 0.30');

    // Anti self-pickup loop: carrier blocked, >=1W worker allowed, source drops/containers allowed
    const gate = g.scalars.takeExecGate;
    const carrierAtSite = v4ScoreTakeResidual(g, [1, 0, 1, 0, 0, 1], [0, 0.4, 1, 1, 0, 0.4, 0.36, 0.3, 0.04, 0.33]);
    const worker1WAtSite = v4ScoreTakeResidual(g, [1, 0, 1, 0, 0, 1], [1 / 6, 0.2, 1, 1, 0, 0.4, 0.36, 0.3, 0.04, 0.33]);
    const worker2WAtSite = v4ScoreTakeResidual(g, [1, 0, 1, 0, 0, 1], [2 / 6, 0.2, 1, 1, 0, 0.4, 0.36, 0.3, 0.04, 0.33]);
    const carrierAtSrcDrop = v4ScoreTakeResidual(g, [1, 0, 1, 0, 0, 1], [0, 0.4, 1, 1, 0, 0.4, 0.04, 0.3, 0.4, 0.5]);
    const carrierAtSrcCont = v4ScoreTakeResidual(g, [0, 0, 1, 1, 0, 1], [0, 0.4, 1, 0, 1, 1, 0.04, 0.3, 0.4, 0.5]);
    assert.ok(carrierAtSite < gate, `carrier re-pickup ${carrierAtSite} must be < gate ${gate}`);
    assert.ok(worker1WAtSite >= gate, `1W worker pickup ${worker1WAtSite} must be >= gate ${gate}`);
    assert.ok(worker2WAtSite >= gate, `2W worker pickup ${worker2WAtSite} must be >= gate ${gate}`);
    assert.ok(carrierAtSrcDrop >= gate, `carrier source drop pickup ${carrierAtSrcDrop} must be >= gate ${gate}`);
    assert.ok(carrierAtSrcCont >= gate, `carrier source container withdraw ${carrierAtSrcCont} must be >= gate ${gate}`);
  }
});

test('inverse regression 3: renew priors reject full/cheap creeps and crossover never creates (-5.5,-2.0) dead zone', () => {
  const e0 = makeLockedElite(21);
  const e1 = makeLockedElite(22);
  const seeds = synthesizePriorSeedsV4([e0, e1], createRng(33));

  for (const idx of [4, 5]) {
    const g = decodeGenomeV4(seeds[idx]);
    assert.ok(g.scalars.renewFootBias > -20);
    assert.ok(g.scalars.renewActionBias > -20);
    assert.ok(scoreRenewCandidate(g, [1, 0.05, 0.9, 0, 0.8, 0]) <= 0, 'full-TTL big creep must NOT hijack renew');
    assert.ok(scoreRenewCandidate(g, [1, 0.8, 0.2, 0, 0.8, 0]) <= 0, 'low-cost creep must NOT hijack renew');
    assert.ok(scoreRenewCandidate(g, [1, 0.8, 0.85, 0, 0.1, 0]) <= 0, 'low-energy room must NOT renew');
    assert.ok(scoreRenewCandidate(g, [1, 0.8, 0.85, 0, 0.8, 0]) > 0, 'low-TTL expensive creep in rich room MUST renew');
    assert.ok(scoreFootCandidate(g, mkFoot(7, {ttl: 0.2, cost: 0.85})) > scoreFootCandidate(g, mkFoot(7, {ttl: 0.95, cost: 0.85})));
  }

  // Discrete extraScalar crossover regression
  const exStart = V4_SLICES.extraScalars[0];
  const pA = new Array(TOTAL_WEIGHTS).fill(0);
  const pB = new Array(TOTAL_WEIGHTS).fill(0);
  for (let i = 0; i < 7; i++) { pA[exStart + i] = -6; pB[exStart + i] = 0; }
  const rng = createRng(123);
  for (let t = 0; t < 200; t++) {
    const child = crossoverWithDiscreteGatesV4(pA, pB, rng);
    for (let i = 0; i < 7; i++) {
      const v = child[exStart + i];
      assert.equal(v === -6 || v === 0, true, `extraScalar[${i}] produced blended half-dead value: ${v}`);
      assert.equal(v > -5.5 && v < -2.0, false);
    }
  }
});

test('site throttling, build priority, transfer priority, organ unlock isolation, and gate wakeup', () => {
  const e0 = makeLockedElite(31);
  const e1 = makeLockedElite(37);
  const seeds = synthesizePriorSeedsV4([e0, e1], createRng(55));
  for (let i = 0; i < seeds.length; i++) {
    const g = decodeGenomeV4(seeds[i]);
    const cs = g.scalars.claimScale;
    const s0 = scoreFootCandidate(g, mkFoot(3, {urg: 0.75, val: 0.2, claimed: 0}));
    const s2 = scoreFootCandidate(g, mkFoot(3, {urg: 0.75, val: 0.2, claimed: (2 / 3) * cs}));
    const ctrl = scoreFootCandidate(g, mkFoot(4, {urg: 0, val: 1, claimed: (2 / 6) * cs}));
    assert.ok(s0 > s2 + 0.5, `seed #${i + 1}: unclaimed site (${s0}) must strongly beat 2-claimed (${s2})`);
    assert.ok(s2 < ctrl, `seed #${i + 1}: 2-claimed site (${s2}) must fall below controller (${ctrl})`);
    if (i === 0 || i === 2 || i === 3 || i === 4 || i === 5 || i === 6) {
      assert.ok(s0 > ctrl, `seed #${i + 1}: unclaimed site (${s0}) must beat controller (${ctrl})`);
    } else {
      assert.ok(s0 > ctrl - 0.35, `seed #${i + 1}: unclaimed site (${s0}) must stay competitive vs controller (${ctrl})`);
    }
    assert.ok(scoreWorkOption(g, 1, [1, 1, 0.2, 0]) > scoreWorkOption(g, 3, [1, 1, 0, 0]), `seed #${i + 1}: build must beat upgrade at full energy`);
    assert.ok(g.hand.transfer[0] >= 2.8 && g.hand.transfer[5] >= 1.6, `seed #${i + 1}: spawn/ext transfer priority must be positive`);
    assert.ok(decodeGenomeV4(seeds[i]).scalars.patienceTicks > 0);
  }
  assert.equal(decodeGenomeV4(seeds[7]).scalars.spawnRelocateGate > 0, true, 'seed #8 must enable spawn relocation');

  // Group isolation in unlockEliteOrgansV4
  const exStart = V4_SLICES.extraScalars[0];
  const base = makeLockedElite(41);
  const uSup = unlockEliteOrgansV4(base, createRng(1), 'supply');
  assert.ok(uSup[exStart + 1] > -5.5 && uSup[exStart + 3] > -5.5 && uSup[exStart + 5] > -5.5);
  assert.equal(uSup[exStart + 0], -6);
  assert.equal(uSup[exStart + 2], -6);
  assert.equal(uSup[exStart + 6], -6);

  const uRen = unlockEliteOrgansV4(base, createRng(2), 'renew');
  assert.ok(uRen[exStart + 0] > -5.5 && uRen[exStart + 2] > -5.5);
  assert.equal(uRen[exStart + 1], -6);
  assert.equal(uRen[exStart + 5], -6);

  const uSite = unlockEliteOrgansV4(base, createRng(3), 'spawnSite');
  assert.ok(uSite[exStart + 6] >= 0.3);
  assert.equal(uSite[exStart + 0], -6);

  // Gate wakeup mutation over locked vector
  let woke = 0, wokeGate = 0;
  const rngW = createRng(555);
  for (let t = 0; t < 200; t++) {
    const m = mutateWithGateWakeupV4(base, rngW, 0.0, 0.0);
    if (m[exStart + 0] > -5.5) woke++;
    if (m[exStart + 5] > -5.5) wokeGate++;
  }
  assert.ok(woke >= 10 && woke <= 50, `expected ~24/200 wakeups on ex[0], got ${woke}`);
  assert.ok(wokeGate >= 10 && wokeGate <= 50, `expected ~24/200 wakeups on ex[5], got ${wokeGate}`);
});
