import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {existsSync, mkdtempSync, readFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve} from 'node:path';
import {describe, it} from 'node:test';
import vm from 'node:vm';
import {
  buildBotBundle,
  computeScore,
  createRng,
  cumulativeProgress,
  NET,
  netWeightCount,
  PROJECT_ROOT,
  randomWeights,
  rankTwoStageCandidates,
  selectGen1Typical,
  V1_NET,
  WEIGHT_COUNT,
} from '../config.mjs';
import {
  extractChampion,
  forwardMlp,
  loadCheckpoint,
  saveCheckpoint,
  seedPopulationFromWarmStart,
  weightCountForNet,
  widenWeights,
} from '../src/checkpoint.js';
import {
  isHighwayRoom,
  resolveCrossRoomIntent,
  shouldAvoidBorderBounce,
} from '../src/planner-v2.js';

const SCRATCH_ROOT = process.env.SCREEPS_EVO_TMP || tmpdir();

describe('scoring functions', () => {
  it('computes cumulativeProgress accurately across RCL thresholds', () => {
    assert.equal(cumulativeProgress(1, 0), 0);
    assert.equal(cumulativeProgress(1, 150), 150);
    assert.equal(cumulativeProgress(2, 0), 200);
    assert.equal(cumulativeProgress(2, 2779), 2979);
    assert.equal(cumulativeProgress(3, 500), 200 + 45000 + 500);
    assert.equal(cumulativeProgress(4, 10), 200 + 45000 + 135000 + 10);
  });

  it('computes computeScore with RCL2/RCL3 speed bonuses and boundary handling', () => {
    const s1 = computeScore({rcl: 2, progress: 1000, rcl2Tick: 500, rcl3Tick: null, maxTicks: 3000});
    assert.equal(s1.cumProgress, 1200);
    assert.equal(s1.rcl2Bonus, 125);
    assert.equal(s1.rcl3Bonus, 0);
    assert.equal(s1.score, 1325);

    const s2 = computeScore({rcl: 3, progress: 500, rcl2Tick: 400, rcl3Tick: 2000, maxTicks: 3000});
    assert.equal(s2.cumProgress, 45700);
    assert.equal(s2.rcl2Bonus, 130);
    assert.equal(s2.rcl3Bonus, 12000);
    assert.equal(s2.score, 57830);
    assert.ok(s2.rcl2Bonus < s2.cumProgress * 0.01, 'RCL2 早达分不得掩盖真实控制器能量进度');

    // Out-of-range milestone ticks yield zero bonus
    const s3 = computeScore({rcl: 2, progress: 100, rcl2Tick: 0, rcl3Tick: 3001, maxTicks: 3000});
    assert.equal(s3.rcl2Bonus, 0);
    assert.equal(s3.rcl3Bonus, 0);
    assert.equal(s3.score, 300);
  });

  it('computes RCL4 (x35) and RCL5 (x100) speed bonuses accurately on 15000-tick runs', () => {
    const res = computeScore({
      rcl: 5,
      progress: 1200,
      rcl2Tick: 500,
      rcl3Tick: 2500,
      rcl4Tick: 7000,
      rcl5Tick: 12000,
      maxTicks: 15000,
    });
    const expectedCum = 200 + 45000 + 135000 + 405000 + 1200;
    const expectedR2 = (15000 - 500) * 0.05;
    const expectedR3 = (15000 - 2500) * 12;
    const expectedR4 = (15000 - 7000) * 35;
    const expectedR5 = (15000 - 12000) * 100;
    assert.equal(res.cumProgress, expectedCum);
    assert.equal(res.rcl2Bonus, expectedR2);
    assert.equal(res.rcl3Bonus, expectedR3);
    assert.equal(res.rcl4Bonus, expectedR4);
    assert.equal(res.rcl5Bonus, expectedR5);
    assert.equal(res.score, expectedCum + expectedR2 + expectedR3 + expectedR4 + expectedR5);

    const outOfRange = computeScore({
      rcl: 4,
      progress: 10,
      rcl4Tick: 15001,
      rcl5Tick: -1,
      maxTicks: 15000,
    });
    assert.equal(outOfRange.rcl4Bonus, 0);
    assert.equal(outOfRange.rcl5Bonus, 0);
  });
});

describe('MLP forward pass determinism and runtime parity', () => {
  it('produces identical argmax actions as src/commander-bot.js __forward', () => {
    const commanderSrc = readFileSync(resolve(PROJECT_ROOT, 'src/commander-bot.js'), 'utf8');
    const champ = extractChampion(loadCheckpoint(resolve(PROJECT_ROOT, 'checkpoints/v1-shortrun-gen21.json')), NET);
    const rng = createRng(42);

    const ctx = {
      module: {exports: {}},
      console,
      Math,
      __NET_SPEC: champ.topology,
      __WEIGHTS: champ.weights,
      __CFG: {maxTicks: 3000, record: false, sampleEvery: 10},
    };
    vm.createContext(ctx);
    vm.runInContext(commanderSrc, ctx);

    for (let trial = 0; trial < 25; trial++) {
      const inputs = Array.from({length: champ.topology.inSize}, () => rng());
      const ref1 = forwardMlp(inputs, champ.weights, champ.topology);
      const ref2 = forwardMlp(inputs, champ.weights, champ.topology);
      const runtimeAction = ctx.__forward(inputs);
      assert.deepEqual(ref1.logits, ref2.logits);
      assert.equal(ref1.action, ref2.action);
      assert.equal(ref1.action, runtimeAction);
    }
  });
});

describe('checkpoint serialization and loading', () => {
  it('round-trips champion archive, evolution output, and population checkpoints', () => {
    const dir = mkdtempSync(resolve(SCRATCH_ROOT, 'ckpt-test-'));
    try {
      const rng = createRng(101);
      const weights = randomWeights(rng, 0.5, WEIGHT_COUNT);

      // 1. Champion archive round-trip
      const champPath = resolve(dir, 'champ.json');
      saveCheckpoint(champPath, {
        version: 1,
        name: 'test-champ',
        topology: NET,
        maxTicks: 3000,
        metrics: {gen: 5, meanScore: 12345},
        weights,
      });
      const loadedChamp = extractChampion(loadCheckpoint(champPath));
      assert.equal(loadedChamp.kind, 'champion');
      assert.equal(loadedChamp.name, 'test-champ');
      assert.deepEqual(loadedChamp.topology, NET);
      assert.deepEqual(loadedChamp.weights, weights);

      // 2. Evolution format round-trip
      const evoPath = resolve(dir, 'evo.json');
      saveCheckpoint(evoPath, {
        meta: {maxTicks: 4000, topology: NET},
        best: {gen: 12, meanScore: 9999, weights},
      });
      const loadedEvo = extractChampion(loadCheckpoint(evoPath));
      assert.equal(loadedEvo.kind, 'evolution');
      assert.equal(loadedEvo.maxTicks, 4000);
      assert.deepEqual(loadedEvo.weights, weights);

      // 3. Population checkpoint round-trip
      const popPath = resolve(dir, 'pop.json');
      const pop = [weights, randomWeights(rng, 0.5, WEIGHT_COUNT)];
      saveCheckpoint(popPath, {
        version: 1,
        kind: 'population-checkpoint',
        generation: 7,
        topology: NET,
        maxTicks: 2500,
        population: pop,
        globalBest: {gen: 6, meanScore: 8888, weights},
      });
      const loadedPop = extractChampion(loadCheckpoint(popPath));
      assert.equal(loadedPop.kind, 'population-checkpoint');
      assert.equal(loadedPop.maxTicks, 2500);
      assert.deepEqual(loadedPop.weights, weights);
    } finally {
      rmSync(dir, {recursive: true, force: true});
    }
  });
});

describe('seedPopulationFromWarmStart', () => {
  it('preserves exact elite at index 0 and creates diverse variants and immigrants', () => {
    const rng = createRng(777);
    const elite = randomWeights(rng, 0.6, WEIGHT_COUNT);
    const pop = seedPopulationFromWarmStart(elite, 12, rng, {rate: 0.3, sigma: 0.08, immigrants: 2});

    assert.equal(pop.length, 12);
    assert.deepEqual(pop[0], elite);
    // Ensure mutating elite copy does not alter pop[0]
    assert.notEqual(pop[0], elite);

    let perturbedDiffs = 0;
    for (let i = 1; i < 10; i++) {
      let maxDiff = 0;
      let changed = 0;
      for (let j = 0; j < elite.length; j++) {
        const d = Math.abs(pop[i][j] - elite[j]);
        if (d > 0) {
          changed++;
          if (d > maxDiff) maxDiff = d;
        }
      }
      assert.ok(changed > 0, `variant ${i} should differ from elite`);
      assert.ok(maxDiff < 1.5, `variant ${i} perturbation should remain small, got ${maxDiff}`);
      perturbedDiffs += changed;
    }
    assert.ok(perturbedDiffs > 0);

    // Immigrants should be substantially different from elite
    for (let i = 10; i < 12; i++) {
      const meanAbsDiff = pop[i].reduce((s, v, j) => s + Math.abs(v - elite[j]), 0) / elite.length;
      assert.ok(meanAbsDiff > 0.2, `immigrant ${i} should explore far from elite, got meanAbsDiff=${meanAbsDiff}`);
    }
  });

  it('handles small population edge cases cleanly', () => {
    const rng = createRng(13);
    const elite = randomWeights(rng, 0.4, 20);
    assert.deepEqual(seedPopulationFromWarmStart(elite, 1, rng), [elite]);
    const two = seedPopulationFromWarmStart(elite, 2, rng);
    assert.equal(two.length, 2);
    assert.deepEqual(two[0], elite);
    assert.notDeepEqual(two[1], elite);

    const noImm = seedPopulationFromWarmStart(elite, 6, rng, {immigrants: 0});
    assert.equal(noImm.length, 6);
    assert.deepEqual(noImm[0], elite);
  });
});

describe('widenWeights lossless expansion invariant', () => {
  it('preserves existing output channel logits bit-for-bit across all expansion directions', () => {
    const rng = createRng(2026);
    const oldNet = {inSize: 13, hiddenSize: 16, outSize: 8};
    const oldWeights = randomWeights(rng, 0.8, weightCountForNet(oldNet));

    const targetNets = [
      {inSize: 13, hiddenSize: 16, outSize: 8},   // identity
      {inSize: 19, hiddenSize: 16, outSize: 8},   // widen input only
      {inSize: 13, hiddenSize: 24, outSize: 8},   // widen hidden only
      {inSize: 13, hiddenSize: 16, outSize: 12},  // widen output only
      {inSize: 21, hiddenSize: 32, outSize: 14},  // widen all three
    ];

    for (const newNet of targetNets) {
      const widened = widenWeights(oldWeights, oldNet, newNet);
      assert.equal(widened.length, weightCountForNet(newNet));

      for (let t = 0; t < 20; t++) {
        const baseInput = Array.from({length: oldNet.inSize}, () => rng() * 2 - 1);
        const extInput = baseInput.concat(
          Array.from({length: newNet.inSize - oldNet.inSize}, () => (rng() * 100 - 50))
        );
        const oldOut = forwardMlp(baseInput, oldWeights, oldNet);
        const newOut = forwardMlp(extInput, widened, newNet);

        for (let k = 0; k < oldNet.outSize; k++) {
          assert.ok(
            Object.is(newOut.logits[k], oldOut.logits[k]),
            `logit[${k}] mismatch for ${newNet.inSize}->${newNet.hiddenSize}->${newNet.outSize}: got ${newOut.logits[k]} vs ${oldOut.logits[k]}`
          );
        }
        // Newly added output channels must be exact 0
        for (let k = oldNet.outSize; k < newNet.outSize; k++) {
          assert.equal(newOut.logits[k], 0);
        }
      }
    }
  });

  it('throws on shrinking topology or mismatched weight length', () => {
    const oldNet = {inSize: 13, hiddenSize: 16, outSize: 8};
    const weights = new Array(weightCountForNet(oldNet)).fill(0.1);
    assert.throws(() => widenWeights(weights, oldNet, {inSize: 12, hiddenSize: 16, outSize: 8}), /Cannot shrink/);
    assert.throws(() => widenWeights(weights, oldNet, {inSize: 13, hiddenSize: 15, outSize: 8}), /Cannot shrink/);
    assert.throws(() => widenWeights(weights, oldNet, {inSize: 13, hiddenSize: 16, outSize: 7}), /Cannot shrink/);
    assert.throws(() => widenWeights(weights.slice(0, -1), oldNet, {inSize: 14, hiddenSize: 16, outSize: 8}), /mismatch/);
  });
});

describe('buildBotBundle and export-bot.mjs', () => {
  it('bundles valid JS with record=false and supports widened topology', () => {
    const rng = createRng(99);
    const wideNet = {inSize: 16, hiddenSize: 20, outSize: 10};
    const wideWeights = randomWeights(rng, 0.3, netWeightCount(wideNet));
    const bundle = buildBotBundle(wideWeights, {maxTicks: 1500, record: false}, wideNet);

    assert.doesNotThrow(() => new vm.Script(bundle, {filename: 'bundle.js'}));
    assert.match(bundle, /"record":false/);
    assert.match(bundle, /"inSize":16/);
    assert.match(bundle, /"maxTicks":1500/);
  });

  it('runs export-bot.mjs CLI and emits syntactically valid dist bundle', () => {
    const dir = mkdtempSync(resolve(SCRATCH_ROOT, 'export-test-'));
    const outFile = resolve(dir, 'main.js');
    try {
      const res = spawnSync(
        process.execPath,
        [resolve(PROJECT_ROOT, 'scripts/export-bot.mjs'), '--input', 'checkpoints/v1-shortrun-gen21.json', '--out', outFile, '--ticks', '300'],
        {cwd: PROJECT_ROOT, encoding: 'utf8'}
      );
      assert.equal(res.status, 0, res.stderr || res.stdout);
      assert.ok(existsSync(outFile));
      const code = readFileSync(outFile, 'utf8');
      assert.doesNotThrow(() => new vm.Script(code, {filename: outFile}));
      assert.match(code, /"record":false/);
      assert.match(code, /"maxTicks":300/);
    } finally {
      rmSync(dir, {recursive: true, force: true});
    }
  });
});

describe('v2 adversarial boundary invariants', () => {
  it('widens v1-shortrun-gen21 (13->16->8) to v2 (22->28->15, 1079 weights) with bit-exact legacy logits', () => {
    assert.deepEqual(V1_NET, {inSize: 13, hiddenSize: 16, outSize: 8});
    assert.deepEqual(NET, {inSize: 22, hiddenSize: 28, outSize: 15});
    assert.equal(WEIGHT_COUNT, 1079);

    const champ = extractChampion(
      loadCheckpoint(resolve(PROJECT_ROOT, 'checkpoints/v1-shortrun-gen21.json')),
      V1_NET
    );
    const widened = widenWeights(champ.weights, champ.topology, NET);
    assert.equal(widened.length, 1079);

    const rng = createRng(20261223);
    for (let t = 0; t < 30; t++) {
      const legacyInput = Array.from({length: 13}, () => rng());
      const zeroTailInput = legacyInput.concat(new Array(9).fill(0));
      const oldOut = forwardMlp(legacyInput, champ.weights, V1_NET);
      const newOut = forwardMlp(zeroTailInput, widened, NET);
      for (let k = 0; k < 8; k++) {
        assert.ok(
          Object.is(newOut.logits[k], oldOut.logits[k]),
          `legacy action ${k} logit drifted: ${newOut.logits[k]} vs ${oldOut.logits[k]}`
        );
      }
      for (let k = 8; k < 15; k++) {
        assert.equal(newOut.logits[k], 0, `new action ${k} logit should start at 0`);
      }
    }
  });

  it('handles unseen remote room entry and x=0/49 y=0/49 borders without null dereference or bounce', () => {
    // 1. In home room, target remote room has no vision / unknown coords yet
    const travel = resolveCrossRoomIntent({roomName: 'E1S1', x: 25, y: 25}, 'E2S1', null);
    assert.equal(travel.mode, 'travel_room');
    assert.equal(travel.roomName, 'E2S1');
    assert.equal(travel.x, 25);
    assert.equal(travel.y, 25);
    assert.ok(travel.range >= 15 && travel.range <= 23);

    // 2. Just crossed into target room standing on all 4 borders -> must step inward, never bounce
    const borders = [
      {pos: {roomName: 'E2S1', x: 0, y: 22}, expectX: 1, expectY: 22},
      {pos: {roomName: 'E2S1', x: 49, y: 18}, expectX: 48, expectY: 18},
      {pos: {roomName: 'E2S1', x: 30, y: 0}, expectX: 30, expectY: 1},
      {pos: {roomName: 'E2S1', x: 14, y: 49}, expectX: 14, expectY: 48},
    ];
    for (const b of borders) {
      assert.equal(shouldAvoidBorderBounce(b.pos, 'E2S1'), true);
      const intent = resolveCrossRoomIntent(b.pos, 'E2S1', null);
      assert.equal(intent.mode, 'enter_inward');
      assert.equal(intent.roomName, 'E2S1');
      assert.equal(intent.x, b.expectX);
      assert.equal(intent.y, b.expectY);
      assert.equal(intent.range, 0);
    }

    // Corner tile (0,0) steps strictly inward to (1,1)
    const corner = resolveCrossRoomIntent({roomName: 'E2S1', x: 0, y: 0}, 'E2S1', {x: 10, y: 12});
    assert.equal(corner.mode, 'enter_inward');
    assert.equal(corner.x, 1);
    assert.equal(corner.y, 1);

    // 3. Inside target room off border with unknown target coord -> hold/explore safely toward center
    const interiorNoTarget = resolveCrossRoomIntent({roomName: 'E2S1', x: 10, y: 25}, 'E2S1', null);
    assert.equal(interiorNoTarget.mode, 'approach_target');
    assert.equal(interiorNoTarget.x, 25);
    assert.equal(interiorNoTarget.y, 25);

    // 4. Inside target room off border with known target coord -> approach target cleanly
    const approach = resolveCrossRoomIntent({roomName: 'E2S1', x: 10, y: 25}, 'E2S1', {x: 35, y: 12}, 1);
    assert.equal(approach.mode, 'approach_target');
    assert.equal(approach.x, 35);
    assert.equal(approach.y, 12);
    assert.equal(approach.range, 1);

    // 5. Already within range of target -> arrived
    const arrived = resolveCrossRoomIntent({roomName: 'E2S1', x: 35, y: 13}, 'E2S1', {x: 35, y: 12}, 1);
    assert.equal(arrived.mode, 'arrived');

    // 6. Highway room filtering prevents activating empty corridor rooms
    assert.equal(isHighwayRoom('W9N10'), true);
    assert.equal(isHighwayRoom('W10N9'), true);
    assert.equal(isHighwayRoom('W8N9'), false);
    assert.equal(isHighwayRoom('W9N8'), false);
  });

  it('enforces Successive Halving sorting isolation and lossless resume RNG/generation state', () => {
    const candidates = [
      {id: 'elim-high', stage: 1, ticksEvaluated: 3000, meanScore: 999999},
      {id: 'prom-low', stage: 2, ticksEvaluated: 15000, meanScore: 100},
      {id: 'elim-low', stage: 1, ticksEvaluated: 3000, meanScore: 10},
      {id: 'prom-high', stage: 2, ticksEvaluated: 15000, meanScore: 50000},
      {id: 'prom-mid', stage: 2, ticksEvaluated: 15000, meanScore: 12000},
    ];
    const ranked = rankTwoStageCandidates(candidates);
    assert.deepEqual(
      ranked.map(c => c.id),
      ['prom-high', 'prom-mid', 'prom-low', 'elim-high', 'elim-low']
    );

    // Verify resume RNG state + generation round-trip produces identical future sequence
    const dir = mkdtempSync(resolve(SCRATCH_ROOT, 'resume-rng-'));
    try {
      const rng1 = createRng(20261222);
      for (let i = 0; i < 37; i++) rng1();
      const savedState = rng1.getState();
      const ckptPath = resolve(dir, 'checkpoint.json');
      saveCheckpoint(ckptPath, {
        version: 1,
        kind: 'population-checkpoint',
        generation: 6,
        topology: NET,
        maxTicks: 15000,
        stage1Ticks: 3000,
        stage1Keep: 8,
        world: '3x3',
        rngState: savedState,
        population: [randomWeights(createRng(1), 0.5, WEIGHT_COUNT)],
        globalBest: null,
      });

      const loaded = loadCheckpoint(ckptPath);
      assert.equal(loaded.generation + 1, 7);
      assert.equal(loaded.rngState, savedState);

      const rng2 = createRng(999999, loaded.rngState);
      assert.equal(rng2.getState(), rng1.getState());
      for (let i = 0; i < 20; i++) {
        assert.equal(rng2(), rng1());
      }
      assert.equal(rng2.getState(), rng1.getState());
    } finally {
      rmSync(dir, {recursive: true, force: true});
    }
  });

  it('selectGen1Typical picks a full-horizon stage-2 candidate and falls back cleanly when no stage-2 exists', () => {
    const candidates = Array.from({length: 24}, (_, i) => {
      const isStage2 = i < 8;
      return {
        idx: i,
        stage: isStage2 ? 2 : 1,
        ticksEvaluated: isStage2 ? 15000 : 3000,
        meanScore: isStage2 ? 100000 - i * 1000 : 15000 - i * 100,
        meanCumProgress: isStage2 ? 50000 - i * 500 : 8000 - i * 50,
        runs: [{seed: 3, score: isStage2 ? 100000 - i * 1000 : 15000 - i * 100}],
        weights: [i],
      };
    });

    // Previous buggy heuristic picked index floor(24 * 0.6) = 14 (stage 1, 3000 ticks)
    const oldBuggyPick = candidates[Math.floor(candidates.length * 0.6)];
    assert.equal(oldBuggyPick.stage, 1);
    assert.equal(oldBuggyPick.ticksEvaluated, 3000);

    // Fixed selector must pick from stage-2 pool: index floor(8 * 0.6) = 4 -> rank 5
    const picked = selectGen1Typical(candidates);
    assert.equal(picked.gen, 1);
    assert.equal(picked.stage, 2);
    assert.equal(picked.ticksEvaluated, 15000);
    assert.equal(picked.rank, 5);
    assert.deepEqual(picked.weights, [4]);
    assert.equal(picked.meanScore, candidates[4].meanScore);

    // Fallback when no stage-2 candidates exist
    const stage1Only = candidates.slice(8);
    const fallback = selectGen1Typical(stage1Only);
    const expectedIdx = Math.floor(stage1Only.length * 0.6); // 9
    assert.equal(fallback.stage, 1);
    assert.equal(fallback.ticksEvaluated, 3000);
    assert.equal(fallback.rank, expectedIdx + 1);
    assert.deepEqual(fallback.weights, stage1Only[expectedIdx].weights);

    assert.equal(selectGen1Typical([]), null);
  });
});
