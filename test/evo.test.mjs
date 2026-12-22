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
    assert.equal(s1.rcl2Bonus, 5000);
    assert.equal(s1.rcl3Bonus, 0);
    assert.equal(s1.score, 6200);

    const s2 = computeScore({rcl: 3, progress: 500, rcl2Tick: 400, rcl3Tick: 2000, maxTicks: 3000});
    assert.equal(s2.cumProgress, 45700);
    assert.equal(s2.rcl2Bonus, 5200);
    assert.equal(s2.rcl3Bonus, 10000);
    assert.equal(s2.score, 60900);

    // Out-of-range milestone ticks yield zero bonus
    const s3 = computeScore({rcl: 2, progress: 100, rcl2Tick: 0, rcl3Tick: 3001, maxTicks: 3000});
    assert.equal(s3.rcl2Bonus, 0);
    assert.equal(s3.rcl3Bonus, 0);
    assert.equal(s3.score, 300);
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
