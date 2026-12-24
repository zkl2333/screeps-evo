import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {describe, it} from 'node:test';
import vm from 'node:vm';
import {
  buildBotBundle,
  computeScore,
  computeStage1Score,
  createRng,
  crossoverGenome,
  crossoverUniform,
  GENE_COUNT,
  mutateGenome,
  NET,
  netWeightCount,
  PROJECT_ROOT,
  WEIGHT_COUNT,
} from '../config.mjs';
import {validateWeights, widenWeights} from '../src/checkpoint.js';
import {buildBodyFromRecipe, decodeGenome, geneBodyCost} from '../src/genome.js';
import {selectRemoteAssignment} from '../src/placement.js';
import {
  computeReachableCap,
  getInfraLegalActions,
  getSpawnChannelInfo,
  mixDecisionSeed,
  sampleLegalAction,
  selectLockedSpawnAction,
} from '../src/action-mask.js';

const MLP_COUNT = netWeightCount(NET);
const DEPS = {buildBodyFromRecipe, selectRemoteAssignment, bodyCost: geneBodyCost};

function baseInfraInfo(overrides = {}) {
  return {
    rcl: 1,
    maxExtCap: 10,
    extCount: 0,
    extSiteCount: 0,
    sitesCount: 0,
    maxSites: 20,
    gameTime: 100,
    nextExtTry: 0,
    homeContainerEnabled: true,
    hasSourceWithoutContainer: true,
    trunkRoadEnabled: true,
    hasRoadRemaining: true,
    upgradeTargetAvailable: true,
    remotesCount: 0,
    maxRemotes: 8,
    nextRemoteTry: 0,
    hasRemoteCandidate: true,
    ...overrides,
  };
}

function baseSpawnInfo(overrides = {}) {
  const policy = decodeGenome(new Array(MLP_COUNT).fill(0), NET);
  policy.recipes = JSON.parse(JSON.stringify(policy.recipes));
  return {
    energyAvail: 300,
    energyCap: 550,
    localWorkers: 2,
    creepsCount: 3,
    sitesCount: 0,
    repairTargetsCount: 0,
    remotesCount: 0,
    rStats: [],
    policy,
    ...overrides,
  };
}

function logitsWith(entries) {
  const logits = new Array(15).fill(-20);
  for (const [k, v] of Object.entries(entries)) logits[Number(k)] = v;
  return logits;
}

describe('v3-step2 计分与连续基因单一真源', () => {
  it('Stage 1 与 Stage 2 共用纯客观 computeScore，无 remoteBonus 过程分', () => {
    const run = {rcl: 2, progress: 1000, rcl2Tick: 400, score: 4321, remoteEnergyDelivered: 99999};
    assert.equal(computeStage1Score(run), 4321);
    assert.ok(Number.isFinite(computeScore(run).score));
  });

  it('computeScore 对齐 0.05 / 12 / 35 / 100 里程碑阶梯', () => {
    const s = computeScore({rcl: 5, progress: 100, rcl2Tick: 500, rcl3Tick: 2000, rcl4Tick: 4000, rcl5Tick: 8000, maxTicks: 10000});
    assert.equal(s.rcl2Bonus, 9500 * 0.05);
    assert.equal(s.rcl3Bonus, 8000 * 12);
    assert.equal(s.rcl4Bonus, 6000 * 35);
    assert.equal(s.rcl5Bonus, 2000 * 100);
    assert.equal(s.score, s.cumProgress + s.rcl2Bonus + s.rcl3Bonus + s.rcl4Bonus + s.rcl5Bonus);
  });

  it('29 个策略基因兼容 1079/1101/1104/1106/1108，maxExtCap 与温度/耐心/保母巢比例映射正确', () => {
    assert.equal(GENE_COUNT, 29);
    const neutral = decodeGenome(new Array(MLP_COUNT).fill(0), NET);
    assert.equal(neutral.strategyGenes.length, 29);
    assert.equal(neutral.minerZeroMove, false);
    assert.equal(neutral.upgraderZeroMove, false);
    assert.equal(neutral.maxExtCap, 10);
    assert.ok(Math.abs(neutral.maxExtRatio - neutral.maxExtCap / 30) < 1e-12);
    assert.ok(Math.abs(neutral.actionTemp - (0.05 + 2.45 * 0.25)) < 1e-12);
    assert.equal(neutral.spawnPatience, Math.round(15 + 135 * 0.5));
    assert.equal(neutral.spawnReserveRatio, 0.5);

    const low = new Array(MLP_COUNT + 29).fill(0);
    low[MLP_COUNT + 18] = -5;
    assert.equal(decodeGenome(low, NET).maxExtCap, 0);
    low[MLP_COUNT + 18] = 8;
    assert.equal(decodeGenome(low, NET).maxExtCap, 30);
    low[MLP_COUNT + 22] = -10;
    low[MLP_COUNT + 23] = 10;
    low[MLP_COUNT + 24] = -10;
    const tails = decodeGenome(low, NET);
    assert.ok(tails.actionTemp < 0.051);
    assert.equal(tails.spawnPatience, 150);
    assert.ok(tails.spawnReserveRatio < 0.001);

    for (const len of [1079, 1101, 1104, 1106, 1108]) assert.equal(decodeGenome(new Array(len).fill(0), NET).strategyGenes.length, 29);
    const step1 = new Array(MLP_COUNT + 22).fill(0).map((_, i) => (i >= MLP_COUNT ? 1 : 0));
    const fromStep1 = decodeGenome(step1, NET);
    assert.deepEqual(fromStep1.strategyGenes.slice(22), [0, 0, 0, 0, 0, 0, 0]);
  });
});

describe('v3-step2 反例 1：防死按钮锁死与空房断代', () => {
  it('死按钮 action 7 / 14 推到 +100 时物理过滤不选它们，空房 0 工兵 reachableCap 退回 300', () => {
    const infra = getInfraLegalActions(baseInfraInfo({rcl: 1, maxExtCap: 10, hasRemoteCandidate: false}));
    assert.deepEqual(infra, [0, 8, 9, 10]);
    const pickedInfra = sampleLegalAction(logitsWith({7: 100}), infra, 0.05, 123);
    assert.equal(pickedInfra, 0);

    const noWorkers = getSpawnChannelInfo(baseSpawnInfo({energyAvail: 300, energyCap: 550, localWorkers: 0, creepsCount: 1}), DEPS);
    assert.equal(noWorkers.reachableCap, 300);
    assert.ok(noWorkers.legalActions.includes(1) && noWorkers.legalActions.includes(3));

    const deadSpawn = getSpawnChannelInfo(baseSpawnInfo({energyAvail: 200, energyCap: 550, localWorkers: 0, creepsCount: 0, remotesCount: 0}), DEPS);
    assert.ok(!deadSpawn.legalActions.includes(0), '空房已有 200 能量时待命属于物理空转');
    assert.ok(!deadSpawn.legalActions.includes(2), '空房首兵不能孵 0-WORK 搬运兵');
    assert.ok(!deadSpawn.legalActions.includes(14), '无外矿且容量不足时 action 14 非法');
    const logits = logitsWith({7: 100, 14: 100, 2: 90, 1: 10});
    const mem = {};
    const chosen = selectLockedSpawnAction({
      logits, options: deadSpawn.options, mem, gameTime: 10, patienceTicks: 80, tau: 0.05, seed: 99,
    });
    assert.ok(deadSpawn.legalActions.includes(chosen.action));
    assert.notEqual(chosen.action, 2);
    assert.notEqual(chosen.action, 14);
    assert.ok(chosen.option.body && chosen.option.cost >= 150);
  });

  it('action 2/4 使用 reachableCap 身体预算，大扩展容量不再只孵 100/200 小体', () => {
    const policy = decodeGenome(new Array(MLP_COUNT).fill(0), NET);
    policy.recipes.hauler.spawnBudgetRatio = 1;
    policy.recipes.builder.spawnBudgetRatio = 1;
    const info = baseSpawnInfo({energyAvail: 100, energyCap: 800, localWorkers: 4, sitesCount: 2, policy});
    const ch = getSpawnChannelInfo(info, DEPS);
    const h2 = ch.options.find(o => o.action === 2);
    const b4 = ch.options.find(o => o.action === 4);
    assert.ok(h2 && h2.cost > 100, `hauler cost=${h2?.cost}`);
    assert.ok(b4 && b4.cost > 200, `builder cost=${b4?.cost}`);
    const reserverInfo = baseSpawnInfo({energyAvail: 100, energyCap: 650, localWorkers: 4, remotesCount: 1, rStats: [{name: 'R1', seen: true, hasController: true, reserveRemaining: 0}]});
    const rch = getSpawnChannelInfo(reserverInfo, DEPS);
    const r14 = rch.options.find(o => o.action === 14);
    assert.ok(r14 && r14.cost >= 650, 'reachableCap>=650 即有资格锁 650 预定兵，即使现钱只有 100');
  });

  it('真实打包运行时：action 7 logit=+100 也不会卡住空房首兵孵化', () => {
    const weights = new Array(MLP_COUNT + 25).fill(0);
    const b2Off = NET.inSize * NET.hiddenSize + NET.hiddenSize + NET.hiddenSize * NET.outSize;
    weights[b2Off + 7] = 100;
    weights[b2Off + 1] = 50;
    weights[MLP_COUNT + 22] = -8;
    const bundle = buildBotBundle(weights, {maxTicks: 10, record: false}, NET);
    const spawn = {
      spawning: false,
      pos: {x: 25, y: 25},
      store: {energy: 300, getFreeCapacity: () => 0, getCapacity: () => 300},
      spawnCreep(body, name, opts) {
        this.lastSpawn = {body, name, opts, cost: geneBodyCost(body)};
        this.spawning = true;
        return 0;
      },
    };
    const room = {
      name: 'E1S1', controller: {level: 1, progress: 0, progressTotal: 200}, energyAvailable: 300, energyCapacityAvailable: 300,
      find(type) {
        if (type === 101) return [{pos: {x: 10, y: 10}, energy: 3000}];
        return [];
      },
      getTerrain: () => ({get: () => 0}),
    };
    spawn.room = room;
    const sandbox = {
      module: {exports: {}}, console: {log() {}}, Memory: {}, Math, Set, Array, Object, JSON, Number, Boolean, Infinity,
      Game: {time: 1, creeps: {}, spawns: {s1: spawn}, rooms: {E1S1: room}, map: {describeExits: () => ({1: 'E2S1'})}},
      __NET_SPEC: NET, __WEIGHTS: weights, __CFG: {maxTicks: 10, record: false, sampleEvery: 50},
      WORK: 'work', CARRY: 'carry', MOVE: 'move', CLAIM: 'claim', RESOURCE_ENERGY: 'energy',
      OK: 0, ERR_NOT_IN_RANGE: -9, ERR_NO_BODYPART: -12, ERR_FULL: -8,
      FIND_SOURCES: 101, FIND_STRUCTURES: 103, FIND_MY_CONSTRUCTION_SITES: 104, FIND_DROPPED_RESOURCES: 106, FIND_EXIT: 102,
      STRUCTURE_ROAD: 'road', STRUCTURE_CONTAINER: 'container', STRUCTURE_EXTENSION: 'extension',
      STRUCTURE_SPAWN: 'spawn', STRUCTURE_STORAGE: 'storage', CONTROLLER_STRUCTURES: {extension: {1: 0, 2: 5}},
      PathFinder: {search: () => ({path: []}), CostMatrix: function () { this.set = () => {}; }},
      TERRAIN_MASK_WALL: 1, TERRAIN_MASK_SWAMP: 2,
    };
    vm.createContext(sandbox);
    vm.runInContext(bundle, sandbox);
    sandbox.module.exports.loop();
    assert.ok(spawn.lastSpawn, 'RCL1 死按钮 7 不得阻止通道 B 孵兵');
    assert.equal(spawn.lastSpawn.opts.memory.role, 'harvester');
  });
});

describe('v3-step2 反例 2：蓄力锁防便宜兵截胡与超时自动解锁', () => {
  it('锁定高造价目标后 patience 内不被 100 能量 hauler 截胡，超时立即重选', () => {
    const policy = decodeGenome(new Array(MLP_COUNT).fill(0), NET);
    policy.recipes.harvester.spawnBudgetRatio = 1;
    policy.recipes.harvester.workBias = 0.5;
    const info = baseSpawnInfo({energyAvail: 100, energyCap: 800, localWorkers: 5, creepsCount: 4, policy});
    const ch = getSpawnChannelInfo(info, DEPS);
    const expensive = ch.options.find(o => o.action === 5);
    assert.ok(expensive && expensive.cost > 100);
    const mem = {};
    const first = selectLockedSpawnAction({
      logits: logitsWith({5: 50, 2: 10}), options: ch.options, mem, gameTime: 100, patienceTicks: 80, tau: 0.05, seed: 1,
    });
    assert.equal(first.action, 5);
    assert.equal(mem.pendingSpawnUntil, 180);

    for (let t = 101; t < 180; t++) {
      const held = selectLockedSpawnAction({
        logits: logitsWith({5: -100, 2: 1000}), options: ch.options, mem, gameTime: t, patienceTicks: 80, tau: 0.05, seed: t * 31,
      });
      assert.equal(held.action, 5, `tick ${t} 不得被截胡`);
      assert.equal(held.locked, true);
    }
    const after = selectLockedSpawnAction({
      logits: logitsWith({5: -100, 2: 1000}), options: ch.options, mem, gameTime: 180, patienceTicks: 80, tau: 0.05, seed: 180,
    });
    assert.equal(after.action, 2, '超过 patienceTicks 后必须解锁重选');
    assert.equal(after.locked, false);
  });
});

describe('v3-step2 反例 3：确定性复现、向后兼容与结构感知算子', () => {
  it('同一权重 + 同一状态序列跨 100 次重复与双 VM 运行时 100% 比特级一致', () => {
    const weights = Array.from({length: MLP_COUNT + 25}, (_, i) => Math.sin(i * 0.37) * 1.5);
    const runSeq = () => {
      const mem = {};
      const out = [];
      for (let t = 1; t <= 100; t++) {
        const seed = mixDecisionSeed(t, 200 + (t % 7) * 50, t % 5, 2);
        out.push(sampleLegalAction(weights.slice(0, 15), [0, 1, 3, 5], 0.66, seed, t));
        const ch = getSpawnChannelInfo(baseSpawnInfo({energyAvail: 200 + (t % 4) * 50}), DEPS);
        out.push(selectLockedSpawnAction({logits: weights.slice(0, 15), options: ch.options, mem, gameTime: t, patienceTicks: 40, tau: 0.5, seed}).action);
      }
      return JSON.stringify(out);
    };
    const ref = runSeq();
    for (let i = 0; i < 100; i++) assert.equal(runSeq(), ref);

    const bundle = buildBotBundle(new Array(MLP_COUNT + 25).fill(0.02), {maxTicks: 20}, NET);
    const globals = {__NET_SPEC: NET, __WEIGHTS: new Array(MLP_COUNT).fill(0)};
    const ctx = {module: {exports: {}}, console: {log() {}}, Math, ...globals};
    vm.createContext(ctx);
    vm.runInContext(commanderOnly(), ctx);
    const ctx2 = {module: {exports: {}}, console: {log() {}}, Math, ...globals};
    vm.createContext(ctx2);
    vm.runInContext(commanderOnly(), ctx2);
    for (let i = 0; i < 30; i++) {
      const inp = Array.from({length: 22}, (_, j) => Math.sin(i * 3 + j));
      assert.deepEqual(Array.from(ctx.__forwardLogits(inp)), Array.from(ctx2.__forwardLogits(inp)));
      assert.equal(ctx.__forward(inp), ctx2.__forward(inp));
    }
    assert.ok(bundle.includes('function sampleLegalAction'));
  });

  it('validateWeights / widenWeights 接受 expected、expected+22、expected+25、expected+27、expected+GENE_COUNT', () => {
    assert.ok(validateWeights(new Array(MLP_COUNT).fill(0), NET));
    assert.ok(validateWeights(new Array(MLP_COUNT + 22).fill(0), NET));
    assert.ok(validateWeights(new Array(MLP_COUNT + 25).fill(0), NET));
    assert.ok(validateWeights(new Array(MLP_COUNT + 27).fill(0), NET));
    assert.ok(validateWeights(new Array(MLP_COUNT + 29).fill(0), NET));
    assert.throws(() => validateWeights(new Array(MLP_COUNT + 23).fill(0), NET), /mismatch/);

    const oldNet = {inSize: 13, hiddenSize: 16, outSize: 8};
    const oldMlp = netWeightCount(oldNet);
    const oldW = Array.from({length: oldMlp + 22}, (_, i) => (i < oldMlp ? 0.01 : i - oldMlp - 10));
    const widened = widenWeights(oldW, oldNet, NET);
    assert.equal(widened.length, MLP_COUNT + 29);
    assert.deepEqual(widened.slice(MLP_COUNT, MLP_COUNT + 22), oldW.slice(oldMlp));
    assert.deepEqual(widened.slice(MLP_COUNT + 22), [0, 0, 0, 0, 0, 0, 0]);
    assert.equal(widenWeights(new Array(oldMlp).fill(0.1), oldNet, NET).length, MLP_COUNT);
  });

  it('crossoverGenome 按隐藏神经元整块继承不越界，尾部混合交叉保持 [-6,6]，mutateGenome 强化尾部变异', () => {
    assert.equal(typeof crossoverUniform, 'function');
    const a = Array.from({length: MLP_COUNT + 25}, (_, i) => (i < MLP_COUNT ? -2 - (i % 7) * 0.01 : -3));
    const b = Array.from({length: MLP_COUNT + 25}, (_, i) => (i < MLP_COUNT ? 2 + (i % 7) * 0.01 : 3));
    const rng = createRng(20261224);
    for (let trial = 0; trial < 20; trial++) {
      const child = crossoverGenome(a, b, rng, NET);
      assert.equal(child.length, MLP_COUNT + 25);
      for (let j = 0; j < NET.hiddenSize; j++) {
        const rowStart = j * NET.inSize;
        const fromA = child[rowStart] < 0;
        for (let i = 0; i < NET.inSize; i++) assert.equal(child[rowStart + i], fromA ? a[rowStart + i] : b[rowStart + i]);
        const b1Off = NET.inSize * NET.hiddenSize;
        assert.equal(child[b1Off + j], fromA ? a[b1Off + j] : b[b1Off + j]);
        const w2Off = b1Off + NET.hiddenSize;
        for (let k = 0; k < NET.outSize; k++) {
          const idx = w2Off + k * NET.hiddenSize + j;
          assert.equal(child[idx], fromA ? a[idx] : b[idx]);
        }
      }
      for (let i = 0; i < child.length; i++) assert.ok(child[i] >= -6 && child[i] <= 6);
      for (let i = MLP_COUNT; i < child.length; i++) assert.ok(child[i] >= -3.9 - 1e-9 && child[i] <= 3.9 + 1e-9);
    }

    const base = new Array(MLP_COUNT + 25).fill(0);
    let mlpChanged = 0;
    let geneChanged = 0;
    const mr = createRng(77);
    for (let t = 0; t < 200; t++) {
      const m = mutateGenome(base, mr, 0.05, 0.2, NET);
      for (let i = 0; i < MLP_COUNT; i++) if (m[i] !== 0) mlpChanged++;
      for (let i = MLP_COUNT; i < MLP_COUNT + 25; i++) if (m[i] !== 0) geneChanged++;
      assert.ok(m.every(v => v >= -6 && v <= 6));
    }
    assert.ok(geneChanged / (200 * 25) > mlpChanged / (200 * MLP_COUNT) * 1.8, `geneRate vs mlpRate: ${geneChanged} vs ${mlpChanged}`);
  });
});

function commanderOnly() {
  const src = readFileSync(resolve(PROJECT_ROOT, 'src/commander-bot.js'), 'utf8');
  return src;
}
