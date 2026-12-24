import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {describe, it} from 'node:test';
import vm from 'node:vm';
import {
  buildBotBundle,
  createRng,
  NET,
  netWeightCount,
  PROJECT_ROOT,
} from '../config.mjs';
import {extractChampion, loadCheckpoint} from '../src/checkpoint.js';
import {
  GENE_COUNT,
  buildBodyFromRecipe,
  decodeGenome,
  ensureBootstrapBody,
  nextMinerRole,
} from '../src/genome.js';
import {
  isSafePlacement,
  placementKey,
  selectRemoteAssignment,
} from '../src/placement.js';

function bodyPartCount(body, type) {
  return body.filter(p => p === type).length;
}

function bodyCostOf(body) {
  const costs = {work: 100, carry: 50, move: 50, claim: 600};
  return body.reduce((sum, p) => sum + costs[p], 0);
}

function makeTerrainContext(bundle, sandboxExtras = {}) {
  const ctx = {
    module: {exports: {}},
    console: {log() {}},
    Memory: {},
    Game: {time: 1, creeps: {}, spawns: {}, rooms: {}, map: {describeExits: () => ({})}},
    __NET_SPEC: NET,
    __WEIGHTS: new Array(netWeightCount(NET) + GENE_COUNT).fill(0),
    __CFG: {maxTicks: 100, record: false, sampleEvery: 50},
    WORK: 'work', CARRY: 'carry', MOVE: 'move', CLAIM: 'claim',
    RESOURCE_ENERGY: 'energy', OK: 0, ERR_NOT_IN_RANGE: -9, ERR_NO_BODYPART: -12, ERR_FULL: -8,
    STRUCTURE_ROAD: 'road', STRUCTURE_CONTAINER: 'container', STRUCTURE_EXTENSION: 'extension',
    STRUCTURE_SPAWN: 'spawn', STRUCTURE_STORAGE: 'storage',
    TERRAIN_MASK_WALL: 1, TERRAIN_MASK_SWAMP: 2,
    ...sandboxExtras,
  };
  vm.createContext(ctx);
  vm.runInContext(bundle, ctx);
  return ctx;
}

describe('v3-step1 逆向反例 1：窄地形贴矿/落点防堵死', () => {
  it('绝不封堵唯一走廊，也绝不把母巢或矿坑可达邻格压到 0 或切断既有可达邻格', () => {
    const width = 15;
    const height = 15;
    const isWall = (x, y) => x === 0 || y === 0 || x === width - 1 || y === height - 1 || (x === 8 && y !== 7);
    const spawn = {x: 5, y: 7};
    const source = {x: 10, y: 7};
    const exitTile = {x: 13, y: 7};
    const occupied = new Set([placementKey(spawn.x, spawn.y), placementKey(source.x, source.y)]);
    const base = {width, height, isWall, spawn, sources: [source], exitTiles: [exitTile], occupied};

    // 唯一走廊咽喉 (8,7) 一旦放扩展，矿坑与出口对主房全部不可达。
    assert.equal(isSafePlacement({...base, candidate: {x: 8, y: 7}}), false);
    // 开阔侧翼格允许放置。
    assert.equal(isSafePlacement({...base, candidate: {x: 4, y: 6}}), true);

    // 母巢只剩唯一相邻可走格 (4,7)（其余 7 格为墙），放置该格必须被拒绝。
    const tightIsWall = (x, y) => {
      if (isWall(x, y)) return true;
      const onRing = Math.max(Math.abs(x - spawn.x), Math.abs(y - spawn.y)) === 1;
      return onRing && !(x === 4 && y === 7);
    };
    const tightOccupied = new Set(occupied);
    tightOccupied.delete(placementKey(4, 7));
    assert.equal(isSafePlacement({
      ...base,
      isWall: tightIsWall,
      occupied: tightOccupied,
      candidate: {x: 4, y: 7},
    }), false);
  });
});

describe('v3-step1 逆向反例 2：极端连续基因身体 100% 物理合法', () => {
  const extremeGenes = [
    new Array(GENE_COUNT).fill(-6),
    new Array(GENE_COUNT).fill(6),
    new Array(GENE_COUNT).fill(0),
  ];
  const rng = createRng(20261224);
  for (let i = 0; i < 200; i++) {
    extremeGenes.push(Array.from({length: GENE_COUNT}, () => -6 + rng() * 12));
  }

  it('全 -6 / 全 +6 / 全 0 / 200 组随机 × 预算 200..1800 全部满足硬护栏', () => {
    const mlp = new Array(netWeightCount(NET)).fill(0);
    const roles = ['harvester', 'remoteHarvester', 'hauler', 'remoteHauler', 'upgrader', 'builder'];
    const budgets = [200, 230, 250, 300, 350, 400, 550, 650, 800, 1000, 1300, 1800];
    let sawZeroCarryMiner = false;
    let sawOneMoveUpgrader = false;

    for (const genes of extremeGenes) {
      const decoded = decodeGenome(mlp.concat(genes), NET);
      assert.equal(decoded.mlpWeights.length, mlp.length);
      assert.equal(decoded.strategyGenes.length, GENE_COUNT);
      assert.ok(decoded.spawnBudgetRatio >= 0.35 && decoded.spawnBudgetRatio <= 1);
      assert.ok(decoded.remoteBudgetRatio >= 0.35 && decoded.remoteBudgetRatio <= 1);
      assert.ok(decoded.maxExtRatio >= 0 && decoded.maxExtRatio <= 1);

      for (const role of roles) {
        const recipe = decoded.recipes[role];
        assert.ok(recipe.spawnBudgetRatio >= 0.35 && recipe.spawnBudgetRatio <= 1);
        for (const budget of budgets) {
          const body = buildBodyFromRecipe(role, budget, recipe);
          assert.ok(Array.isArray(body) && body.length >= 1 && body.length <= 50, `${role} len=${body?.length}`);
          assert.ok(bodyCostOf(body) <= budget, `${role} budget=${budget} cost=${bodyCostOf(body)} body=${body}`);
          assert.ok(bodyPartCount(body, 'move') >= 1, `${role} MOVE>=1: ${body}`);
          if (role === 'hauler' || role === 'remoteHauler') {
            assert.ok(bodyPartCount(body, 'carry') >= 1, `${role} CARRY>=1: ${body}`);
          } else {
            assert.ok(bodyPartCount(body, 'work') >= 1, `${role} WORK>=1: ${body}`);
            if (role !== 'harvester' && role !== 'remoteHarvester') {
              assert.ok(bodyPartCount(body, 'carry') >= 1, `${role} CARRY>=1: ${body}`);
            }
          }
          if ((role === 'harvester' || role === 'remoteHarvester') && bodyPartCount(body, 'carry') === 0) {
            sawZeroCarryMiner = true;
          }
          if (role === 'upgrader' && bodyPartCount(body, 'move') === 1 && bodyPartCount(body, 'work') >= 2) {
            sawOneMoveUpgrader = true;
          }
        }
      }
    }
    assert.equal(sawZeroCarryMiner, true, '极端低 carryBias 应能产生 0-CARRY 采矿体');
    assert.equal(sawOneMoveUpgrader, true, '极端低 moveBias 应能产生 1-MOVE 多 WORK 升级体');

    for (const role of ['hauler', 'remoteHauler']) {
      for (const b of [-1, -0.5, 0, 0.5, 1]) {
        const body = buildBodyFromRecipe(role, 1800, {workBias: 0, carryBias: 0, moveBias: b, spawnBudgetRatio: 1});
        const c = bodyPartCount(body, 'carry');
        const m = bodyPartCount(body, 'move');
        assert.ok(c / m >= 1 - 1e-9 && c / m <= 2 + 1e-9, `hauler C:M=${c}:${m} out of [1,2]`);
      }
    }
  });
});

describe('v3-step1 逆向反例 3：旧权重兼容、单兵无 hauler 不断代、窄矿口单向降级不震荡', () => {
  it('v1/v2 旧 checkpoint 权重无损加载并兼容纯 MLP 与追加基因两种打包长度', () => {
    const bundle = buildBotBundle(
      new Array(netWeightCount(NET)).fill(0.01),
      {maxTicks: 50, record: false},
      NET
    );
    assert.doesNotThrow(() => new vm.Script(bundle));
    const fullWeights = new Array(netWeightCount(NET) + GENE_COUNT).fill(0);
    assert.doesNotThrow(() => new vm.Script(buildBotBundle(fullWeights, {maxTicks: 50, record: false}, NET)));

    for (const file of ['v1-shortrun-gen21.json', 'v2-longrun-gen19.json']) {
      const champ = extractChampion(loadCheckpoint(resolve(PROJECT_ROOT, 'checkpoints', file)));
      const decoded = decodeGenome(champ.weights, champ.topology);
      assert.deepEqual(decoded.mlpWeights, champ.weights.slice(0, netWeightCount(champ.topology)));
      assert.ok(decoded.strategyGenes.every(v => v === 0));
      assert.doesNotThrow(() => new vm.Script(buildBotBundle(champ.weights, {maxTicks: 50, record: false}, champ.topology)));
    }
  });

  it('无 hauler 单采矿兵开局：0-CARRY 配方保底补 CARRY，带 CARRY 兵直接喂满母巢不断代', () => {
    const zeroCarryBody = buildBodyFromRecipe('harvester', 600, {
      workBias: 0.2, carryBias: -1, moveBias: -0.5, spawnBudgetRatio: 1,
    });
    assert.equal(bodyPartCount(zeroCarryBody, 'carry'), 0);
    const bootstrapBody = ensureBootstrapBody(zeroCarryBody, 600, {haulerCount: 0, carrierCount: 0, unfilledCount: 1});
    assert.ok(bodyPartCount(bootstrapBody, 'carry') >= 1);
    assert.ok(bodyCostOf(bootstrapBody) <= 600);

    const bundle = buildBotBundle(new Array(netWeightCount(NET) + GENE_COUNT).fill(0), {maxTicks: 50}, NET);
    const spawn = {
      pos: {x: 20, y: 20},
      store: {energy: 0, getFreeCapacity: () => 300 - spawn.store.energy, getCapacity: () => 300},
    };
    const creep = {
      name: 'h0',
      memory: {role: 'harvester', w: false},
      body: [{type: 'work'}, {type: 'carry'}, {type: 'move'}],
      pos: {x: 20, y: 21, getRangeTo: t => Math.max(Math.abs(t.pos.x - 20), Math.abs(t.pos.y - 21)), findClosestByRange: list => list[0]},
      room: {name: 'E1S1'},
      spawning: false,
      store: {energy: 0, getFreeCapacity: function () { return 50 - this.energy; }, getCapacity: () => 50},
      harvest: function (src) { this.store.energy = Math.min(50, this.store.energy + 10); src.harvested = true; return 0; },
      transfer: function (target, res, amount) {
        const n = Math.min(amount ?? this.store.energy, target.store.getFreeCapacity(), this.store.energy);
        target.store.energy += n;
        this.store.energy -= n;
        return 0;
      },
      pickup: () => -9,
      moveTo: () => 0,
      drop: function () { this.store.energy = 0; return 0; },
      upgradeController: () => -9,
    };
    const src = {pos: {x: 20, y: 22}, energy: 3000};
    const ctxObj = {
      homeRoomName: 'E1S1', spawn, mem: {}, creeps: [creep], sources: [src], activeSources: [src],
      unfilled: [spawn], drops: [], sourceContainers: [], allSourceContainers: [],
      depositTargets: [], withdrawTargets: [], repairContainers: [], repairRoads: [], sites: [],
      ctrl: {pos: {x: 30, y: 30}}, haulerCount: 0, policy: {upgradeDeliveryBias: 0},
    };
    const runtime = makeTerrainContext(bundle);
    runtime.__testCtx = ctxObj;
    for (let tick = 0; tick < 20; tick++) {
      vm.runInContext('runWorkers(__testCtx)', runtime);
    }
    assert.ok(spawn.store.energy > 0, `spawn should receive bootstrap energy, got ${spawn.store.energy}`);
  });

  it('窄矿口仅在新兵多 >=2 WORK 且 range<=2、空位为 0 时单向降级为 upgrader，绝不回切', () => {
    assert.equal(nextMinerRole('harvester', 1, 3, 0, 2), 'upgrader');
    assert.equal(nextMinerRole('harvester', 1, 3, 0, 3), 'harvester');
    assert.equal(nextMinerRole('harvester', 2, 3, 0, 1), 'harvester');
    assert.equal(nextMinerRole('harvester', 1, 3, 1, 1), 'harvester');
    assert.equal(nextMinerRole('upgrader', 1, 3, 0, 1), 'upgrader');
    let role = 'harvester';
    for (let i = 0; i < 50; i++) {
      role = nextMinerRole(role, 1, 5, 0, 1);
      assert.equal(role, 'upgrader');
    }
  });

  it('外矿派兵按 WORK/在途容量/积压缺口与预定剩余时间选择，不再机械盲轮询', () => {
    const stats = [
      {name: 'R1', seen: true, sourcesCount: 2, minersWork: 10, minersCount: 2, haulerCount: 1, haulerCapacity: 200, backlog: 50, reserveRemaining: 5000},
      {name: 'R2', seen: true, sourcesCount: 2, minersWork: 2, minersCount: 1, haulerCount: 0, haulerCapacity: 0, backlog: 600, reserveRemaining: 0},
      {name: 'R3', seen: false, sourcesCount: 0, minersWork: 0, minersCount: 0, haulerCount: 0, haulerCapacity: 0, backlog: 0, reserveRemaining: 0},
    ];
    assert.equal(selectRemoteAssignment('remoteHarvester', stats, 1000), 'R2');
    assert.equal(selectRemoteAssignment('remoteHauler', stats, 1000), 'R2');
    assert.equal(selectRemoteAssignment('reserver', stats, 650), 'R2');
    assert.equal(selectRemoteAssignment('reserver', stats, 649), null);

    const unknown = [
      {name: 'U1', seen: false, sourcesCount: 0, minersWork: 0, minersCount: 1, haulerCount: 0, haulerCapacity: 0, backlog: 0, reserveRemaining: 0},
      {name: 'U2', seen: false, sourcesCount: 0, minersWork: 0, minersCount: 0, haulerCount: 0, haulerCapacity: 0, backlog: 0, reserveRemaining: 0},
    ];
    assert.equal(selectRemoteAssignment('remoteHarvester', unknown, 500), 'U2');
  });
});
