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
import {extractChampion, loadCheckpoint, widenWeights} from '../src/checkpoint.js';
import {
  GENE_COUNT,
  buildBodyFromRecipe,
  decodeGenome,
  ensureBootstrapBody,
  nextMinerRole,
} from '../src/genome.js';
import {
  findScoredExtensionPos,
  isContainerSpotSafe,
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

describe('R1 复审缺陷回归（先败后通）', () => {
  function withNodeGlobals(overrides, fn) {
    const saved = {};
    for (const k of Object.keys(overrides)) {
      saved[k] = globalThis[k];
      globalThis[k] = overrides[k];
    }
    try {
      return fn();
    } finally {
      for (const k of Object.keys(saved)) {
        if (saved[k] === undefined) delete globalThis[k];
        else globalThis[k] = saved[k];
      }
    }
  }

  it('[P1] activeRemoteNames 非空时 findScoredExtensionPos 无 TDZ 并返回合法落点', () => {
    const exitTiles = [{x: 25, y: 0}, {x: 26, y: 0}];
    const room = {
      name: 'W9N9',
      getTerrain: () => ({get: () => 0}),
      findExitTo: name => (name === 'E8N9' ? 1 : -1),
      find: type => {
        if (type === 102) return exitTiles;
        if (type === 1) return exitTiles;
        return [];
      },
    };
    const spawn = {pos: {x: 25, y: 25}};
    withNodeGlobals({FIND_EXIT: 102, TERRAIN_MASK_WALL: 1}, () => {
      const pos = findScoredExtensionPos(room, spawn, new Set(), {
        weights: {wSpawn: 1, wSource: 0, wCtrl: 0, wExit: 0.5, wParity: 0},
        sources: [],
        ctrl: null,
        activeRemoteNames: ['E8N9'],
      });
      assert.ok(pos && Number.isInteger(pos.x) && Number.isInteger(pos.y), `expected valid pos, got ${JSON.stringify(pos)}`);
      assert.ok(pos.y >= 3, '不得侵入出口前 2 格');
    });
  });

  it('[P2] widenWeights 扩维时原样保留尾部 GENE_COUNT 个策略基因，纯 MLP 仍只输出 MLP 长度', () => {
    const oldNet = {inSize: 13, hiddenSize: 16, outSize: 8};
    const newNet = {inSize: 19, hiddenSize: 20, outSize: 12};
    const oldMlp = netWeightCount(oldNet);
    const newMlp = netWeightCount(newNet);
    const strategy = Array.from({length: GENE_COUNT}, (_, i) => Number((0.11 + i * 0.137).toFixed(5)));
    const mlp = Array.from({length: oldMlp}, (_, i) => Number(((i % 17) * 0.03 - 0.2).toFixed(5)));
    const full = widenWeights(mlp.concat(strategy), oldNet, newNet);
    assert.equal(full.length, newMlp + GENE_COUNT);
    assert.deepEqual(full.slice(newMlp), strategy);
    const pure = widenWeights(mlp, oldNet, newNet);
    assert.equal(pure.length, newMlp);
    assert.deepEqual(full.slice(0, newMlp), pure);
  });

  it('[P2] 外矿 isContainerSpotSafe 不用主房母巢坐标作锚点（主房坐标在外矿恰为墙也不误判）', () => {
    const wallSet = new Set(['20,20']);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        if (dx === -1 && dy === 0) continue; // (19,20) 保留为候选格
        if (dx === 1 && dy === 0) continue;  // (21,20) 保留为另一邻格
        wallSet.add(`${20 + dx},${20 + dy}`);
      }
    }
    const remoteRoom = {
      name: 'E8N9',
      getTerrain: () => ({get: (x, y) => (wallSet.has(`${x},${y}`) ? 1 : 0)}),
      find: type => {
        if (type === 102) return [{x: 4, y: 25}];
        if (type === 101) return [{pos: {x: 40, y: 40}}];
        return [];
      },
    };
    assert.equal(remoteRoom.getTerrain().get(20, 20), 1, '测试前置：主房母巢同坐标在外矿确为墙');
    const occupied = new Set([placementKey(40, 40)]);
    withNodeGlobals({
      Game: {spawns: {home: {room: {name: 'W9N9'}, pos: {x: 20, y: 20}}}},
      FIND_EXIT: 102,
      FIND_SOURCES: 101,
      TERRAIN_MASK_WALL: 1,
    }, () => {
      assert.equal(isContainerSpotSafe(remoteRoom, 19, 20, occupied), true);
    });
  });

  it('[P2] remoteOccupiedSet 纳入外矿矿坑坐标，且 0-CARRY 外矿采矿兵不放置无人修的容器工地', () => {
    const bundle = buildBotBundle(new Array(netWeightCount(NET) + GENE_COUNT).fill(0), {maxTicks: 50}, NET);
    const C = {
      FIND_SOURCES: 101, FIND_EXIT: 102, FIND_STRUCTURES: 103, FIND_MY_CONSTRUCTION_SITES: 104,
      STRUCTURE_CONTAINER: 'container', STRUCTURE_ROAD: 'road', RESOURCE_ENERGY: 'energy',
    };
    let siteCreates = 0;
    let harvestCalls = 0;
    const src = {id: 's1', pos: {x: 20, y: 21, findInRange: () => []}, energy: 3000};
    const remoteRoom = {
      name: 'E8N9',
      controller: null,
      getTerrain: () => ({get: () => 0}),
      find: type => {
        if (type === C.FIND_SOURCES) return [src];
        if (type === C.FIND_EXIT) return [{x: 25, y: 0}];
        return [];
      },
      createConstructionSite: () => { siteCreates++; return 0; },
    };
    const runtime = makeTerrainContext(bundle, {...C, Game: {time: 100, rooms: {E8N9: remoteRoom}, spawns: {}}});
    runtime.__room = remoteRoom;
    const occupied = vm.runInContext('remoteOccupiedSet(__room, {})', runtime);
    assert.equal(occupied.has((21 << 6) | 20), true, '矿坑格必须计入 occupied');

    const makeMiner = capacity => ({
      name: 'rm', spawning: false, memory: {role: 'remoteHarvester', rr: 'E8N9', si: 0},
      body: capacity > 0 ? [{type: 'work'}, {type: 'carry'}, {type: 'move'}] : [{type: 'work'}, {type: 'move'}],
      pos: {x: 20, y: 20, roomName: 'E8N9', getRangeTo: () => 1},
      store: {energy: 0, getCapacity: () => capacity, getFreeCapacity: () => capacity},
      harvest: () => { harvestCalls++; return 0; },
      drop: () => 0, build: () => 0, transfer: () => 0, moveTo: () => 0,
    });
    const entry = {name: 'E8N9', sources: [{id: 's1', x: 20, y: 21}], seen: true, lastSeen: 100};
    runtime.__ctx = {
      mem: {remotes: [entry]},
      creeps: [],
      policy: {remoteContainerEnabled: true},
    };
    runtime.__c0 = makeMiner(0);
    runtime.__ctx.creeps = [runtime.__c0];
    vm.runInContext('runRemoteWorkers(__ctx)', runtime);
    assert.equal(siteCreates, 0, `0-CARRY 不应放容器工地，实际创建 ${siteCreates}`);
    assert.ok(harvestCalls >= 1, '0-CARRY 仍应正常坐矿掉地');

    runtime.__c1 = makeMiner(50);
    runtime.__ctx.creeps = [runtime.__c1];
    vm.runInContext('runRemoteWorkers(__ctx)', runtime);
    assert.equal(siteCreates, 1, '开关开启且具 CARRY 容量时仍允许顺手放容器工地');
  });

  function makeWorkerCreep({role, x, y, body, energy = 0, cap = 50, roomName = 'E1S1'}) {
    return {
      name: role, spawning: false, memory: {role, w: false},
      body: body.map(t => ({type: t})),
      pos: {
        x, y, roomName,
        getRangeTo: target => {
          const p = target.pos || target;
          return Math.max(Math.abs(x - p.x), Math.abs(y - p.y));
        },
        findClosestByRange: list => list.slice().sort((a, b) => {
          const pa = a.pos || a;
          const pb = b.pos || b;
          const da = Math.max(Math.abs(x - pa.x), Math.abs(y - pa.y));
          const db = Math.max(Math.abs(x - pb.x), Math.abs(y - pb.y));
          return da - db;
        })[0] || null,
      },
      room: {name: roomName},
      store: {energy, getFreeCapacity() { return Math.max(0, cap - this.energy); }, getCapacity: () => cap},
      stats: {harvest: 0, pickup: 0, drop: 0, lastPickupId: null},
      harvest() { this.stats.harvest++; return -12; },
      pickup(d) {
        this.stats.pickup++;
        this.stats.lastPickupId = d.id;
        this.store.energy = Math.min(cap, this.store.energy + (d.amount || 0));
        return 0;
      },
      drop() { this.stats.drop++; this.store.energy = 0; return 0; },
      transfer(target) { const n = this.store.energy; target.store.energy += n; this.store.energy = 0; return 0; },
      withdraw() { return -9; },
      moveTo() { return 0; },
      upgradeController() { return 0; },
    };
  }

  function makeWorkerCtx(creeps, drops, ctrl) {
    const src = {pos: {x: 20, y: 20}, energy: 3000};
    return {
      homeRoomName: 'E1S1', spawn: {pos: {x: 25, y: 25}}, mem: {}, creeps,
      sources: [src], activeSources: [src], unfilled: [], drops,
      sourceContainers: [], allSourceContainers: [], depositTargets: [], withdrawTargets: [],
      repairContainers: [], repairRoads: [], sites: [], ctrl, upgradeContainer: null,
      homeEnergyAvailable: 100, policy: {upgradeDeliveryBias: 0.5},
    };
  }

  it('[P2] 0-WORK 搬运兵有残粮时不调 harvest 空转而是送走能量，且不捡回升级区自己刚投的掉落能量', () => {
    const bundle = buildBotBundle(new Array(netWeightCount(NET) + GENE_COUNT).fill(0), {maxTicks: 50}, NET);
    const runtime = makeTerrainContext(bundle);
    const ctrl = {pos: {x: 40, y: 40}};
    const hauler = makeWorkerCreep({role: 'hauler', x: 40, y: 39, body: ['carry', 'move'], energy: 20, cap: 50});
    const ctxObj = makeWorkerCtx([hauler], [], ctrl);
    runtime.__testCtx = ctxObj;

    vm.runInContext('runWorkers(__testCtx)', runtime);
    assert.equal(hauler.stats.harvest, 0, '0-WORK hauler 绝不能调 harvest 空转');
    assert.equal(hauler.stats.drop, 1, '身上余粮应直接投放到升级区而不是带去矿边');

    // 模拟刚投到控制器脚下的掉落能量进入下一 tick
    ctxObj.drops = [{id: 'ctrlDrop', amount: 20, pos: {x: 40, y: 39}}];
    vm.runInContext('runWorkers(__testCtx)', runtime);
    assert.equal(hauler.stats.pickup, 0, 'hauler 不得把刚投在升级区的能量又捡回来');
    assert.equal(hauler.stats.harvest, 0);
  });

  it('[P2 二阶] upgrader 收集能量时优先拾取控制器 range<=3 内的地面能量堆', () => {
    const bundle = buildBotBundle(new Array(netWeightCount(NET) + GENE_COUNT).fill(0), {maxTicks: 50}, NET);
    const runtime = makeTerrainContext(bundle);
    const ctrl = {pos: {x: 40, y: 40}};
    const upgrader = makeWorkerCreep({role: 'upgrader', x: 40, y: 41, body: ['work', 'carry', 'move'], energy: 0, cap: 50});
    const farDrop = {id: 'farDrop', amount: 500, pos: {x: 5, y: 5}};
    const nearCtrlDrop = {id: 'nearCtrlDrop', amount: 20, pos: {x: 40, y: 39}};
    runtime.__testCtx = makeWorkerCtx([upgrader], [farDrop, nearCtrlDrop], ctrl);
    vm.runInContext('runWorkers(__testCtx)', runtime);
    assert.equal(upgrader.stats.lastPickupId, 'nearCtrlDrop');
  });
});
