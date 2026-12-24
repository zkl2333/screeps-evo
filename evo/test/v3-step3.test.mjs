import assert from 'node:assert/strict';
import {readdirSync, readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {afterEach, describe, it} from 'node:test';
import vm from 'node:vm';
import {buildBotBundle, GENE_COUNT as CFG_GENE_COUNT, NET, netWeightCount, PROJECT_ROOT} from '../config.mjs';
import {validateWeights, widenWeights} from '../src/checkpoint.js';
import {buildBodyFromRecipe, decodeGenome, GENE_COUNT, geneBodyCost} from '../src/genome.js';
import {
  getInfraLegalActions,
  getSpawnChannelInfo,
  tryRenewCreep,
  computeHomeMinerStats,
  isHomeMinerSaturated,
} from '../src/action-mask.js';
import {selectRemoteAssignment} from '../src/placement.js';
import {
  buildRoadBlockSet,
  cleanStaleZeroSites,
  executeInfraAction,
  hasRemainingTrunkRoad,
} from '../src/planner-v2.js';
import {
  canRecycleCreep,
  computeMovePhysics,
  computeSpawnDirections,
  createTrafficContext,
  flushTraffic,
  getRemainingNeed,
  registerWorkAnchor,
  requestMoveTo,
  setRemainingNeed,
  spawnWithDirections,
  tryRecycleCreep,
  trySlotTake,
  trySlotTransfer,
} from '../src/traffic.js';

Object.assign(globalThis, {
  STRUCTURE_ROAD: 'road', STRUCTURE_CONTAINER: 'container', STRUCTURE_EXTENSION: 'extension',
  STRUCTURE_SPAWN: 'spawn', STRUCTURE_STORAGE: 'storage', RESOURCE_ENERGY: 'energy',
  OK: 0, FIND_STRUCTURES: 103, FIND_SOURCES: 101, TERRAIN_MASK_WALL: 1, TERRAIN_MASK_SWAMP: 2,
});

const MLP_COUNT = netWeightCount(NET);
const DIRS = {1: [0, -1], 2: [1, -1], 3: [1, 0], 4: [1, 1], 5: [0, 1], 6: [-1, 1], 7: [-1, 0], 8: [-1, -1]};
const CHEB = (a, b) => Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y));

function mkPos(x, y, roomName = 'E1S1') {
  return {
    x, y, roomName,
    getRangeTo(t) { const p = t.pos || t; return Math.max(Math.abs(x - p.x), Math.abs(y - p.y)); },
    findClosestByRange(list) { return list.slice().sort((a, b) => this.getRangeTo(a) - this.getRangeTo(b))[0] || null; },
  };
}

function mkStruct(x, y, type, energy = 0, free = 0, id = `s${x}_${y}`) {
  const st = {
    id, structureType: type, pos: mkPos(x, y), my: true,
    store: {energy, getFreeCapacity: () => free, getCapacity: () => energy + free},
  };
  return st;
}

function mkCreep({name = 'c1', role = 'hauler', x = 10, y = 10, body = ['carry', 'move'], energy = 0, cap = 50, roomName = 'E1S1'} = {}) {
  const calls = {move: [], moveTo: [], transfer: [], withdraw: [], pickup: [], harvest: [], build: [], upgrade: [], drop: []};
  const c = {
    id: name, name, spawning: false, fatigue: 0, ticksToLive: 1400,
    memory: {role, w: false},
    body: body.map(t => ({type: t})),
    pos: mkPos(x, y, roomName),
    room: {name: roomName},
    calls,
    store: {
      energy,
      getFreeCapacity: () => Math.max(0, cap - c.store.energy),
      getCapacity: () => cap,
    },
    move(dir) { calls.move.push(dir); return 0; },
    moveTo(...args) { calls.moveTo.push(args); return 0; },
    transfer(target, res, amount) {
      calls.transfer.push({target, res, amount});
      const n = Math.min(amount === undefined ? c.store.energy : amount, target.store.getFreeCapacity(), c.store.energy);
      target.store.energy += n;
      c.store.energy -= n;
      return 0;
    },
    withdraw(target) { calls.withdraw.push(target); return 0; },
    pickup(target) { calls.pickup.push(target); return 0; },
    harvest(src) { calls.harvest.push(src); return 0; },
    build(site) { calls.build.push(site); return 0; },
    repair() { return 0; },
    upgradeController(t) { calls.upgrade.push(t); return 0; },
    drop() { calls.drop.push(1); c.store.energy = 0; return 0; },
  };
  c.room.store = undefined;
  return c;
}

function baseInfra(over = {}) {
  return {
    rcl: 2, maxExt: 5, maxExtCap: 30, extCount: 0, extSiteCount: 0,
    sitesCount: 0, roadSiteCount: 0, maxSites: 30, roadMaxSites: 22,
    gameTime: 500, nextExtTry: 0, homeContainerEnabled: true, hasSourceWithoutContainer: true,
    trunkRoadEnabled: true, hasRoadRemaining: true, upgradeTargetAvailable: true,
    remotesCount: 0, maxRemotes: 8, nextRemoteTry: 0, hasRemoteCandidate: true,
    ...over,
  };
}

function installPathFinder(terrainAt, roadSet = new Set()) {
  const searches = [];
  class CostMatrix {
    constructor() { this.m = new Map(); }
    set(x, y, v) { this.m.set(`${x},${y}`, v); }
    get(x, y) { return this.m.get(`${x},${y}`) ?? 1; }
  }
  const pf = {
    CostMatrix,
    searches,
    search(from, goal, opts = {}) {
      searches.push({from: {x: from.x, y: from.y}, goal});
      const g = goal.pos || goal;
      const range = goal.range || 0;
      const cm = opts.roomCallback ? opts.roomCallback(from.roomName || g.roomName || 'E1S1') : null;
      const key = (x, y) => `${x},${y}`;
      const dist = new Map([[key(from.x, from.y), 0]]);
      const prev = new Map();
      const q = [{x: from.x, y: from.y, d: 0}];
      let end = null;
      while (q.length) {
        q.sort((a, b) => a.d - b.d || (Math.abs(a.x - g.x) + Math.abs(a.y - g.y)) - (Math.abs(b.x - g.x) + Math.abs(b.y - g.y)) || Math.abs(a.y - g.y) - Math.abs(b.y - g.y) || a.x - b.x || a.y - b.y);
        const cur = q.shift();
        if (cur.d !== dist.get(key(cur.x, cur.y))) continue;
        if (Math.max(Math.abs(cur.x - g.x), Math.abs(cur.y - g.y)) <= range) { end = cur; break; }
        for (const [dx, dy] of Object.values(DIRS)) {
          const nx = cur.x + dx, ny = cur.y + dy;
          if (nx < 0 || ny < 0 || nx > 49 || ny > 49) continue;
          if (terrainAt(nx, ny) === 1) continue;
          const step = cm ? cm.get(nx, ny) : (roadSet.has(key(nx, ny)) ? 1 : 2);
          if (step >= 255) continue;
          const nd = cur.d + step;
          if (nd < (dist.get(key(nx, ny)) ?? Infinity)) {
            dist.set(key(nx, ny), nd);
            prev.set(key(nx, ny), cur);
            q.push({x: nx, y: ny, d: nd});
          }
        }
      }
      const path = [];
      for (let p = end; p && !(p.x === from.x && p.y === from.y); p = prev.get(key(p.x, p.y))) path.unshift(mkPos(p.x, p.y, from.roomName || 'E1S1'));
      return {path, incomplete: !end, cost: end ? end.d : Infinity};
    },
  };
  globalThis.PathFinder = pf;
  return pf;
}

afterEach(() => {
  delete globalThis.PathFinder;
});

describe('v3-step3 逆向反例 1：工地槽位隔离与陈旧死工地腾槽', () => {
  it('6 个道路工地屏蔽 action 9，但 action 7/8/10 在总工地 <30 时绝不锁灰', () => {
    const legal6 = getInfraLegalActions(baseInfra({roadSiteCount: 6, sitesCount: 12}));
    assert.ok(!legal6.includes(9), 'roadSiteCount>=6 时不得再铺主干路');
    for (const a of [7, 8, 10]) assert.ok(legal6.includes(a), `action ${a} 不得被道路工地挤死`);

    assert.ok(getInfraLegalActions(baseInfra({roadSiteCount: 5, sitesCount: 21})).includes(9));
    assert.ok(!getInfraLegalActions(baseInfra({roadSiteCount: 5, sitesCount: 22})).includes(9));
    assert.ok(getInfraLegalActions(baseInfra({sitesCount: 29, roadSiteCount: 0})).includes(7));
    assert.ok(!getInfraLegalActions(baseInfra({sitesCount: 30, roadSiteCount: 0})).includes(7));
    assert.ok(!getInfraLegalActions(baseInfra({sitesCount: 30, roadSiteCount: 0})).includes(8));
    assert.ok(!getInfraLegalActions(baseInfra({sitesCount: 30, roadSiteCount: 0})).includes(10));
  });

  it('hasRoadRemaining 排除已建成道路、全部工地与非道路建筑格，杜绝 placed=0 死按钮', () => {
    const roads = [mkStruct(5, 5, 'road')];
    const sites = [mkStruct(6, 5, 'road'), mkStruct(7, 5, 'extension')];
    const structs = [...roads, ...sites, mkStruct(8, 5, 'spawn')];
    const block = buildRoadBlockSet(roads, sites, structs);
    const plan = [{x: 5, y: 5}, {x: 6, y: 5}, {x: 7, y: 5}, {x: 8, y: 5}];
    assert.equal(hasRemainingTrunkRoad(plan, block), false, '被道路/工地/非道路建筑覆盖的计划格不算剩余可铺路');

    const created = [];
    const room = {createConstructionSite(x, y) { created.push([x, y]); return 0; }};
    const openPlan = [...plan, {x: 9, y: 5}];
    assert.equal(hasRemainingTrunkRoad(openPlan, block), true);
    const mem = {roadPlan: openPlan, spawnsByAction: new Array(15).fill(0)};
    executeInfraAction(9, {
      room, spawn: {pos: {x: 2, y: 2}}, ctrl: null, sources: [], allStructures: structs, sites, roads,
      sourceContainers: [], mem, policy: {}, rcl: 2, energyAvail: 300, energyCap: 300,
      now: 100, cfg: {record: false}, roadBatch: 4, roadMaxSites: 22,
    });
    assert.deepEqual(created, [[9, 5]], 'executeInfraAction(9) 只落在真空闲格且 placed>0');
  });

  it('连续 >=1200t 零进度且无 builder（或总工地 >=24）的死工地自动移除，有进度/消失即清键', () => {
    let removed = 0;
    const dead = {id: 'd1', pos: {x: 10, y: 10}, progress: 0, remove() { removed++; }};
    const busy = {id: 'b1', pos: {x: 11, y: 10}, progress: 30, remove() { throw new Error('progress>0 must not remove'); }};
    const mem = {siteZeroSince: {}};
    cleanStaleZeroSites([dead, busy], mem, 100, 0);
    assert.equal(mem.siteZeroSince.d1, 100);
    assert.equal(cleanStaleZeroSites([dead, busy], mem, 1299, 0), 0);
    cleanStaleZeroSites([dead, busy], mem, 1300, 2);
    assert.equal(removed, 0, '有 builder 且总工地 <24 时保留观察');

    const otherSites = Array.from({length: 23}, (_, i) => ({id: `o${i}`, pos: {x: 20, y: i}, progress: 5}));
    assert.equal(cleanStaleZeroSites([dead, ...otherSites], mem, 1310, 2), 1, '总工地 >=24 时即使偶有 builder 也清理超期 0 进度槽');
    assert.equal(removed, 1);
    assert.equal(mem.siteZeroSince.d1, undefined);

    cleanStaleZeroSites([busy], mem, 2000, 0);
    assert.equal(mem.siteZeroSince.b1, undefined, '有进度工地不留零进度键');
    cleanStaleZeroSites([], mem, 2100, 0);
    assert.deepEqual(mem.siteZeroSince, {});
  });
});

describe('v3-step3 主房矿坑物理容量对齐与第 22 维观测', () => {
  it('activeHomeMinerWork 达 sources*5 或站位满时 action 1/5 退出合法集，TTL<=45 不计入在岗', () => {
    const terrain = {get: () => 0};
    const sources = [{pos: mkPos(10, 10)}, {pos: mkPos(30, 30)}];
    const m1 = mkCreep({name: 'm1', role: 'harvester', body: ['work', 'work', 'work', 'move']});
    m1.ticksToLive = 40; // 即将老死，不算在岗
    const m2 = mkCreep({name: 'm2', role: 'harvester', body: ['work', 'work', 'work', 'work', 'work', 'move']});
    const statsPartial = computeHomeMinerStats([m1, m2], sources, 'E1S1', terrain);
    assert.equal(statsPartial.activeHomeMiners, 1);
    assert.equal(statsPartial.activeHomeMinerWork, 5);
    assert.equal(isHomeMinerSaturated(statsPartial), false);

    const policy = decodeGenome(new Array(MLP_COUNT).fill(0), NET);
    const baseInfo = {
      energyAvail: 550, energyCap: 550, localWorkers: 3, creepsCount: 3, sitesCount: 0,
      repairTargetsCount: 0, remotesCount: 0, rStats: [], policy,
    };
    const deps = {buildBodyFromRecipe, selectRemoteAssignment, bodyCost: geneBodyCost};
    const chFree = getSpawnChannelInfo({...baseInfo, homeMinerSaturated: false}, deps);
    assert.ok(chFree.legalActions.includes(1) && chFree.legalActions.includes(5));

    const m3 = mkCreep({name: 'm3', role: 'harvester', body: ['work', 'work', 'work', 'work', 'work', 'move']});
    const statsFull = computeHomeMinerStats([m2, m3], sources, 'E1S1', terrain);
    assert.equal(statsFull.activeHomeMinerWork, 10);
    assert.equal(isHomeMinerSaturated(statsFull), true);
    const chFull = getSpawnChannelInfo({...baseInfo, homeMinerSaturated: true}, deps);
    assert.ok(!chFull.legalActions.includes(1) && !chFull.legalActions.includes(5), '物理采干率 100% 后 1/5 不再空转超饱和');

    const walkable = statsFull.totalHomeSourceWalkableSlots;
    const packed = {...statsFull, activeHomeMinerWork: 6, activeHomeMiners: walkable};
    assert.equal(isHomeMinerSaturated(packed), true, '物理站位已满同样触发容量过滤');
  });
});

describe('v3-step3 逆向反例 2：动态配比空满载寻路与双阶段交通换位/让道', () => {
  it('空车 1:1:1、满载按精确疲劳公式换挡并当 tick 清缓存改走公路、5W1M 为 3/5/25', () => {
    const empty = mkCreep({body: ['carry', 'carry', 'carry', 'carry', 'move', 'move'], energy: 0, cap: 200});
    assert.deepEqual(
      (({roadTicks, plainTicks, swampTicks}) => [roadTicks, plainTicks, swampTicks])(computeMovePhysics(empty)),
      [1, 1, 1],
    );
    empty.store.energy = 200;
    const full = computeMovePhysics(empty);
    assert.equal(full.roadTicks, 1);
    assert.equal(full.plainTicks, 2);
    assert.equal(full.swampTicks, Math.ceil(10 * 4 / 4));
    assert.equal(full.tierKey, `${full.roadTicks},${full.plainTicks},${full.swampTicks}`);
    assert.notEqual(full.tierKey, '1,1,1');

    const heavy = mkCreep({body: ['work', 'work', 'work', 'work', 'work', 'move'], energy: 0, cap: 0});
    const hp = computeMovePhysics(heavy);
    assert.deepEqual([hp.roadTicks, hp.plainTicks, hp.swampTicks], [3, 5, 25]);

    const immobile = mkCreep({body: ['work', 'work'], energy: 100, cap: 100});
    assert.equal(computeMovePhysics(immobile).mobile, false);
  });

  it('CostMatrix 单格成本核验：y=39..49 全部墙格严格为 255，不穿墙寻路', () => {
    globalThis.Game = {time: 11, creeps: {}};
    const wallAt = (x, y) => (y >= 39 ? 1 : 0);
    const pf = installPathFinder(wallAt);
    const captured = [];
    pf.search = (from, goal, opts) => {
      const cm = opts.roomCallback('E1S1');
      captured.push(cm);
      return {path: [], incomplete: true};
    };
    const room = {name: 'E1S1', getTerrain: () => ({get: wallAt}), find: () => []};
    globalThis.Game.rooms = {E1S1: room};
    try {
      const c = mkCreep({name: 'w2', x: 10, y: 20});
      requestMoveTo(c, mkPos(10, 25), 0, createTrafficContext([c]));
      assert.ok(captured.length >= 1, '应触发 PathFinder 搜索');
      const cm = captured[0];
      for (let y = 0; y < 50; y++) {
        for (let x = 0; x < 50; x++) {
          if (wallAt(x, y) === 1) assert.equal(cm.get(x, y), 255, `墙格 (${x},${y}) 必须为 255`);
        }
      }
    } finally {
      delete globalThis.Game;
    }
  });

  it('空车直线穿沼泽，同 tick 装满 200 能量立即弃缓存改踩公路绕行', () => {
    globalThis.Game = {time: 500, creeps: {}};
    const roadSet = new Set();
    for (let x = 3; x <= 11; x++) roadSet.add(`${x},9`);
    const terrainAt = (x, y) => (y === 10 && x >= 4 && x <= 10 ? 2 : 0);
    const pf = installPathFinder(terrainAt, roadSet);
    globalThis.Game.rooms = {E1S1: {name: 'E1S1', getTerrain: () => ({get: terrainAt}), find: () => []}};
    try {
      const c = mkCreep({body: ['carry', 'carry', 'carry', 'carry', 'move', 'move'], energy: 0, cap: 200, x: 3, y: 10});
      c.room = globalThis.Game.rooms.E1S1;
      globalThis.Game.creeps = {c1: c};
      const ctx1 = createTrafficContext([c]);
      requestMoveTo(c, mkPos(11, 10), 0, ctx1);
      const mv1 = ctx1.moves.get('c1');
      assert.ok(mv1 && mv1.nextPos.x === 4 && mv1.nextPos.y === 10, `空车应直穿 (4,10) 沼泽，实际 ${JSON.stringify(mv1 && mv1.nextPos)}`);
      const nSearch1 = pf.searches.length;

      c.store.energy = 200; // 同一 Game.time 内满载，tierKey 改变必须立即失效旧路径
      const ctx2 = createTrafficContext([c]);
      requestMoveTo(c, mkPos(11, 10), 0, ctx2);
      const mv2 = ctx2.moves.get('c1');
      assert.ok(pf.searches.length > nSearch1, 'tierKey 变化当 tick 必须重算路径');
      assert.ok(mv2 && mv2.nextPos.y !== 10, `满载不得直冲沼泽格，实际 next=${JSON.stringify(mv2 && mv2.nextPos)}`);
    } finally {
      delete globalThis.Game;
    }
  });

  it('1 格宽走廊两兵迎头对穿与 3 兵环路同 tick 双向放行，零死锁不绕路', () => {
    globalThis.Game = {time: 10, creeps: {}};
    try {
      const a = mkCreep({name: 'A', x: 10, y: 10});
      const b = mkCreep({name: 'B', x: 11, y: 10});
      globalThis.Game.creeps = {A: a, B: b};
      const ctx = createTrafficContext([a, b]);
      requestMoveTo(a, mkPos(12, 10), 0, ctx);
      requestMoveTo(b, mkPos(9, 10), 0, ctx);
      flushTraffic(ctx);
      assert.deepEqual(a.calls.move, [3], 'A 应直接向右迈入 B 原格');
      assert.deepEqual(b.calls.move, [7], 'B 应直接向左迈入 A 原格');

      const c3 = mkCreep({name: 'C', x: 11, y: 11});
      a.calls.move.length = 0; b.calls.move.length = 0; a.pos = mkPos(10, 10); b.pos = mkPos(11, 10);
      globalThis.Game.creeps = {A: a, B: b, C: c3};
      const ctx3 = createTrafficContext([a, b, c3]);
      requestMoveTo(a, mkPos(11, 10), 0, ctx3);
      requestMoveTo(b, mkPos(11, 11), 0, ctx3);
      requestMoveTo(c3, mkPos(10, 10), 0, ctx3);
      flushTraffic(ctx3);
      assert.deepEqual(a.calls.move, [3]);
      assert.deepEqual(b.calls.move, [5]);
      assert.deepEqual(c3.calls.move, [8]);
    } finally {
      delete globalThis.Game;
    }
  });

  it('range=3 升级停驻兵保射程让出公路格，pinned 坐矿工绝不被推离矿位', () => {
    globalThis.Game = {time: 20, creeps: {}};
    const roadSet = new Set(['10,10']);
    const room = {
      name: 'E1S1',
      getTerrain: () => ({get: (x, y) => (y === 9 && x < 9 ? 1 : 0)}),
      find: () => [],
    };
    try {
      const b = mkCreep({name: 'B', role: 'upgrader', x: 10, y: 10, body: ['work', 'carry', 'move'], energy: 20});
      b.room = room;
      const a = mkCreep({name: 'A', x: 9, y: 10});
      a.room = room;
      globalThis.Game.creeps = {A: a, B: b};
      const ctx = createTrafficContext([a, b]);
      ctx.rooms = {E1S1: room};
      ctx.roadTiles = new Set(['10,10']);
      registerWorkAnchor(b, mkPos(10, 12), 3, false, ctx);
      requestMoveTo(a, mkPos(11, 10), 0, ctx);
      flushTraffic(ctx);
      assert.equal(b.calls.move.length, 1, '挡路升级兵必须让位一次');
      const [dx, dy] = DIRS[b.calls.move[0]];
      const bx = 10 + dx, by = 10 + dy;
      assert.ok(CHEB({x: bx, y: by}, {x: 10, y: 12}) <= 3, '让位后仍在控制器 range<=3 内');
      assert.ok(bx >= 1 && bx <= 48 && by >= 1 && by <= 48, '让位格不得落在 0/49 边界');
      assert.equal(a.calls.move.length, 1, '过路兵 A 同 tick 迈入腾出的格子');

      // pinned 矿工绝不挪窝
      b.calls.move.length = 0; a.calls.move.length = 0;
      const miner = mkCreep({name: 'M', role: 'harvester', x: 10, y: 10});
      miner.room = room;
      a.pos = mkPos(10, 11);
      globalThis.Game.creeps = {A: a, M: miner};
      const ctx2 = createTrafficContext([a, miner]);
      ctx2.rooms = {E1S1: room};
      registerWorkAnchor(miner, mkPos(10, 10), 1, true, ctx2);
      requestMoveTo(a, mkPos(10, 10), 0, ctx2);
      flushTraffic(ctx2);
      assert.equal(miner.calls.move.length, 0, 'pinned 坐矿工绝不被推走');
      assert.equal(a.calls.move.length, 0, '无法让道且目标被占时 A 不强行重叠');
    } finally {
      delete globalThis.Game;
    }
  });
});

describe('v3-step3 逆向反例 3：手脚双槽并发、防重复充能、墓碑/定向出舱/续命回收护栏', () => {
  it('缺 50 扩展被第一只车塞满后，第二只车同 tick 不再对同扩展发无效 transfer', () => {
    const trafficCtx = createTrafficContext();
    const ext1 = mkStruct(10, 11, 'extension', 0, 50, 'e1');
    const ext2 = mkStruct(14, 10, 'extension', 0, 200, 'e2');
    setRemainingNeed(ext1, 50, trafficCtx);
    setRemainingNeed(ext2, 200, trafficCtx);
    const h1 = mkCreep({name: 'h1', x: 10, y: 10, energy: 200, cap: 200, body: ['carry', 'carry', 'carry', 'carry', 'move', 'move']});
    assert.equal(trySlotTransfer(h1, ext1, Math.min(200, getRemainingNeed(ext1, trafficCtx)), trafficCtx), 0);
    assert.equal(getRemainingNeed(ext1, trafficCtx), 0);

    const h2 = mkCreep({name: 'h2', x: 10, y: 12, energy: 100, cap: 100});
    if (getRemainingNeed(ext1, trafficCtx) > 0) trySlotTransfer(h2, ext1, 50, trafficCtx);
    assert.equal(h2.calls.transfer.length, 0, 'remainingNeedMap 已扣减至 0 时不得重复塞同一扩展');
  });

  it('hauler 路过塞扩展同 tick 既 transfer 又 move（estCarry>0 不停步），且满/空当 tick 转身', () => {
    const bundle = buildBotBundle(new Array(MLP_COUNT + GENE_COUNT).fill(0), {maxTicks: 100}, NET);
    const sb = makeBundleSandbox(null, bundle);
    const ext1 = mkStruct(10, 10, 'extension', 0, 50, 'e1');
    const ext2 = mkStruct(12, 10, 'extension', 0, 200, 'e2');
    const source = {pos: mkPos(30, 10), energy: 3000};
    const h = mkCreep({name: 'h1', role: 'hauler', x: 10, y: 11, energy: 200, cap: 200, body: ['carry', 'carry', 'carry', 'carry', 'move', 'move']});
    h.memory.w = true;
    h.pos = mkPos(9, 10); // ext1 在 (10,10) 相邻；ext2 在 (12,10) 距离 3
    h.room = sb.Game.rooms.E1S1;
    const ctx = {
      homeRoomName: 'E1S1', homeRoom: sb.Game.rooms.E1S1, spawn: mkStruct(20, 20, 'spawn', 300, 0),
      mem: {remotes: []}, creeps: [h], sources: [source], activeSources: [source], unfilled: [ext1, ext2],
      drops: [], sourceContainers: [], allSourceContainers: [], depositTargets: [], withdrawTargets: [],
      repairContainers: [], repairRoads: [], sites: [], ctrl: {pos: mkPos(35, 35)}, upgradeContainer: null,
      homeEnergyAvailable: 300, homeEnergyCapacity: 300, policy: {upgradeDeliveryBias: -1, spawnReserveRatio: 0.5},
      trafficCtx: createTrafficContext([h]),
    };
    ctx.trafficCtx.rooms = {E1S1: sb.Game.rooms.E1S1};
    sb.__ctx = ctx;
    vm.runInContext('runWorkers(__ctx); flushTraffic(__ctx.trafficCtx);', sb);
    assert.equal(h.calls.transfer.length, 1, '当 tick 恰好 1 次 transfer');
    assert.equal(h.calls.transfer[0].target, ext1);
    assert.equal(getRemainingNeed(ext1, ctx.trafficCtx), 0);
    assert.equal(h.calls.move.length, 1, '塞完还有货当 tick 立刻朝下一目标迈步');
    assert.equal(h.calls.move[0], 3, '朝 (12,10) 的 ext2 向右迈步');

    // 卸空零停顿转身：h 剩 50，ext 只缺 50
    const ext3 = mkStruct(9, 10, 'extension', 0, 50, 'e3');
    const h2 = mkCreep({name: 'h2', role: 'hauler', x: 10, y: 11, energy: 50, cap: 50, body: ['carry', 'move']});
    h2.pos = mkPos(8, 10); h2.memory.w = true;
    h2.room = sb.Game.rooms.E1S1;
    h2.withdraw = function (target) { this.calls.withdraw.push(target); return 0; };
    const ctx2 = {...ctx, creeps: [h2], unfilled: [ext3], sourceContainers: [], withdrawTargets: []};
    ctx2.trafficCtx = createTrafficContext([h2]);
    ctx2.trafficCtx.rooms = {E1S1: sb.Game.rooms.E1S1};
    sb.__ctx2 = ctx2;
    vm.runInContext('runWorkers(__ctx2); flushTraffic(__ctx2.trafficCtx);', sb);
    assert.equal(h2.memory.w, false, '估算卸空后当 tick 翻回取能态');
    assert.equal(h2.calls.move.length, 1, '卸空当 tick 立即朝取能目标迈出返程第一步');
  });

  it('remoteHarvester 修脚下容器工地时同 tick 绝不 build+harvest 双发互吞', () => {
    const bundle = buildBotBundle(new Array(MLP_COUNT + GENE_COUNT).fill(0), {maxTicks: 100}, NET);
    const src = {id: 'rs1', pos: mkPos(20, 20, 'E8N9'), energy: 3000};
    const contSite = mkStruct(20, 20, 'container');
    const remoteRoom = {
      name: 'E8N9', controller: null,
      getTerrain: () => ({get: () => 0}),
      find(type) {
        if (type === 101) return [src];
        if (type === 103) return [];
        if (type === 104) return [contSite];
        if (type === 106) return [];
        return [];
      },
    };
    const sandbox = {
      module: {exports: {}}, console: {log() {}}, Memory: {},
      Game: {time: 100, creeps: {}, spawns: {}, rooms: {E8N9: remoteRoom}, map: {describeExits: () => ({})}},
      __NET_SPEC: NET, __WEIGHTS: new Array(MLP_COUNT + GENE_COUNT).fill(0), __CFG: {maxTicks: 100, record: false},
      WORK: 'work', CARRY: 'carry', MOVE: 'move', CLAIM: 'claim', RESOURCE_ENERGY: 'energy',
      OK: 0, ERR_NOT_IN_RANGE: -9, ERR_NO_BODYPART: -12, ERR_FULL: -8, ERR_BUSY: -4,
      FIND_SOURCES: 101, FIND_EXIT: 102, FIND_STRUCTURES: 103, FIND_MY_CONSTRUCTION_SITES: 104, FIND_DROPPED_RESOURCES: 106,
      STRUCTURE_ROAD: 'road', STRUCTURE_CONTAINER: 'container', STRUCTURE_EXTENSION: 'extension', STRUCTURE_SPAWN: 'spawn', STRUCTURE_STORAGE: 'storage',
      TERRAIN_MASK_WALL: 1, TERRAIN_MASK_SWAMP: 2,
    };
    vm.createContext(sandbox);
    vm.runInContext(bundle, sandbox);
    const c = mkCreep({name: 'rh', role: 'remoteHarvester', x: 20, y: 20, body: ['work', 'carry', 'move'], energy: 50, cap: 50, roomName: 'E8N9'});
    c.pos = mkPos(20, 20, 'E8N9');
    src.pos.findInRange = (t, r, opts) => (t === 104 && opts && opts.filter && opts.filter(contSite) ? [contSite] : []);
    const ctx = {mem: {remotes: [{name: 'E8N9', sources: [{id: 'rs1', x: 20, y: 20}], seen: true, lastSeen: 100}]}, creeps: [c], policy: {remoteContainerEnabled: true}};
    sandbox.__c = c; sandbox.__ctx = ctx;
    vm.runInContext('runRemoteWorkers(__ctx)', sandbox);
    assert.equal(c.calls.build.length, 1, '携带能量且脚下有容器工地时应 build');
    assert.equal(c.calls.harvest.length, 0, 'build 当 tick 严禁再 harvest 互吞');

    c.store.energy = 0; c.calls.build.length = 0;
    vm.runInContext('runRemoteWorkers(__ctx)', sandbox);
    assert.equal(c.calls.build.length, 0);
    assert.equal(c.calls.harvest.length, 1, '空背包时正常 harvest');
  });

  it('墓碑/废墟提能优先于远端矿容器并支持路过顺手 pickup', () => {
    const trafficCtx = createTrafficContext();
    const tomb = mkStruct(11, 10, undefined, 80, 0, 't1');
    const c = mkCreep({name: 'h', role: 'hauler', x: 10, y: 10, energy: 0, cap: 100});
    assert.equal(trySlotTake(c, tomb, trafficCtx), 0);
    assert.equal(c.calls.withdraw.length, 1);
    assert.equal(c.calls.withdraw[0], tomb);
    // 同 tick take 槽已占用，不再重复 withdraw/pickup
    const drop = {id: 'd', amount: 50, pos: mkPos(10, 11), resourceType: 'energy'};
    assert.notEqual(trySlotTake(c, drop, trafficCtx), 0);
    assert.equal(c.calls.pickup.length, 0);
  });

  it('computeSpawnDirections 排除墙与不可通行建筑并按目标距离排序；ERR_BUSY 自动回退重试', () => {
    const spawn = {pos: mkPos(20, 20)};
    const room = {
      getTerrain: () => ({get: (x, y) => (x === 20 && y === 19 ? 1 : 0)}),
      find: () => [mkStruct(21, 20, 'extension'), mkStruct(19, 20, 'road')],
    };
    const dirs = computeSpawnDirections(spawn, mkPos(25, 25), room);
    assert.ok(!dirs.includes(1), '正北墙方向不得入选');
    assert.ok(!dirs.includes(3), '正东不可通行扩展不得入选');
    assert.equal(dirs[0], 4, '右下目标 (25,25) 最优迈出方向为 BOTTOM_RIGHT(4)');
    assert.ok(dirs.includes(7), '道路格方向允许通行');

    let calls = 0;
    const sp = {
      spawnCreep(body, name, opts) {
        calls++;
        if (calls === 1) { assert.ok(Array.isArray(opts.directions)); return -4; }
        assert.equal(opts.directions, undefined, '回退重试不得再带 directions');
        return 0;
      },
    };
    const res = spawnWithDirections(sp, ['work', 'move'], 'x1', {memory: {}}, mkPos(25, 25), room);
    assert.equal(res, 0);
    assert.equal(calls, 2);
  });

  it('权重 1079/1101/1104/1106/1108 五种长度在四处接口全部无损兼容，29 基因映射正确', () => {
    assert.equal(GENE_COUNT, 29);
    assert.equal(CFG_GENE_COUNT, 29);
    for (const len of [1079, 1101, 1104, 1106, 1108]) {
      const w = new Array(len).fill(0).map((_, i) => (i < 10 ? 0.01 : 0));
      assert.ok(validateWeights(w, NET), `validateWeights ${len}`);
      assert.doesNotThrow(() => decodeGenome(w, NET), `decodeGenome ${len}`);
      assert.doesNotThrow(() => buildBotBundle(w, {maxTicks: 10}, NET), `buildBotBundle ${len}`);
      const wid = widenWeights(w, NET, NET);
      assert.equal(wid.length, len === 1079 ? 1079 : 1108, `widenWeights ${len} 无损兼容`);
      assert.deepEqual(wid.slice(0, len), w, '同拓扑扩维原权重无损保留');
      const d = decodeGenome(w, NET);
      assert.equal(d.strategyGenes.length, 29);
      if (len <= 1106) {
        assert.equal(d.minerZeroMove, false);
        assert.equal(d.upgraderZeroMove, false);
      }
    }
    assert.throws(() => validateWeights(new Array(1102).fill(0), NET), /mismatch/);
    const w22 = new Array(1101).fill(0).map((_, i) => (i >= 1079 ? i - 1090 : 0));
    const wid = widenWeights(w22, NET, NET);
    assert.equal(wid.length, 1108);
    assert.deepEqual(wid.slice(1079), [...w22.slice(1079), 0, 0, 0, 0, 0, 0, 0]);

    const neu = decodeGenome(new Array(1079).fill(0), NET);
    assert.equal(neu.renewTriggerTTL, Math.round(900 * Math.pow(0.5, 1.8)));
    assert.equal(neu.renewTriggerTTL, 258);
    assert.equal(neu.recycleEnabled, false, 'sigmoid(0)=0.5 不满足严格 >0.5');
    assert.equal(neu.minerZeroMove, false, 'sigmoid(0)=0.5 不满足严格 >0.55');
    assert.equal(neu.upgraderZeroMove, false, 'sigmoid(0)=0.5 不满足严格 >0.55');
    const wOn = new Array(1108).fill(0); wOn[1079 + 26] = 3; wOn[1079 + 27] = 6; wOn[1079 + 28] = 6;
    const dOn = decodeGenome(wOn, NET);
    assert.equal(dOn.recycleEnabled, true);
    assert.equal(dOn.minerZeroMove, true);
    assert.equal(dOn.upgraderZeroMove, true);
  });

  it('续命护栏：不给 CLAIM、迷你淘汰兵、retired 兵续命，遵守 TTL<80 关闭与能量底线', () => {
    const body = ['work', 'work', 'work', 'work', 'work', 'carry', 'move']; // cost 700
    const room = {energyAvailable: 1000, energyCapacityAvailable: 1000};
    const policy = {renewTriggerTTL: 300};
    const good = mkCreep({name: 'g', role: 'upgrader', x: 21, y: 20, body, energy: 0, cap: 100});
    good.ticksToLive = 150;
    const claimer = mkCreep({name: 'cl', role: 'reserver', x: 21, y: 20, body: ['claim', 'move', 'claim', 'move', 'claim', 'move', 'work'], energy: 0, cap: 50});
    claimer.ticksToLive = 100;
    const mini = mkCreep({name: 'm', role: 'harvester', x: 20, y: 21, body: ['work', 'move'], energy: 0, cap: 0});
    mini.ticksToLive = 120;

    let renewed = null;
    const spawn = {pos: mkPos(20, 20), spawning: false, renewCreep(c) { renewed = c; return 0; }};
    assert.equal(tryRenewCreep(spawn, [claimer, mini], policy, room, false, 5), false);
    assert.equal(renewed, null, 'CLAIM 兵与迷你淘汰兵绝不能续命');

    assert.equal(tryRenewCreep(spawn, [good], policy, room, true, 5), false, '本 tick 已启动新兵则让位新兵');
    assert.equal(tryRenewCreep(spawn, [good], policy, room, false, 5), true);
    assert.equal(renewed, good);

    good.memory.retired = true;
    assert.equal(tryRenewCreep(spawn, [good], policy, room, false, 5), false, '已退役兵不续命');
    good.memory.retired = false;
    assert.equal(tryRenewCreep(spawn, [good], {renewTriggerTTL: 70}, room, false, 5), false, 'TTL<80 视为关闭续命');
  });

  it('回收铁栓：绝不误拆在岗主力兵，retired 与终局卸空外矿工兵才允许回收', () => {
    const policy = {recycleEnabled: true};
    const up = mkCreep({name: 'up', role: 'upgrader', x: 21, y: 20, energy: 0, cap: 50});
    const har = mkCreep({name: 'har', role: 'harvester', x: 21, y: 20, energy: 0, cap: 0});
    assert.equal(canRecycleCreep(up, 10000, 5000, policy), false);
    assert.equal(canRecycleCreep(har, 10000, 5000, policy), false);
    assert.equal(canRecycleCreep(har, 10000, 9850, policy), false, '主房非退役矿工终局也不回收');
    assert.equal(canRecycleCreep(up, 10000, 5000, {recycleEnabled: false}), false);

    const rh = mkCreep({name: 'rh', role: 'remoteHarvester', energy: 0, cap: 50});
    assert.equal(canRecycleCreep(rh, 10000, 9820, policy), true, '终局 180t 内已卸空外矿工兵可回收');
    assert.equal(canRecycleCreep(rh, 10000, 9810, policy), false, '未到终局窗口不得回收非退役兵');
    rh.store.energy = 30;
    assert.equal(canRecycleCreep(rh, 10000, 9850, policy), false, '外矿工兵背包有货未卸空不回收');

    const oldMiner = mkCreep({name: 'om', role: 'harvester', x: 21, y: 20, energy: 0, cap: 0});
    oldMiner.memory.retired = true;
    let recycled = null;
    const sp = {recycleCreep(c) { recycled = c; return 0; }};
    const tc = createTrafficContext();
    assert.equal(tryRecycleCreep(sp, up, tc, 10000, 5000, policy), false);
    assert.equal(tryRecycleCreep(sp, oldMiner, tc, 10000, 5000, policy), true);
    assert.equal(recycled, oldMiner);
    const oldMiner2 = mkCreep({name: 'om2', role: 'harvester', x: 20, y: 21, energy: 0, cap: 0});
    oldMiner2.memory.retired = true;
    assert.equal(tryRecycleCreep(sp, oldMiner2, tc, 10000, 5000, policy), false, '每 tick 每母巢最多回收 1 只');
  });

  it('所有 evo/src/*.js 与 evo/config.mjs 行数严格 < 500', () => {
    const dir = resolve(PROJECT_ROOT, 'src');
    const files = [...readdirSync(dir).filter(f => f.endsWith('.js')).map(f => `src/${f}`), 'config.mjs'];
    for (const f of files) {
      const lines = readFileSync(resolve(PROJECT_ROOT, f), 'utf8').split('\n').length;
      assert.ok(lines < 500, `${f} 行数 ${lines} 突破 500 红线`);
    }
  });
});

function makeBundleSandbox(GameGlobal, bundle) {
  const room = {
    name: 'E1S1', controller: {level: 1, progress: 0, progressTotal: 200, pos: mkPos(35, 35)},
    energyAvailable: 300, energyCapacityAvailable: 300,
    getTerrain: () => ({get: () => 0}),
    find: () => [],
  };
  const sb = {
    module: {exports: {}}, console: {log() {}}, Memory: {}, Math, Set, Map, Array, Object, JSON, Number, Boolean, Infinity,
    Game: {time: 1, creeps: {}, spawns: {}, rooms: {E1S1: room}, map: {describeExits: () => ({})}},
    __NET_SPEC: NET, __WEIGHTS: new Array(MLP_COUNT + GENE_COUNT).fill(0), __CFG: {maxTicks: 100, record: false, sampleEvery: 50},
    WORK: 'work', CARRY: 'carry', MOVE: 'move', CLAIM: 'claim', RESOURCE_ENERGY: 'energy',
    OK: 0, ERR_NOT_IN_RANGE: -9, ERR_NO_BODYPART: -12, ERR_FULL: -8, ERR_BUSY: -4,
    FIND_SOURCES: 101, FIND_EXIT: 102, FIND_STRUCTURES: 103, FIND_MY_CONSTRUCTION_SITES: 104, FIND_DROPPED_RESOURCES: 106,
    FIND_TOMBSTONES: 107, FIND_RUINS: 108,
    STRUCTURE_ROAD: 'road', STRUCTURE_CONTAINER: 'container', STRUCTURE_EXTENSION: 'extension', STRUCTURE_SPAWN: 'spawn', STRUCTURE_STORAGE: 'storage',
    CONTROLLER_STRUCTURES: {extension: {1: 0, 2: 5}}, TERRAIN_MASK_WALL: 1, TERRAIN_MASK_SWAMP: 2,
  };
  vm.createContext(sb);
  vm.runInContext(bundle, sb);
  return sb;
}

describe('v3-step3 选址失败冷却与全高墙带回归', () => {
  it('action 8/10 连续放置失败时进入短冷却退出合法集，成功或到期后恢复', () => {
    const legalCooling = getInfraLegalActions(baseInfra({gameTime: 120, nextContTry: 170, nextUcTry: 170}));
    assert.ok(!legalCooling.includes(8), '矿容器选址刚失败不应每 tick 空按');
    assert.ok(!legalCooling.includes(10), '升级容器/仓库选址刚失败不应每 tick 空按');
    assert.ok(legalCooling.includes(7), '扩展不受容器冷却影响');
    const legalReady = getInfraLegalActions(baseInfra({gameTime: 170, nextContTry: 170, nextUcTry: 170}));
    assert.ok(legalReady.includes(8) && legalReady.includes(10), '冷却到期立即恢复');

    const room = {createConstructionSite: () => -1, getTerrain: () => ({get: () => 0})};
    const mem = {nextContTry: 0, spawnsByAction: new Array(15).fill(0)};
    globalThis.isContainerSpotSafe = () => true;
    try {
      executeInfraAction(8, {
        room, spawn: {pos: {x: 25, y: 25}}, ctrl: null, sources: [{pos: {x: 10, y: 10}}], allStructures: [],
        sites: [], extCount: 0, extSiteCount: 0, roads: [], sourceContainers: [], mem, policy: {},
        rcl: 2, energyAvail: 300, energyCap: 300, now: 100, cfg: {record: false},
      });
    } finally { delete globalThis.isContainerSpotSafe; }
    assert.ok(mem.nextContTry >= 150, 'executeInfraAction(8) 放置失败必须写入 nextContTry 冷却');
  });
});

import {
  resolveCarriedElites,
  buildNewcomerEvalList,
  selectNewcomerPromotions,
  finalizeGenerationRanked,
  pickNextCarriedElites,
} from '../src/selection.js';

describe('v3-step3 进化器赛制修复：精英确定性直通 + 纯新人满额海选晋级', () => {
  const META = {world: '3x3', maxTicks: 10000, trainSeeds: [3, 2, 7]};
  const rankTwo = (arr) => arr.slice().sort((a, b) => {
    if ((a.stage ?? 1) !== (b.stage ?? 1)) return (b.stage ?? 1) - (a.stage ?? 1);
    return b.meanScore - a.meanScore;
  });

  function mkCarried(n = 4) {
    return Array.from({length: n}, (_, i) => ({
      weights: [1000 + i, i + 1], stage: 2, meanScore: 20000 + i * 1000, meanCumProgress: 18000,
      runs: [{seed: 3, score: 20000}], maxRcl: 2,
    }));
  }

  it('红线 1：Stage 1 垫底的慢热长线精英直通合并后仍稳居 ranked[0]，跨代最高单调不降', () => {
    // 慢热长线精英 10k 均分 50,000 最高，若重跑 Stage 1 只有 3,400t 分数 100 会垫底
    const slowElite = {weights: [999, 1], stage: 2, meanScore: 50000, meanCumProgress: 48000, runs: [{seed: 3, score: 50000}]};
    const others = mkCarried(3);
    const carriedInput = [slowElite, ...others];
    const pop = [slowElite.weights, ...others.map(o => o.weights), ...Array.from({length: 16}, (_, i) => [2000 + i, i])];

    const carried = resolveCarriedElites({pop, elites: 4, carriedElites: carriedInput, carriedMeta: META, currentMeta: META});
    assert.ok(carried && carried.length === 4, '有效精英缓存应命中直通');
    const newcomers = buildNewcomerEvalList(pop, carried);
    assert.equal(newcomers.length, 16, '只有 16 个新人进入 Stage 1');

    const s1Scored = newcomers.map((n, i) => ({weights: n.weights, stage: 1, meanScore: 10000 - i * 100, meanCumProgress: 5000, runs: []}));
    const {promoted, eliminated} = selectNewcomerPromotions(s1Scored, 6);
    assert.equal(promoted.length, 6);
    assert.equal(eliminated.length, 10);
    assert.ok(promoted.every(p => newcomers.some(n => n.weights === p.weights)), '晋级者 100% 纯新人');

    const s2Scored = promoted.map((p, i) => ({...p, stage: 2, meanScore: 30000 - i * 500, meanCumProgress: 25000, runs: [{seed: 3, score: 30000}]}));
    const ranked = finalizeGenerationRanked({carried, fullHorizonScored: s2Scored, stage1Eliminated: eliminated, rankTwoStage: rankTwo});
    assert.equal(ranked[0].weights, slowElite.weights, '慢热长线精英必须凭 10k 真实均分稳居 ranked[0]');
    assert.equal(ranked[0].meanScore, 50000);
    assert.equal(ranked[0].stage, 2);
    assert.ok(ranked.findIndex(r => r.meanScore === 50000) === 0);
    const st2Count = ranked.filter(r => r.stage === 2).length;
    assert.equal(st2Count, 4 + 6, 'stage===2 共 4 老精英 + 6 新决赛选手');
    ranked.forEach((r, i) => assert.equal(r.idx, i, 'idx 重新干净赋值'));
  });

  it('红线 2：pop=20/elites=4/keep=6 时 Stage1 仅 16 新人、Stage2 仅 6 新人满额进决赛，nextPop 与缓存一一对应', () => {
    const carried = mkCarried(4);
    const pop = [...carried.map(c => c.weights), ...Array.from({length: 16}, (_, i) => [5000 + i, i * 2])];
    const evalCalls = {s1: 0, s2: 0};

    const matched = resolveCarriedElites({pop, elites: 4, carriedElites: carried, carriedMeta: META, currentMeta: META});
    const newcomers = buildNewcomerEvalList(pop, matched);
    assert.equal(newcomers.length, 16);

    // 模拟真实两段式执行对 evaluator 的调用次数
    const s1Runs = newcomers.map(n => { evalCalls.s1 += META.trainSeeds.length; return {weights: n.weights, stage: 1, meanScore: 1000 + (n.weights[0] - 5000) * 10, runs: []}; });
    const {promoted, eliminated} = selectNewcomerPromotions(s1Runs.sort((a, b) => b.meanScore - a.meanScore), 6);
    evalCalls.s2 += promoted.length * META.trainSeeds.length;
    assert.equal(evalCalls.s1, 16 * 3, 'Stage 1 只跑 16×3=48 局新人');
    assert.equal(evalCalls.s2, 6 * 3, 'Stage 2 只跑 6×3=18 局新人，老精英零重复评测');
    assert.equal(promoted.length, 6);

    const s2Scored = promoted.map((p, i) => ({...p, stage: 2, meanScore: 25000 - i * 1000, runs: [{seed: 3, score: 25000}]}));
    const ranked = finalizeGenerationRanked({carried: matched, fullHorizonScored: s2Scored, stage1Eliminated: eliminated, rankTwoStage: rankTwo});
    assert.equal(ranked.filter(r => r.stage === 2).length, 10);

    const nextCarried = pickNextCarriedElites(ranked, 4);
    assert.equal(nextCarried.length, 4);
    const nextPop = nextCarried.map(e => e.weights.slice());
    assert.deepEqual(nextPop.map(w => w[0]), nextCarried.map(e => e.weights[0]), 'nextPop 精英前缀与缓存严格同序对应');
    // 下代再用 nextPop + nextCarried 可继续命中缓存
    const nextMatched = resolveCarriedElites({pop: [...nextPop, ...pop.slice(4)], elites: 4, carriedElites: nextCarried, carriedMeta: META, currentMeta: META});
    assert.ok(nextMatched && nextMatched.length === 4);

    // 非两段式全量直跑同样跳过老精英重复评测
    const nonTsNewcomers = buildNewcomerEvalList(pop, matched);
    assert.equal(nonTsNewcomers.length, 16);
  });

  it('红线 3：旧 checkpoint 缺 carriedElites 或 meta/权重不匹配时优雅降级全量重评不报错', () => {
    const pop = Array.from({length: 20}, (_, i) => [i + 1, i]);
    for (const bad of [undefined, null, [], [1, 2]]) {
      const res = resolveCarriedElites({pop, elites: 4, carriedElites: bad, carriedMeta: META, currentMeta: META});
      assert.equal(res, null);
      assert.equal(buildNewcomerEvalList(pop, res).length, 20, '降级后 20 人全量评测');
    }
    // meta 不匹配回退
    const car = mkCarried(4);
    const popMatch = [...car.map(c => c.weights), ...pop];
    assert.equal(resolveCarriedElites({pop: popMatch, elites: 4, carriedElites: car, carriedMeta: {...META, maxTicks: 15000}, currentMeta: META}), null);
    assert.equal(resolveCarriedElites({pop: popMatch, elites: 4, carriedElites: car, carriedMeta: META, currentMeta: {...META, world: '2x2'}}), null);
    assert.equal(resolveCarriedElites({pop: popMatch, elites: 4, carriedElites: car, carriedMeta: META, currentMeta: {...META, trainSeeds: [3, 2, 8]}}), null);
    // 权重顺序错位也回退，绝不张冠李戴
    const wrongOrderPop = [...popMatch.slice(0, 4).reverse(), ...popMatch.slice(4)];
    assert.equal(resolveCarriedElites({pop: wrongOrderPop, elites: 4, carriedElites: car, carriedMeta: META, currentMeta: META}), null);
  });
});
