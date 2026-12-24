import {describe, it} from 'node:test';
import assert from 'node:assert/strict';
import {chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import vm from 'node:vm';
import {buildBotBundle, GENE_COUNT, NET, netWeightCount, PROJECT_ROOT} from '../config.mjs';
import {
  buildBodyFromRecipe,
  canSpawnZeroMove,
  decodeGenome,
  ensureBootstrapBody,
  geneBodyCost,
  genePartCount,
} from '../src/genome.js';
import {describeTrainMetaMismatch, validateWeights, widenWeights} from '../src/checkpoint.js';
import {resolveCarriedElites} from '../src/selection.js';

const MLP_COUNT = netWeightCount(NET);
const EVOLVE_SCRIPT = resolve(PROJECT_ROOT, 'scripts/evolve.mjs');

function stripMod(src) {
  return src
    .replace(/^module\.exports\s*=\s*\{[\s\S]*?\};?\s*$/gm, '')
    .replace(/^export\s+\{[\s\S]*?\};?\s*$/gm, '');
}

function loadPullRuntime(gameTime = 10, terrainFn = () => 0, structs = [], sources = []) {
  const room = {
    name: 'E1S1',
    getTerrain: () => ({get: terrainFn}),
    find(type) {
      if (type === 101) return sources;
      if (type === 103) return structs;
      return [];
    },
  };
  const Game = {time: gameTime, rooms: {E1S1: room}, creeps: {}};
  const sandbox = {
    Game, Math, Set, Map, WeakMap, Array, Object, JSON, Number, Boolean, String, Infinity,
    WORK: 'work', CARRY: 'carry', MOVE: 'move', CLAIM: 'claim', RESOURCE_ENERGY: 'energy',
    OK: 0, ERR_NOT_IN_RANGE: -9, ERR_BUSY: -4,
    FIND_SOURCES: 101, FIND_STRUCTURES: 103,
    STRUCTURE_ROAD: 'road', STRUCTURE_CONTAINER: 'container', STRUCTURE_RAMPART: 'rampart',
    TERRAIN_MASK_WALL: 1, TERRAIN_MASK_SWAMP: 2,
    RoomPosition: class RoomPosition { constructor(x, y, roomName) { this.x = x; this.y = y; this.roomName = roomName; } },
    PathFinder: {
      CostMatrix: class CostMatrix { constructor() { this.m = new Map(); } set(x, y, v) { this.m.set(x + ',' + y, v); } get(x, y) { return this.m.get(x + ',' + y) || 0; } },
      search: () => ({path: []}),
    },
    console,
  };
  vm.createContext(sandbox);
  for (const rel of ['src/genome.js', 'src/traffic.js', 'src/energy-flow.js', 'src/pull-tug.js']) {
    vm.runInContext(stripMod(readFileSync(resolve(PROJECT_ROOT, rel), 'utf8')), sandbox, {filename: rel});
  }
  return {sandbox, room, Game};
}

function mkCreep({id, name, role, x, y, body, energy = 0, cap = 0, fatigue = 0, memory = {}, room}) {
  const intents = {moves: [], pulls: []};
  const c = {
    id: id || name,
    name: name || id,
    spawning: false,
    fatigue,
    room,
    pos: {x, y, roomName: room ? room.name : 'E1S1'},
    body: body.map(t => ({type: t, hits: 100})),
    store: {
      energy,
      getUsedCapacity: () => energy,
      getFreeCapacity: () => Math.max(0, cap - energy),
      getCapacity: () => cap,
    },
    memory: {role, ...memory},
    intents,
    move(arg) { intents.moves.push(arg); return 0; },
    pull(target) { intents.pulls.push(target.name || target.id); return 0; },
  };
  return c;
}

function makeMockKrebs(dir) {
  const p = join(dir, 'mock-krebs.mjs');
  writeFileSync(p, `#!/usr/bin/env node
const args = process.argv.slice(2);
const ticks = Number(args[args.indexOf('--ticks') + 1] || 100);
const seed = Number(args[args.indexOf('--seed') + 1] || 1);
const score = 12345;
console.log('EVO_END:' + JSON.stringify({
  tick: ticks, rcl: 2, progress: 500, progressTotal: 45000, cumProgress: 700,
  score, rcl2Tick: 50, rcl3Tick: null, rcl4Tick: null, rcl5Tick: null,
  ext: 0, extPlaced: 0, containers: 0, sourceContainers: 0, upgradeContainer: 0,
  hasStorage: 0, roadsBuilt: 0, roadPlanLen: 0, swampRatio: 0, remotesActive: 0,
  remoteEnergyDelivered: 0, damagedRatio: 0, sites: 0, creeps: 2, roleCounts: {},
  spawnsByAction: [], actionTicks: [], totalSpawned: 2, policyInfo: null,
}));
`);
  chmodSync(p, 0o755);
  return p;
}

describe('反例 1：0 搬运工/开局期与供能缺失护栏，杜绝 0-MOVE 死锁', () => {
  it('minerZeroMove/upgraderZeroMove 在 g=0 时严格 false，g=+6 时仅满足前置护栏才允许 0-MOVE', () => {
    const neu = decodeGenome(new Array(MLP_COUNT + GENE_COUNT).fill(0), NET);
    assert.equal(neu.minerZeroMove, false);
    assert.equal(neu.upgraderZeroMove, false);

    const wMax = new Array(MLP_COUNT + GENE_COUNT).fill(0);
    wMax[MLP_COUNT + 27] = 6;
    wMax[MLP_COUNT + 28] = 6;
    const pol = decodeGenome(wMax, NET);
    assert.equal(pol.minerZeroMove, true);
    assert.equal(pol.upgraderZeroMove, true);

    assert.equal(canSpawnZeroMove('harvester', pol, {activeHaulerCount: 0, localWorkers: 3}), false);
    assert.equal(canSpawnZeroMove('harvester', pol, {activeHaulerCount: 1, localWorkers: 1}), false);
    assert.equal(canSpawnZeroMove('harvester', pol, {activeHaulerCount: 1, localWorkers: 2, isBootstrap: true}), false);
    assert.equal(canSpawnZeroMove('harvester', pol, {activeHaulerCount: 1, localWorkers: 2}), true);
    assert.equal(canSpawnZeroMove('remoteHarvester', pol, {activeHaulerCount: 5, localWorkers: 5}), false);
    assert.equal(canSpawnZeroMove('builder', pol, {activeHaulerCount: 5, localWorkers: 5, hasUpgradeSupply: true}), false);
    assert.equal(canSpawnZeroMove('upgrader', pol, {activeHaulerCount: 1, localWorkers: 2, hasUpgradeSupply: false}), false);
    assert.equal(canSpawnZeroMove('upgrader', pol, {activeHaulerCount: 1, localWorkers: 2, hasUpgradeSupply: true}), true);

    const zmMiner = buildBodyFromRecipe('harvester', 550, {workBias: 0.6, carryBias: -0.6, spawnBudgetRatio: 1}, {allowZeroMove: true});
    assert.equal(genePartCount(zmMiner, 'move'), 0);
    assert.ok(genePartCount(zmMiner, 'work') >= 5);
    assert.ok(geneBodyCost(zmMiner) <= 550);

    const zmRemote = buildBodyFromRecipe('remoteHarvester', 550, {workBias: 0.6, carryBias: -0.6, spawnBudgetRatio: 1}, {allowZeroMove: true});
    assert.ok(genePartCount(zmRemote, 'move') >= 1, 'remoteHarvester 绝不能 0-MOVE');

    const zmUp = buildBodyFromRecipe('upgrader', 1050, {workBias: 0, carryBias: -1, spawnBudgetRatio: 1}, {allowZeroMove: true});
    assert.equal(genePartCount(zmUp, 'move'), 0);
    assert.ok(genePartCount(zmUp, 'carry') >= 1);
    assert.ok(geneBodyCost(zmUp) <= 1050);

    const zmBuilder = buildBodyFromRecipe('builder', 550, {spawnBudgetRatio: 1}, {allowZeroMove: true});
    assert.ok(genePartCount(zmBuilder, 'move') >= 1, 'builder 绝不能 0-MOVE');

    // ensureBootstrapBody 在搬运工全灭时强制救回至少 1 MOVE
    const rescued5W = ensureBootstrapBody(['work', 'work', 'work', 'work', 'work'], 500, {haulerCount: 0, carrierCount: 0, unfilledCount: 1});
    assert.ok(genePartCount(rescued5W, 'move') >= 1);
    assert.ok(geneBodyCost(rescued5W) <= 500);
    const rescuedCarry = ensureBootstrapBody(['work', 'work', 'work', 'work', 'work'], 550, {haulerCount: 0, carrierCount: 0, unfilledCount: 1});
    assert.ok(genePartCount(rescuedCarry, 'move') >= 1);
    assert.ok(genePartCount(rescuedCarry, 'carry') >= 1);
    assert.ok(geneBodyCost(rescuedCarry) <= 550);
  });

  it('真实打包单文件运行时不含 import/export 且通过 vm.Script 校验', () => {
    const w = new Array(MLP_COUNT + GENE_COUNT).fill(0);
    w[MLP_COUNT + 27] = 6;
    const bundle = buildBotBundle(w, {maxTicks: 100}, NET);
    assert.doesNotMatch(bundle, /^(import|export)\s/m);
    assert.doesNotThrow(() => new vm.Script(bundle, {filename: 'bundle.js'}));
    assert.ok(bundle.includes('function runPullCoordination'));
  });
});

describe('反例 2：1 格宽窄矿口原子互换精准落位，且车头不被困死', () => {
  it('矿位旁唯一可站格被车头占住时执行互换 pull(passenger)+move(tug)，下 tick 立即解绑', () => {
    const src = {pos: {x: 10, y: 10}};
    // 只有 (11,10) 与矿相邻且可走；(12,10) 是走廊入口；其余围绕 (11,10) 全是墙
    const isWall = (x, y) => {
      if (x === 10 && y === 10) return 0; // source itself handled by srcSet
      if ((x === 11 && y === 10) || (x === 12 && y === 10) || (x === 13 && y === 10)) return 0;
      return 1;
    };
    const {sandbox, room, Game} = loadPullRuntime(10, isWall, [], [src]);
    const tug = mkCreep({id: 'tug1', name: 'h0', role: 'hauler', x: 11, y: 10, body: ['carry', 'move', 'move'], cap: 50, room});
    const miner = mkCreep({id: 'm1', name: 'm0', role: 'harvester', x: 12, y: 10, body: ['work', 'work', 'work', 'work', 'work'], memory: {si: 0}, room});
    Game.creeps = {h0: tug, m0: miner};

    const ctx = {
      homeRoomName: 'E1S1', homeRoom: room, spawn: {pos: {x: 20, y: 20}}, mem: {},
      creeps: [tug, miner], sources: [src], unfilled: [], haulerCount: 1, policy: {},
    };
    const tc = sandbox.createTrafficContext(ctx.creeps);
    const res = sandbox.runPullCoordination(ctx, tc);
    assert.ok(res.tugs.has('tug1'));
    assert.equal(tug.memory.pullId, 'm1');
    assert.equal(miner.memory.tugId, 'tug1');

    const flushed = sandbox.flushTraffic(tc);
    assert.equal(flushed.length, 1);
    assert.deepEqual(tug.intents.moves, [3]); // dir East: (11,10) -> (12,10) swap with miner
    assert.deepEqual(tug.intents.pulls, ['m0']);
    assert.equal(miner.intents.moves[0], tug); // miner.move(tug)

    // 模拟 engine 执行 swap 后的下一 tick
    tug.pos = {x: 12, y: 10, roomName: 'E1S1'};
    miner.pos = {x: 11, y: 10, roomName: 'E1S1'};
    Game.time = 11;
    const tc2 = sandbox.createTrafficContext(ctx.creeps);
    sandbox.runPullCoordination(ctx, tc2);
    assert.equal(tug.memory.pullId, undefined, '矿工落位后车头立即解绑');
    assert.equal(miner.memory.tugId, undefined, '矿工落位后车厢立即解绑');
  });

  it('有空余非矿位相邻格时，优先切出到空位拉矿工进矿位而非原地互换', () => {
    const src = {pos: {x: 10, y: 10}};
    const {sandbox, room, Game} = loadPullRuntime(10, () => 0, [], [src]);
    const tug = mkCreep({id: 'tug1', name: 'h0', role: 'hauler', x: 11, y: 10, body: ['carry', 'move', 'move'], cap: 50, room});
    const miner = mkCreep({id: 'm1', name: 'm0', role: 'harvester', x: 12, y: 10, body: ['work', 'work'], memory: {si: 0}, room});
    Game.creeps = {h0: tug, m0: miner};
    const ctx = {
      homeRoomName: 'E1S1', homeRoom: room, spawn: {pos: {x: 20, y: 20}}, mem: {},
      creeps: [tug, miner], sources: [src], unfilled: [], haulerCount: 1, policy: {},
    };
    const tc = sandbox.createTrafficContext(ctx.creeps);
    sandbox.runPullCoordination(ctx, tc);
    const out = sandbox.flushTraffic(tc);
    assert.equal(out.length, 1);
    assert.ok(!(out[0].to.x === 12 && out[0].to.y === 10), '有自由邻格时不应原地互换');
    assert.ok(Math.max(Math.abs(out[0].to.x - 10), Math.abs(out[0].to.y - 10)) > 1, '优先切到非矿位格保留空矿口');
    assert.deepEqual(tug.intents.pulls, ['m0']);
    assert.equal(miner.intents.moves[0], tug);
  });
});

describe('反例 3：27 基因旧权重（1106）--warm-start 与 --resume 无损扩维与缓存失效', () => {
  it('describeTrainMetaMismatch 与 resolveCarriedElites 检出 geneCount 变更', () => {
    const a = {world: '3x3', maxTicks: 1000, trainSeeds: [3, 2, 7], geneCount: 27};
    const b = {world: '3x3', maxTicks: 1000, trainSeeds: [3, 2, 7], geneCount: 29};
    assert.match(describeTrainMetaMismatch(a, b), /geneCount 27 -> 29/);
    assert.equal(resolveCarriedElites({
      pop: [[1, 2]], elites: 1,
      carriedElites: [{weights: [1, 2], stage: 2, meanScore: 100, runs: []}],
      carriedMeta: a, currentMeta: b,
    }), null);
    assert.ok(validateWeights(new Array(1106).fill(0), NET));
    assert.equal(widenWeights(new Array(1106).fill(0.5), NET, NET).length, 1108);
  });

  it('CLI 端到端：--resume 与 --warm-start 读取 1106 旧断点/冠军自动扩到 1108 且触发旧精英重评', () => {
    const dir = mkdtempSync(join(tmpdir(), 'evo-29gene-'));
    try {
      const mock = makeMockKrebs(dir);
      const oldLen = MLP_COUNT + 27;
      const oldPop = [
        Array.from({length: oldLen}, (_, i) => (i >= MLP_COUNT ? 0.25 : 0.01)),
        Array.from({length: oldLen}, (_, i) => (i >= MLP_COUNT ? -0.25 : -0.01)),
      ];
      const ckpt27 = {
        version: 2, kind: 'population-checkpoint', generation: 3, topology: NET, world: '3x3', maxTicks: 100,
        trainSeeds: [3], stage1Ticks: 0, stage1Keep: 2,
        config: {world: '3x3', generations: 4, population: 2, elites: 1, immigrants: 0, rngSeed: 7, stage1Ticks: 0, stage1Keep: 2},
        rngState: 99, population: oldPop,
        globalBest: {gen: 3, meanScore: 999999, weights: oldPop[0]},
        lastBestScore: 999999,
        carriedElites: [{idx: 0, weights: oldPop[0], stage: 2, ticksEvaluated: 100, meanScore: 999999, runs: [{seed: 3, score: 999999}]}],
        carriedMeta: {world: '3x3', maxTicks: 100, trainSeeds: [3]},
        history: [{gen: 1, bestScore: 100}, {gen: 2, bestScore: 200}, {gen: 3, bestScore: 300}],
      };
      const ckptPath = join(dir, 'ckpt27.json');
      const outR = join(dir, 'out-resume.json');
      const ckptOutR = join(dir, 'ckpt-out-resume.json');
      writeFileSync(ckptPath, JSON.stringify(ckpt27));

      const r1 = spawnSync('node', [
        EVOLVE_SCRIPT, '--resume', ckptPath, '--gens', '4', '--no-world-cache',
        '--out', outR, '--checkpoint-out', ckptOutR,
      ], {env: {...process.env, KREBS_BIN: mock}, encoding: 'utf8'});
      assert.equal(r1.status, 0, r1.stderr);
      assert.match(r1.stdout, /续训种群策略基因扩维：2\/2 个个体由旧长度 \[1106\] 尾部补 0 对齐至 1108/);
      assert.match(r1.stdout, /基因长度\/版本变更/);
      const resCkpt = JSON.parse(readFileSync(ckptOutR, 'utf8'));
      assert.equal(resCkpt.generation, 4);
      assert.equal(resCkpt.geneCount, 29);
      assert.equal(resCkpt.history.length, 4, '保留历史曲线并追加第 4 代');
      assert.ok(resCkpt.population.every(w => w.length === MLP_COUNT + 29));
      assert.deepEqual(resCkpt.population[0].slice(MLP_COUNT + 27), [0, 0], '续训后精英尾补的 28/29 基因初始化为 0');
      const resOut = JSON.parse(readFileSync(outR, 'utf8'));
      assert.equal(resOut.best.weights.length, MLP_COUNT + 29);
      assert.deepEqual(resOut.best.weights.slice(MLP_COUNT + 27), [0, 0]);
      assert.equal(resOut.best.meanScore, 12345, '旧 999999 分 globalBest 必须被失效重评');

      // 非法长度（1102）和超长（1110）必须明确报错拒绝，不能静默截断或放行
      for (const badLen of [MLP_COUNT + 23, MLP_COUNT + 31]) {
        const badCkpt = {...ckpt27, population: [new Array(badLen).fill(0), new Array(badLen).fill(0)]};
        const badPath = join(dir, `ckpt-bad-${badLen}.json`);
        writeFileSync(badPath, JSON.stringify(badCkpt));
        const rBad = spawnSync('node', [
          EVOLVE_SCRIPT, '--resume', badPath, '--gens', '4', '--no-world-cache',
          '--out', join(dir, `out-bad-${badLen}.json`), '--checkpoint-out', join(dir, `ck-bad-${badLen}.json`),
        ], {env: {...process.env, KREBS_BIN: mock}, encoding: 'utf8'});
        assert.notEqual(rBad.status, 0, `非法/超长断点 len=${badLen} 必须非零退出`);
        assert.match(rBad.stderr, /Invalid resume checkpoint population\[0\].*mismatch/i);
      }

      const wsPath = join(dir, 'champ27.json');
      const outW = join(dir, 'out-ws.json');
      const ckptOutW = join(dir, 'ckpt-out-ws.json');
      writeFileSync(wsPath, JSON.stringify({name: 'old27', topology: NET, weights: oldPop[0]}));
      const r2 = spawnSync('node', [
        EVOLVE_SCRIPT, '--warm-start', wsPath, '--seeds', '3', '--pop', '2', '--gens', '1',
        '--ticks', '100', '--stage1-ticks', '0', '--no-world-cache',
        '--out', outW, '--checkpoint-out', ckptOutW,
      ], {env: {...process.env, KREBS_BIN: mock}, encoding: 'utf8'});
      assert.equal(r2.status, 0, r2.stderr);
      assert.match(r2.stdout, /策略基因扩维 27 -> 29/);
      const wsOut = JSON.parse(readFileSync(outW, 'utf8'));
      assert.equal(wsOut.meta.geneCount, 29);
      assert.equal(wsOut.best.weights.length, MLP_COUNT + 29);
      assert.deepEqual(wsOut.best.weights.slice(MLP_COUNT + 27), [0, 0]);
    } finally {
      rmSync(dir, {recursive: true, force: true});
    }
  });
});

describe('反例 4：疲劳等待不解绑、死亡/到达/孤儿绑定清理、救命搬运工护栏与交通防覆盖', () => {
  it('tug fatigue>0 时保持绑定并锁住双兵，不发无效 move；车厢死亡后立即清理 pullId', () => {
    const src = {pos: {x: 10, y: 10}};
    const {sandbox, room, Game} = loadPullRuntime(10, () => 0, [], [src]);
    const tug = mkCreep({id: 'tug1', name: 'h0', role: 'hauler', x: 15, y: 10, fatigue: 6, body: ['carry', 'move'], cap: 50, memory: {pullId: 'm1'}, room});
    const miner = mkCreep({id: 'm1', name: 'm0', role: 'harvester', x: 16, y: 10, body: ['work', 'work', 'work'], memory: {si: 0, tugId: 'tug1'}, room});
    Game.creeps = {h0: tug, m0: miner};
    const ctx = {homeRoomName: 'E1S1', homeRoom: room, spawn: {pos: {x: 25, y: 25}}, mem: {}, creeps: [tug, miner], sources: [src], unfilled: [], haulerCount: 1, policy: {}};
    const tc = sandbox.createTrafficContext(ctx.creeps);
    const res = sandbox.runPullCoordination(ctx, tc);
    assert.equal(tug.memory.pullId, 'm1', '疲劳等待期间绝不误解绑');
    assert.equal(miner.memory.tugId, 'tug1');
    assert.ok(res.tugs.has('tug1'));
    assert.equal(sandbox.requestMoveTo(tug, {x: 20, y: 20}, 1, tc), false, 'pullLocked 阻止普通移动覆盖');
    assert.equal(sandbox.flushTraffic(tc).length, 0);

    // 车厢死亡 -> 下 tick 立即清除 pullId
    Game.creeps = {h0: tug};
    ctx.creeps = [tug];
    const tc2 = sandbox.createTrafficContext(ctx.creeps);
    sandbox.runPullCoordination(ctx, tc2);
    assert.equal(tug.memory.pullId, undefined);
    assert.equal(tug.memory.pullStuck, undefined);

    // 孤儿 tugId -> 立即清理
    const orphan = mkCreep({id: 'o1', name: 'o0', role: 'harvester', x: 16, y: 10, body: ['work'], memory: {tugId: 'dead-tug'}, room});
    ctx.creeps = [orphan];
    sandbox.runPullCoordination(ctx, sandbox.createTrafficContext(ctx.creeps));
    assert.equal(orphan.memory.tugId, undefined);
  });

  it('能量告急且唯一搬运工救命时不抢车头，但 0-MOVE 堵母巢门口时优先拖走', () => {
    const src = {pos: {x: 10, y: 10}};
    const spawn = {pos: {x: 20, y: 20}};
    const {sandbox, room, Game} = loadPullRuntime(10, () => 0, [], [src]);
    const tug = mkCreep({id: 'tug1', name: 'h0', role: 'hauler', x: 19, y: 20, body: ['carry', 'move'], energy: 50, cap: 50, memory: {w: true}, room});
    const farCarriage = mkCreep({id: 'm1', name: 'm0', role: 'harvester', x: 16, y: 16, body: ['work', 'work'], memory: {si: 0}, room});
    Game.creeps = {h0: tug, m0: farCarriage};
    const ctx = {
      homeRoomName: 'E1S1', homeRoom: room, spawn, mem: {}, creeps: [tug, farCarriage], sources: [src],
      unfilled: [spawn], haulerCount: 1, homeEnergyAvailable: 50, homeEnergyCapacity: 300, policy: {spawnReserveRatio: 0.5},
    };
    sandbox.runPullCoordination(ctx, sandbox.createTrafficContext(ctx.creeps));
    assert.equal(tug.memory.pullId, undefined, '能量告急时不得强行抢走远端非堵门车厢的救命搬运工');

    // 堵在母巢 1 格门口 -> 必须立即拖拽腾出母巢出口
    farCarriage.pos = {x: 20, y: 21, roomName: 'E1S1'};
    sandbox.runPullCoordination(ctx, sandbox.createTrafficContext(ctx.creeps));
    assert.equal(tug.memory.pullId, 'm1', '0-MOVE 堵母巢门口时允许立即拖走');
  });

  it('retired 的 0-MOVE 矿工会被拉回母巢回收，不卡死在矿口', () => {
    const src = {pos: {x: 10, y: 10}};
    const spawn = {pos: {x: 20, y: 20}};
    const {sandbox, room, Game} = loadPullRuntime(10, () => 0, [], [src]);
    const tug = mkCreep({id: 'tug1', name: 'h0', role: 'hauler', x: 12, y: 10, body: ['carry', 'move'], cap: 50, room});
    const retired = mkCreep({id: 'm1', name: 'm0', role: 'harvester', x: 11, y: 10, body: ['work', 'work'], memory: {si: 0, retired: true}, room});
    Game.creeps = {h0: tug, m0: retired};
    const ctx = {homeRoomName: 'E1S1', homeRoom: room, spawn, mem: {}, creeps: [tug, retired], sources: [src], unfilled: [], haulerCount: 1, policy: {}};
    const tc = sandbox.createTrafficContext(ctx.creeps);
    const goal = sandbox.ptPickGoal(retired, ctx, tc);
    assert.deepEqual(goal.pos, spawn.pos);
    sandbox.runPullCoordination(ctx, tc);
    assert.equal(tug.memory.pullId, 'm1');
  });
});
