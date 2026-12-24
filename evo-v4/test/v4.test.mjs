import test from 'node:test';
import assert from 'node:assert/strict';
import {readdirSync, readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {
  TOTAL_WEIGHTS,
  buildBotBundle,
  computeFitness,
  computeScore,
  createRng,
  randomWeights,
} from '../config.mjs';
import {composeContinuousBody, decodeGenomeV4, formatBodyRecipe} from '../src/genome-v4.js';
import {createTrafficContext, flushTraffic, requestMoveTo} from '../src/physics-v4.js';
import {executeTugStep} from '../src/tug-v4.js';
import {makeSafetyChecker} from '../src/safety-v4.js';
import {recordHeatMap, selectHeatRoadTiles, selectSpatialPlacement} from '../src/infra-v4.js';
import {runCreepHandSlots, v4CreepStats} from '../src/hands-v4.js';

function makeStore(energy, cap) {
  let cur = energy;
  return {
    get energy() { return cur; },
    getUsedCapacity() { return cur; },
    getFreeCapacity() { return Math.max(0, cap - cur); },
    getCapacity() { return cap; },
    _add(d) { cur = Math.max(0, Math.min(cap, cur + d)); },
  };
}

function makeRoom(terrainFn, structs = [], sources = []) {
  return {
    name: 'W1N1',
    getTerrain: () => ({get: (x, y) => terrainFn(x, y)}),
    find: (type) => {
      if (type === 'sources') return sources;
      if (type === 'structs') return structs;
      return [];
    },
  };
}

test('zero-role purity across all evo-v4/src files and parameter budget', () => {
  assert.ok(TOTAL_WEIGHTS >= 800 && TOTAL_WEIGHTS <= 950, `Expected 800..950 weights, got ${TOTAL_WEIGHTS}`);
  const srcDir = resolve(import.meta.dirname, '../src');
  const forbidden = [
    'harvester', 'hauler', 'upgrader', 'builder',
    'remoteHarvester', 'remoteHauler', 'reserver', 'memory.role',
  ];
  for (const file of readdirSync(srcDir).filter(f => f.endsWith('.js'))) {
    const content = readFileSync(resolve(srcDir, file), 'utf8');
    for (const term of forbidden) {
      const re = new RegExp(term.replace('.', '\\.'), 'i');
      assert.equal(re.test(content), false, `Forbidden term "${term}" found in src/${file}`);
    }
  }
});

test('survival floor vs unrestricted ReLU body assembly', () => {
  // Emergency floor when hasSelfMobileHelper === false: ignores negative spawnDrive & missing MOVE
  const emergency = composeContinuousBody([-5, 1.0, -5.0, -5.0, 10], 300, 300, false);
  assert.equal(emergency.action, 'spawn');
  assert.equal(emergency.emergency, true);
  assert.ok(emergency.body.includes('work'));
  assert.ok(emergency.body.includes('carry'));
  assert.ok(emergency.body.includes('move'));
  assert.ok(emergency.cost <= 300);

  // Small cap (< 200) emergency floor: MOVE + CARRY
  const tiny = composeContinuousBody([-5, -5, -5, -5, 10], 100, 150, false);
  assert.equal(tiny.action, 'spawn');
  assert.equal(formatBodyRecipe(tiny.body), '1C1M');

  // Once a self-mobile helper exists, exact 0-MOVE / 0-WORK / 0-CARRY bodies are allowed
  const pureWork = composeContinuousBody([1, 1.5, -2.0, -2.0, 10], 300, 300, true);
  assert.equal(pureWork.action, 'spawn');
  assert.equal(pureWork.body.includes('move'), false);
  assert.equal(pureWork.body.includes('carry'), false);
  assert.equal(formatBodyRecipe(pureWork.body), '3W');

  const pureCarryMove = composeContinuousBody([1, -2.0, 0.5, 0.5, 10], 300, 300, true);
  assert.equal(pureCarryMove.action, 'spawn');
  assert.equal(pureCarryMove.body.includes('work'), false);
  assert.ok(pureCarryMove.body.includes('carry') && pureCarryMove.body.includes('move'));

  const pureMove = composeContinuousBody([1, -2.0, -2.0, 1.5, 10], 300, 300, true);
  assert.equal(pureMove.action, 'spawn');
  assert.equal(formatBodyRecipe(pureMove.body), '6M');

  const idle = composeContinuousBody([-0.2, 1, 1, 1, 10], 300, 300, true);
  assert.equal(idle.action, 'idle');
});

test('1-foot 3-hand concurrency and anti-pingpong locks', () => {
  const weights = new Array(TOTAL_WEIGHTS).fill(0.2);
  const genome = decodeGenomeV4(weights);
  // Make hand scoring strongly prefer transfer/take/upgrade so behavior is deterministic
  genome.hand.work = new Array(16).fill(0);
  genome.hand.work[0] = 2; // harvest bias
  genome.hand.work[12] = 1; // upgrade bias
  genome.hand.take = [2, 1, 1, 0, 0, 1];
  genome.hand.transfer = [2, 1, 1, 2, 1, 1, 1, 0];

  // Case A: same-tick pickup + upgrade + move
  const events = [];
  const drop = {id: 'd1', amount: 40, pos: {x: 10, y: 10, roomName: 'W1N1'}};
  const ctrl = {id: 'ctrl', pos: {x: 12, y: 10, roomName: 'W1N1'}, ticksToDowngrade: 5000};
  const cA = {
    id: 'a', name: 'a', pos: {x: 10, y: 10, roomName: 'W1N1'},
    body: ['work', 'carry', 'move'], store: makeStore(0, 50),
    pickup: () => { events.push('pickup'); return 0; },
    withdraw: () => { events.push('withdraw'); return 0; },
    harvest: () => { events.push('harvest'); return 0; },
    upgradeController: () => { events.push('upgrade'); return 0; },
    transfer: () => { events.push('transfer'); return 0; },
    move: () => { events.push('move'); return 0; },
  };
  const tcA = createTrafficContext([cA], 'W1N1');
  requestMoveTo(cA, {x: 11, y: 10, roomName: 'W1N1'}, 0, tcA);
  const hrA = runCreepHandSlots(
    cA, v4CreepStats(cA),
    {sources: [], drops: [drop], tombs: [], ruins: [], structs: [], sites: [], ctrl, livingCreeps: [cA], mem: {harvestedEnergy: 0, deliveredSpawnEnergy: 0}},
    genome, tcA, {creepTransfers: new Set()},
  );
  const movedA = flushTraffic(tcA);
  assert.equal(hrA.didTake, true);
  assert.equal(hrA.didWork, true);
  assert.equal(movedA.length, 1);

  // Case B (anti-rule 1): never withdraw and transfer back to the exact same structure
  const cont = {id: 'cont1', structureType: 'container', pos: {x: 20, y: 20, roomName: 'W1N1'}, store: makeStore(100, 2000)};
  const xferTargets = [];
  const cB = {
    id: 'b', name: 'b', pos: {x: 20, y: 21, roomName: 'W1N1'},
    body: ['carry', 'move'], store: makeStore(25, 50),
    withdraw: () => 0,
    transfer: (t) => { xferTargets.push(t.id); return 0; },
  };
  const tcB = createTrafficContext([cB], 'W1N1');
  const hrB = runCreepHandSlots(
    cB, v4CreepStats(cB),
    {sources: [], drops: [], tombs: [], ruins: [], structs: [cont], sites: [], ctrl, livingCreeps: [cB], mem: {harvestedEnergy: 0, deliveredSpawnEnergy: 0}},
    genome, tcB, {creepTransfers: new Set()},
  );
  assert.equal(hrB.didTake, true);
  assert.equal(xferTargets.includes('cont1'), false);

  // Case C (anti-rule 2): reciprocal creep-creep transfer blocked in same tick
  const cX = {
    id: 'x', name: 'x', pos: {x: 12, y: 11, roomName: 'W1N1'},
    body: ['work', 'carry', 'move'], store: makeStore(50, 50),
    upgradeController: () => -1,
    transfer: (t) => { events.push(`x->${t.id}`); return 0; },
  };
  const cY = {
    id: 'y', name: 'y', pos: {x: 12, y: 12, roomName: 'W1N1'},
    body: ['work', 'carry', 'move'], store: makeStore(0, 50),
    upgradeController: () => -1,
    transfer: (t) => { events.push(`y->${t.id}`); return 0; },
  };
  const tcC = createTrafficContext([cX, cY], 'W1N1');
  const locksC = {creepTransfers: new Set()};
  const ctxC = {sources: [], drops: [], tombs: [], ruins: [], structs: [], sites: [], ctrl, livingCreeps: [cX, cY], mem: {harvestedEnergy: 0, deliveredSpawnEnergy: 0}};
  const rX = runCreepHandSlots(cX, v4CreepStats(cX), ctxC, genome, tcC, locksC);
  const rY = runCreepHandSlots(cY, v4CreepStats(cY), ctxC, genome, tcC, locksC);
  assert.equal(rX.didTransfer, true);
  assert.equal(rY.didTransfer, false, 'Reciprocal transfer Y->X must be blocked');

  // Case D (anti-rule 3): miner adjacent to active source must NOT withdraw from source-adjacent container
  const src = {id: 'src1', energy: 3000, pos: {x: 30, y: 30, roomName: 'W1N1'}};
  const sCont = {id: 'sc1', structureType: 'container', pos: {x: 30, y: 31, roomName: 'W1N1'}, store: makeStore(500, 2000)};
  let withdrewFromSrcCont = false;
  const miner = {
    id: 'm1', name: 'm1', pos: {x: 31, y: 31, roomName: 'W1N1'},
    body: ['work', 'carry'], store: makeStore(10, 50),
    harvest: () => 0,
    withdraw: (t) => { if (t.id === 'sc1') withdrewFromSrcCont = true; return 0; },
    transfer: () => 0,
  };
  const tcD = createTrafficContext([miner], 'W1N1');
  const hrD = runCreepHandSlots(
    miner, v4CreepStats(miner),
    {sources: [src], drops: [], tombs: [], ruins: [], structs: [sCont], sites: [], ctrl, livingCreeps: [miner], mem: {harvestedEnergy: 0, deliveredSpawnEnergy: 0}},
    genome, tcD, {creepTransfers: new Set()},
  );
  assert.equal(hrD.didWork, true);
  assert.equal(withdrewFromSrcCont, false);

  // Case E (anti-rule 3, empty carry): estCarry === 0 harvests FIRST, sets harvestedSourceId,
  // then executes the blockedContIds pv4Cheb branch without throwing and blocks withdraw from sc1.
  let withdrewEmpty = false;
  const emptyMiner = {
    id: 'm2', name: 'm2', pos: {x: 31, y: 31, roomName: 'W1N1'},
    body: ['work', 'carry'], store: makeStore(0, 50),
    harvest: () => 0,
    withdraw: (t) => { if (t.id === 'sc1') withdrewEmpty = true; return 0; },
    transfer: () => 0,
  };
  const tcE = createTrafficContext([emptyMiner], 'W1N1');
  const hrE = runCreepHandSlots(
    emptyMiner, v4CreepStats(emptyMiner),
    {sources: [src], drops: [], tombs: [], ruins: [], structs: [sCont], sites: [], ctrl, livingCreeps: [emptyMiner], mem: {harvestedEnergy: 0, deliveredSpawnEnergy: 0}},
    genome, tcE, {creepTransfers: new Set()},
  );
  assert.equal(hrE.didWork, true);
  assert.equal(hrE.didTake, false);
  assert.equal(withdrewEmpty, false);
});

test('tug docking atomic swap and movePlan blocker conflict resolution', () => {
  const prevGame = globalThis.Game;
  const prevPf = globalThis.PathFinder;
  const room = makeRoom((x, y) => (x === 0 || y === 0 || x === 49 || y === 49 ? 1 : 0));
  globalThis.Game = {time: 10, rooms: {W1N1: room}, creeps: {}};
  globalThis.PathFinder = {
    CostMatrix: class { set() {} get() { return 0; } },
    search: () => ({path: []}),
  };
  try {
    // 1) Blocker at tug's dest IS in movePlan and can move away -> both advance, no overlap
    const cmds = [];
    const tug = {id: 't1', name: 't1', pos: {x: 10, y: 10, roomName: 'W1N1'}, body: ['move', 'move'], store: makeStore(0, 0), memory: {}, move: d => cmds.push(['t1', 'move', d]), pull: p => cmds.push(['t1', 'pull', p.id])};
    const pass = {id: 'p1', name: 'p1', pos: {x: 10, y: 11, roomName: 'W1N1'}, body: ['work', 'work'], store: makeStore(0, 0), memory: {}, move: t => cmds.push(['p1', 'move', t.id])};
    const blocker = {id: 'b1', name: 'b1', pos: {x: 10, y: 9, roomName: 'W1N1'}, body: ['move'], store: makeStore(0, 0), memory: {}, move: d => cmds.push(['b1', 'move', d])};
    globalThis.Game.creeps = {t1: tug, p1: pass, b1: blocker};
    const tc1 = createTrafficContext([tug, pass, blocker], 'W1N1');
    // Put blocker in movePlan heading North (10,8)
    tc1.moves.set('b1', {creep: blocker, nextPos: {x: 10, y: 8, roomName: 'W1N1'}, targetPos: {x: 10, y: 8, roomName: 'W1N1'}, range: 0});
    tc1.pulls.set('t1', {tug, passenger: pass, nextPos: {x: 10, y: 9, roomName: 'W1N1'}});
    const out1 = flushTraffic(tc1);
    assert.ok(out1.some(m => m.name === 'b1'));
    assert.ok(out1.some(m => m.name === 't1' && m.pull === 'p1'));

    // 2) Blocker at tug's dest IS in movePlan but blocked by a wall/reserved tile -> pull MUST be skipped (no overlap!)
    const cmds2 = [];
    const tug2 = {id: 't2', name: 't2', pos: {x: 20, y: 20, roomName: 'W1N1'}, body: ['move', 'move'], store: makeStore(0, 0), memory: {}, move: d => cmds2.push(['t2', 'move', d]), pull: p => cmds2.push(['t2', 'pull', p.id])};
    const pass2 = {id: 'p2', name: 'p2', pos: {x: 20, y: 21, roomName: 'W1N1'}, body: ['work', 'work'], store: makeStore(0, 0), memory: {}, move: t => cmds2.push(['p2', 'move', t.id])};
    const b2 = {id: 'b2', name: 'b2', pos: {x: 20, y: 19, roomName: 'W1N1'}, body: ['move'], store: makeStore(0, 0), memory: {}, move: d => cmds2.push(['b2', 'move', d])};
    const b3 = {id: 'b3', name: 'b3', pos: {x: 20, y: 18, roomName: 'W1N1'}, body: ['work'], store: makeStore(0, 0), memory: {}, fatigue: 5, move: () => {}};
    globalThis.Game.creeps = {t2: tug2, p2: pass2, b2, b3};
    const tc2 = createTrafficContext([tug2, pass2, b2, b3], 'W1N1');
    tc2.moves.set('b2', {creep: b2, nextPos: {x: 20, y: 18, roomName: 'W1N1'}, targetPos: {x: 20, y: 18, roomName: 'W1N1'}, range: 0});
    tc2.pulls.set('t2', {tug: tug2, passenger: pass2, nextPos: {x: 20, y: 19, roomName: 'W1N1'}});
    const out2 = flushTraffic(tc2);
    assert.equal(out2.some(m => m.name === 't2' && m.pull === 'p2'), false, 'Pull into occupied unyielding movePlan blocker must be aborted');

    // 3) Narrow dead-end docking triggers atomic swap when no other walkable neighbor exists
    const wallCorridor = makeRoom((x, y) => {
      if (x === 10 && (y === 10 || y === 11)) return 0;
      return 1;
    });
    globalThis.Game.rooms.W1N1 = wallCorridor;
    const tug3 = {id: 't3', name: 't3', pos: {x: 10, y: 10, roomName: 'W1N1'}, body: ['move'], store: makeStore(0, 0), memory: {}};
    const pass3 = {id: 'p3', name: 'p3', pos: {x: 10, y: 11, roomName: 'W1N1'}, body: ['work'], store: makeStore(0, 0), memory: {}};
    const tc3 = createTrafficContext([tug3, pass3], 'W1N1');
    const step = executeTugStep(tug3, pass3, {pos: {x: 10, y: 9, roomName: 'W1N1'}, range: 1}, tc3);
    assert.equal(step.mode, 'dock');
    assert.equal(step.swap, true);
  } finally {
    globalThis.Game = prevGame;
    globalThis.PathFinder = prevPf;
  }
});

test('spatial safety anti-blocking and fatigue heat-map road laying', () => {
  // Single-tile choke at (10, 10) separating spawn (8, 10) and source (12, 10)
  const isWall = (x, y) => {
    if (x === 10 && y !== 10) return true;
    return x < 1 || y < 1 || x > 48 || y > 48;
  };
  const check = makeSafetyChecker({
    width: 50, height: 50, isWall,
    spawn: {x: 8, y: 10}, sources: [{x: 12, y: 10}], exitTiles: [{x: 49, y: 10}],
  });
  assert.equal(check({x: 10, y: 10}), false, 'Must reject sealing single-tile choke');
  assert.equal(check({x: 47, y: 10}), false, 'Must reject building within 2 tiles of exit');

  // Spatial placement picks safe non-choke tile
  const pick = selectSpatialPlacement('container', [0, 0, 5, 0, 0, 0, 0], {
    spawn: {pos: {x: 8, y: 10}},
    sources: [{pos: {x: 12, y: 10}}],
    ctrl: {pos: {x: 20, y: 20}},
    contAndStorage: [],
    exitTiles: [],
    occupied: new Set(),
    isWall,
    isSwamp: () => false,
  });
  assert.ok(pick && !(pick.x === 10 && pick.y === 10));

  // Heat-map road laying accumulates fatigue bonus and selects hottest tiles >= 6
  const heat = {};
  const excluded = new Set(['8,10', '12,10']);
  for (let i = 0; i < 2; i++) {
    recordHeatMap(heat, [
      {pos: {x: 15, y: 15}, fatigue: 4},
      {pos: {x: 16, y: 16}, fatigue: 0},
      {pos: {x: 8, y: 10}, fatigue: 10},
    ], excluded, 2.0);
  }
  assert.equal(heat['8,10'], undefined);
  assert.ok(heat['15,15'] > heat['16,16']);
  const roads = selectHeatRoadTiles(heat, {isWall: () => false, excludedSet: excluded, roadBlockedSet: new Set()}, 6, 2);
  assert.equal(roads.length, 1, 'Only tile >= 6 qualifies');
  assert.equal(roads[0].x, 15);
  assert.equal(roads[0].y, 15);
});

test('bundle syntax integrity and score/fitness invariants', () => {
  const rng = createRng(12345);
  const w = randomWeights(rng, 0.7, TOTAL_WEIGHTS);
  const bundle = buildBotBundle(w, {maxTicks: 4000});
  assert.equal(/^import\s/m.test(bundle), false);
  assert.equal(/^export\s/m.test(bundle), false);
  assert.doesNotThrow(() => new Function('module', bundle));

  const s0 = computeScore({rcl: 1, progress: 0, maxTicks: 4000});
  assert.equal(s0.score, 0);
  const f0 = computeFitness({score: 0, cumProgress: 0, harvestedEnergy: 100, deliveredSpawnEnergy: 50});
  assert.ok(Math.abs(f0 - 0.15) < 1e-9, `Expected ~0.15, got ${f0}`);
  assert.ok(computeFitness({score: 0, cumProgress: 0, harvestedEnergy: 99999, deliveredSpawnEnergy: 99999}) <= 0.99);

  const s2 = computeScore({rcl: 2, progress: 10, rcl2Tick: 1000, maxTicks: 4000});
  assert.equal(s2.cumProgress, 210);
  assert.equal(s2.rcl2Bonus, 150);
  assert.equal(computeFitness({score: s2.score, cumProgress: s2.cumProgress, harvestedEnergy: 9999}), s2.score);
});
