import test from 'node:test';
import assert from 'node:assert/strict';
import {readdirSync, readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {
  LEGACY_V4_WEIGHTS,
  TOTAL_WEIGHTS,
  buildBotBundle,
  computeFitness,
  computeScore,
  createRng,
  randomWeights,
  upgradeLegacyWeightsV4,
} from '../config.mjs';
import {
  composeContinuousBody,
  decodeGenomeV4,
  formatBodyRecipe,
  forwardSpawnAndInfra,
  scoreFootCandidate,
  scoreTakeOption,
  scoreTransferOption,
} from '../src/genome-v4.js';
import {
  canPhysicallyRenew,
  selectInitialSpawnPos,
  v4CreateFieldContext,
  v4LocalSupplyField,
  v4PickRenewCandidate,
} from '../src/supply-v4.js';
import {makeWorldTemplate, writePatchedSnapshot} from '../scripts/world-cache.mjs';
import {createTrafficContext, flushTraffic, requestMoveTo} from '../src/physics-v4.js';
import {executeTugStep} from '../src/tug-v4.js';
import {makeSafetyChecker} from '../src/safety-v4.js';
import {
  cleanupStaleSites,
  recordHeatMap,
  recordHeatMapByRoom,
  runInfraStep,
  selectHeatRoadTiles,
  selectSpatialPlacement,
} from '../src/infra-v4.js';
import {runCreepHandSlots, v4BuildFootCandidates, v4CreepStats, v4ScoreAndPickFoot} from '../src/hands-v4.js';
import {parseRoomCoord, sameRoomCheb, updateWorldIntel, worldCheb} from '../src/world-v4.js';
import {
  assertSameScaleFinalists,
  buildWarmStartPopulation,
  computePromotionCounts,
  evalBatch,
  getFunnelConfig,
  rankCandidates,
  resolveKrebsSpawnCommand,
  runPool,
  upgradeLegacyCheckpoint,
} from '../scripts/evolve.mjs';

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

function makeRoom(terrainFn, structs = [], sources = [], name = 'W1N1') {
  return {
    name,
    getTerrain: () => ({get: (x, y) => terrainFn(x, y)}),
    find: (type) => {
      if (type === 'sources') return sources;
      if (type === 'structs') return structs;
      return [];
    },
  };
}

test('zero-role purity, no countdown input, and parameter budget', () => {
  assert.equal(LEGACY_V4_WEIGHTS, 949);
  assert.equal(TOTAL_WEIGHTS, 1404);
  const srcDir = resolve(import.meta.dirname, '../src');
  const forbidden = [
    'harvester', 'hauler', 'upgrader', 'builder',
    'remoteHarvester', 'remoteHauler', 'reserver', 'scout', 'memory.role',
  ];
  const files = readdirSync(srcDir).filter(f => f.endsWith('.js'));
  assert.ok(files.includes('world-v4.js'), 'world-v4.js must exist');
  assert.ok(files.includes('supply-v4.js'), 'supply-v4.js must exist');
  for (const file of files) {
    const content = readFileSync(resolve(srcDir, file), 'utf8');
    for (const term of forbidden) {
      const re = new RegExp(`\\b${term.replace('.', '\\.')}\\b`, 'i');
      assert.equal(re.test(content), false, `Forbidden term "${term}" found in src/${file}`);
    }
    assert.equal(/Game\.time\s*\/\s*maxTicks/.test(content), false, `Countdown input Game.time/maxTicks found in src/${file}`);
  }
});

test('cross-room coordinate isolation, boundary anti-bounce, and world intel', () => {
  assert.deepEqual(parseRoomCoord('W1N1'), {x: -2, y: -2});
  assert.deepEqual(parseRoomCoord('E0S0'), {x: 0, y: 0});
  const pA = {x: 25, y: 25, roomName: 'W1N1'};
  const pB = {x: 25, y: 25, roomName: 'W2N1'};
  assert.equal(sameRoomCheb(pA, pB), Infinity, 'Cross-room same xy MUST return Infinity');
  assert.equal(worldCheb(pA, pB), 50, 'Adjacent room same xy MUST return 50');

  // Hand slot must NOT harvest/transfer/reserve across rooms even with identical (25,25)
  const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0.2));
  let harvested = false;
  let reserved = false;
  const cCross = {
    id: 'cc', name: 'cc', pos: pA, room: {name: 'W1N1', controller: {my: false, pos: pB}},
    body: ['work', 'carry', 'claim', 'move'], store: makeStore(0, 50),
    harvest: () => { harvested = true; return 0; },
    reserveController: () => { reserved = true; return 0; },
  };
  const tcCross = createTrafficContext([cCross], 'W1N1');
  runCreepHandSlots(
    cCross, v4CreepStats(cCross),
    {sources: [{id: 'rs1', energy: 3000, pos: pB}], drops: [], tombs: [], ruins: [], structs: [], sites: [], ctrl: {id: 'hc', pos: {x: 5, y: 5, roomName: 'W1N1'}}, room: {name: 'W1N1'}, livingCreeps: [cCross], mem: {}},
    genome, tcCross, {creepTransfers: new Set()},
  );
  assert.equal(harvested, false, 'Must not harvest source in another room');
  assert.equal(reserved, false, 'Must not reserve controller in another room');

  // Boundary anti-bounce: creep at W2N1(0,25) targeting W2N1(25,25) MUST step inward to (1,25)
  const prevGame = globalThis.Game;
  const prevPf = globalThis.PathFinder;
  const w2n1 = makeRoom((x, y) => (x === 0 && y !== 25 ? 1 : 0), [], [], 'W2N1');
  globalThis.Game = {
    time: 5, rooms: {W2N1: w2n1}, creeps: {},
    map: {describeExits: () => ({1: 'W1N2', 3: 'E0N1'})},
  };
  globalThis.PathFinder = {CostMatrix: class { set() {} get() { return 0; } }, search: () => ({path: []})};
  try {
    const bCreep = {id: 'bc', name: 'bc', pos: {x: 0, y: 25, roomName: 'W2N1'}, room: w2n1, body: ['move'], store: makeStore(0, 0)};
    const tcB = createTrafficContext([bCreep], 'W2N1');
    const ok = requestMoveTo(bCreep, {x: 25, y: 25, roomName: 'W2N1'}, 1, tcB);
    assert.equal(ok, true);
    const plan = tcB.moves.get('bc');
    assert.ok(plan && plan.nextPos.x === 1 && plan.nextPos.y === 25 && plan.nextPos.roomName === 'W2N1');

    // Intel ledger tracks unseen exits properly
    const mem = {};
    const info = updateWorldIntel(mem, {name: 'W1N1', controller: {owner: {username: 'me'}}});
    assert.equal(info.unseenCount, 2);
    assert.equal(info.unseenExitRatio, 1);
  } finally {
    globalThis.Game = prevGame;
    globalThis.PathFinder = prevPf;
  }
});

test('CLAIM continuous body assembly guards and 4th hand slot', () => {
  // Survival floor & emergency: NEVER spawn CLAIM
  const em = composeContinuousBody([5, 0, 0, 0, 5, 10], 800, 800, false, {canSpawnClaim: true});
  assert.equal(em.body.includes('claim'), false);
  // cap < 650: NEVER spawn CLAIM
  const lowCap = composeContinuousBody([1, 0, 0, 0, 5, 10], 600, 600, true, {canSpawnClaim: true});
  assert.equal(lowCap.body.includes('claim'), false);
  // canSpawnClaim === false: NEVER spawn CLAIM
  const noTarget = composeContinuousBody([1, 0, 0, 0, 5, 10], 800, 800, true, {canSpawnClaim: false});
  assert.equal(noTarget.body.includes('claim'), false);

  // cap >= 650 + canSpawnClaim + activated out[4] -> clean 1K1M and 2K2M
  const oneK = composeContinuousBody([1, -2, -2, -0.35, 1.5, 10], 650, 650, true, {canSpawnClaim: true});
  assert.equal(oneK.action, 'spawn');
  assert.equal(formatBodyRecipe(oneK.body), '1K1M');
  assert.equal(oneK.cost, 650);

  const twoK = composeContinuousBody([1, -2, -2, 0.5, 1.5, 10], 1300, 1300, true, {canSpawnClaim: true});
  assert.equal(twoK.action, 'spawn');
  assert.equal(formatBodyRecipe(twoK.body), '2K2M');
  assert.equal(twoK.cost, 1300);

  // 4th hand slot executes reserveController when adjacent to unowned controller
  const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0.1));
  let didReserve = false;
  const rCtrl = {id: 'rc', my: false, pos: {x: 15, y: 15, roomName: 'W2N1'}};
  const claimer = {
    id: 'cl', name: 'cl', pos: {x: 15, y: 16, roomName: 'W2N1'},
    room: {name: 'W2N1', controller: rCtrl},
    body: ['claim', 'move'], store: makeStore(0, 0),
    reserveController: (t) => { if (t.id === 'rc') { didReserve = true; return 0; } return -1; },
  };
  const mem = {reserveActions: 0};
  const tc = createTrafficContext([claimer], 'W1N1');
  const hr = runCreepHandSlots(
    claimer, v4CreepStats(claimer),
    {sources: [], drops: [], tombs: [], ruins: [], structs: [], sites: [], ctrl: null, room: {name: 'W1N1'}, livingCreeps: [claimer], mem},
    genome, tc, {creepTransfers: new Set()},
  );
  assert.equal(didReserve, true);
  assert.equal(hr.didClaim, true);
  assert.equal(mem.reserveActions, 1);
});

test('focused building caps, completion priority, stale site removal, and container snapping', () => {
  const prevGame = globalThis.Game;
  const prevStructCont = globalThis.STRUCTURE_CONTAINER;
  const prevStructRoad = globalThis.STRUCTURE_ROAD;
  const prevStructExt = globalThis.STRUCTURE_EXTENSION;
  globalThis.STRUCTURE_CONTAINER = 'container';
  globalThis.STRUCTURE_ROAD = 'road';
  globalThis.STRUCTURE_EXTENSION = 'extension';
  globalThis.Game = {time: 2000, rooms: {}, creeps: {}};
  try {
    // 1) Isolated site caps: extOrStorSites >= 2 blocks ext/storage but NOT container;
    //    only when contSites >= 1 as well does it fall back to roads.
    const created = [];
    const room = {
      name: 'W1N1',
      getTerrain: () => ({get: () => 0}),
      find: () => [],
      createConstructionSite: (x, y, t) => { created.push({x, y, t}); return 0; },
    };
    const mem = {
      _lastInfraOut: [0, 10, 9, 8, 5], // prefers ext -> cont -> stor -> road
      heat: {W1N1: {'18,18': 20, '19,19': 18}},
      siteProg: {},
      deadSites: {},
    };
    const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0));
    const twoStructSites = [
      {id: 'e1', structureType: 'extension', progress: 100, progressTotal: 3000, pos: {x: 10, y: 10, roomName: 'W1N1'}, room},
      {id: 'e2', structureType: 'extension', progress: 200, progressTotal: 3000, pos: {x: 12, y: 10, roomName: 'W1N1'}, room},
    ];
    const resCont = runInfraStep(
      room, {pos: {x: 8, y: 8, roomName: 'W1N1'}}, [{id: 's1', pos: {x: 5, y: 5, roomName: 'W1N1'}}],
      {level: 2, my: true, pos: {x: 20, y: 20, roomName: 'W1N1'}}, [], twoStructSites, genome, mem, {W1N1: new Set()}, [],
    );
    assert.equal(resCont.action, 'container', 'Container slot must be isolated from extension slots');
    assert.equal(resCont.placed, 1);
    assert.ok(sameRoomCheb({x: resCont.x, y: resCont.y, roomName: 'W1N1'}, {x: 5, y: 5, roomName: 'W1N1'}) <= 1);

    created.length = 0;
    const twoExtOneCont = twoStructSites.concat([
      {id: 'ct0', structureType: 'container', progress: 100, progressTotal: 5000, pos: {x: 6, y: 5, roomName: 'W1N1'}, room},
    ]);
    const res = runInfraStep(
      room, {pos: {x: 8, y: 8, roomName: 'W1N1'}}, [{id: 's1', pos: {x: 5, y: 5, roomName: 'W1N1'}}],
      {level: 2, my: true, pos: {x: 20, y: 20, roomName: 'W1N1'}}, [], twoExtOneCont, genome, mem, {W1N1: new Set()}, [],
    );
    assert.equal(res.action, 'road', 'Must fall back to road when extOrStorSites >= 2 and contSites >= 1');
    assert.equal(res.placed, 2);
    assert.ok(created.every(c => c.t === 'road'));

    // 2) Stale site cleanup removes site stuck for >= 1500 ticks and blacklists coordinates
    let removed = false;
    const staleMem = {roomName: 'W1N1', siteProg: {st1: {p: 0, t: 400}}, deadSites: {}};
    const cl = cleanupStaleSites([{id: 'st1', progress: 0, pos: {x: 6, y: 5, roomName: 'W1N1'}, remove: () => { removed = true; }}], staleMem, 2000, 1500);
    assert.equal(removed, true);
    assert.equal(cl.kept.length, 0);
    assert.equal(staleMem.deadSites['W1N1:6,5'], 6000);

    // 3) Completion-first valueNorm: 80% progress site > 0% progress site
    const cands = v4BuildFootCandidates({
      room: {name: 'W1N1', energyAvailable: 300, energyCapacityAvailable: 300},
      ctrl: {id: 'c1', pos: {x: 20, y: 20, roomName: 'W1N1'}, ticksToDowngrade: 5000},
      sources: [{id: 's1', energy: 3000, pos: {x: 5, y: 5, roomName: 'W1N1'}}],
      drops: [], tombs: [], ruins: [],
      structs: [{id: 'ct1', structureType: 'container', pos: {x: 6, y: 5, roomName: 'W1N1'}, store: makeStore(0, 2000)}],
      sites: [
        {id: 'si0', structureType: 'extension', progress: 0, progressTotal: 3000, pos: {x: 10, y: 10, roomName: 'W1N1'}},
        {id: 'si80', structureType: 'extension', progress: 2400, progressTotal: 3000, pos: {x: 11, y: 10, roomName: 'W1N1'}},
      ],
      contOccupants: new Map(),
      srcOpenAdj: new Map([['s1', 8]]),
    }, new Map(), new Map(), {id: 'miner1', name: 'miner1'});
    const si0 = cands.find(c => c.id === 'si0');
    const si80 = cands.find(c => c.id === 'si80');
    assert.ok(si80.valueNorm > si0.valueNorm, '80% site must outscore 0% site');

    // 4) Container snapping: free built container adjacent to source -> pos = container.pos, range = 0
    const srcCand = cands.find(c => c.id === 's1');
    assert.equal(srcCand.pos.x, 6);
    assert.equal(srcCand.pos.y, 5);
    assert.equal(srcCand.range, 0);

    // Occupied by another creep -> stays at source pos, range = 1
    const candsOcc = v4BuildFootCandidates({
      room: {name: 'W1N1', energyAvailable: 300, energyCapacityAvailable: 300},
      ctrl: {id: 'c1', pos: {x: 20, y: 20, roomName: 'W1N1'}, ticksToDowngrade: 5000},
      sources: [{id: 's1', energy: 3000, pos: {x: 5, y: 5, roomName: 'W1N1'}}],
      drops: [], tombs: [], ruins: [],
      structs: [{id: 'ct1', structureType: 'container', pos: {x: 6, y: 5, roomName: 'W1N1'}, store: makeStore(0, 2000)}],
      sites: [],
      contOccupants: new Map([['W1N1:6,5', 'otherMiner']]),
      srcOpenAdj: new Map([['s1', 8]]),
    }, new Map(), new Map(), {id: 'miner2', name: 'miner2'});
    const srcCandOcc = candsOcc.find(c => c.id === 's1');
    assert.equal(srcCandOcc.pos.x, 5);
    assert.equal(srcCandOcc.range, 1);
  } finally {
    globalThis.Game = prevGame;
    globalThis.STRUCTURE_CONTAINER = prevStructCont;
    globalThis.STRUCTURE_ROAD = prevStructRoad;
    globalThis.STRUCTURE_EXTENSION = prevStructExt;
  }
});

test('3-rung funnel ranking invariants and 12k->25k same-scale guard', () => {
  const boot = getFunnelConfig('bootstrap', 12000, true);
  assert.deepEqual(boot, {mode: 'bootstrap', rung1: 3500, rung2: 7500, rung3: 12000});
  const long = getFunnelConfig('long', 12000, true);
  assert.deepEqual(long, {mode: 'long', rung1: 4000, rung2: 10000, rung3: 25000});
  assert.deepEqual(computePromotionCounts(20), {keep1: 10, keep2: 6});

  const ranked = rankCandidates([
    {stage: 1, ticksEvaluated: 3500, meanFitness: 999999, meanScore: 999999},
    {stage: 2, ticksEvaluated: 7500, meanFitness: 50000, meanScore: 50000},
    {stage: 3, ticksEvaluated: 12000, meanFitness: 10, meanScore: 10},
    {stage: 3, ticksEvaluated: 12000, meanFitness: 20, meanScore: 20},
  ]);
  assert.equal(ranked[0].stage, 3);
  assert.equal(ranked[0].meanFitness, 20);
  assert.equal(ranked[1].stage, 3);
  assert.equal(ranked[2].stage, 2);
  assert.equal(ranked[3].stage, 1);

  assert.throws(
    () => assertSameScaleFinalists([
      {stage: 3, ticksEvaluated: 12000, meanFitness: 100},
      {stage: 3, ticksEvaluated: 25000, meanFitness: 200},
    ], 25000),
    /Horizon mismatch/,
  );
  assert.doesNotThrow(() => assertSameScaleFinalists([
    {stage: 3, ticksEvaluated: 25000, meanFitness: 200},
    {stage: 2, ticksEvaluated: 10000, meanFitness: 500},
  ], 25000));
});

test('1-foot 4-hand concurrency and anti-pingpong locks', () => {
  const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0.2));
  genome.hand.work = new Array(16).fill(0);
  genome.hand.work[0] = 2;
  genome.hand.work[12] = 1;
  genome.hand.take = [2, 1, 1, 0, 0, 1];
  genome.hand.transfer = [2, 1, 1, 2, 1, 1, 1, 0];

  const drop = {id: 'd1', amount: 40, pos: {x: 10, y: 10, roomName: 'W1N1'}};
  const ctrl = {id: 'ctrl', pos: {x: 12, y: 10, roomName: 'W1N1'}, ticksToDowngrade: 5000};
  const cA = {
    id: 'a', name: 'a', pos: {x: 10, y: 10, roomName: 'W1N1'},
    body: ['work', 'carry', 'move'], store: makeStore(0, 50),
    pickup: () => 0, withdraw: () => 0, harvest: () => 0,
    upgradeController: () => 0, transfer: () => 0, move: () => 0,
  };
  const tcA = createTrafficContext([cA], 'W1N1');
  requestMoveTo(cA, {x: 11, y: 10, roomName: 'W1N1'}, 0, tcA);
  const hrA = runCreepHandSlots(
    cA, v4CreepStats(cA),
    {sources: [], drops: [drop], tombs: [], ruins: [], structs: [], sites: [], ctrl, livingCreeps: [cA], mem: {}},
    genome, tcA, {creepTransfers: new Set()},
  );
  assert.equal(hrA.didTake, true);
  assert.equal(hrA.didWork, true);
  assert.equal(flushTraffic(tcA).length, 1);

  const cont = {id: 'cont1', structureType: 'container', pos: {x: 20, y: 20, roomName: 'W1N1'}, store: makeStore(100, 2000)};
  const xferTargets = [];
  const cB = {
    id: 'b', name: 'b', pos: {x: 20, y: 21, roomName: 'W1N1'},
    body: ['carry', 'move'], store: makeStore(25, 50),
    withdraw: () => 0, transfer: (t) => { xferTargets.push(t.id); return 0; },
  };
  const hrB = runCreepHandSlots(
    cB, v4CreepStats(cB),
    {sources: [], drops: [], tombs: [], ruins: [], structs: [cont], sites: [], ctrl, livingCreeps: [cB], mem: {}},
    genome, createTrafficContext([cB], 'W1N1'), {creepTransfers: new Set()},
  );
  assert.equal(hrB.didTake, true);
  assert.equal(xferTargets.includes('cont1'), false);

  const cX = {id: 'x', name: 'x', pos: {x: 12, y: 11, roomName: 'W1N1'}, body: ['work', 'carry', 'move'], store: makeStore(50, 50), upgradeController: () => -1, transfer: () => 0};
  const cY = {id: 'y', name: 'y', pos: {x: 12, y: 12, roomName: 'W1N1'}, body: ['work', 'carry', 'move'], store: makeStore(0, 50), upgradeController: () => -1, transfer: () => 0};
  const locksC = {creepTransfers: new Set()};
  const tcC = createTrafficContext([cX, cY], 'W1N1');
  const ctxC = {sources: [], drops: [], tombs: [], ruins: [], structs: [], sites: [], ctrl, livingCreeps: [cX, cY], mem: {}};
  assert.equal(runCreepHandSlots(cX, v4CreepStats(cX), ctxC, genome, tcC, locksC).didTransfer, true);
  assert.equal(runCreepHandSlots(cY, v4CreepStats(cY), ctxC, genome, tcC, locksC).didTransfer, false);

  const src = {id: 'src1', energy: 3000, pos: {x: 30, y: 30, roomName: 'W1N1'}};
  const sCont = {id: 'sc1', structureType: 'container', pos: {x: 30, y: 31, roomName: 'W1N1'}, store: makeStore(500, 2000)};
  let withdrewEmpty = false;
  const emptyMiner = {
    id: 'm2', name: 'm2', pos: {x: 31, y: 31, roomName: 'W1N1'},
    body: ['work', 'carry'], store: makeStore(0, 50),
    harvest: () => 0, withdraw: (t) => { if (t.id === 'sc1') withdrewEmpty = true; return 0; }, transfer: () => 0,
  };
  const hrE = runCreepHandSlots(
    emptyMiner, v4CreepStats(emptyMiner),
    {sources: [src], drops: [], tombs: [], ruins: [], structs: [sCont], sites: [], ctrl, livingCreeps: [emptyMiner], mem: {}},
    genome, createTrafficContext([emptyMiner], 'W1N1'), {creepTransfers: new Set()},
  );
  assert.equal(hrE.didWork, true);
  assert.equal(withdrewEmpty, false);
});

test('tug docking swap, safety anti-blocking, heat-map, and bundle integrity', () => {
  const prevGame = globalThis.Game;
  const prevPf = globalThis.PathFinder;
  globalThis.Game = {time: 10, rooms: {W1N1: makeRoom((x, y) => (x === 10 && (y === 10 || y === 11) ? 0 : 1))}, creeps: {}};
  globalThis.PathFinder = {CostMatrix: class { set() {} get() { return 0; } }, search: () => ({path: []})};
  try {
    const tug = {id: 't3', name: 't3', pos: {x: 10, y: 10, roomName: 'W1N1'}, body: ['move'], store: makeStore(0, 0), memory: {}};
    const pass = {id: 'p3', name: 'p3', pos: {x: 10, y: 11, roomName: 'W1N1'}, body: ['work'], store: makeStore(0, 0), memory: {}};
    const step = executeTugStep(tug, pass, {pos: {x: 10, y: 9, roomName: 'W1N1'}, range: 1}, createTrafficContext([tug, pass], 'W1N1'));
    assert.equal(step.mode, 'dock');
    assert.equal(step.swap, true);
  } finally {
    globalThis.Game = prevGame;
    globalThis.PathFinder = prevPf;
  }

  const isWall = (x, y) => (x === 10 && y !== 10) || x < 1 || y < 1 || x > 48 || y > 48;
  const check = makeSafetyChecker({width: 50, height: 50, isWall, spawn: {x: 8, y: 10}, sources: [{x: 12, y: 10}], exitTiles: [{x: 49, y: 10}]});
  assert.equal(check({x: 10, y: 10}), false);
  const pick = selectSpatialPlacement('container', [0, 0, 5, 0, 0, 0, 0], {
    spawn: {pos: {x: 8, y: 10}}, sources: [{pos: {x: 12, y: 10}}], ctrl: {pos: {x: 20, y: 20}},
    contAndStorage: [], exitTiles: [], occupied: new Set(), isWall, isSwamp: () => false,
  });
  assert.ok(pick && !(pick.x === 10 && pick.y === 10));

  const heatByRoom = {};
  recordHeatMapByRoom(heatByRoom, [{pos: {x: 15, y: 15, roomName: 'W1N1'}, fatigue: 4}], {W1N1: new Set()}, 2);
  recordHeatMapByRoom(heatByRoom, [{pos: {x: 15, y: 15, roomName: 'W1N1'}, fatigue: 4}], {W1N1: new Set()}, 2);
  const roads = selectHeatRoadTiles(heatByRoom.W1N1, {isWall: () => false, excludedSet: new Set(), roadBlockedSet: new Set()}, 6, 2);
  assert.equal(roads.length, 1);

  const heat = {};
  recordHeatMap(heat, [{pos: {x: 15, y: 15}, fatigue: 4}], new Set(), 2);
  assert.equal(heat['15,15'], 5);

  const rng = createRng(12345);
  const bundle = buildBotBundle(randomWeights(rng, 0.7, TOTAL_WEIGHTS), {maxTicks: 12000});
  assert.equal(/^import\s/m.test(bundle), false);
  assert.equal(/^export\s/m.test(bundle), false);
  assert.doesNotThrow(() => new Function('module', bundle));
  assert.ok(computeFitness({score: 0, cumProgress: 0, harvestedEnergy: 99999, deliveredSpawnEnergy: 99999}) <= 0.99);
  assert.equal(computeScore({rcl: 2, progress: 10, rcl2Tick: 1000, maxTicks: 4000}).rcl2Bonus, 150);
});

test('phase2 audit fixes: dark remote Type 0, full-carry unlock, dead-crate guard, cross-room tug', () => {
  // 1) Dark (unseen-this-tick) safe remote room still emits Type 0 source candidates
  const darkCands = v4BuildFootCandidates({
    room: {name: 'W1N1', energyAvailable: 300, energyCapacityAvailable: 300},
    ctrl: {id: 'hc', pos: {x: 10, y: 10, roomName: 'W1N1'}, ticksToDowngrade: 5000},
    sources: [], drops: [], tombs: [], ruins: [], structs: [], sites: [],
    intel: {
      W2N1: {
        name: 'W2N1', seen: true, safe: true, lastSeen: 1, resMine: false, resTicks: 0,
        sources: [{id: 'rsrc1', x: 14, y: 20, openAdj: 5}, {id: 'rsrc2', x: 30, y: 40, openAdj: 4}],
        ctrl: null, srcContMap: {rsrc1: {id: 'rc1', x: 15, y: 20}},
      },
    },
    visibleRoomSet: new Set(['W1N1']),
    activeRemoteRooms: new Set(),
  }, new Map(), new Map());
  const d1 = darkCands.find(c => c.id === 'rsrc1' && c.type === 0);
  const d2 = darkCands.find(c => c.id === 'rsrc2' && c.type === 0);
  assert.ok(d1 && d1.pos.roomName === 'W2N1' && d1.pos.x === 15 && d1.range === 0, 'Snaps to cached remote container');
  assert.ok(d2 && d2.pos.roomName === 'W2N1' && d2.pos.x === 30 && d2.range === 1, 'Keeps dark remote source as Type 0');

  // 2) Full self-mobile carry creep masks containerless Type 0 and picks drop-off instead
  const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0.1));
  genome.scalars.footStickiness = 10;
  const fullMiner = {
    id: 'fm', name: 'fm', pos: {x: 6, y: 5, roomName: 'W1N1'}, memory: {lt: 's1'},
    body: ['work', 'work', 'carry', 'move'], store: makeStore(50, 50),
  };
  const noContPick = v4ScoreAndPickFoot(fullMiner, v4CreepStats(fullMiner), [
    {id: 's1', type: 0, pos: {x: 5, y: 5, roomName: 'W1N1'}, srcPos: {x: 5, y: 5, roomName: 'W1N1'}, range: 1, hasFreeAdjCont: false, valueNorm: 1, claimedLoad: 0, urgency: 0},
    {id: 'put:sp', type: 2, pos: {x: 10, y: 10, roomName: 'W1N1'}, range: 1, valueNorm: 1, claimedLoad: 0, urgency: 1},
  ], genome, 1, false, new Map());
  assert.equal(noContPick.id, 'put:sp', 'Full mobile miner must leave containerless source');
  const freeContPick = v4ScoreAndPickFoot(fullMiner, v4CreepStats(fullMiner), [
    {id: 's1', type: 0, pos: {x: 6, y: 5, roomName: 'W1N1'}, srcPos: {x: 5, y: 5, roomName: 'W1N1'}, range: 0, hasFreeAdjCont: true, valueNorm: 1, claimedLoad: 0, urgency: 0},
    {id: 'put:sp', type: 2, pos: {x: 10, y: 10, roomName: 'W1N1'}, range: 1, valueNorm: 1, claimedLoad: 0, urgency: 1},
  ], genome, 1, false, new Map());
  assert.equal(freeContPick.id, 's1', 'Full miner adjacent to free container may keep mining');

  // 3) Pure-CARRY (0-WORK, 0-CLAIM, 0-MOVE) dead crate forbidden; spawnNearImmobile >= 2 forces MOVE
  const noDeadCrate = composeContinuousBody([1, -2, 1.5, -2, -2, 10], 200, 200, true, {canSpawnClaim: false});
  assert.equal(noDeadCrate.action, 'spawn');
  assert.ok(noDeadCrate.body.includes('move'), `Must not spawn dead crate, got ${noDeadCrate.recipe}`);
  assert.ok(noDeadCrate.body.includes('carry'));
  const jamGuard = composeContinuousBody([1, 1.5, -2, -2, -2, 10], 300, 300, true, {spawnNearImmobile: 2});
  assert.equal(jamGuard.action, 'spawn');
  assert.ok(jamGuard.body.includes('move'), `spawnNearImmobile >= 2 must include MOVE, got ${jamGuard.recipe}`);

  // 4) Cross-room identical coordinates must NOT report tug arrived or pull-adjacent
  const tugX = {id: 'tx', name: 'tx', pos: {x: 20, y: 20, roomName: 'W2N1'}, body: ['move', 'move'], store: makeStore(0, 0), memory: {}};
  const passX = {id: 'px', name: 'px', pos: {x: 20, y: 20, roomName: 'W1N1'}, body: ['work', 'work'], store: makeStore(0, 0), memory: {}};
  const resX = executeTugStep(tugX, passX, {pos: {x: 20, y: 20, roomName: 'W2N1'}, range: 1}, createTrafficContext([tugX, passX], 'W1N1'));
  assert.notEqual(resX.mode, 'arrived', 'Cross-room same xy must not report arrived');
  assert.equal(resX.mode, 'approach');
});

test('phase3 fixes: RCL1 guard, container zone & dead-site cooldown, saturation mask, 1C guard, nav-v4 split, warm-start', () => {
  // 1) RCL 1 never places structures/containers
  const room = {
    name: 'W1N1',
    getTerrain: () => ({get: () => 0}),
    find: () => [],
    createConstructionSite: () => { throw new Error('Must not place sites at RCL 1'); },
  };
  const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0));
  const r1 = runInfraStep(
    room, {pos: {x: 10, y: 10, roomName: 'W1N1'}}, [{id: 's1', pos: {x: 5, y: 5, roomName: 'W1N1'}}],
    {level: 1, my: true, pos: {x: 20, y: 20, roomName: 'W1N1'}}, [], [], genome, {_lastInfraOut: [0, 10, 10, 10, 10]}, {}, [],
  );
  assert.deepEqual(r1, {action: 'skip', placed: 0});

  // Container priority guard: when ext quota remains and 0 ext sites active, container/road choice redirects to ext
  const placedTypes = [];
  const prevLimits = globalThis.CONTROLLER_STRUCTURES;
  globalThis.CONTROLLER_STRUCTURES = {extension: {2: 5}, container: {2: 5}, storage: {2: 0}};
  try {
    const rExt = runInfraStep(
      {name: 'W1N1', getTerrain: () => ({get: () => 0}), find: () => [], createConstructionSite: (x, y, t) => { placedTypes.push(t); return 0; }},
      {pos: {x: 10, y: 10, roomName: 'W1N1'}}, [{id: 's1', pos: {x: 5, y: 5, roomName: 'W1N1'}}],
      {level: 2, my: true, pos: {x: 20, y: 20, roomName: 'W1N1'}}, [], [], genome,
      {_lastInfraOut: [0, -1, 10, -1, 5], deadSites: {}, siteProg: {}}, {}, [],
    );
    assert.equal(rExt.action, 'ext');
    assert.deepEqual(placedTypes, ['extension']);
  } finally {
    globalThis.CONTROLLER_STRUCTURES = prevLimits;
  }

  // Container placement strictly restricted to near source (<=1) or my controller (<=3) and skips deadSites
  const farBias = [-10, -10, 0, -10, 0, 0, 0]; // tries to push away from spawn/source/ctrl toward (46,46)
  const contPick = selectSpatialPlacement('container', farBias, {
    spawn: {pos: {x: 10, y: 10, roomName: 'W1N1'}},
    sources: [{pos: {x: 12, y: 12, roomName: 'W1N1'}}],
    ctrl: {my: true, pos: {x: 25, y: 25, roomName: 'W1N1'}},
    contAndStorage: [], exitTiles: [], occupied: new Set(),
    deadSites: {'W1N1:13,13': 5000}, now: 1000, roomName: 'W1N1',
    isWall: () => false, isSwamp: () => false,
  });
  assert.ok(contPick, 'Container must still find a valid functional-zone tile');
  const nearSrc = sameRoomCheb(contPick, {x: 12, y: 12, roomName: 'W1N1'}) <= 1;
  const nearCtrl = sameRoomCheb(contPick, {x: 25, y: 25, roomName: 'W1N1'}) <= 3;
  assert.ok(nearSrc || nearCtrl, `Container placed outside functional zone: (${contPick.x},${contPick.y})`);
  assert.notDeepEqual({x: contPick.x, y: contPick.y}, {x: 13, y: 13}, 'Must skip blacklisted dead site coordinate');

  // 2) Source physical saturation mask redirects outside creeps while keeping seated miners
  const gSat = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0.1));
  gSat.scalars.footStickiness = 5;
  const satInfo = {
    seatedWork: new Map([['s1', 6]]),
    seatedCount: new Map([['s1', 2]]),
    claimedWork: new Map(),
    enrouteCounts: new Map(),
  };
  const srcCand = {id: 's1', type: 0, pos: {x: 5, y: 5, roomName: 'W1N1'}, srcPos: {x: 5, y: 5, roomName: 'W1N1'}, rawSourcePos: {x: 5, y: 5, roomName: 'W1N1'}, openAdj: 4, range: 1, valueNorm: 1, claimedLoad: 0, urgency: 0};
  const dropCand = {id: 'd1', type: 1, pos: {x: 8, y: 8, roomName: 'W1N1'}, range: 1, valueNorm: 1, claimedLoad: 0, urgency: 1};
  const outsider = {id: 'out', name: 'out', pos: {x: 10, y: 10, roomName: 'W1N1'}, memory: {lt: 's1'}, body: ['work', 'carry', 'move'], store: makeStore(0, 50)};
  const seated = {id: 'in', name: 'in', pos: {x: 6, y: 5, roomName: 'W1N1'}, memory: {lt: 's1'}, body: ['work', 'work'], store: makeStore(0, 0)};
  assert.equal(v4ScoreAndPickFoot(outsider, v4CreepStats(outsider), [srcCand, dropCand], gSat, 1, false, new Map(), satInfo).id, 'd1');
  assert.equal(v4ScoreAndPickFoot(seated, v4CreepStats(seated), [srcCand, dropCand], gSat, 1, false, new Map(), satInfo).id, 's1');

  // openAdj seat limit also masks outsider when work < 6
  const satSeatFull = {
    seatedWork: new Map([['s1', 2]]), seatedCount: new Map([['s1', 1]]),
    claimedWork: new Map([['s1', 2]]), enrouteCounts: new Map([['s1', 1]]),
  };
  const srcTight = {...srcCand, openAdj: 2};
  assert.equal(v4ScoreAndPickFoot(outsider, v4CreepStats(outsider), [srcTight, dropCand], gSat, 1, false, new Map(), satSeatFull).id, 'd1');

  // Spawn/extension urgency floor (0.55 + 0.45*eUrgency) and large drop urgency
  const urgCands = v4BuildFootCandidates({
    room: {name: 'W1N1', energyAvailable: 300, energyCapacityAvailable: 300},
    ctrl: {id: 'hc', pos: {x: 20, y: 20, roomName: 'W1N1'}, ticksToDowngrade: 5000},
    sources: [], drops: [{id: 'bigD', amount: 150, pos: {x: 7, y: 7, roomName: 'W1N1'}}],
    tombs: [], ruins: [],
    structs: [{id: 'sp1', structureType: 'spawn', pos: {x: 10, y: 10, roomName: 'W1N1'}, store: makeStore(250, 300)}],
    sites: [],
  }, new Map(), new Map());
  assert.ok(urgCands.find(c => c.id === 'put:sp1').urgency >= 0.55);
  assert.ok(Math.abs(urgCands.find(c => c.id === 'bigD').urgency - 0.9) < 1e-6);

  // 3) avail=50 with wWork>0, wCarry>0, wMove=0 must return wait, never 1C dead crate
  const no1C = composeContinuousBody([1, 0.5, 0.5, -2, -2, 10], 50, 300, true, {canSpawnClaim: false});
  assert.equal(no1C.action, 'wait');
  assert.equal(no1C.body.length, 0);

  // 4) nav-v4 & supply-v4 split integrity, < 470 lines across all src/*.js, TOTAL_WEIGHTS === 1404
  assert.equal(LEGACY_V4_WEIGHTS, 949);
  assert.equal(TOTAL_WEIGHTS, 1404);
  const srcDir = resolve(import.meta.dirname, '../src');
  const srcFiles = readdirSync(srcDir).filter(f => f.endsWith('.js'));
  assert.ok(srcFiles.includes('nav-v4.js'));
  assert.ok(srcFiles.includes('supply-v4.js'));
  for (const file of srcFiles) {
    const lineCount = readFileSync(resolve(srcDir, file), 'utf8').trimEnd().split('\n').length;
    assert.ok(lineCount < 470, `src/${file} has ${lineCount} lines (must be < 470)`);
  }
  const scriptsDir = resolve(import.meta.dirname, '../scripts');
  for (const file of readdirSync(scriptsDir).filter(f => f.endsWith('.mjs'))) {
    const lineCount = readFileSync(resolve(scriptsDir, file), 'utf8').trimEnd().split('\n').length;
    assert.ok(lineCount < 480, `scripts/${file} has ${lineCount} lines (must be < 480)`);
  }
  const bundle = buildBotBundle(randomWeights(createRng(42), 0.7, TOTAL_WEIGHTS), {maxTicks: 12000});
  assert.doesNotThrow(() => new Function('module', bundle));

  // 5) warm-start 25% prior + 75% fresh random
  const prior = randomWeights(createRng(7), 0.5, TOTAL_WEIGHTS);
  const ws = buildWarmStartPopulation(prior, 24, createRng(99), TOTAL_WEIGHTS);
  assert.equal(ws.warmCount, 6);
  assert.equal(ws.freshCount, 18);
  assert.equal(ws.pop.length, 24);
  assert.deepEqual(ws.pop[0], prior);
  assert.notDeepEqual(ws.pop[1], prior);
});

test('128-core scheduler: resolveKrebsSpawnCommand pinning, flat (item,seed) concurrency, and empty guard', async () => {
  // 1) Linux + tasksetAvailable + workerSlot=130, cpuCount=128 -> taskset -c 2 without duplicating --runner-threads
  const pinned = resolveKrebsSpawnCommand(
    '/opt/krebs',
    ['bench', '--runner-threads', '1', '--seed', '3'],
    {platform: 'linux', tasksetAvailable: true, pinCores: true, workerSlot: 130, cpuCount: 128},
  );
  assert.deepEqual(pinned, {
    command: 'taskset',
    args: ['-c', '2', '/opt/krebs', 'bench', '--runner-threads', '1', '--seed', '3'],
  });
  assert.equal(pinned.args.filter(a => a === '--runner-threads').length, 1);

  const pinnedAddRT = resolveKrebsSpawnCommand(
    '/opt/krebs',
    ['bench', '--seed', '7'],
    {platform: 'linux', tasksetAvailable: true, pinCores: true, workerSlot: 5, cpuCount: 128},
  );
  assert.deepEqual(pinnedAddRT, {
    command: 'taskset',
    args: ['-c', '5', '/opt/krebs', 'bench', '--seed', '7', '--runner-threads', '1'],
  });

  const pinnedEqRT = resolveKrebsSpawnCommand(
    '/opt/krebs',
    ['bench', '--runner-threads=1', '--seed', '7'],
    {platform: 'linux', tasksetAvailable: true, pinCores: true, workerSlot: 1, cpuCount: 4},
  );
  assert.equal(pinnedEqRT.args.filter(a => String(a).startsWith('--runner-threads')).length, 1);

  // macOS (darwin) and --no-pin-cores return raw krebsBin directly
  const macCmd = resolveKrebsSpawnCommand(
    '/opt/krebs',
    ['bench'],
    {platform: 'darwin', tasksetAvailable: true, pinCores: true, workerSlot: 3, cpuCount: 128},
  );
  assert.deepEqual(macCmd, {command: '/opt/krebs', args: ['bench', '--runner-threads', '1']});

  const unpinned = resolveKrebsSpawnCommand(
    '/opt/krebs',
    ['bench'],
    {platform: 'linux', tasksetAvailable: true, pinCores: false, workerSlot: 3, cpuCount: 128},
  );
  assert.deepEqual(unpinned, {command: '/opt/krebs', args: ['bench', '--runner-threads', '1']});

  // 2) Flat 2D (3 items x 6 seeds) reaches in-flight concurrency = 18 and preserves seed & item order
  const rng = createRng(2026);
  const items = [10, 20, 30].map(idx => ({idx, weights: randomWeights(rng, 0.5, TOTAL_WEIGHTS)}));
  const trainSeeds = [3, 2, 7, 11, 13, 17];
  let inFlight = 0;
  let maxInFlight = 0;
  const seenSlots = new Set();
  const seenBundles = [];
  const results = await evalBatch(items, 200, 2, trainSeeds, 'test-world', null, 18, {
    pinOpts: {platform: 'linux', tasksetAvailable: true, pinCores: true, cpuCount: 128},
    evalRunner: async (bundle, seed, maxTicks, world, _wc, opts) => {
      seenBundles.push(bundle);
      seenSlots.add(opts.workerSlot);
      inFlight++;
      if (inFlight > maxInFlight) maxInFlight = inFlight;
      // Earlier seeds finish slower than later seeds to prove ordering is not completion-order dependent
      const delay = (trainSeeds.length - trainSeeds.indexOf(seed)) * 8;
      await new Promise(r => setTimeout(r, delay));
      inFlight--;
      return {seed, score: seed * 10, fitness: seed * 10, cumProgress: seed, rcl: 1, errors: 0};
    },
  });
  assert.equal(maxInFlight, 18, `Expected flat concurrency 18, got ${maxInFlight}`);
  assert.equal(seenSlots.size, 18);
  assert.equal(results.length, 3);
  assert.deepEqual(results.map(r => r.idx), [10, 20, 30]);
  for (const res of results) {
    assert.deepEqual(res.runs.map(r => r.seed), trainSeeds, 'Per-candidate runs must stay in trainSeeds order');
    assert.equal(res.stage, 2);
    assert.equal(res.ticksEvaluated, 200);
  }
  assert.equal(new Set(seenBundles).size, 3, 'Each candidate bundle should be built once and reused across its seeds');

  // 3) Empty items boundary safely returns []
  const emptyRes = await evalBatch([], 200, 1, trainSeeds, 'test-world', null, 18, {
    evalRunner: async () => { throw new Error('Should not be called for empty items'); },
  });
  assert.deepEqual(emptyRes, []);

  // runPool surfaces first error immediately without running unstarted tasks
  let started = 0;
  await assert.rejects(
    () => runPool([
      async () => { started++; throw new Error('boom-0'); },
      async () => { started++; await new Promise(r => setTimeout(r, 10)); },
      async () => { started++; },
    ], 1),
    /boom-0/,
  );
  assert.equal(started, 1);
});

test('phase4 graft: 949->1404 exact zero-error preservation, silent new organs, and exploration activation', () => {
  const rng = createRng(777);
  const oldW = randomWeights(rng, 0.7, LEGACY_V4_WEIGHTS);
  const safeW = upgradeLegacyWeightsV4(oldW, {activateExploration: false});
  assert.equal(safeW.length, TOTAL_WEIGHTS);
  const safeG = decodeGenomeV4(safeW);
  const directG = decodeGenomeV4(oldW);

  // Check exact silent gates on grafted genome
  assert.ok(safeG.scalars.renewFootBias <= -5);
  assert.ok(safeG.scalars.feedFootBias <= -5);
  assert.ok(safeG.scalars.renewActionBias <= -5);
  assert.ok(safeG.scalars.dropActionBias <= -5);
  assert.ok(safeG.scalars.freeTransferBias <= -5);
  assert.ok(safeG.scalars.takeExecGate <= -8);
  assert.ok(safeG.scalars.spawnRelocateGate < 0);

  // Exact numerical equivalence (< 1e-9) vs raw legacy 949 slices
  const spIn = new Array(22).fill(0).map((_, i) => (i % 5) * 0.2);
  const outSafe = forwardSpawnAndInfra(safeG, spIn);
  const outDirect = forwardSpawnAndInfra(directG, spIn);
  for (let i = 0; i < outSafe.spawnOut.length; i++) assert.ok(Math.abs(outSafe.spawnOut[i] - outDirect.spawnOut[i]) < 1e-9);
  for (let i = 0; i < outSafe.infraOut.length; i++) assert.ok(Math.abs(outSafe.infraOut[i] - outDirect.infraOut[i]) < 1e-9);

  // Foot scoring on legacy 19 dims matches old 19-dim dot product even with arbitrary extra 9 dims
  const foot19 = new Array(19).fill(0).map((_, i) => (i % 3) * 0.3);
  const foot28A = foot19.concat([0.2, 0.9, 0, 0, 0.1, 0.8, 0.3, 0.5, 0.7]);
  const foot28B = foot19.concat([0.9, 0.1, 1, 1, 0.9, 0.2, 0.7, 0.0, 0.1]);
  assert.ok(Math.abs(scoreFootCandidate(safeG, foot28A) - scoreFootCandidate(safeG, foot28B)) < 1e-9);

  // Compute manual legacy 19-dim forward to confirm exact row/col copy
  let expectedFoot = oldW[891];
  for (let j = 0; j < 16; j++) {
    let s = oldW[859 + j];
    for (let i = 0; i < 19; i++) s += foot19[i] * oldW[555 + j * 19 + i];
    expectedFoot += Math.tanh(s) * oldW[875 + j];
  }
  assert.ok(Math.abs(scoreFootCandidate(safeG, foot28A) - expectedFoot) < 1e-9);
  assert.ok(Math.abs(scoreTakeOption(safeG, [1, 0, 0.5, 0, 0, 1]) - scoreTakeOption(directG, [1, 0, 0.5, 0, 0, 1])) < 1e-9);
  assert.ok(Math.abs(scoreTransferOption(safeG, [1, 0, 0, 0, 0.5, 1, 0, 0.4]) - scoreTransferOption(directG, [1, 0, 0, 0, 0.5, 1, 0, 0.4])) < 1e-9);

  // Silent grafted genome refuses type 7 and type 8 even when they are the only candidates
  const sp = {id: 'sp1', pos: {x: 10, y: 10, roomName: 'W1N1'}};
  const worker = {id: 'wk', name: 'wk', pos: {x: 12, y: 12, roomName: 'W1N1'}, ticksToLive: 300, body: ['work', 'carry', 'move'], store: makeStore(50, 50)};
  const onlyNew = [
    {id: 'renew:sp1', type: 7, pos: sp.pos, range: 1, target: sp, valueNorm: 0.8, claimedLoad: 0, urgency: 0.8},
    {id: 'feed:o', type: 8, pos: {x: 13, y: 12, roomName: 'W1N1'}, range: 1, target: {id: 'o'}, valueNorm: 1, claimedLoad: 0, urgency: 1},
  ];
  assert.equal(v4ScoreAndPickFoot(worker, v4CreepStats(worker), onlyNew, safeG, 1, false, new Map(), null, {roomEnergyAvail: 300, roomEnergyCap: 300}), null);

  // Exploration mode activates new columns & organs
  const expW = upgradeLegacyWeightsV4(oldW, {rng: createRng(999), activateExploration: true});
  const expG = decodeGenomeV4(expW);
  assert.ok(Math.abs(scoreFootCandidate(expG, foot28A) - scoreFootCandidate(expG, foot28B)) > 1e-6);
  assert.ok(expG.hand.takeMlp.w2.some(v => v !== 0));
  assert.ok(expG.hand.giveMlp.w2.some(v => v !== 0));
  assert.ok(expG.hand.dropMlp.w2.some(v => v !== 0));

  // Checkpoint resume auto-upgrade keeps elites safe & activates non-elites
  const ckpt = {
    population: [oldW.slice(), oldW.slice(), oldW.slice()],
    eliteCache: [{weights: oldW.slice(), meanFitness: 162532.9, ticksEvaluated: 12000, stage: 3}],
    bestEver: {weights: oldW.slice(), meanFitness: 162532.9},
  };
  const up = upgradeLegacyCheckpoint(ckpt, 1, createRng(55));
  assert.equal(up.upgraded, 3);
  assert.equal(up.population[0].length, TOTAL_WEIGHTS);
  assert.equal(decodeGenomeV4(up.population[0]).scalars.spawnRelocateGate, -6);
  assert.equal(decodeGenomeV4(up.eliteCache[0].weights).scalars.takeExecGate, -9);
  assert.equal(up.eliteCache[0].meanFitness, 162532.9);
  assert.ok(decodeGenomeV4(up.population[1]).hand.dropMlp.w2.some(v => v !== 0));

  // Legacy warm-start upgrades slot 0 safely and activates rest
  const ws = buildWarmStartPopulation(oldW, 8, createRng(12), TOTAL_WEIGHTS);
  assert.equal(ws.upgradedFromLegacy, true);
  assert.equal(ws.pop[0].length, TOTAL_WEIGHTS);
  assert.equal(decodeGenomeV4(ws.pop[0]).scalars.renewFootBias, -30);
});

test('phase4 counterexample 1: same-tick pickup/withdraw/harvest blocks creep.drop', () => {
  const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0));
  genome.hand.dropMlp.b2 = 10; // huge positive drop score
  genome.scalars.dropActionBias = 10;
  genome.scalars.takeExecGate = -9;

  // Case A: pickup on this tick -> MUST NOT call drop
  let droppedA = false;
  const cA = {
    id: 'a', name: 'a', pos: {x: 10, y: 10, roomName: 'W1N1'},
    body: ['carry', 'move'], store: makeStore(0, 50),
    pickup: () => 0, drop: () => { droppedA = true; return 0; },
  };
  const hrA = runCreepHandSlots(
    cA, v4CreepStats(cA),
    {sources: [], drops: [{id: 'd1', amount: 40, pos: {x: 10, y: 10, roomName: 'W1N1'}}], tombs: [], ruins: [], structs: [], sites: [], ctrl: null, room: {name: 'W1N1'}, livingCreeps: [cA], mem: {}},
    genome, createTrafficContext([cA], 'W1N1'), {creepTransfers: new Set()},
  );
  assert.equal(hrA.didTake, true);
  assert.equal(droppedA, false, 'Must not drop on same tick as pickup');

  // Case B: withdraw on this tick -> MUST NOT call drop
  let droppedB = false;
  const cB = {
    id: 'b', name: 'b', pos: {x: 10, y: 10, roomName: 'W1N1'},
    body: ['carry', 'move'], store: makeStore(20, 50),
    withdraw: () => 0, drop: () => { droppedB = true; return 0; },
  };
  const hrB = runCreepHandSlots(
    cB, v4CreepStats(cB),
    {sources: [], drops: [], tombs: [], ruins: [], structs: [{id: 'ct1', structureType: 'container', pos: {x: 10, y: 11, roomName: 'W1N1'}, store: makeStore(100, 2000)}], sites: [], ctrl: null, room: {name: 'W1N1'}, livingCreeps: [cB], mem: {}},
    genome, createTrafficContext([cB], 'W1N1'), {creepTransfers: new Set()},
  );
  assert.equal(hrB.didTake, true);
  assert.equal(droppedB, false, 'Must not drop on same tick as withdraw');

  // Case C: harvest on this tick -> MUST NOT call drop
  let droppedC = false;
  const cC = {
    id: 'c', name: 'c', pos: {x: 10, y: 10, roomName: 'W1N1'},
    body: ['work', 'carry', 'move'], store: makeStore(10, 50),
    harvest: () => 0, drop: () => { droppedC = true; return 0; },
  };
  const hrC = runCreepHandSlots(
    cC, v4CreepStats(cC),
    {sources: [{id: 's1', energy: 3000, pos: {x: 10, y: 11, roomName: 'W1N1'}}], drops: [], tombs: [], ruins: [], structs: [], sites: [], ctrl: null, room: {name: 'W1N1'}, livingCreeps: [cC], mem: {}},
    genome, createTrafficContext([cC], 'W1N1'), {creepTransfers: new Set()},
  );
  assert.equal(hrC.didWork, true);
  assert.equal(droppedC, false, 'Must not drop on same tick as harvest');
});

test('phase4 counterexample 2: continuous-field drop at worker feet, hauler no-steal, worker pickup+build', () => {
  const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0));
  // Configure 8-neuron takeMlp using ONLY continuous unlabeled features:
  // idx 0 = myWork/6, idx 9 = hungryWork -> worker (myWork>0) scores high, hauler next to hungry worker scores low!
  genome.hand.takeMlp.w1.fill(0); genome.hand.takeMlp.b1.fill(0); genome.hand.takeMlp.w2.fill(0); genome.hand.takeMlp.b2 = 0;
  genome.hand.takeMlp.w1[0] = 6.0;  // neuron 0 responds to myWork
  genome.hand.takeMlp.w1[9] = -8.0; // neuron 0 suppressed when another worker is hungry nearby
  genome.hand.takeMlp.w2[0] = 2.0;
  genome.scalars.takeExecGate = 0.0;
  // Configure dropMlp: respond positively when hungryWork (idx 7) > 0 and myWork (idx 0) === 0
  genome.hand.dropMlp.w1.fill(0); genome.hand.dropMlp.b1.fill(0); genome.hand.dropMlp.w2.fill(0); genome.hand.dropMlp.b2 = -0.5;
  genome.hand.dropMlp.w1[0] = -6.0;
  genome.hand.dropMlp.w1[7] = 6.0;
  genome.hand.dropMlp.w2[0] = 3.0;
  genome.scalars.dropActionBias = 0;
  genome.scalars.freeTransferBias = -30;
  genome.hand.work = new Array(16).fill(0);
  genome.hand.work[4] = 2; // build score

  const site = {id: 'extSite', structureType: 'extension', progress: 0, progressTotal: 3000, pos: {x: 15, y: 15, roomName: 'W1N1'}};
  const builder = {
    id: 'bld', name: 'bld', pos: {x: 14, y: 15, roomName: 'W1N1'},
    body: ['work', 'work', 'carry'], store: makeStore(0, 50),
    pickup: () => 0, build: () => 0, drop: () => { throw new Error('worker should not drop'); },
  };
  const haulerPos = {x: 14, y: 16, roomName: 'W1N1'};
  let haulerDropped = false;
  const fullHauler = {
    id: 'fh', name: 'fh', pos: haulerPos,
    body: ['carry', 'carry', 'move'], store: makeStore(100, 100),
    transfer: () => -1, drop: (rt) => { if (rt === 'energy') { haulerDropped = true; return 0; } return -1; },
  };
  const mem = {dropActions: 0};
  const baseCtx = {sources: [], drops: [], tombs: [], ruins: [], structs: [], sites: [site], ctrl: null, room: {name: 'W1N1'}, mem};

  // Step 1: full hauler passes empty worker near extension site -> drops whole carry pack!
  const hrFull = runCreepHandSlots(fullHauler, v4CreepStats(fullHauler), {...baseCtx, livingCreeps: [fullHauler, builder]}, genome, createTrafficContext([fullHauler, builder], 'W1N1'), {creepTransfers: new Set()});
  assert.equal(haulerDropped, true, 'Full hauler must drop energy near hungry worker at site');
  assert.equal(hrFull.didTransfer, true);
  assert.equal(mem.dropActions, 1);

  // Step 2: empty hauler passes that drop next to hungry worker -> MUST refuse to steal (< takeExecGate)!
  const dropPile = {id: 'dp1', amount: 100, pos: haulerPos};
  let haulerStole = false;
  const emptyHauler = {
    id: 'eh', name: 'eh', pos: haulerPos,
    body: ['carry', 'carry', 'move'], store: makeStore(0, 100),
    pickup: () => { haulerStole = true; return 0; },
  };
  const hrEmpty = runCreepHandSlots(emptyHauler, v4CreepStats(emptyHauler), {...baseCtx, drops: [dropPile], livingCreeps: [emptyHauler, builder]}, genome, createTrafficContext([emptyHauler, builder], 'W1N1'), {creepTransfers: new Set()});
  assert.equal(haulerStole, false, 'Empty hauler must NOT steal drop at hungry worker feet');
  assert.equal(hrEmpty.didTake, false);

  // Step 3: 2W1C worker picks up AND builds concurrently on the same tick!
  const hrBuild = runCreepHandSlots(builder, v4CreepStats(builder), {...baseCtx, drops: [dropPile], livingCreeps: [emptyHauler, builder]}, genome, createTrafficContext([emptyHauler, builder], 'W1N1'), {creepTransfers: new Set()});
  assert.equal(hrBuild.didTake, true, 'Worker must pick up energy');
  assert.equal(hrBuild.didWork, true, 'Worker must build concurrently on same tick');
  assert.equal(hrBuild.handCount, 2);

  // Verify field context excludes self properly
  const sm = new Map([[builder, v4CreepStats(builder)], [emptyHauler, v4CreepStats(emptyHauler)]]);
  const fCtx = v4CreateFieldContext({...baseCtx, livingCreeps: [emptyHauler, builder]}, sm);
  assert.ok(v4LocalSupplyField(haulerPos, 'W1N1', fCtx, {excludeCreep: emptyHauler}).hungryWork > 0.3);
  assert.equal(v4LocalSupplyField(haulerPos, 'W1N1', fCtx, {excludeCreep: builder}).hungryWork, 0);
});

test('phase4 counterexample 3: spawn renew physical hard bounds & competition vs spawnDrive', () => {
  const spawn = {id: 'sp1', spawning: null, pos: {x: 10, y: 10, roomName: 'W1N1'}};
  const makeC = (body, ttl) => ({id: 'c', name: 'c', spawning: false, ticksToLive: ttl, pos: {x: 10, y: 11, roomName: 'W1N1'}, body, store: makeStore(0, 50)});

  // 1) CLAIM part forbidden
  const claimer = makeC(['claim', 'move'], 200);
  assert.equal(canPhysicallyRenew(spawn, claimer, v4CreepStats(claimer), 500), false);
  // 2) TTL overflow > 1500 forbidden (bodySize=3 -> +200 -> 1301+200=1501 > 1500)
  const nearFull = makeC(['work', 'carry', 'move'], 1301);
  assert.equal(canPhysicallyRenew(spawn, nearFull, v4CreepStats(nearFull), 500), false);
  const exactFit = makeC(['work', 'carry', 'move'], 1300);
  assert.equal(canPhysicallyRenew(spawn, exactFit, v4CreepStats(exactFit), 500), true);
  // 3) Insufficient energy for 1 renew tick (cost=200, size=3 -> ceil(200/2.5/3)=27)
  assert.equal(canPhysicallyRenew(spawn, exactFit, v4CreepStats(exactFit), 26), false);
  assert.equal(canPhysicallyRenew(spawn, exactFit, v4CreepStats(exactFit), 27), true);
  // 4) Busy spawn returns null from v4PickRenewCandidate
  const genome = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0));
  genome.hand.renew = [2, 1, 0, 0, 0, 0];
  genome.scalars.renewActionBias = 0.5;
  const sm = new Map([[exactFit, v4CreepStats(exactFit)]]);
  assert.equal(v4PickRenewCandidate({...spawn, spawning: {name: 'x'}}, [exactFit], sm, 300, 300, genome), null);

  // 5) Free spawn picks highest-scoring legal creep and outbids lower spawnDrive
  const picked = v4PickRenewCandidate(spawn, [claimer, nearFull, exactFit], new Map([
    [claimer, v4CreepStats(claimer)], [nearFull, v4CreepStats(nearFull)], [exactFit, v4CreepStats(exactFit)],
  ]), 300, 300, genome);
  assert.ok(picked && picked.creep === exactFit && picked.score > 2.5);
});

test('phase4 tick-0 spawn relocation selector and world.bin byte-patching CRC check', () => {
  const walls = new Uint8Array(2500);
  const swamps = new Uint8Array(2500);
  const roomGeo = {
    roomName: 'W9N9', defaultSpawn: {x: 22, y: 25}, ctrl: {x: 34, y: 35},
    sources: [{x: 10, y: 20}, {x: 30, y: 20}], exits: [{x: 0, y: 25}], walls, swamps,
  };
  const gSilent = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0));
  gSilent.scalars.spawnRelocateGate = -1;
  assert.deepEqual(selectInitialSpawnPos(gSilent, roomGeo), {x: 22, y: 25});

  const gReloc = decodeGenomeV4(new Array(TOTAL_WEIGHTS).fill(0));
  gReloc.scalars.spawnRelocateGate = 1;
  gReloc.infra.fields.spawn = [2, 2, 2, 2, 0, 0.5, 0.5]; // pull close to midpoint of both sources + ctrl
  const moved = selectInitialSpawnPos(gReloc, roomGeo);
  assert.ok(moved && (moved.x !== 22 || moved.y !== 25), 'Should relocate off default spawn');
  assert.ok(moved.x >= 4 && moved.x <= 45 && moved.y >= 4 && moved.y <= 45);

  // Synthetic world.bin with both bot section and 0x43 Spawn1 section
  const botStr = '/*__EVO_V4_TEMPLATE_BOT_7C1A9D3B__*/\nmodule.exports.loop = function () {};\n';
  const botVal = Buffer.concat([Buffer.from([5, botStr.length]), Buffer.from(botStr, 'utf8')]);
  const makeSec = (tag, payload) => {
    const h = Buffer.alloc(9); h[0] = tag; h.writeBigUInt64LE(BigInt(payload.length), 1);
    return Buffer.concat([h, payload, Buffer.alloc(4)]);
  };
  const spawnPayload = Buffer.from([0x02, 0x05, 0x05, ...Buffer.from('spawn'), 0x03, 0x04, 22 * 2, 0x04, 0x04, 25 * 2, 0x00, 0x04, ...Buffer.from('name'), 0x05, 0x06, ...Buffer.from('Spawn1')]);
  const fakeWorld = Buffer.concat([Buffer.from('CHITINW\x01', 'latin1'), makeSec(0x42, botVal), makeSec(0x43, spawnPayload), Buffer.from([0])]);
  const tpl = makeWorldTemplate(fakeWorld, botStr, roomGeo);
  assert.ok(tpl.spawnPatch, 'Must locate Spawn1 coord offsets');
  const tmpDir = resolve(process.env.CANVAS_TASK_ARTIFACTS || '/tmp', 'v4-spawn-patch-unit');
  const patchedPath = writePatchedSnapshot(tpl, 'module.exports.loop = () => {};', tmpDir, {x: 19, y: 27});
  const patchedBuf = readFileSync(patchedPath);
  const mIdx = patchedBuf.indexOf(Buffer.from('\x00\x04name\x05\x06Spawn1', 'latin1'));
  assert.equal(patchedBuf[mIdx - 4], 19 * 2);
  assert.equal(patchedBuf[mIdx - 1], 27 * 2);
});
