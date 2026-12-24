/**
 * evo-v4 roleless runtime loop:
 * spawn brain -> infra brain & heat map -> foot scorer (0-MOVE first, then mobile/tugs)
 * -> 3 concurrent hand slots -> flushTraffic -> EVO_END telemetry.
 */
import {composeContinuousBody, formatBodyRecipe, forwardSpawnAndInfra, v4Clamp01} from './genome-v4.js';
import {createTrafficContext, flushTraffic, pv4Cheb, pv4OkCode, pv4WallMask, requestMoveTo} from './physics-v4.js';
import {executeTugStep, spawnWithDirections} from './tug-v4.js';
import {runInfraStep, recordHeatMap} from './infra-v4.js';
import {runCreepHandSlots, v4BuildFootCandidates, v4CreepStats, v4EnergyOf, v4IsNearAny, v4ScoreAndPickFoot} from './hands-v4.js';

const V4_RCL_COST = [0, 200, 45000, 135000, 405000, 1215000, 3645000, 10935000];

function v4CumProgress(rcl, progress) {
  let total = progress > 0 ? progress : 0;
  for (let i = 1; i < rcl; i++) total += V4_RCL_COST[i] || 0;
  return total;
}

function v4InitMemory(roomName) {
  if (!Memory.v4 || Memory.v4.roomName !== roomName || Game.time <= 1) {
    Memory.v4 = {
      roomName, seq: 0, spawnWaitTicks: 0,
      rcl2Tick: null, rcl3Tick: null, rcl4Tick: null, rcl5Tick: null,
      swampRatio: null, uniqueBodies: {}, zeroMoveSpawned: 0, pullActions: 0,
      concurrentHandFootTicks: 0, dualHandTicks: 0,
      harvestedEnergy: 0, deliveredSpawnEnergy: 0,
      extPlaced: 0, contPlaced: 0, storagePlaced: 0, roadsPlaced: 0,
      heat: {},
    };
  }
  return Memory.v4;
}

function v4ComputeSwampRatio(room) {
  const terrain = room.getTerrain ? room.getTerrain() : null;
  if (!terrain) return 0;
  const wallM = pv4WallMask();
  const swampM = typeof TERRAIN_MASK_SWAMP !== 'undefined' ? TERRAIN_MASK_SWAMP : 2;
  let walkable = 0;
  let swamp = 0;
  for (let y = 1; y <= 48; y++) {
    for (let x = 1; x <= 48; x++) {
      const t = terrain.get(x, y);
      if (t === wallM) continue;
      walkable++;
      if (t === swampM) swamp++;
    }
  }
  return walkable > 0 ? swamp / walkable : 0;
}

function v4OpenAdjCount(pos, terrain) {
  const wallM = pv4WallMask();
  let n = 0;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0) continue;
      const nx = pos.x + dx;
      const ny = pos.y + dy;
      if (nx < 1 || ny < 1 || nx > 48 || ny > 48) continue;
      if (terrain && terrain.get(nx, ny) === wallM) continue;
      n++;
    }
  }
  return Math.max(1, n);
}

function v4BuildSpawnInputs(ctx) {
  const {room, spawn, ctrl, sources, creeps, sites, structs, drops, mem} = ctx;
  const rcl = ctrl.level || 1;
  const progRatio = ctrl.progressTotal > 0 ? ctrl.progress / ctrl.progressTotal : 0;
  const eAvail = room.energyAvailable || 0;
  const eCap = Math.max(1, room.energyCapacityAvailable || 300);
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';

  let totalWork = 0, totalCarry = 0, totalMove = 0, immobileCount = 0, spawnNearImmobile = 0, srcSatWork = 0;
  for (const c of creeps) {
    const st = v4CreepStats(c);
    totalWork += st.work;
    totalCarry += st.carryParts;
    totalMove += st.move;
    if (st.isImmobile) {
      immobileCount++;
      if (!c.spawning && spawn && pv4Cheb(c.pos, spawn.pos) <= 2 && c.memory && !c.memory.atGoal) spawnNearImmobile++;
    }
    if (!c.spawning && st.work > 0 && v4IsNearAny(c.pos, sources, 1)) srcSatWork += st.work;
  }

  let groundAndContEnergy = 0, bufferEnergy = 0, maintainTotal = 0, damagedCount = 0;
  for (const d of drops) groundAndContEnergy += d.amount || 0;
  for (const s of structs) {
    if (s.structureType === contT) {
      if (v4IsNearAny(s.pos, sources, 1)) groundAndContEnergy += v4EnergyOf(s);
      if (pv4Cheb(s.pos, ctrl.pos) <= 3) bufferEnergy += v4EnergyOf(s);
      maintainTotal++;
      if (s.hitsMax > 0 && s.hits < s.hitsMax * 0.6) damagedCount++;
    } else if (s.structureType === storT) {
      bufferEnergy += v4EnergyOf(s);
    } else if (s.structureType === roadT) {
      maintainTotal++;
      if (s.hitsMax > 0 && s.hits < s.hitsMax * 0.6) damagedCount++;
    }
  }

  let constructionRemaining = 0;
  for (const si of sites) constructionRemaining += Math.max(0, (si.progressTotal || 0) - (si.progress || 0));
  const maxTicks = (__CFG && __CFG.maxTicks) || 4000;
  return [
    v4Clamp01(rcl / 8), v4Clamp01(progRatio), v4Clamp01(eAvail / eCap), v4Clamp01(eCap / 1800),
    v4Clamp01(Game.time / maxTicks), v4Clamp01(mem.swampRatio || 0), v4Clamp01(creeps.length / 20),
    v4Clamp01(totalWork / Math.max(1, sources.length * 8)), v4Clamp01(totalCarry / 40), v4Clamp01(totalMove / 40),
    v4Clamp01(immobileCount / 10), v4Clamp01(spawnNearImmobile / 4),
    v4Clamp01(srcSatWork / Math.max(1, sources.length * 5)), v4Clamp01(groundAndContEnergy / 2000),
    v4Clamp01((eCap - eAvail) / eCap), v4Clamp01(constructionRemaining / 5000),
    v4Clamp01(bufferEnergy / 10000), v4Clamp01(maintainTotal > 0 ? damagedCount / maintainTotal : 0),
  ];
}

function runTickV4(genome, cfg) {
  const spawnNames = Object.keys(Game.spawns || {});
  if (!spawnNames.length) return;
  const spawn = Game.spawns[spawnNames[0]];
  const room = spawn.room;
  const ctrl = room.controller;
  if (!ctrl) return;

  const mem = v4InitMemory(room.name);
  const rcl = ctrl.level || 1;
  const progress = ctrl.progress || 0;
  if (rcl >= 2 && mem.rcl2Tick === null) mem.rcl2Tick = Game.time;
  if (rcl >= 3 && mem.rcl3Tick === null) mem.rcl3Tick = Game.time;
  if (rcl >= 4 && mem.rcl4Tick === null) mem.rcl4Tick = Game.time;
  if (rcl >= 5 && mem.rcl5Tick === null) mem.rcl5Tick = Game.time;
  if (mem.swampRatio === null) mem.swampRatio = v4ComputeSwampRatio(room);

  const sources = room.find(FIND_SOURCES) || [];
  const structs = room.find(FIND_STRUCTURES) || [];
  const sites = room.find(FIND_CONSTRUCTION_SITES) || [];
  const drops = typeof FIND_DROPPED_RESOURCES !== 'undefined' ? (room.find(FIND_DROPPED_RESOURCES) || []) : [];
  const tombs = typeof FIND_TOMBSTONES !== 'undefined' ? (room.find(FIND_TOMBSTONES) || []) : [];
  const ruins = typeof FIND_RUINS !== 'undefined' ? (room.find(FIND_RUINS) || []) : [];
  const creeps = Object.keys(Game.creeps || {}).map(k => Game.creeps[k]).filter(Boolean);
  const livingCreeps = creeps.filter(c => !c.spawning && c.room && c.room.name === room.name);

  const spawnInputs = v4BuildSpawnInputs({room, spawn, ctrl, sources, creeps, sites, structs, drops, mem});
  const {spawnOut, infraOut} = forwardSpawnAndInfra(genome, spawnInputs);
  mem._lastInfraOut = infraOut;

  let hasSelfMobileHelper = false;
  for (const c of creeps) {
    const st = v4CreepStats(c);
    if (st.move >= 1 && (st.work >= 1 || st.carryParts >= 1)) { hasSelfMobileHelper = true; break; }
  }

  if (!spawn.spawning) {
    const decision = composeContinuousBody(
      spawnOut, room.energyAvailable || 0, room.energyCapacityAvailable || 300,
      hasSelfMobileHelper, {waitTicks: mem.spawnWaitTicks || 0, patienceTicks: genome.scalars.patienceTicks},
    );
    if (decision.action === 'wait') {
      mem.spawnWaitTicks = (mem.spawnWaitTicks || 0) + 1;
    } else if (decision.action === 'spawn' && decision.body.length > 0) {
      const targetPos = sources.length ? sources[0].pos : ctrl.pos;
      const res = spawnWithDirections(spawn, decision.body, 'c' + (mem.seq + 1), {memory: {}}, targetPos, room);
      if (res === pv4OkCode()) {
        mem.seq++;
        mem.spawnWaitTicks = 0;
        const recipe = formatBodyRecipe(decision.body);
        mem.uniqueBodies[recipe] = (mem.uniqueBodies[recipe] || 0) + 1;
        if (!decision.body.includes(typeof MOVE !== 'undefined' ? MOVE : 'move')) mem.zeroMoveSpawned++;
      }
    } else {
      mem.spawnWaitTicks = 0;
    }
  }

  const heatExcludedSet = new Set([spawn.pos.x + ',' + spawn.pos.y, ctrl.pos.x + ',' + ctrl.pos.y]);
  for (const s of sources) heatExcludedSet.add(s.pos.x + ',' + s.pos.y);
  recordHeatMap(mem.heat, livingCreeps, heatExcludedSet, genome.scalars.fatigueRoadWeight);
  if (Game.time % 5 === 0) runInfraStep(room, spawn, sources, ctrl, structs, sites, genome, mem, heatExcludedSet);

  const tc = createTrafficContext(livingCreeps, room.name);
  const terrain = room.getTerrain ? room.getTerrain() : null;
  const srcOpenAdj = new Map();
  for (const s of sources) srcOpenAdj.set(s.id, v4OpenAdjCount(s.pos, terrain));
  const claimedCounts = new Map();
  const claimedEnergy = new Map();
  const ctx = {room, spawn, ctrl, sources, structs, sites, drops, tombs, ruins, livingCreeps, mem, srcOpenAdj};
  const immobileList = [];
  const mobileList = [];
  const statsMap = new Map();
  for (const c of livingCreeps) {
    const st = v4CreepStats(c);
    statsMap.set(c, st);
    (st.isImmobile ? immobileList : mobileList).push(c);
  }
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const hasNearContEnergy = (c) => structs.some(s => (s.structureType === contT || s.structureType === storT) && pv4Cheb(c.pos, s.pos) <= 1 && v4EnergyOf(s) >= 20);
  const claimPick = (pick, st) => {
    if (!pick) return;
    claimedCounts.set(pick.id, (claimedCounts.get(pick.id) || 0) + 1);
    if (pick.type === 1) claimedEnergy.set(pick.id, (claimedEnergy.get(pick.id) || 0) + st.free);
    if (pick.type === 2) claimedEnergy.set(pick.id, (claimedEnergy.get(pick.id) || 0) + st.energy);
  };

  const tugTargets = [];
  for (const c of immobileList) {
    const st = statsMap.get(c);
    const pick = v4ScoreAndPickFoot(c, st, v4BuildFootCandidates(ctx, claimedCounts, claimedEnergy), genome, genome.scalars.claimScale, true);
    if (c.memory) c.memory.lt = pick ? pick.id : null;
    if (!pick) continue;
    claimPick(pick, st);
    const atGoal = pv4Cheb(c.pos, pick.pos) <= pick.range;
    if (c.memory) c.memory.atGoal = atGoal;
    if (!atGoal) {
      tugTargets.push({
        id: 'tug:' + (c.id || c.name), type: 5, pos: c.pos, range: 1, passenger: c,
        desiredGoal: {pos: pick.pos, range: pick.range}, valueNorm: v4Clamp01(st.work / 5),
        claimedLoad: 0, urgency: pv4Cheb(c.pos, spawn.pos) <= 2 ? 1 : 0.3, claimed: false,
      });
    }
  }
  for (const c of mobileList) {
    const st = statsMap.get(c);
    const cands = v4BuildFootCandidates(ctx, claimedCounts, claimedEnergy).concat(tugTargets);
    const pick = v4ScoreAndPickFoot(c, st, cands, genome, genome.scalars.claimScale, hasNearContEnergy(c));
    if (c.memory) c.memory.lt = pick ? pick.id : null;
    if (!pick) continue;
    if (pick.type === 5) { pick.claimed = true; executeTugStep(c, pick.passenger, pick.desiredGoal, tc); }
    else { claimPick(pick, st); requestMoveTo(c, pick.pos, pick.range, tc); }
  }

  const tickLocks = {creepTransfers: new Set()};
  const handResults = new Map();
  for (const c of livingCreeps) handResults.set(c.name || c.id, runCreepHandSlots(c, statsMap.get(c), ctx, genome, tc, tickLocks));

  const movedList = flushTraffic(tc);
  const movedNames = new Set();
  for (const m of movedList) { movedNames.add(m.name); if (m.pull) mem.pullActions++; }
  for (const c of livingCreeps) {
    const name = c.name || c.id;
    const hr = handResults.get(name);
    if (!hr) continue;
    if (hr.handCount >= 2) mem.dualHandTicks++;
    if ((movedNames.has(name) && hr.handCount >= 1) || hr.handCount >= 2) mem.concurrentHandFootTicks++;
  }

  const maxTicks = (cfg && cfg.maxTicks) || 4000;
  if (Game.time === maxTicks) {
    const cum = v4CumProgress(rcl, progress);
    const bonus = (tick, mult) => (tick !== null && tick >= 1 && tick <= maxTicks ? (maxTicks - tick) * mult : 0);
    const rcl2Bonus = bonus(mem.rcl2Tick, 0.05);
    const rcl3Bonus = bonus(mem.rcl3Tick, 12);
    const rcl4Bonus = bonus(mem.rcl4Tick, 35);
    const rcl5Bonus = bonus(mem.rcl5Tick, 100);
    const score = cum + rcl2Bonus + rcl3Bonus + rcl4Bonus + rcl5Bonus;
    const fitness = cum > 0 ? score : Math.min(0.99, mem.harvestedEnergy * 0.0005 + mem.deliveredSpawnEnergy * 0.002);
    console.log('EVO_END:' + JSON.stringify({
      tick: Game.time, rcl, progress, cumProgress: cum,
      rcl2Bonus, rcl3Bonus, rcl4Bonus, rcl5Bonus,
      score: Number(score.toFixed(4)), fitness: Number(fitness.toFixed(4)),
      rcl2Tick: mem.rcl2Tick, rcl3Tick: mem.rcl3Tick, rcl4Tick: mem.rcl4Tick, rcl5Tick: mem.rcl5Tick,
      creeps: creeps.length, totalSpawned: mem.seq, uniqueBodies: mem.uniqueBodies,
      zeroMoveSpawned: mem.zeroMoveSpawned, pullActions: mem.pullActions,
      concurrentHandFootTicks: mem.concurrentHandFootTicks, dualHandTicks: mem.dualHandTicks,
      harvestedEnergy: mem.harvestedEnergy, deliveredSpawnEnergy: mem.deliveredSpawnEnergy,
      extPlaced: mem.extPlaced, contPlaced: mem.contPlaced, storagePlaced: mem.storagePlaced, roadsPlaced: mem.roadsPlaced,
      sites: sites.length, swampRatio: Number((mem.swampRatio || 0).toFixed(4)),
    }));
  }
}

export {runTickV4, v4ComputeSwampRatio, v4CumProgress};
