/**
 * evo-v4 roleless multi-room runtime loop:
 * world intel -> 22-dim spawn/infra brain -> per-room heat map & focused infra
 * -> 19-dim foot scorer (0-MOVE first, then mobile/tugs) -> 4 concurrent hand slots
 * -> flushTraffic -> EVO_END telemetry with built structures & remote mining metrics.
 */
import {composeContinuousBody, formatBodyRecipe, forwardSpawnAndInfra, v4Clamp01} from './genome-v4.js';
import {createTrafficContext, flushTraffic, pv4OkCode, pv4WallMask, requestMoveTo} from './physics-v4.js';
import {executeTugStep, spawnWithDirections} from './tug-v4.js';
import {recordHeatMapByRoom, runInfraStep} from './infra-v4.js';
import {
  runCreepHandSlots,
  v4BuildFootCandidates,
  v4CreepStats,
  v4EnergyOf,
  v4IsNearAny,
  v4ScoreAndPickFoot,
} from './hands-v4.js';
import {v4CreateFieldContext, v4PickRenewCandidate} from './supply-v4.js';
import {sameRoomCheb, updateWorldIntel, worldOpenAdjCount} from './world-v4.js';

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
      harvestedEnergy: 0, remoteHarvestedEnergy: 0, deliveredSpawnEnergy: 0,
      reserveActions: 0, renewActions: 0, dropActions: 0,
      extPlaced: 0, contPlaced: 0, storagePlaced: 0, roadsPlaced: 0,
      heat: {}, intel: {}, siteProg: {}, deadSites: {},
    };
  }
  if (!Memory.v4.intel || typeof Memory.v4.intel !== 'object') Memory.v4.intel = {};
  if (!Memory.v4.heat || typeof Memory.v4.heat !== 'object') Memory.v4.heat = {};
  if (!Memory.v4.siteProg || typeof Memory.v4.siteProg !== 'object') Memory.v4.siteProg = {};
  if (!Memory.v4.deadSites || typeof Memory.v4.deadSites !== 'object') Memory.v4.deadSites = {};
  return Memory.v4;
}

function v4ComputeSwampRatio(room) {
  const terrain = room.getTerrain ? room.getTerrain() : null;
  if (!terrain) return 0;
  const wallM = pv4WallMask();
  const swampM = typeof TERRAIN_MASK_SWAMP !== 'undefined' ? TERRAIN_MASK_SWAMP : 2;
  let walkable = 0, swamp = 0;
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

function v4BuildSpawnInputs(ctx) {
  const {
    room, spawn, ctrl, homeSources, remoteSources, allDrops,
    homeStructs, allStructs, allSites, creeps, mem, worldInfo,
  } = ctx;
  const rcl = ctrl.level || 1;
  const progRatio = ctrl.progressTotal > 0 ? ctrl.progress / ctrl.progressTotal : 0;
  const eAvail = room.energyAvailable || 0;
  const eCap = Math.max(1, room.energyCapacityAvailable || 300);
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';

  let totalWork = 0, totalCarry = 0, totalMove = 0, activeClaimParts = 0;
  let immobileCount = 0, spawnNearImmobile = 0, homeSrcSatWork = 0, remoteSrcSatWork = 0;
  for (const c of creeps) {
    const st = v4CreepStats(c);
    totalWork += st.work;
    totalCarry += st.carryParts;
    totalMove += st.move;
    activeClaimParts += st.claim;
    if (st.isImmobile) {
      immobileCount++;
      if (!c.spawning && spawn && sameRoomCheb(c.pos, spawn.pos) <= 2 && c.memory && !c.memory.atGoal) {
        spawnNearImmobile++;
      }
    }
    if (!c.spawning && st.work > 0) {
      if (v4IsNearAny(c.pos, homeSources, 1)) homeSrcSatWork += st.work;
      else if (v4IsNearAny(c.pos, remoteSources, 1)) remoteSrcSatWork += st.work;
    }
  }

  let allGroundAndSrcContEnergy = 0, maintainTotal = 0, damagedCount = 0;
  for (const d of allDrops) allGroundAndSrcContEnergy += d.amount || 0;
  const allSafeSources = homeSources.concat(remoteSources);
  for (const s of allStructs) {
    if (s.structureType === contT) {
      if (v4IsNearAny(s.pos, allSafeSources, 1)) allGroundAndSrcContEnergy += v4EnergyOf(s);
      maintainTotal++;
      if (s.hitsMax > 0 && s.hits < s.hitsMax * 0.6) damagedCount++;
    } else if (s.structureType === roadT) {
      maintainTotal++;
      if (s.hitsMax > 0 && s.hits < s.hitsMax * 0.6) damagedCount++;
    }
  }

  let homeBufferEnergy = 0;
  for (const s of homeStructs) {
    if (s.structureType === storT) homeBufferEnergy += v4EnergyOf(s);
    else if (s.structureType === contT && sameRoomCheb(s.pos, ctrl.pos) <= 3) homeBufferEnergy += v4EnergyOf(s);
  }

  let constructionRemaining = 0;
  for (const si of allSites) constructionRemaining += Math.max(0, (si.progressTotal || 0) - (si.progress || 0));

  const remoteSafeSources = worldInfo.remoteSafeSources || 0;
  const totalKnownSafeSources = homeSources.length + remoteSafeSources;
  const reservableCount = worldInfo.reservableRemoteCount || 0;
  return [
    v4Clamp01(rcl / 8),
    v4Clamp01(progRatio),
    v4Clamp01(eAvail / eCap),
    v4Clamp01(eCap / 1800),
    v4Clamp01(mem.swampRatio || 0),
    v4Clamp01(creeps.length / 30),
    v4Clamp01(totalWork / Math.max(1, totalKnownSafeSources * 6)),
    v4Clamp01(totalCarry / 50),
    v4Clamp01(totalMove / 50),
    v4Clamp01(immobileCount / 10),
    v4Clamp01(spawnNearImmobile / 4),
    v4Clamp01(homeSrcSatWork / Math.max(1, homeSources.length * 5)),
    v4Clamp01(allGroundAndSrcContEnergy / 3000),
    v4Clamp01((eCap - eAvail) / eCap),
    v4Clamp01(constructionRemaining / 6000),
    v4Clamp01(homeBufferEnergy / 20000),
    v4Clamp01(maintainTotal > 0 ? damagedCount / maintainTotal : 0),
    v4Clamp01(worldInfo.unseenExitRatio || 0),
    v4Clamp01(remoteSafeSources / 8),
    v4Clamp01(remoteSrcSatWork / Math.max(1, remoteSafeSources * 5)),
    v4Clamp01(worldInfo.remoteUnreservedRatio || 0),
    v4Clamp01(activeClaimParts / Math.max(1, reservableCount * 2)),
  ];
}

function v4CollectRoomObjects(r) {
  const find = (c) => (typeof c !== 'undefined' && typeof r.find === 'function' ? (r.find(c) || []) : []);
  return {
    room: r,
    sources: find(typeof FIND_SOURCES !== 'undefined' ? FIND_SOURCES : undefined),
    structs: find(typeof FIND_STRUCTURES !== 'undefined' ? FIND_STRUCTURES : undefined),
    sites: find(typeof FIND_CONSTRUCTION_SITES !== 'undefined' ? FIND_CONSTRUCTION_SITES : undefined),
    drops: find(typeof FIND_DROPPED_RESOURCES !== 'undefined' ? FIND_DROPPED_RESOURCES : undefined),
    tombs: find(typeof FIND_TOMBSTONES !== 'undefined' ? FIND_TOMBSTONES : undefined),
    ruins: find(typeof FIND_RUINS !== 'undefined' ? FIND_RUINS : undefined),
  };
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

  const worldInfo = updateWorldIntel(mem, room);
  const homeObj = v4CollectRoomObjects(room);
  const remoteObjs = worldInfo.visibleSafeRooms.map(v4CollectRoomObjects);
  const visibleRoomSet = new Set([room.name, ...remoteObjs.map(o => o.room.name)]);

  const sources = homeObj.sources.slice();
  const remoteSources = [];
  const structs = homeObj.structs.slice();
  const sites = homeObj.sites.slice();
  const drops = homeObj.drops.slice();
  const tombs = homeObj.tombs.slice();
  const ruins = homeObj.ruins.slice();
  for (const ro of remoteObjs) {
    sources.push(...ro.sources);
    remoteSources.push(...ro.sources);
    structs.push(...ro.structs);
    sites.push(...ro.sites);
    drops.push(...ro.drops);
    tombs.push(...ro.tombs);
    ruins.push(...ro.ruins);
  }

  const creeps = Object.keys(Game.creeps || {}).map(k => Game.creeps[k]).filter(Boolean);
  const livingCreeps = creeps.filter(c => !c.spawning && c.pos);
  const statsMap = new Map();
  for (const c of livingCreeps) statsMap.set(c, v4CreepStats(c));

  const spawnInputs = v4BuildSpawnInputs({
    room, spawn, ctrl, homeSources: homeObj.sources, remoteSources,
    allDrops: drops, homeStructs: homeObj.structs, allStructs: structs,
    allSites: sites, creeps, mem, worldInfo,
  });
  const {spawnOut, infraOut} = forwardSpawnAndInfra(genome, spawnInputs);
  mem._lastInfraOut = infraOut;

  let hasSelfMobileHelper = false;
  let spawnNearImmobile = 0;
  for (const c of creeps) {
    const st = v4CreepStats(c);
    if (st.move >= 1 && (st.work >= 1 || st.carryParts >= 1)) hasSelfMobileHelper = true;
    if (st.isImmobile && !c.spawning && spawn && sameRoomCheb(c.pos, spawn.pos) <= 2 && c.memory && !c.memory.atGoal) {
      spawnNearImmobile++;
    }
  }

  if (!spawn.spawning) {
    const eAvail = room.energyAvailable || 0;
    const eCap = room.energyCapacityAvailable || 300;
    const decision = composeContinuousBody(
      spawnOut, eAvail, eCap,
      hasSelfMobileHelper, {
        waitTicks: mem.spawnWaitTicks || 0,
        patienceTicks: genome.scalars.patienceTicks,
        canSpawnClaim: worldInfo.reservableRemoteCount > 0,
        spawnNearImmobile,
      },
    );
    const bestRenew = v4PickRenewCandidate(spawn, livingCreeps, statsMap, eAvail, eCap, genome);
    let renewed = false;
    if (bestRenew && bestRenew.score > 0 && (decision.action !== 'spawn' || bestRenew.score > decision.spawnDrive)) {
      if (typeof spawn.renewCreep === 'function' && spawn.renewCreep(bestRenew.creep) === pv4OkCode()) {
        mem.renewActions = (mem.renewActions || 0) + 1;
        renewed = true;
      }
    }
    if (!renewed) {
      if (decision.action === 'wait') {
        mem.spawnWaitTicks = (mem.spawnWaitTicks || 0) + 1;
      } else if (decision.action === 'spawn' && decision.body.length > 0) {
        const targetPos = homeObj.sources.length ? homeObj.sources[0].pos : ctrl.pos;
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
  }

  const heatExcludedByRoom = {};
  const homeExcl = new Set([spawn.pos.x + ',' + spawn.pos.y, ctrl.pos.x + ',' + ctrl.pos.y]);
  for (const s of homeObj.sources) homeExcl.add(s.pos.x + ',' + s.pos.y);
  heatExcludedByRoom[room.name] = homeExcl;
  const remoteInfos = [];
  for (const ro of remoteObjs) {
    const excl = new Set();
    for (const s of ro.sources) excl.add(s.pos.x + ',' + s.pos.y);
    if (ro.room.controller) excl.add(ro.room.controller.pos.x + ',' + ro.room.controller.pos.y);
    heatExcludedByRoom[ro.room.name] = excl;
    const hasOwnCreep = livingCreeps.some(c => c.pos.roomName === ro.room.name);
    remoteInfos.push({room: ro.room, sources: ro.sources, structs: ro.structs, sites: ro.sites, hasOwnCreep});
  }
  recordHeatMapByRoom(mem.heat, livingCreeps, heatExcludedByRoom, genome.scalars.fatigueRoadWeight);
  if (Game.time % 5 === 0) {
    runInfraStep(room, spawn, homeObj.sources, ctrl, homeObj.structs, homeObj.sites, genome, mem, heatExcludedByRoom, remoteInfos);
  }

  const tc = createTrafficContext(livingCreeps, room.name);
  const srcOpenAdj = new Map();
  const srcRoomById = new Map();
  const homeTerrain = room.getTerrain ? room.getTerrain() : null;
  for (const s of homeObj.sources) {
    srcOpenAdj.set(s.id, worldOpenAdjCount(s.pos, homeTerrain));
    srcRoomById.set(s.id, room.name);
  }
  for (const ro of remoteObjs) {
    const rt = ro.room.getTerrain ? ro.room.getTerrain() : null;
    for (const s of ro.sources) {
      srcOpenAdj.set(s.id, worldOpenAdjCount(s.pos, rt));
      srcRoomById.set(s.id, ro.room.name);
    }
  }

  const contOccupants = new Map();
  const activeRemoteRooms = new Set();
  for (const c of livingCreeps) {
    const rn = (c.pos && c.pos.roomName) || (c.room && c.room.name) || '';
    contOccupants.set(`${rn}:${c.pos.x},${c.pos.y}`, c.id || c.name);
    if (rn && rn !== room.name) activeRemoteRooms.add(rn);
    if (c.memory && c.memory.lt && srcRoomById.has(c.memory.lt)) {
      const sr = srcRoomById.get(c.memory.lt);
      if (sr !== room.name) activeRemoteRooms.add(sr);
    }
  }

  const claimedCounts = new Map();
  const claimedEnergy = new Map();
  const ctx = {
    room, spawn, ctrl, sources, structs, sites, drops, tombs, ruins,
    livingCreeps, mem, srcOpenAdj, contOccupants, intel: mem.intel,
    visibleRoomSet, activeRemoteRooms, statsMap,
  };
  ctx.fieldCtx = v4CreateFieldContext(ctx, statsMap);
  const footCtx = {
    fieldCtx: ctx.fieldCtx,
    roomEnergyAvail: room.energyAvailable || 0,
    roomEnergyCap: room.energyCapacityAvailable || 300,
  };
  const immobileList = [];
  const mobileList = [];
  for (const c of livingCreeps) {
    const st = statsMap.get(c);
    (st.isImmobile ? immobileList : mobileList).push(c);
  }
  const seatedWork = new Map();
  const seatedCount = new Map();
  const claimedWork = new Map();
  const enrouteCounts = new Map();
  for (const c of livingCreeps) {
    const st = statsMap.get(c);
    if (!st || st.work <= 0) continue;
    for (const s of sources) {
      if (sameRoomCheb(c.pos, s.pos) <= 1) {
        seatedWork.set(s.id, (seatedWork.get(s.id) || 0) + st.work);
        seatedCount.set(s.id, (seatedCount.get(s.id) || 0) + 1);
        break;
      }
    }
  }
  const satInfo = {seatedWork, seatedCount, claimedWork, enrouteCounts};
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const hasNearContEnergy = (c) => structs.some(s => (s.structureType === contT || s.structureType === storT) && sameRoomCheb(c.pos, s.pos) <= 1 && v4EnergyOf(s) >= 20);
  const claimPick = (pick, st, creep) => {
    if (!pick) return;
    claimedCounts.set(pick.id, (claimedCounts.get(pick.id) || 0) + 1);
    if (pick.type === 0 && creep && sameRoomCheb(creep.pos, pick.rawSourcePos || pick.srcPos || pick.pos) > 1) {
      claimedWork.set(pick.id, (claimedWork.get(pick.id) || 0) + st.work);
      enrouteCounts.set(pick.id, (enrouteCounts.get(pick.id) || 0) + 1);
    }
    if (pick.type === 1) claimedEnergy.set(pick.id, (claimedEnergy.get(pick.id) || 0) + st.free);
    if (pick.type === 2 || pick.type === 8) claimedEnergy.set(pick.id, (claimedEnergy.get(pick.id) || 0) + st.energy);
  };

  const tugTargets = [];
  for (const c of immobileList) {
    const st = statsMap.get(c);
    const pick = v4ScoreAndPickFoot(c, st, v4BuildFootCandidates(ctx, claimedCounts, claimedEnergy, c), genome, genome.scalars.claimScale, true, contOccupants, satInfo, footCtx);
    if (c.memory) c.memory.lt = pick ? pick.id : null;
    if (!pick) continue;
    claimPick(pick, st, c);
    const atGoal = sameRoomCheb(c.pos, pick.pos) <= pick.range;
    if (c.memory) c.memory.atGoal = atGoal;
    if (!atGoal) {
      tugTargets.push({
        id: 'tug:' + (c.id || c.name), type: 5, pos: c.pos, range: 1, passenger: c,
        desiredGoal: {pos: pick.pos, range: pick.range}, valueNorm: v4Clamp01(st.work / 5),
        claimedLoad: 0, urgency: sameRoomCheb(c.pos, spawn.pos) <= 2 ? 1 : 0.3, claimed: false,
      });
    }
  }
  for (const c of mobileList) {
    const st = statsMap.get(c);
    const cands = v4BuildFootCandidates(ctx, claimedCounts, claimedEnergy, c).concat(tugTargets);
    const pick = v4ScoreAndPickFoot(c, st, cands, genome, genome.scalars.claimScale, hasNearContEnergy(c), contOccupants, satInfo, footCtx);
    if (c.memory) c.memory.lt = pick ? pick.id : null;
    if (!pick) continue;
    if (pick.type === 5) { pick.claimed = true; executeTugStep(c, pick.passenger, pick.desiredGoal, tc); }
    else { claimPick(pick, st, c); requestMoveTo(c, pick.pos, pick.range, tc); }
  }

  const tickLocks = {creepTransfers: new Set()};
  const handResults = new Map();
  for (const c of livingCreeps) handResults.set(c.name || c.id, runCreepHandSlots(c, statsMap.get(c), ctx, genome, tc, tickLocks));

  const movedList = flushTraffic(tc);
  const movedNames = new Set();
  for (const m of movedList) { movedNames.add(m.name); if (m.pull) mem.pullActions++; }
  for (const c of livingCreeps) {
    const hr = handResults.get(c.name || c.id);
    if (!hr) continue;
    if (hr.handCount >= 2) mem.dualHandTicks++;
    if ((movedNames.has(c.name || c.id) && hr.handCount >= 1) || hr.handCount >= 2) mem.concurrentHandFootTicks++;
  }

  const maxTicks = (cfg && cfg.maxTicks) || 12000;
  if (Game.time === maxTicks) {
    const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
    const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
    const extBuilt = homeObj.structs.filter(s => s.structureType === extT).length;
    const storageBuilt = homeObj.structs.filter(s => s.structureType === storT).length;
    const contBuilt = structs.filter(s => s.structureType === contT).length;
    const roadsBuilt = structs.filter(s => s.structureType === roadT).length;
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
      harvestedEnergy: mem.harvestedEnergy, remoteHarvestedEnergy: mem.remoteHarvestedEnergy || 0,
      deliveredSpawnEnergy: mem.deliveredSpawnEnergy,
      extPlaced: mem.extPlaced, contPlaced: mem.contPlaced, storagePlaced: mem.storagePlaced, roadsPlaced: mem.roadsPlaced,
      extBuilt, contBuilt, storageBuilt, roadsBuilt, energyCap: room.energyCapacityAvailable || 0,
      remotesSeen: worldInfo.remotesSeen, remotesReserved: worldInfo.remotesReserved,
      reserveActions: mem.reserveActions || 0,
      renewActions: mem.renewActions || 0,
      dropActions: mem.dropActions || 0,
      spawnPos: {x: spawn.pos.x, y: spawn.pos.y},
      sites: sites.length, swampRatio: Number((mem.swampRatio || 0).toFixed(4)),
    }));
  }
}

export {runTickV4, v4BuildSpawnInputs, v4ComputeSwampRatio, v4CumProgress};
