/**
 * v3-step3 宏观总指挥运行时：双物理通道采样不变，接入纯物理交通解算、工地槽隔离、
 * 矿坑 WORK 观测、定向出舱与基因自决续命/回收。兼容 1079/1101/1104 旧权重补零。
 */
const __RCL_COST = [0, 200, 45000, 135000, 405000, 1215000, 3645000, 10935000];
const __ROLE_LIST = [
  'harvester', 'hauler', 'upgrader', 'builder',
  'remoteHarvester', 'remoteHauler', 'reserver',
];
const __V2_MAX_SITES = 30;
const __V2_ROAD_MAX_SITES = 22;
const __V2_ROAD_BATCH = 4;
const __V2_MAX_REMOTES = 8;

function __cumProgress(rcl, progress) {
  let total = progress > 0 ? progress : 0;
  for (let i = 1; i < rcl; i++) total += __RCL_COST[i] || 0;
  return total;
}

function __forwardLogits(inputs) {
  const {inSize, hiddenSize, outSize} = __NET_SPEC;
  const w = __WEIGHTS;
  const h = new Array(hiddenSize);
  const b1Off = inSize * hiddenSize;
  const w2Off = b1Off + hiddenSize;
  const b2Off = w2Off + hiddenSize * outSize;
  for (let j = 0; j < hiddenSize; j++) {
    let sum = w[b1Off + j];
    const row = j * inSize;
    for (let i = 0; i < inSize; i++) sum += inputs[i] * w[row + i];
    h[j] = Math.tanh(sum);
  }
  const logits = new Array(outSize);
  for (let k = 0; k < outSize; k++) {
    let sum = w[b2Off + k];
    const row = w2Off + k * hiddenSize;
    for (let j = 0; j < hiddenSize; j++) sum += h[j] * w[row + j];
    logits[k] = sum;
  }
  return logits;
}

function __forward(inputs) {
  const logits = __forwardLogits(inputs);
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let k = 0; k < logits.length; k++) {
    if (logits[k] > bestVal) {
      bestVal = logits[k];
      bestIdx = k;
    }
  }
  return bestIdx;
}

function __initMemory(outSize) {
  if (!Memory.evo) {
    Memory.evo = {
      seq: 0, lastRcl: 1, rcl2Tick: null, rcl3Tick: null, rcl4Tick: null, rcl5Tick: null,
      spawnsByAction: new Array(outSize).fill(0), extPlaced: 0,
      actionTicks: new Array(outSize).fill(0), swampRatio: null,
      roadPlan: null, roadPlanRemotesCount: 0, remotes: [],
      remoteEnergyDelivered: 0, contPlaced: 0, roadsPlaced: 0, storagePlaced: 0,
      pendingSpawnAction: null, pendingSpawnUntil: 0,
    };
  }
  const mem = Memory.evo;
  if (!Array.isArray(mem.spawnsByAction) || mem.spawnsByAction.length < outSize) {
    const old = mem.spawnsByAction || [];
    mem.spawnsByAction = new Array(outSize).fill(0).map((_, i) => old[i] || 0);
  }
  if (!Array.isArray(mem.actionTicks) || mem.actionTicks.length < outSize) {
    const old = mem.actionTicks || [];
    mem.actionTicks = new Array(outSize).fill(0).map((_, i) => old[i] || 0);
  }
  if (!Array.isArray(mem.remotes)) mem.remotes = [];
  if (mem.rcl4Tick === undefined) mem.rcl4Tick = null;
  if (mem.rcl5Tick === undefined) mem.rcl5Tick = null;
  if (mem.remoteEnergyDelivered === undefined) mem.remoteEnergyDelivered = 0;
  if (mem.pendingSpawnAction === undefined) mem.pendingSpawnAction = null;
  if (mem.pendingSpawnUntil === undefined) mem.pendingSpawnUntil = 0;
  if (!mem.siteZeroSince || typeof mem.siteZeroSince !== 'object') mem.siteZeroSince = {};
  if (mem.zeroMoveSpawned === undefined) mem.zeroMoveSpawned = 0;
  if (mem.pullActions === undefined) mem.pullActions = 0;
  return mem;
}

function __isNearAny(pos, list, range) {
  for (let i = 0; i < list.length; i++) if (pos.getRangeTo(list[i]) <= range) return true;
  return false;
}

function __countCreepPart(creep, type) {
  let n = 0;
  for (let i = 0; i < creep.body.length; i++) {
    const t = creep.body[i].type || creep.body[i];
    if (t === type) n++;
  }
  return n;
}

function __remoteStats(mem, creeps, spawn) {
  const stats = [];
  for (let i = 0; i < mem.remotes.length; i++) {
    const entry = mem.remotes[i];
    const rRoom = Game.rooms[entry.name];
    let minersWork = 0;
    let minersCount = 0;
    let haulerCount = 0;
    let haulerCapacity = 0;
    for (let j = 0; j < creeps.length; j++) {
      const c = creeps[j];
      if (c.memory.rr !== entry.name) continue;
      if (c.memory.role === 'remoteHarvester') {
        minersCount++;
        minersWork += __countCreepPart(c, WORK);
      } else if (c.memory.role === 'remoteHauler') {
        haulerCount++;
        haulerCapacity += c.store.getCapacity ? (c.store.getCapacity() || 0) : 0;
      }
    }
    let backlog = 0;
    if (rRoom) {
      const drops = rRoom.find(FIND_DROPPED_RESOURCES) || [];
      for (let j = 0; j < drops.length; j++) if (drops[j].resourceType === RESOURCE_ENERGY) backlog += drops[j].amount || 0;
      const structs = rRoom.find(FIND_STRUCTURES) || [];
      for (let j = 0; j < structs.length; j++) {
        if (structs[j].structureType === STRUCTURE_CONTAINER) backlog += structs[j].store[RESOURCE_ENERGY] || 0;
      }
    }
    const ctrlObj = rRoom ? rRoom.controller : null;
    if (ctrlObj && ctrlObj.reservation) entry.reserveRemaining = ctrlObj.reservation.ticksToEnd || 0;
    else if (rRoom) entry.reserveRemaining = 0;
    stats.push({
      name: entry.name,
      seen: Boolean(entry.seen),
      sourcesCount: entry.sources ? entry.sources.length : 0,
      minersWork,
      minersCount,
      haulerCount,
      haulerCapacity,
      backlog,
      hasController: Boolean((ctrlObj && ctrlObj.level >= 0) || entry.ctrlPos),
      reserveRemaining: entry.reserveRemaining || 0,
      spawnRange: spawn ? 1 : 1,
    });
  }
  return stats;
}

function __pickSourceSlotIndex(entry, creeps) {
  const sources = entry.sources || [];
  if (sources.length <= 1) return 0;
  const workByIdx = new Array(sources.length).fill(0);
  for (let i = 0; i < creeps.length; i++) {
    const c = creeps[i];
    if (c.memory.role === 'remoteHarvester' && c.memory.rr === entry.name) {
      const idx = (c.memory.si || 0) % sources.length;
      workByIdx[idx] += __countCreepPart(c, WORK);
    }
  }
  let best = 0;
  for (let i = 1; i < sources.length; i++) if (workByIdx[i] < workByIdx[best]) best = i;
  return best;
}

module.exports.loop = function () {
  const mem = __initMemory(__NET_SPEC.outSize);
  const spawn = Object.values(Game.spawns)[0];
  if (!spawn) {
    if (Game.time === __CFG.maxTicks) console.log('EVO_END:' + JSON.stringify({tick: Game.time, rcl: 0, progress: 0, cumProgress: 0, score: 0, error: 'no_spawn'}));
    return;
  }

  const policy = decodeGenome(__WEIGHTS, __NET_SPEC);
  const room = spawn.room;
  const ctrl = room.controller;
  const rcl = ctrl ? ctrl.level : 0;
  const progress = ctrl ? ctrl.progress : 0;
  const progressTotal = ctrl ? ctrl.progressTotal : 0;

  if (mem.swampRatio === null || mem.swampRatio === undefined) mem.swampRatio = computeSwampRatio(room);
  const milestones = [[2, 'rcl2Tick'], [3, 'rcl3Tick'], [4, 'rcl4Tick'], [5, 'rcl5Tick']];
  for (let i = 0; i < milestones.length; i++) {
    const [lvl, key] = milestones[i];
    if (rcl >= lvl && mem[key] === null) {
      mem[key] = Game.time;
      if (__CFG.record) console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'rcl', l: lvl, e: room.energyAvailable, c: room.energyCapacityAvailable}));
    }
  }
  mem.lastRcl = rcl;

  for (let i = 0; i < mem.remotes.length; i++) {
    const entry = mem.remotes[i];
    const rRoom = Game.rooms[entry.name];
    if (rRoom && (!entry.seen || Game.time - (entry.lastSeen || 0) >= 200)) recordRemoteVision(rRoom, entry, Game.time);
  }

  const creeps = Object.values(Game.creeps);
  const roleCounts = {harvester: 0, hauler: 0, upgrader: 0, builder: 0, remoteHarvester: 0, remoteHauler: 0, reserver: 0};
  for (let i = 0; i < creeps.length; i++) {
    const r = creeps[i].memory.role;
    if (roleCounts[r] !== undefined) roleCounts[r]++;
  }

  const sources = room.find(FIND_SOURCES);
  const activeSources = sources.filter(s => s.energy > 0);
  const allStructures = room.find(FIND_STRUCTURES);
  const extensions = [];
  const unfilled = [];
  const roads = [];
  const allContainers = [];
  const sourceContainers = [];
  let upgradeContainer = null;
  let storage = null;
  const repairContainers = [];
  const repairRoads = [];
  let homeStoredEnergy = 0;

  for (let i = 0; i < allStructures.length; i++) {
    const s = allStructures[i];
    if (s.structureType === STRUCTURE_EXTENSION) {
      extensions.push(s);
      if (s.my && s.store.getFreeCapacity(RESOURCE_ENERGY) > 0) unfilled.push(s);
    } else if (s.structureType === STRUCTURE_SPAWN) {
      if (s.my && s.store.getFreeCapacity(RESOURCE_ENERGY) > 0) unfilled.push(s);
    } else if (s.structureType === STRUCTURE_ROAD) {
      roads.push(s);
      if (s.hitsMax && s.hits < s.hitsMax * 0.5) repairRoads.push(s);
    } else if (s.structureType === STRUCTURE_CONTAINER) {
      allContainers.push(s);
      homeStoredEnergy += s.store[RESOURCE_ENERGY] || 0;
      if (s.hitsMax && s.hits < s.hitsMax * 0.5) repairContainers.push(s);
      if (__isNearAny(s.pos, sources, 1)) sourceContainers.push(s);
      else if (ctrl && s.pos.getRangeTo(ctrl) <= 3) upgradeContainer = s;
    } else if (s.structureType === STRUCTURE_STORAGE && s.my) {
      storage = s;
      homeStoredEnergy += s.store[RESOURCE_ENERGY] || 0;
    }
  }

  const sites = room.find(FIND_MY_CONSTRUCTION_SITES);
  cleanStaleZeroSites(sites, mem, Game.time, roleCounts.builder);
  const extSites = [];
  let storageSite = null, upgradeContainerSite = null, sourceContainerSitesCount = 0, roadSiteCount = 0;
  for (let i = 0; i < sites.length; i++) {
    const st = sites[i];
    if (st.structureType === STRUCTURE_EXTENSION) extSites.push(st);
    else if (st.structureType === STRUCTURE_STORAGE) storageSite = st;
    else if (st.structureType === STRUCTURE_ROAD) roadSiteCount++;
    else if (st.structureType === STRUCTURE_CONTAINER) {
      if (__isNearAny(st.pos, sources, 1)) sourceContainerSitesCount++;
      else if (ctrl && st.pos.getRangeTo(ctrl) <= 3) upgradeContainerSite = st;
    }
  }
  const tombstones = typeof FIND_TOMBSTONES !== 'undefined' ? (room.find(FIND_TOMBSTONES) || []) : [];
  const ruins = typeof FIND_RUINS !== 'undefined' ? (room.find(FIND_RUINS) || []) : [];

  const allDrops = room.find(FIND_DROPPED_RESOURCES);
  const drops = [];
  let droppedTotal = 0;
  for (let i = 0; i < allDrops.length; i++) {
    const d = allDrops[i];
    if (d.resourceType === RESOURCE_ENERGY) {
      droppedTotal += d.amount;
      if (d.amount >= 10) drops.push(d);
    }
  }

  const depositTargets = [];
  if (storage && storage.store.getFreeCapacity(RESOURCE_ENERGY) > 0) depositTargets.push(storage);
  if (upgradeContainer && upgradeContainer.store.getFreeCapacity(RESOURCE_ENERGY) > 0) depositTargets.push(upgradeContainer);
  const withdrawTargets = [];
  if (storage && storage.store[RESOURCE_ENERGY] >= 30) withdrawTargets.push(storage);
  if (upgradeContainer && upgradeContainer.store[RESOURCE_ENERGY] >= 30) withdrawTargets.push(upgradeContainer);

  let roadPlan = mem.roadPlan;
  let roadsBuiltOnPlan = 0;
  if (Array.isArray(roadPlan) && roadPlan.length > 0) {
    const roadSet = new Set(roads.map(r => tileKey(r.pos.x, r.pos.y)));
    for (let i = 0; i < roadPlan.length; i++) if (roadSet.has(tileKey(roadPlan[i].x, roadPlan[i].y))) roadsBuiltOnPlan++;
  }
  const roadCompletion = Array.isArray(roadPlan) && roadPlan.length > 0 ? clamp01(roadsBuiltOnPlan / roadPlan.length) : 0;
  const sourceContCoverage = clamp01((sourceContainers.length + sourceContainerSitesCount) / Math.max(1, sources.length));
  const upgradeOrStorageReady = storage ? 1 : (upgradeContainer || upgradeContainerSite ? 0.5 : 0);
  const remoteWorkerCount = roleCounts.remoteHarvester + roleCounts.remoteHauler + roleCounts.reserver;
  const damagedRatio = computeDamagedRatio([room].concat(mem.remotes.map(e => Game.rooms[e.name]).filter(Boolean)));
  const energyAvail = room.energyAvailable;
  const energyCap = room.energyCapacityAvailable;

  const homeMinerStats = computeHomeMinerStats(creeps, sources, room.name, room.getTerrain ? room.getTerrain() : null);
  const homeMinerRatio = clamp01(homeMinerStats.activeHomeMinerWork / Math.max(1, sources.length * 5));
  const inputs = [
    clamp01(rcl / 8), clamp01(progressTotal > 0 ? progress / progressTotal : 0),
    clamp01(energyCap > 0 ? energyAvail / energyCap : 0), clamp01(energyCap / 1300),
    clamp01(roleCounts.harvester / 10), clamp01(roleCounts.hauler / 10),
    clamp01(roleCounts.upgrader / 10), clamp01(roleCounts.builder / 10),
    clamp01(creeps.length / 20), clamp01(extensions.length / 10), clamp01(sites.length / 5),
    clamp01(Game.time / 3000), clamp01(droppedTotal / 1000),
    sourceContCoverage, upgradeOrStorageReady, clamp01(homeStoredEnergy / 100000),
    roadCompletion, clamp01(mem.swampRatio || 0), clamp01(mem.remotes.length / __V2_MAX_REMOTES),
    clamp01(remoteWorkerCount / 12), damagedRatio, homeMinerRatio,
  ].slice(0, __NET_SPEC.inSize);

  const logits = __forwardLogits(inputs);
  const maxExt = (CONTROLLER_STRUCTURES.extension && CONTROLLER_STRUCTURES.extension[rcl]) || 0;
  if (policy.trunkRoadEnabled && (!Array.isArray(mem.roadPlan) || mem.roadPlanRemotesCount !== mem.remotes.length)) {
    mem.roadPlan = planTrunkRoads(room, spawn, ctrl, sources, mem.remotes);
    mem.roadPlanRemotesCount = mem.remotes.length;
    roadPlan = mem.roadPlan;
  }
  const roadBlockSet = buildRoadBlockSet(roads, sites, allStructures);
  const hasRoadRemaining = hasRemainingTrunkRoad(roadPlan, roadBlockSet);
  const hasSourceWithoutContainer = sources.some(src =>
    !sourceContainers.some(c => c.pos.getRangeTo(src) <= 1) &&
    !sites.some(st => st.structureType === STRUCTURE_CONTAINER && st.pos.getRangeTo(src) <= 1)
  );
  const upgradeTargetAvailable = (rcl < 4 && ctrl && !upgradeContainer && !upgradeContainerSite) || (rcl >= 4 && !storage && !storageSite);
  const hasRemoteCandidate = mem.remotes.length < __V2_MAX_REMOTES && getOrderedExits(room.name).some(name => !mem.remotes.some(e => e.name === name));

  const infraLegal = getInfraLegalActions({
    rcl, maxExt, maxExtCap: policy.maxExtCap, extCount: extensions.length, extSiteCount: extSites.length,
    sitesCount: sites.length, maxSites: __V2_MAX_SITES, roadMaxSites: __V2_ROAD_MAX_SITES, roadSiteCount,
    gameTime: Game.time, nextExtTry: mem.nextExtTry || 0, nextContTry: mem.nextContTry || 0, nextUcTry: mem.nextUcTry || 0,
    homeContainerEnabled: policy.homeContainerEnabled, hasSourceWithoutContainer,
    trunkRoadEnabled: policy.trunkRoadEnabled, hasRoadRemaining, upgradeTargetAvailable,
    remotesCount: mem.remotes.length, maxRemotes: __V2_MAX_REMOTES, nextRemoteTry: mem.nextRemoteTry || 0, hasRemoteCandidate,
  });
  const seed = mixDecisionSeed(Game.time, energyAvail, mem.seq, rcl);
  const infraAction = sampleLegalAction(logits, infraLegal, policy.actionTemp, seed, 0x2f6e2b1);
  if (infraAction !== null && infraAction !== 0) {
    mem.actionTicks[infraAction] = (mem.actionTicks[infraAction] || 0) + 1;
    executeInfraAction(infraAction, {
      room, spawn, ctrl, sources, allStructures, sites, extCount: extensions.length, extSiteCount: extSites.length,
      roads, sourceContainers, mem, policy, rcl, energyAvail, energyCap, upgradeContainer, upgradeContainerSite,
      storage, storageSite, now: Game.time, cfg: __CFG, roadBatch: __V2_ROAD_BATCH, roadMaxSites: __V2_ROAD_MAX_SITES, maxSites: __V2_MAX_SITES, maxRemotes: __V2_MAX_REMOTES,
    });
  }

  let spawnedThisTick = false;
  if (!spawn.spawning) {
    const rStats = mem.remotes.length > 0 ? __remoteStats(mem, creeps, spawn) : [];
    const localWorkers = roleCounts.harvester + roleCounts.hauler + roleCounts.upgrader + roleCounts.builder;
    const activeHaulerCount = creeps.filter(c => !c.spawning && c.memory.role === 'hauler' && __countCreepPart(c, MOVE) > 0 && (!c.room || c.room.name === room.name)).length;
    const hasUpgradeSupply = Boolean(upgradeContainer || (policy.upgradeDeliveryBias > 0.15));
    const spawnChannel = getSpawnChannelInfo({
      energyAvail, energyCap, localWorkers, creepsCount: creeps.length, sitesCount: sites.length,
      repairTargetsCount: repairContainers.length + repairRoads.length, remotesCount: mem.remotes.length, rStats, policy,
      homeMinerSaturated: isHomeMinerSaturated(homeMinerStats),
      activeHaulerCount, isBootstrap: activeHaulerCount === 0 || localWorkers < 2, hasUpgradeSupply,
    }, {buildBodyFromRecipe, canSpawnZeroMove, selectRemoteAssignment, bodyCost: geneBodyCost});
    const chosen = selectLockedSpawnAction({
      logits, options: spawnChannel.options, mem, gameTime: Game.time,
      patienceTicks: policy.spawnPatience, tau: policy.actionTemp, seed,
    });
    if (chosen.action !== null) mem.actionTicks[chosen.action] = (mem.actionTicks[chosen.action] || 0) + 1;
    if (chosen.option && chosen.option.role) {
      const opt = chosen.option;
      let body = opt.body;
      const creepMem = {w: false, role: opt.role};
      if (opt.target) creepMem.rr = opt.target;
      if (opt.action === 12 && opt.target) {
        const entry = mem.remotes.find(e => e.name === opt.target);
        if (entry) creepMem.si = __pickSourceSlotIndex(entry, creeps);
      }
      if (opt.role === 'harvester' || opt.role === 'upgrader') {
        const carrierCount = creeps.filter(c => c.store.getCapacity && c.store.getCapacity() > 0).length;
        const forceMove = opt.role === 'upgrader' ? !hasUpgradeSupply : false;
        body = ensureBootstrapBody(body, energyAvail, {haulerCount: activeHaulerCount, carrierCount, unfilledCount: unfilled.length, forceMove});
      }
      const cost = bodyCost(body);
      if (cost > 0 && energyAvail >= cost) {
        const name = opt.role[0] + mem.seq;
        const targetPos = pickSpawnTargetPos(opt.role, typeof opt.target === 'string' ? opt.target : null, room, spawn, sources, sites, ctrl);
        const res = spawnWithDirections(spawn, body, name, {memory: creepMem}, targetPos, room);
        if (res === OK) {
          spawnedThisTick = true;
          mem.seq++;
          mem.spawnsByAction[chosen.action]++;
          if (genePartCount(body, MOVE) === 0) mem.zeroMoveSpawned++;
          mem.pendingSpawnAction = null;
          mem.pendingSpawnUntil = 0;
          if (__CFG.record) console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'spawn', a: chosen.action, r: opt.role, b: body.length, m: genePartCount(body, MOVE), cost, l: rcl, e: energyAvail, c: energyCap, name, rr: creepMem.rr || null}));
        }
      }
    }
  }

  const homeCreepsCount = creeps.filter(c => !c.room || !c.room.name || c.room.name === room.name).length;
  tryRenewCreep(spawn, creeps, policy, room, spawnedThisTick || spawn.spawning, homeCreepsCount);
  for (const c of creeps) {
    if (!c.spawning && canRecycleCreep(c, __CFG.maxTicks, Game.time, policy)) c.memory.retired = true;
  }

  const workerCtx = {
    homeRoomName: room.name, homeRoom: room, spawn, mem, creeps, sources, activeSources,
    unfilled, drops, tombstones, ruins, sourceContainers, allSourceContainers: sourceContainers,
    depositTargets, withdrawTargets, repairContainers, repairRoads, sites, ctrl, upgradeContainer,
    homeEnergyAvailable: room.energyAvailable, homeEnergyCapacity: energyCap, policy,
    trafficCtx: createTrafficContext(creeps), maxTicks: __CFG.maxTicks,
  };
  runWorkers(workerCtx);
  if (typeof runRemoteWorkers === 'function' && (mem.remotes.length > 0 || roleCounts.remoteHarvester > 0 || roleCounts.remoteHauler > 0 || roleCounts.reserver > 0)) runRemoteWorkers(workerCtx);
  const flushedMoves = flushTraffic(workerCtx.trafficCtx);
  for (let i = 0; i < flushedMoves.length; i++) if (flushedMoves[i].pull) mem.pullActions++;

  if (__CFG.record && (Game.time === 1 || Game.time === __CFG.maxTicks || Game.time % __CFG.sampleEvery === 0)) {
    const frame = {
      t: Game.time, l: rcl, p: progress, pt: progressTotal, cp: __cumProgress(rcl, progress),
      e: room.energyAvailable, c: room.energyCapacityAvailable, sp: spawn.spawning ? 1 : 0,
      rc: [roleCounts.harvester, roleCounts.hauler, roleCounts.upgrader, roleCounts.builder, roleCounts.remoteHarvester, roleCounts.remoteHauler, roleCounts.reserver],
      ext: extensions.map(ex => [ex.pos.x, ex.pos.y, ex.store[RESOURCE_ENERGY] || 0]),
      st: sites.map(st => [st.pos.x, st.pos.y, st.progress, st.progressTotal]),
      dr: allDrops.filter(d => d.resourceType === RESOURCE_ENERGY).map(d => [d.pos.x, d.pos.y, d.amount]),
      cr: creeps.filter(cr => cr.room.name === room.name).map(cr => [cr.pos.x, cr.pos.y, __ROLE_LIST.indexOf(cr.memory.role), cr.store[RESOURCE_ENERGY] || 0, cr.store.getCapacity() || 0, cr.body.length, cr.spawning ? 1 : 0]),
      rm: mem.remotes.length, rd: roads.length, ct: allContainers.length, sg: storage ? 1 : 0,
    };
    console.log('R_FRM:' + JSON.stringify(frame));
  }

  if (Game.time === __CFG.maxTicks) {
    const cum = __cumProgress(rcl, progress);
    const bonus = (tick, mult) => (tick !== null && tick >= 1 && tick <= __CFG.maxTicks ? (__CFG.maxTicks - tick) * mult : 0);
    const rcl2Bonus = bonus(mem.rcl2Tick, 0.05);
    const rcl3Bonus = bonus(mem.rcl3Tick, 12);
    const rcl4Bonus = bonus(mem.rcl4Tick, 35);
    const rcl5Bonus = bonus(mem.rcl5Tick, 100);
    console.log('EVO_END:' + JSON.stringify({
      tick: Game.time, rcl, progress, progressTotal, cumProgress: cum,
      rcl2Bonus, rcl3Bonus, rcl4Bonus, rcl5Bonus,
      score: cum + rcl2Bonus + rcl3Bonus + rcl4Bonus + rcl5Bonus,
      rcl2Tick: mem.rcl2Tick, rcl3Tick: mem.rcl3Tick, rcl4Tick: mem.rcl4Tick, rcl5Tick: mem.rcl5Tick,
      ext: extensions.length, extPlaced: mem.extPlaced, containers: allContainers.length,
      sourceContainers: sourceContainers.length, upgradeContainer: upgradeContainer ? 1 : 0,
      hasStorage: storage ? 1 : 0, roadsBuilt: roads.length,
      roadPlanLen: Array.isArray(roadPlan) ? roadPlan.length : 0,
      swampRatio: Number((mem.swampRatio || 0).toFixed(4)),
      remotesActive: mem.remotes.length, remoteEnergyDelivered: mem.remoteEnergyDelivered || 0,
      damagedRatio: Number(damagedRatio.toFixed(4)), sites: sites.length, creeps: creeps.length,
      roleCounts, spawnsByAction: mem.spawnsByAction, actionTicks: mem.actionTicks, totalSpawned: mem.seq,
      zeroMoveSpawned: mem.zeroMoveSpawned || 0, pullActions: mem.pullActions || 0,
      policyInfo: {
        recipes: policy.recipes, placement: policy.placement, maxExtCap: policy.maxExtCap, maxExtRatio: Number(policy.maxExtRatio.toFixed(4)),
        remoteContainerEnabled: policy.remoteContainerEnabled, homeContainerEnabled: policy.homeContainerEnabled,
        trunkRoadEnabled: policy.trunkRoadEnabled, upgradeDeliveryBias: Number(policy.upgradeDeliveryBias.toFixed(4)),
        actionTemp: Number(policy.actionTemp.toFixed(4)), spawnPatience: policy.spawnPatience, spawnReserveRatio: Number(policy.spawnReserveRatio.toFixed(4)),
        renewTriggerTTL: policy.renewTriggerTTL, recycleEnabled: policy.recycleEnabled,
        minerZeroMove: policy.minerZeroMove, upgraderZeroMove: policy.upgraderZeroMove,
      },
    }));
  }
};
