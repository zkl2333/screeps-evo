/**
 * 宏观总指挥神经网络（白板起步 / 无损扩维热启动，纯 JS 零依赖）
 * v2 拓扑：22 -> 28 (tanh) -> 15（1,079 权重，argmax 选动作）
 * 兼容 v1 拓扑（13 -> 16 -> 8）运行。
 */
const __RCL_COST = [0, 200, 45000, 135000, 405000, 1215000, 3645000, 10935000];
const __ROLE_LIST = [
  'harvester', 'hauler', 'upgrader', 'builder',
  'remoteHarvester', 'remoteHauler', 'reserver',
];
const __V2_MAX_SITES = 20;
const __V2_ROAD_BATCH = 4;
const __V2_MAX_REMOTES = 4;

function __cumProgress(rcl, progress) {
  let total = progress > 0 ? progress : 0;
  for (let i = 1; i < rcl; i++) total += __RCL_COST[i] || 0;
  return total;
}

function __forward(inputs) {
  const {inSize, hiddenSize, outSize} = __NET_SPEC;
  const w = __WEIGHTS;
  const h = new Array(hiddenSize);
  // Canonical layout: W1 (hidden x in), b1 (hidden), W2 (out x hidden), b2 (out)
  const b1Off = inSize * hiddenSize;
  const w2Off = b1Off + hiddenSize;
  const b2Off = w2Off + hiddenSize * outSize;
  for (let j = 0; j < hiddenSize; j++) {
    let sum = w[b1Off + j];
    const row = j * inSize;
    for (let i = 0; i < inSize; i++) sum += inputs[i] * w[row + i];
    h[j] = Math.tanh(sum);
  }
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let k = 0; k < outSize; k++) {
    let sum = w[b2Off + k];
    const row = w2Off + k * hiddenSize;
    for (let j = 0; j < hiddenSize; j++) sum += h[j] * w[row + j];
    if (sum > bestVal) {
      bestVal = sum;
      bestIdx = k;
    }
  }
  return bestIdx;
}

function __initMemory(outSize) {
  if (!Memory.evo) {
    Memory.evo = {
      seq: 0,
      lastRcl: 1,
      rcl2Tick: null,
      rcl3Tick: null,
      rcl4Tick: null,
      rcl5Tick: null,
      spawnsByAction: new Array(outSize).fill(0),
      extPlaced: 0,
      actionTicks: new Array(outSize).fill(0),
      swampRatio: null,
      roadPlan: null,
      roadPlanRemotesCount: 0,
      remotes: [],
      remoteSpawnCursor: 0,
      remoteEnergyDelivered: 0,
      contPlaced: 0,
      roadsPlaced: 0,
      storagePlaced: 0,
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
  return mem;
}

function __buildOccupiedSet(spawn, ctrl, sources, structures, sites) {
  const occupied = new Set();
  if (spawn) occupied.add(tileKey(spawn.pos.x, spawn.pos.y));
  for (let i = 0; i < structures.length; i++) {
    if (structures[i].structureType !== STRUCTURE_ROAD) {
      occupied.add(tileKey(structures[i].pos.x, structures[i].pos.y));
    }
  }
  for (let i = 0; i < sites.length; i++) {
    occupied.add(tileKey(sites[i].pos.x, sites[i].pos.y));
  }
  if (ctrl) occupied.add(tileKey(ctrl.pos.x, ctrl.pos.y));
  for (let i = 0; i < sources.length; i++) occupied.add(tileKey(sources[i].pos.x, sources[i].pos.y));
  return occupied;
}

function __isNearAny(pos, list, range) {
  for (let i = 0; i < list.length; i++) {
    if (pos.getRangeTo(list[i]) <= range) return true;
  }
  return false;
}

module.exports.loop = function () {
  const mem = __initMemory(__NET_SPEC.outSize);
  const spawn = Object.values(Game.spawns)[0];
  if (!spawn) {
    if (Game.time === __CFG.maxTicks) {
      console.log('EVO_END:' + JSON.stringify({tick: Game.time, rcl: 0, progress: 0, cumProgress: 0, score: 0, error: 'no_spawn'}));
    }
    return;
  }

  const room = spawn.room;
  const ctrl = room.controller;
  const rcl = ctrl ? ctrl.level : 0;
  const progress = ctrl ? ctrl.progress : 0;
  const progressTotal = ctrl ? ctrl.progressTotal : 0;

  if (mem.swampRatio === null || mem.swampRatio === undefined) {
    mem.swampRatio = computeSwampRatio(room);
  }

  // Record RCL milestones
  const milestones = [[2, 'rcl2Tick'], [3, 'rcl3Tick'], [4, 'rcl4Tick'], [5, 'rcl5Tick']];
  for (let i = 0; i < milestones.length; i++) {
    const [lvl, key] = milestones[i];
    if (rcl >= lvl && mem[key] === null) {
      mem[key] = Game.time;
      if (__CFG.record) {
        console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'rcl', l: lvl, e: room.energyAvailable, c: room.energyCapacityAvailable}));
      }
    }
  }
  mem.lastRcl = rcl;

  // Refresh remote vision cache for any currently visible remote room
  const visibleRooms = [room];
  for (let i = 0; i < mem.remotes.length; i++) {
    const entry = mem.remotes[i];
    const rRoom = Game.rooms[entry.name];
    if (rRoom) {
      visibleRooms.push(rRoom);
      if (!entry.seen || Game.time - (entry.lastSeen || 0) >= 200) {
        recordRemoteVision(rRoom, entry, Game.time);
      }
    }
  }

  const creeps = Object.values(Game.creeps);
  const roleCounts = {
    harvester: 0, hauler: 0, upgrader: 0, builder: 0,
    remoteHarvester: 0, remoteHauler: 0, reserver: 0,
  };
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
  const extSites = [];
  let storageSite = null;
  let upgradeContainerSite = null;
  let sourceContainerSitesCount = 0;
  for (let i = 0; i < sites.length; i++) {
    const st = sites[i];
    if (st.structureType === STRUCTURE_EXTENSION) extSites.push(st);
    else if (st.structureType === STRUCTURE_STORAGE) storageSite = st;
    else if (st.structureType === STRUCTURE_CONTAINER) {
      if (__isNearAny(st.pos, sources, 1)) sourceContainerSitesCount++;
      else if (ctrl && st.pos.getRangeTo(ctrl) <= 3) upgradeContainerSite = st;
    }
  }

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

  // Deposit & withdraw lists for haulers / upgraders / builders
  const depositTargets = [];
  if (storage && storage.store.getFreeCapacity(RESOURCE_ENERGY) > 0) depositTargets.push(storage);
  if (upgradeContainer && upgradeContainer.store.getFreeCapacity(RESOURCE_ENERGY) > 0) depositTargets.push(upgradeContainer);

  const withdrawTargets = [];
  if (storage && storage.store[RESOURCE_ENERGY] >= 30) withdrawTargets.push(storage);
  if (upgradeContainer && upgradeContainer.store[RESOURCE_ENERGY] >= 30) withdrawTargets.push(upgradeContainer);

  // Trunk road completion ratio
  let roadPlan = mem.roadPlan;
  let roadsBuiltOnPlan = 0;
  if (Array.isArray(roadPlan) && roadPlan.length > 0) {
    const roadSet = new Set();
    for (let i = 0; i < roads.length; i++) roadSet.add(tileKey(roads[i].pos.x, roads[i].pos.y));
    for (let i = 0; i < roadPlan.length; i++) {
      if (roadSet.has(tileKey(roadPlan[i].x, roadPlan[i].y))) roadsBuiltOnPlan++;
    }
  }
  const roadCompletion = Array.isArray(roadPlan) && roadPlan.length > 0 ? clamp01(roadsBuiltOnPlan / roadPlan.length) : 0;

  const sourceContCoverage = clamp01((sourceContainers.length + sourceContainerSitesCount) / Math.max(1, sources.length));
  const upgradeOrStorageReady = storage ? 1 : (upgradeContainer || upgradeContainerSite ? 0.5 : 0);
  const remoteWorkerCount = roleCounts.remoteHarvester + roleCounts.remoteHauler + roleCounts.reserver;
  const damagedRatio = computeDamagedRatio(visibleRooms);

  const energyAvail = room.energyAvailable;
  const energyCap = room.energyCapacityAvailable;

  // Build 22 normalized inputs in [0, 1]; indices 0..12 preserve v1 contract verbatim
  const fullInputs = [
    clamp01(rcl / 8),                                          // 0
    clamp01(progressTotal > 0 ? progress / progressTotal : 0), // 1
    clamp01(energyCap > 0 ? energyAvail / energyCap : 0),      // 2
    clamp01(energyCap / 1300),                                 // 3
    clamp01(roleCounts.harvester / 10),                        // 4
    clamp01(roleCounts.hauler / 10),                           // 5
    clamp01(roleCounts.upgrader / 10),                         // 6
    clamp01(roleCounts.builder / 10),                          // 7
    clamp01(creeps.length / 20),                               // 8
    clamp01(extensions.length / 10),                           // 9
    clamp01(sites.length / 5),                                 // 10
    clamp01(Game.time / 3000),                                 // 11 (fixed v1 horizon)
    clamp01(droppedTotal / 1000),                              // 12
    sourceContCoverage,                                        // 13
    upgradeOrStorageReady,                                     // 14
    clamp01(homeStoredEnergy / 100000),                        // 15
    roadCompletion,                                            // 16
    clamp01(mem.swampRatio || 0),                              // 17
    clamp01(mem.remotes.length / __V2_MAX_REMOTES),            // 18
    clamp01(remoteWorkerCount / 12),                           // 19
    damagedRatio,                                              // 20
    clamp01(energyCap / 1800),                                 // 21
  ];

  const action = __forward(fullInputs);
  mem.actionTicks[action] = (mem.actionTicks[action] || 0) + 1;

  // Execute selected macro action
  if (action === 7) {
    const maxExt = (CONTROLLER_STRUCTURES.extension && CONTROLLER_STRUCTURES.extension[rcl]) || 0;
    if (extensions.length + extSites.length < maxExt && extSites.length < 5 && sites.length < __V2_MAX_SITES) {
      const occupied = __buildOccupiedSet(spawn, ctrl, sources, allStructures, sites);
      if (ctrl) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) occupied.add(tileKey(ctrl.pos.x + dx, ctrl.pos.y + dy));
        }
      }
      for (let s = 0; s < sources.length; s++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) occupied.add(tileKey(sources[s].pos.x + dx, sources[s].pos.y + dy));
        }
      }
      const pos = findExtensionPos(room, spawn, occupied);
      if (pos && room.createConstructionSite(pos.x, pos.y, STRUCTURE_EXTENSION) === OK) {
        mem.extPlaced++;
        mem.spawnsByAction[7]++;
        if (__CFG.record) {
          console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'ext', a: 7, x: pos.x, y: pos.y, l: rcl, e: energyAvail, c: energyCap, n: extensions.length + extSites.length + 1}));
        }
      }
    }
  } else if (action === 8) {
    if (sites.length < __V2_MAX_SITES) {
      const occupied = __buildOccupiedSet(spawn, ctrl, sources, allStructures, sites);
      for (let i = 0; i < sources.length; i++) {
        const src = sources[i];
        const hasCont = sourceContainers.some(c => c.pos.getRangeTo(src) <= 1) ||
          sites.some(st => st.structureType === STRUCTURE_CONTAINER && st.pos.getRangeTo(src) <= 1);
        if (hasCont) continue;
        const pos = findSourceContainerPos(room, src, spawn, occupied);
        if (pos && room.createConstructionSite(pos.x, pos.y, STRUCTURE_CONTAINER) === OK) {
          mem.contPlaced = (mem.contPlaced || 0) + 1;
          mem.spawnsByAction[8]++;
          if (__CFG.record) {
            console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'cont', a: 8, x: pos.x, y: pos.y, l: rcl, e: energyAvail, c: energyCap}));
          }
          break;
        }
      }
    }
  } else if (action === 9) {
    if (!Array.isArray(mem.roadPlan) || mem.roadPlanRemotesCount !== mem.remotes.length) {
      mem.roadPlan = planTrunkRoads(room, spawn, ctrl, sources, mem.remotes);
      mem.roadPlanRemotesCount = mem.remotes.length;
      roadPlan = mem.roadPlan;
    }
    if (roadPlan.length > 0 && sites.length < __V2_MAX_SITES) {
      const res = placeTrunkRoadSites(room, roadPlan, roads, sites, __V2_ROAD_BATCH, __V2_MAX_SITES);
      if (res.placed > 0) {
        mem.roadsPlaced = (mem.roadsPlaced || 0) + res.placed;
        mem.spawnsByAction[9]++;
        if (__CFG.record) {
          console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'road', a: 9, n: res.placed, l: rcl, e: energyAvail, c: energyCap}));
        }
      }
    }
  } else if (action === 10) {
    if (sites.length < __V2_MAX_SITES) {
      const occupied = __buildOccupiedSet(spawn, ctrl, sources, allStructures, sites);
      if (rcl < 4 && ctrl && !upgradeContainer && !upgradeContainerSite) {
        const pos = findUpgradeContainerPos(room, ctrl, spawn, occupied);
        if (pos && room.createConstructionSite(pos.x, pos.y, STRUCTURE_CONTAINER) === OK) {
          mem.contPlaced = (mem.contPlaced || 0) + 1;
          mem.spawnsByAction[10]++;
          if (__CFG.record) {
            console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'ucont', a: 10, x: pos.x, y: pos.y, l: rcl, e: energyAvail, c: energyCap}));
          }
        }
      } else if (rcl >= 4 && !storage && !storageSite) {
        for (let s = 0; s < sources.length; s++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) occupied.add(tileKey(sources[s].pos.x + dx, sources[s].pos.y + dy));
          }
        }
        if (ctrl) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) occupied.add(tileKey(ctrl.pos.x + dx, ctrl.pos.y + dy));
          }
        }
        const pos = findStoragePos(room, spawn, occupied);
        if (pos && room.createConstructionSite(pos.x, pos.y, STRUCTURE_STORAGE) === OK) {
          mem.storagePlaced = (mem.storagePlaced || 0) + 1;
          mem.spawnsByAction[10]++;
          if (__CFG.record) {
            console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'storage', a: 10, x: pos.x, y: pos.y, l: rcl, e: energyAvail, c: energyCap}));
          }
        }
      }
    }
  } else if (action === 11) {
    const activated = activateNextRemote(room.name, mem, __V2_MAX_REMOTES);
    if (activated) {
      mem.spawnsByAction[11]++;
      if (__CFG.record) {
        console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'remote', a: 11, rm: activated, l: rcl, e: energyAvail, c: energyCap}));
      }
    }
  } else if (!spawn.spawning && ((action >= 1 && action <= 6) || (action >= 12 && action <= 14))) {
    let role = null;
    let body = null;
    let creepMem = {w: false};

    if (action === 1) {
      role = 'harvester';
      body = [WORK, CARRY, MOVE];
    } else if (action === 2) {
      role = 'hauler';
      body = [CARRY, CARRY, MOVE, MOVE];
    } else if (action === 3) {
      role = 'upgrader';
      body = [WORK, CARRY, MOVE];
    } else if (action === 4) {
      role = 'builder';
      body = [WORK, CARRY, MOVE];
    } else if (action === 5) {
      role = 'harvester';
      body = buildBodyForRole('harvester', energyCap, {hasSourceContainer: sourceContainers.length > 0});
    } else if (action === 6) {
      role = 'upgrader';
      body = buildBodyForRole('upgrader', energyCap);
    } else if (action === 12 && mem.remotes.length > 0) {
      role = 'remoteHarvester';
      body = buildBodyForRole('remoteHarvester', energyCap);
      const rIdx = mem.remoteSpawnCursor % mem.remotes.length;
      creepMem.rr = mem.remotes[rIdx].name;
      creepMem.si = Math.floor(mem.remoteSpawnCursor / mem.remotes.length);
      mem.remoteSpawnCursor++;
    } else if (action === 13 && mem.remotes.length > 0) {
      role = 'remoteHauler';
      body = buildBodyForRole('remoteHauler', energyCap);
      const rIdx = mem.remoteSpawnCursor % mem.remotes.length;
      creepMem.rr = mem.remotes[rIdx].name;
      mem.remoteSpawnCursor++;
    } else if (action === 14 && mem.remotes.length > 0 && energyAvail >= 650) {
      role = 'reserver';
      body = buildBodyForRole('reserver', energyCap);
      const rIdx = mem.remoteSpawnCursor % mem.remotes.length;
      creepMem.rr = mem.remotes[rIdx].name;
      mem.remoteSpawnCursor++;
    }

    if (role && body) {
      const cost = bodyCost(body);
      if (energyAvail >= cost) {
        creepMem.role = role;
        const name = role[0] + mem.seq;
        const res = spawn.spawnCreep(body, name, {memory: creepMem});
        if (res === OK) {
          mem.seq++;
          mem.spawnsByAction[action]++;
          if (__CFG.record) {
            console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'spawn', a: action, r: role, b: body.length, cost, l: rcl, e: energyAvail, c: energyCap, name, rr: creepMem.rr || null}));
          }
        }
      }
    }
  }

  // Run home & remote pure-labor workers
  const workerCtx = {
    homeRoomName: room.name,
    spawn,
    mem,
    creeps,
    sources,
    activeSources,
    unfilled,
    drops,
    sourceContainers,
    allSourceContainers: sourceContainers,
    depositTargets,
    withdrawTargets,
    repairContainers,
    repairRoads,
    sites,
    ctrl,
  };
  runWorkers(workerCtx);
  if (typeof runRemoteWorkers === 'function' && mem.remotes.length > 0) {
    runRemoteWorkers(workerCtx);
  }

  // Record replay frame
  if (__CFG.record && (Game.time === 1 || Game.time === __CFG.maxTicks || Game.time % __CFG.sampleEvery === 0)) {
    const cum = __cumProgress(rcl, progress);
    const frame = {
      t: Game.time,
      l: rcl,
      p: progress,
      pt: progressTotal,
      cp: cum,
      e: room.energyAvailable,
      c: room.energyCapacityAvailable,
      sp: spawn.spawning ? 1 : 0,
      rc: [
        roleCounts.harvester, roleCounts.hauler, roleCounts.upgrader, roleCounts.builder,
        roleCounts.remoteHarvester, roleCounts.remoteHauler, roleCounts.reserver,
      ],
      ext: extensions.map(ex => [ex.pos.x, ex.pos.y, ex.store[RESOURCE_ENERGY] || 0]),
      st: sites.map(st => [st.pos.x, st.pos.y, st.progress, st.progressTotal]),
      dr: allDrops.filter(d => d.resourceType === RESOURCE_ENERGY).map(d => [d.pos.x, d.pos.y, d.amount]),
      cr: creeps.filter(cr => cr.room.name === room.name).map(cr => [
        cr.pos.x,
        cr.pos.y,
        __ROLE_LIST.indexOf(cr.memory.role),
        cr.store[RESOURCE_ENERGY] || 0,
        cr.store.getCapacity() || 0,
        cr.body.length,
        cr.spawning ? 1 : 0,
      ]),
      rm: mem.remotes.length,
      rd: roads.length,
      ct: allContainers.length,
      sg: storage ? 1 : 0,
    };
    console.log('R_FRM:' + JSON.stringify(frame));
  }

  // Final scoring output
  if (Game.time === __CFG.maxTicks) {
    const cum = __cumProgress(rcl, progress);
    const rcl2Bonus = mem.rcl2Tick !== null && mem.rcl2Tick >= 1 && mem.rcl2Tick <= __CFG.maxTicks ? (__CFG.maxTicks - mem.rcl2Tick) * 2 : 0;
    const rcl3Bonus = mem.rcl3Tick !== null && mem.rcl3Tick >= 1 && mem.rcl3Tick <= __CFG.maxTicks ? (__CFG.maxTicks - mem.rcl3Tick) * 10 : 0;
    const rcl4Bonus = mem.rcl4Tick !== null && mem.rcl4Tick >= 1 && mem.rcl4Tick <= __CFG.maxTicks ? (__CFG.maxTicks - mem.rcl4Tick) * 25 : 0;
    const rcl5Bonus = mem.rcl5Tick !== null && mem.rcl5Tick >= 1 && mem.rcl5Tick <= __CFG.maxTicks ? (__CFG.maxTicks - mem.rcl5Tick) * 60 : 0;
    const score = cum + rcl2Bonus + rcl3Bonus + rcl4Bonus + rcl5Bonus;
    console.log('EVO_END:' + JSON.stringify({
      tick: Game.time,
      rcl,
      progress,
      progressTotal,
      cumProgress: cum,
      rcl2Bonus,
      rcl3Bonus,
      rcl4Bonus,
      rcl5Bonus,
      score,
      rcl2Tick: mem.rcl2Tick,
      rcl3Tick: mem.rcl3Tick,
      rcl4Tick: mem.rcl4Tick,
      rcl5Tick: mem.rcl5Tick,
      ext: extensions.length,
      extPlaced: mem.extPlaced,
      containers: allContainers.length,
      sourceContainers: sourceContainers.length,
      upgradeContainer: upgradeContainer ? 1 : 0,
      hasStorage: storage ? 1 : 0,
      roadsBuilt: roads.length,
      roadPlanLen: Array.isArray(roadPlan) ? roadPlan.length : 0,
      swampRatio: Number((mem.swampRatio || 0).toFixed(4)),
      remotesActive: mem.remotes.length,
      remoteEnergyDelivered: mem.remoteEnergyDelivered || 0,
      damagedRatio: Number(damagedRatio.toFixed(4)),
      sites: sites.length,
      creeps: creeps.length,
      roleCounts,
      spawnsByAction: mem.spawnsByAction,
      actionTicks: mem.actionTicks,
      totalSpawned: mem.seq,
    }));
  }
};
