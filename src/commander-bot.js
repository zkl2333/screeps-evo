/**
 * 宏观总指挥神经网络（白板起步，权重全随机初始化，纯 JS 零依赖）
 * 结构：13 -> 16 (tanh) -> 8（argmax 选动作）
 */
const __RCL_COST = [0, 200, 45000, 135000, 405000, 1215000, 3645000, 10935000];
const __PART_COST = {work: 100, carry: 50, move: 50};
const __ROLE_LIST = ['harvester', 'hauler', 'upgrader', 'builder'];

function __cumProgress(rcl, progress) {
  let total = progress > 0 ? progress : 0;
  for (let i = 1; i < rcl; i++) total += __RCL_COST[i] || 0;
  return total;
}

function __bodyCost(body) {
  let c = 0;
  for (let i = 0; i < body.length; i++) c += __PART_COST[body[i]] || 0;
  return c;
}

function __buildBigBody(energyCap) {
  const budget = Math.min(energyCap, 1300);
  if (budget < 200) return null;
  const body = [WORK, CARRY, MOVE];
  let left = budget - 200;
  // Balanced expansion pattern: WORK -> MOVE -> CARRY -> MOVE
  const seq = [WORK, MOVE, CARRY, MOVE];
  let idx = 0;
  while (body.length < 50) {
    const part = seq[idx % 4];
    const cost = __PART_COST[part];
    if (left >= cost) {
      body.push(part);
      left -= cost;
      idx++;
    } else if (part === WORK && left >= 50) {
      // Fill leftover 50 energy with MOVE
      body.push(MOVE);
      left -= 50;
      break;
    } else {
      break;
    }
  }
  return body;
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

function __findExtensionPos(room, spawn, occupied) {
  const terrain = room.getTerrain();
  const sx = spawn.pos.x;
  const sy = spawn.pos.y;
  const parity = (sx + sy) & 1;
  for (let r = 2; r <= 12; r++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
        const x = sx + dx;
        const y = sy + dy;
        if (x < 2 || x > 47 || y < 2 || y > 47) continue;
        if (((x + y) & 1) !== parity) continue;
        if (terrain.get(x, y) === TERRAIN_MASK_WALL) continue;
        const key = (y << 6) | x;
        if (occupied.has(key)) continue;
        return {x, y};
      }
    }
  }
  return null;
}

function __clamp01(v) {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function __initMemory() {
  if (!Memory.evo) {
    Memory.evo = {
      seq: 0,
      lastRcl: 1,
      rcl2Tick: null,
      rcl3Tick: null,
      rcl4Tick: null,
      spawnsByAction: [0, 0, 0, 0, 0, 0, 0, 0],
      extPlaced: 0,
      actionTicks: [0, 0, 0, 0, 0, 0, 0, 0],
    };
  }
}

module.exports.loop = function () {
  __initMemory();
  const mem = Memory.evo;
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

  if (rcl >= 2 && mem.rcl2Tick === null) {
    mem.rcl2Tick = Game.time;
    if (__CFG.record) console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'rcl', l: 2, e: room.energyAvailable, c: room.energyCapacityAvailable}));
  }
  if (rcl >= 3 && mem.rcl3Tick === null) {
    mem.rcl3Tick = Game.time;
    if (__CFG.record) console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'rcl', l: 3, e: room.energyAvailable, c: room.energyCapacityAvailable}));
  }
  if (rcl >= 4 && mem.rcl4Tick === null) {
    mem.rcl4Tick = Game.time;
    if (__CFG.record) console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'rcl', l: 4, e: room.energyAvailable, c: room.energyCapacityAvailable}));
  }
  mem.lastRcl = rcl;

  const creeps = Object.values(Game.creeps);
  const roleCounts = {harvester: 0, hauler: 0, upgrader: 0, builder: 0};
  for (let i = 0; i < creeps.length; i++) {
    const r = creeps[i].memory.role;
    if (roleCounts[r] !== undefined) roleCounts[r]++;
  }

  const sources = room.find(FIND_SOURCES);
  const activeSources = [];
  for (let i = 0; i < sources.length; i++) {
    if (sources[i].energy > 0) activeSources.push(sources[i]);
  }

  const myStructures = room.find(FIND_MY_STRUCTURES);
  const extensions = [];
  const unfilled = [];
  for (let i = 0; i < myStructures.length; i++) {
    const s = myStructures[i];
    if (s.structureType === STRUCTURE_EXTENSION) {
      extensions.push(s);
      if (s.store.getFreeCapacity(RESOURCE_ENERGY) > 0) unfilled.push(s);
    } else if (s.structureType === STRUCTURE_SPAWN) {
      if (s.store.getFreeCapacity(RESOURCE_ENERGY) > 0) unfilled.push(s);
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

  const containers = room.find(FIND_STRUCTURES, {
    filter: s => (s.structureType === STRUCTURE_CONTAINER || s.structureType === STRUCTURE_STORAGE) && s.store[RESOURCE_ENERGY] >= 30,
  });

  const sites = room.find(FIND_MY_CONSTRUCTION_SITES);
  const extSites = [];
  for (let i = 0; i < sites.length; i++) {
    if (sites[i].structureType === STRUCTURE_EXTENSION) extSites.push(sites[i]);
  }

  // Build 13 normalized inputs in [0, 1]
  const energyAvail = room.energyAvailable;
  const energyCap = room.energyCapacityAvailable;
  const inputs = [
    __clamp01(rcl / 8),
    __clamp01(progressTotal > 0 ? progress / progressTotal : 0),
    __clamp01(energyCap > 0 ? energyAvail / energyCap : 0),
    __clamp01(energyCap / 1300),
    __clamp01(roleCounts.harvester / 10),
    __clamp01(roleCounts.hauler / 10),
    __clamp01(roleCounts.upgrader / 10),
    __clamp01(roleCounts.builder / 10),
    __clamp01(creeps.length / 20),
    __clamp01(extensions.length / 10),
    __clamp01(sites.length / 5),
    __clamp01(Game.time / __CFG.maxTicks),
    __clamp01(droppedTotal / 1000),
  ];

  const action = __forward(inputs);
  mem.actionTicks[action] = (mem.actionTicks[action] || 0) + 1;

  // Execute action
  if (action === 7) {
    const maxExt = (CONTROLLER_STRUCTURES.extension && CONTROLLER_STRUCTURES.extension[rcl]) || 0;
    if (extensions.length + extSites.length < maxExt && extSites.length < 5) {
      const occupied = new Set();
      occupied.add((spawn.pos.y << 6) | spawn.pos.x);
      for (let i = 0; i < extensions.length; i++) occupied.add((extensions[i].pos.y << 6) | extensions[i].pos.x);
      for (let i = 0; i < sites.length; i++) occupied.add((sites[i].pos.y << 6) | sites[i].pos.x);
      if (ctrl) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) occupied.add(((ctrl.pos.y + dy) << 6) | (ctrl.pos.x + dx));
        }
      }
      for (let s = 0; s < sources.length; s++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) occupied.add(((sources[s].pos.y + dy) << 6) | (sources[s].pos.x + dx));
        }
      }
      const pos = __findExtensionPos(room, spawn, occupied);
      if (pos) {
        const res = room.createConstructionSite(pos.x, pos.y, STRUCTURE_EXTENSION);
        if (res === OK) {
          mem.extPlaced++;
          mem.spawnsByAction[7]++;
          if (__CFG.record) {
            console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'ext', a: 7, x: pos.x, y: pos.y, l: rcl, e: energyAvail, c: energyCap, n: extensions.length + extSites.length + 1}));
          }
        }
      }
    }
  } else if (action >= 1 && action <= 6 && !spawn.spawning) {
    let role = null;
    let body = null;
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
      body = __buildBigBody(energyCap);
    } else if (action === 6) {
      role = 'upgrader';
      body = __buildBigBody(energyCap);
    }
    if (role && body) {
      const cost = __bodyCost(body);
      if (energyAvail >= cost) {
        const name = role[0] + mem.seq;
        const res = spawn.spawnCreep(body, name, {memory: {role, w: false}});
        if (res === OK) {
          mem.seq++;
          mem.spawnsByAction[action]++;
          if (__CFG.record) {
            console.log('R_EVT:' + JSON.stringify({t: Game.time, k: 'spawn', a: action, r: role, b: body.length, cost, l: rcl, e: energyAvail, c: energyCap, name}));
          }
        }
      }
    }
  }

  // Run pure-labor workers
  runWorkers({creeps, sources, activeSources, unfilled, drops, containers, sites, ctrl});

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
      rc: [roleCounts.harvester, roleCounts.hauler, roleCounts.upgrader, roleCounts.builder],
      ext: extensions.map(ex => [ex.pos.x, ex.pos.y, ex.store[RESOURCE_ENERGY] || 0]),
      st: sites.map(st => [st.pos.x, st.pos.y, st.progress, st.progressTotal]),
      dr: allDrops.filter(d => d.resourceType === RESOURCE_ENERGY).map(d => [d.pos.x, d.pos.y, d.amount]),
      cr: creeps.map(cr => [
        cr.pos.x,
        cr.pos.y,
        __ROLE_LIST.indexOf(cr.memory.role),
        cr.store[RESOURCE_ENERGY] || 0,
        cr.store.getCapacity() || 0,
        cr.body.length,
        cr.spawning ? 1 : 0,
      ]),
    };
    console.log('R_FRM:' + JSON.stringify(frame));
  }

  // Final scoring output
  if (Game.time === __CFG.maxTicks) {
    const cum = __cumProgress(rcl, progress);
    const rcl2Bonus = mem.rcl2Tick !== null ? (__CFG.maxTicks - mem.rcl2Tick) * 2 : 0;
    const rcl3Bonus = mem.rcl3Tick !== null ? (__CFG.maxTicks - mem.rcl3Tick) * 10 : 0;
    const score = cum + rcl2Bonus + rcl3Bonus;
    console.log('EVO_END:' + JSON.stringify({
      tick: Game.time,
      rcl,
      progress,
      progressTotal,
      cumProgress: cum,
      rcl2Bonus,
      rcl3Bonus,
      score,
      rcl2Tick: mem.rcl2Tick,
      rcl3Tick: mem.rcl3Tick,
      rcl4Tick: mem.rcl4Tick,
      ext: extensions.length,
      extPlaced: mem.extPlaced,
      sites: sites.length,
      creeps: creeps.length,
      roleCounts,
      spawnsByAction: mem.spawnsByAction,
      actionTicks: mem.actionTicks,
      totalSpawned: mem.seq,
    }));
  }
};
