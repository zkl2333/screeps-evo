/**
 * 外矿执行器 v3：坐矿掉地、容器仅作可选落点而非停工任务、按房缺口搬运与预定。
 */
function findRemoteEntry(mem, roomName) {
  if (!mem.remotes || !roomName) return null;
  for (let i = 0; i < mem.remotes.length; i++) {
    if (mem.remotes[i].name === roomName) return mem.remotes[i];
  }
  return null;
}

function ensureRemoteAssignment(creep, mem) {
  let entry = findRemoteEntry(mem, creep.memory.rr);
  if (!entry && mem.remotes && mem.remotes.length > 0) {
    entry = mem.remotes[0];
    creep.memory.rr = entry.name;
  }
  return entry;
}

function remoteOccupiedSet(room, ctx) {
  if (!ctx.remoteOccupied) ctx.remoteOccupied = {};
  if (ctx.remoteOccupied[room.name]) return ctx.remoteOccupied[room.name];
  const set = new Set();
  const structs = room.find(FIND_STRUCTURES) || [];
  for (let i = 0; i < structs.length; i++) {
    if (structs[i].structureType !== STRUCTURE_ROAD) set.add(tileKey(structs[i].pos.x, structs[i].pos.y));
  }
  const sites = room.find(FIND_MY_CONSTRUCTION_SITES) || [];
  for (let i = 0; i < sites.length; i++) set.add(tileKey(sites[i].pos.x, sites[i].pos.y));
  const srcs = room.find(FIND_SOURCES) || [];
  for (let i = 0; i < srcs.length; i++) set.add(tileKey(srcs[i].pos.x, srcs[i].pos.y));
  if (room.controller) set.add(tileKey(room.controller.pos.x, room.controller.pos.y));
  ctx.remoteOccupied[room.name] = set;
  return set;
}

function runRemoteHarvester(creep, ctx) {
  const entry = ensureRemoteAssignment(creep, ctx.mem);
  if (!entry) return;
  const targetRoomName = entry.name;
  const roughSrc = entry.sources && entry.sources.length > 0 ? entry.sources[(creep.memory.si || 0) % entry.sources.length] : null;
  const intent = resolveCrossRoomIntent(creep.pos, targetRoomName, roughSrc, 1);
  if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') {
    moveByCrossRoomIntent(creep, intent);
    return;
  }

  const room = Game.rooms[targetRoomName];
  if (!room) {
    moveByCrossRoomIntent(creep, intent);
    return;
  }
  if (!entry.seen || Game.time - (entry.lastSeen || 0) >= 200) recordRemoteVision(room, entry, Game.time);

  const sources = room.find(FIND_SOURCES) || [];
  if (sources.length === 0) return;
  if (!Number.isInteger(creep.memory.si) || creep.memory.si >= sources.length) creep.memory.si = 0;
  const src = sources[creep.memory.si % sources.length];

  if (creep.pos.getRangeTo(src) > 1) {
    creep.moveTo(src, {range: 1, reusePath: 8});
    return;
  }

  const cont = src.pos.findInRange(FIND_STRUCTURES, 1, {
    filter: s => s.structureType === STRUCTURE_CONTAINER,
  })[0];
  if (cont && (creep.pos.x !== cont.pos.x || creep.pos.y !== cont.pos.y)) {
    creep.moveTo(cont.pos, {range: 0, reusePath: 8});
    creep.harvest(src);
    return;
  }

  // 基因开启时允许放置外矿容器工地，但只顺手修、绝不中断坐矿。
  const policy = ctx.policy || {};
  if (policy.remoteContainerEnabled && (creep.store.getCapacity(RESOURCE_ENERGY) || 0) > 0) {
    const contSite = src.pos.findInRange(FIND_MY_CONSTRUCTION_SITES, 1, {
      filter: s => s.structureType === STRUCTURE_CONTAINER,
    })[0];
    if (contSite && (creep.store[RESOURCE_ENERGY] || 0) > 0) {
      creep.build(contSite);
    } else if (!cont && !contSite && (creep.memory.nextContTry || 0) <= Game.time) {
      creep.memory.nextContTry = Game.time + 100;
      if (room.find(FIND_MY_CONSTRUCTION_SITES).length < 15 && isContainerSpotSafe(room, creep.pos.x, creep.pos.y, remoteOccupiedSet(room, ctx))) {
        room.createConstructionSite(creep.pos.x, creep.pos.y, STRUCTURE_CONTAINER);
      }
    }
  }

  creep.harvest(src);
  const carry = creep.store[RESOURCE_ENERGY] || 0;
  const contFree = cont ? cont.store.getFreeCapacity(RESOURCE_ENERGY) : 0;
  if (cont && contFree > 0 && carry > 0) creep.transfer(cont, RESOURCE_ENERGY);
  else if (carry > 0) creep.drop(RESOURCE_ENERGY);
}

function deliverRemoteEnergy(creep, ctx) {
  const carry = creep.store[RESOURCE_ENERGY] || 0;
  if (carry <= 0) return;
  const bias = (ctx.policy && ctx.policy.upgradeDeliveryBias) || 0;
  const targets = bias > 0.2 && ctx.depositTargets.length > 0 && ctx.unfilled.length === 0 ? ctx.depositTargets : ctx.unfilled;
  if (targets.length > 0) {
    const target = creep.pos.findClosestByRange(targets);
    if (target) {
      const free = target.store.getFreeCapacity(RESOURCE_ENERGY) || 0;
      const res = creep.transfer(target, RESOURCE_ENERGY);
      if (res === OK) ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + Math.min(carry, free);
      else if (res === ERR_NOT_IN_RANGE) creep.moveTo(target, {reusePath: 8});
      return;
    }
  }
  if (ctx.depositTargets.length > 0) {
    const dep = creep.pos.findClosestByRange(ctx.depositTargets);
    if (dep) {
      const free = dep.store.getFreeCapacity(RESOURCE_ENERGY) || 0;
      const res = creep.transfer(dep, RESOURCE_ENERGY);
      if (res === OK) ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + Math.min(carry, free);
      else if (res === ERR_NOT_IN_RANGE) creep.moveTo(dep, {reusePath: 8});
      return;
    }
  }
  if (ctx.ctrl) {
    if (creep.pos.getRangeTo(ctx.ctrl) > 3) {
      creep.moveTo(ctx.ctrl, {reusePath: 8});
    } else {
      creep.drop(RESOURCE_ENERGY);
      ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + carry;
    }
  }
}

function runRemoteHauler(creep, ctx) {
  const energy = creep.store[RESOURCE_ENERGY] || 0;
  const free = creep.store.getFreeCapacity();
  if (creep.memory.w && energy === 0) creep.memory.w = false;
  else if (!creep.memory.w && (free === 0 || energy >= Math.max(20, (creep.store.getCapacity() || 50) * 0.5))) creep.memory.w = true;

  if (creep.memory.w) {
    const homeCoord = ctx.spawn ? {x: ctx.spawn.pos.x, y: ctx.spawn.pos.y} : null;
    const intent = resolveCrossRoomIntent(creep.pos, ctx.homeRoomName, homeCoord, 5);
    if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') {
      moveByCrossRoomIntent(creep, intent);
      return;
    }
    deliverRemoteEnergy(creep, ctx);
    return;
  }

  const entry = ensureRemoteAssignment(creep, ctx.mem);
  if (!entry) return;
  const targetRoomName = entry.name;
  const knownCoord = entry.sources && entry.sources.length > 0 ? entry.sources[0] : null;
  const intent = resolveCrossRoomIntent(creep.pos, targetRoomName, knownCoord, 4);
  if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') {
    moveByCrossRoomIntent(creep, intent);
    return;
  }

  const room = Game.rooms[targetRoomName];
  if (!room) {
    moveByCrossRoomIntent(creep, intent);
    return;
  }
  if (!entry.seen || Game.time - (entry.lastSeen || 0) >= 200) recordRemoteVision(room, entry, Game.time);

  const drops = room.find(FIND_DROPPED_RESOURCES, {
    filter: d => d.resourceType === RESOURCE_ENERGY && d.amount >= 10,
  });
  if (drops.length > 0) {
    let best = drops[0];
    let bestScore = -Infinity;
    for (let i = 0; i < drops.length; i++) {
      const d = drops[i];
      let claims = 0;
      for (const o of ctx.creeps) {
        if (o !== creep && o.memory.role === 'remoteHauler' && o.memory.dropId === d.id) claims++;
      }
      const score = d.amount / (creep.pos.getRangeTo(d) + 8) - claims * 12;
      if (score > bestScore) {
        bestScore = score;
        best = d;
      }
    }
    creep.memory.dropId = best.id;
    if (creep.pickup(best) === ERR_NOT_IN_RANGE) creep.moveTo(best, {reusePath: 8, ignoreCreeps: false});
    return;
  }
  delete creep.memory.dropId;

  const conts = room.find(FIND_STRUCTURES, {
    filter: s => s.structureType === STRUCTURE_CONTAINER && s.store[RESOURCE_ENERGY] >= 30,
  });
  if (conts.length > 0) {
    const cont = creep.pos.findClosestByRange(conts);
    if (creep.withdraw(cont, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) creep.moveTo(cont, {reusePath: 8, ignoreCreeps: false});
    return;
  }

  if (energy > 0) creep.memory.w = true;
  else if (intent.mode === 'approach_target') moveByCrossRoomIntent(creep, intent);
}

function runReserver(creep, ctx) {
  const entry = ensureRemoteAssignment(creep, ctx.mem);
  if (!entry) return;
  const intent = resolveCrossRoomIntent(creep.pos, entry.name, entry.ctrlPos, 1);
  if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') {
    moveByCrossRoomIntent(creep, intent);
    return;
  }

  const room = Game.rooms[entry.name];
  if (!room) {
    moveByCrossRoomIntent(creep, intent);
    return;
  }
  if (!entry.seen || !entry.ctrlPos || Game.time - (entry.lastSeen || 0) >= 200) recordRemoteVision(room, entry, Game.time);

  const ctrl = room.controller;
  if (!ctrl || (ctrl.owner && !ctrl.my)) return;
  if (creep.reserveController(ctrl) === ERR_NOT_IN_RANGE) creep.moveTo(ctrl, {range: 1, reusePath: 10});
}

function runRemoteWorkers(ctx) {
  for (const creep of ctx.creeps) {
    if (creep.spawning) continue;
    const role = creep.memory.role;
    if (role === 'remoteHarvester') runRemoteHarvester(creep, ctx);
    else if (role === 'remoteHauler') runRemoteHauler(creep, ctx);
    else if (role === 'reserver') runReserver(creep, ctx);
  }
}

module.exports = {runRemoteWorkers};
