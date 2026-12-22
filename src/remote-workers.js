/**
 * 外矿打工人执行器（remoteHarvester / remoteHauler / reserver）
 * 使用 planner-v2.js 的 resolveCrossRoomIntent 防止无视野空指针与跨房边界抖动。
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

function runRemoteHarvester(creep, ctx) {
  const entry = ensureRemoteAssignment(creep, ctx.mem);
  if (!entry) return;
  const targetRoomName = entry.name;
  const idx = creep.memory.si || 0;
  const knownSrc = entry.sources && entry.sources.length > 0 ? entry.sources[idx % entry.sources.length] : null;

  const intent = resolveCrossRoomIntent(creep.pos, targetRoomName, knownSrc, 1);
  if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') {
    moveByCrossRoomIntent(creep, intent);
    return;
  }

  const room = Game.rooms[targetRoomName];
  if (!room) {
    moveByCrossRoomIntent(creep, intent);
    return;
  }
  if (!entry.seen || Game.time - (entry.lastSeen || 0) >= 200) {
    recordRemoteVision(room, entry, Game.time);
  }

  const sources = room.find(FIND_SOURCES);
  if (!sources || sources.length === 0) return;
  const src = sources[idx % sources.length];

  // Look for container or container site next to source
  const cont = src.pos.findInRange(FIND_STRUCTURES, 1, {
    filter: s => s.structureType === STRUCTURE_CONTAINER,
  })[0];

  if (cont) {
    if (creep.pos.x !== cont.pos.x || creep.pos.y !== cont.pos.y) {
      creep.moveTo(cont.pos, {range: 0, reusePath: 8});
      return;
    }
    if (cont.hits < cont.hitsMax * 0.75 && (creep.store[RESOURCE_ENERGY] || 0) > 0) {
      creep.repair(cont);
    } else {
      creep.harvest(src);
    }
    return;
  }

  const contSite = src.pos.findInRange(FIND_MY_CONSTRUCTION_SITES, 1, {
    filter: s => s.structureType === STRUCTURE_CONTAINER,
  })[0];

  if (contSite) {
    const carry = creep.store[RESOURCE_ENERGY] || 0;
    const free = creep.store.getFreeCapacity();
    if (creep.memory.bld && carry === 0) creep.memory.bld = false;
    else if (!creep.memory.bld && (free <= 5 || carry >= 45)) creep.memory.bld = true;
    if (creep.memory.bld) {
      if (creep.build(contSite) === ERR_NOT_IN_RANGE) {
        creep.moveTo(contSite, {range: 3, reusePath: 8});
      }
      return;
    }
    if (creep.harvest(src) === ERR_NOT_IN_RANGE) {
      creep.moveTo(src, {range: 1, reusePath: 8});
    }
    return;
  }
  delete creep.memory.bld;

  // Stand next to source; optionally drop a container construction site if allowed
  const rangeToSrc = creep.pos.getRangeTo(src);
  if (rangeToSrc > 1) {
    creep.moveTo(src, {range: 1, reusePath: 8});
    return;
  }

  if (creep.pos.x > 0 && creep.pos.x < 49 && creep.pos.y > 0 && creep.pos.y < 49) {
    const sitesCount = room.find(FIND_MY_CONSTRUCTION_SITES).length;
    if (sitesCount < 20 && (creep.memory.tryCont || 0) < Game.time) {
      creep.memory.tryCont = Game.time + 50;
      room.createConstructionSite(creep.pos.x, creep.pos.y, STRUCTURE_CONTAINER);
    }
  }
  creep.harvest(src);
}

function deliverRemoteEnergy(creep, ctx) {
  const carry = creep.store[RESOURCE_ENERGY] || 0;
  if (ctx.unfilled.length > 0) {
    const target = creep.pos.findClosestByRange(ctx.unfilled);
    if (target) {
      const free = target.store.getFreeCapacity(RESOURCE_ENERGY) || 0;
      const res = creep.transfer(target, RESOURCE_ENERGY);
      if (res === OK) {
        ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + Math.min(carry, free);
      } else if (res === ERR_NOT_IN_RANGE) {
        creep.moveTo(target, {reusePath: 8});
      }
      return true;
    }
  }
  if (ctx.depositTargets.length > 0) {
    const dep = creep.pos.findClosestByRange(ctx.depositTargets);
    if (dep) {
      const free = dep.store.getFreeCapacity(RESOURCE_ENERGY) || 0;
      const res = creep.transfer(dep, RESOURCE_ENERGY);
      if (res === OK) {
        ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + Math.min(carry, free);
      } else if (res === ERR_NOT_IN_RANGE) {
        creep.moveTo(dep, {reusePath: 8});
      }
      return true;
    }
  }
  if (ctx.ctrl) {
    if (creep.pos.getRangeTo(ctx.ctrl) > 3) {
      creep.moveTo(ctx.ctrl, {range: 3, reusePath: 8});
    } else {
      creep.drop(RESOURCE_ENERGY);
      ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + carry;
    }
    return true;
  }
  creep.drop(RESOURCE_ENERGY);
  return true;
}

function runRemoteHauler(creep, ctx) {
  const energy = creep.store[RESOURCE_ENERGY] || 0;
  const free = creep.store.getFreeCapacity();
  if (creep.memory.w && energy === 0) creep.memory.w = false;
  else if (!creep.memory.w && free === 0) creep.memory.w = true;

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
  if (!entry.seen || Game.time - (entry.lastSeen || 0) >= 200) {
    recordRemoteVision(room, entry, Game.time);
  }

  const drops = room.find(FIND_DROPPED_RESOURCES, {
    filter: d => d.resourceType === RESOURCE_ENERGY && d.amount >= 10,
  });
  if (drops.length > 0) {
    let best = drops[0];
    for (let i = 1; i < drops.length; i++) {
      if (drops[i].amount > best.amount) best = drops[i];
    }
    if (creep.pickup(best) === ERR_NOT_IN_RANGE) {
      creep.moveTo(best, {reusePath: 8, ignoreCreeps: false});
    }
    return;
  }

  const conts = room.find(FIND_STRUCTURES, {
    filter: s => s.structureType === STRUCTURE_CONTAINER && s.store[RESOURCE_ENERGY] >= 30,
  });
  if (conts.length > 0) {
    const cont = creep.pos.findClosestByRange(conts);
    if (creep.withdraw(cont, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
      creep.moveTo(cont, {reusePath: 8, ignoreCreeps: false});
    }
    return;
  }

  if (energy > 0) {
    creep.memory.w = true;
    return;
  }
  if (intent.mode === 'approach_target') {
    moveByCrossRoomIntent(creep, intent);
  }
}

function runReserver(creep, ctx) {
  const entry = ensureRemoteAssignment(creep, ctx.mem);
  if (!entry) return;
  const targetRoomName = entry.name;
  const intent = resolveCrossRoomIntent(creep.pos, targetRoomName, entry.ctrlPos, 1);
  if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') {
    moveByCrossRoomIntent(creep, intent);
    return;
  }

  const room = Game.rooms[targetRoomName];
  if (!room) {
    moveByCrossRoomIntent(creep, intent);
    return;
  }
  if (!entry.seen || !entry.ctrlPos || Game.time - (entry.lastSeen || 0) >= 200) {
    recordRemoteVision(room, entry, Game.time);
  }

  const ctrl = room.controller;
  if (!ctrl) return;
  if (ctrl.owner && !ctrl.my) return;
  const res = creep.reserveController(ctrl);
  if (res === ERR_NOT_IN_RANGE) {
    creep.moveTo(ctrl, {range: 1, reusePath: 10});
  }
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
