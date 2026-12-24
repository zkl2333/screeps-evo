/**
 * 主房底层执行器：坐矿直充 / 0-CARRY 掉地采矿 / 无 hauler 开局互保 / 窄矿口单向让位。
 * 零孵化规则与人数硬编码上限，仅执行纯体力意图。
 */
function countWorkParts(creep) {
  let n = 0;
  for (let i = 0; i < creep.body.length; i++) {
    const t = creep.body[i].type || creep.body[i];
    if (t === WORK) n++;
  }
  return n;
}

function creepEnergy(creep) {
  return creep.store[RESOURCE_ENERGY] || 0;
}

function posRange(a, b) {
  const pa = a.pos || a;
  const pb = b.pos || b;
  return Math.max(Math.abs(pa.x - pb.x), Math.abs(pa.y - pb.y));
}

function transferOrMove(creep, target) {
  const res = creep.transfer(target, RESOURCE_ENERGY);
  if (res === ERR_NOT_IN_RANGE) creep.moveTo(target, {reusePath: 8, ignoreCreeps: false});
  return res;
}

function pickSourceIndex(creep, ctx) {
  const sources = ctx.sources || [];
  if (sources.length === 0) return 0;
  if (Number.isInteger(creep.memory.si) && creep.memory.si >= 0 && creep.memory.si < sources.length) {
    return creep.memory.si;
  }
  const load = new Array(sources.length).fill(0);
  for (let i = 0; i < ctx.creeps.length; i++) {
    const o = ctx.creeps[i];
    if (o.memory.role === 'harvester' && Number.isInteger(o.memory.si) && o.memory.si >= 0 && o.memory.si < sources.length) {
      load[o.memory.si]++;
    }
  }
  let best = 0;
  let bestScore = Infinity;
  for (let i = 0; i < sources.length; i++) {
    const score = load[i] * 100 + creep.pos.getRangeTo(sources[i]);
    if (score < bestScore) {
      bestScore = score;
      best = i;
    }
  }
  creep.memory.si = best;
  return best;
}

function pickDropForHauler(creep, ctx, pool = ctx.drops, includeUpgradeZone = false) {
  const raw = pool || [];
  if (raw.length === 0) return null;
  const outside = raw.filter(d => includeUpgradeZone || !(ctx.ctrl && posRange(d.pos, ctx.ctrl) <= 3));
  const drops = outside.length > 0 ? outside : ((ctx.unfilled && ctx.unfilled.length > 0) ? raw : []);
  if (drops.length === 0) return null;
  const claims = new Map();
  for (let i = 0; i < ctx.creeps.length; i++) {
    const o = ctx.creeps[i];
    if (o !== creep && o.memory.role === 'hauler' && o.memory.dropId) {
      claims.set(o.memory.dropId, (claims.get(o.memory.dropId) || 0) + 1);
    }
  }
  let best = null;
  let bestScore = -Infinity;
  for (let i = 0; i < drops.length; i++) {
    const d = drops[i];
    const claimed = claims.get(d.id) || 0;
    const effective = Math.max(0, (d.amount || 0) - claimed * 50);
    if (effective < 10 && drops.length > 1) continue;
    const dist = posRange(creep.pos, d.pos);
    const score = (effective + 15) / (dist + 6) - claimed * 4;
    if (score > bestScore) {
      bestScore = score;
      best = d;
    }
  }
  if (best) creep.memory.dropId = best.id;
  return best;
}

function deliverToUnfilled(creep, ctx) {
  if (!ctx.unfilled || ctx.unfilled.length === 0) return false;
  const target = creep.pos.findClosestByRange(ctx.unfilled);
  if (!target) return false;
  transferOrMove(creep, target);
  return true;
}

function deliverToUpgradeZone(creep, ctx) {
  const upgraders = ctx.creeps.filter(c => !c.spawning && c.memory.role === 'upgrader' && c.store.getFreeCapacity(RESOURCE_ENERGY) > 0);
  let adj = null;
  for (let i = 0; i < upgraders.length; i++) {
    if (creep.pos.getRangeTo(upgraders[i]) <= 1) {
      adj = upgraders[i];
      break;
    }
  }
  if (adj) {
    creep.transfer(adj, RESOURCE_ENERGY);
    return true;
  }
  if (ctx.upgradeContainer && ctx.upgradeContainer.store.getFreeCapacity(RESOURCE_ENERGY) > 0 && creep.pos.getRangeTo(ctx.upgradeContainer) <= 1) {
    creep.transfer(ctx.upgradeContainer, RESOURCE_ENERGY);
    return true;
  }
  if (ctx.ctrl) {
    if (creep.pos.getRangeTo(ctx.ctrl) > 3) creep.moveTo(ctx.ctrl, {reusePath: 8, range: 3, ignoreCreeps: false});
    else if (creep.store.getCapacity() > 0) creep.drop(RESOURCE_ENERGY);
    return true;
  }
  return false;
}

function deliverHaulerLoad(creep, ctx) {
  const bias = (ctx.policy && ctx.policy.upgradeDeliveryBias) || 0;
  const reserveRatio = (ctx.policy && ctx.policy.spawnReserveRatio !== undefined) ? ctx.policy.spawnReserveRatio : 0.5;
  const needSpawnReserve = ctx.unfilled.length > 0 && ctx.homeEnergyCapacity > 0 && (ctx.homeEnergyAvailable / ctx.homeEnergyCapacity) < reserveRatio;
  const preferUpgrade = bias > 0.15 && !needSpawnReserve;
  if (preferUpgrade && deliverToUpgradeZone(creep, ctx)) return;
  if (deliverToUnfilled(creep, ctx)) return;
  if (ctx.depositTargets && ctx.depositTargets.length > 0) {
    const dep = creep.pos.findClosestByRange(ctx.depositTargets);
    if (dep && transferOrMove(creep, dep) === OK) return;
    if (dep && creep.pos.getRangeTo(dep) > 1) return;
  }
  deliverToUpgradeZone(creep, ctx);
}

function gatherEnergy(creep, ctx, allowContainers = true, preferUpgradeDrops = false) {
  if (preferUpgradeDrops && ctx.ctrl) {
    const near = (ctx.drops || []).filter(d => posRange(d.pos, ctx.ctrl) <= 3);
    if (near.length > 0) {
      const drop = pickDropForHauler(creep, ctx, near, true);
      if (drop) {
        if (creep.pickup(drop) === ERR_NOT_IN_RANGE) creep.moveTo(drop, {reusePath: 8, ignoreCreeps: false});
        return true;
      }
    }
  }
  const drop = pickDropForHauler(creep, ctx);
  if (drop) {
    if (creep.pickup(drop) === ERR_NOT_IN_RANGE) creep.moveTo(drop, {reusePath: 8, ignoreCreeps: false});
    return true;
  }
  if (allowContainers && ctx.sourceContainers && ctx.sourceContainers.length > 0) {
    const filled = ctx.sourceContainers.filter(c => c.store[RESOURCE_ENERGY] >= 30);
    if (filled.length > 0) {
      const sc = creep.pos.findClosestByRange(filled);
      if (sc) {
        if (creep.withdraw(sc, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) creep.moveTo(sc, {reusePath: 8});
        return true;
      }
    }
  }
  if (ctx.withdrawTargets && ctx.withdrawTargets.length > 0) {
    const st = creep.pos.findClosestByRange(ctx.withdrawTargets);
    if (st) {
      if (creep.withdraw(st, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) creep.moveTo(st, {reusePath: 8});
      return true;
    }
  }
  if (countWorkParts(creep) <= 0) {
    const anyCont = (ctx.sourceContainers || []).filter(c => c.store[RESOURCE_ENERGY] > 0);
    if (anyCont.length > 0) {
      const sc = creep.pos.findClosestByRange(anyCont);
      if (sc) {
        if (creep.withdraw(sc, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) creep.moveTo(sc, {reusePath: 8});
        return true;
      }
    }
    return false;
  }
  const pool = ctx.activeSources.length > 0 ? ctx.activeSources : ctx.sources;
  if (!pool || pool.length === 0) return false;
  const si = Number.isInteger(creep.memory.si) ? creep.memory.si % pool.length : 0;
  const src = pool[si] || pool[0];
  if (creep.harvest(src) === ERR_NOT_IN_RANGE) creep.moveTo(src, {reusePath: 8, ignoreCreeps: false});
  return true;
}

function sourceOpenSlots(src, ctx) {
  const minersNear = ctx.creeps.filter(c => !c.spawning && c.memory.role === 'harvester' && c.pos.getRangeTo(src) <= 1).length;
  const terrainObj = src.room || (ctx.homeRoom && ctx.homeRoom.getTerrain ? ctx.homeRoom : null);
  if (terrainObj && terrainObj.getTerrain) {
    const terrain = terrainObj.getTerrain();
    const wall = typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1;
    let walkable = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = src.pos.x + dx;
        const ny = src.pos.y + dy;
        if (nx >= 0 && ny >= 0 && nx < 50 && ny < 50 && terrain.get(nx, ny) !== wall) walkable++;
      }
    }
    return {openSlots: Math.max(0, walkable - minersNear), minersNear};
  }
  return {openSlots: Math.max(0, 3 - minersNear), minersNear};
}

function runHarvester(creep, ctx) {
  const sources = ctx.sources || [];
  if (sources.length === 0) return;
  const src = sources[pickSourceIndex(creep, ctx)];
  const myWork = countWorkParts(creep);
  const slotInfo = sourceOpenSlots(src, ctx);
  let strongest = 0;
  let strongestRange = 99;
  for (let i = 0; i < ctx.creeps.length; i++) {
    const o = ctx.creeps[i];
    if (o === creep || o.spawning || o.memory.role !== 'harvester') continue;
    if (!o.room || o.room.name !== creep.room.name) continue;
    const w = countWorkParts(o);
    if (w >= myWork + 2) {
      const r = o.pos.getRangeTo(src);
      if (r < strongestRange || (r === strongestRange && w > strongest)) {
        strongest = w;
        strongestRange = r;
      }
    }
  }
  const nextRole = nextMinerRole('harvester', myWork, strongest, slotInfo.openSlots, strongestRange);
  if (nextRole !== 'harvester') {
    creep.memory.role = 'upgrader';
    creep.memory.w = creepEnergy(creep) > 0;
    runUpgrader(creep, ctx);
    return;
  }

  const range = creep.pos.getRangeTo(src);
  const bootstrap = (ctx.haulerCount || 0) === 0 && ctx.unfilled.length > 0;
  if (range > 1) {
    if (bootstrap && creepEnergy(creep) > 0 && (creep.store.getFreeCapacity() === 0 || creep.memory.w)) {
      deliverToUnfilled(creep, ctx);
      return;
    }
    creep.moveTo(src, {reusePath: 8, range: 1, ignoreCreeps: false});
    return;
  }

  creep.harvest(src);
  let energy = creepEnergy(creep);
  const capacity = creep.store.getCapacity ? (creep.store.getCapacity() || 0) : 0;
  if (capacity === 0 || energy === 0) return;

  if (bootstrap) {
    if (deliverToUnfilled(creep, ctx)) return;
  }
  const adjTarget = ctx.unfilled.filter(u => creep.pos.getRangeTo(u.pos) <= 1)[0];
  if (adjTarget) {
    creep.transfer(adjTarget, RESOURCE_ENERGY);
    energy = creepEnergy(creep);
    if (energy === 0) return;
  }
  const adjCont = (ctx.allSourceContainers || []).filter(c => c.pos && creep.pos.getRangeTo(c.pos) <= 1 && c.store.getFreeCapacity(RESOURCE_ENERGY) > 0)[0];
  if (adjCont) {
    creep.transfer(adjCont, RESOURCE_ENERGY);
    energy = creepEnergy(creep);
  }
  if (energy > 0) creep.drop(RESOURCE_ENERGY);
}

function runHauler(creep, ctx) {
  const energy = creepEnergy(creep);
  const free = creep.store.getFreeCapacity();
  if (creep.memory.w && energy === 0) {
    creep.memory.w = false;
    delete creep.memory.dropId;
  } else if (!creep.memory.w && (free === 0 || (energy >= 25 && ctx.unfilled.length > 0))) {
    creep.memory.w = true;
  }

  if (creep.memory.w) {
    deliverHaulerLoad(creep, ctx);
    return;
  }

  if (ctx.unfilled.length > 0 && ctx.withdrawTargets && ctx.withdrawTargets.length > 0 && (ctx.drops.length === 0)) {
    const st = creep.pos.findClosestByRange(ctx.withdrawTargets);
    if (st) {
      if (creep.withdraw(st, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) creep.moveTo(st, {reusePath: 8});
      return;
    }
  }
  if (gatherEnergy(creep, ctx, true)) return;
  if (energy > 0) {
    creep.memory.w = true;
    deliverHaulerLoad(creep, ctx);
  }
}

function upgradeOrDrop(creep, ctx) {
  if (ctx.ctrl) {
    const res = creep.upgradeController(ctx.ctrl);
    if (res === ERR_NOT_IN_RANGE) creep.moveTo(ctx.ctrl, {reusePath: 8, range: 3});
    else if (res === ERR_NO_BODYPART && creepEnergy(creep) > 0) creep.drop(RESOURCE_ENERGY);
    return;
  }
  if (creepEnergy(creep) > 0) creep.drop(RESOURCE_ENERGY);
}

function runUpgrader(creep, ctx) {
  if (creepEnergy(creep) === 0) creep.memory.w = false;
  else if (creep.store.getFreeCapacity() === 0) creep.memory.w = true;

  if ((ctx.haulerCount || 0) === 0 && ctx.unfilled.length > 0) {
    if (creepEnergy(creep) > 0) {
      deliverToUnfilled(creep, ctx);
      return;
    }
    gatherEnergy(creep, ctx, true);
    return;
  }

  if (creep.memory.w) {
    if (creepEnergy(creep) > 0) upgradeOrDrop(creep, ctx);
    else creep.memory.w = false;
    return;
  }
  if (ctx.upgradeContainer && ctx.upgradeContainer.store[RESOURCE_ENERGY] >= 20 && creep.pos.getRangeTo(ctx.upgradeContainer) <= 1) {
    creep.withdraw(ctx.upgradeContainer, RESOURCE_ENERGY);
    upgradeOrDrop(creep, ctx);
    return;
  }
  gatherEnergy(creep, ctx, true, true);
  if (creep.store.getFreeCapacity() === 0) creep.memory.w = true;
}

function runBuilder(creep, ctx) {
  if (creepEnergy(creep) === 0) creep.memory.w = false;
  else if (creep.store.getFreeCapacity() === 0) creep.memory.w = true;

  if ((ctx.haulerCount || 0) === 0 && ctx.unfilled.length > 0 && creepEnergy(creep) > 0) {
    deliverToUnfilled(creep, ctx);
    return;
  }
  if (creep.memory.w) {
    if (ctx.sites.length > 0) {
      const priority = ctx.sites.filter(s => s.structureType !== STRUCTURE_ROAD);
      const site = creep.pos.findClosestByRange(priority.length > 0 ? priority : ctx.sites);
      if (site) {
        if (creep.build(site) === ERR_NOT_IN_RANGE) creep.moveTo(site, {reusePath: 8, range: 3});
        return;
      }
    }
    const repairs = (ctx.repairContainers && ctx.repairContainers.length > 0 ? ctx.repairContainers : ctx.repairRoads) || [];
    if (repairs.length > 0 && creepEnergy(creep) > 0) {
      const target = creep.pos.findClosestByRange(repairs);
      if (target) {
        if (creep.repair(target) === ERR_NOT_IN_RANGE) creep.moveTo(target, {reusePath: 8, range: 3});
        return;
      }
    }
    if (creepEnergy(creep) > 0) upgradeOrDrop(creep, ctx);
    return;
  }
  if (gatherEnergy(creep, ctx, true) && creep.store.getFreeCapacity() === 0) creep.memory.w = true;
}

function runWorkers(ctx) {
  const haulerCount = ctx.creeps.filter(c => !c.spawning && c.memory.role === 'hauler').length;
  ctx.haulerCount = haulerCount;
  for (const creep of ctx.creeps) {
    if (creep.spawning) continue;
    const role = creep.memory.role;
    if (role !== 'harvester' && role !== 'hauler' && role !== 'upgrader' && role !== 'builder') continue;

    if (creep.room.name !== ctx.homeRoomName) {
      const intent = resolveCrossRoomIntent(creep.pos, ctx.homeRoomName, ctx.spawn ? {x: ctx.spawn.pos.x, y: ctx.spawn.pos.y} : null, 4);
      moveByCrossRoomIntent(creep, intent);
      continue;
    }

    if (role === 'harvester') runHarvester(creep, ctx);
    else if (role === 'hauler') runHauler(creep, ctx);
    else if (role === 'upgrader') runUpgrader(creep, ctx);
    else if (role === 'builder') runBuilder(creep, ctx);
  }
}

module.exports = {runWorkers};
