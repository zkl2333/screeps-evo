/**
 * 主房底层打工人执行器（固定 4 兵种，纯体力活，零孵化规则 / 零兵种数量上限）
 */
function pickHomeEnergySource(creep, ctx, preferStorage) {
  if (ctx.drops.length > 0) {
    const drop = creep.pos.findClosestByRange(ctx.drops);
    if (drop) {
      if (creep.pickup(drop) === ERR_NOT_IN_RANGE) {
        creep.moveTo(drop, {reusePath: 8, ignoreCreeps: false});
      }
      return true;
    }
  }
  if (preferStorage && ctx.withdrawTargets.length > 0) {
    const storeTarget = creep.pos.findClosestByRange(ctx.withdrawTargets);
    if (storeTarget) {
      if (creep.withdraw(storeTarget, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
        creep.moveTo(storeTarget, {reusePath: 8, ignoreCreeps: false});
      }
      return true;
    }
  }
  if (!preferStorage && ctx.sourceContainers.length > 0) {
    const sc = creep.pos.findClosestByRange(ctx.sourceContainers);
    if (sc && sc.store[RESOURCE_ENERGY] >= 30) {
      if (creep.withdraw(sc, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
        creep.moveTo(sc, {reusePath: 8, ignoreCreeps: false});
      }
      return true;
    }
  }
  return false;
}

function gatherEnergy(creep, ctx, preferDrops, preferStorage) {
  if (preferDrops && pickHomeEnergySource(creep, ctx, preferStorage)) {
    return true;
  }
  const src = ctx.activeSources.length > 0
    ? creep.pos.findClosestByPath(ctx.activeSources, {ignoreCreeps: true}) || ctx.activeSources[0]
    : ctx.sources[0];
  if (!src) return false;
  if (creep.harvest(src) === ERR_NOT_IN_RANGE) {
    creep.moveTo(src, {reusePath: 8, ignoreCreeps: false});
  }
  return true;
}

function upgradeOrDrop(creep, ctx) {
  const ctrl = ctx.ctrl;
  if (ctrl) {
    const res = creep.upgradeController(ctrl);
    if (res === ERR_NOT_IN_RANGE) {
      creep.moveTo(ctrl, {reusePath: 8, range: 3});
    } else if (res === ERR_NO_BODYPART) {
      creep.drop(RESOURCE_ENERGY);
    }
    return;
  }
  creep.drop(RESOURCE_ENERGY);
}

function countWorkParts(creep) {
  let n = 0;
  for (let i = 0; i < creep.body.length; i++) {
    if (creep.body[i].type === WORK) n++;
  }
  return n;
}

function pickBestContainerForMiner(creep, ctx) {
  if (ctx.allSourceContainers.length === 0) return null;
  if (creep.memory.cid) {
    for (let i = 0; i < ctx.allSourceContainers.length; i++) {
      if (ctx.allSourceContainers[i].id === creep.memory.cid) return ctx.allSourceContainers[i];
    }
    delete creep.memory.cid;
  }
  const c = creep.pos.findClosestByRange(ctx.allSourceContainers);
  if (c) creep.memory.cid = c.id;
  return c;
}

function runHarvester(creep, ctx) {
  // Static container miner for high-WORK harvesters once a source container exists
  if (ctx.allSourceContainers.length > 0 && countWorkParts(creep) >= 4) {
    const cont = pickBestContainerForMiner(creep, ctx);
    if (cont) {
      if (creep.pos.x !== cont.pos.x || creep.pos.y !== cont.pos.y) {
        creep.moveTo(cont.pos, {range: 0, reusePath: 8});
        return;
      }
      const src = cont.pos.findInRange(ctx.sources, 1)[0];
      if (src) {
        if (cont.hits < cont.hitsMax * 0.6 && creep.store[RESOURCE_ENERGY] > 0) {
          creep.repair(cont);
        } else {
          creep.harvest(src);
        }
        return;
      }
    }
  }

  if (!creep.memory.w) {
    gatherEnergy(creep, ctx, false, false);
    return;
  }
  if (ctx.unfilled.length > 0) {
    const target = creep.pos.findClosestByRange(ctx.unfilled);
    if (target) {
      if (creep.transfer(target, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
        creep.moveTo(target, {reusePath: 8});
      }
      return;
    }
  }
  if (ctx.depositTargets.length > 0) {
    const dep = creep.pos.findClosestByRange(ctx.depositTargets);
    if (dep) {
      if (creep.transfer(dep, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
        creep.moveTo(dep, {reusePath: 8});
      }
      return;
    }
  }
  upgradeOrDrop(creep, ctx);
}

function runHauler(creep, ctx) {
  if (!creep.memory.w) {
    // 1. Always prefer loose dropped energy and source containers first
    if (ctx.drops.length > 0) {
      const drop = creep.pos.findClosestByRange(ctx.drops);
      if (drop) {
        if (creep.pickup(drop) === ERR_NOT_IN_RANGE) {
          creep.moveTo(drop, {reusePath: 8, ignoreCreeps: false});
        }
        return;
      }
    }
    const filledSourceContainers = ctx.sourceContainers.filter(c => c.store[RESOURCE_ENERGY] >= 30);
    if (filledSourceContainers.length > 0) {
      const sc = creep.pos.findClosestByRange(filledSourceContainers);
      if (sc) {
        if (creep.withdraw(sc, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
          creep.moveTo(sc, {reusePath: 8, ignoreCreeps: false});
        }
        return;
      }
    }
    // 2. If spawn/extensions need energy, pull from storage/upgrade container
    if (ctx.unfilled.length > 0 && ctx.withdrawTargets.length > 0) {
      const st = creep.pos.findClosestByRange(ctx.withdrawTargets);
      if (st) {
        if (creep.withdraw(st, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
          creep.moveTo(st, {reusePath: 8, ignoreCreeps: false});
        }
        return;
      }
    }
    if (creep.store[RESOURCE_ENERGY] > 0) {
      creep.memory.w = true;
    } else if (ctx.sources.length > 0) {
      const src = creep.pos.findClosestByRange(ctx.sources);
      if (src && creep.pos.getRangeTo(src) > 3) {
        creep.moveTo(src, {reusePath: 8, range: 3});
      }
      return;
    }
  }

  if (ctx.unfilled.length > 0) {
    const target = creep.pos.findClosestByRange(ctx.unfilled);
    if (target) {
      if (creep.transfer(target, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
        creep.moveTo(target, {reusePath: 8});
      }
      return;
    }
  }
  if (ctx.depositTargets.length > 0) {
    const dep = creep.pos.findClosestByRange(ctx.depositTargets);
    if (dep) {
      if (creep.transfer(dep, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
        creep.moveTo(dep, {reusePath: 8});
      }
      return;
    }
  }
  if (ctx.ctrl) {
    if (creep.pos.getRangeTo(ctx.ctrl) > 3) {
      creep.moveTo(ctx.ctrl, {reusePath: 8, range: 3});
    } else {
      creep.drop(RESOURCE_ENERGY);
    }
  }
}

function runUpgrader(creep, ctx) {
  if (!creep.memory.w) {
    gatherEnergy(creep, ctx, true, true);
    return;
  }
  upgradeOrDrop(creep, ctx);
}

function pickBuildSite(creep, sites) {
  const priority = [];
  for (let i = 0; i < sites.length; i++) {
    const s = sites[i];
    if (s.structureType !== STRUCTURE_ROAD) priority.push(s);
  }
  const pool = priority.length > 0 ? priority : sites;
  return creep.pos.findClosestByRange(pool);
}

function runBuilder(creep, ctx) {
  if (!creep.memory.w) {
    gatherEnergy(creep, ctx, true, true);
    return;
  }
  if (ctx.sites.length > 0) {
    const site = pickBuildSite(creep, ctx.sites);
    if (site) {
      if (creep.build(site) === ERR_NOT_IN_RANGE) {
        creep.moveTo(site, {reusePath: 8, range: 3});
      }
      return;
    }
  }
  // Auto-repair damaged containers first, then roads (< 50% hits)
  if (ctx.repairContainers.length > 0) {
    const target = creep.pos.findClosestByRange(ctx.repairContainers);
    if (target) {
      if (creep.repair(target) === ERR_NOT_IN_RANGE) {
        creep.moveTo(target, {reusePath: 8, range: 3});
      }
      return;
    }
  }
  if (ctx.repairRoads.length > 0) {
    const target = creep.pos.findClosestByRange(ctx.repairRoads);
    if (target) {
      if (creep.repair(target) === ERR_NOT_IN_RANGE) {
        creep.moveTo(target, {reusePath: 8, range: 3});
      }
      return;
    }
  }
  upgradeOrDrop(creep, ctx);
}

function runWorkers(ctx) {
  for (const creep of ctx.creeps) {
    if (creep.spawning) continue;
    const role = creep.memory.role;
    if (role !== 'harvester' && role !== 'hauler' && role !== 'upgrader' && role !== 'builder') continue;

    // Ensure home workers stay out of remote rooms if displaced near exits
    if (creep.room.name !== ctx.homeRoomName) {
      const intent = resolveCrossRoomIntent(creep.pos, ctx.homeRoomName, ctx.spawn ? {x: ctx.spawn.pos.x, y: ctx.spawn.pos.y} : null, 4);
      moveByCrossRoomIntent(creep, intent);
      continue;
    }

    const energy = creep.store[RESOURCE_ENERGY] || 0;
    const free = creep.store.getFreeCapacity();
    if (creep.memory.w && energy === 0) creep.memory.w = false;
    else if (!creep.memory.w && free === 0) creep.memory.w = true;

    if (role === 'harvester') runHarvester(creep, ctx);
    else if (role === 'hauler') runHauler(creep, ctx);
    else if (role === 'upgrader') runUpgrader(creep, ctx);
    else if (role === 'builder') runBuilder(creep, ctx);
  }
}

module.exports = {runWorkers};
