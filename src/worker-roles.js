/**
 * 底层打工人执行器（固定 4 兵种，纯体力活，零孵化规则 / 零兵种数量上限）
 */
function gatherEnergy(creep, ctx, preferDrops) {
  if (preferDrops) {
    if (ctx.drops.length > 0) {
      const drop = creep.pos.findClosestByRange(ctx.drops);
      if (drop) {
        if (creep.pickup(drop) === ERR_NOT_IN_RANGE) {
          creep.moveTo(drop, {reusePath: 8, ignoreCreeps: false});
        }
        return true;
      }
    }
    if (ctx.containers.length > 0) {
      const cont = creep.pos.findClosestByRange(ctx.containers);
      if (cont) {
        if (creep.withdraw(cont, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
          creep.moveTo(cont, {reusePath: 8, ignoreCreeps: false});
        }
        return true;
      }
    }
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

function runHarvester(creep, ctx) {
  if (!creep.memory.w) {
    gatherEnergy(creep, ctx, false);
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
  upgradeOrDrop(creep, ctx);
}

function runHauler(creep, ctx) {
  if (!creep.memory.w) {
    if (ctx.drops.length > 0) {
      const drop = creep.pos.findClosestByRange(ctx.drops);
      if (drop) {
        if (creep.pickup(drop) === ERR_NOT_IN_RANGE) {
          creep.moveTo(drop, {reusePath: 8});
        }
        return;
      }
    }
    if (ctx.containers.length > 0) {
      const cont = creep.pos.findClosestByRange(ctx.containers);
      if (cont) {
        if (creep.withdraw(cont, RESOURCE_ENERGY) === ERR_NOT_IN_RANGE) {
          creep.moveTo(cont, {reusePath: 8});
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
    gatherEnergy(creep, ctx, true);
    return;
  }
  upgradeOrDrop(creep, ctx);
}

function runBuilder(creep, ctx) {
  if (!creep.memory.w) {
    gatherEnergy(creep, ctx, true);
    return;
  }
  if (ctx.sites.length > 0) {
    const site = creep.pos.findClosestByRange(ctx.sites);
    if (site) {
      if (creep.build(site) === ERR_NOT_IN_RANGE) {
        creep.moveTo(site, {reusePath: 8, range: 3});
      }
      return;
    }
  }
  upgradeOrDrop(creep, ctx);
}

function runWorkers(ctx) {
  for (const creep of ctx.creeps) {
    if (creep.spawning) continue;
    const energy = creep.store[RESOURCE_ENERGY] || 0;
    const free = creep.store.getFreeCapacity();
    if (creep.memory.w && energy === 0) creep.memory.w = false;
    else if (!creep.memory.w && free === 0) creep.memory.w = true;

    const role = creep.memory.role;
    if (role === 'harvester') runHarvester(creep, ctx);
    else if (role === 'hauler') runHauler(creep, ctx);
    else if (role === 'upgrader') runUpgrader(creep, ctx);
    else if (role === 'builder') runBuilder(creep, ctx);
  }
}

module.exports = {runWorkers};
