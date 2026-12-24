/**
 * 主房底层执行器 v3-step3：坐矿 pinned、窄矿口单向让位/退役回收、手脚双槽并发、
 * 顺手拾取与预补给、满/空零停顿转身。所有移动经 requestMoveTo 统一登记。
 */
function pickSourceIndex(creep, ctx) {
  const sources = ctx.sources || [];
  if (sources.length === 0) return 0;
  if (Number.isInteger(creep.memory.si) && creep.memory.si >= 0 && creep.memory.si < sources.length) return creep.memory.si;
  const load = new Array(sources.length).fill(0);
  for (const o of ctx.creeps || []) {
    if (o.memory.role === 'harvester' && Number.isInteger(o.memory.si) && o.memory.si >= 0 && o.memory.si < sources.length) load[o.memory.si]++;
  }
  let best = 0, bestScore = Infinity;
  for (let i = 0; i < sources.length; i++) {
    const score = load[i] * 100 + posRange(creep.pos, sources[i].pos || sources[i]);
    if (score < bestScore) { bestScore = score; best = i; }
  }
  creep.memory.si = best;
  return best;
}

function sourceOpenSlots(src, ctx) {
  const minersNear = ctx.creeps.filter(c => !c.spawning && c.memory.role === 'harvester' && posRange(c.pos, src.pos) <= 1).length;
  const room = src.room || (ctx.homeRoom && ctx.homeRoom.getTerrain ? ctx.homeRoom : null);
  if (room && room.getTerrain) {
    const terrain = room.getTerrain();
    const wall = typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1;
    let walkable = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0) continue;
      const nx = src.pos.x + dx, ny = src.pos.y + dy;
      if (nx >= 0 && ny >= 0 && nx < 50 && ny < 50 && terrain.get(nx, ny) !== wall) walkable++;
    }
    return {openSlots: Math.max(0, walkable - minersNear), minersNear};
  }
  return {openSlots: Math.max(0, 3 - minersNear), minersNear};
}

function runHarvester(creep, ctx) {
  const sources = ctx.sources || [];
  const tc = ctx._tc;
  if (wrHandleRetired(creep, ctx, tc)) return;
  if (sources.length === 0) return;
  const src = sources[pickSourceIndex(creep, ctx)];
  const myWork = countWorkParts(creep);
  const slotInfo = sourceOpenSlots(src, ctx);
  let strongest = 0, strongestRange = 99;
  for (const o of ctx.creeps) {
    if (o === creep || o.spawning || o.memory.role !== 'harvester') continue;
    if (!o.room || o.room.name !== creep.room.name) continue;
    const w = countWorkParts(o);
    if (w >= myWork + 2) {
      const r = posRange(o.pos, src.pos);
      if (r < strongestRange || (r === strongestRange && w > strongest)) { strongest = w; strongestRange = r; }
    }
  }
  const narrow = slotInfo.openSlots <= 0 && strongestRange <= 2 && strongest - myWork >= 2;
  if (narrow && nextMinerRole('harvester', myWork, strongest, slotInfo.openSlots, strongestRange) !== 'harvester') {
    const cap = ctx.homeEnergyCapacity || (ctx.homeRoom && ctx.homeRoom.energyCapacityAvailable) || 0;
    const policy = ctx.policy || {};
    const noMoveOrCarry = !computeMovePhysics(creep).mobile || wrCapacity(creep) === 0;
    if (noMoveOrCarry || (policy.recycleEnabled && wrBodyCost(creep) < cap * 0.5 && (ctx._upgraderCount || 0) >= 3)) {
      creep.memory.retired = true;
      wrHandleRetired(creep, ctx, tc);
      return;
    }
    creep.memory.role = 'upgrader';
    creep.memory.w = creepEnergy(creep) > 0;
    runUpgrader(creep, ctx);
    return;
  }

  const range = posRange(creep.pos, src.pos);
  if (range <= 1) registerWorkAnchor(creep, src.pos, 1, true, tc);
  const bootstrap = (ctx.haulerCount || 0) === 0 && ctx.unfilled.length > 0;
  if (range > 1) {
    if (bootstrap && creepEnergy(creep) > 0 && (wrFree(creep) === 0 || creep.memory.w)) { deliverToUnfilled(creep, ctx); return; }
    wrDriveByPickup(creep, ctx, tc);
    requestMoveTo(creep, src.pos || src, 1, tc);
    return;
  }

  const e0 = creepEnergy(creep);
  const capacity = wrCapacity(creep);
  trySlotWork(creep, 'harvest', src, tc);
  if (capacity === 0) return;
  const estHarvest = Math.min(capacity, e0 + myWork * 2);
  setEstCarry(creep, Math.max(creepEnergy(creep), estHarvest), tc);
  let est = getEstCarry(creep, tc);
  if (est <= 0) return;
  if (bootstrap && deliverToUnfilled(creep, ctx)) return;
  const adjTarget = ctx.unfilled.find(u => posRange(creep.pos, u.pos) <= 1 && getRemainingNeed(u, tc) > 0);
  if (adjTarget) {
    trySlotTransfer(creep, adjTarget, undefined, tc);
    est = getEstCarry(creep, tc);
  }
  if (est > 0) {
    const adjCont = (ctx.allSourceContainers || []).find(c => c.pos && posRange(creep.pos, c.pos) <= 1 && c.store.getFreeCapacity(RESOURCE_ENERGY) > 0);
    if (adjCont) trySlotTransfer(creep, adjCont, undefined, tc);
  }
}

function deliverHaulerLoad(creep, ctx) {
  const bias = (ctx.policy && ctx.policy.upgradeDeliveryBias) || 0;
  const reserveRatio = (ctx.policy && ctx.policy.spawnReserveRatio !== undefined) ? ctx.policy.spawnReserveRatio : 0.5;
  const needSpawnReserve = ctx.unfilled.length > 0 && ctx.homeEnergyCapacity > 0 && (ctx.homeEnergyAvailable / ctx.homeEnergyCapacity) < reserveRatio;
  if (bias > 0.15 && !needSpawnReserve && !(ctx.unfilled && ctx.unfilled.length > 0)) {
    deliverToUpgradeZone(creep, ctx);
    return;
  }
  wrDeliverCarry(creep, ctx);
}

function runHauler(creep, ctx) {
  const tc = ctx._tc;
  if (wrHandleRetired(creep, ctx, tc)) return;
  wrDriveByPickup(creep, ctx, tc);
  const estNow = getEstCarry(creep, tc), cap = wrCapacity(creep);
  if (creep.memory.w && estNow <= 0) {
    creep.memory.w = false;
    delete creep.memory.dropId;
  } else if (!creep.memory.w && ((cap > 0 && estNow >= cap) || (estNow >= 25 && ctx.unfilled.length > 0))) {
    creep.memory.w = true;
  }

  if (creep.memory.w) { deliverHaulerLoad(creep, ctx); return; }
  if (ctx.unfilled.length > 0 && ctx.withdrawTargets && ctx.withdrawTargets.length > 0 && ctx.drops.length === 0) {
    let st = ctx.withdrawTargets[0];
    for (const w of ctx.withdrawTargets) if (posRange(creep.pos, w.pos) < posRange(creep.pos, st.pos)) st = w;
    if (trySlotTake(creep, st, tc) === 0 && cap > 0 && getEstCarry(creep, tc) >= cap) {
      creep.memory.w = true;
      deliverHaulerLoad(creep, ctx);
    } else if (posRange(creep.pos, st.pos) > 1) requestMoveTo(creep, st.pos, 1, tc);
    return;
  }
  if (wrGatherStep(creep, ctx, false, false)) return;
  if (creepEnergy(creep) > 0 || getEstCarry(creep, tc) > 0) {
    creep.memory.w = true;
    deliverHaulerLoad(creep, ctx);
  }
}

function upgradeOrDrop(creep, ctx) {
  const tc = ctx._tc;
  if (ctx.ctrl) {
    const cp = ctx.ctrl.pos || ctx.ctrl;
    if (posRange(creep.pos, cp) > 3) { requestMoveTo(creep, cp, 3, tc); return; }
    trySlotWork(creep, 'upgrade', ctx.ctrl, tc);
    return;
  }
  if (creepEnergy(creep) > 0) creep.drop(RESOURCE_ENERGY);
}

function runUpgrader(creep, ctx) {
  const tc = ctx._tc;
  if (wrHandleRetired(creep, ctx, tc)) return;
  if (ctx.ctrl) registerWorkAnchor(creep, ctx.ctrl.pos || ctx.ctrl, 3, false, tc);
  const energy = creepEnergy(creep);
  if (energy === 0) creep.memory.w = false;
  else if (wrFree(creep) === 0) creep.memory.w = true;

  if ((ctx.haulerCount || 0) === 0 && ctx.unfilled.length > 0) {
    if (energy > 0) deliverToUnfilled(creep, ctx);
    else wrGatherStep(creep, ctx, true);
    return;
  }

  if (creep.memory.w) {
    if (energy > 0) {
      if (!ctx.ctrl) { if (energy > 0) creep.drop(RESOURCE_ENERGY); return; }
      const cp = ctx.ctrl.pos || ctx.ctrl;
      if (posRange(creep.pos, cp) > 3) requestMoveTo(creep, cp, 3, tc);
      else {
        trySlotWork(creep, 'upgrade', ctx.ctrl, tc);
        if (energy <= countWorkParts(creep) * 2) wrPreSupply(creep, ctx, tc);
      }
    } else creep.memory.w = false;
    return;
  }
  const ucont = ctx.upgradeContainer;
  if (ucont && ucont.store[RESOURCE_ENERGY] >= 20 && posRange(creep.pos, ucont.pos) <= 1) {
    trySlotTake(creep, ucont, tc);
    const est = getEstCarry(creep, tc);
    if (est >= wrCapacity(creep) && ctx.ctrl) {
      creep.memory.w = true;
      requestMoveTo(creep, ctx.ctrl.pos || ctx.ctrl, 3, tc, {usedStore: est});
      return;
    }
  }
  wrGatherStep(creep, ctx, true);
  if (wrFree(creep) === 0) creep.memory.w = true;
}

function runBuilder(creep, ctx) {
  const tc = ctx._tc;
  if (wrHandleRetired(creep, ctx, tc)) return;
  const energy = creepEnergy(creep);
  if (energy === 0) creep.memory.w = false;
  else if (wrFree(creep) === 0) creep.memory.w = true;

  if ((ctx.haulerCount || 0) === 0 && ctx.unfilled.length > 0 && energy > 0) { deliverToUnfilled(creep, ctx); return; }
  if (creep.memory.w) {
    const workParts = countWorkParts(creep);
    let done = false;
    if (ctx.sites.length > 0) {
      const priority = ctx.sites.filter(s => s.structureType !== STRUCTURE_ROAD);
      const pool = priority.length > 0 ? priority : ctx.sites;
      let site = pool[0];
      for (const s of pool) if (posRange(creep.pos, s.pos) < posRange(creep.pos, site.pos)) site = s;
      if (site) {
        if (posRange(creep.pos, site.pos) <= 3) {
          registerWorkAnchor(creep, site.pos, 3, false, tc);
          trySlotWork(creep, 'build', site, tc);
          if (energy <= workParts * 2) wrPreSupply(creep, ctx, tc);
        } else requestMoveTo(creep, site.pos, 3, tc);
        done = true;
      }
    }
    if (!done) {
      const repairs = (ctx.repairContainers && ctx.repairContainers.length ? ctx.repairContainers : ctx.repairRoads) || [];
      if (repairs.length > 0 && energy > 0) {
        let target = repairs[0];
        for (const r of repairs) if (posRange(creep.pos, r.pos) < posRange(creep.pos, target.pos)) target = r;
        if (posRange(creep.pos, target.pos) <= 3) {
          registerWorkAnchor(creep, target.pos, 3, false, tc);
          trySlotWork(creep, 'repair', target, tc);
          if (energy <= workParts * 2) wrPreSupply(creep, ctx, tc);
        } else requestMoveTo(creep, target.pos, 3, tc);
        done = true;
      }
    }
    if (!done && energy > 0) upgradeOrDrop(creep, ctx);
    return;
  }
  wrDriveByPickup(creep, ctx, tc);
  wrGatherStep(creep, ctx, false);
  if (wrFree(creep) === 0) creep.memory.w = true;
}

function runWorkers(ctx) {
  const ownedTc = !ctx.trafficCtx;
  const tc = ctx.trafficCtx || createTrafficContext(ctx.creeps);
  ctx._tc = tc;
  ctx.haulerCount = ctx.creeps.filter(c => !c.spawning && c.memory.role === 'hauler').length;
  ctx._upgraderCount = ctx.creeps.filter(c => !c.spawning && c.memory.role === 'upgrader').length;
  const pullHandled = typeof runPullCoordination === 'function' ? runPullCoordination(ctx, tc) : null;
  for (const creep of ctx.creeps) {
    if (creep.spawning) continue;
    const role = creep.memory.role;
    if (role !== 'harvester' && role !== 'hauler' && role !== 'upgrader' && role !== 'builder') continue;
    if (pullHandled && pullHandled.tugs && pullHandled.tugs.has(ptCreepKey(creep))) continue;
    registerWorkAnchor(creep, null, 50, false, tc);
    const cRoomName = (creep.room && creep.room.name) || (creep.pos && creep.pos.roomName);
    if (cRoomName !== ctx.homeRoomName) {
      const intent = resolveCrossRoomIntent(creep.pos, ctx.homeRoomName, ctx.spawn ? {x: ctx.spawn.pos.x, y: ctx.spawn.pos.y} : null, 4);
      moveByCrossRoomIntent(creep, intent, tc);
      continue;
    }
    if (role === 'harvester') runHarvester(creep, ctx);
    else if (role === 'hauler') runHauler(creep, ctx);
    else if (role === 'upgrader') runUpgrader(creep, ctx);
    else runBuilder(creep, ctx);
  }
  if (ownedTc) flushTraffic(tc);
}

module.exports = {runWorkers};
