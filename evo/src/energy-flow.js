/**
 * v3-step3 共享能量流原语（纯执行层小盒）：墓碑/废墟/掉能池、手脚双槽拾取与转移、
 * 顺手充能扣减 remainingNeedMap、满/空零停顿转身目标与预补给。无孵化策略。
 */
function countWorkParts(creep) {
  let n = 0;
  const w = typeof WORK !== 'undefined' ? WORK : 'work';
  for (let i = 0; i < creep.body.length; i++) {
    const t = creep.body[i].type || creep.body[i];
    if (t === w) n++;
  }
  return n;
}

function creepEnergy(creep) { return creep.store[RESOURCE_ENERGY] || 0; }
function posRange(a, b) {
  const pa = a.pos || a, pb = b.pos || b;
  return Math.max(Math.abs(pa.x - pb.x), Math.abs(pa.y - pb.y));
}
function wrCapacity(creep) { return creep.store.getCapacity ? (creep.store.getCapacity() || 0) : 0; }
function wrFree(creep) {
  return creep.store.getFreeCapacity ? Math.max(0, creep.store.getFreeCapacity() || 0) : Math.max(0, wrCapacity(creep) - creepEnergy(creep));
}
function wrBodyCost(creep) {
  const costs = {work: 100, carry: 50, move: 50, claim: 600};
  let s = 0;
  for (const p of creep.body || []) s += costs[p.type || p] || 0;
  return s;
}

function wrPickupsForRoom(room, ctx) {
  const isHome = !ctx.homeRoomName || (room && room.name === ctx.homeRoomName);
  let tomb = isHome ? ctx.tombstones : null, ruin = isHome ? ctx.ruins : null;
  if (!tomb && room && typeof room.find === 'function' && typeof FIND_TOMBSTONES !== 'undefined') tomb = room.find(FIND_TOMBSTONES) || [];
  if (!ruin && room && typeof room.find === 'function' && typeof FIND_RUINS !== 'undefined') ruin = room.find(FIND_RUINS) || [];
  const caches = [];
  for (const o of (tomb || []).concat(ruin || [])) if (o && o.store && (o.store[RESOURCE_ENERGY] || 0) > 0) caches.push(o);
  let drops = isHome && ctx.drops ? ctx.drops : [];
  if (!isHome && room && typeof room.find === 'function' && typeof FIND_DROPPED_RESOURCES !== 'undefined') {
    drops = (room.find(FIND_DROPPED_RESOURCES) || []).filter(d => d.resourceType === RESOURCE_ENERGY && d.amount > 0);
  }
  return {caches, drops};
}

function wrDriveByPickup(creep, ctx, tc) {
  if (wrFree(creep) <= 0) return false;
  const {caches, drops} = wrPickupsForRoom(creep.room, ctx);
  let best = null, bestScore = -Infinity;
  for (const o of caches) {
    if (posRange(creep.pos, o.pos) > 1) continue;
    const sc = 1000 + (o.store[RESOURCE_ENERGY] || 0);
    if (sc > bestScore) { bestScore = sc; best = o; }
  }
  for (const d of drops) {
    if (!d || posRange(creep.pos, d.pos) > 1 || !(d.amount > 0)) continue;
    const ctrlObj = (creep.room && creep.room.controller) || (creep.room && creep.room.name === ctx.homeRoomName ? ctx.ctrl : null);
    const cp = ctrlObj && (ctrlObj.pos || ctrlObj);
    if (cp && posRange(d.pos, cp) <= 3 && creep.memory.role !== 'upgrader') continue;
    if (d.amount > bestScore) { bestScore = d.amount; best = d; }
  }
  return best ? trySlotTake(creep, best, tc) === 0 : false;
}

function wrPreSupply(creep, ctx, tc) {
  if (wrFree(creep) <= 0) return false;
  const {caches, drops} = wrPickupsForRoom(creep.room, ctx);
  const list = [];
  for (const o of caches) if (posRange(creep.pos, o.pos) <= 1) list.push(o);
  for (const s of (ctx.allSourceContainers || []).concat(ctx.depositTargets || [])) {
    if (s && s.store && (s.store[RESOURCE_ENERGY] || 0) > 0 && posRange(creep.pos, s.pos) <= 1 && !list.includes(s)) list.push(s);
  }
  for (const d of drops) if (d && d.amount > 0 && posRange(creep.pos, d.pos) <= 1) list.push(d);
  list.sort((a, b) => posRange(creep.pos, a.pos) - posRange(creep.pos, b.pos));
  return list.length > 0 && trySlotTake(creep, list[0], tc) === 0;
}

function wrHandleRetired(creep, ctx, tc) {
  if (!creep.memory.retired) return false;
  const now = typeof Game !== 'undefined' ? Game.time : 0;
  const maxT = ctx.maxTicks || (typeof __CFG !== 'undefined' ? __CFG.maxTicks : 10000);
  const spPos = ctx.spawn && ctx.spawn.pos;
  if (ctx.ctrl && posRange(creep.pos, ctx.ctrl.pos || ctx.ctrl) <= 3 && creepEnergy(creep) > 0) creep.drop(RESOURCE_ENERGY);
  if (spPos && posRange(creep.pos, spPos) <= 1) {
    tryRecycleCreep(ctx.spawn, creep, tc, maxT, now, ctx.policy || {});
    return true;
  }
  if (creep.room && ctx.homeRoomName && creep.room.name !== ctx.homeRoomName) {
    moveByCrossRoomIntent(creep, resolveCrossRoomIntent(creep.pos, ctx.homeRoomName, spPos ? {x: spPos.x, y: spPos.y} : null, 1), tc);
  } else if (spPos) requestMoveTo(creep, spPos, 1, tc);
  return true;
}

function pickDropForHauler(creep, ctx, pool = ctx.drops, includeUpgradeZone = false) {
  const raw = pool || [];
  if (raw.length === 0) return null;
  const ctrlP = ctx.ctrl && (ctx.ctrl.pos || ctx.ctrl);
  const outside = raw.filter(d => includeUpgradeZone || !(ctrlP && posRange(d.pos, ctrlP) <= 3));
  const drops = outside.length > 0 ? outside : ((ctx.unfilled && ctx.unfilled.length > 0) ? raw : []);
  if (drops.length === 0) return null;
  const claims = new Map();
  for (const o of ctx.creeps || []) {
    if (o !== creep && o.memory.role === 'hauler' && o.memory.dropId) claims.set(o.memory.dropId, (claims.get(o.memory.dropId) || 0) + 1);
  }
  let best = null, bestScore = -Infinity;
  for (const d of drops) {
    const claimed = claims.get(d.id) || 0;
    const effective = Math.max(0, (d.amount || 0) - claimed * 50);
    if (effective < 10 && drops.length > 1) continue;
    const score = (effective + 15) / (posRange(creep.pos, d.pos) + 6) - claimed * 4;
    if (score > bestScore) { bestScore = score; best = d; }
  }
  if (best) creep.memory.dropId = best.id;
  return best;
}

function deliverToUnfilled(creep, ctx) {
  const unfilled = ctx.unfilled || [];
  if (!unfilled.length) return false;
  const tc = ctx._tc;
  const needy = tc ? unfilled.filter(u => getRemainingNeed(u, tc) > 0) : unfilled;
  const pool = needy.length ? needy : unfilled;
  let best = pool[0], bestD = posRange(creep.pos, best.pos || best);
  for (const u of pool) { const d = posRange(creep.pos, u.pos || u); if (d < bestD) { bestD = d; best = u; } }
  if (bestD <= 1) { trySlotTransfer(creep, best, undefined, tc); return true; }
  if (tc) requestMoveTo(creep, best.pos || best, 1, tc);
  return true;
}

function deliverToUpgradeZone(creep, ctx) {
  const tc = ctx._tc;
  for (const u of (ctx.creeps || [])) {
    if (!u.spawning && u.memory.role === 'upgrader' && wrFree(u) > 0 && posRange(creep.pos, u.pos) <= 1) {
      trySlotTransfer(creep, u, undefined, tc);
      return true;
    }
  }
  const ucont = ctx.upgradeContainer;
  if (ucont && ucont.store.getFreeCapacity(RESOURCE_ENERGY) > 0 && posRange(creep.pos, ucont.pos) <= 1) {
    trySlotTransfer(creep, ucont, undefined, tc);
    return true;
  }
  if (ctx.ctrl) {
    const cp = ctx.ctrl.pos || ctx.ctrl;
    const immobileUpgrader = (ctx.creeps || []).find(u => !u.spawning && u.memory.role === 'upgrader' && wrFree(u) > 0 && posRange(u.pos, cp) <= 3 && !computeMovePhysics(u).mobile);
    if (immobileUpgrader && posRange(creep.pos, immobileUpgrader.pos) > 1) {
      if (tc) requestMoveTo(creep, immobileUpgrader.pos, 1, tc);
      return true;
    }
    if (posRange(creep.pos, cp) > 3) { if (tc) requestMoveTo(creep, cp, 3, tc); }
    else if (wrCapacity(creep) > 0 && creepEnergy(creep) > 0) creep.drop(RESOURCE_ENERGY);
    return true;
  }
  return false;
}

function wrDeliveryTarget(creep, ctx, tc) {
  const needy = (ctx.unfilled || []).filter(u => getRemainingNeed(u, tc) > 0);
  if (needy.length) return needy.slice().sort((a, b) => posRange(creep.pos, a.pos) - posRange(creep.pos, b.pos))[0];
  if (ctx.depositTargets && ctx.depositTargets.length) return ctx.depositTargets.slice().sort((a, b) => posRange(creep.pos, a.pos) - posRange(creep.pos, b.pos))[0];
  return ctx.ctrl || (ctx.spawn && ctx.spawn.pos) || null;
}

function wrDeliverCarry(creep, ctx) {
  const tc = ctx._tc;
  let est = getEstCarry(creep, tc);
  const adj = (ctx.unfilled || []).filter(u => getRemainingNeed(u, tc) > 0 && posRange(creep.pos, u.pos || u) <= 1)
    .sort((a, b) => getRemainingNeed(a, tc) - getRemainingNeed(b, tc))[0];
  if (adj && est > 0) {
    const need = getRemainingNeed(adj, tc), planned = Math.min(est, need);
    const res = trySlotTransfer(creep, adj, planned, tc);
    if (res === 0 && creep.memory.role === 'remoteHauler' && ctx.mem) ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + planned;
    est = getEstCarry(creep, tc);
  }
  if (est <= 0) {
    creep.memory.w = false;
    delete creep.memory.dropId;
    const g = wrFindGatherTarget(creep, ctx, true, false);
    const fb = g ? (g.obj.pos || g.obj) : ((ctx.sourceContainers && ctx.sourceContainers[0] && ctx.sourceContainers[0].pos) || (ctx.sources && ctx.sources[0] && (ctx.sources[0].pos || ctx.sources[0])));
    if (fb) requestMoveTo(creep, fb, 1, tc, {usedStore: 0});
    return;
  }
  const unfilledLeft = (ctx.unfilled || []).some(u => getRemainingNeed(u, tc) > 0);
  if (unfilledLeft) {
    const nextU = wrDeliveryTarget(creep, ctx, tc);
    if (nextU) { requestMoveTo(creep, nextU.pos || nextU, 1, tc, {usedStore: est}); return; }
  }
  const bias = (ctx.policy && ctx.policy.upgradeDeliveryBias) || 0;
  if (bias <= 0.15 && ctx.depositTargets && ctx.depositTargets.length) {
    let dep = ctx.depositTargets[0];
    for (const d of ctx.depositTargets) if (posRange(creep.pos, d.pos) < posRange(creep.pos, dep.pos)) dep = d;
    if (posRange(creep.pos, dep.pos) <= 1) trySlotTransfer(creep, dep, undefined, tc);
    else requestMoveTo(creep, dep.pos, 1, tc, {usedStore: est});
    return;
  }
  deliverToUpgradeZone(creep, ctx);
}

function wrFindGatherTarget(creep, ctx, allowContainers = true, preferUpgradeDrops = false) {
  if (preferUpgradeDrops && ctx.ctrl) {
    const cp = ctx.ctrl.pos || ctx.ctrl;
    const near = (ctx.drops || []).filter(d => posRange(d.pos, cp) <= 3);
    if (near.length > 0) {
      const drop = pickDropForHauler(creep, ctx, near, true);
      if (drop) return {obj: drop, action: 'pickup'};
    }
  }
  const drop = pickDropForHauler(creep, ctx);
  if (drop) return {obj: drop, action: 'pickup'};
  const {caches} = wrPickupsForRoom(creep.room, ctx);
  if (caches.length) {
    let best = null, bestScore = -Infinity;
    for (const c of caches) {
      const sc = ((c.store[RESOURCE_ENERGY] || 0) + 20) / (posRange(creep.pos, c.pos) + 5) + 2;
      if (sc > bestScore) { bestScore = sc; best = c; }
    }
    if (best) return {obj: best, action: 'withdraw'};
  }
  if (allowContainers && ctx.sourceContainers && ctx.sourceContainers.length > 0) {
    const filled = ctx.sourceContainers.filter(c => c.store[RESOURCE_ENERGY] >= 30);
    if (filled.length) {
      let best = filled[0];
      for (const f of filled) if (posRange(creep.pos, f.pos) < posRange(creep.pos, best.pos)) best = f;
      return {obj: best, action: 'withdraw'};
    }
  }
  if (ctx.withdrawTargets && ctx.withdrawTargets.length > 0) {
    let best = ctx.withdrawTargets[0];
    for (const w of ctx.withdrawTargets) if (posRange(creep.pos, w.pos) < posRange(creep.pos, best.pos)) best = w;
    return {obj: best, action: 'withdraw'};
  }
  if (countWorkParts(creep) <= 0) {
    const anyCont = (ctx.sourceContainers || []).filter(c => c.store[RESOURCE_ENERGY] > 0);
    return anyCont.length ? {obj: anyCont[0], action: 'withdraw'} : null;
  }
  const pool = ctx.activeSources && ctx.activeSources.length > 0 ? ctx.activeSources : ctx.sources;
  if (!pool || pool.length === 0) return null;
  const si = Number.isInteger(creep.memory.si) ? Math.abs(creep.memory.si) % pool.length : 0;
  return {obj: pool[si] || pool[0], action: 'harvest'};
}

function wrGatherStep(creep, ctx, preferUpgradeDrops = false, allowHarvest = true) {
  const tc = ctx._tc;
  const target = wrFindGatherTarget(creep, ctx, true, preferUpgradeDrops);
  if (!target || (target.action === 'harvest' && !allowHarvest)) return false;
  const tp = target.obj.pos || target.obj;
  if (target.action === 'harvest') {
    trySlotWork(creep, 'harvest', target.obj, tc);
    if (posRange(creep.pos, tp) > 1) requestMoveTo(creep, tp, 1, tc);
    return true;
  }
  const res = trySlotTake(creep, target.obj, tc);
  if (res === 0) {
    const estAfter = getEstCarry(creep, tc), cap = wrCapacity(creep);
    if (posRange(creep.pos, tp) > 1) requestMoveTo(creep, tp, 1, tc, {usedStore: estAfter});
    if ((cap > 0 && estAfter >= cap) || (creep.memory.role === 'hauler' && estAfter >= 25 && ctx.unfilled.length > 0) || wrFree(creep) === 0) {
      creep.memory.w = true;
      const dest = wrDeliveryTarget(creep, ctx, tc);
      if (dest) requestMoveTo(creep, dest.pos || dest, creep.memory.role === 'upgrader' && ctx.ctrl ? 3 : 1, tc, {usedStore: estAfter});
    }
    return true;
  }
  requestMoveTo(creep, tp, 1, tc);
  return true;
}

export {
  countWorkParts,
  creepEnergy,
  deliverToUnfilled,
  deliverToUpgradeZone,
  pickDropForHauler,
  posRange,
  wrBodyCost,
  wrCapacity,
  wrDeliverCarry,
  wrDriveByPickup,
  wrFindGatherTarget,
  wrFree,
  wrGatherStep,
  wrHandleRetired,
  wrPreSupply,
};
