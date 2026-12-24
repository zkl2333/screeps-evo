/**
 * v3-step4 顺路拖拽状态机与配对模块：搬运工客串车头牵引 0-MOVE 车厢与极慢单位，
 * 支持靠近(A)、牵引行进(B)与精准落位/窄矿口原子互换(C)。零 import、按 tick 无跨局脏状态。
 */
const PT_DIRS = [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]];

function ptCreepKey(c) { return (c && (c.id || c.name)) || ''; }

function ptFindByKey(key, ctx) {
  if (!key) return null;
  const list = ctx.creeps || [];
  for (let i = 0; i < list.length; i++) {
    const c = list[i];
    if (c && (c.id === key || c.name === key)) return c;
  }
  return null;
}

function ptCountPart(creep, partType) {
  let n = 0;
  for (const p of (creep && creep.body) || []) if (((p && p.type) || p) === partType) n++;
  return n;
}

function ptPullTierKey(tug, passenger) {
  const moveT = typeof MOVE !== 'undefined' ? MOVE : 'move';
  const carryT = typeof CARRY !== 'undefined' ? CARRY : 'carry';
  const eT = typeof RESOURCE_ENERGY !== 'undefined' ? RESOURCE_ENERGY : 'energy';
  const movePower = 2 * ptCountPart(tug, moveT);
  if (movePower <= 0) return '255,255,255';
  let weight = 0;
  for (const c of [tug, passenger]) {
    for (const p of (c && c.body) || []) {
      const t = (p && p.type) || p;
      if (t !== moveT && t !== carryT) weight++;
    }
    const used = c && c.store ? (typeof c.store.getUsedCapacity === 'function' ? c.store.getUsedCapacity() : (c.store[eT] || 0)) : 0;
    weight += Math.ceil(Math.max(0, used || 0) / 50);
  }
  const rt = weight <= 0 ? 1 : Math.max(1, Math.ceil(weight / movePower));
  const pt = weight <= 0 ? 1 : Math.max(1, Math.ceil(2 * weight / movePower));
  const st = weight <= 0 ? 1 : Math.max(1, Math.ceil(10 * weight / movePower));
  return `${rt},${pt},${st}`;
}

function ptPickSourceIdx(creep, ctx) {
  const sources = ctx.sources || [];
  if (!sources.length) return -1;
  if (typeof pickSourceIndex === 'function') return pickSourceIndex(creep, ctx);
  if (Number.isInteger(creep.memory.si) && creep.memory.si >= 0 && creep.memory.si < sources.length) return creep.memory.si;
  return 0;
}

function ptSourceSet(ctx) {
  const set = new Set();
  for (const s of ctx.sources || []) {
    const p = s.pos || s;
    if (p && typeof p.x === 'number') set.add(p.x + ',' + p.y);
  }
  return set;
}

function ptWalkable(x, y, nav, srcSet) {
  if (x < 1 || y < 1 || x > 48 || y > 48) return false;
  const cell = x + ',' + y;
  if (srcSet.has(cell) || nav.impassable.has(cell)) return false;
  if (nav.terrain && nav.terrain.get(x, y) === trWallMask()) return false;
  return true;
}

function ptOccupiedSet(ctx, excludeKeys) {
  const set = new Set();
  for (const c of ctx.creeps || []) {
    if (!c || c.spawning || !c.pos) continue;
    const k = ptCreepKey(c);
    if (excludeKeys && excludeKeys.has(k)) continue;
    const rn = (c.room && c.room.name) || c.pos.roomName || ctx.homeRoomName;
    if (rn === ctx.homeRoomName) set.add(c.pos.x + ',' + c.pos.y);
  }
  return set;
}

function ptAtGoal(pos, goal) {
  if (!pos || !goal || !goal.pos) return true;
  if (posRange(pos, goal.pos) > goal.range) return false;
  if (goal.alsoPos && posRange(pos, goal.alsoPos) > goal.alsoRange) return false;
  return true;
}

function ptHasUpgradeContainerSlot(ucont, ctrl, nav, srcSet, occ) {
  if (!ucont || !ucont.pos || !ctrl || !ctrl.pos) return false;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0) continue;
      const nx = ucont.pos.x + dx, ny = ucont.pos.y + dy;
      if (!ptWalkable(nx, ny, nav, srcSet)) continue;
      if (posRange({x: nx, y: ny}, ctrl.pos) > 3) continue;
      if (!occ.has(nx + ',' + ny)) return true;
    }
  }
  return false;
}

function ptPickGoal(creep, ctx, tc) {
  if (!creep || !creep.memory) return null;
  const phys = computeMovePhysics(creep);
  if (creep.memory.retired) {
    if (!phys.mobile && ctx.spawn && ctx.spawn.pos) return {pos: ctx.spawn.pos, range: 1, alsoPos: null, alsoRange: 0};
    return null;
  }
  if (creep.memory.role === 'harvester') {
    const si = ptPickSourceIdx(creep, ctx);
    const src = si >= 0 ? (ctx.sources || [])[si] : null;
    return src && src.pos ? {pos: src.pos, range: 1, alsoPos: null, alsoRange: 0} : null;
  }
  if (creep.memory.role === 'upgrader' && ctx.ctrl && ctx.ctrl.pos) {
    const ucont = ctx.upgradeContainer;
    if (ucont && ucont.pos) {
      if (posRange(creep.pos, ctx.ctrl.pos) <= 3 && posRange(creep.pos, ucont.pos) <= 1) {
        return {pos: ucont.pos, range: 1, alsoPos: ctx.ctrl.pos, alsoRange: 3};
      }
      const nav = trRoomNavData(ctx.homeRoomName, tc);
      const srcSet = ptSourceSet(ctx);
      const occ = ptOccupiedSet(ctx, new Set([ptCreepKey(creep)]));
      if (ptHasUpgradeContainerSlot(ucont, ctx.ctrl, nav, srcSet, occ)) {
        return {pos: ucont.pos, range: 1, alsoPos: ctx.ctrl.pos, alsoRange: 3};
      }
    }
    return {pos: ctx.ctrl.pos, range: 3, alsoPos: null, alsoRange: 0};
  }
  return null;
}

function ptClearBinding(tug, passenger) {
  if (tug && tug.memory) {
    delete tug.memory.pullId;
    delete tug.memory.pullStuck;
    delete tug.memory.pullLastPos;
  }
  if (passenger && passenger.memory) delete passenger.memory.tugId;
}

function ptNeedPriority(creep, goal, ctx) {
  if (!creep || !goal || ptAtGoal(creep.pos, goal)) return 0;
  const phys = computeMovePhysics(creep);
  if (!phys.mobile) {
    const blockingSpawn = ctx.spawn && ctx.spawn.pos && posRange(creep.pos, ctx.spawn.pos) <= 1;
    return blockingSpawn ? 150 : 100;
  }
  if (creep.memory.retired) return 0;
  const dist = Math.max(posRange(creep.pos, goal.pos), goal.alsoPos ? posRange(creep.pos, goal.alsoPos) : 0);
  if (phys.plainTicks >= 4 && dist > goal.range + 2) return 20;
  return 0;
}

function ptCleanupBindings(ctx, tc) {
  for (const c of ctx.creeps || []) {
    if (!c || !c.memory) continue;
    if (c.memory.pullId) {
      const p = ptFindByKey(c.memory.pullId, ctx);
      const cRoom = (c.room && c.room.name) || (c.pos && c.pos.roomName);
      const pRoom = p && ((p.room && p.room.name) || (p.pos && p.pos.roomName));
      const moveT = typeof MOVE !== 'undefined' ? MOVE : 'move';
      const validTug = !c.spawning && !c.memory.retired && c.memory.role === 'hauler' && cRoom === ctx.homeRoomName && ptCountPart(c, moveT) > 0;
      const validPass = p && !p.spawning && pRoom === ctx.homeRoomName && p.memory && p.memory.tugId === ptCreepKey(c) && (p.memory.role === 'harvester' || p.memory.role === 'upgrader' || p.memory.retired);
      const goal = validPass ? ptPickGoal(p, ctx, tc) : null;
      if (!validTug || !validPass || !goal || ptAtGoal(p.pos, goal)) {
        ptClearBinding(c, p && p.memory && p.memory.tugId === ptCreepKey(c) ? p : null);
      }
    }
    if (c.memory.tugId) {
      const t = ptFindByKey(c.memory.tugId, ctx);
      if (!t || t.spawning || !t.memory || t.memory.pullId !== ptCreepKey(c)) delete c.memory.tugId;
    }
  }
}

function ptFindDockStep(tug, passenger, goal, ctx, tc) {
  const roomName = ctx.homeRoomName;
  const nav = trRoomNavData(roomName, tc);
  const srcSet = ptSourceSet(ctx);
  const occ = ptOccupiedSet(ctx, new Set([ptCreepKey(tug)]));
  const spawnPos = ctx.spawn && ctx.spawn.pos;
  let best = null, bestScore = -Infinity;
  for (const [dx, dy] of PT_DIRS) {
    const nx = tug.pos.x + dx, ny = tug.pos.y + dy;
    if (nx === passenger.pos.x && ny === passenger.pos.y) continue;
    if (!ptWalkable(nx, ny, nav, srcSet) || occ.has(nx + ',' + ny)) continue;
    const tile = {x: nx, y: ny, roomName};
    const isGoal = ptAtGoal(tile, goal);
    const onRoad = nav.roadSet.has(nx + ',' + ny);
    const spawnDist = spawnPos ? posRange(tile, spawnPos) : 0;
    const score = (isGoal ? 0 : 100) + (onRoad ? 15 : 0) - spawnDist * 0.5;
    if (score > bestScore) { bestScore = score; best = tile; }
  }
  if (best) return best;
  // 窄矿口/死胡同兜底：无其他相邻空位时与车厢原地原子互换，将车厢精准拽入目标格并释放车头。
  return {x: passenger.pos.x, y: passenger.pos.y, roomName};
}

function ptGoalTileForAlso(tug, goal, ctx, tc) {
  const nav = trRoomNavData(ctx.homeRoomName, tc);
  const srcSet = ptSourceSet(ctx);
  const occ = ptOccupiedSet(ctx, new Set([ptCreepKey(tug)]));
  let best = null, bestD = Infinity;
  for (let dy = -goal.range; dy <= goal.range; dy++) {
    for (let dx = -goal.range; dx <= goal.range; dx++) {
      const nx = goal.pos.x + dx, ny = goal.pos.y + dy;
      if (!ptWalkable(nx, ny, nav, srcSet) || occ.has(nx + ',' + ny)) continue;
      if (goal.alsoPos && posRange({x: nx, y: ny}, goal.alsoPos) > goal.alsoRange) continue;
      const d = posRange(tug.pos, {x: nx, y: ny});
      if (d < bestD) { bestD = d; best = {x: nx, y: ny, roomName: ctx.homeRoomName}; }
    }
  }
  return best || goal.pos;
}

function ptFindTransitStep(tug, passenger, goal, ctx, tc) {
  const roomName = ctx.homeRoomName;
  const tierKey = ptPullTierKey(tug, passenger);
  const targetPos = goal.alsoPos ? ptGoalTileForAlso(tug, goal, ctx, tc) : goal.pos;
  const range = goal.alsoPos ? 0 : goal.range;
  const stuck = (tug.memory && tug.memory.pullStuck) || 0;
  const nav = trRoomNavData(roomName, tc);
  const srcSet = ptSourceSet(ctx);
  const occ = ptOccupiedSet(ctx, new Set([ptCreepKey(tug)]));
  const step = trNextStep(tug, targetPos, range, tierKey, stuck >= 2);
  if (step && (step.x !== passenger.pos.x || step.y !== passenger.pos.y) && posRange(tug.pos, step) === 1 && (stuck < 2 || !occ.has(step.x + ',' + step.y))) return step;
  let best = null, bestScore = -Infinity;
  const curD = posRange(tug.pos, targetPos);
  const maxStepDelta = stuck >= 3 ? 1 : 0;
  for (const [dx, dy] of PT_DIRS) {
    const nx = tug.pos.x + dx, ny = tug.pos.y + dy;
    if (nx === passenger.pos.x && ny === passenger.pos.y) continue;
    if (!ptWalkable(nx, ny, nav, srcSet) || occ.has(nx + ',' + ny)) continue;
    const nd = posRange({x: nx, y: ny}, targetPos);
    if (nd > curD + maxStepDelta) continue;
    const score = (curD - nd) * 20 + (nav.roadSet.has(nx + ',' + ny) ? 5 : 0);
    if (score > bestScore) { bestScore = score; best = {x: nx, y: ny, roomName}; }
  }
  return best;
}

function ptIsLifelineCrisis(ctx) {
  if (!ctx.unfilled || ctx.unfilled.length === 0) return false;
  const cap = ctx.homeEnergyCapacity || 0;
  const avail = ctx.homeEnergyAvailable || 0;
  const reserve = (ctx.policy && ctx.policy.spawnReserveRatio !== undefined) ? ctx.policy.spawnReserveRatio : 0.5;
  const haulers = ctx.haulerCount || 0;
  return haulers <= 1 && cap > 0 && (avail / cap) < Math.max(0.35, reserve);
}

function ptScoreTug(tug, passenger, ctx, crisis, blockingSpawn) {
  if (!tug || tug.spawning || !tug.memory || tug.memory.retired) return -Infinity;
  if (tug.memory.role !== 'hauler' || tug.memory.pullId) return -Infinity;
  const rn = (tug.room && tug.room.name) || (tug.pos && tug.pos.roomName);
  if (rn !== ctx.homeRoomName) return -Infinity;
  const moveT = typeof MOVE !== 'undefined' ? MOVE : 'move';
  const moves = ptCountPart(tug, moveT);
  if (moves <= 0) return -Infinity;
  const energy = creepEnergy(tug);
  if (crisis && !blockingSpawn) return -Infinity;
  if (!blockingSpawn && tug.memory.w && ctx.unfilled && ctx.unfilled.length > 0 && energy > 0) return -Infinity;
  const loadScore = energy === 0 ? 100 : Math.max(0, 60 - energy);
  return loadScore + moves * 8 - posRange(tug.pos, passenger.pos) * 2 - (tug.memory.w ? 25 : 0);
}

function ptUpdateStuckAndShouldUnbind(tug) {
  const posKey = tug.pos.x + ',' + tug.pos.y;
  if ((tug.fatigue || 0) > 0) return false;
  if (tug.memory.pullLastPos === posKey) {
    tug.memory.pullStuck = (tug.memory.pullStuck || 0) + 1;
    if (tug.memory.pullStuck > 25) return true;
  } else {
    tug.memory.pullLastPos = posKey;
    tug.memory.pullStuck = 0;
  }
  return false;
}

function runPullCoordination(ctx, tc) {
  const tugs = new Set();
  const passengers = new Set();
  if (!ctx || !Array.isArray(ctx.creeps) || !ctx.homeRoomName) return {tugs, passengers};
  ptCleanupBindings(ctx, tc);

  const crisis = ptIsLifelineCrisis(ctx);
  const requests = [];
  for (const c of ctx.creeps) {
    if (!c || c.spawning || !c.memory) continue;
    const rn = (c.room && c.room.name) || (c.pos && c.pos.roomName);
    if (rn !== ctx.homeRoomName) continue;
    if (c.memory.role !== 'harvester' && c.memory.role !== 'upgrader' && !c.memory.retired) continue;
    const goal = ptPickGoal(c, ctx, tc);
    const prio = ptNeedPriority(c, goal, ctx);
    if (prio > 0 && !c.memory.tugId) requests.push({creep: c, goal, prio, blockingSpawn: prio >= 150});
  }
  requests.sort((a, b) => (b.prio - a.prio));

  for (const req of requests) {
    let bestTug = null, bestScore = -Infinity;
    for (const c of ctx.creeps) {
      const sc = ptScoreTug(c, req.creep, ctx, crisis, req.blockingSpawn);
      if (sc > bestScore) { bestScore = sc; bestTug = c; }
    }
    if (!bestTug) continue;
    bestTug.memory.pullId = ptCreepKey(req.creep);
    bestTug.memory.pullStuck = 0;
    bestTug.memory.pullLastPos = bestTug.pos.x + ',' + bestTug.pos.y;
    req.creep.memory.tugId = ptCreepKey(bestTug);
  }

  for (const tug of ctx.creeps) {
    if (!tug || tug.spawning || !tug.memory || !tug.memory.pullId) continue;
    const passenger = ptFindByKey(tug.memory.pullId, ctx);
    if (!passenger) { ptClearBinding(tug, null); continue; }
    const goal = ptPickGoal(passenger, ctx, tc);
    if (!goal || ptAtGoal(passenger.pos, goal)) { ptClearBinding(tug, passenger); continue; }
    if (ptUpdateStuckAndShouldUnbind(tug)) { ptClearBinding(tug, passenger); continue; }

    const tk = ptCreepKey(tug), pk = ptCreepKey(passenger);
    tugs.add(tk);
    passengers.add(pk);
    const dist = posRange(tug.pos, passenger.pos);
    if (dist > 1) {
      lockPullPair(null, passenger, tc);
      requestMoveTo(tug, passenger.pos, 1, tc);
      continue;
    }
    if ((tug.fatigue || 0) > 0) {
      lockPullPair(tug, passenger, tc);
      continue;
    }
    const nextPos = ptAtGoal(tug.pos, goal)
      ? ptFindDockStep(tug, passenger, goal, ctx, tc)
      : ptFindTransitStep(tug, passenger, goal, ctx, tc);
    if (nextPos) {
      registerPullPair(tug, passenger, nextPos, tc);
    } else {
      lockPullPair(tug, passenger, tc);
    }
  }
  return {tugs, passengers};
}

export {
  ptAtGoal,
  ptClearBinding,
  ptCreepKey,
  ptFindDockStep,
  ptPickGoal,
  ptPullTierKey,
  runPullCoordination,
};
