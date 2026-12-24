/**
 * 外矿执行器 v3-step3：坐矿 pinned、容器工地 build/harvest 同 tick 互斥、
 * 墓碑/废墟/掉能就近提能、满/空零停顿转身与跨房交通登记。
 */
function findRemoteEntry(mem, roomName) {
  if (!mem.remotes || !roomName) return null;
  for (let i = 0; i < mem.remotes.length; i++) if (mem.remotes[i].name === roomName) return mem.remotes[i];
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
  for (let i = 0; i < structs.length; i++) if (structs[i].structureType !== STRUCTURE_ROAD) set.add(tileKey(structs[i].pos.x, structs[i].pos.y));
  const sites = room.find(FIND_MY_CONSTRUCTION_SITES) || [];
  for (let i = 0; i < sites.length; i++) set.add(tileKey(sites[i].pos.x, sites[i].pos.y));
  const srcs = room.find(FIND_SOURCES) || [];
  for (let i = 0; i < srcs.length; i++) set.add(tileKey(srcs[i].pos.x, srcs[i].pos.y));
  if (room.controller) set.add(tileKey(room.controller.pos.x, room.controller.pos.y));
  ctx.remoteOccupied[room.name] = set;
  return set;
}

function remoteSrcNearObjects(src, room, findConst, filterFn) {
  if (src && src.pos && typeof src.pos.findInRange === 'function') {
    return (src.pos.findInRange(findConst, 1, filterFn ? {filter: filterFn} : undefined) || []).filter(filterFn || (() => true));
  }
  if (room && typeof room.find === 'function') return (room.find(findConst) || []).filter(o => posRange(o.pos, src.pos) <= 1 && (!filterFn || filterFn(o)));
  return [];
}

function runRemoteHarvester(creep, ctx) {
  const tc = ctx._tc;
  if (wrHandleRetired(creep, ctx, tc)) return;

  const entry = ensureRemoteAssignment(creep, ctx.mem);
  if (!entry) return;
  const targetRoomName = entry.name;
  const roughSrc = entry.sources && entry.sources.length > 0 ? entry.sources[(creep.memory.si || 0) % entry.sources.length] : null;
  const intent = resolveCrossRoomIntent(creep.pos, targetRoomName, roughSrc, 1);
  if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') { moveByCrossRoomIntent(creep, intent, tc); return; }

  const room = Game.rooms[targetRoomName];
  if (!room) { moveByCrossRoomIntent(creep, intent, tc); return; }
  if (!entry.seen || Game.time - (entry.lastSeen || 0) >= 200) recordRemoteVision(room, entry, Game.time);

  const sources = room.find(FIND_SOURCES) || [];
  if (sources.length === 0) return;
  if (!Number.isInteger(creep.memory.si) || creep.memory.si >= sources.length) creep.memory.si = 0;
  const src = sources[creep.memory.si % sources.length];

  const srcPos = src.pos || src;
  if (posRange(creep.pos, srcPos) > 1) { requestMoveTo(creep, srcPos, 1, tc); return; }
  registerWorkAnchor(creep, srcPos, 1, true, tc);

  const conts = remoteSrcNearObjects(src, room, FIND_STRUCTURES, s => s.structureType === STRUCTURE_CONTAINER && Boolean(s.store));
  const cont = conts[0] || null;
  if (cont && posRange(creep.pos, cont.pos) > 0) {
    requestMoveTo(creep, cont.pos, 0, tc);
    trySlotWork(creep, 'harvest', src, tc);
    return;
  }

  const policy = ctx.policy || {};
  if (policy.remoteContainerEnabled && wrCapacity(creep) > 0) {
    const contSites = remoteSrcNearObjects(src, room, FIND_MY_CONSTRUCTION_SITES, s => s.structureType === STRUCTURE_CONTAINER);
    const contSite = contSites[0] || null;
    if (contSite && creepEnergy(creep) > 0) {
      trySlotWork(creep, 'build', contSite, tc);
      return;
    } else if (!cont && !contSite && (creep.memory.nextContTry || 0) <= Game.time) {
      creep.memory.nextContTry = Game.time + 100;
      if (room.find(FIND_MY_CONSTRUCTION_SITES).length < 15 && isContainerSpotSafe(room, creep.pos.x, creep.pos.y, remoteOccupiedSet(room, ctx))) {
        room.createConstructionSite(creep.pos.x, creep.pos.y, STRUCTURE_CONTAINER);
      }
    }
  }

  trySlotWork(creep, 'harvest', src, tc);
  const carry = creepEnergy(creep);
  const contFree = cont ? cont.store.getFreeCapacity(RESOURCE_ENERGY) : 0;
  if (cont && contFree > 0 && carry > 0) trySlotTransfer(creep, cont, undefined, tc);
  else if (carry > 0) creep.drop(RESOURCE_ENERGY);
}

function deliverRemoteEnergy(creep, ctx) {
  const tc = ctx._tc;
  const carry = getEstCarry(creep, tc);
  if (carry <= 0) {
    creep.memory.w = false;
    return;
  }
  const bias = (ctx.policy && ctx.policy.upgradeDeliveryBias) || 0;
  const pool = bias > 0.2 && ctx.depositTargets.length > 0 && ctx.unfilled.length === 0 ? ctx.depositTargets : ctx.unfilled;
  const targets = pool.length ? pool : ctx.depositTargets;
  if (targets.length) {
    let target = targets[0];
    for (const t of targets) if (posRange(creep.pos, t.pos) < posRange(creep.pos, target.pos)) target = t;
    const free = target.store.getFreeCapacity(RESOURCE_ENERGY) || 0;
    if (posRange(creep.pos, target.pos) <= 1) {
      const planned = Math.min(carry, free);
      if (trySlotTransfer(creep, target, planned, tc) === 0) ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + planned;
      if (getEstCarry(creep, tc) <= 0) {
        creep.memory.w = false;
        const entry = ensureRemoteAssignment(creep, ctx.mem);
        const backPos = entry && entry.sources && entry.sources[0] ? entry.sources[0] : (ctx.spawn && ctx.spawn.pos);
        if (backPos) requestMoveTo(creep, backPos, 1, tc, {usedStore: 0});
      } else {
        const more = (pool.length ? pool : targets).find(t => getRemainingNeed(t, tc) > 0);
        if (more && posRange(creep.pos, more.pos) > 1) requestMoveTo(creep, more.pos, 1, tc, {usedStore: getEstCarry(creep, tc)});
      }
      return;
    }
    requestMoveTo(creep, target.pos, 1, tc, {usedStore: carry});
    return;
  }
  if (ctx.ctrl) {
    const cp = ctx.ctrl.pos || ctx.ctrl;
    if (posRange(creep.pos, cp) > 3) requestMoveTo(creep, cp, 3, tc, {usedStore: carry});
    else { creep.drop(RESOURCE_ENERGY); ctx.mem.remoteEnergyDelivered = (ctx.mem.remoteEnergyDelivered || 0) + carry; creep.memory.w = false; }
  }
}

function runRemoteHauler(creep, ctx) {
  const tc = ctx._tc;
  if (wrHandleRetired(creep, ctx, tc)) return;

  const cRoom = (creep.room && creep.room.name) || (creep.pos && creep.pos.roomName);
  const energy = getEstCarry(creep, tc);
  const free = Math.max(0, wrCapacity(creep) - energy);
  if (creep.memory.w && energy <= 0) creep.memory.w = false;
  else if (!creep.memory.w && (free === 0 || energy >= Math.max(20, (wrCapacity(creep) || 50) * 0.5))) creep.memory.w = true;

  if (creep.memory.w) {
    const homeCoord = ctx.spawn ? {x: ctx.spawn.pos.x, y: ctx.spawn.pos.y} : null;
    if (cRoom !== ctx.homeRoomName) {
      const intent = resolveCrossRoomIntent(creep.pos, ctx.homeRoomName, homeCoord, 5);
      if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') { moveByCrossRoomIntent(creep, intent, tc); return; }
    }
    deliverRemoteEnergy(creep, ctx);
    return;
  }

  const entry = ensureRemoteAssignment(creep, ctx.mem);
  if (!entry) return;
  const targetRoomName = entry.name;
  const knownCoord = entry.sources && entry.sources.length > 0 ? entry.sources[0] : null;
  const intent = resolveCrossRoomIntent(creep.pos, targetRoomName, knownCoord, 4);
  if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') { moveByCrossRoomIntent(creep, intent, tc); return; }

  const room = Game.rooms[targetRoomName];
  if (!room) { moveByCrossRoomIntent(creep, intent, tc); return; }
  if (!entry.seen || Game.time - (entry.lastSeen || 0) >= 200) recordRemoteVision(room, entry, Game.time);

  const {caches, drops} = wrPickupsForRoom(room, ctx);
  if (drops.length > 0) {
    let best = drops[0], bestScore = -Infinity;
    for (const d of drops) {
      let claims = 0;
      for (const o of ctx.creeps) if (o !== creep && o.memory.role === 'remoteHauler' && o.memory.dropId === d.id) claims++;
      const score = d.amount / (posRange(creep.pos, d.pos) + 8) - claims * 12;
      if (score > bestScore) { bestScore = score; best = d; }
    }
    creep.memory.dropId = best.id;
    if (trySlotTake(creep, best, tc) !== 0 || posRange(creep.pos, best.pos) > 1) requestMoveTo(creep, best.pos, 1, tc);
    else if (getEstCarry(creep, tc) >= wrCapacity(creep)) creep.memory.w = true;
    return;
  }
  delete creep.memory.dropId;

  if (caches.length > 0) {
    let best = caches[0];
    for (const c of caches) if (posRange(creep.pos, c.pos) < posRange(creep.pos, best.pos)) best = c;
    if (trySlotTake(creep, best, tc) !== 0 || posRange(creep.pos, best.pos) > 1) requestMoveTo(creep, best.pos, 1, tc);
    else if (getEstCarry(creep, tc) >= wrCapacity(creep)) creep.memory.w = true;
    return;
  }

  const conts = room.find(FIND_STRUCTURES, {
    filter: s => s.structureType === STRUCTURE_CONTAINER && s.store[RESOURCE_ENERGY] >= 30,
  });
  if (conts.length > 0) {
    let cont = conts[0];
    for (const c of conts) if (posRange(creep.pos, c.pos) < posRange(creep.pos, cont.pos)) cont = c;
    if (trySlotTake(creep, cont, tc) !== 0 || posRange(creep.pos, cont.pos) > 1) requestMoveTo(creep, cont.pos, 1, tc);
    else if (getEstCarry(creep, tc) >= wrCapacity(creep)) creep.memory.w = true;
    return;
  }

  if (energy > 0) creep.memory.w = true;
  else if (intent.mode === 'approach_target') moveByCrossRoomIntent(creep, intent, tc);
}

function runReserver(creep, ctx) {
  const tc = ctx._tc;
  if (wrHandleRetired(creep, ctx, tc)) return;
  const entry = ensureRemoteAssignment(creep, ctx.mem);
  if (!entry) return;
  const intent = resolveCrossRoomIntent(creep.pos, entry.name, entry.ctrlPos, 1);
  if (intent.mode === 'travel_room' || intent.mode === 'enter_inward') { moveByCrossRoomIntent(creep, intent, tc); return; }

  const room = Game.rooms[entry.name];
  if (!room) { moveByCrossRoomIntent(creep, intent, tc); return; }
  if (!entry.seen || !entry.ctrlPos || Game.time - (entry.lastSeen || 0) >= 200) recordRemoteVision(room, entry, Game.time);

  const ctrl = room.controller;
  if (!ctrl || (ctrl.owner && !ctrl.my)) return;
  if (posRange(creep.pos, ctrl.pos) <= 1) creep.reserveController(ctrl);
  else requestMoveTo(creep, ctrl.pos, 1, tc);
}

function runRemoteWorkers(ctx) {
  const ownedTc = !ctx.trafficCtx;
  const tc = ctx.trafficCtx || createTrafficContext(ctx.creeps);
  ctx._tc = tc;
  for (const creep of ctx.creeps) {
    if (creep.spawning) continue;
    const role = creep.memory.role;
    if (role !== 'remoteHarvester' && role !== 'remoteHauler' && role !== 'reserver') continue;
    registerWorkAnchor(creep, null, 50, false, tc);
    if (role === 'remoteHarvester') runRemoteHarvester(creep, ctx);
    else if (role === 'remoteHauler') runRemoteHauler(creep, ctx);
    else runReserver(creep, ctx);
  }
  if (ownedTc) flushTraffic(tc);
}

module.exports = {runRemoteWorkers};
