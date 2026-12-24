/**
 * v3-step3 纯物理交通与动作槽底座：精确疲劳/地形耗时、按 tierKey 路径缓存、
 * 单 tick CostMatrix 缓存、双阶段意图解算（Swap / 链式 Yield）与手脚双槽并发锁。
 */
const TR_DIR_TABLE = [[0, -1, 1], [1, -1, 2], [1, 0, 3], [1, 1, 4], [0, 1, 5], [-1, 1, 6], [-1, 0, 7], [-1, -1, 8]];
const TR_CM_CACHE = new Map();
let TR_CM_TICK = -1;
const TR_STRUCT_CACHE = new Map();
const TR_PATH_CACHE = new Map();
const TR_STUCK = new Map();
const TR_OBJ_IDS = typeof WeakMap !== 'undefined' ? new WeakMap() : null;
let TR_NEXT_OBJ_ID = 1;
let TR_DEFAULT_CTX = null;

function trEnergyType() { return typeof RESOURCE_ENERGY !== 'undefined' ? RESOURCE_ENERGY : 'energy'; }
function trOkCode() { return typeof OK !== 'undefined' ? OK : 0; }
function trWallMask() { return typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1; }
function trSwampMask() { return typeof TERRAIN_MASK_SWAMP !== 'undefined' ? TERRAIN_MASK_SWAMP : 2; }
function trCheb(a, b) { return Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y)); }
function trRoomOf(p, fallback) { return (p && p.roomName) || fallback || 'E1S1'; }
function trCreepRoom(c) { return trRoomOf(c && c.pos, c && c.room && c.room.name); }
function trRKey(roomName, x, y) { return roomName + ':' + x + ',' + y; }
function trNow() { return typeof Game !== 'undefined' && Game && typeof Game.time === 'number' ? Game.time : 0; }

function trKeyCreep(c) {
  if (!c) return 'nil';
  if (c.id || c.name) return c.id || c.name;
  if (TR_OBJ_IDS) {
    let k = TR_OBJ_IDS.get(c);
    if (!k) { k = 'obj' + (TR_NEXT_OBJ_ID++); TR_OBJ_IDS.set(c, k); }
    return k;
  }
  return 'obj';
}

function trDirBetween(from, to) {
  const dx = Math.sign(to.x - from.x), dy = Math.sign(to.y - from.y);
  for (let i = 0; i < TR_DIR_TABLE.length; i++) if (TR_DIR_TABLE[i][0] === dx && TR_DIR_TABLE[i][1] === dy) return TR_DIR_TABLE[i][2];
  return 0;
}

function computeMovePhysics(creep, usedStoreOverride) {
  const moveType = typeof MOVE !== 'undefined' ? MOVE : 'move';
  const carryType = typeof CARRY !== 'undefined' ? CARRY : 'carry';
  let activeMoveParts = 0, nonMoveNonCarryParts = 0;
  for (const part of (creep && creep.body) || []) {
    const t = (part && part.type) || part;
    if (t === moveType) activeMoveParts++;
    else if (t !== carryType) nonMoveNonCarryParts++;
  }
  const store = (creep && creep.store) || {};
  const used = usedStoreOverride !== undefined ? usedStoreOverride : (typeof store.getUsedCapacity === 'function' ? store.getUsedCapacity() : (store[trEnergyType()] || 0));
  const movePower = 2 * activeMoveParts;
  const weight = nonMoveNonCarryParts + Math.ceil(Math.max(0, used || 0) / 50);
  if (movePower <= 0 && weight > 0) return {movePower, weight, roadTicks: 255, plainTicks: 255, swampTicks: 255, tierKey: 'immobile', mobile: false};
  const roadTicks = weight <= 0 ? 1 : Math.max(1, Math.ceil(weight / movePower));
  const plainTicks = weight <= 0 ? 1 : Math.max(1, Math.ceil(2 * weight / movePower));
  const swampTicks = weight <= 0 ? 1 : Math.max(1, Math.ceil(10 * weight / movePower));
  return {movePower, weight, roadTicks: roadTicks, plainTicks, swampTicks, tierKey: `${roadTicks},${plainTicks},${swampTicks}`, mobile: true};
}

function createTrafficContext(creeps) {
  return {moves: new Map(), pulls: new Map(), pullLocked: new Set(), anchors: new Map(), slots: new Map(), remainingNeed: new Map(), creeps: Array.isArray(creeps) ? creeps : [], rooms: {}, roadTiles: null, recycleUsed: {}, flushed: false};
}

function lockPullPair(tug, passenger, trafficCtx) {
  const tc = trCtx(trafficCtx);
  for (const c of [tug, passenger]) { if (c) { const k = trKeyCreep(c); tc.pullLocked.add(k); tc.moves.delete(k); } }
}

function registerPullPair(tug, passenger, nextPos, trafficCtx) {
  if (!tug || !passenger || !nextPos || tug.spawning || passenger.spawning || (tug.fatigue || 0) > 0) return false;
  if (!tug.pos || !passenger.pos || trCheb(tug.pos, passenger.pos) !== 1) return false;
  const tc = trCtx(trafficCtx);
  lockPullPair(tug, passenger, tc);
  tc.pulls.set(trKeyCreep(tug), {tug, passenger, nextPos});
  return true;
}

function trCtx(trafficCtx) {
  if (trafficCtx) return trafficCtx;
  if (!TR_DEFAULT_CTX || TR_DEFAULT_CTX.flushed) TR_DEFAULT_CTX = createTrafficContext();
  return TR_DEFAULT_CTX;
}

function trSlotState(creep, trafficCtx) {
  const tc = trCtx(trafficCtx), k = trKeyCreep(creep);
  let s = tc.slots.get(k);
  if (!s) { s = {transfer: false, take: false, work: false, estCarry: (creep.store && creep.store[trEnergyType()]) || 0}; tc.slots.set(k, s); }
  return s;
}

function getEstCarry(creep, trafficCtx) { return trSlotState(creep, trafficCtx).estCarry; }
function setEstCarry(creep, value, trafficCtx) { trSlotState(creep, trafficCtx).estCarry = Math.max(0, value || 0); }

function getRemainingNeed(target, trafficCtx) {
  const tc = trCtx(trafficCtx);
  const k = (target && target.id) || (target && target.pos ? trRKey('', target.pos.x, target.pos.y) : String(target));
  if (tc.remainingNeed.has(k)) return tc.remainingNeed.get(k);
  const st = target && target.store;
  const free = st && typeof st.getFreeCapacity === 'function' ? (st.getFreeCapacity(trEnergyType()) || 0) : 0;
  tc.remainingNeed.set(k, free);
  return free;
}

function setRemainingNeed(target, value, trafficCtx) {
  const tc = trCtx(trafficCtx);
  const k = (target && target.id) || (target && target.pos ? trRKey('', target.pos.x, target.pos.y) : String(target));
  tc.remainingNeed.set(k, Math.max(0, value || 0));
}

function trySlotTransfer(creep, target, amount, trafficCtx) {
  const s = trSlotState(creep, trafficCtx);
  if (s.transfer || !target || !creep.transfer) return -1;
  const need = getRemainingNeed(target, trafficCtx), estC = s.estCarry;
  const passAmt = amount === undefined ? undefined : Math.floor(Math.min(amount, estC));
  if (passAmt !== undefined && passAmt <= 0) return -1;
  const res = creep.transfer(target, trEnergyType(), passAmt);
  if (res === trOkCode() || res === undefined) {
    s.transfer = true;
    const planned = Math.min(estC, need, amount === undefined ? estC : amount);
    s.estCarry = Math.max(0, estC - planned);
    setRemainingNeed(target, need - planned, trafficCtx);
  }
  return res;
}

function trySlotTake(creep, target, trafficCtx) {
  const s = trSlotState(creep, trafficCtx);
  if (s.take || !target) return -1;
  const isDrop = target.amount !== undefined && target.structureType === undefined;
  const res = isDrop ? creep.pickup(target) : creep.withdraw(target, trEnergyType());
  if (res === trOkCode() || res === undefined) {
    s.take = true;
    const free = creep.store && typeof creep.store.getFreeCapacity === 'function' ? (creep.store.getFreeCapacity(trEnergyType()) || 0) : 0;
    const avail = isDrop ? (target.amount || 0) : ((target.store && target.store[trEnergyType()]) || 0);
    s.estCarry += Math.max(0, Math.min(free, avail));
  }
  return res;
}

function trySlotWork(creep, kind, target, trafficCtx) {
  const s = trSlotState(creep, trafficCtx);
  if (s.work || !target) return -1;
  let res = -1;
  if (kind === 'harvest' && creep.harvest) res = creep.harvest(target);
  else if (kind === 'build' && creep.build) res = creep.build(target);
  else if (kind === 'repair' && creep.repair) res = creep.repair(target);
  else if (kind === 'upgrade' && creep.upgradeController) res = creep.upgradeController(target);
  if (res === trOkCode() || res === undefined) s.work = true;
  return res;
}

function trMakeRoomPos(x, y, roomName) {
  if (typeof RoomPosition !== 'undefined') { try { return new RoomPosition(x, y, roomName); } catch (e) { /* plain */ } }
  return {x, y, roomName};
}

function trGetRoom(roomName) { return typeof Game !== 'undefined' && Game && Game.rooms ? (Game.rooms[roomName] || null) : null; }

function trRoomStructList(room, roomName, kind) {
  const now = trNow();
  let e = TR_STRUCT_CACHE.get(roomName);
  if (!e || e.tick !== now) { e = {tick: now, structs: null, sources: null}; TR_STRUCT_CACHE.set(roomName, e); }
  if (e[kind]) return e[kind];
  let list = [];
  if (room && typeof room.find === 'function') {
    const c = kind === 'sources' ? (typeof FIND_SOURCES !== 'undefined' ? FIND_SOURCES : -1) : (typeof FIND_STRUCTURES !== 'undefined' ? FIND_STRUCTURES : -1);
    if (c >= 0) list = room.find(c) || [];
  }
  e[kind] = list;
  return list;
}

function trGetCostMatrix(roomName, tierKey, blockCreeps, excludeKey) {
  const now = trNow();
  if (TR_CM_TICK !== now) { TR_CM_CACHE.clear(); TR_CM_TICK = now; }
  const ck = `${roomName}|${tierKey}|${blockCreeps ? 1 : 0}|${blockCreeps ? excludeKey : ''}`;
  if (TR_CM_CACHE.has(ck)) return TR_CM_CACHE.get(ck);
  const parts = String(tierKey || '1,1,1').split(',');
  const rt = Number(parts[0]) || 1, pt = Number(parts[1]) || 1, st = Number(parts[2]) || 1;
  const cm = new PathFinder.CostMatrix();
  const room = trGetRoom(roomName);
  const terrain = room && room.getTerrain ? room.getTerrain() : null;
  for (let y = 0; y < 50; y++) {
    for (let x = 0; x < 50; x++) {
      const t = terrain ? terrain.get(x, y) : 0;
      cm.set(x, y, t === trWallMask() ? 255 : (t === trSwampMask() ? st : pt));
    }
  }
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const rampT = typeof STRUCTURE_RAMPART !== 'undefined' ? STRUCTURE_RAMPART : 'rampart';
  for (const s of trRoomStructList(room, roomName, 'structs')) {
    if (s.structureType === roadT) cm.set(s.pos.x, s.pos.y, rt);
    else if (s.structureType !== contT && !(s.structureType === rampT && s.my !== false)) cm.set(s.pos.x, s.pos.y, 255);
  }
  for (const s of trRoomStructList(room, roomName, 'sources')) cm.set(s.pos.x, s.pos.y, 255);
  if (blockCreeps && typeof Game !== 'undefined' && Game && Game.creeps) {
    for (const id of Object.keys(Game.creeps)) {
      const c = Game.creeps[id];
      if (c && !c.spawning && trKeyCreep(c) !== excludeKey && trCreepRoom(c) === roomName) cm.set(c.pos.x, c.pos.y, 255);
    }
  }
  TR_CM_CACHE.set(ck, cm);
  return cm;
}

function trFallbackStep(creep, targetPos, roomName) {
  const room = trGetRoom(roomName) || (creep.room && creep.room.getTerrain ? creep.room : null);
  const terrain = room && room.getTerrain ? room.getTerrain() : null;
  const man = (x, y) => Math.abs(x - targetPos.x) + Math.abs(y - targetPos.y);
  let best = null, bestD = trCheb(creep.pos, targetPos), bestM = man(creep.pos.x, creep.pos.y);
  for (const [dx, dy] of TR_DIR_TABLE) {
    const nx = creep.pos.x + dx, ny = creep.pos.y + dy;
    if (nx < 1 || ny < 1 || nx > 48 || ny > 48) continue;
    if (terrain && terrain.get(nx, ny) === trWallMask()) continue;
    const d = Math.max(Math.abs(nx - targetPos.x), Math.abs(ny - targetPos.y)), m = man(nx, ny);
    if ((d < bestD || (d === bestD && m < bestM)) && (d < bestD || m < bestM)) { bestD = d; bestM = m; best = {x: nx, y: ny, roomName}; }
  }
  return best;
}

function trNextStep(creep, targetPos, range, tierKey, blockCreeps) {
  const cRoom = trCreepRoom(creep), tRoom = trRoomOf(targetPos, cRoom);
  const goalKey = `${tRoom}:${targetPos.x},${targetPos.y}:${range}`, pKey = trKeyCreep(creep);
  const entry = TR_PATH_CACHE.get(pKey);
  if (entry && entry.tierKey === tierKey && entry.goalKey === goalKey && entry.blockCreeps === blockCreeps && entry.path.length) {
    const path = entry.path;
    for (let i = 0; i < path.length; i++) {
      if (path[i].x !== creep.pos.x || path[i].y !== creep.pos.y || (path[i].roomName && path[i].roomName !== cRoom)) continue;
      if (i + 1 < path.length && trCheb(creep.pos, path[i + 1]) <= 1) return path[i + 1];
      if (i === path.length - 1 && trCheb(creep.pos, targetPos) <= range) return null;
      break;
    }
    if (trCheb(creep.pos, path[0]) === 1 && trCheb(path[0], targetPos) <= range + 1) return path[0];
  }
  let path = null;
  if (typeof PathFinder !== 'undefined' && PathFinder && typeof PathFinder.search === 'function') {
    const origin = trMakeRoomPos(creep.pos.x, creep.pos.y, cRoom);
    const crossRoom = tRoom !== cRoom;
    const roomCallback = (rName) => (crossRoom || rName === cRoom ? trGetCostMatrix(rName, tierKey, blockCreeps, pKey) : false);
    try {
      const res = PathFinder.search(origin, {pos: trMakeRoomPos(targetPos.x, targetPos.y, tRoom), range}, {
        roomCallback, maxRooms: crossRoom ? 16 : 1, maxOps: 2000,
        plainCost: Number(tierKey.split(',')[1]) || 1, swampCost: Number(tierKey.split(',')[2]) || 1,
        ignoreCreeps: !blockCreeps,
      });
      if (res && Array.isArray(res.path)) {
        path = res.path.map(p => ({x: p.x, y: p.y, roomName: p.roomName || cRoom})).filter((p, idx) => idx > 0 || p.x !== creep.pos.x || p.y !== creep.pos.y);
      }
    } catch (e) { path = null; }
  }
  if (path && path.length) {
    TR_PATH_CACHE.set(pKey, {tierKey, goalKey, path, blockCreeps});
    return path[0];
  }
  TR_PATH_CACHE.delete(pKey);
  return trFallbackStep(creep, targetPos, cRoom);
}

function requestMoveTo(creep, targetPos, range = 1, trafficCtx, opts = {}) {
  if (!creep || creep.spawning || (creep.fatigue || 0) > 0 || !creep.pos) return false;
  const tp = targetPos.pos || targetPos;
  if (!tp || typeof tp.x !== 'number' || typeof tp.y !== 'number') return false;
  const cRoom = trCreepRoom(creep), norm = {x: tp.x, y: tp.y, roomName: trRoomOf(tp, cRoom)};
  const r = range === undefined || range === null ? 1 : range;
  if (norm.roomName === cRoom && trCheb(creep.pos, norm) <= r) return true;
  const phys = computeMovePhysics(creep, opts.usedStore);
  if (!phys.mobile) return false;
  const k = trKeyCreep(creep), now = trNow(), pk = trRKey(cRoom, creep.pos.x, creep.pos.y);
  const tcCur = trCtx(trafficCtx);
  if (tcCur.pullLocked && tcCur.pullLocked.has(k)) return false;
  const prev = TR_STUCK.get(k);
  const stuck = prev && prev.tick === now - 1 && prev.wanted && prev.posKey === pk && (creep.fatigue || 0) === 0 ? (prev.stuck || 0) + 1 : 0;
  TR_STUCK.set(k, {tick: now, posKey: pk, wanted: true, stuck});
  const nextPos = trNextStep(creep, norm, r, phys.tierKey, stuck >= 3);
  if (!nextPos || (nextPos.x === creep.pos.x && nextPos.y === creep.pos.y)) return false;
  tcCur.moves.set(k, {creep, nextPos, targetPos: norm, range: r, tierKey: phys.tierKey});
  return true;
}

function registerWorkAnchor(creep, anchorPos, maxRange = 3, pinned = false, trafficCtx) {
  if (!creep || !creep.pos) return;
  const ap = anchorPos ? (anchorPos.pos || anchorPos) : null;
  trCtx(trafficCtx).anchors.set(trKeyCreep(creep), {
    creep,
    anchorPos: ap && typeof ap.x === 'number' ? {x: ap.x, y: ap.y, roomName: trRoomOf(ap, trCreepRoom(creep))} : null,
    maxRange: maxRange === undefined ? 50 : maxRange,
    pinned: !!pinned,
  });
}

function canRecycleCreep(creep, maxTicks, now, policy) {
  if (!creep || !creep.memory || !policy || !policy.recycleEnabled) return false;
  if (creep.memory.retired === true) return true;
  const role = creep.memory.role;
  const isRemote = role === 'remoteHarvester' || role === 'remoteHauler' || role === 'reserver';
  const energy = (creep.store && creep.store[trEnergyType()]) || 0;
  return Boolean(isRemote && (maxTicks - now) <= 180 && energy === 0);
}

function tryRecycleCreep(spawn, creep, trafficCtx, maxTicks, now, policy) {
  if (!spawn || !creep || typeof spawn.recycleCreep !== 'function') return false;
  if (spawn.pos && creep.pos && trCheb(spawn.pos, creep.pos) > 1) return false;
  if (!canRecycleCreep(creep, maxTicks, now, policy)) return false;
  const tc = trCtx(trafficCtx), sk = trKeyCreep(spawn);
  if (tc.recycleUsed[sk]) return false;
  const res = spawn.recycleCreep(creep);
  if (res === trOkCode() || res === undefined) { tc.recycleUsed[sk] = true; return true; }
  return false;
}

function computeSpawnDirections(spawn, targetPos, roomArg) {
  const sp = spawn && (spawn.pos || spawn);
  if (!sp || !targetPos) return [];
  const tp = targetPos.pos || targetPos;
  const room = roomArg || (spawn && spawn.room) || trGetRoom(sp.roomName);
  const terrain = room && room.getTerrain ? room.getTerrain() : null;
  const blocked = new Set();
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const rampT = typeof STRUCTURE_RAMPART !== 'undefined' ? STRUCTURE_RAMPART : 'rampart';
  for (const s of trRoomStructList(room, sp.roomName || (room && room.name) || 'E1S1', 'structs')) {
    if (s.structureType !== roadT && s.structureType !== contT && !(s.structureType === rampT && s.my !== false)) blocked.add(s.pos.x + ',' + s.pos.y);
  }
  const out = [];
  for (const [dx, dy, code] of TR_DIR_TABLE) {
    const nx = sp.x + dx, ny = sp.y + dy;
    if (nx < 1 || ny < 1 || nx > 48 || ny > 48) continue;
    if ((terrain && terrain.get(nx, ny) === trWallMask()) || blocked.has(nx + ',' + ny)) continue;
    out.push({code, d: trCheb({x: nx, y: ny}, {x: tp.x, y: tp.y})});
  }
  out.sort((a, b) => (a.d - b.d) || (a.code - b.code));
  return out.map(o => o.code);
}

function spawnWithDirections(spawn, body, name, opts, targetPos, roomArg) {
  const base = Object.assign({}, opts || {});
  const directions = computeSpawnDirections(spawn, targetPos, roomArg || (spawn && spawn.room));
  if (directions.length) base.directions = directions;
  let res = spawn.spawnCreep(body, name, base);
  if (res === (typeof ERR_BUSY !== 'undefined' ? ERR_BUSY : -4) && base.directions) {
    const retry = Object.assign({}, base);
    delete retry.directions;
    res = spawn.spawnCreep(body, name, retry);
  }
  return res;
}

function trRoomNavData(roomName, tc) {
  if (!tc.rooms) tc.rooms = {};
  if (!tc.rooms[roomName]) tc.rooms[roomName] = trGetRoom(roomName);
  const room = tc.rooms[roomName], ck = '_nav_' + roomName;
  if (tc[ck]) return tc[ck];
  const terrain = room && room.getTerrain ? room.getTerrain() : null;
  const roadSet = new Set(tc.roadTiles || []), impassable = new Set();
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const rampT = typeof STRUCTURE_RAMPART !== 'undefined' ? STRUCTURE_RAMPART : 'rampart';
  for (const s of trRoomStructList(room, roomName, 'structs')) {
    const key = s.pos.x + ',' + s.pos.y;
    if (s.structureType === roadT) roadSet.add(key);
    else if (s.structureType !== contT && !(s.structureType === rampT && s.my !== false)) impassable.add(key);
  }
  return (tc[ck] = {terrain, roadSet, impassable});
}

function flushTraffic(trafficCtx) {
  const tc = trCtx(trafficCtx);
  if (tc.flushed) return [];
  tc.flushed = true;
  const all = [], seenC = new Set();
  const addC = (c) => { if (c && c.pos && !seenC.has(trKeyCreep(c))) { seenC.add(trKeyCreep(c)); all.push(c); } };
  for (const c of tc.creeps) addC(c);
  if (typeof Game !== 'undefined' && Game && Game.creeps) for (const k of Object.keys(Game.creeps)) addC(Game.creeps[k]);
  for (const m of tc.moves.values()) addC(m.creep);
  for (const p of (tc.pulls ? tc.pulls.values() : [])) { addC(p.tug); addC(p.passenger); }
  for (const a of tc.anchors.values()) addC(a.creep);

  const occ = new Map(), out = [];
  for (const c of all) occ.set(trRKey(trCreepRoom(c), c.pos.x, c.pos.y), c);
  const movePlan = new Map();
  for (const [k, m] of tc.moves) {
    if (tc.pullLocked && tc.pullLocked.has(k)) continue;
    if (!m.creep.spawning && (m.creep.fatigue || 0) === 0 && m.nextPos && (m.nextPos.x !== m.creep.pos.x || m.nextPos.y !== m.creep.pos.y)) movePlan.set(k, m.nextPos);
  }
  const reserved = new Set(), decided = new Set(), failed = new Set(), wantedTiles = new Set();
  for (const np of movePlan.values()) wantedTiles.add(trRKey(trRoomOf(np, 'E1S1'), np.x, np.y));

  const commit = (items) => {
    for (const it of items) occ.delete(trRKey(trCreepRoom(it.creep), it.creep.pos.x, it.creep.pos.y));
    for (const {creep, dest} of items) {
      const roomName = trRoomOf(dest, trCreepRoom(creep));
      occ.set(trRKey(roomName, dest.x, dest.y), creep);
      reserved.add(trRKey(roomName, dest.x, dest.y));
      decided.add(trKeyCreep(creep));
      const dir = trDirBetween(creep.pos, dest);
      if (!dir) continue;
      if (typeof creep.move === 'function') creep.move(dir);
      else if (typeof creep.moveTo === 'function') creep.moveTo(trMakeRoomPos(dest.x, dest.y, roomName), {range: 0, reusePath: 0, ignoreCreeps: true});
      out.push({name: creep.name || creep.id, dir, to: dest});
    }
  };

  const tryYield = (B, A, depth, visited, forbid) => {
    const kb = trKeyCreep(B);
    if (decided.has(kb) || movePlan.has(kb) || visited.has(kb) || (tc.pullLocked && tc.pullLocked.has(kb))) return false;
    if (B.spawning || (B.fatigue || 0) > 0) return false;
    const anchor = tc.anchors.get(kb);
    if (anchor && anchor.pinned) return false;
    if (depth >= 2) return false;
    visited.add(kb);
    const roomName = trCreepRoom(B), nav = trRoomNavData(roomName, tc), cands = [];
    for (const [dx, dy] of TR_DIR_TABLE) {
      const nx = B.pos.x + dx, ny = B.pos.y + dy;
      if (nx < 1 || ny < 1 || nx > 48 || ny > 48) continue;
      const cell = nx + ',' + ny;
      if ((nav.terrain && nav.terrain.get(nx, ny) === trWallMask()) || nav.impassable.has(cell)) continue;
      const rk = trRKey(roomName, nx, ny);
      if (reserved.has(rk) || wantedTiles.has(rk) || forbid.has(rk)) continue;
      if (anchor && anchor.anchorPos && (anchor.anchorPos.roomName !== roomName || trCheb(anchor.anchorPos, {x: nx, y: ny}) > anchor.maxRange)) continue;
      const occAt = occ.get(rk);
      if (occAt && (occAt === B || movePlan.has(trKeyCreep(occAt)))) continue;
      cands.push({x: nx, y: ny, roomName, rk, score: (nav.roadSet.has(cell) ? 0 : 20) + trCheb(A.pos, {x: nx, y: ny})});
    }
    cands.sort((a, b) => (b.score - a.score) || (a.x - b.x) || (a.y - b.y));
    const nextForbid = new Set(forbid);
    nextForbid.add(trRKey(roomName, B.pos.x, B.pos.y));
    for (const c of cands) {
      const occupant = occ.get(c.rk);
      if (!occupant) { commit([{creep: B, dest: c}]); return true; }
      if (depth + 1 < 2) {
        const chainForbid = new Set(nextForbid);
        chainForbid.add(c.rk);
        if (tryYield(occupant, B, depth + 1, new Set(visited), chainForbid) && !occ.get(c.rk)) {
          commit([{creep: B, dest: c}]);
          return true;
        }
      }
    }
    return false;
  };

  const resolveMover = (A, stack) => {
    const ka = trKeyCreep(A);
    if (decided.has(ka)) return true;
    if (failed.has(ka)) return false;
    const cycAt = stack.indexOf(A);
    if (cycAt !== -1) { commit(stack.slice(cycAt).map(c => ({creep: c, dest: movePlan.get(trKeyCreep(c))}))); return true; }
    const nextPos = movePlan.get(ka);
    const tk = trRKey(trRoomOf(nextPos, trCreepRoom(A)), nextPos.x, nextPos.y);
    if (reserved.has(tk)) { failed.add(ka); return false; }
    const B = occ.get(tk);
    let ok = false;
    if (!B || trKeyCreep(B) === ka) ok = true;
    else if (movePlan.has(trKeyCreep(B))) ok = resolveMover(B, stack.concat([A]));
    else ok = tryYield(B, A, 0, new Set(), new Set());
    if (ok && !decided.has(ka)) commit([{creep: A, dest: nextPos}]);
    if (!ok) failed.add(ka);
    return ok;
  };

  for (const p of (tc.pulls ? tc.pulls.values() : [])) {
    const tk = trKeyCreep(p.tug), pk = trKeyCreep(p.passenger);
    if (decided.has(tk) || decided.has(pk) || p.tug.spawning || p.passenger.spawning || (p.tug.fatigue || 0) > 0) continue;
    const tRoom = trCreepRoom(p.tug), dRoom = trRoomOf(p.nextPos, tRoom);
    const destKey = trRKey(dRoom, p.nextPos.x, p.nextPos.y), oldTugKey = trRKey(tRoom, p.tug.pos.x, p.tug.pos.y), oldPassKey = trRKey(trCreepRoom(p.passenger), p.passenger.pos.x, p.passenger.pos.y);
    const isSwap = destKey === oldPassKey;
    if (reserved.has(destKey)) continue;
    const blocker = !isSwap ? occ.get(destKey) : null;
    if (blocker) {
      const ok = movePlan.has(trKeyCreep(blocker)) ? resolveMover(blocker, []) : tryYield(blocker, p.tug, 0, new Set(), new Set());
      if (!ok || occ.get(destKey)) continue;
    }
    occ.delete(oldTugKey); occ.delete(oldPassKey);
    occ.set(destKey, p.tug); occ.set(oldTugKey, p.passenger);
    reserved.add(destKey); reserved.add(oldTugKey);
    decided.add(tk); decided.add(pk);
    const tugDir = trDirBetween(p.tug.pos, p.nextPos);
    if (typeof p.tug.move === 'function') p.tug.move(tugDir);
    if (typeof p.tug.pull === 'function') p.tug.pull(p.passenger);
    if (typeof p.passenger.move === 'function') p.passenger.move(p.tug);
    out.push({name: p.tug.name || p.tug.id, dir: tugDir, to: p.nextPos, pull: p.passenger.name || p.passenger.id});
  }
  for (const k of movePlan.keys()) if (!decided.has(k)) resolveMover(tc.moves.get(k).creep, []);
  return out;
}

export {
  canRecycleCreep, computeMovePhysics, computeSpawnDirections, createTrafficContext, flushTraffic,
  getEstCarry, getRemainingNeed, lockPullPair, registerPullPair, registerWorkAnchor, requestMoveTo,
  setEstCarry, setRemainingNeed, spawnWithDirections, trNextStep, trRoomNavData, trWallMask,
  tryRecycleCreep, trySlotTake, trySlotTransfer, trySlotWork,
};
