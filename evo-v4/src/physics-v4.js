/**
 * evo-v4 pure physical motion, atomic tug execution, traffic resolution & connectivity guard.
 * Zero role concepts, zero cross-game dirty module state (caches keyed by tick & roomName).
 */

import {inwardBounceStep, isBoundaryTile, sameRoomCheb, worldCheb} from './world-v4.js';

const PV4_DIRS = [[0, -1, 1], [1, -1, 2], [1, 0, 3], [1, 1, 4], [0, 1, 5], [-1, 1, 6], [-1, 0, 7], [-1, -1, 8]];
const PV4_CM_CACHE = new Map();
const PV4_STRUCT_CACHE = new Map();
const PV4_PATH_CACHE = new Map();
const PV4_STUCK = new Map();
let PV4_LAST_TICK = -1;
let PV4_LAST_ROOM = '';

function pv4EnergyType() { return typeof RESOURCE_ENERGY !== 'undefined' ? RESOURCE_ENERGY : 'energy'; }
function pv4OkCode() { return typeof OK !== 'undefined' ? OK : 0; }
function pv4WallMask() { return typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1; }
function pv4SwampMask() { return typeof TERRAIN_MASK_SWAMP !== 'undefined' ? TERRAIN_MASK_SWAMP : 2; }
function pv4Cheb(a, b) { return sameRoomCheb(a, b); }
function pv4RoomOf(p, fb) { return (p && p.roomName) || fb || 'E1S1'; }
function pv4CreepRoom(c) { return pv4RoomOf(c && c.pos, c && c.room && c.room.name); }
function pv4RKey(rn, x, y) { return rn + ':' + x + ',' + y; }
function pv4Now() { return typeof Game !== 'undefined' && Game && typeof Game.time === 'number' ? Game.time : 0; }
function pv4KeyCreep(c) { return (c && (c.id || c.name)) || 'nil'; }
function pv4GetRoom(rn) { return typeof Game !== 'undefined' && Game && Game.rooms ? (Game.rooms[rn] || null) : null; }

function pv4ResetIfNewGame(homeRoomName) {
  const now = pv4Now();
  if (now < PV4_LAST_TICK || now <= 1 || (homeRoomName && PV4_LAST_ROOM && homeRoomName !== PV4_LAST_ROOM)) {
    PV4_CM_CACHE.clear();
    PV4_STRUCT_CACHE.clear();
    PV4_PATH_CACHE.clear();
    PV4_STUCK.clear();
  }
  PV4_LAST_TICK = now;
  if (homeRoomName) PV4_LAST_ROOM = homeRoomName;
}

function pv4CountPart(creep, partType) {
  let n = 0;
  for (const p of (creep && creep.body) || []) {
    if (((p && p.type) || p) === partType) n++;
  }
  return n;
}

function pv4DirBetween(from, to) {
  const dx = Math.sign(to.x - from.x);
  const dy = Math.sign(to.y - from.y);
  for (let i = 0; i < PV4_DIRS.length; i++) {
    if (PV4_DIRS[i][0] === dx && PV4_DIRS[i][1] === dy) return PV4_DIRS[i][2];
  }
  return 0;
}

function pv4MakePos(x, y, roomName) {
  if (typeof RoomPosition !== 'undefined') {
    try { return new RoomPosition(x, y, roomName); } catch (_) { /* plain object */ }
  }
  return {x, y, roomName};
}

function computeMovePhysics(creep, usedOverride) {
  const moveT = typeof MOVE !== 'undefined' ? MOVE : 'move';
  const carryT = typeof CARRY !== 'undefined' ? CARRY : 'carry';
  let activeMove = 0;
  let nonMoveNonCarry = 0;
  for (const part of (creep && creep.body) || []) {
    const t = (part && part.type) || part;
    if (t === moveT) activeMove++;
    else if (t !== carryT) nonMoveNonCarry++;
  }
  const st = (creep && creep.store) || {};
  const used = usedOverride !== undefined
    ? usedOverride
    : (typeof st.getUsedCapacity === 'function' ? st.getUsedCapacity() : (st[pv4EnergyType()] || 0));
  const movePower = 2 * activeMove;
  const weight = nonMoveNonCarry + Math.ceil(Math.max(0, used || 0) / 50);
  if (movePower <= 0 && weight > 0) {
    return {movePower, weight, roadTicks: 255, plainTicks: 255, swampTicks: 255, tierKey: 'immobile', mobile: false};
  }
  const roadTicks = weight <= 0 ? 1 : Math.max(1, Math.ceil(weight / movePower));
  const plainTicks = weight <= 0 ? 1 : Math.max(1, Math.ceil(2 * weight / movePower));
  const swampTicks = weight <= 0 ? 1 : Math.max(1, Math.ceil(10 * weight / movePower));
  return {movePower, weight, roadTicks, plainTicks, swampTicks, tierKey: `${roadTicks},${plainTicks},${swampTicks}`, mobile: true};
}

function createTrafficContext(creeps, homeRoomName) {
  pv4ResetIfNewGame(homeRoomName || '');
  return {
    moves: new Map(),
    pulls: new Map(),
    pullLocked: new Set(),
    anchors: new Map(),
    slots: new Map(),
    remainingNeed: new Map(),
    creeps: Array.isArray(creeps) ? creeps : [],
    rooms: {},
    homeRoomName: homeRoomName || '',
    flushed: false,
  };
}

function lockPullPair(tug, passenger, tc) {
  for (const c of [tug, passenger]) {
    if (!c) continue;
    const k = pv4KeyCreep(c);
    tc.pullLocked.add(k);
    tc.moves.delete(k);
  }
}

function registerPullPair(tug, passenger, nextPos, tc) {
  if (!tug || !passenger || !nextPos || tug.spawning || passenger.spawning || (tug.fatigue || 0) > 0) return false;
  if (!tug.pos || !passenger.pos || sameRoomCheb(tug.pos, passenger.pos) !== 1) return false;
  lockPullPair(tug, passenger, tc);
  tc.pulls.set(pv4KeyCreep(tug), {tug, passenger, nextPos});
  return true;
}

function pv4SlotState(creep, tc) {
  const k = pv4KeyCreep(creep);
  let s = tc.slots.get(k);
  if (!s) {
    const eT = pv4EnergyType();
    const st = creep.store || {};
    const curEnergy = typeof st.getUsedCapacity === 'function' ? (st.getUsedCapacity(eT) || 0) : (st[eT] || 0);
    s = {
      transfer: false,
      take: false,
      work: false,
      estCarry: curEnergy,
      withdrewFromId: null,
      harvestedSourceId: null,
    };
    tc.slots.set(k, s);
  }
  return s;
}

function pv4RoomStructs(room, roomName, kind) {
  const now = pv4Now();
  let e = PV4_STRUCT_CACHE.get(roomName);
  if (!e || e.tick !== now) {
    e = {tick: now, structs: null, sources: null};
    PV4_STRUCT_CACHE.set(roomName, e);
  }
  if (e[kind]) return e[kind];
  let list = [];
  if (room && typeof room.find === 'function') {
    const c = kind === 'sources'
      ? (typeof FIND_SOURCES !== 'undefined' ? FIND_SOURCES : -1)
      : (typeof FIND_STRUCTURES !== 'undefined' ? FIND_STRUCTURES : -1);
    if (c >= 0) list = room.find(c) || [];
  }
  e[kind] = list;
  return list;
}

function pv4GetCostMatrix(roomName, tierKey, blockCreeps, excludeKey) {
  const now = pv4Now();
  const ck = `${now}|${roomName}|${tierKey}|${blockCreeps ? 1 : 0}|${blockCreeps ? excludeKey : ''}`;
  if (PV4_CM_CACHE.has(ck)) return PV4_CM_CACHE.get(ck);
  if (PV4_CM_CACHE.size > 64) PV4_CM_CACHE.clear();
  const parts = String(tierKey || '1,1,1').split(',');
  const rt = Number(parts[0]) || 1;
  const pt = Number(parts[1]) || 1;
  const st = Number(parts[2]) || 1;
  const cm = new PathFinder.CostMatrix();
  const room = pv4GetRoom(roomName);
  const terrain = room && room.getTerrain
    ? room.getTerrain()
    : (typeof Game !== 'undefined' && Game && Game.map && typeof Game.map.getRoomTerrain === 'function'
      ? Game.map.getRoomTerrain(roomName)
      : null);
  for (let y = 0; y < 50; y++) {
    for (let x = 0; x < 50; x++) {
      const t = terrain ? terrain.get(x, y) : 0;
      cm.set(x, y, t === pv4WallMask() ? 255 : (t === pv4SwampMask() ? st : pt));
    }
  }
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const rampT = typeof STRUCTURE_RAMPART !== 'undefined' ? STRUCTURE_RAMPART : 'rampart';
  for (const s of pv4RoomStructs(room, roomName, 'structs')) {
    if (s.structureType === roadT) cm.set(s.pos.x, s.pos.y, rt);
    else if (s.structureType !== contT && !(s.structureType === rampT && s.my !== false)) cm.set(s.pos.x, s.pos.y, 255);
  }
  for (const s of pv4RoomStructs(room, roomName, 'sources')) cm.set(s.pos.x, s.pos.y, 255);
  if (blockCreeps && typeof Game !== 'undefined' && Game && Game.creeps) {
    for (const id of Object.keys(Game.creeps)) {
      const c = Game.creeps[id];
      if (c && !c.spawning && pv4KeyCreep(c) !== excludeKey && pv4CreepRoom(c) === roomName) {
        cm.set(c.pos.x, c.pos.y, 255);
      }
    }
  }
  PV4_CM_CACHE.set(ck, cm);
  return cm;
}

function pv4RoomNavData(roomName, tc) {
  const ck = '_nav_' + roomName;
  if (tc[ck]) return tc[ck];
  const room = tc.rooms[roomName] || pv4GetRoom(roomName);
  tc.rooms[roomName] = room;
  const terrain = room && room.getTerrain ? room.getTerrain() : null;
  const roadSet = new Set();
  const impassable = new Set();
  const srcSet = new Set();
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const rampT = typeof STRUCTURE_RAMPART !== 'undefined' ? STRUCTURE_RAMPART : 'rampart';
  for (const s of pv4RoomStructs(room, roomName, 'structs')) {
    const key = s.pos.x + ',' + s.pos.y;
    if (s.structureType === roadT) roadSet.add(key);
    else if (s.structureType !== contT && !(s.structureType === rampT && s.my !== false)) impassable.add(key);
  }
  for (const s of pv4RoomStructs(room, roomName, 'sources')) srcSet.add(s.pos.x + ',' + s.pos.y);
  return (tc[ck] = {terrain, roadSet, impassable, srcSet});
}

function pv4FallbackStep(creep, targetPos, roomName) {
  const room = pv4GetRoom(roomName) || (creep.room && creep.room.getTerrain ? creep.room : null);
  const terrain = room && room.getTerrain ? room.getTerrain() : null;
  const man = (x, y) => Math.abs(x - targetPos.x) + Math.abs(y - targetPos.y);
  let best = null;
  let bestD = pv4Cheb(creep.pos, targetPos);
  let bestM = man(creep.pos.x, creep.pos.y);
  for (const [dx, dy] of PV4_DIRS) {
    const nx = creep.pos.x + dx;
    const ny = creep.pos.y + dy;
    if (nx < 1 || ny < 1 || nx > 48 || ny > 48) continue;
    if (terrain && terrain.get(nx, ny) === pv4WallMask()) continue;
    const d = Math.max(Math.abs(nx - targetPos.x), Math.abs(ny - targetPos.y));
    const m = man(nx, ny);
    if (d < bestD || (d === bestD && m < bestM)) {
      bestD = d;
      bestM = m;
      best = {x: nx, y: ny, roomName};
    }
  }
  return best;
}

function pv4NextStep(creep, targetPos, range, tierKey, blockCreeps) {
  const cRoom = pv4CreepRoom(creep);
  const tRoom = pv4RoomOf(targetPos, cRoom);
  const goalKey = `${tRoom}:${targetPos.x},${targetPos.y}:${range}`;
  const pKey = pv4KeyCreep(creep);
  const entry = PV4_PATH_CACHE.get(pKey);
  if (entry && entry.tierKey === tierKey && entry.goalKey === goalKey && entry.blockCreeps === blockCreeps && entry.path.length) {
    const path = entry.path;
    for (let i = 0; i < path.length; i++) {
      if (path[i].x !== creep.pos.x || path[i].y !== creep.pos.y || (path[i].roomName && path[i].roomName !== cRoom)) continue;
      if (i + 1 < path.length && worldCheb(creep.pos, path[i + 1], cRoom, path[i + 1].roomName || cRoom) <= 1) return path[i + 1];
      if (i === path.length - 1 && sameRoomCheb(creep.pos, targetPos, cRoom, tRoom) <= range) return null;
      break;
    }
  }
  let path = null;
  if (typeof PathFinder !== 'undefined' && PathFinder && typeof PathFinder.search === 'function') {
    const origin = pv4MakePos(creep.pos.x, creep.pos.y, cRoom);
    const crossRoom = tRoom !== cRoom;
    const roomCallback = (rn) => (crossRoom || rn === cRoom ? pv4GetCostMatrix(rn, tierKey, blockCreeps, pKey) : false);
    try {
      const res = PathFinder.search(origin, {pos: pv4MakePos(targetPos.x, targetPos.y, tRoom), range}, {
        roomCallback,
        maxRooms: crossRoom ? 8 : 1,
        maxOps: crossRoom ? 3000 : 1500,
        plainCost: Number(tierKey.split(',')[1]) || 1,
        swampCost: Number(tierKey.split(',')[2]) || 1,
        ignoreCreeps: !blockCreeps,
      });
      if (res && Array.isArray(res.path)) {
        path = res.path
          .map(p => ({x: p.x, y: p.y, roomName: p.roomName || cRoom}))
          .filter((p, idx) => idx > 0 || p.x !== creep.pos.x || p.y !== creep.pos.y || p.roomName !== cRoom);
      }
    } catch (_) { path = null; }
  }
  if (path && path.length) {
    PV4_PATH_CACHE.set(pKey, {tierKey, goalKey, path, blockCreeps});
    return path[0];
  }
  PV4_PATH_CACHE.delete(pKey);
  return tRoom === cRoom ? pv4FallbackStep(creep, targetPos, cRoom) : null;
}

function requestMoveTo(creep, targetPos, range, tc) {
  if (!creep || creep.spawning || (creep.fatigue || 0) > 0 || !creep.pos || !targetPos) return false;
  const tp = targetPos.pos || targetPos;
  const cRoom = pv4CreepRoom(creep);
  const norm = {x: tp.x, y: tp.y, roomName: pv4RoomOf(tp, cRoom)};
  const r = range === undefined || range === null ? 1 : range;
  if (norm.roomName === cRoom && sameRoomCheb(creep.pos, norm, cRoom, norm.roomName) <= r) return true;
  const phys = computeMovePhysics(creep);
  if (!phys.mobile) return false;
  const k = pv4KeyCreep(creep);
  if (tc.pullLocked.has(k)) return false;
  if (norm.roomName === cRoom && isBoundaryTile(creep.pos)) {
    const nav = tc.rooms ? pv4RoomNavData(cRoom, tc) : {terrain: null, impassable: null};
    const inward = inwardBounceStep(creep, nav.terrain, nav.impassable);
    if (inward) {
      tc.moves.set(k, {creep, nextPos: inward, targetPos: norm, range: r});
      return true;
    }
  }
  const now = pv4Now();
  const pk = pv4RKey(cRoom, creep.pos.x, creep.pos.y);
  const prev = PV4_STUCK.get(k);
  const stuck = prev && prev.tick === now - 1 && prev.posKey === pk && (creep.fatigue || 0) === 0 ? prev.stuck + 1 : 0;
  PV4_STUCK.set(k, {tick: now, posKey: pk, stuck});
  const nextPos = pv4NextStep(creep, norm, r, phys.tierKey, stuck >= 2);
  if (!nextPos || (nextPos.x === creep.pos.x && nextPos.y === creep.pos.y && pv4RoomOf(nextPos, cRoom) === cRoom)) return false;
  tc.moves.set(k, {creep, nextPos, targetPos: norm, range: r});
  return true;
}

function flushTraffic(tc) {
  if (tc.flushed) return [];
  tc.flushed = true;
  const all = [];
  const seen = new Set();
  const addC = (c) => {
    if (c && c.pos && !seen.has(pv4KeyCreep(c))) {
      seen.add(pv4KeyCreep(c));
      all.push(c);
    }
  };
  for (const c of tc.creeps) addC(c);
  if (typeof Game !== 'undefined' && Game && Game.creeps) {
    for (const k of Object.keys(Game.creeps)) addC(Game.creeps[k]);
  }
  for (const m of tc.moves.values()) addC(m.creep);
  for (const p of tc.pulls.values()) { addC(p.tug); addC(p.passenger); }

  const occ = new Map();
  const out = [];
  for (const c of all) occ.set(pv4RKey(pv4CreepRoom(c), c.pos.x, c.pos.y), c);

  const movePlan = new Map();
  for (const [k, m] of tc.moves) {
    if (tc.pullLocked.has(k)) continue;
    if (!m.creep.spawning && (m.creep.fatigue || 0) === 0 && m.nextPos && (m.nextPos.x !== m.creep.pos.x || m.nextPos.y !== m.creep.pos.y)) {
      movePlan.set(k, m.nextPos);
    }
  }
  const reserved = new Set();
  const decided = new Set();
  const failed = new Set();
  const wantedTiles = new Set();
  for (const np of movePlan.values()) wantedTiles.add(pv4RKey(pv4RoomOf(np, 'E1S1'), np.x, np.y));

  const commit = (items) => {
    for (const it of items) occ.delete(pv4RKey(pv4CreepRoom(it.creep), it.creep.pos.x, it.creep.pos.y));
    for (const {creep, dest} of items) {
      const rn = pv4RoomOf(dest, pv4CreepRoom(creep));
      occ.set(pv4RKey(rn, dest.x, dest.y), creep);
      reserved.add(pv4RKey(rn, dest.x, dest.y));
      decided.add(pv4KeyCreep(creep));
      const dir = pv4DirBetween(creep.pos, dest);
      if (!dir) continue;
      if (typeof creep.move === 'function') creep.move(dir);
      out.push({name: creep.name || creep.id, dir, to: dest});
    }
  };

  const tryYield = (B, A, depth, visited, forbid) => {
    const kb = pv4KeyCreep(B);
    if (decided.has(kb) || movePlan.has(kb) || visited.has(kb) || tc.pullLocked.has(kb)) return false;
    if (B.spawning || (B.fatigue || 0) > 0) return false;
    const anchor = tc.anchors.get(kb);
    if (anchor && anchor.pinned) return false;
    if (depth >= 2) return false;
    visited.add(kb);
    const rn = pv4CreepRoom(B);
    const nav = pv4RoomNavData(rn, tc);
    const cands = [];
    for (const [dx, dy] of PV4_DIRS) {
      const nx = B.pos.x + dx;
      const ny = B.pos.y + dy;
      if (nx < 1 || ny < 1 || nx > 48 || ny > 48) continue;
      const cell = nx + ',' + ny;
      if ((nav.terrain && nav.terrain.get(nx, ny) === pv4WallMask()) || nav.impassable.has(cell) || nav.srcSet.has(cell)) continue;
      const rk = pv4RKey(rn, nx, ny);
      if (reserved.has(rk) || wantedTiles.has(rk) || forbid.has(rk)) continue;
      if (anchor && anchor.anchorPos && pv4Cheb(anchor.anchorPos, {x: nx, y: ny}) > anchor.maxRange) continue;
      const occAt = occ.get(rk);
      if (occAt && (occAt === B || movePlan.has(pv4KeyCreep(occAt)))) continue;
      cands.push({x: nx, y: ny, roomName: rn, rk, score: (nav.roadSet.has(cell) ? 0 : 20) + pv4Cheb(A.pos, {x: nx, y: ny})});
    }
    cands.sort((a, b) => (b.score - a.score) || (a.x - b.x) || (a.y - b.y));
    const nextForbid = new Set(forbid);
    nextForbid.add(pv4RKey(rn, B.pos.x, B.pos.y));
    for (const c of cands) {
      const occupant = occ.get(c.rk);
      if (!occupant) { commit([{creep: B, dest: c}]); return true; }
      if (depth + 1 < 2) {
        const cf = new Set(nextForbid);
        cf.add(c.rk);
        if (tryYield(occupant, B, depth + 1, new Set(visited), cf) && !occ.get(c.rk)) {
          commit([{creep: B, dest: c}]);
          return true;
        }
      }
    }
    return false;
  };

  const resolveMover = (A, stack) => {
    const ka = pv4KeyCreep(A);
    if (decided.has(ka)) return true;
    if (failed.has(ka)) return false;
    const cycAt = stack.indexOf(A);
    if (cycAt !== -1) {
      commit(stack.slice(cycAt).map(c => ({creep: c, dest: movePlan.get(pv4KeyCreep(c))})));
      return true;
    }
    const nextPos = movePlan.get(ka);
    const tk = pv4RKey(pv4RoomOf(nextPos, pv4CreepRoom(A)), nextPos.x, nextPos.y);
    if (reserved.has(tk)) { failed.add(ka); return false; }
    const B = occ.get(tk);
    let ok = false;
    if (!B || pv4KeyCreep(B) === ka) ok = true;
    else if (movePlan.has(pv4KeyCreep(B))) ok = resolveMover(B, stack.concat([A]));
    else ok = tryYield(B, A, 0, new Set(), new Set());
    if (ok && !decided.has(ka)) commit([{creep: A, dest: nextPos}]);
    if (!ok) failed.add(ka);
    return ok;
  };

  for (const p of tc.pulls.values()) {
    const tk = pv4KeyCreep(p.tug);
    const pk = pv4KeyCreep(p.passenger);
    if (decided.has(tk) || decided.has(pk) || p.tug.spawning || p.passenger.spawning || (p.tug.fatigue || 0) > 0) continue;
    const tRoom = pv4CreepRoom(p.tug);
    const dRoom = pv4RoomOf(p.nextPos, tRoom);
    const destKey = pv4RKey(dRoom, p.nextPos.x, p.nextPos.y);
    const oldTugKey = pv4RKey(tRoom, p.tug.pos.x, p.tug.pos.y);
    const oldPassKey = pv4RKey(pv4CreepRoom(p.passenger), p.passenger.pos.x, p.passenger.pos.y);
    const isSwap = destKey === oldPassKey;
    if (reserved.has(destKey)) continue;
    const blocker = !isSwap ? occ.get(destKey) : null;
    if (blocker) {
      const ok = movePlan.has(pv4KeyCreep(blocker)) ? resolveMover(blocker, []) : tryYield(blocker, p.tug, 0, new Set(), new Set());
      if (!ok || occ.get(destKey)) continue;
    }
    occ.delete(oldTugKey);
    occ.delete(oldPassKey);
    occ.set(destKey, p.tug);
    occ.set(oldTugKey, p.passenger);
    reserved.add(destKey);
    reserved.add(oldTugKey);
    decided.add(tk);
    decided.add(pk);
    const tugDir = pv4DirBetween(p.tug.pos, p.nextPos);
    if (typeof p.tug.move === 'function') p.tug.move(tugDir);
    if (typeof p.tug.pull === 'function') p.tug.pull(p.passenger);
    if (typeof p.passenger.move === 'function') p.passenger.move(p.tug);
    out.push({name: p.tug.name || p.tug.id, dir: tugDir, to: p.nextPos, pull: p.passenger.name || p.passenger.id});
  }

  for (const k of movePlan.keys()) {
    if (!decided.has(k)) resolveMover(tc.moves.get(k).creep, []);
  }
  return out;
}

export {
  PV4_DIRS,
  computeMovePhysics,
  createTrafficContext,
  flushTraffic,
  lockPullPair,
  pv4Cheb,
  pv4CountPart,
  pv4CreepRoom,
  pv4EnergyType,
  pv4GetRoom,
  pv4KeyCreep,
  pv4NextStep,
  pv4OkCode,
  pv4ResetIfNewGame,
  pv4RoomNavData,
  pv4RoomStructs,
  pv4SlotState,
  pv4WallMask,
  registerPullPair,
  requestMoveTo,
};
