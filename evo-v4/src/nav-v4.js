/**
 * evo-v4 room navigation, cost-matrix caching, structure lookup cache, and PathFinder step selection.
 * Separated from physics-v4.js to keep every source module focused and well under the 500-line limit.
 * Zero role concepts, zero cross-game dirty module state (caches keyed by tick & roomName).
 */

import {sameRoomCheb, worldCheb} from './world-v4.js';

const PV4_DIRS = [[0, -1, 1], [1, -1, 2], [1, 0, 3], [1, 1, 4], [0, 1, 5], [-1, 1, 6], [-1, 0, 7], [-1, -1, 8]];
const PV4_CM_CACHE = new Map();
const PV4_STRUCT_CACHE = new Map();
const PV4_PATH_CACHE = new Map();

function pv4WallMask() { return typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1; }
function pv4SwampMask() { return typeof TERRAIN_MASK_SWAMP !== 'undefined' ? TERRAIN_MASK_SWAMP : 2; }
function pv4Cheb(a, b) { return sameRoomCheb(a, b); }
function pv4RoomOf(p, fb) { return (p && p.roomName) || fb || 'E1S1'; }
function pv4CreepRoom(c) { return pv4RoomOf(c && c.pos, c && c.room && c.room.name); }
function pv4Now() { return typeof Game !== 'undefined' && Game && typeof Game.time === 'number' ? Game.time : 0; }
function pv4KeyCreep(c) { return (c && (c.id || c.name)) || 'nil'; }
function pv4GetRoom(rn) { return typeof Game !== 'undefined' && Game && Game.rooms ? (Game.rooms[rn] || null) : null; }

function pv4MakePos(x, y, roomName) {
  if (typeof RoomPosition !== 'undefined') {
    try { return new RoomPosition(x, y, roomName); } catch (_) { /* plain object */ }
  }
  return {x, y, roomName};
}

function pv4ResetNavCaches() {
  PV4_CM_CACHE.clear();
  PV4_STRUCT_CACHE.clear();
  PV4_PATH_CACHE.clear();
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

export {
  PV4_DIRS,
  pv4Cheb,
  pv4CreepRoom,
  pv4FallbackStep,
  pv4GetCostMatrix,
  pv4GetRoom,
  pv4KeyCreep,
  pv4MakePos,
  pv4NextStep,
  pv4Now,
  pv4ResetNavCaches,
  pv4RoomNavData,
  pv4RoomOf,
  pv4RoomStructs,
  pv4SwampMask,
  pv4WallMask,
};
