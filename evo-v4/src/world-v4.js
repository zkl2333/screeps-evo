/**
 * evo-v4 world coordinates, cross-room distance isolation, boundary anti-bounce,
 * and persistent adjacent-room fog-of-war intel ledger (Memory.v4.intel).
 * Zero role concepts, zero mutable cross-game module state.
 */

const WV4_ROOM_RE = /^([WE])(\d+)([NS])(\d+)$/;

function wv4RoomOf(p, fb) {
  return (p && p.roomName) || fb || null;
}

function parseRoomCoord(roomName) {
  if (typeof roomName !== 'string') return null;
  const m = WV4_ROOM_RE.exec(roomName);
  if (!m) return null;
  const xi = Number(m[2]);
  const yi = Number(m[4]);
  return {
    x: m[1] === 'W' ? -xi - 1 : xi,
    y: m[3] === 'N' ? -yi - 1 : yi,
  };
}

function sameRoomCheb(a, b, fbA, fbB) {
  if (!a || !b) return Infinity;
  const rA = wv4RoomOf(a, fbA);
  const rB = wv4RoomOf(b, fbB);
  if (rA && rB && rA !== rB) return Infinity;
  return Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y));
}

function worldCheb(a, b, fbA, fbB) {
  if (!a || !b) return Infinity;
  const rA = wv4RoomOf(a, fbA);
  const rB = wv4RoomOf(b, fbB);
  if (!rA || !rB || rA === rB) {
    return Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y));
  }
  const cA = parseRoomCoord(rA);
  const cB = parseRoomCoord(rB);
  if (!cA || !cB) return 50;
  return Math.max(
    Math.abs((cA.x * 50 + a.x) - (cB.x * 50 + b.x)),
    Math.abs((cA.y * 50 + a.y) - (cB.y * 50 + b.y)),
  );
}

function isBoundaryTile(pos) {
  return Boolean(pos && (pos.x <= 0 || pos.x >= 49 || pos.y <= 0 || pos.y >= 49));
}

function inwardBounceStep(creep, terrain, impassableSet) {
  if (!creep || !creep.pos || !isBoundaryTile(creep.pos)) return null;
  const wallM = typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1;
  const rn = wv4RoomOf(creep.pos, creep.room && creep.room.name) || 'E1S1';
  const x = creep.pos.x;
  const y = creep.pos.y;
  const baseX = x <= 0 ? 1 : (x >= 49 ? 48 : x);
  const baseY = y <= 0 ? 1 : (y >= 49 ? 48 : y);
  const cands = [{x: baseX, y: baseY}];
  if (x <= 0 || x >= 49) {
    cands.push({x: baseX, y: baseY - 1}, {x: baseX, y: baseY + 1});
  }
  if (y <= 0 || y >= 49) {
    cands.push({x: baseX - 1, y: baseY}, {x: baseX + 1, y: baseY});
  }
  for (let i = 0; i < cands.length; i++) {
    const cx = cands[i].x;
    const cy = cands[i].y;
    if (cx < 1 || cx > 48 || cy < 1 || cy > 48) continue;
    if (Math.max(Math.abs(cx - x), Math.abs(cy - y)) > 1) continue;
    if (terrain && terrain.get(cx, cy) === wallM) continue;
    if (impassableSet && impassableSet.has(cx + ',' + cy)) continue;
    return {x: cx, y: cy, roomName: rn};
  }
  return null;
}

function worldOpenAdjCount(pos, terrain) {
  const wallM = typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1;
  let n = 0;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0) continue;
      const nx = pos.x + dx;
      const ny = pos.y + dy;
      if (nx < 1 || ny < 1 || nx > 48 || ny > 48) continue;
      if (terrain && terrain.get(nx, ny) === wallM) continue;
      n++;
    }
  }
  return Math.max(1, n);
}

function getRoomExits(roomName) {
  if (!roomName || typeof Game === 'undefined' || !Game || !Game.map || typeof Game.map.describeExits !== 'function') {
    return [];
  }
  const exits = Game.map.describeExits(roomName);
  if (!exits) return [];
  const seen = new Set();
  const out = [];
  for (const k of Object.keys(exits)) {
    const adj = exits[k];
    if (adj && adj !== roomName && !seen.has(adj)) {
      seen.add(adj);
      out.push(adj);
    }
  }
  return out;
}

function wv4MyUsername(homeRoom) {
  if (homeRoom && homeRoom.controller && homeRoom.controller.owner && homeRoom.controller.owner.username) {
    return homeRoom.controller.owner.username;
  }
  if (typeof Game !== 'undefined' && Game && Game.spawns) {
    for (const k of Object.keys(Game.spawns)) {
      const sp = Game.spawns[k];
      if (sp && sp.owner && sp.owner.username) return sp.owner.username;
    }
  }
  return null;
}

function isRoomSafe(room, myUser) {
  if (!room) return true;
  const ctrl = room.controller;
  if (ctrl) {
    if (ctrl.owner && ctrl.owner.username) {
      if (!ctrl.my && (!myUser || ctrl.owner.username !== myUser)) return false;
    }
    if (ctrl.reservation && ctrl.reservation.username) {
      if (myUser && ctrl.reservation.username !== myUser) return false;
    }
  }
  if (typeof FIND_HOSTILE_CREEPS !== 'undefined' && typeof room.find === 'function') {
    const hostiles = room.find(FIND_HOSTILE_CREEPS) || [];
    const atkT = typeof ATTACK !== 'undefined' ? ATTACK : 'attack';
    const rngT = typeof RANGED_ATTACK !== 'undefined' ? RANGED_ATTACK : 'ranged_attack';
    for (let i = 0; i < hostiles.length; i++) {
      const h = hostiles[i];
      if (!h) continue;
      const uname = h.owner && h.owner.username;
      if (uname === 'Source Keeper' || uname === 'Invader') return false;
      const body = h.body || [];
      for (let j = 0; j < body.length; j++) {
        const pt = (body[j] && body[j].type) || body[j];
        if (pt === atkT || pt === rngT) return false;
      }
    }
  }
  return true;
}

function getEstimatedResTicks(entry, now) {
  if (!entry || !entry.seen || !entry.resMine) return 0;
  const elapsed = Math.max(0, (now || 0) - (entry.lastSeen || 0));
  return Math.max(0, (entry.resTicks || 0) - elapsed);
}

function updateWorldIntel(mem, homeRoom) {
  if (!mem.intel || typeof mem.intel !== 'object') mem.intel = {};
  const intel = mem.intel;
  const now = typeof Game !== 'undefined' && Game && typeof Game.time === 'number' ? Game.time : 0;
  const myUser = wv4MyUsername(homeRoom);
  const exits = getRoomExits(homeRoom ? homeRoom.name : null);
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';

  const seenSafeEntries = [];
  const reservableEntries = [];
  const visibleSafeRooms = [];
  let unseenCount = 0;
  let remoteSafeSources = 0;
  let remotesReserved = 0;
  let remoteUnreservedCount = 0;

  for (let i = 0; i < exits.length; i++) {
    const adjName = exits[i];
    let e = intel[adjName];
    if (!e) {
      e = {
        name: adjName, seen: false, safe: true, sources: [],
        ctrl: null, resTicks: 0, resMine: false, lastSeen: -1, srcContMap: {},
      };
      intel[adjName] = e;
    }
    const r = (typeof Game !== 'undefined' && Game && Game.rooms) ? (Game.rooms[adjName] || null) : null;
    if (r) {
      const terrain = r.getTerrain ? r.getTerrain() : null;
      const srcs = (typeof FIND_SOURCES !== 'undefined' && typeof r.find === 'function') ? (r.find(FIND_SOURCES) || []) : [];
      const structs = (typeof FIND_STRUCTURES !== 'undefined' && typeof r.find === 'function') ? (r.find(FIND_STRUCTURES) || []) : [];
      const conts = structs.filter(s => s && s.structureType === contT);
      const srcContMap = {};
      e.sources = srcs.map(s => {
        const adjCont = conts.find(ct => sameRoomCheb(s.pos, ct.pos) <= 1);
        if (adjCont) srcContMap[s.id] = {id: adjCont.id, x: adjCont.pos.x, y: adjCont.pos.y};
        return {id: s.id, x: s.pos.x, y: s.pos.y, openAdj: worldOpenAdjCount(s.pos, terrain)};
      });
      e.srcContMap = srcContMap;
      const ctrl = r.controller || null;
      e.ctrl = ctrl ? {id: ctrl.id, x: ctrl.pos.x, y: ctrl.pos.y, my: Boolean(ctrl.my)} : null;
      const res = ctrl && ctrl.reservation;
      e.resMine = Boolean(res && (!myUser || !res.username || res.username === myUser));
      e.resTicks = e.resMine ? (res.ticksToEnd || 0) : 0;
      e.safe = isRoomSafe(r, myUser);
      e.seen = true;
      e.lastSeen = now;
    }
    if (!e.seen) {
      unseenCount++;
      continue;
    }
    if (!e.safe) continue;
    seenSafeEntries.push(e);
    remoteSafeSources += (e.sources || []).length;
    if (r) visibleSafeRooms.push(r);
    if (e.ctrl && !e.ctrl.my) {
      reservableEntries.push(e);
      const est = getEstimatedResTicks(e, now);
      if (est > 0) remotesReserved++;
      if (est < 1500) remoteUnreservedCount++;
    }
  }

  return {
    exits,
    intel,
    seenSafeEntries,
    reservableEntries,
    visibleSafeRooms,
    unseenCount,
    unseenExitRatio: exits.length > 0 ? unseenCount / exits.length : 0,
    remoteSafeSources,
    reservableRemoteCount: reservableEntries.length,
    remotesReserved,
    remoteUnreservedRatio: reservableEntries.length > 0 ? remoteUnreservedCount / reservableEntries.length : 0,
    remotesSeen: seenSafeEntries.length,
  };
}

export {
  getEstimatedResTicks,
  getRoomExits,
  inwardBounceStep,
  isBoundaryTile,
  isRoomSafe,
  parseRoomCoord,
  sameRoomCheb,
  updateWorldIntel,
  worldCheb,
  worldOpenAdjCount,
  wv4RoomOf,
};
