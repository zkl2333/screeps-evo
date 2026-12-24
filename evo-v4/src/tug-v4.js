/**
 * evo-v4 atomic tug step execution & directional spawn helper.
 * Supports approach, transit with stuck avoidance, and boundary docking/atomic swap.
 */
import {
  PV4_DIRS,
  lockPullPair,
  pv4CountPart,
  pv4CreepRoom,
  pv4EnergyType,
  pv4GetRoom,
  pv4KeyCreep,
  pv4NextStep,
  pv4RoomNavData,
  pv4RoomStructs,
  pv4WallMask,
  registerPullPair,
  requestMoveTo,
} from './physics-v4.js';
import {sameRoomCheb} from './world-v4.js';

function pv4PullTierKey(tug, passenger) {
  const moveT = typeof MOVE !== 'undefined' ? MOVE : 'move';
  const carryT = typeof CARRY !== 'undefined' ? CARRY : 'carry';
  const eT = pv4EnergyType();
  const movePower = 2 * pv4CountPart(tug, moveT);
  if (movePower <= 0) return '255,255,255';
  let weight = 0;
  for (const c of [tug, passenger]) {
    for (const p of (c && c.body) || []) {
      const t = (p && p.type) || p;
      if (t !== moveT && t !== carryT) weight++;
    }
    const st = (c && c.store) || {};
    const used = typeof st.getUsedCapacity === 'function' ? st.getUsedCapacity() : (st[eT] || 0);
    weight += Math.ceil(Math.max(0, used || 0) / 50);
  }
  const rt = weight <= 0 ? 1 : Math.max(1, Math.ceil(weight / movePower));
  const pt = weight <= 0 ? 1 : Math.max(1, Math.ceil(2 * weight / movePower));
  const st = weight <= 0 ? 1 : Math.max(1, Math.ceil(10 * weight / movePower));
  return `${rt},${pt},${st}`;
}

function pv4OccupiedSet(tc, roomName, excludeKeys) {
  const set = new Set();
  for (const c of tc.creeps) {
    if (!c || c.spawning || !c.pos) continue;
    if (excludeKeys && excludeKeys.has(pv4KeyCreep(c))) continue;
    if (pv4CreepRoom(c) === roomName) set.add(c.pos.x + ',' + c.pos.y);
  }
  return set;
}

function executeTugStep(tug, passenger, desiredGoal, tc) {
  if (!tug || !passenger || !desiredGoal || !desiredGoal.pos) return {mode: 'none'};
  if (tug.spawning || passenger.spawning) return {mode: 'none'};
  const goalPos = desiredGoal.pos.pos || desiredGoal.pos;
  const goalRange = desiredGoal.range !== undefined ? desiredGoal.range : 1;
  if (sameRoomCheb(passenger.pos, goalPos) <= goalRange) return {mode: 'arrived'};
  const dist = sameRoomCheb(tug.pos, passenger.pos);
  if (dist > 1) {
    lockPullPair(null, passenger, tc);
    requestMoveTo(tug, passenger.pos, 1, tc);
    return {mode: 'approach'};
  }
  if ((tug.fatigue || 0) > 0) {
    lockPullPair(tug, passenger, tc);
    return {mode: 'fatigue'};
  }
  const roomName = pv4CreepRoom(tug);
  const nav = pv4RoomNavData(roomName, tc);
  const occ = pv4OccupiedSet(tc, roomName, new Set([pv4KeyCreep(tug)]));
  const isWalkable = (x, y) => (
    x >= 1 && y >= 1 && x <= 48 && y <= 48 &&
    !nav.srcSet.has(x + ',' + y) &&
    !nav.impassable.has(x + ',' + y) &&
    !(nav.terrain && nav.terrain.get(x, y) === pv4WallMask())
  );
  const tugMem = tug.memory || null;
  const tugPosKey = tug.pos.x + ',' + tug.pos.y;
  let stuck = 0;
  if (tugMem) {
    stuck = tugMem.tugLastPos === tugPosKey ? (tugMem.tugStuck || 0) + 1 : 0;
    tugMem.tugLastPos = tugPosKey;
    tugMem.tugStuck = stuck;
  }

  let nextPos = null;
  if (sameRoomCheb(tug.pos, goalPos) <= goalRange) {
    let bestScore = -Infinity;
    for (const [dx, dy] of PV4_DIRS) {
      const nx = tug.pos.x + dx;
      const ny = tug.pos.y + dy;
      if (nx === passenger.pos.x && ny === passenger.pos.y) continue;
      if (!isWalkable(nx, ny) || occ.has(nx + ',' + ny)) continue;
      const inGoal = sameRoomCheb({x: nx, y: ny, roomName}, goalPos) <= goalRange;
      const onRoad = nav.roadSet.has(nx + ',' + ny);
      const score = (inGoal ? 0 : 100) + (onRoad ? 15 : 0);
      if (score > bestScore) { bestScore = score; nextPos = {x: nx, y: ny, roomName}; }
    }
    if (!nextPos) nextPos = {x: passenger.pos.x, y: passenger.pos.y, roomName};
    registerPullPair(tug, passenger, nextPos, tc);
    return {mode: 'dock', nextPos, swap: nextPos.x === passenger.pos.x && nextPos.y === passenger.pos.y};
  }

  const tierKey = pv4PullTierKey(tug, passenger);
  const step = pv4NextStep(tug, goalPos, goalRange, tierKey, stuck >= 2);
  if (step && (step.x !== passenger.pos.x || step.y !== passenger.pos.y) && sameRoomCheb(tug.pos, step) === 1 && (stuck < 2 || !occ.has(step.x + ',' + step.y))) {
    nextPos = step;
  } else {
    const curD = sameRoomCheb(tug.pos, goalPos);
    const maxDelta = stuck >= 3 ? 1 : 0;
    let bestScore = -Infinity;
    for (const [dx, dy] of PV4_DIRS) {
      const nx = tug.pos.x + dx;
      const ny = tug.pos.y + dy;
      if (nx === passenger.pos.x && ny === passenger.pos.y) continue;
      if (!isWalkable(nx, ny) || occ.has(nx + ',' + ny)) continue;
      const nd = sameRoomCheb({x: nx, y: ny, roomName}, goalPos);
      if (nd > curD + maxDelta) continue;
      const score = (curD - nd) * 20 + (nav.roadSet.has(nx + ',' + ny) ? 5 : 0);
      if (score > bestScore) { bestScore = score; nextPos = {x: nx, y: ny, roomName}; }
    }
  }
  if (nextPos) {
    registerPullPair(tug, passenger, nextPos, tc);
    return {mode: 'pull', nextPos};
  }
  lockPullPair(tug, passenger, tc);
  return {mode: 'blocked'};
}

function spawnWithDirections(spawn, body, name, opts, targetPos, roomArg) {
  const sp = spawn && spawn.pos;
  const base = Object.assign({}, opts || {});
  if (sp && targetPos) {
    const tp = targetPos.pos || targetPos;
    const room = roomArg || spawn.room || pv4GetRoom(sp.roomName);
    const terrain = room && room.getTerrain ? room.getTerrain() : null;
    const blocked = new Set();
    const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
    const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
    const rampT = typeof STRUCTURE_RAMPART !== 'undefined' ? STRUCTURE_RAMPART : 'rampart';
    for (const s of pv4RoomStructs(room, sp.roomName || (room && room.name) || 'E1S1', 'structs')) {
      if (s.structureType !== roadT && s.structureType !== contT && !(s.structureType === rampT && s.my !== false)) {
        blocked.add(s.pos.x + ',' + s.pos.y);
      }
    }
    const dirs = [];
    for (const [dx, dy, code] of PV4_DIRS) {
      const nx = sp.x + dx;
      const ny = sp.y + dy;
      if (nx < 1 || ny < 1 || nx > 48 || ny > 48) continue;
      if ((terrain && terrain.get(nx, ny) === pv4WallMask()) || blocked.has(nx + ',' + ny)) continue;
      dirs.push({code, d: sameRoomCheb({x: nx, y: ny}, tp)});
    }
    dirs.sort((a, b) => (a.d - b.d) || (a.code - b.code));
    if (dirs.length) base.directions = dirs.map(o => o.code);
  }
  let res = spawn.spawnCreep(body, name, base);
  if (res === (typeof ERR_BUSY !== 'undefined' ? ERR_BUSY : -4) && base.directions) {
    const retry = Object.assign({}, base);
    delete retry.directions;
    res = spawn.spawnCreep(body, name, retry);
  }
  return res;
}

export {executeTugStep, pv4PullTierKey, spawnWithDirections};
