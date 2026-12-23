/**
 * v2 几何选址、主干路规划、外矿状态与跨房防抖导航（纯 JS 零运行时外部依赖）
 */
const V2_PART_COST = {work: 100, carry: 50, move: 50, claim: 600};
const V2_EXIT_KEYS = ['1', '3', '5', '7']; // TOP, RIGHT, BOTTOM, LEFT

function clamp01(v) {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function tileKey(x, y) {
  return (y << 6) | x;
}

function bodyCost(body) {
  let total = 0;
  for (let i = 0; i < body.length; i++) total += V2_PART_COST[body[i]] || 0;
  return total;
}

/**
 * 按角色与可用能量构造大号身体（预算上限 1,800，零件上限 50）。
 * 全部使用 Screeps 标准小写字符串零件常量，兼容无全局环境的纯单测。
 */
function buildBodyForRole(role, energyCap, opts = {}) {
  const budget = Math.min(energyCap || 0, opts.maxBudget || 1800);
  if (role === 'reserver') {
    if (budget < 650) return null;
    const pairs = Math.min(25, Math.floor(budget / 650));
    const body = [];
    for (let i = 0; i < pairs; i++) body.push('claim');
    for (let i = 0; i < pairs; i++) body.push('move');
    return body;
  }

  if (role === 'remoteHauler') {
    if (budget < 100) return null;
    const pairs = Math.min(25, Math.floor(budget / 100));
    const body = [];
    for (let i = 0; i < pairs; i++) body.push('carry');
    for (let i = 0; i < pairs; i++) body.push('move');
    return body;
  }

  if (role === 'remoteHarvester') {
    if (budget < 200) return null;
    if (budget < 300) return ['work', 'carry', 'move'];
    let work = 1;
    let carry = 1;
    let move = 1;
    let left = budget - 200;
    while (work < 6 && left >= 150 && work + carry + move + 2 <= 50) {
      work++;
      move++;
      left -= 150;
    }
    if (carry < 2 && left >= 100 && work + carry + move + 2 <= 50) {
      carry++;
      move++;
      left -= 100;
    }
    if (work < 6 && left >= 100 && work + carry + move + 1 <= 50) {
      work++;
      left -= 100;
    }
    const body = [];
    for (let i = 0; i < work; i++) body.push('work');
    for (let i = 0; i < carry; i++) body.push('carry');
    for (let i = 0; i < move; i++) body.push('move');
    return body;
  }

  if (role === 'harvester' && opts.hasSourceContainer && budget >= 400) {
    let work = 2;
    let carry = 1;
    let move = 1;
    let left = budget - 300;
    // Grow toward 5-6 WORK static miner with enough MOVE to reach container promptly
    while (work < 6 && left >= 100 && work + carry + move + 1 <= 50) {
      work++;
      left -= 100;
      if (move < Math.ceil((work + carry) / 2) && left >= 50 && work + carry + move + 1 <= 50) {
        move++;
        left -= 50;
      }
    }
    while (move < Math.ceil((work + carry) / 2) && left >= 50 && work + carry + move + 1 <= 50) {
      move++;
      left -= 50;
    }
    if (left >= 50 && work + carry + move + 1 <= 50) {
      carry++;
      left -= 50;
    }
    const body = [];
    for (let i = 0; i < work; i++) body.push('work');
    for (let i = 0; i < carry; i++) body.push('carry');
    for (let i = 0; i < move; i++) body.push('move');
    return body;
  }

  // Balanced big body for upgrader / non-container harvester (budget up to 1,800)
  if (budget < 200) return null;
  const body = ['work', 'carry', 'move'];
  let left = budget - 200;
  const seq = ['work', 'move', 'carry', 'move'];
  let idx = 0;
  while (body.length < 50) {
    const part = seq[idx % 4];
    const cost = V2_PART_COST[part];
    if (left >= cost) {
      body.push(part);
      left -= cost;
      idx++;
    } else if (part === 'work' && left >= 50) {
      body.push('move');
      left -= 50;
      break;
    } else {
      break;
    }
  }
  return body;
}

function shouldAvoidBorderBounce(pos, targetRoomName) {
  if (!pos || !targetRoomName) return false;
  return pos.roomName === targetRoomName && (pos.x <= 0 || pos.x >= 49 || pos.y <= 0 || pos.y >= 49);
}

/**
 * 纯函数跨房移动意图计算：防止无视野空指针与 x=0/49、y=0/49 边界来回抖动。
 */
function resolveCrossRoomIntent(creepPos, targetRoomName, targetCoord, desiredRange = 1) {
  if (!creepPos || !targetRoomName) {
    return {mode: 'idle'};
  }
  if (creepPos.roomName !== targetRoomName) {
    return {mode: 'travel_room', roomName: targetRoomName, x: 25, y: 25, range: 20};
  }
  if (shouldAvoidBorderBounce(creepPos, targetRoomName)) {
    const nx = creepPos.x <= 0 ? 1 : (creepPos.x >= 49 ? 48 : creepPos.x);
    const ny = creepPos.y <= 0 ? 1 : (creepPos.y >= 49 ? 48 : creepPos.y);
    return {mode: 'enter_inward', roomName: targetRoomName, x: nx, y: ny, range: 0};
  }
  if (!targetCoord || typeof targetCoord.x !== 'number' || typeof targetCoord.y !== 'number') {
    return {mode: 'approach_target', roomName: targetRoomName, x: 25, y: 25, range: 15};
  }
  const dist = Math.max(Math.abs(creepPos.x - targetCoord.x), Math.abs(creepPos.y - targetCoord.y));
  if (dist <= desiredRange) {
    return {mode: 'arrived', roomName: targetRoomName, x: targetCoord.x, y: targetCoord.y, range: desiredRange};
  }
  return {mode: 'approach_target', roomName: targetRoomName, x: targetCoord.x, y: targetCoord.y, range: desiredRange};
}

function moveByCrossRoomIntent(creep, intent) {
  if (!intent || intent.mode === 'idle' || intent.mode === 'arrived') return false;
  const targetPos = new RoomPosition(intent.x, intent.y, intent.roomName);
  if (intent.mode === 'enter_inward') {
    creep.moveTo(targetPos, {range: 0, reusePath: 0, ignoreCreeps: true});
    return true;
  }
  if (intent.mode === 'travel_room') {
    creep.moveTo(targetPos, {range: intent.range, reusePath: 15, ignoreCreeps: true});
    return true;
  }
  creep.moveTo(targetPos, {range: intent.range, reusePath: 10, ignoreCreeps: false});
  return true;
}

function computeSwampRatio(room) {
  const terrain = room.getTerrain();
  let swamps = 0;
  for (let y = 0; y < 50; y++) {
    for (let x = 0; x < 50; x++) {
      if (terrain.get(x, y) === TERRAIN_MASK_SWAMP) swamps++;
    }
  }
  return clamp01(swamps / 2500);
}

function findExtensionPos(room, spawn, occupied) {
  const terrain = room.getTerrain();
  const sx = spawn.pos.x;
  const sy = spawn.pos.y;
  const parity = (sx + sy) & 1;
  for (let r = 2; r <= 12; r++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
        const x = sx + dx;
        const y = sy + dy;
        if (x < 2 || x > 47 || y < 2 || y > 47) continue;
        if (((x + y) & 1) !== parity) continue;
        if (terrain.get(x, y) === TERRAIN_MASK_WALL) continue;
        if (occupied.has(tileKey(x, y))) continue;
        return {x, y};
      }
    }
  }
  return null;
}

function findSourceContainerPos(room, source, spawn, occupied) {
  const terrain = room.getTerrain();
  let best = null;
  let bestDist = Infinity;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0) continue;
      const x = source.pos.x + dx;
      const y = source.pos.y + dy;
      if (x < 1 || x > 48 || y < 1 || y > 48) continue;
      if (terrain.get(x, y) === TERRAIN_MASK_WALL) continue;
      if (occupied && occupied.has(tileKey(x, y))) continue;
      const dist = spawn ? Math.hypot(x - spawn.pos.x, y - spawn.pos.y) : 0;
      if (dist < bestDist) {
        bestDist = dist;
        best = {x, y};
      }
    }
  }
  return best;
}

function findUpgradeContainerPos(room, ctrl, spawn, occupied) {
  const terrain = room.getTerrain();
  let best = null;
  let bestDist = Infinity;
  for (let dy = -3; dy <= 3; dy++) {
    for (let dx = -3; dx <= 3; dx++) {
      const r = Math.max(Math.abs(dx), Math.abs(dy));
      if (r < 2 || r > 3) continue;
      const x = ctrl.pos.x + dx;
      const y = ctrl.pos.y + dy;
      if (x < 1 || x > 48 || y < 1 || y > 48) continue;
      if (terrain.get(x, y) === TERRAIN_MASK_WALL) continue;
      if (occupied && occupied.has(tileKey(x, y))) continue;
      const dist = spawn ? Math.hypot(x - spawn.pos.x, y - spawn.pos.y) : r;
      if (dist < bestDist) {
        bestDist = dist;
        best = {x, y};
      }
    }
  }
  return best;
}

function findStoragePos(room, spawn, occupied) {
  const terrain = room.getTerrain();
  let best = null;
  let bestScore = -Infinity;
  for (let r = 2; r <= 6; r++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
        const x = spawn.pos.x + dx;
        const y = spawn.pos.y + dy;
        if (x < 2 || x > 47 || y < 2 || y > 47) continue;
        if (terrain.get(x, y) === TERRAIN_MASK_WALL) continue;
        if (occupied && occupied.has(tileKey(x, y))) continue;
        let openAdj = 0;
        for (let oy = -1; oy <= 1; oy++) {
          for (let ox = -1; ox <= 1; ox++) {
            if (ox === 0 && oy === 0) continue;
            if (terrain.get(x + ox, y + oy) !== TERRAIN_MASK_WALL) openAdj++;
          }
        }
        const score = openAdj * 4 - r;
        if (score > bestScore) {
          bestScore = score;
          best = {x, y};
        }
      }
    }
  }
  return best;
}

function planTrunkRoads(room, spawn, ctrl, sources, remotes) {
  if (!spawn || !room) return [];
  const blocked = new Set();
  blocked.add(tileKey(spawn.pos.x, spawn.pos.y));
  if (ctrl) blocked.add(tileKey(ctrl.pos.x, ctrl.pos.y));
  for (let i = 0; i < sources.length; i++) blocked.add(tileKey(sources[i].pos.x, sources[i].pos.y));

  const seen = new Set();
  const plan = [];
  const roomName = room.name;

  const opts = {
    plainCost: 2,
    swampCost: 5,
    maxRooms: 1,
    roomCallback: (rName) => {
      if (rName !== roomName) return false;
      const cm = new PathFinder.CostMatrix();
      const structs = room.find(FIND_STRUCTURES);
      for (let i = 0; i < structs.length; i++) {
        const s = structs[i];
        if (s.structureType === STRUCTURE_ROAD) {
          cm.set(s.pos.x, s.pos.y, 1);
        } else if (s.structureType !== STRUCTURE_CONTAINER && s.structureType !== STRUCTURE_RAMPART) {
          cm.set(s.pos.x, s.pos.y, 255);
        }
      }
      return cm;
    },
  };

  function addPath(goal, range) {
    const res = PathFinder.search(spawn.pos, {pos: goal, range}, opts);
    if (!res || !Array.isArray(res.path)) return;
    for (let i = 0; i < res.path.length; i++) {
      const p = res.path[i];
      if (p.roomName !== roomName) continue;
      if (p.x <= 0 || p.x >= 49 || p.y <= 0 || p.y >= 49) continue;
      const k = tileKey(p.x, p.y);
      if (blocked.has(k) || seen.has(k)) continue;
      seen.add(k);
      plan.push({x: p.x, y: p.y});
    }
  }

  for (let i = 0; i < sources.length; i++) {
    addPath(sources[i].pos, 1);
  }
  if (ctrl) {
    addPath(ctrl.pos, 2);
  }
  if (Array.isArray(remotes)) {
    for (let i = 0; i < remotes.length; i++) {
      const rName = remotes[i].name;
      if (!rName || rName === roomName) continue;
      const exitDir = room.findExitTo(rName);
      if (exitDir < 0) continue;
      const exitTiles = room.find(exitDir);
      if (!exitTiles || exitTiles.length === 0) continue;
      let nearest = exitTiles[0];
      let bestDist = Infinity;
      for (let j = 0; j < exitTiles.length; j++) {
        const d = spawn.pos.getRangeTo(exitTiles[j]);
        if (d < bestDist) {
          bestDist = d;
          nearest = exitTiles[j];
        }
      }
      addPath(nearest, 1);
    }
  }
  return plan;
}

function placeTrunkRoadSites(room, roadPlan, existingRoads, existingSites, maxPerAction = 4, maxTotalSites = 20) {
  const builtSet = new Set();
  for (let i = 0; i < existingRoads.length; i++) {
    builtSet.add(tileKey(existingRoads[i].pos.x, existingRoads[i].pos.y));
  }
  const siteSet = new Set();
  for (let i = 0; i < existingSites.length; i++) {
    siteSet.add(tileKey(existingSites[i].pos.x, existingSites[i].pos.y));
  }

  let builtOnPlan = 0;
  for (let i = 0; i < roadPlan.length; i++) {
    if (builtSet.has(tileKey(roadPlan[i].x, roadPlan[i].y))) builtOnPlan++;
  }

  let placed = 0;
  let totalSites = existingSites.length;
  for (let i = 0; i < roadPlan.length && placed < maxPerAction && totalSites < maxTotalSites; i++) {
    const p = roadPlan[i];
    const k = tileKey(p.x, p.y);
    if (builtSet.has(k) || siteSet.has(k)) continue;
    const res = room.createConstructionSite(p.x, p.y, STRUCTURE_ROAD);
    if (res === OK) {
      siteSet.add(k);
      placed++;
      totalSites++;
    }
  }
  return {placed, builtOnPlan};
}

function isHighwayRoom(roomName) {
  const m = /^[WE](\d+)[NS](\d+)$/.exec(roomName || '');
  if (!m) return false;
  const x = Number(m[1]);
  const y = Number(m[2]);
  return x % 10 === 0 || y % 10 === 0;
}

function getOrderedExits(homeRoomName) {
  if (!homeRoomName || !Game.map || typeof Game.map.describeExits !== 'function') return [];
  const exits = Game.map.describeExits(homeRoomName);
  if (!exits) return [];
  const regular = [];
  for (let i = 0; i < V2_EXIT_KEYS.length; i++) {
    const name = exits[V2_EXIT_KEYS[i]];
    if (name && !isHighwayRoom(name) && regular.indexOf(name) === -1) regular.push(name);
  }
  return regular;
}

function activateNextRemote(homeRoomName, mem, maxRemotes = 4) {
  if (!mem.remotes) mem.remotes = [];
  if (mem.remotes.length >= maxRemotes) return null;
  const exits = getOrderedExits(homeRoomName);
  for (let i = 0; i < exits.length; i++) {
    const name = exits[i];
    let exists = false;
    for (let j = 0; j < mem.remotes.length; j++) {
      if (mem.remotes[j].name === name) {
        exists = true;
        break;
      }
    }
    if (!exists) {
      mem.remotes.push({name, sources: [], ctrlPos: null, seen: false, lastSeen: 0});
      return name;
    }
  }
  return null;
}

function recordRemoteVision(remoteRoom, remoteEntry, tick) {
  if (!remoteRoom || !remoteEntry) return;
  const sources = remoteRoom.find(FIND_SOURCES) || [];
  remoteEntry.sources = sources.map(s => ({id: s.id, x: s.pos.x, y: s.pos.y}));
  remoteEntry.ctrlPos = remoteRoom.controller
    ? {x: remoteRoom.controller.pos.x, y: remoteRoom.controller.pos.y}
    : null;
  remoteEntry.seen = true;
  remoteEntry.lastSeen = tick;
}

function computeDamagedRatio(rooms) {
  let total = 0;
  let damaged = 0;
  for (let r = 0; r < rooms.length; r++) {
    const room = rooms[r];
    if (!room) continue;
    const structs = room.find(FIND_STRUCTURES);
    for (let i = 0; i < structs.length; i++) {
      const s = structs[i];
      if (s.structureType !== STRUCTURE_CONTAINER && s.structureType !== STRUCTURE_ROAD) continue;
      if (!s.hitsMax) continue;
      total++;
      if (s.hits < s.hitsMax * 0.5) damaged++;
    }
  }
  return total > 0 ? clamp01(damaged / total) : 0;
}

export {
  clamp01,
  tileKey,
  bodyCost,
  buildBodyForRole,
  shouldAvoidBorderBounce,
  resolveCrossRoomIntent,
  moveByCrossRoomIntent,
  computeSwampRatio,
  findExtensionPos,
  findSourceContainerPos,
  findUpgradeContainerPos,
  findStoragePos,
  planTrunkRoads,
  placeTrunkRoadSites,
  isHighwayRoom,
  getOrderedExits,
  activateNextRemote,
  recordRemoteVision,
  computeDamagedRatio,
};
