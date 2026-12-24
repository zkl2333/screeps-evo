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

/** 兼容旧调用入口；v3 实际孵化由 genome.js 的 decodeGenome 配方驱动。 */
function buildBodyForRole(role, energyCap, opts = {}) {
  if (role === 'reserver') return buildReserverBodyFromBudget(energyCap);
  const recipe = opts.recipe || {
    workBias: 0, carryBias: 0, moveBias: 0,
    spawnBudgetRatio: opts.spawnBudgetRatio ?? 1,
  };
  return buildBodyFromRecipe(role, Math.min(energyCap || 0, opts.maxBudget || 1800), recipe);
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

function moveByCrossRoomIntent(creep, intent, trafficCtx) {
  if (!intent || intent.mode === 'idle' || intent.mode === 'arrived') return false;
  const plainTarget = {x: intent.x, y: intent.y, roomName: intent.roomName};
  if (typeof requestMoveTo === 'function') return requestMoveTo(creep, plainTarget, intent.range, trafficCtx);
  if (typeof RoomPosition === 'undefined') return false;
  creep.moveTo(new RoomPosition(intent.x, intent.y, intent.roomName), {range: intent.range, reusePath: 5, ignoreCreeps: true});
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

function findExtensionPos(room, spawn, occupied, opts = {}) {
  return findScoredExtensionPos(room, spawn, occupied, opts);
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
      if (!isContainerSpotSafe(room, x, y, occupied)) continue;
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
      if (!isContainerSpotSafe(room, x, y, occupied)) continue;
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

function placeTrunkRoadSites(room, roadPlan, existingRoads, existingSites, maxPerAction = 4, maxTotalSites = 22, blockedSet = null) {
  const plan = Array.isArray(roadPlan) ? roadPlan : [];
  const builtSet = new Set();
  for (let i = 0; i < existingRoads.length; i++) builtSet.add(tileKey(existingRoads[i].pos.x, existingRoads[i].pos.y));
  const siteSet = new Set();
  for (let i = 0; i < existingSites.length; i++) siteSet.add(tileKey(existingSites[i].pos.x, existingSites[i].pos.y));

  let builtOnPlan = 0;
  for (let i = 0; i < plan.length; i++) if (builtSet.has(tileKey(plan[i].x, plan[i].y))) builtOnPlan++;

  let placed = 0;
  let totalSites = existingSites.length;
  for (let i = 0; i < plan.length && placed < maxPerAction && totalSites < maxTotalSites; i++) {
    const p = plan[i];
    const k = tileKey(p.x, p.y);
    if (builtSet.has(k) || siteSet.has(k) || (blockedSet && blockedSet.has(k))) continue;
    if (room.createConstructionSite(p.x, p.y, STRUCTURE_ROAD) === OK) {
      siteSet.add(k);
      placed++;
      totalSites++;
    }
  }
  return {placed, builtOnPlan};
}

function buildRoadBlockSet(roads, sites, allStructures) {
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const set = new Set();
  for (const r of roads || []) set.add(tileKey(r.pos.x, r.pos.y));
  for (const s of sites || []) set.add(tileKey(s.pos.x, s.pos.y));
  for (const s of allStructures || []) if (s.structureType !== roadT) set.add(tileKey(s.pos.x, s.pos.y));
  return set;
}

function hasRemainingTrunkRoad(roadPlan, blockSet) {
  if (!Array.isArray(roadPlan)) return false;
  for (const p of roadPlan) if (!blockSet || !blockSet.has(tileKey(p.x, p.y))) return true;
  return false;
}

function cleanStaleZeroSites(sites, mem, now, builderCount) {
  if (!mem.siteZeroSince || typeof mem.siteZeroSince !== 'object') mem.siteZeroSince = {};
  const alive = new Set(), removedRefs = [];
  const list = sites || [];
  for (const st of list) {
    const key = st.id || ('k' + st.pos.x + '_' + st.pos.y);
    alive.add(key);
    if ((st.progress || 0) > 0) { delete mem.siteZeroSince[key]; continue; }
    if (mem.siteZeroSince[key] === undefined) { mem.siteZeroSince[key] = now; continue; }
    if (now - mem.siteZeroSince[key] >= 1200 && ((builderCount || 0) === 0 || list.length >= 24)) {
      if (typeof st.remove === 'function') st.remove();
      delete mem.siteZeroSince[key];
      removedRefs.push(st);
    }
  }
  for (const st of removedRefs) { const idx = list.indexOf(st); if (idx >= 0) list.splice(idx, 1); }
  const removed = removedRefs.length;
  for (const k of Object.keys(mem.siteZeroSince)) if (!alive.has(k)) delete mem.siteZeroSince[k];
  return removed;
}

function pickSpawnTargetPos(role, remoteRoomName, room, spawn, sources, sites, ctrl) {
  const sp = spawn.pos;
  const d = (p) => Math.max(Math.abs(p.x - sp.x), Math.abs(p.y - sp.y));
  if (role === 'harvester' || role === 'hauler') {
    const s = (sources || [])[0];
    return s ? {x: s.pos.x, y: s.pos.y, roomName: room.name} : sp;
  }
  if (role === 'upgrader') return ctrl && ctrl.pos ? ctrl.pos : sp;
  if (role === 'builder') {
    let best = null;
    for (const s of (sites || [])) if (!best || d(s.pos) < d(best)) best = s.pos;
    return best || sp;
  }
  if (remoteRoomName && typeof room.findExitTo === 'function') {
    const dir = room.findExitTo(remoteRoomName);
    if (dir >= 0) {
      const tiles = room.find(dir) || [];
      let best = null, bestD = Infinity;
      for (const t of tiles) { const dd = d(t.pos || t); if (dd < bestD) { bestD = dd; best = t.pos || t; } }
      if (best) return {x: best.x, y: best.y, roomName: room.name};
    }
  }
  return sp;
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

function executeInfraAction(action, ctx) {
  const {room, spawn, ctrl, sources, allStructures, sites, roads, sourceContainers, mem, policy, rcl, energyAvail, energyCap, now, cfg} = ctx;
  const occ = new Set();
  if (spawn) occ.add(tileKey(spawn.pos.x, spawn.pos.y));
  for (const s of allStructures) if (s.structureType !== STRUCTURE_ROAD) occ.add(tileKey(s.pos.x, s.pos.y));
  for (const s of sites) occ.add(tileKey(s.pos.x, s.pos.y));
  if (ctrl) occ.add(tileKey(ctrl.pos.x, ctrl.pos.y));
  for (const s of sources) occ.add(tileKey(s.pos.x, s.pos.y));
  const ev = obj => { if (cfg.record) console.log('R_EVT:' + JSON.stringify(obj)); };
  const logBase = {t: now, l: rcl, e: energyAvail, c: energyCap};
  if (action === 7) {
    const pos = findExtensionPos(room, spawn, occ, {weights: policy.placement, sources, ctrl, activeRemoteNames: mem.remotes.map(e => e.name)});
    mem.nextExtTry = now + (pos ? 5 : 50);
    if (pos && room.createConstructionSite(pos.x, pos.y, STRUCTURE_EXTENSION) === OK) {
      mem.extPlaced++;
      mem.spawnsByAction[7]++;
      ev({...logBase, k: 'ext', a: 7, x: pos.x, y: pos.y, n: ctx.extCount + ctx.extSiteCount + 1});
    }
  } else if (action === 8) {
    let placed = false;
    for (let i = 0; i < sources.length; i++) {
      const src = sources[i];
      if (sourceContainers.some(c => c.pos.getRangeTo(src) <= 1) || sites.some(st => st.structureType === STRUCTURE_CONTAINER && st.pos.getRangeTo(src) <= 1)) continue;
      const pos = findSourceContainerPos(room, src, spawn, occ);
      if (pos && room.createConstructionSite(pos.x, pos.y, STRUCTURE_CONTAINER) === OK) {
        mem.contPlaced = (mem.contPlaced || 0) + 1;
        mem.spawnsByAction[8]++;
        placed = true;
        ev({...logBase, k: 'cont', a: 8, x: pos.x, y: pos.y});
        break;
      }
    }
    mem.nextContTry = placed ? 0 : now + 50;
  } else if (action === 9) {
    const blockSet = buildRoadBlockSet(roads, sites, allStructures);
    const res = placeTrunkRoadSites(room, mem.roadPlan, roads, sites, ctx.roadBatch, ctx.roadMaxSites || 22, blockSet);
    if (res.placed > 0) {
      mem.roadsPlaced = (mem.roadsPlaced || 0) + res.placed;
      mem.spawnsByAction[9]++;
      ev({...logBase, k: 'road', a: 9, n: res.placed});
    }
  } else if (action === 10) {
    const isU = rcl < 4 && ctrl && !ctx.upgradeContainer && !ctx.upgradeContainerSite;
    const pos = isU ? findUpgradeContainerPos(room, ctrl, spawn, occ) : (!ctx.storage && !ctx.storageSite ? findStoragePos(room, spawn, occ) : null);
    const type = isU ? STRUCTURE_CONTAINER : STRUCTURE_STORAGE;
    if (pos && (isU || isContainerSpotSafe(room, pos.x, pos.y, occ)) && room.createConstructionSite(pos.x, pos.y, type) === OK) {
      if (isU) mem.contPlaced = (mem.contPlaced || 0) + 1; else mem.storagePlaced = (mem.storagePlaced || 0) + 1;
      mem.spawnsByAction[10]++;
      mem.nextUcTry = 0;
      ev({...logBase, k: isU ? 'ucont' : 'storage', a: 10, x: pos.x, y: pos.y});
    } else mem.nextUcTry = now + 50;
  } else if (action === 11) {
    const activated = activateNextRemote(room.name, mem, ctx.maxRemotes);
    if (activated) {
      mem.spawnsByAction[11]++;
      ev({...logBase, k: 'remote', a: 11, rm: activated});
    } else mem.nextRemoteTry = now + 200;
  }
}

export {
  executeInfraAction,
  clamp01,
  tileKey,
  bodyCost,
  buildBodyForRole,
  buildRoadBlockSet,
  cleanStaleZeroSites,
  hasRemainingTrunkRoad,
  pickSpawnTargetPos,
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
