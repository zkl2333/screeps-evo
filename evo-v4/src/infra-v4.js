/**
 * evo-v4 spatial-field construction placement, focused completion caps,
 * stale-site cleanup, and cross-room foot-traffic heat-map road laying.
 * Zero hardcoded blueprint positions, zero role concepts, zero cross-game state.
 */
import {scoreSpatialField} from './genome-v4.js';
import {pv4WallMask} from './physics-v4.js';
import {makeSafetyChecker} from './safety-v4.js';
import {sameRoomCheb} from './world-v4.js';

function infPosKey(x, y) { return x + ',' + y; }

function infIsNearAny(pos, list, range) {
  for (let i = 0; i < list.length; i++) {
    if (sameRoomCheb(pos, list[i].pos || list[i]) <= range) return true;
  }
  return false;
}

function infNearestDist(x, y, list, fallback) {
  if (!list || list.length === 0) return fallback;
  let best = Infinity;
  for (let i = 0; i < list.length; i++) {
    const p = list[i].pos || list[i];
    const d = Math.max(Math.abs(x - p.x), Math.abs(y - p.y));
    if (d < best) best = d;
  }
  return Number.isFinite(best) ? best : fallback;
}

function recordHeatMap(heatObj, creeps, excludedSet, fatigueRoadWeight) {
  if (!heatObj || !Array.isArray(creeps)) return 0;
  let updated = 0;
  for (let i = 0; i < creeps.length; i++) {
    const c = creeps[i];
    if (!c || c.spawning || !c.pos) continue;
    const x = c.pos.x;
    const y = c.pos.y;
    if (x <= 0 || x >= 49 || y <= 0 || y >= 49) continue;
    const k = infPosKey(x, y);
    if (excludedSet && excludedSet.has(k)) continue;
    const inc = 1 + (fatigueRoadWeight || 0) * ((c.fatigue || 0) > 0 ? 2 : 0);
    heatObj[k] = Number(((heatObj[k] || 0) + inc).toFixed(3));
    updated++;
  }
  return updated;
}

function recordHeatMapByRoom(heatByRoom, creeps, excludedByRoom, fatigueRoadWeight) {
  if (!heatByRoom || !Array.isArray(creeps)) return 0;
  const byRoom = {};
  for (let i = 0; i < creeps.length; i++) {
    const c = creeps[i];
    if (!c || c.spawning || !c.pos || !c.pos.roomName) continue;
    const rn = c.pos.roomName;
    if (!byRoom[rn]) byRoom[rn] = [];
    byRoom[rn].push(c);
  }
  let total = 0;
  for (const rn of Object.keys(byRoom)) {
    if (!heatByRoom[rn] || typeof heatByRoom[rn] !== 'object') heatByRoom[rn] = {};
    const excl = excludedByRoom && excludedByRoom[rn] ? excludedByRoom[rn] : null;
    total += recordHeatMap(heatByRoom[rn], byRoom[rn], excl, fatigueRoadWeight);
  }
  return total;
}

function computeSpatialFeatures(x, y, ctx) {
  const spawnPos = ctx.spawn.pos;
  const distSpawn = Math.max(Math.abs(x - spawnPos.x), Math.abs(y - spawnPos.y));
  const distSrc = infNearestDist(x, y, ctx.sources, 25);
  const distCtrl = ctx.ctrl ? Math.max(Math.abs(x - ctx.ctrl.pos.x), Math.abs(y - ctx.ctrl.pos.y)) : 25;
  const distCont = infNearestDist(x, y, ctx.contAndStorage, 8);
  const parityMatch = ((x + y) & 1) === ((spawnPos.x + spawnPos.y) & 1) ? 1 : 0;
  const isSwamp = ctx.isSwamp ? (ctx.isSwamp(x, y) ? 1 : 0) : 0;
  return [
    -distSpawn / 25,
    -distSrc / 25,
    distSrc === 1 ? 1 : 0,
    -distCtrl / 25,
    distCtrl <= 3 ? 1 : 0,
    Math.min(1, distCont / 8),
    parityMatch - isSwamp * 0.5,
  ];
}

function selectSpatialPlacement(kind, fieldWeights, ctx) {
  if (!ctx || !ctx.spawn || !ctx.spawn.pos) return null;
  const isWall = ctx.isWall || (() => false);
  const occupied = ctx.occupied || new Set();
  const siteBlocked = ctx.siteBlocked || occupied;
  const reqAdj = ctx.requireAdjTo || null;
  const deadSites = ctx.deadSites || null;
  const now = ctx.now !== undefined ? ctx.now : 0;
  const roomName = ctx.roomName || (ctx.spawn.pos && ctx.spawn.pos.roomName) || '';
  const checker = makeSafetyChecker({
    width: 50, height: 50, isWall, occupied,
    spawn: ctx.spawn, sources: ctx.sources || [], exitTiles: ctx.exitTiles || [],
  });
  const candidates = [];
  for (let y = 3; y <= 46; y++) {
    for (let x = 3; x <= 46; x++) {
      if (reqAdj && sameRoomCheb({x, y}, reqAdj) !== 1) continue;
      if (kind === 'container') {
        const nearSrc = ctx.sources && infIsNearAny({x, y}, ctx.sources, 1);
        const nearCtrl = ctx.ctrl && ctx.ctrl.my && sameRoomCheb({x, y}, ctx.ctrl.pos) <= 3;
        if (!nearSrc && !nearCtrl) continue;
      }
      if (deadSites && roomName && (deadSites[`${roomName}:${x},${y}`] || 0) > now) continue;
      const k = infPosKey(x, y);
      if (isWall(x, y) || siteBlocked.has(k)) continue;
      if (ctx.sources && infIsNearAny({x, y}, ctx.sources, 0)) continue;
      if (ctx.ctrl && sameRoomCheb({x, y}, ctx.ctrl.pos) === 0) continue;
      if (sameRoomCheb({x, y}, ctx.spawn.pos) === 0) continue;
      const score = scoreSpatialField(fieldWeights, computeSpatialFeatures(x, y, ctx));
      candidates.push({x, y, score});
    }
  }
  candidates.sort((a, b) => (b.score - a.score) || (a.x - b.x) || (a.y - b.y));
  for (let i = 0; i < candidates.length; i++) {
    if (checker({x: candidates[i].x, y: candidates[i].y})) {
      return {x: candidates[i].x, y: candidates[i].y, score: candidates[i].score, kind};
    }
  }
  return null;
}

function selectHeatRoadTiles(heatObj, ctx, threshold = 6, maxCount = 2) {
  if (!heatObj) return [];
  const minHeat = Math.max(6, threshold || 6);
  const isWall = ctx.isWall || (() => false);
  const excluded = ctx.excludedSet || new Set();
  const blocked = ctx.roadBlockedSet || new Set();
  const items = [];
  const keys = Object.keys(heatObj);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    const h = heatObj[k] || 0;
    if (h < minHeat || excluded.has(k) || blocked.has(k)) continue;
    const comma = k.indexOf(',');
    if (comma === -1) continue;
    const x = Number(k.slice(0, comma));
    const y = Number(k.slice(comma + 1));
    if (!Number.isInteger(x) || !Number.isInteger(y) || x <= 0 || x >= 49 || y <= 0 || y >= 49) continue;
    if (isWall(x, y)) continue;
    items.push({x, y, heat: h});
  }
  items.sort((a, b) => (b.heat - a.heat) || (a.x - b.x) || (a.y - b.y));
  return items.slice(0, Math.max(0, maxCount));
}

function cleanupStaleSites(allSites, mem, now, staleTicks = 1500) {
  if (!mem.siteProg || typeof mem.siteProg !== 'object') mem.siteProg = {};
  if (!mem.deadSites || typeof mem.deadSites !== 'object') mem.deadSites = {};
  for (const dk of Object.keys(mem.deadSites)) {
    if ((mem.deadSites[dk] || 0) <= now) delete mem.deadSites[dk];
  }
  const progMap = mem.siteProg;
  const alive = new Set();
  const kept = [];
  let removed = 0;
  for (let i = 0; i < allSites.length; i++) {
    const si = allSites[i];
    if (!si) continue;
    const id = si.id;
    const p = si.progress || 0;
    const prev = id ? progMap[id] : null;
    if (!prev || prev.p !== p) {
      if (id) progMap[id] = {p, t: now};
      alive.add(id);
      kept.push(si);
      continue;
    }
    if (now - prev.t >= staleTicks) {
      const rn = (si.pos && si.pos.roomName) || (si.room && si.room.name) || mem.roomName || '';
      if (si.pos && rn) mem.deadSites[`${rn}:${si.pos.x},${si.pos.y}`] = now + 4000;
      if (typeof si.remove === 'function') si.remove();
      if (id) delete progMap[id];
      removed++;
      continue;
    }
    alive.add(id);
    kept.push(si);
  }
  for (const id of Object.keys(progMap)) {
    if (!alive.has(id)) delete progMap[id];
  }
  return {kept, removed};
}

function infScanRoomState(structs, sites) {
  const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const rampT = typeof STRUCTURE_RAMPART !== 'undefined' ? STRUCTURE_RAMPART : 'rampart';
  let extCount = 0, contCount = 0, storCount = 0;
  const occupied = new Set(), siteBlocked = new Set(), roadBlockedSet = new Set();
  const contAndStorage = [];
  for (const s of structs) {
    const k = infPosKey(s.pos.x, s.pos.y);
    if (s.structureType === extT) extCount++;
    else if (s.structureType === contT) { contCount++; contAndStorage.push(s); }
    else if (s.structureType === storT) { storCount++; contAndStorage.push(s); }
    if (s.structureType === roadT) roadBlockedSet.add(k);
    else if (s.structureType !== contT && !(s.structureType === rampT && s.my !== false)) {
      occupied.add(k); siteBlocked.add(k); roadBlockedSet.add(k);
    } else siteBlocked.add(k);
  }
  for (const st of sites) {
    const k = infPosKey(st.pos.x, st.pos.y);
    if (st.structureType === extT) extCount++;
    else if (st.structureType === contT) { contCount++; contAndStorage.push(st); }
    else if (st.structureType === storT) { storCount++; contAndStorage.push(st); }
    if (st.structureType === roadT) roadBlockedSet.add(k);
    else if (st.structureType !== contT) {
      occupied.add(k); siteBlocked.add(k); roadBlockedSet.add(k);
    } else siteBlocked.add(k);
  }
  return {extCount, contCount, storCount, occupied, siteBlocked, roadBlockedSet, contAndStorage};
}

function infExitTiles(room) {
  return (typeof FIND_EXIT !== 'undefined' && typeof room.find === 'function')
    ? (room.find(FIND_EXIT) || []).map(e => ({x: e.pos ? e.pos.x : e.x, y: e.pos ? e.pos.y : e.y}))
    : [];
}

function runInfraStep(room, spawn, sources, ctrl, structs, sites, genome, mem, heatExcludedByRoom, remoteInfos = []) {
  if (!room || !spawn || !ctrl) return {action: 'skip', placed: 0};
  const rcl = ctrl.level || 1;
  if (rcl < 2) return {action: 'skip', placed: 0};
  const now = typeof Game !== 'undefined' && Game && typeof Game.time === 'number' ? Game.time : 0;
  const allSitesInput = sites.slice();
  for (const ri of remoteInfos) for (const si of ri.sites || []) allSitesInput.push(si);
  const {kept} = cleanupStaleSites(allSitesInput, mem, now, 1500);
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const okCode = typeof OK !== 'undefined' ? OK : 0;
  const wallMask = pv4WallMask();
  const swampMask = typeof TERRAIN_MASK_SWAMP !== 'undefined' ? TERRAIN_MASK_SWAMP : 2;
  const ctrlLimits = typeof CONTROLLER_STRUCTURES !== 'undefined' ? CONTROLLER_STRUCTURES : null;
  const limitOf = (type, fb) => (ctrlLimits && ctrlLimits[type] && ctrlLimits[type][rcl] !== undefined) ? ctrlLimits[type][rcl] : fb;

  const extOrStorSites = kept.filter(si => si.structureType === extT || si.structureType === storT);
  const contSites = kept.filter(si => si.structureType === contT);
  const roadSites = kept.filter(si => si.structureType === roadT);
  const homeSites = kept.filter(si => !si.room || si.room.name === room.name);
  const hs = infScanRoomState(structs, homeSites);
  const homeContCap = Math.min(limitOf(contT, 5), sources.length + 1);
  const homeSrcMissingCont = sources.some(src => !hs.contAndStorage.some(ct => sameRoomCheb(ct.pos, src.pos) <= 1));

  let remoteContTarget = null;
  if (!homeSrcMissingCont) {
    for (const ri of remoteInfos) {
      if (!ri.hasOwnCreep) continue;
      const rSites = kept.filter(si => si.room && si.room.name === ri.room.name);
      const rs = infScanRoomState(ri.structs || [], rSites);
      for (const src of ri.sources || []) {
        if (!rs.contAndStorage.some(ct => sameRoomCheb(ct.pos, src.pos) <= 1)) {
          remoteContTarget = {ri, rs, src};
          break;
        }
      }
      if (remoteContTarget) break;
    }
  }

  const canPlaceExtOrStor = extOrStorSites.length < 2;
  const canPlaceCont = contSites.length < 1;
  const canPlaceRoad = roadSites.length < 4;
  const canBuild = [
    true, // 0: skip
    canPlaceExtOrStor && hs.extCount < limitOf(extT, 0),
    canPlaceCont && (hs.contCount < homeContCap || Boolean(remoteContTarget)),
    canPlaceExtOrStor && hs.storCount < limitOf(storT, 0),
    canPlaceRoad,
  ];
  const infraOut = mem._lastInfraOut || [0, -10, -10, -10, -10];
  let bestAction = 0, bestVal = -Infinity;
  for (let i = 0; i < 5; i++) {
    if (canBuild[i] && infraOut[i] > bestVal) { bestVal = infraOut[i]; bestAction = i; }
  }
  if (canBuild[1] && extOrStorSites.length === 0 && (bestAction === 2 || bestAction === 4)) bestAction = 1;
  if (bestAction === 0) return {action: 'skip', placed: 0};

  const terrainOf = (r) => (r.getTerrain ? r.getTerrain() : null);
  if (bestAction === 4) {
    const heatMap = mem.heat && typeof mem.heat === 'object' ? mem.heat : {};
    const roomEntries = [{room, structs, sites: homeSites}];
    for (const ri of remoteInfos) {
      roomEntries.push({room: ri.room, structs: ri.structs || [], sites: kept.filter(si => si.room && si.room.name === ri.room.name)});
    }
    const pooled = [];
    for (const re of roomEntries) {
      const rn = re.room.name;
      const bucket = heatMap[rn];
      if (!bucket || typeof bucket !== 'object') continue;
      const t = terrainOf(re.room);
      const st = infScanRoomState(re.structs, re.sites);
      const excl = (heatExcludedByRoom && heatExcludedByRoom[rn]) || new Set();
      const tiles = selectHeatRoadTiles(
        bucket,
        {isWall: (x, y) => !!(t && t.get(x, y) === wallMask), excludedSet: excl, roadBlockedSet: st.roadBlockedSet},
        genome.scalars.roadHeatThreshold, 4,
      );
      for (const tile of tiles) pooled.push({...tile, room: re.room, roomName: rn});
    }
    pooled.sort((a, b) => (b.heat - a.heat) || a.roomName.localeCompare(b.roomName) || (a.x - b.x) || (a.y - b.y));
    const cap = Math.min(2, 4 - roadSites.length);
    let placed = 0;
    for (let i = 0; i < pooled.length && placed < cap; i++) {
      if (pooled[i].room.createConstructionSite(pooled[i].x, pooled[i].y, roadT) === okCode) {
        placed++;
        mem.roadsPlaced = (mem.roadsPlaced || 0) + 1;
      }
    }
    return {action: 'road', placed};
  }

  if (bestAction === 2 && !homeSrcMissingCont && remoteContTarget) {
    const {ri, rs, src} = remoteContTarget;
    const t = terrainOf(ri.room);
    const pick = selectSpatialPlacement('container', genome.infra.fields.container, {
      spawn: {pos: ri.room.controller ? ri.room.controller.pos : src.pos},
      sources: ri.sources, ctrl: ri.room.controller || null,
      contAndStorage: rs.contAndStorage, exitTiles: infExitTiles(ri.room),
      occupied: rs.occupied, siteBlocked: rs.siteBlocked, requireAdjTo: src.pos,
      deadSites: mem.deadSites, now, roomName: ri.room.name,
      isWall: (x, y) => !!(t && t.get(x, y) === wallMask),
      isSwamp: (x, y) => !!(t && t.get(x, y) === swampMask),
    });
    if (!pick) return {action: 'container', placed: 0};
    if (ri.room.createConstructionSite(pick.x, pick.y, contT) === okCode) {
      mem.contPlaced = (mem.contPlaced || 0) + 1;
      return {action: 'container', placed: 1, x: pick.x, y: pick.y, roomName: ri.room.name};
    }
    return {action: 'container', placed: 0};
  }

  const kindMap = {1: 'ext', 2: 'container', 3: 'storage'};
  const typeMap = {1: extT, 2: contT, 3: storT};
  const kind = kindMap[bestAction];
  const terrain = terrainOf(room);
  const pick = selectSpatialPlacement(kind, genome.infra.fields[kind], {
    spawn, sources, ctrl, contAndStorage: hs.contAndStorage,
    exitTiles: infExitTiles(room), occupied: hs.occupied, siteBlocked: hs.siteBlocked,
    deadSites: mem.deadSites, now, roomName: room.name,
    isWall: (x, y) => !!(terrain && terrain.get(x, y) === wallMask),
    isSwamp: (x, y) => !!(terrain && terrain.get(x, y) === swampMask),
  });
  if (!pick) return {action: kind, placed: 0};
  if (room.createConstructionSite(pick.x, pick.y, typeMap[bestAction]) === okCode) {
    if (kind === 'ext') mem.extPlaced = (mem.extPlaced || 0) + 1;
    else if (kind === 'container') mem.contPlaced = (mem.contPlaced || 0) + 1;
    else if (kind === 'storage') mem.storagePlaced = (mem.storagePlaced || 0) + 1;
    return {action: kind, placed: 1, x: pick.x, y: pick.y, roomName: room.name};
  }
  return {action: kind, placed: 0};
}

export {
  cleanupStaleSites,
  computeSpatialFeatures,
  recordHeatMap,
  recordHeatMapByRoom,
  runInfraStep,
  selectHeatRoadTiles,
  selectSpatialPlacement,
};
