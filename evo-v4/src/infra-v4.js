/**
 * evo-v4 spatial-field construction placement & foot-traffic heat-map road laying.
 * Zero hardcoded blueprint positions, zero role concepts, zero cross-game state.
 */
import {scoreSpatialField} from './genome-v4.js';
import {pv4Cheb, pv4WallMask} from './physics-v4.js';
import {makeSafetyChecker} from './safety-v4.js';

function infPosKey(x, y) {
  return x + ',' + y;
}

function infIsNearAny(pos, list, range) {
  for (let i = 0; i < list.length; i++) {
    const p = list[i].pos || list[i];
    if (pv4Cheb(pos, p) <= range) return true;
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
  const checker = makeSafetyChecker({
    width: 50,
    height: 50,
    isWall,
    occupied,
    spawn: ctx.spawn,
    sources: ctx.sources || [],
    exitTiles: ctx.exitTiles || [],
  });
  const candidates = [];
  for (let y = 3; y <= 46; y++) {
    for (let x = 3; x <= 46; x++) {
      const k = infPosKey(x, y);
      if (isWall(x, y) || siteBlocked.has(k)) continue;
      if (ctx.sources && infIsNearAny({x, y}, ctx.sources, 0)) continue;
      if (ctx.ctrl && pv4Cheb({x, y}, ctx.ctrl.pos) === 0) continue;
      if (pv4Cheb({x, y}, ctx.spawn.pos) === 0) continue;
      const feats = computeSpatialFeatures(x, y, ctx);
      const score = scoreSpatialField(fieldWeights, feats);
      candidates.push({x, y, score});
    }
  }
  candidates.sort((a, b) => (b.score - a.score) || (a.x - b.x) || (a.y - b.y));
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (checker({x: c.x, y: c.y})) {
      return {x: c.x, y: c.y, score: c.score, kind};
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
    if (h < minHeat) continue;
    if (excluded.has(k) || blocked.has(k)) continue;
    const comma = k.indexOf(',');
    if (comma === -1) continue;
    const x = Number(k.slice(0, comma));
    const y = Number(k.slice(comma + 1));
    if (!Number.isInteger(x) || !Number.isInteger(y)) continue;
    if (x <= 0 || x >= 49 || y <= 0 || y >= 49) continue;
    if (isWall(x, y)) continue;
    items.push({x, y, heat: h});
  }
  items.sort((a, b) => (b.heat - a.heat) || (a.x - b.x) || (a.y - b.y));
  return items.slice(0, Math.max(0, maxCount));
}

function runInfraStep(room, spawn, sources, ctrl, structs, sites, genome, mem, heatExcludedSet) {
  if (!room || !spawn || !ctrl) return {action: 'skip', placed: 0};
  const rcl = ctrl.level || 1;
  const maxSites = 15;
  if (sites.length >= maxSites) return {action: 'skip', placed: 0};

  const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const rampT = typeof STRUCTURE_RAMPART !== 'undefined' ? STRUCTURE_RAMPART : 'rampart';
  const ctrlLimits = typeof CONTROLLER_STRUCTURES !== 'undefined' ? CONTROLLER_STRUCTURES : null;
  const okCode = typeof OK !== 'undefined' ? OK : 0;
  const wallMask = pv4WallMask();
  const swampMask = typeof TERRAIN_MASK_SWAMP !== 'undefined' ? TERRAIN_MASK_SWAMP : 2;

  const limitOf = (type, fallback) => {
    if (ctrlLimits && ctrlLimits[type] && ctrlLimits[type][rcl] !== undefined) return ctrlLimits[type][rcl];
    return fallback;
  };

  let extCount = 0;
  let contCount = 0;
  let storCount = 0;
  const occupied = new Set();
  const siteBlocked = new Set();
  const roadBlockedSet = new Set();
  const contAndStorage = [];

  for (let i = 0; i < structs.length; i++) {
    const s = structs[i];
    const k = infPosKey(s.pos.x, s.pos.y);
    if (s.structureType === extT) extCount++;
    else if (s.structureType === contT) { contCount++; contAndStorage.push(s); }
    else if (s.structureType === storT) { storCount++; contAndStorage.push(s); }
    if (s.structureType === roadT) {
      roadBlockedSet.add(k);
    } else if (s.structureType !== contT && !(s.structureType === rampT && s.my !== false)) {
      occupied.add(k);
      siteBlocked.add(k);
      roadBlockedSet.add(k);
    } else {
      siteBlocked.add(k);
    }
  }
  for (let i = 0; i < sites.length; i++) {
    const st = sites[i];
    const k = infPosKey(st.pos.x, st.pos.y);
    if (st.structureType === extT) extCount++;
    else if (st.structureType === contT) { contCount++; contAndStorage.push(st); }
    else if (st.structureType === storT) { storCount++; contAndStorage.push(st); }
    if (st.structureType === roadT) {
      roadBlockedSet.add(k);
    } else if (st.structureType !== contT) {
      occupied.add(k);
      siteBlocked.add(k);
      roadBlockedSet.add(k);
    } else {
      siteBlocked.add(k);
    }
  }

  const extCap = limitOf(extT, 0);
  const contCap = Math.min(limitOf(contT, 5), sources.length + 2);
  const storCap = limitOf(storT, 0);

  const canBuild = [
    true, // 0: skip
    extCount < extCap, // 1: ext
    contCount < contCap, // 2: container
    storCount < storCap, // 3: storage
    true, // 4: road
  ];

  const infraOut = mem._lastInfraOut || [0, -10, -10, -10, -10];
  let bestAction = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < 5; i++) {
    if (!canBuild[i]) continue;
    if (infraOut[i] > bestVal) {
      bestVal = infraOut[i];
      bestAction = i;
    }
  }
  if (bestAction === 0) return {action: 'skip', placed: 0};

  const terrain = room.getTerrain ? room.getTerrain() : null;
  const isWall = (x, y) => !!(terrain && terrain.get(x, y) === wallMask);
  const isSwamp = (x, y) => !!(terrain && terrain.get(x, y) === swampMask);

  if (bestAction === 4) {
    const tiles = selectHeatRoadTiles(
      mem.heat,
      {isWall, excludedSet: heatExcludedSet, roadBlockedSet},
      genome.scalars.roadHeatThreshold,
      Math.min(2, maxSites - sites.length),
    );
    let placed = 0;
    for (let i = 0; i < tiles.length; i++) {
      const r = room.createConstructionSite(tiles[i].x, tiles[i].y, roadT);
      if (r === okCode) {
        placed++;
        mem.roadsPlaced = (mem.roadsPlaced || 0) + 1;
      }
    }
    return {action: 'road', placed};
  }

  const exitTiles = (typeof FIND_EXIT !== 'undefined' && typeof room.find === 'function')
    ? (room.find(FIND_EXIT) || []).map(e => ({x: e.pos ? e.pos.x : e.x, y: e.pos ? e.pos.y : e.y}))
    : [];

  const kindMap = {1: 'ext', 2: 'container', 3: 'storage'};
  const typeMap = {1: extT, 2: contT, 3: storT};
  const kind = kindMap[bestAction];
  const pick = selectSpatialPlacement(kind, genome.infra.fields[kind], {
    spawn,
    sources,
    ctrl,
    contAndStorage,
    exitTiles,
    occupied,
    siteBlocked,
    isWall,
    isSwamp,
  });
  if (!pick) return {action: kind, placed: 0};
  const res = room.createConstructionSite(pick.x, pick.y, typeMap[bestAction]);
  if (res === okCode) {
    if (kind === 'ext') mem.extPlaced = (mem.extPlaced || 0) + 1;
    else if (kind === 'container') mem.contPlaced = (mem.contPlaced || 0) + 1;
    else if (kind === 'storage') mem.storagePlaced = (mem.storagePlaced || 0) + 1;
    return {action: kind, placed: 1, x: pick.x, y: pick.y};
  }
  return {action: kind, placed: 0};
}

export {
  computeSpatialFeatures,
  recordHeatMap,
  runInfraStep,
  selectHeatRoadTiles,
  selectSpatialPlacement,
};
