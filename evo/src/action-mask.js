/**
 * v3-step2 双物理通道合法性过滤、确定性温度采样与孵化蓄力锁（纯函数，无 Screeps 副作用依赖）。
 */
function computeReachableCap(energyAvail, energyCap, localWorkerCount) {
  if (localWorkerCount === 0) return Math.max(energyAvail, Math.min(300, energyCap));
  return energyCap;
}

function getInfraLegalActions(info) {
  const officialMax = [0, 0, 5, 10, 20, 30, 40, 50, 60][info.rcl] || 0;
  const maxExt = info.maxExt !== undefined ? info.maxExt : officialMax;
  const maxAllowed = Math.min(maxExt, info.maxExtCap);
  const maxSites = info.maxSites === undefined ? 30 : info.maxSites;
  const roadMaxSites = info.roadMaxSites === undefined ? 22 : info.roadMaxSites;
  const roadSiteCount = info.roadSiteCount || 0;
  const legal = [0];
  if (info.extCount + info.extSiteCount < maxAllowed && info.extSiteCount < 5 && info.sitesCount < maxSites && info.gameTime >= (info.nextExtTry || 0)) legal.push(7);
  if (info.homeContainerEnabled && info.sitesCount < maxSites && info.hasSourceWithoutContainer && info.gameTime >= (info.nextContTry || 0)) legal.push(8);
  if (info.trunkRoadEnabled && roadSiteCount < 6 && info.sitesCount < roadMaxSites && info.hasRoadRemaining) legal.push(9);
  if (info.sitesCount < maxSites && info.upgradeTargetAvailable && info.gameTime >= (info.nextUcTry || 0)) legal.push(10);
  if (info.remotesCount < info.maxRemotes && info.gameTime >= (info.nextRemoteTry || 0) && info.hasRemoteCandidate) legal.push(11);
  return legal;
}

function amPartType(p) { return (p && p.type) || p; }

function computeHomeMinerStats(creeps, sources, homeRoomName, terrainOrRoom) {
  const srcs = sources || [];
  const terrain = terrainOrRoom && typeof terrainOrRoom.getTerrain === 'function' ? terrainOrRoom.getTerrain() : terrainOrRoom;
  const wall = typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1;
  const workType = typeof WORK !== 'undefined' ? WORK : 'work';
  let totalHomeSourceWalkableSlots = 0;
  for (const s of srcs) {
    const p = s.pos || s;
    if (!terrain || typeof terrain.get !== 'function') { totalHomeSourceWalkableSlots += 8; continue; }
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        if (dx === 0 && dy === 0) continue;
        const nx = p.x + dx, ny = p.y + dy;
        if (nx < 0 || ny < 0 || nx > 49 || ny > 49) continue;
        if (terrain.get(nx, ny) !== wall) totalHomeSourceWalkableSlots++;
      }
    }
  }
  let activeHomeMinerWork = 0;
  let activeHomeMiners = 0;
  for (const c of creeps || []) {
    if (!c || c.spawning || !c.memory || c.memory.role !== 'harvester') continue;
    if (c.room && c.room.name && homeRoomName && c.room.name !== homeRoomName) continue;
    if (c.ticksToLive !== undefined && c.ticksToLive !== null && c.ticksToLive <= 45) continue;
    activeHomeMiners++;
    for (const part of (c.body || [])) if (amPartType(part) === workType) activeHomeMinerWork++;
  }
  return {activeHomeMinerWork, activeHomeMiners, totalHomeSourceWalkableSlots, sourcesCount: srcs.length};
}

function isHomeMinerSaturated(stats) {
  if (!stats || !(stats.sourcesCount > 0)) return false;
  if (stats.activeHomeMinerWork >= stats.sourcesCount * 5) return true;
  return stats.totalHomeSourceWalkableSlots > 0 && stats.activeHomeMiners >= stats.totalHomeSourceWalkableSlots;
}

function pickRenewCandidate(spawn, creeps, policy, room, roomCreepsCount) {
  const ttlTrigger = policy && policy.renewTriggerTTL;
  if (!spawn || !(ttlTrigger >= 80)) return null;
  const eCap = (room && room.energyCapacityAvailable) || 0;
  const eAvail = (room && room.energyAvailable) || 0;
  const nCreeps = roomCreepsCount === undefined ? (creeps || []).length : roomCreepsCount;
  const minBodyCost = Math.max(200, eCap * 0.45);
  const minKeep = nCreeps <= 2 ? 200 : 0;
  const sp = spawn.pos || spawn;
  let best = null;
  let bestCost = 0;
  for (const c of creeps || []) {
    if (!c || c.spawning || (c.memory && c.memory.retired)) continue;
    const ttl = c.ticksToLive;
    if (typeof ttl !== 'number' || !(ttl < ttlTrigger)) continue;
    const body = c.body || [];
    if (!body.length) continue;
    const cp = c.pos || c;
    if (Math.max(Math.abs(cp.x - sp.x), Math.abs(cp.y - sp.y)) > 1) continue;
    let cost = 0;
    let hasClaim = false;
    for (const part of body) {
      const t = amPartType(part);
      if (t === (typeof CLAIM !== 'undefined' ? CLAIM : 'claim')) hasClaim = true;
      cost += ({work: 100, carry: 50, move: 50, claim: 600}[t] || 0);
    }
    if (hasClaim || cost < minBodyCost) continue;
    if (ttl + Math.floor(600 / body.length) > 1500) continue;
    if (eAvail - Math.ceil(cost / 2.5 / body.length) < minKeep) continue;
    if (!best || ttl < best.ticksToLive || (ttl === best.ticksToLive && cost > bestCost)) {
      best = c;
      bestCost = cost;
    }
  }
  return best;
}

function tryRenewCreep(spawn, creeps, policy, room, spawnedThisTick, roomCreepsCount) {
  if (!spawn || spawn.spawning || spawnedThisTick || typeof spawn.renewCreep !== 'function') return false;
  const target = pickRenewCandidate(spawn, creeps, policy, room, roomCreepsCount);
  if (!target) return false;
  return spawn.renewCreep(target) === (typeof OK !== 'undefined' ? OK : 0);
}

function getSpawnChannelInfo(info, deps) {
  const {energyAvail, energyCap, policy} = info;
  const reachableCap = computeReachableCap(energyAvail, energyCap, info.localWorkers);
  const options = [];
  const pushBody = (action, role, budget, target = null) => {
    const allowZeroMove = typeof deps.canSpawnZeroMove === 'function' ? deps.canSpawnZeroMove(role, policy, info) : false;
    const body = deps.buildBodyFromRecipe(role, budget, policy.recipes[role] || {}, allowZeroMove ? {allowZeroMove: true} : undefined);
    if (!body) return;
    options.push({action, role, body, cost: deps.bodyCost(body), target});
  };

  if (energyAvail < reachableCap && !(info.creepsCount === 0 && energyAvail >= 200)) options.push({action: 0, role: null, body: null, cost: 0, target: null});
  const minerFull = info.homeMinerSaturated === true || isHomeMinerSaturated(info.homeMinerStats);
  if (!minerFull) pushBody(1, 'harvester', Math.max(200, energyAvail));
  if (info.creepsCount > 0) pushBody(2, 'hauler', reachableCap);
  pushBody(3, 'upgrader', Math.max(200, energyAvail));
  if (info.sitesCount > 0 || info.repairTargetsCount > 0) pushBody(4, 'builder', reachableCap);
  if (!minerFull) pushBody(5, 'harvester', reachableCap);
  pushBody(6, 'upgrader', reachableCap);

  if (info.remotesCount > 0) {
    const specs = [[12, 'remoteHarvester'], [13, 'remoteHauler'], [14, 'reserver']];
    for (const [action, kind] of specs) {
      const target = deps.selectRemoteAssignment(kind, info.rStats, reachableCap);
      if (target) pushBody(action, kind, reachableCap, target);
    }
  }
  return {reachableCap, options, legalActions: options.map(o => o.action)};
}

function mixDecisionSeed(gameTime, energyAvail, seq, rcl) {
  let h = (gameTime >>> 0) ^ 0x9e3779b9;
  h = Math.imul(h ^ (energyAvail >>> 0), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (seq >>> 0), 0xc2b2ae35) >>> 0;
  h = (h ^ (rcl >>> 0) ^ (h >>> 16)) >>> 0;
  return h;
}

function amMulberry01(stateInt) {
  let a = stateInt >>> 0;
  a = (a + 0x6d2b79f5) >>> 0;
  let t = Math.imul(a ^ (a >>> 15), 1 | a);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function sampleLegalAction(logits, legalActions, tau, seed, salt = 0) {
  if (!Array.isArray(legalActions) || legalActions.length === 0) return null;
  let bestAction = legalActions[0];
  let bestLogit = Number(logits[bestAction]);
  if (!Number.isFinite(bestLogit)) bestLogit = -Infinity;
  for (let i = 1; i < legalActions.length; i++) {
    const a = legalActions[i];
    const v = Number(logits[a]);
    const val = Number.isFinite(v) ? v : -Infinity;
    if (val > bestLogit) {
      bestLogit = val;
      bestAction = a;
    }
  }
  if (!(tau > 0.06)) return bestAction;

  const weights = new Array(legalActions.length);
  let sum = 0;
  for (let i = 0; i < legalActions.length; i++) {
    const raw = Number(logits[legalActions[i]]);
    const val = Number.isFinite(raw) ? raw : -Infinity;
    const w = val === -Infinity ? 0 : Math.exp((val - bestLogit) / tau);
    weights[i] = w;
    sum += w;
  }
  let pick = amMulberry01((seed ^ salt) >>> 0) * sum;
  for (let i = 0; i < legalActions.length; i++) {
    pick -= weights[i];
    if (pick <= 0) return legalActions[i];
  }
  return legalActions[legalActions.length - 1];
}

function selectLockedSpawnAction({logits, options, mem, gameTime, patienceTicks, tau, seed}) {
  const legal = options.map(o => o.action);
  const pending = mem.pendingSpawnAction;
  let action;
  let locked = false;
  if (pending !== null && pending !== undefined && legal.includes(pending) && gameTime < (mem.pendingSpawnUntil || 0)) {
    action = pending;
    locked = true;
  } else {
    action = sampleLegalAction(logits, legal, tau, seed, 0x51f2a9b3);
    if (action === null) return {action: null, option: null, locked: false};
    mem.pendingSpawnAction = action;
    mem.pendingSpawnUntil = gameTime + (action === 0 ? 8 : patienceTicks);
  }
  const option = options.find(o => o.action === action) || null;
  return {action, option, locked};
}

export {
  computeHomeMinerStats,
  computeReachableCap,
  getInfraLegalActions,
  getSpawnChannelInfo,
  isHomeMinerSaturated,
  mixDecisionSeed,
  pickRenewCandidate,
  sampleLegalAction,
  selectLockedSpawnAction,
  tryRenewCreep,
};
