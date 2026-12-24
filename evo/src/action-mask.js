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
  const maxSites = info.maxSites;
  const legal = [0];
  if (info.extCount + info.extSiteCount < maxAllowed && info.extSiteCount < 5 && info.sitesCount < maxSites && info.gameTime >= (info.nextExtTry || 0)) legal.push(7);
  if (info.homeContainerEnabled && info.sitesCount < maxSites && info.hasSourceWithoutContainer) legal.push(8);
  if (info.trunkRoadEnabled && info.sitesCount < maxSites && info.hasRoadRemaining) legal.push(9);
  if (info.sitesCount < maxSites && info.upgradeTargetAvailable) legal.push(10);
  if (info.remotesCount < info.maxRemotes && info.gameTime >= (info.nextRemoteTry || 0) && info.hasRemoteCandidate) legal.push(11);
  return legal;
}

function getSpawnChannelInfo(info, deps) {
  const {energyAvail, energyCap, policy} = info;
  const reachableCap = computeReachableCap(energyAvail, energyCap, info.localWorkers);
  const options = [];
  const pushBody = (action, role, budget, target = null) => {
    const body = deps.buildBodyFromRecipe(role, budget, policy.recipes[role] || {});
    if (!body) return;
    options.push({action, role, body, cost: deps.bodyCost(body), target});
  };

  if (energyAvail < reachableCap && !(info.creepsCount === 0 && energyAvail >= 200)) options.push({action: 0, role: null, body: null, cost: 0, target: null});
  pushBody(1, 'harvester', Math.max(200, energyAvail));
  if (info.creepsCount > 0) pushBody(2, 'hauler', reachableCap);
  pushBody(3, 'upgrader', Math.max(200, energyAvail));
  if (info.sitesCount > 0 || info.repairTargetsCount > 0) pushBody(4, 'builder', reachableCap);
  pushBody(5, 'harvester', reachableCap);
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
  computeReachableCap,
  getInfraLegalActions,
  getSpawnChannelInfo,
  mixDecisionSeed,
  sampleLegalAction,
  selectLockedSpawnAction,
};
