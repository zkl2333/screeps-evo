/**
 * v3-step3 连续策略基因组：MLP 权重尾部追加 27 个 [-6, 6] 连续基因（兼容 22/25 基因尾部补零）。
 * 纯函数、零 Screeps 全局依赖；基因值 0 一律映射到无偏中性中心。
 */
const GENE_COUNT = 27;
const GENE_NAMES = [
  'minerWorkBias', 'minerCarryBias', 'minerMoveBias',
  'upgraderWorkBias', 'upgraderCarryBias', 'upgraderMoveBias',
  'builderWorkBias', 'builderCarryBias', 'builderMoveBias',
  'haulerCarryBias', 'haulerMoveBias',
  'spawnBudgetRatio', 'remoteBudgetRatio',
  'wSpawn', 'wSource', 'wCtrl', 'wExit', 'wParity',
  'maxExtRatio', 'remoteContainer', 'homeContainer', 'trunkRoad',
  'actionTemp', 'spawnPatience', 'spawnReserveBias',
  'renewTriggerTTL', 'recycleEnabled',
];
const GENE_PART_COST = {work: 100, carry: 50, move: 50, claim: 600};
const DEFAULT_GENE_NET = {inSize: 22, hiddenSize: 28, outSize: 15};

function geneSigmoid(x) {
  const v = Math.max(-40, Math.min(40, Number(x) || 0));
  return 1 / (1 + Math.exp(-v));
}

function geneTanh(x) {
  return Math.tanh(Number(x) || 0);
}

function geneClamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function geneNetWeightCount(net = DEFAULT_GENE_NET) {
  const s = net || DEFAULT_GENE_NET;
  return s.inSize * s.hiddenSize + s.hiddenSize + s.hiddenSize * s.outSize + s.outSize;
}

function geneBodyCost(body) {
  let sum = 0;
  for (let i = 0; i < body.length; i++) sum += GENE_PART_COST[body[i]] || 0;
  return sum;
}

function genePartCount(body, part) {
  let n = 0;
  for (let i = 0; i < body.length; i++) if (body[i] === part) n++;
  return n;
}

function budgetRatioFromGene(g) {
  return 0.35 + 0.65 * geneSigmoid(g);
}

function recipeFromGenes(g, wi, ci, mi, bi) {
  return {
    workBias: geneTanh(g[wi]),
    carryBias: geneTanh(g[ci]),
    moveBias: geneTanh(g[mi]),
    spawnBudgetRatio: budgetRatioFromGene(g[bi]),
  };
}

function decodeGenome(weights, netSpec = DEFAULT_GENE_NET) {
  if (!Array.isArray(weights)) throw new Error('decodeGenome expects a weight array');
  const mlpCount = geneNetWeightCount(netSpec);
  const validLengths = [mlpCount, mlpCount + 22, mlpCount + 25, mlpCount + GENE_COUNT];
  if (!validLengths.includes(weights.length)) {
    throw new Error(`weights length mismatch: expected ${validLengths.join(' or ')} for MLP/22/25/27-gene genome, got ${weights.length}`);
  }
  const mlpWeights = weights.slice(0, mlpCount);
  const strategyGenes = weights.slice(mlpCount);
  while (strategyGenes.length < GENE_COUNT) strategyGenes.push(0);
  const haulerCarry = geneTanh(strategyGenes[9]);
  const haulerMove = geneTanh(strategyGenes[10]);
  const recipes = {
    harvester: recipeFromGenes(strategyGenes, 0, 1, 2, 11),
    upgrader: recipeFromGenes(strategyGenes, 3, 4, 5, 11),
    builder: recipeFromGenes(strategyGenes, 6, 7, 8, 11),
    hauler: {workBias: 0, carryBias: haulerCarry, moveBias: haulerMove, spawnBudgetRatio: budgetRatioFromGene(strategyGenes[11])},
    remoteHarvester: recipeFromGenes(strategyGenes, 0, 1, 2, 12),
    remoteHauler: {workBias: 0, carryBias: haulerCarry, moveBias: haulerMove, spawnBudgetRatio: budgetRatioFromGene(strategyGenes[12])},
  };
  const placement = {
    wSpawn: geneTanh(strategyGenes[13]),
    wSource: geneTanh(strategyGenes[14]),
    wCtrl: geneTanh(strategyGenes[15]),
    wExit: geneTanh(strategyGenes[16]),
    wParity: geneTanh(strategyGenes[17]),
  };
  const maxExtCap = Math.round(30 * Math.pow(geneSigmoid(strategyGenes[18]), 1.6));
  return {
    mlpWeights,
    strategyGenes,
    recipes,
    spawnBudgetRatio: recipes.harvester.spawnBudgetRatio,
    remoteBudgetRatio: recipes.remoteHarvester.spawnBudgetRatio,
    placement,
    maxExtCap,
    maxExtRatio: maxExtCap / 30,
    remoteContainerEnabled: geneSigmoid(strategyGenes[19]) > 0.5,
    homeContainerEnabled: geneSigmoid(strategyGenes[20]) > 0.5,
    trunkRoadEnabled: geneSigmoid(strategyGenes[21]) > 0.5,
    upgradeDeliveryBias: placement.wCtrl,
    actionTemp: 0.05 + 2.45 * Math.pow(geneSigmoid(strategyGenes[22]), 2),
    spawnPatience: Math.round(15 + 135 * geneSigmoid(strategyGenes[23])),
    spawnReserveRatio: geneSigmoid(strategyGenes[24]),
    renewTriggerTTL: Math.round(900 * Math.pow(geneSigmoid(strategyGenes[25]), 1.8)),
    recycleEnabled: geneSigmoid(strategyGenes[26]) > 0.5,
  };
}

function assembleBody(w, c, m) {
  const body = [];
  for (let i = 0; i < w; i++) body.push('work');
  for (let i = 0; i < c; i++) body.push('carry');
  for (let i = 0; i < m; i++) body.push('move');
  return body;
}

function buildMinerBody(avail, recipe, minCostOut) {
  const bw = geneClamp(Number(recipe.workBias) || 0, -1, 1);
  const bc = geneClamp(Number(recipe.carryBias) || 0, -1, 1);
  const bm = geneClamp(Number(recipe.moveBias) || 0, -1, 1);
  const tw = 1 + Math.round((bw + 1) * 2.5);
  const tc = bc < -0.2 ? 0 : geneClamp(1 + Math.round(((bc + 0.2) / 1.2) * 5), 1, 6);
  const moveRatio = 0.18 + ((bm + 1) / 2) * 1.02;
  const tm = geneClamp(Math.ceil((tw + tc) * moveRatio), 1, 20);
  const minCost = tc === 0 ? 150 : 200;
  minCostOut.cost = minCost;
  const cap = Math.min(avail, Math.max(minCost, Math.round(avail * geneClamp(recipe.spawnBudgetRatio ?? 1, 0.35, 1))));
  let cur = {work: Math.min(1, tw), carry: 0, move: 1};
  const target = {work: tw, carry: tc, move: tm};
  let guard = 0;
  while (guard++ < 50) {
    let bestPart = null;
    let bestNeed = 0;
    for (const part of ['work', 'carry', 'move']) {
      const need = (target[part] - cur[part]) / Math.max(1, target[part]);
      const cost = GENE_PART_COST[part];
      const total = cur.work + cur.carry + cur.move;
      if (need > bestNeed + 1e-9 && total < 50 && cur[part] < target[part] && geneBodyCost(assembleBody(cur.work, cur.carry, cur.move)) + cost <= cap) {
        bestNeed = need;
        bestPart = part;
      }
    }
    if (!bestPart) break;
    cur[bestPart]++;
  }
  return assembleBody(cur.work, cur.carry, cur.move);
}

function buildWorkerBody(role, avail, recipe) {
  const bw = geneClamp(Number(recipe.workBias) || 0, -1, 1);
  const bc = geneClamp(Number(recipe.carryBias) || 0, -1, 1);
  const bm = geneClamp(Number(recipe.moveBias) || 0, -1, 1);
  const isUp = role === 'upgrader';
  const tw = isUp ? 1 + Math.round((bw + 1) * 9.5) : 1 + Math.round((bw + 1) * 7.5);
  const tc = isUp ? 1 + Math.round((bc + 1) * 1.5) : 1 + Math.round((bc + 1) * 2.5);
  const loRatio = isUp ? 0.08 : 0.2;
  const moveRatio = loRatio + ((bm + 1) / 2) * (1.2 - loRatio);
  const tm = geneClamp(Math.ceil((tw + tc) * moveRatio), 1, 30);
  const minCost = 200;
  const cap = Math.min(avail, Math.max(minCost, Math.round(avail * geneClamp(recipe.spawnBudgetRatio ?? 1, 0.35, 1))));
  const cur = {work: 1, carry: 1, move: 1};
  const target = {work: tw, carry: tc, move: tm};
  let guard = 0;
  while (guard++ < 50) {
    const usedCost = geneBodyCost(assembleBody(cur.work, cur.carry, cur.move));
    let bestPart = null;
    let bestNeed = 0;
    for (const part of ['work', 'carry', 'move']) {
      const need = (target[part] - cur[part]) / Math.max(1, target[part]);
      const total = cur.work + cur.carry + cur.move;
      if (need > bestNeed + 1e-9 && total < 50 && cur[part] < target[part] && usedCost + GENE_PART_COST[part] <= cap) {
        bestNeed = need;
        bestPart = part;
      }
    }
    if (!bestPart) break;
    cur[bestPart]++;
  }
  return assembleBody(cur.work, cur.carry, cur.move);
}

function buildHaulerBody(avail, recipe) {
  const bc = geneClamp(Number(recipe.carryBias) || 0, -1, 1);
  const bm = geneClamp(Number(recipe.moveBias) || 0, -1, 1);
  const cap = Math.min(avail, Math.max(100, Math.round(avail * geneClamp(recipe.spawnBudgetRatio ?? 1, 0.35, 1))));
  const targetM = 2 + Math.round((bm + 1) * 5);
  const targetC = Math.round(targetM * (1.5 + 0.25 * bc - 0.25 * bm));
  let best = null;
  let bestScore = Infinity;
  for (let m = 1; m <= 25; m++) {
    for (let c = m; c <= 2 * m; c++) {
      if (c + m > 50) break;
      const cost = 50 * (c + m);
      if (cost > cap) continue;
      const dist = Math.pow((c - targetC) / 10, 2) + Math.pow((m - targetM) / 6, 2);
      const score = dist - cost * 1e-6;
      if (score < bestScore) {
        bestScore = score;
        best = [c, m];
      }
    }
  }
  if (!best) return null;
  return assembleBody(0, best[0], best[1]);
}

/**
 * 通用连续身体构造器：任何 >=200 能量预算下保证物理合法。
 */
function buildBodyFromRecipe(role, availableBudget, recipe = {}) {
  const avail = Math.floor(Math.min(Number(availableBudget) || 0, 1800));
  if (role === 'reserver') {
    return buildReserverBodyFromBudget(availableBudget);
  }
  if (role === 'hauler' || role === 'remoteHauler') {
    if (avail < 100) return null;
    return buildHaulerBody(avail, recipe);
  }
  if (role === 'harvester' || role === 'remoteHarvester') {
    if (avail < 150) return null;
    const minCostBox = {cost: 200};
    const body = buildMinerBody(avail, recipe, minCostBox);
    if (geneBodyCost(body) <= avail) return body;
    return assembleBody(1, avail >= 200 ? 1 : 0, 1);
  }
  if (role === 'upgrader' || role === 'builder') {
    if (avail < 200) return null;
    const body = buildWorkerBody(role, avail, recipe);
    return geneBodyCost(body) <= avail ? body : assembleBody(1, 1, 1);
  }
  return null;
}

function buildReserverBodyFromBudget(availableBudget) {
  const avail = Math.floor(Math.min(Number(availableBudget) || 0, 1800));
  if (avail < 650) return null;
  const pairs = Math.min(25, Math.floor(avail / 650));
  const body = [];
  for (let i = 0; i < pairs; i++) body.push('claim');
  for (let i = 0; i < pairs; i++) body.push('move');
  return body;
}

/**
 * 开局防断代护栏：场上无搬运兵且无其他带 CARRY 载体、母巢/扩展未满时，给唯一 0-CARRY 采矿兵补 1 CARRY。
 */
function ensureBootstrapBody(body, availableBudget, info = {}) {
  const out = Array.isArray(body) ? body.slice() : [];
  const unfilled = info.unfilledCount ?? 1;
  if ((info.haulerCount ?? 1) === 0 && (info.carrierCount ?? 1) === 0 && unfilled > 0 && genePartCount(out, 'carry') === 0) {
    const maxBudget = Math.min(1800, Number(availableBudget) || 0);
    if (geneBodyCost(out) + 50 <= maxBudget && out.length < 50) {
      let insertAt = 0;
      while (insertAt < out.length && out[insertAt] === 'work') insertAt++;
      out.splice(insertAt, 0, 'carry');
    }
  }
  return out;
}

/**
 * 窄矿口新老交替：仅允许 harvester -> upgrader 单向降级，永不回切。
 */
function nextMinerRole(role, oldWork, newWork, openSlots, newMinerRange) {
  if (role !== 'harvester') return role === 'upgrader' ? 'upgrader' : role;
  if (openSlots <= 0 && newMinerRange <= 2 && newWork - oldWork >= 2) return 'upgrader';
  return role;
}

export {
  GENE_COUNT,
  GENE_NAMES,
  geneNetWeightCount,
  geneBodyCost,
  genePartCount,
  decodeGenome,
  buildBodyFromRecipe,
  buildReserverBodyFromBudget,
  ensureBootstrapBody,
  nextMinerRole,
};
