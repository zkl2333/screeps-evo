/**
 * 两段式进化器纯赛制函数（零游戏策略、零 Screeps 依赖）：
 * 已跑满 maxTicks 的上代精英按确定性结果直通 Stage 2，新个体独占 Stage 1 海选与晋级名额。
 */

function sameMeta(a, b) {
  if (!a || !b) return false;
  if (a.world !== b.world || a.maxTicks !== b.maxTicks) return false;
  const ta = a.trainSeeds || [], tb = b.trainSeeds || [];
  if (ta.length !== tb.length) return false;
  for (let i = 0; i < ta.length; i++) if (ta[i] !== tb[i]) return false;
  if (a.geneCount !== undefined && b.geneCount !== undefined && a.geneCount !== b.geneCount) return false;
  return true;
}

export function resolveCarriedElites({pop, elites, carriedElites, carriedMeta, currentMeta}) {
  if (!Array.isArray(carriedElites) || carriedElites.length === 0 || !Array.isArray(pop)) return null;
  if (!sameMeta(carriedMeta, currentMeta)) return null;
  const n = Math.min(elites, carriedElites.length);
  if (n <= 0 || pop.length < n) return null;
  for (let i = 0; i < n; i++) {
    const rec = carriedElites[i];
    const w = pop[i];
    if (!rec || (rec.stage ?? 1) !== 2 || !Array.isArray(rec.weights) || !Array.isArray(rec.runs)) return null;
    if (typeof rec.meanScore !== 'number' || !Array.isArray(w) || rec.weights.length !== w.length) return null;
    for (let j = 0; j < w.length; j++) if (rec.weights[j] !== w[j]) return null;
  }
  return carriedElites.slice(0, n);
}

export function buildNewcomerEvalList(pop, carried) {
  const start = Array.isArray(carried) ? carried.length : 0;
  return pop.slice(start).map((weights, i) => ({popIdx: start + i, weights}));
}

export function selectNewcomerPromotions(s1ScoredNewcomers, effectiveKeep) {
  const sorted = s1ScoredNewcomers.slice().sort((a, b) => (b.meanScore || 0) - (a.meanScore || 0));
  const k = Math.max(0, Math.min(effectiveKeep, sorted.length));
  const promoted = sorted.slice(0, k).map((r, i) => ({...r, idx: i}));
  const eliminated = sorted.slice(k).map((r, i) => ({...r, idx: k + i}));
  return {promoted, eliminated};
}

export function finalizeGenerationRanked({carried, fullHorizonScored, stage1Eliminated, rankTwoStage}) {
  const pool = [
    ...(carried || []).map(r => ({...r, stage: 2})),
    ...(fullHorizonScored || []),
    ...(stage1Eliminated || []),
  ];
  return rankTwoStage(pool).map((r, i) => ({...r, idx: i}));
}

export function pickNextCarriedElites(ranked, elites) {
  return ranked.filter(r => (r.stage ?? 1) === 2).slice(0, elites).map(r => ({...r}));
}
