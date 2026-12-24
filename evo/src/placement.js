/**
 * v3-step1 连续空间落点引力、防堵死图连通护栏与按缺口外矿派兵（纯函数，零全局依赖）。
 */

function placementKey(x, y) {
  return `${x},${y}`;
}

function toXY(p) {
  if (!p) return null;
  const q = p.pos || p;
  return typeof q.x === 'number' && typeof q.y === 'number' ? {x: q.x, y: q.y} : null;
}

function cheb(ax, ay, bx, by) {
  return Math.max(Math.abs(ax - bx), Math.abs(ay - by));
}

function scoreExtensionCandidate(x, y, weights = {}, ctx = {}) {
  const spawn = toXY(ctx.spawn);
  const ctrl = toXY(ctx.ctrl);
  const exitPos = toXY(ctx.exitPos);
  const sx = spawn ? spawn.x : 25;
  const sy = spawn ? spawn.y : 25;
  const distSpawn = cheb(x, y, sx, sy);
  let distSource = 0;
  const sources = ctx.sources || [];
  if (sources.length > 0) {
    distSource = Infinity;
    for (let i = 0; i < sources.length; i++) {
      const s = toXY(sources[i]);
      if (s) distSource = Math.min(distSource, cheb(x, y, s.x, s.y));
    }
    if (!Number.isFinite(distSource)) distSource = 0;
  }
  const distCtrl = ctrl ? cheb(x, y, ctrl.x, ctrl.y) : 0;
  const distExit = exitPos ? cheb(x, y, exitPos.x, exitPos.y) : 0;
  const parity = ctx.parity !== undefined ? ctx.parity : ((sx + sy) & 1);
  const parityMatch = ((x + y) & 1) === parity ? 1 : 0;
  return (weights.wSpawn || 0) * (-distSpawn) +
    (weights.wSource || 0) * (-distSource) +
    (weights.wCtrl || 0) * (-distCtrl) +
    (weights.wExit || 0) * (-distExit) +
    (weights.wParity || 0) * parityMatch;
}

const RING8 = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]];

function makeSafetyChecker(input) {
  const width = input.width || 50;
  const height = input.height || 50;
  const spawn = toXY(input.spawn);
  const sources = (input.sources || []).map(toXY).filter(Boolean);
  const exitTiles = (input.exitTiles || []).map(toXY).filter(Boolean);
  const occupied = input.occupied || new Set();
  const isWall = input.isWall || (() => false);
  const isOcc = (x, y) => occupied.has(placementKey(x, y)) || occupied.has((y << 6) | x);

  const openNeighbors = (center, cand) => {
    const out = [];
    for (let i = 0; i < RING8.length; i++) {
      const nx = center.x + RING8[i][0];
      const ny = center.y + RING8[i][1];
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
      if (isWall(nx, ny) || isOcc(nx, ny)) continue;
      if (cand && nx === cand.x && ny === cand.y) continue;
      out.push({x: nx, y: ny});
    }
    return out;
  };

  const bfs = (cand) => {
    const seen = new Set();
    if (!spawn) return seen;
    const q = [[spawn.x, spawn.y]];
    seen.add(placementKey(spawn.x, spawn.y));
    for (let head = 0; head < q.length; head++) {
      const [cx, cy] = q[head];
      for (let i = 0; i < RING8.length; i++) {
        const nx = cx + RING8[i][0];
        const ny = cy + RING8[i][1];
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        if (isWall(nx, ny) || isOcc(nx, ny)) continue;
        if (cand && nx === cand.x && ny === cand.y) continue;
        const k = placementKey(nx, ny);
        if (seen.has(k)) continue;
        seen.add(k);
        q.push([nx, ny]);
      }
    }
    return seen;
  };

  const baselineReach = bfs(null);
  const anchors = spawn ? [spawn, ...sources] : sources.slice();
  const baselineNeighbors = anchors.map(a => openNeighbors(a, null));

  return function check(candidatePos) {
    const cand = toXY(candidatePos);
    if (!cand || cand.x < 1 || cand.y < 1 || cand.x >= width - 1 || cand.y >= height - 1) return false;
    if (isWall(cand.x, cand.y) || isOcc(cand.x, cand.y)) return false;
    if (cand.x <= 2 || cand.x >= width - 3 || cand.y <= 2 || cand.y >= height - 3) return false;
    for (let i = 0; i < exitTiles.length; i++) {
      if (cheb(cand.x, cand.y, exitTiles[i].x, exitTiles[i].y) <= 2) return false;
    }

    const afterReach = bfs(cand);
    for (let i = 0; i < anchors.length; i++) {
      const afterOpen = openNeighbors(anchors[i], cand);
      const beforeOpen = baselineNeighbors[i];
      const required = Math.min(2, beforeOpen.length);
      if (afterOpen.length < required || (beforeOpen.length > 0 && afterOpen.length < 1)) return false;
      for (let j = 0; j < beforeOpen.length; j++) {
        const p = beforeOpen[j];
        if (p.x === cand.x && p.y === cand.y) continue;
        const k = placementKey(p.x, p.y);
        if (baselineReach.has(k) && !afterReach.has(k)) return false;
      }
    }
    for (let i = 0; i < exitTiles.length; i++) {
      const e = exitTiles[i];
      const k = placementKey(e.x, e.y);
      if (baselineReach.has(k) && !afterReach.has(k)) return false;
    }
    return true;
  };
}

function isSafePlacement(input) {
  return makeSafetyChecker(input)(input.candidate);
}

function roomExitTiles(room) {
  if (!room || typeof room.find !== 'function' || typeof FIND_EXIT === 'undefined') return [];
  const exits = room.find(FIND_EXIT);
  return (exits || []).map(e => {
    const p = e.pos || e;
    return {x: p.x, y: p.y};
  });
}

function terrainWallFn(room) {
  const terrain = room.getTerrain();
  const wallValue = typeof TERRAIN_MASK_WALL !== 'undefined' ? TERRAIN_MASK_WALL : 1;
  return (x, y) => {
    if (x < 0 || y < 0 || x >= 50 || y >= 50) return true;
    return terrain.get(x, y) === wallValue;
  };
}

function findScoredExtensionPos(room, spawn, occupied, opts = {}) {
  if (!room || !spawn) return null;
  const sx = spawn.pos.x;
  const sy = spawn.pos.y;
  const sources = opts.sources || [];
  const ctrl = opts.ctrl || null;
  const exitTiles = opts.exitTiles || roomExitTiles(room);
  const isWall = terrainWallFn(room);
  const checker = makeSafetyChecker({
    width: 50, height: 50, isWall, occupied, spawn, sources, exitTiles,
  });
  let exitPos = opts.exitPos || null;
  if (!exitPos && Array.isArray(opts.activeRemoteNames) && opts.activeRemoteNames.length > 0 && typeof room.findExitTo === 'function') {
    let sumX = 0;
    let sumY = 0;
    let found = 0;
    for (const name of opts.activeRemoteNames) {
      const dir = room.findExitTo(name);
      if (dir < 0) continue;
      const tiles = room.find(dir) || [];
      let best = null;
      let bestD = Infinity;
      for (const t of tiles) {
        const tx = t.pos ? t.pos.x : t.x;
        const ty = t.pos ? t.pos.y : t.y;
        const d = cheb(tx, ty, sx, sy);
        if (d < bestD) {
          bestD = d;
          best = {x: tx, y: ty};
        }
      }
      if (best) {
        sumX += best.x;
        sumY += best.y;
        found++;
      }
    }
    if (found > 0) exitPos = {x: sumX / found, y: sumY / found};
  }
  const candidates = [];
  for (let y = 3; y <= 46; y++) {
    for (let x = 3; x <= 46; x++) {
      if (isWall(x, y) || (occupied && (occupied.has(placementKey(x, y)) || occupied.has((y << 6) | x)))) continue;
      if (cheb(x, y, sx, sy) > (opts.maxRange || 20)) continue;
      const score = scoreExtensionCandidate(x, y, opts.weights || {}, {
        spawn, sources, ctrl, exitPos, parity: (sx + sy) & 1,
      });
      candidates.push({x, y, score, dSpawn: cheb(x, y, sx, sy)});
    }
  }
  candidates.sort((a, b) => (b.score - a.score) || (a.dSpawn - b.dSpawn) || (a.x - b.x) || (a.y - b.y));
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (checker({x: c.x, y: c.y})) return {x: c.x, y: c.y};
  }
  return null;
}

function isContainerSpotSafe(room, x, y, occupied) {
  if (x < 3 || x > 46 || y < 3 || y > 46) return false;
  if (typeof Game === 'undefined') return true;
  const sources = room.find(FIND_SOURCES) || [];
  const exits = roomExitTiles(room);
  const isWall = terrainWallFn(room);
  const isOcc = (px, py) => Boolean(occupied && (occupied.has(placementKey(px, py)) || occupied.has((py << 6) | px)));
  const spawnObj = Game.spawns ? Object.values(Game.spawns)[0] : null;
  let anchor = null;
  if (spawnObj && spawnObj.room && (!room.name || spawnObj.room.name === room.name)) {
    anchor = spawnObj;
  } else if (exits.length > 0) {
    anchor = {pos: exits[0]};
  } else {
    for (let i = 0; i < sources.length && !anchor; i++) {
      for (let dy = -1; dy <= 1 && !anchor; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = sources[i].pos.x + dx;
          const ny = sources[i].pos.y + dy;
          if (nx < 0 || ny < 0 || nx >= 50 || ny >= 50 || isWall(nx, ny) || isOcc(nx, ny)) continue;
          anchor = {pos: {x: nx, y: ny}};
          break;
        }
      }
    }
  }
  if (!anchor) return false;
  return isSafePlacement({
    width: 50, height: 50, isWall, occupied,
    spawn: anchor, sources, exitTiles: exits, candidate: {x, y},
  });
}

function selectRemoteAssignment(kind, stats, energyAvail = 0) {
  if (!Array.isArray(stats) || stats.length === 0) return null;
  let bestName = null;
  let bestScore = -Infinity;

  for (let i = 0; i < stats.length; i++) {
    const s = stats[i];
    if (!s || !s.name) continue;
    let score = -Infinity;
    if (kind === 'remoteHarvester') {
      if (!s.seen) score = (s.minersCount || 0) < 1 ? 5 : -Infinity;
      else {
        const targetWork = Math.max(1, s.sourcesCount || 1) * 5;
        score = targetWork - (s.minersWork || 0);
        if (score <= 0) score = -Infinity;
      }
    } else if (kind === 'remoteHauler') {
      const miners = s.minersCount || 0;
      if (miners === 0 && (s.backlog || 0) <= 0 && !s.seen) continue;
      score = (s.backlog || 0) - (s.haulerCapacity || 0) + miners * 25 + (miners > 0 && (s.haulerCount || 0) === 0 ? 150 : 0);
      if (score <= 0) score = -Infinity;
    } else if (kind === 'reserver') {
      if (energyAvail < 650) continue;
      const hasCtrl = s.hasController || (s.hasController === undefined && s.seen);
      if (!hasCtrl) continue;
      score = -(s.reserveRemaining || 0);
    }
    if (score > bestScore + 1e-9 || (Math.abs(score - bestScore) <= 1e-9 && (bestName === null || s.name < bestName))) {
      bestScore = score;
      bestName = s.name;
    }
  }
  return bestName;
}

export {
  placementKey,
  scoreExtensionCandidate,
  isSafePlacement,
  findScoredExtensionPos,
  isContainerSpotSafe,
  selectRemoteAssignment,
};
