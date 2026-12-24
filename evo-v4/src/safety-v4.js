/**
 * evo-v4 BFS connectivity safety checker for spatial construction placement.
 * Ensures spawn, sources, and room exits remain connected with >= 2 open slots where available.
 */
const SF4_RING8 = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]];

function makeSafetyChecker(input) {
  const width = input.width || 50;
  const height = input.height || 50;
  const toXY = (p) => (p && (p.pos || p)) || null;
  const key = (x, y) => x + ',' + y;
  const cheb = (a, b) => Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y));
  const spawn = toXY(input.spawn);
  const sources = (input.sources || []).map(toXY).filter(Boolean);
  const exitTiles = (input.exitTiles || []).map(toXY).filter(Boolean);
  const occupied = input.occupied || new Set();
  const isWall = input.isWall || (() => false);
  const isOcc = (x, y) => occupied.has(key(x, y));

  const openNeighbors = (center, cand) => {
    const out = [];
    for (let i = 0; i < SF4_RING8.length; i++) {
      const nx = center.x + SF4_RING8[i][0];
      const ny = center.y + SF4_RING8[i][1];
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
    seen.add(key(spawn.x, spawn.y));
    for (let head = 0; head < q.length; head++) {
      const [cx, cy] = q[head];
      for (let i = 0; i < SF4_RING8.length; i++) {
        const nx = cx + SF4_RING8[i][0];
        const ny = cy + SF4_RING8[i][1];
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
        if (isWall(nx, ny) || isOcc(nx, ny)) continue;
        if (cand && nx === cand.x && ny === cand.y) continue;
        const k = key(nx, ny);
        if (seen.has(k)) continue;
        seen.add(k);
        q.push([nx, ny]);
      }
    }
    return seen;
  };

  const baseReach = bfs(null);
  const anchors = spawn ? [spawn, ...sources] : sources.slice();
  const baseOpen = anchors.map(a => openNeighbors(a, null));

  return function check(candidatePos) {
    const cand = toXY(candidatePos);
    if (!cand || cand.x <= 2 || cand.x >= width - 3 || cand.y <= 2 || cand.y >= height - 3) return false;
    if (isWall(cand.x, cand.y) || isOcc(cand.x, cand.y)) return false;
    for (let i = 0; i < exitTiles.length; i++) {
      if (cheb(cand, exitTiles[i]) <= 2) return false;
    }
    const afterReach = bfs(cand);
    for (let i = 0; i < anchors.length; i++) {
      const afterOpen = openNeighbors(anchors[i], cand);
      const req = Math.min(2, baseOpen[i].length);
      if (afterOpen.length < req || (baseOpen[i].length > 0 && afterOpen.length < 1)) return false;
      for (let j = 0; j < baseOpen[i].length; j++) {
        const p = baseOpen[i][j];
        if (p.x === cand.x && p.y === cand.y) continue;
        const k = key(p.x, p.y);
        if (baseReach.has(k) && !afterReach.has(k)) return false;
      }
    }
    for (let i = 0; i < exitTiles.length; i++) {
      const k = key(exitTiles[i].x, exitTiles[i].y);
      if (baseReach.has(k) && !afterReach.has(k)) return false;
    }
    return true;
  };
}

export {makeSafetyChecker};
