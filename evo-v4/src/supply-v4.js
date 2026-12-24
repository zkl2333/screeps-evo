/**
 * evo-v4 continuous local supply-demand field, 8-neuron residual take/give/drop MLPs,
 * physically-bounded spawn renewal adjudication, and tick-0 initial spawn siting.
 * Zero policy crutches, zero role concepts, zero mutable cross-game state.
 */
import {dotWeights, scoreSpatialField, v4Clamp01} from './genome-v4.js';
import {pv4EnergyType} from './physics-v4.js';
import {makeSafetyChecker} from './safety-v4.js';
import {sameRoomCheb} from './world-v4.js';

function sv4EnergyOf(obj) {
  if (!obj) return 0;
  const eT = pv4EnergyType();
  if (obj.amount !== undefined && obj.structureType === undefined) return obj.amount || 0;
  const st = obj.store;
  if (!st) return 0;
  return typeof st.getUsedCapacity === 'function' ? (st.getUsedCapacity(eT) || 0) : (st[eT] || 0);
}

function sv4RoomKey(obj, fallback) {
  return (obj && obj.pos && obj.pos.roomName) || (obj && obj.room && obj.room.name) || fallback || '';
}

function sv4Bucket(map, rn, item) {
  if (!rn) return;
  let arr = map.get(rn);
  if (!arr) { arr = []; map.set(rn, arr); }
  arr.push(item);
}

/**
 * Per-tick room-bucketed cache for O(local) continuous supply-field queries.
 */
function v4CreateFieldContext(ctx, statsMap = null) {
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const homeRoomName = (ctx.room && ctx.room.name) || (ctx.ctrl && ctx.ctrl.pos && ctx.ctrl.pos.roomName) || '';
  const sourcesByRoom = new Map();
  const sitesByRoom = new Map();
  const dropsByRoom = new Map();
  const containersByRoom = new Map();
  const creepsByRoom = new Map();

  for (const s of ctx.sources || []) {
    if (s && s.pos) sv4Bucket(sourcesByRoom, sv4RoomKey(s, homeRoomName), s);
  }
  for (const si of ctx.sites || []) {
    if (si && si.pos) sv4Bucket(sitesByRoom, sv4RoomKey(si, homeRoomName), si);
  }
  for (const d of ctx.drops || []) {
    if (d && d.pos) sv4Bucket(dropsByRoom, sv4RoomKey(d, homeRoomName), d);
  }
  for (const st of ctx.structs || []) {
    if (st && st.pos && st.structureType === contT) {
      sv4Bucket(containersByRoom, sv4RoomKey(st, homeRoomName), st);
    }
  }
  for (const c of ctx.livingCreeps || []) {
    if (!c || c.spawning || !c.pos) continue;
    const st = statsMap ? statsMap.get(c) : null;
    if (!st) continue;
    sv4Bucket(creepsByRoom, sv4RoomKey(c, homeRoomName), {creep: c, st});
  }
  return {
    homeRoomName,
    ctrl: ctx.ctrl || null,
    sourcesByRoom,
    sitesByRoom,
    dropsByRoom,
    containersByRoom,
    creepsByRoom,
  };
}

/**
 * Pure 5-dim continuous local physical supply-demand field at P=(pos, roomName):
 *   dSrc       = min Cheb dist to same-room source / 25 (1 if none)
 *   dCtrl      = Cheb dist to home controller / 25 (1 if remote or missing)
 *   dSite      = min Cheb dist to same-room construction site / 25 (1 if none)
 *   hungryWork = sum(st.work * (1 - st.energyRatio)) / 6 within Cheb <= 1
 *   localPile  = (ground drop energy + container energy) / 1000 within Cheb <= 1
 */
function v4LocalSupplyField(pos, roomName, fieldCtx, opts = {}) {
  if (!pos || !fieldCtx) {
    return {dSrc: 1, dCtrl: 1, dSite: 1, hungryWork: 0, localPile: 0};
  }
  const rn = roomName || pos.roomName || fieldCtx.homeRoomName || '';
  const excl = opts.excludeCreep || null;

  let minSrc = Infinity;
  const srcs = fieldCtx.sourcesByRoom.get(rn);
  if (srcs) {
    for (let i = 0; i < srcs.length; i++) {
      const sp = srcs[i].pos;
      const d = Math.max(Math.abs(pos.x - sp.x), Math.abs(pos.y - sp.y));
      if (d < minSrc) minSrc = d;
    }
  }
  const dSrc = Number.isFinite(minSrc) ? v4Clamp01(minSrc / 25) : 1;

  let dCtrl = 1;
  if (fieldCtx.ctrl && fieldCtx.ctrl.pos && rn && fieldCtx.homeRoomName && rn === fieldCtx.homeRoomName) {
    const cp = fieldCtx.ctrl.pos;
    dCtrl = v4Clamp01(Math.max(Math.abs(pos.x - cp.x), Math.abs(pos.y - cp.y)) / 25);
  }

  let minSite = Infinity;
  const sites = fieldCtx.sitesByRoom.get(rn);
  if (sites) {
    for (let i = 0; i < sites.length; i++) {
      const sp = sites[i].pos;
      const d = Math.max(Math.abs(pos.x - sp.x), Math.abs(pos.y - sp.y));
      if (d < minSite) minSite = d;
    }
  }
  const dSite = Number.isFinite(minSite) ? v4Clamp01(minSite / 25) : 1;

  let hungry = 0;
  const creeps = fieldCtx.creepsByRoom.get(rn);
  if (creeps) {
    for (let i = 0; i < creeps.length; i++) {
      const entry = creeps[i];
      if (excl && entry.creep === excl) continue;
      const cp = entry.creep.pos;
      if (Math.max(Math.abs(pos.x - cp.x), Math.abs(pos.y - cp.y)) <= 1) {
        if (entry.st.work > 0) hungry += entry.st.work * (1 - entry.st.energyRatio);
      }
    }
  }
  const hungryWork = v4Clamp01(hungry / 6);

  let pile = 0;
  const drops = fieldCtx.dropsByRoom.get(rn);
  if (drops) {
    for (let i = 0; i < drops.length; i++) {
      const dp = drops[i].pos;
      if (Math.max(Math.abs(pos.x - dp.x), Math.abs(pos.y - dp.y)) <= 1) {
        pile += drops[i].amount || 0;
      }
    }
  }
  const conts = fieldCtx.containersByRoom.get(rn);
  if (conts) {
    for (let i = 0; i < conts.length; i++) {
      const cp = conts[i].pos;
      if (Math.max(Math.abs(pos.x - cp.x), Math.abs(pos.y - cp.y)) <= 1) {
        pile += sv4EnergyOf(conts[i]);
      }
    }
  }
  const localPile = v4Clamp01(pile / 1000);

  return {dSrc, dCtrl, dSite, hungryWork, localPile};
}

/**
 * Allocation-free 8-neuron tanh MLP scorer.
 */
function mlp8Score(mlp, feats) {
  if (!mlp || !mlp.w1 || !mlp.w2) return 0;
  const hid = mlp.hiddenSize || 8;
  const inp = mlp.inSize || feats.length;
  let score = mlp.b2 || 0;
  for (let j = 0; j < hid; j++) {
    let sum = mlp.b1 ? (mlp.b1[j] || 0) : 0;
    const row = j * inp;
    for (let i = 0; i < inp; i++) sum += (feats[i] || 0) * (mlp.w1[row + i] || 0);
    score += Math.tanh(sum) * (mlp.w2[j] || 0);
  }
  return score;
}

function v4ScoreTakeResidual(genome, legacy6Feats, take10Feats) {
  return dotWeights(genome.hand.takeLinear || genome.hand.take, legacy6Feats, 0) +
    mlp8Score(genome.hand.takeMlp, take10Feats);
}

function v4ScoreTransferResidual(genome, legacy8Feats, give10Feats) {
  return dotWeights(genome.hand.transferLinear || genome.hand.transfer, legacy8Feats, 0) +
    mlp8Score(genome.hand.giveMlp, give10Feats);
}

function v4ScoreDropAction(genome, drop10Feats) {
  return mlp8Score(genome.hand.dropMlp, drop10Feats) + (genome.scalars.dropActionBias || 0);
}

/**
 * Pure Screeps engine physical legality check for spawn.renewCreep.
 * Zero policy thresholds (no TTL cutoff, no cheap-creep ban).
 */
function canPhysicallyRenew(spawn, creep, st, energyAvailable) {
  if (!spawn || !creep || creep.spawning || !st) return false;
  if (st.claim > 0) return false;
  const bodySize = st.work + st.carryParts + st.move + st.claim;
  if (bodySize <= 0) return false;
  const ttl = creep.ticksToLive;
  if (typeof ttl !== 'number' || !Number.isFinite(ttl) || ttl <= 0) return false;
  if (ttl + Math.floor(600 / bodySize) > 1500) return false;
  const cost = st.bodyCost !== undefined ? st.bodyCost : (st.work * 100 + st.carryParts * 50 + st.move * 50 + st.claim * 600);
  const renewCost = Math.ceil(cost / 2.5 / bodySize);
  return (energyAvailable || 0) >= renewCost;
}

function scoreRenewCandidate(genome, feats) {
  return dotWeights(genome.hand.renew, feats, 0) + (genome.scalars.renewActionBias || 0);
}

function v4PickRenewCandidate(spawn, livingCreeps, statsMap, roomAvail, roomCap, genome) {
  if (!spawn || spawn.spawning || !genome || !livingCreeps || !livingCreeps.length) return null;
  if (genome.scalars.renewActionBias <= -20) return null;
  const cap = Math.max(300, roomCap || 300);
  const availRatio = v4Clamp01((roomAvail || 0) / Math.max(1, roomCap || 300));
  let best = null;
  for (let i = 0; i < livingCreeps.length; i++) {
    const c = livingCreeps[i];
    if (!c || c.spawning || !c.pos || sameRoomCheb(c.pos, spawn.pos) > 1) continue;
    const st = statsMap.get(c);
    if (!canPhysicallyRenew(spawn, c, st, roomAvail)) continue;
    const feats = [
      1,
      v4Clamp01(1 - c.ticksToLive / 1500),
      v4Clamp01(st.bodyCost / cap),
      st.isImmobile ? 1 : 0,
      availRatio,
      st.energyRatio,
    ];
    const score = scoreRenewCandidate(genome, feats);
    if (!best || score > best.score) best = {creep: c, st, score};
  }
  return best;
}

/**
 * Tick-0 initial Spawn1 placement selector using evolved 7-dim fieldSpawn weights.
 * Returns roomGeo.defaultSpawn unchanged when spawnRelocateGate < 0.
 */
function selectInitialSpawnPos(genome, roomGeo) {
  if (!roomGeo) return null;
  const def = roomGeo.defaultSpawn || null;
  if (!genome || !genome.scalars || !genome.infra || !genome.infra.fields || !genome.infra.fields.spawn) return def;
  if (genome.scalars.spawnRelocateGate < 0) return def;
  const walls = roomGeo.walls;
  const swamps = roomGeo.swamps;
  const sources = roomGeo.sources || [];
  const ctrl = roomGeo.ctrl || null;
  const exits = roomGeo.exits || [];
  if (!walls || walls.length < 2500) return def;
  const isWall = (x, y) => (x < 0 || y < 0 || x >= 50 || y >= 50) || walls[y * 50 + x] === 1;
  const isSwamp = (x, y) => Boolean(swamps && swamps[y * 50 + x] === 1);
  const occupied = new Set();
  for (const s of sources) occupied.add(s.x + ',' + s.y);
  if (ctrl) occupied.add(ctrl.x + ',' + ctrl.y);
  const checker = makeSafetyChecker({
    width: 50, height: 50, spawn: def || {x: 25, y: 25}, sources, exitTiles: exits, occupied, isWall,
  });
  const fieldW = genome.infra.fields.spawn;
  const cands = [];
  for (let y = 4; y <= 45; y++) {
    for (let x = 4; x <= 45; x++) {
      if (occupied.has(x + ',' + y)) continue;
      let blocked3 = false;
      let openPlain3 = 0;
      for (let dy = -1; dy <= 1 && !blocked3; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          const ny = y + dy;
          if (isWall(nx, ny)) { blocked3 = true; break; }
          if (!isSwamp(nx, ny)) openPlain3++;
        }
      }
      if (blocked3) continue;
      let d1 = 25, d2 = 25, dSum = 0;
      if (sources.length) {
        const ds = sources.map(s => Math.max(Math.abs(x - s.x), Math.abs(y - s.y))).sort((a, b) => a - b);
        d1 = ds[0];
        d2 = ds.length > 1 ? ds[1] : ds[0];
        for (let i = 0; i < ds.length; i++) dSum += ds[i];
        dSum /= ds.length;
      } else {
        dSum = 25;
      }
      const dCtrl = ctrl ? Math.max(Math.abs(x - ctrl.x), Math.abs(y - ctrl.y)) : 25;
      const feats = [
        -d1 / 25,
        -d2 / 25,
        -dSum / 25,
        -dCtrl / 25,
        dCtrl <= 4 ? 1 : 0,
        openPlain3 / 9,
        isSwamp(x, y) ? -1 : 0,
      ];
      cands.push({x, y, score: scoreSpatialField(fieldW, feats)});
    }
  }
  cands.sort((a, b) => (b.score - a.score) || (a.x - b.x) || (a.y - b.y));
  for (let i = 0; i < cands.length; i++) {
    if (checker(cands[i])) return {x: cands[i].x, y: cands[i].y};
  }
  return def;
}

export {
  canPhysicallyRenew,
  mlp8Score,
  scoreRenewCandidate,
  selectInitialSpawnPos,
  v4CreateFieldContext,
  v4LocalSupplyField,
  v4PickRenewCandidate,
  v4ScoreDropAction,
  v4ScoreTakeResidual,
  v4ScoreTransferResidual,
};
