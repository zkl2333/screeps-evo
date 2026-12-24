/**
 * evo-v4 foot candidate generator, 28-dim continuous-field scorer, and 4-slot hand executor.
 * Supports type 7 (renew spawn), type 8 (free supply/buffer anchors), residual 8-neuron
 * take/give/drop MLPs, takeExecGate, and same-tick pick/drop physical anti-cancel guard.
 */
import {scoreFootCandidate, scoreWorkOption, v4Clamp01} from './genome-v4.js';
import {pv4CountPart, pv4EnergyType, pv4OkCode, pv4SlotState} from './physics-v4.js';
import {
  canPhysicallyRenew, v4CreateFieldContext, v4LocalSupplyField,
  v4ScoreDropAction, v4ScoreTakeResidual, v4ScoreTransferResidual,
} from './supply-v4.js';
import {getEstimatedResTicks, sameRoomCheb, worldCheb} from './world-v4.js';

function v4EnergyOf(obj) {
  if (!obj) return 0;
  const eT = pv4EnergyType();
  if (obj.amount !== undefined && obj.structureType === undefined) return obj.amount || 0;
  const st = obj.store;
  return st ? (typeof st.getUsedCapacity === 'function' ? (st.getUsedCapacity(eT) || 0) : (st[eT] || 0)) : 0;
}

function v4FreeOf(obj) {
  const st = obj && obj.store;
  return st && typeof st.getFreeCapacity === 'function' ? (st.getFreeCapacity(pv4EnergyType()) || 0) : 0;
}

function v4CapOf(obj) {
  const st = obj && obj.store;
  return st && typeof st.getCapacity === 'function' ? (st.getCapacity(pv4EnergyType()) || 0) : 0;
}

function v4IsNearAny(pos, list, range) {
  for (let i = 0; i < list.length; i++) {
    if (sameRoomCheb(pos, list[i].pos || list[i]) <= range) return true;
  }
  return false;
}

function v4CreepStats(creep) {
  const work = pv4CountPart(creep, typeof WORK !== 'undefined' ? WORK : 'work');
  const carryParts = pv4CountPart(creep, typeof CARRY !== 'undefined' ? CARRY : 'carry');
  const move = pv4CountPart(creep, typeof MOVE !== 'undefined' ? MOVE : 'move');
  const claim = pv4CountPart(creep, typeof CLAIM !== 'undefined' ? CLAIM : 'claim');
  const energy = v4EnergyOf(creep);
  const cap = carryParts * 50;
  return {
    work, carryParts, move, claim, energy, cap, free: Math.max(0, cap - energy),
    bodyCost: work * 100 + carryParts * 50 + move * 50 + claim * 600,
    energyRatio: cap > 0 ? energy / cap : 0, isImmobile: move === 0,
  };
}

function v4EnsureFieldCtx(ctx, fallbackCreep = null, fallbackSt = null) {
  if (ctx.fieldCtx) return ctx.fieldCtx;
  const sm = new Map(ctx.statsMap || []);
  for (const c of ctx.livingCreeps || []) {
    if (c && !sm.has(c)) sm.set(c, c === fallbackCreep && fallbackSt ? fallbackSt : v4CreepStats(c));
  }
  if (fallbackCreep && !sm.has(fallbackCreep)) sm.set(fallbackCreep, fallbackSt || v4CreepStats(fallbackCreep));
  return v4CreateFieldContext(ctx, sm);
}

function v4ResolveSourcePos(cand, creep, contOccupants) {
  if (!cand || cand.type !== 0 || !cand.snapConts || !cand.snapConts.length) return cand;
  const myKey = creep ? (creep.id || creep.name) : null;
  for (let i = 0; i < cand.snapConts.length; i++) {
    const ct = cand.snapConts[i];
    const occKey = contOccupants ? contOccupants.get(ct.posKey) : null;
    if (!occKey || (myKey && occKey === myKey)) return {...cand, pos: ct.pos, range: 0};
  }
  return cand;
}

function v4BuildFootCandidates(ctx, claimedCounts, claimedEnergy, forCreep = null) {
  const {sources, drops, tombs, ruins, structs, sites, ctrl, room, spawn} = ctx;
  const homeRN = (room && room.name) || (ctrl && ctrl.pos && ctrl.pos.roomName) || null;
  const spnT = typeof STRUCTURE_SPAWN !== 'undefined' ? STRUCTURE_SPAWN : 'spawn';
  const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const eAvail = (room && room.energyAvailable) || 0;
  const eCap = Math.max(1, (room && room.energyCapacityAvailable) || 1);
  const eUrgency = v4Clamp01(Math.max(0, eCap - eAvail) / eCap);
  const now = typeof Game !== 'undefined' && Game && typeof Game.time === 'number' ? Game.time : 0;
  const fieldCtx = ctx.fieldCtx || v4EnsureFieldCtx(ctx);
  const fAt = (pos, rn, excl) => v4LocalSupplyField(pos, rn || (pos && pos.roomName) || homeRN, fieldCtx, excl ? {excludeCreep: excl} : undefined);
  const cands = [];
  const builtConts = structs.filter(s => s && s.structureType === contT);
  const stFor = forCreep ? ((ctx.statsMap && ctx.statsMap.get(forCreep)) || v4CreepStats(forCreep)) : null;

  for (const s of sources) {
    if ((s.energy || 0) <= 0 && (s.ticksToRegeneration || 999) > 30) continue;
    const snapConts = [];
    let hasFreeAdjCont = false;
    for (let i = 0; i < builtConts.length; i++) {
      const ct = builtConts[i];
      if (sameRoomCheb(s.pos, ct.pos) <= 1) {
        snapConts.push({pos: ct.pos, posKey: `${(ct.pos && ct.pos.roomName) || homeRN || ''}:${ct.pos.x},${ct.pos.y}`});
        if (v4FreeOf(ct) > 0) hasFreeAdjCont = true;
      }
    }
    const openAdj = (ctx.srcOpenAdj && ctx.srcOpenAdj.get(s.id)) || 1;
    const base = {
      id: s.id, type: 0, pos: s.pos, srcPos: s.pos, rawSourcePos: s.pos, openAdj, range: 1, target: s, snapConts, hasFreeAdjCont,
      valueNorm: (s.energy || 0) > 0 ? v4Clamp01(s.energy / 3000) : 0.2,
      claimedLoad: (claimedCounts.get(s.id) || 0) / Math.max(1, openAdj), urgency: 0, supplyField: fAt(s.pos),
    };
    cands.push(forCreep ? v4ResolveSourcePos(base, forCreep, ctx.contOccupants) : base);
  }
  for (const d of drops) {
    if ((d.amount || 0) < 15) continue;
    cands.push({
      id: d.id, type: 1, pos: d.pos, range: 1, target: d, valueNorm: v4Clamp01(d.amount / 500),
      claimedLoad: (claimedEnergy.get(d.id) || 0) / Math.max(1, d.amount),
      urgency: d.amount >= 100 ? v4Clamp01(0.4 + d.amount / 300) : v4Clamp01(d.amount / 200), supplyField: fAt(d.pos),
    });
  }
  for (const t of tombs) {
    const e = v4EnergyOf(t);
    if (e >= 15) cands.push({id: t.id, type: 1, pos: t.pos, range: 1, target: t, valueNorm: v4Clamp01(e / 500), claimedLoad: (claimedEnergy.get(t.id) || 0) / Math.max(1, e), urgency: 0.7, supplyField: fAt(t.pos)});
  }
  for (const r of ruins) {
    const e = v4EnergyOf(r);
    if (e >= 15) cands.push({id: r.id, type: 1, pos: r.pos, range: 1, target: r, valueNorm: v4Clamp01(e / 500), claimedLoad: (claimedEnergy.get(r.id) || 0) / Math.max(1, e), urgency: 0.5, supplyField: fAt(r.pos)});
  }
  for (const s of structs) {
    const st = s.structureType;
    const sRoom = (s.pos && s.pos.roomName) || homeRN;
    const inHome = !homeRN || !sRoom || sRoom === homeRN;
    if (st === contT || st === storT) {
      const e = v4EnergyOf(s), free = v4FreeOf(s), sf = fAt(s.pos, sRoom);
      const adjSrc = sf.dSrc <= 1 / 25 + 1e-9;
      const inCtrlZone = inHome && sf.dCtrl <= 3 / 25 + 1e-9;
      if (e >= 20) {
        cands.push({id: 'take:' + s.id, rawId: s.id, type: 1, isContainer: st === contT, pos: s.pos, range: 1, target: s, valueNorm: v4Clamp01(e / 500), claimedLoad: (claimedEnergy.get('take:' + s.id) || 0) / Math.max(1, e), urgency: adjSrc ? 0.45 : 0.1, supplyField: sf});
      }
      if (inHome && free > 0 && (inCtrlZone || st === storT)) {
        cands.push({id: 'put:' + s.id, rawId: s.id, type: 2, pos: s.pos, range: 1, target: s, valueNorm: v4Clamp01(free / 300), claimedLoad: (claimedEnergy.get('put:' + s.id) || 0) / Math.max(1, free), urgency: 0.25, supplyField: sf});
      } else if (st === contT && free > 0) {
        cands.push({id: 'buf:' + s.id, rawId: s.id, type: 8, pos: s.pos, range: 1, target: s, valueNorm: v4Clamp01(free / 300), claimedLoad: (claimedEnergy.get('buf:' + s.id) || 0) / Math.max(1, free), urgency: 0.25, supplyField: sf});
      }
    }
    if (inHome && (st === spnT || st === extT)) {
      const free = v4FreeOf(s);
      if (free > 0) cands.push({id: 'put:' + s.id, rawId: s.id, type: 2, pos: s.pos, range: 1, target: s, valueNorm: v4Clamp01(free / 300), claimedLoad: (claimedEnergy.get('put:' + s.id) || 0) / Math.max(1, free), urgency: 0.55 + 0.45 * eUrgency, supplyField: fAt(s.pos, sRoom)});
    }
    if ((st === contT || st === roadT) && s.hitsMax > 0 && s.hits < s.hitsMax * 0.6) {
      cands.push({id: 'rep:' + s.id, rawId: s.id, type: 3, pos: s.pos, range: 3, target: s, valueNorm: v4Clamp01(1 - s.hits / s.hitsMax), claimedLoad: (claimedCounts.get('rep:' + s.id) || 0) / 2, urgency: v4Clamp01(1 - s.hits / s.hitsMax), supplyField: fAt(s.pos, sRoom)});
    }
  }
  for (const si of sites) {
    const progRatio = (si.progress || 0) / Math.max(1, si.progressTotal || 1);
    const urgency = si.structureType === extT ? 0.75 : (si.structureType === contT ? 0.6 : 0.3);
    cands.push({id: si.id, type: 3, pos: si.pos, range: 3, target: si, valueNorm: 0.2 + 0.8 * v4Clamp01(progRatio), claimedLoad: (claimedCounts.get(si.id) || 0) / 3, urgency, supplyField: fAt(si.pos)});
  }
  if (ctrl) cands.push({id: ctrl.id, type: 4, pos: ctrl.pos, range: 3, target: ctrl, valueNorm: 1, claimedLoad: (claimedCounts.get(ctrl.id) || 0) / 6, urgency: (ctrl.ticksToDowngrade || 99999) < 3000 ? 1 : 0, supplyField: fAt(ctrl.pos)});
  if (spawn && forCreep && stFor && canPhysicallyRenew(spawn, forCreep, stFor, eAvail)) {
    const rid = 'renew:' + (spawn.id || 'spawn'), need = v4Clamp01(1 - forCreep.ticksToLive / 1500);
    cands.push({id: rid, type: 7, pos: spawn.pos, range: 1, target: spawn, valueNorm: need, claimedLoad: (claimedCounts.get(rid) || 0) / 2, urgency: need, supplyField: fAt(spawn.pos, homeRN)});
  }
  if (!stFor || stFor.energy > 0) {
    for (const other of ctx.livingCreeps || []) {
      if (!other || other === forCreep || other.spawning || !other.pos) continue;
      const ost = (ctx.statsMap && ctx.statsMap.get(other)) || v4CreepStats(other);
      if (ost.work <= 0) continue;
      const fid = 'feed:' + (other.id || other.name);
      cands.push({
        id: fid, type: 8, pos: other.pos, range: 1, target: other,
        valueNorm: v4Clamp01((ost.work * (1 - ost.energyRatio)) / 4),
        claimedLoad: (claimedEnergy.get(fid) || 0) / 200, urgency: v4Clamp01(ost.work / 4),
        supplyField: fAt(other.pos, other.pos.roomName || homeRN, other),
      });
    }
  }
  const intel = ctx.intel || {}, visibleMap = ctx.visibleRoomSet || new Set(), activeRem = ctx.activeRemoteRooms || new Set();
  for (const adjName of Object.keys(intel)) {
    const e = intel[adjName];
    if (!e) continue;
    if (!e.seen) {
      cands.push({id: 'exp:' + adjName, type: 6, subKind: 'explore', pos: {x: 25, y: 25, roomName: adjName}, range: 20, valueNorm: 1, claimedLoad: claimedCounts.get('exp:' + adjName) || 0, urgency: 0.6});
      continue;
    }
    if (!e.safe) continue;
    if (!visibleMap.has(adjName)) {
      for (const rs of e.sources || []) {
        const sc = e.srcContMap && e.srcContMap[rs.id], srcPos = {x: rs.x, y: rs.y, roomName: adjName};
        cands.push({
          id: rs.id, type: 0, pos: sc ? {x: sc.x, y: sc.y, roomName: adjName} : srcPos, srcPos, rawSourcePos: srcPos,
          openAdj: rs.openAdj || 1, range: sc ? 0 : 1, remoteDark: true, hasFreeAdjCont: false,
          valueNorm: 0.9, claimedLoad: (claimedCounts.get(rs.id) || 0) / Math.max(1, rs.openAdj || 1), urgency: 0,
        });
        if (sc || activeRem.has(adjName)) {
          const id = 'remtake:' + rs.id;
          cands.push({id, type: 1, remoteAnchor: true, pos: srcPos, range: 2, valueNorm: sc ? 0.75 : 0.55, claimedLoad: (claimedEnergy.get(id) || 0) / 500, urgency: 0.45});
        }
      }
    }
    if (e.ctrl && !e.ctrl.my) {
      const estRes = getEstimatedResTicks(e, now);
      if (estRes < 4500) {
        cands.push({id: 'res:' + adjName, type: 6, subKind: 'reserve', pos: {x: e.ctrl.x, y: e.ctrl.y, roomName: adjName}, range: 1, valueNorm: v4Clamp01(1 - estRes / 5000), claimedLoad: (claimedCounts.get('res:' + adjName) || 0) / 2, urgency: estRes < 1000 ? 0.9 : 0.3});
      }
    }
  }
  return cands;
}

function v4ScoreAndPickFoot(creep, st, candidates, genome, claimScale, nearContEnergy, contOccupants, satInfo = null, footCtx = null) {
  const prevId = creep.memory ? creep.memory.lt : null;
  const cRoom = (creep.pos && creep.pos.roomName) || (creep.room && creep.room.name) || null;
  const pureClaim = st.claim > 0 && st.work === 0 && st.carryParts === 0;
  const roomCap = Math.max(300, (footCtx && footCtx.roomEnergyCap) || 300);
  const roomAvail = footCtx && footCtx.roomEnergyAvail !== undefined ? footCtx.roomEnergyAvail : 0;
  const ttlRatio = v4Clamp01((creep.ticksToLive !== undefined && creep.ticksToLive !== null ? creep.ticksToLive : 1500) / 1500);
  const costRatio = v4Clamp01((st.bodyCost || 0) / roomCap);
  const selfVec = [v4Clamp01(st.work / 10), v4Clamp01(st.carryParts / 16), v4Clamp01(st.move / 16), v4Clamp01(st.claim / 4), st.energyRatio, st.isImmobile ? 1 : 0];
  let best = null, bestScore = -Infinity;
  for (const rawCand of candidates) {
    const c = rawCand.type === 0 ? v4ResolveSourcePos(rawCand, creep, contOccupants) : rawCand;
    if (pureClaim) {
      if (!(c.type === 6 && c.subKind === 'reserve')) continue;
    } else if (c.type === 0) {
      if (st.work <= 0) continue;
      const atSrc = sameRoomCheb(creep.pos, c.rawSourcePos || c.srcPos || c.pos) <= 1;
      if (!atSrc && satInfo) {
        const curWork = (satInfo.seatedWork.get(c.id) || 0) + (satInfo.claimedWork.get(c.id) || 0);
        const curCnt = (satInfo.seatedCount.get(c.id) || 0) + (satInfo.enrouteCounts.get(c.id) || 0);
        if (curWork >= 6 || curCnt >= (c.openAdj !== undefined ? c.openAdj : Infinity)) continue;
      }
      if (st.move > 0 && st.carryParts > 0 && st.free <= 0 && !(c.hasFreeAdjCont && atSrc)) continue;
    } else if (c.type === 1) {
      const onSrcCont = c.isContainer && st.work > 0 && c.supplyField && c.supplyField.dSrc <= 1 / 25 + 1e-9 && sameRoomCheb(creep.pos, c.pos) <= 1;
      if (st.free <= 0 || onSrcCont) continue;
    } else if (c.type === 2 && st.energy <= 0) continue;
    else if (c.type === 3 || c.type === 4) {
      if (st.work <= 0 || (st.energy <= 0 && st.carryParts <= 0) || (st.move > 0 && st.energy === 0 && !nearContEnergy)) continue;
    } else if (c.type === 5 && (st.move <= 0 || c.claimed)) continue;
    else if (c.type === 6) {
      if (c.subKind === 'explore' && !(st.move > 0 && st.energy === 0 && st.claim === 0 && !st.isImmobile)) continue;
      if (c.subKind === 'reserve' && st.claim < 1) continue;
    } else if (c.type === 7 && (genome.scalars.renewFootBias <= -20 || !canPhysicallyRenew(c.target, creep, st, roomAvail))) continue;
    else if (c.type === 8 && (genome.scalars.feedFootBias <= -20 || st.energy <= 0 || c.target === creep)) continue;

    const tRoom = (c.pos && c.pos.roomName) || cRoom;
    const isLocked = prevId && prevId === c.id ? 1 : 0;
    const f = c.supplyField || (footCtx && footCtx.fieldCtx ? v4LocalSupplyField(c.pos, tRoom, footCtx.fieldCtx) : null);
    const vec = [
      selfVec[0], selfVec[1], selfVec[2], selfVec[3], selfVec[4], selfVec[5],
      c.type === 0 ? 1 : 0, c.type === 1 ? 1 : 0, c.type === 2 ? 1 : 0, c.type === 3 ? 1 : 0,
      c.type === 4 ? 1 : 0, c.type === 5 ? 1 : 0, c.type === 6 ? 1 : 0,
      v4Clamp01(worldCheb(creep.pos, c.pos, cRoom, tRoom) / 100), cRoom && tRoom && cRoom !== tRoom ? 1 : 0,
      c.valueNorm, v4Clamp01(c.claimedLoad * claimScale), c.urgency, isLocked,
      ttlRatio, costRatio, c.type === 7 ? 1 : 0, c.type === 8 ? 1 : 0,
      f ? f.dSrc : 1, f ? f.dCtrl : 1, f ? f.dSite : 1, f ? f.hungryWork : 0, f ? f.localPile : 0,
    ];
    let score = scoreFootCandidate(genome, vec);
    if (isLocked) score += genome.scalars.footStickiness;
    if (c.type === 5) score += genome.scalars.tugPriorityBias;
    if (c.type === 7) score += genome.scalars.renewFootBias;
    if (c.type === 8) score += genome.scalars.feedFootBias;
    if (score > bestScore) { bestScore = score; best = c; }
  }
  return best;
}

function runCreepHandSlots(creep, st, ctx, genome, tc, tickLocks) {
  const slot = pv4SlotState(creep, tc), okCode = pv4OkCode(), eT = pv4EnergyType();
  const {sources, drops, tombs, ruins, structs, sites, ctrl, livingCreeps, mem} = ctx;
  const homeRN = (ctx.room && ctx.room.name) || (ctrl && ctrl.pos && ctrl.pos.roomName) || null;
  const cRoom = (creep.pos && creep.pos.roomName) || (creep.room && creep.room.name) || homeRN;
  const spnT = typeof STRUCTURE_SPAWN !== 'undefined' ? STRUCTURE_SPAWN : 'spawn';
  const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const fieldCtx = v4EnsureFieldCtx(ctx, creep, st);
  const workN = v4Clamp01(st.work / 6), carryN = v4Clamp01(st.carryParts / 10);

  const tryWork = () => {
    if (slot.work || st.work <= 0) return null;
    const opts = [], curRatio = st.cap > 0 ? slot.estCarry / st.cap : 0, imm = st.isImmobile ? 1 : 0;
    for (const s of sources) {
      if ((s.energy || 0) > 0 && sameRoomCheb(creep.pos, s.pos) <= 1) opts.push({kind: 'harvest', target: s, score: scoreWorkOption(genome, 0, [1, 1 - curRatio, v4Clamp01(s.energy / 3000), imm])});
    }
    if (slot.estCarry > 0) {
      for (const si of sites) {
        if (sameRoomCheb(creep.pos, si.pos) <= 3) opts.push({kind: 'build', target: si, score: scoreWorkOption(genome, 1, [1, curRatio, 0.2 + 0.8 * v4Clamp01((si.progress || 0) / Math.max(1, si.progressTotal || 1)), imm])});
      }
      for (const su of structs) {
        if (su.hitsMax > 0 && su.hits < su.hitsMax * 0.8 && sameRoomCheb(creep.pos, su.pos) <= 3) opts.push({kind: 'repair', target: su, score: scoreWorkOption(genome, 2, [1, curRatio, v4Clamp01(1 - su.hits / su.hitsMax), imm])});
      }
      if (ctrl && sameRoomCheb(creep.pos, ctrl.pos) <= 3) opts.push({kind: 'upgrade', target: ctrl, score: scoreWorkOption(genome, 3, [1, curRatio, (ctrl.ticksToDowngrade || 99999) < 3000 ? 1 : 0, imm])});
    }
    if (!opts.length) return null;
    opts.sort((a, b) => b.score - a.score);
    const best = opts[0];
    const res = best.kind === 'harvest' ? creep.harvest(best.target)
      : (best.kind === 'build' ? creep.build(best.target) : (best.kind === 'repair' ? creep.repair(best.target) : creep.upgradeController(best.target)));
    if (res !== okCode) return null;
    slot.work = true;
    if (best.kind === 'harvest') {
      slot.harvestedSourceId = best.target.id;
      const mined = Math.min(best.target.energy || 0, st.work * 2);
      mem.harvestedEnergy = (mem.harvestedEnergy || 0) + mined;
      const sRoom = (best.target.room && best.target.room.name) || (best.target.pos && best.target.pos.roomName) || homeRN;
      if (homeRN && sRoom && sRoom !== homeRN) mem.remoteHarvestedEnergy = (mem.remoteHarvestedEnergy || 0) + mined;
    }
    return best.kind;
  };

  const adjActiveSrc = st.work > 0 ? (sources.find(s => (s.energy || 0) > 0 && sameRoomCheb(creep.pos, s.pos) <= 1) || null) : null;
  let didWork = (adjActiveSrc && slot.estCarry === 0) ? tryWork() : null;

  let didTake = false;
  const carryFreeNow = Math.max(0, st.cap - slot.estCarry);
  if (!slot.take && carryFreeNow > 0) {
    const blockedContIds = new Set();
    if (slot.harvestedSourceId) {
      for (const s of structs) if (s.structureType === contT && sameRoomCheb(s.pos, adjActiveSrc ? adjActiveSrc.pos : creep.pos) <= 1) blockedContIds.add(s.id);
    }
    const freeRatio = st.cap > 0 ? carryFreeNow / st.cap : 0, takeOpts = [];
    const pushTake = (kind, target, avail, leg, isDrop, isStruct, f) => {
      takeOpts.push({kind, target, avail, score: v4ScoreTakeResidual(genome, leg, [workN, carryN, freeRatio, isDrop ? 1 : 0, isStruct ? 1 : 0, v4Clamp01(avail / 500), f.dSrc, f.dCtrl, f.dSite, f.hungryWork])});
    };
    for (const d of drops) {
      if ((d.amount || 0) > 0 && sameRoomCheb(creep.pos, d.pos) <= 1) pushTake('pickup', d, d.amount, [1, 0, v4Clamp01(d.amount / 200), 0, 0, freeRatio], true, false, v4LocalSupplyField(d.pos, d.pos.roomName || cRoom, fieldCtx, {excludeCreep: creep}));
    }
    for (const t of tombs) {
      const e = v4EnergyOf(t);
      if (e > 0 && sameRoomCheb(creep.pos, t.pos) <= 1) pushTake('withdraw', t, e, [1, 0, v4Clamp01(e / 200), 0, 0, freeRatio], false, false, v4LocalSupplyField(t.pos, t.pos.roomName || cRoom, fieldCtx, {excludeCreep: creep}));
    }
    for (const r of ruins) {
      const e = v4EnergyOf(r);
      if (e > 0 && sameRoomCheb(creep.pos, r.pos) <= 1) pushTake('withdraw', r, e, [0, 1, v4Clamp01(e / 200), 0, 0, freeRatio], false, false, v4LocalSupplyField(r.pos, r.pos.roomName || cRoom, fieldCtx, {excludeCreep: creep}));
    }
    for (const s of structs) {
      if ((s.structureType !== contT && s.structureType !== storT) || sameRoomCheb(creep.pos, s.pos) > 1 || blockedContIds.has(s.id)) continue;
      const f = v4LocalSupplyField(s.pos, s.pos.roomName || cRoom, fieldCtx, {excludeCreep: creep});
      const adjSrc = f.dSrc <= 1 / 25 + 1e-9;
      const e = v4EnergyOf(s);
      if ((adjSrc && adjActiveSrc && s.structureType === contT) || e < 20) continue;
      pushTake('withdraw', s, e, [0, 0, v4Clamp01(e / 500), adjSrc ? 1 : 0, ctrl && sameRoomCheb(s.pos, ctrl.pos) <= 3 ? 1 : 0, freeRatio], false, true, f);
    }
    if (takeOpts.length) {
      takeOpts.sort((a, b) => b.score - a.score);
      const best = takeOpts[0];
      if (best.score >= genome.scalars.takeExecGate && (best.kind === 'pickup' ? creep.pickup(best.target) : creep.withdraw(best.target, eT)) === okCode) {
        slot.take = true; slot.withdrewFromId = best.target.id; slot.estCarry += Math.min(carryFreeNow, best.avail); didTake = true;
      }
    }
  }
  if (!didWork) didWork = tryWork();

  let didTransfer = false;
  if (!slot.transfer && slot.estCarry > 0) {
    const giverRatio = st.cap > 0 ? slot.estCarry / st.cap : 0, xferOpts = [];
    for (const s of structs) {
      const t = s.structureType;
      if (sameRoomCheb(creep.pos, s.pos) > 1 || (slot.withdrewFromId && s.id === slot.withdrewFromId) || (t !== spnT && t !== extT && t !== contT && t !== storT)) continue;
      const free = tc.remainingNeed.has(s.id) ? tc.remainingNeed.get(s.id) : v4FreeOf(s);
      if (free <= 0) continue;
      const f = v4LocalSupplyField(s.pos, s.pos.roomName || cRoom, fieldCtx, {excludeCreep: creep});
      const isSpnExt = (t === spnT || t === extT) ? 1 : 0;
      const isCtrlBuf = ((t === contT || t === storT) && ctrl && sameRoomCheb(s.pos, ctrl.pos) <= 3) ? 1 : 0;
      const leg8 = [isSpnExt, isCtrlBuf, (t === contT && f.dSrc <= 1 / 25 + 1e-9) ? 1 : 0, 0, v4Clamp01(free / Math.max(1, v4CapOf(s))), isSpnExt, 0, ctrl ? v4Clamp01(worldCheb(s.pos, ctrl.pos) / 25) : 1];
      xferOpts.push({isDrop: false, target: s, free, isCreep: false, isSpnExt: Boolean(isSpnExt), score: v4ScoreTransferResidual(genome, leg8, [workN, carryN, giverRatio, 0, 1, v4Clamp01(free / 500), f.dSrc, f.dCtrl, f.dSite, f.hungryWork])});
    }
    const myKey = creep.id || creep.name, allowFreeXfer = genome.scalars.freeTransferBias > -20;
    for (const other of livingCreeps) {
      if (!other || other === creep || sameRoomCheb(creep.pos, other.pos) > 1) continue;
      const oKey = other.id || other.name;
      if (tickLocks.creepTransfers.has(oKey + '->' + myKey)) continue;
      const ost = (ctx.statsMap && ctx.statsMap.get(other)) || v4CreepStats(other);
      if (ost.work <= 0 || ost.carryParts <= 0) continue;
      const inWorkZone = ost.isImmobile || v4IsNearAny(other.pos, sources, 1) || v4IsNearAny(other.pos, sites, 3) || (ctrl && sameRoomCheb(other.pos, ctrl.pos) <= 3);
      if (!inWorkZone && !allowFreeXfer) continue;
      const oSlot = pv4SlotState(other, tc), oFree = Math.max(0, ost.cap - oSlot.estCarry);
      if (oFree <= 0 || (ost.cap > 0 ? oSlot.estCarry / ost.cap : 1) >= giverRatio) continue;
      const f = v4LocalSupplyField(other.pos, other.pos.roomName || cRoom, fieldCtx, {excludeCreep: creep});
      const leg8 = [0, 0, 0, 1, v4Clamp01(oFree / Math.max(1, ost.cap)), ost.isImmobile ? 1 : 0, ost.isImmobile ? 1 : 0, ctrl ? v4Clamp01(worldCheb(other.pos, ctrl.pos) / 25) : 1];
      let sc = v4ScoreTransferResidual(genome, leg8, [workN, carryN, giverRatio, 1, 0, v4Clamp01(oFree / 500), f.dSrc, f.dCtrl, f.dSite, f.hungryWork]);
      if (!inWorkZone) sc += genome.scalars.freeTransferBias;
      xferOpts.push({isDrop: false, target: other, free: oFree, isCreep: true, otherKey: oKey, otherSlot: oSlot, score: sc});
    }
    if (!didTake && !slot.harvestedSourceId && genome.scalars.dropActionBias > -20) {
      const fs = v4LocalSupplyField(creep.pos, cRoom, fieldCtx, {excludeCreep: creep});
      const dropScore = v4ScoreDropAction(genome, [workN, carryN, giverRatio, st.isImmobile ? 1 : 0, fs.dSrc, fs.dCtrl, fs.dSite, fs.hungryWork, fs.localPile, cRoom === homeRN ? 1 : 0]);
      if (dropScore > 0) xferOpts.push({isDrop: true, score: dropScore});
    }
    if (xferOpts.length) {
      xferOpts.sort((a, b) => b.score - a.score);
      const best = xferOpts[0];
      if (best.isDrop) {
        if (typeof creep.drop === 'function' && creep.drop(eT) === okCode) {
          slot.transfer = true; slot.estCarry = 0; mem.dropActions = (mem.dropActions || 0) + 1; didTransfer = true;
        }
      } else {
        const amt = Math.min(slot.estCarry, best.free);
        if (amt > 0 && creep.transfer(best.target, eT, amt) === okCode) {
          slot.transfer = true; slot.estCarry = Math.max(0, slot.estCarry - amt);
          if (best.isCreep) { tickLocks.creepTransfers.add(myKey + '->' + best.otherKey); best.otherSlot.estCarry += amt; }
          else { tc.remainingNeed.set(best.target.id, Math.max(0, best.free - amt)); if (best.isSpnExt) mem.deliveredSpawnEnergy = (mem.deliveredSpawnEnergy || 0) + amt; }
          didTransfer = true;
        }
      }
    }
  }
  let didClaim = false;
  if (!slot.claim && st.claim >= 1 && creep.room && creep.room.controller && !creep.room.controller.my) {
    const rCtrl = creep.room.controller;
    if (sameRoomCheb(creep.pos, rCtrl.pos) <= 1 && typeof creep.reserveController === 'function' && creep.reserveController(rCtrl) === okCode) {
      slot.claim = true; mem.reserveActions = (mem.reserveActions || 0) + 1; didClaim = true;
    }
  }
  return {didWork: Boolean(didWork), didTake, didTransfer, didClaim, handCount: (didWork ? 1 : 0) + (didTake ? 1 : 0) + (didTransfer ? 1 : 0) + (didClaim ? 1 : 0)};
}

export {runCreepHandSlots, v4BuildFootCandidates, v4CreepStats, v4EnergyOf, v4IsNearAny, v4ResolveSourcePos, v4ScoreAndPickFoot};
