/**
 * evo-v4 foot candidate generator, 19-dim physical-mask scorer, and 4-slot concurrent hand executor.
 * Uses sameRoomCheb for every hand/action distance and worldCheb for cross-room foot scoring.
 * Enforces anti-pingpong locks, container snapping, completion-first building, and CLAIM slot.
 */
import {
  scoreFootCandidate,
  scoreTakeOption,
  scoreTransferOption,
  scoreWorkOption,
  v4Clamp01,
} from './genome-v4.js';
import {pv4CountPart, pv4EnergyType, pv4OkCode, pv4SlotState} from './physics-v4.js';
import {getEstimatedResTicks, sameRoomCheb, worldCheb} from './world-v4.js';

function v4EnergyOf(obj) {
  if (!obj) return 0;
  const eT = pv4EnergyType();
  if (obj.amount !== undefined && obj.structureType === undefined) return obj.amount || 0;
  const st = obj.store;
  if (!st) return 0;
  return typeof st.getUsedCapacity === 'function' ? (st.getUsedCapacity(eT) || 0) : (st[eT] || 0);
}

function v4FreeOf(obj) {
  if (!obj || !obj.store) return 0;
  const eT = pv4EnergyType();
  return typeof obj.store.getFreeCapacity === 'function' ? (obj.store.getFreeCapacity(eT) || 0) : 0;
}

function v4CapOf(obj) {
  if (!obj || !obj.store) return 0;
  const eT = pv4EnergyType();
  return typeof obj.store.getCapacity === 'function' ? (obj.store.getCapacity(eT) || 0) : 0;
}

function v4IsNearAny(pos, list, range) {
  for (let i = 0; i < list.length; i++) {
    if (sameRoomCheb(pos, list[i].pos || list[i]) <= range) return true;
  }
  return false;
}

function v4CreepStats(creep) {
  const workT = typeof WORK !== 'undefined' ? WORK : 'work';
  const carryT = typeof CARRY !== 'undefined' ? CARRY : 'carry';
  const moveT = typeof MOVE !== 'undefined' ? MOVE : 'move';
  const claimT = typeof CLAIM !== 'undefined' ? CLAIM : 'claim';
  const work = pv4CountPart(creep, workT);
  const carryParts = pv4CountPart(creep, carryT);
  const move = pv4CountPart(creep, moveT);
  const claim = pv4CountPart(creep, claimT);
  const energy = v4EnergyOf(creep);
  const cap = carryParts * 50;
  const free = Math.max(0, cap - energy);
  return {
    work, carryParts, move, claim, energy, cap, free,
    energyRatio: cap > 0 ? energy / cap : 0,
    isImmobile: move === 0,
  };
}

function v4ResolveSourcePos(cand, creep, contOccupants) {
  if (!cand || cand.type !== 0 || !cand.snapConts || !cand.snapConts.length) return cand;
  const myKey = creep ? (creep.id || creep.name) : null;
  for (let i = 0; i < cand.snapConts.length; i++) {
    const ct = cand.snapConts[i];
    const occKey = contOccupants ? contOccupants.get(ct.posKey) : null;
    if (!occKey || (myKey && occKey === myKey)) {
      return {...cand, pos: ct.pos, range: 0};
    }
  }
  return cand;
}

function v4BuildFootCandidates(ctx, claimedCounts, claimedEnergy, forCreep = null) {
  const {sources, drops, tombs, ruins, structs, sites, ctrl, room} = ctx;
  const homeRoomName = (room && room.name) || (ctrl && ctrl.pos && ctrl.pos.roomName) || null;
  const spnT = typeof STRUCTURE_SPAWN !== 'undefined' ? STRUCTURE_SPAWN : 'spawn';
  const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const eDeficit = Math.max(0, ((room && room.energyCapacityAvailable) || 0) - ((room && room.energyAvailable) || 0));
  const eUrgency = v4Clamp01(eDeficit / Math.max(1, (room && room.energyCapacityAvailable) || 1));
  const now = typeof Game !== 'undefined' && Game && typeof Game.time === 'number' ? Game.time : 0;
  const cands = [];
  const builtConts = structs.filter(s => s && s.structureType === contT);

  for (const s of sources) {
    if ((s.energy || 0) <= 0 && (s.ticksToRegeneration || 999) > 30) continue;
    const snapConts = [];
    let hasFreeAdjCont = false;
    for (let i = 0; i < builtConts.length; i++) {
      const ct = builtConts[i];
      if (sameRoomCheb(s.pos, ct.pos) <= 1) {
        const rn = (ct.pos && ct.pos.roomName) || homeRoomName || '';
        snapConts.push({pos: ct.pos, posKey: `${rn}:${ct.pos.x},${ct.pos.y}`});
        if (v4FreeOf(ct) > 0) hasFreeAdjCont = true;
      }
    }
    const openAdj = (ctx.srcOpenAdj && ctx.srcOpenAdj.get(s.id)) || 1;
    const base = {
      id: s.id, type: 0, pos: s.pos, srcPos: s.pos, rawSourcePos: s.pos, openAdj, range: 1, target: s, snapConts, hasFreeAdjCont,
      valueNorm: (s.energy || 0) > 0 ? v4Clamp01(s.energy / 3000) : 0.2,
      claimedLoad: (claimedCounts.get(s.id) || 0) / Math.max(1, openAdj),
      urgency: 0,
    };
    cands.push(forCreep ? v4ResolveSourcePos(base, forCreep, ctx.contOccupants) : base);
  }
  for (const d of drops) {
    if ((d.amount || 0) < 15) continue;
    cands.push({
      id: d.id, type: 1, pos: d.pos, range: 1, target: d,
      valueNorm: v4Clamp01(d.amount / 500),
      claimedLoad: (claimedEnergy.get(d.id) || 0) / Math.max(1, d.amount),
      urgency: d.amount >= 100 ? v4Clamp01(0.4 + d.amount / 300) : v4Clamp01(d.amount / 200),
    });
  }
  for (const t of tombs) {
    const e = v4EnergyOf(t);
    if (e < 15) continue;
    cands.push({id: t.id, type: 1, pos: t.pos, range: 1, target: t, valueNorm: v4Clamp01(e / 500), claimedLoad: (claimedEnergy.get(t.id) || 0) / Math.max(1, e), urgency: 0.7});
  }
  for (const r of ruins) {
    const e = v4EnergyOf(r);
    if (e < 15) continue;
    cands.push({id: r.id, type: 1, pos: r.pos, range: 1, target: r, valueNorm: v4Clamp01(e / 500), claimedLoad: (claimedEnergy.get(r.id) || 0) / Math.max(1, e), urgency: 0.5});
  }
  for (const s of structs) {
    const st = s.structureType;
    const inHome = !homeRoomName || !s.pos || !s.pos.roomName || s.pos.roomName === homeRoomName;
    if (st === contT || st === storT) {
      const e = v4EnergyOf(s);
      const free = v4FreeOf(s);
      const nearSrc = v4IsNearAny(s.pos, sources, 1);
      const nearCtrl = Boolean(ctrl && sameRoomCheb(s.pos, ctrl.pos) <= 3);
      if (e >= 20) {
        cands.push({id: 'take:' + s.id, rawId: s.id, type: 1, pos: s.pos, range: 1, target: s, nearSrc, valueNorm: v4Clamp01(e / 500), claimedLoad: (claimedEnergy.get('take:' + s.id) || 0) / Math.max(1, e), urgency: nearSrc ? 0.45 : 0.1});
      }
      if (inHome && free > 0 && (nearCtrl || st === storT)) {
        cands.push({id: 'put:' + s.id, rawId: s.id, type: 2, pos: s.pos, range: 1, target: s, valueNorm: v4Clamp01(free / 300), claimedLoad: (claimedEnergy.get('put:' + s.id) || 0) / Math.max(1, free), urgency: 0.25});
      }
    }
    if (inHome && (st === spnT || st === extT)) {
      const free = v4FreeOf(s);
      if (free > 0) {
        cands.push({id: 'put:' + s.id, rawId: s.id, type: 2, pos: s.pos, range: 1, target: s, valueNorm: v4Clamp01(free / 300), claimedLoad: (claimedEnergy.get('put:' + s.id) || 0) / Math.max(1, free), urgency: 0.55 + 0.45 * eUrgency});
      }
    }
    if ((st === contT || st === roadT) && s.hitsMax > 0 && s.hits < s.hitsMax * 0.6) {
      cands.push({id: 'rep:' + s.id, rawId: s.id, type: 3, pos: s.pos, range: 3, target: s, valueNorm: v4Clamp01(1 - s.hits / s.hitsMax), claimedLoad: (claimedCounts.get('rep:' + s.id) || 0) / 2, urgency: v4Clamp01(1 - s.hits / s.hitsMax)});
    }
  }
  for (const si of sites) {
    const progRatio = (si.progress || 0) / Math.max(1, si.progressTotal || 1);
    const urgency = si.structureType === extT ? 0.75 : (si.structureType === contT ? 0.6 : 0.3);
    cands.push({id: si.id, type: 3, pos: si.pos, range: 3, target: si, valueNorm: 0.2 + 0.8 * v4Clamp01(progRatio), claimedLoad: (claimedCounts.get(si.id) || 0) / 3, urgency});
  }
  if (ctrl) {
    cands.push({id: ctrl.id, type: 4, pos: ctrl.pos, range: 3, target: ctrl, valueNorm: 1, claimedLoad: (claimedCounts.get(ctrl.id) || 0) / 6, urgency: (ctrl.ticksToDowngrade || 99999) < 3000 ? 1 : 0});
  }

  // Adjacent-room exploration, remote dark-room pickup anchors, and controller reservation
  const intel = ctx.intel || {};
  const visibleMap = ctx.visibleRoomSet || new Set();
  const activeRemoteRooms = ctx.activeRemoteRooms || new Set();
  for (const adjName of Object.keys(intel)) {
    const e = intel[adjName];
    if (!e) continue;
    if (!e.seen) {
      const id = 'exp:' + adjName;
      cands.push({
        id, type: 6, subKind: 'explore', pos: {x: 25, y: 25, roomName: adjName}, range: 20,
        valueNorm: 1, claimedLoad: (claimedCounts.get(id) || 0) / 1, urgency: 0.6,
      });
      continue;
    }
    if (!e.safe) continue;
    if (!visibleMap.has(adjName)) {
      for (const rs of e.sources || []) {
        const sc = e.srcContMap && e.srcContMap[rs.id];
        const hasCont = Boolean(sc);
        const srcPos = {x: rs.x, y: rs.y, roomName: adjName};
        cands.push({
          id: rs.id, type: 0, pos: sc ? {x: sc.x, y: sc.y, roomName: adjName} : srcPos, srcPos, rawSourcePos: srcPos,
          openAdj: rs.openAdj || 1, range: sc ? 0 : 1, remoteDark: true, hasFreeAdjCont: false,
          valueNorm: 0.9, claimedLoad: (claimedCounts.get(rs.id) || 0) / Math.max(1, rs.openAdj || 1), urgency: 0,
        });
        if (hasCont || activeRemoteRooms.has(adjName)) {
          const id = 'remtake:' + rs.id;
          cands.push({
            id, type: 1, remoteAnchor: true, pos: srcPos, range: 2,
            valueNorm: hasCont ? 0.75 : 0.55, claimedLoad: (claimedEnergy.get(id) || 0) / 500, urgency: 0.45,
          });
        }
      }
    }
    if (e.ctrl && !e.ctrl.my) {
      const estRes = getEstimatedResTicks(e, now);
      if (estRes < 4500) {
        const id = 'res:' + adjName;
        cands.push({
          id, type: 6, subKind: 'reserve', pos: {x: e.ctrl.x, y: e.ctrl.y, roomName: adjName}, range: 1,
          valueNorm: v4Clamp01(1 - estRes / 5000), claimedLoad: (claimedCounts.get(id) || 0) / 2,
          urgency: estRes < 1000 ? 0.9 : 0.3,
        });
      }
    }
  }
  return cands;
}

function v4ScoreAndPickFoot(creep, st, candidates, genome, claimScale, nearContainerWithEnergy, contOccupants, satInfo = null) {
  const prevId = creep.memory ? creep.memory.lt : null;
  const cRoom = (creep.pos && creep.pos.roomName) || (creep.room && creep.room.name) || null;
  const pureClaim = st.claim > 0 && st.work === 0 && st.carryParts === 0;
  const selfVec = [
    v4Clamp01(st.work / 10), v4Clamp01(st.carryParts / 16), v4Clamp01(st.move / 16),
    v4Clamp01(st.claim / 4), st.energyRatio, st.isImmobile ? 1 : 0,
  ];
  let best = null;
  let bestScore = -Infinity;
  for (const rawCand of candidates) {
    const c = rawCand.type === 0 ? v4ResolveSourcePos(rawCand, creep, contOccupants) : rawCand;
    if (pureClaim) {
      if (!(c.type === 6 && c.subKind === 'reserve')) continue;
    } else if (c.type === 0) {
      if (st.work <= 0) continue;
      const rawSrcPos = c.rawSourcePos || c.srcPos || c.pos;
      const atSrc = sameRoomCheb(creep.pos, rawSrcPos) <= 1;
      if (!atSrc && satInfo) {
        const curWork = (satInfo.seatedWork.get(c.id) || 0) + (satInfo.claimedWork.get(c.id) || 0);
        const curCnt = (satInfo.seatedCount.get(c.id) || 0) + (satInfo.enrouteCounts.get(c.id) || 0);
        const openAdj = c.openAdj !== undefined ? c.openAdj : Infinity;
        if (curWork >= 6 || curCnt >= openAdj) continue;
      }
      const adjFreeCont = Boolean(c.hasFreeAdjCont && atSrc);
      if (st.move > 0 && st.carryParts > 0 && st.free <= 0 && !adjFreeCont) continue;
    } else if (c.type === 1 && (st.free <= 0 || (c.nearSrc && st.work > 0 && sameRoomCheb(creep.pos, c.pos) <= 1))) continue;
    else if (c.type === 2 && st.energy <= 0) continue;
    else if (c.type === 3 || c.type === 4) {
      if (st.work <= 0 || (st.energy <= 0 && st.carryParts <= 0)) continue;
      if (st.move > 0 && st.energy === 0 && !nearContainerWithEnergy) continue;
    } else if (c.type === 5 && (st.move <= 0 || c.claimed)) continue;
    else if (c.type === 6) {
      if (c.subKind === 'explore' && !(st.move > 0 && st.energy === 0 && st.claim === 0 && !st.isImmobile)) continue;
      if (c.subKind === 'reserve' && st.claim < 1) continue;
    }
    const tRoom = (c.pos && c.pos.roomName) || cRoom;
    const isLocked = prevId && prevId === c.id ? 1 : 0;
    const vec = [
      selfVec[0], selfVec[1], selfVec[2], selfVec[3], selfVec[4], selfVec[5],
      c.type === 0 ? 1 : 0, c.type === 1 ? 1 : 0, c.type === 2 ? 1 : 0,
      c.type === 3 ? 1 : 0, c.type === 4 ? 1 : 0, c.type === 5 ? 1 : 0, c.type === 6 ? 1 : 0,
      v4Clamp01(worldCheb(creep.pos, c.pos, cRoom, tRoom) / 100),
      cRoom && tRoom && cRoom !== tRoom ? 1 : 0,
      c.valueNorm, v4Clamp01(c.claimedLoad * claimScale), c.urgency, isLocked,
    ];
    let score = scoreFootCandidate(genome, vec);
    if (isLocked) score += genome.scalars.footStickiness;
    if (c.type === 5) score += genome.scalars.tugPriorityBias;
    if (score > bestScore) { bestScore = score; best = c; }
  }
  return best;
}

function runCreepHandSlots(creep, st, ctx, genome, tc, tickLocks) {
  const slot = pv4SlotState(creep, tc);
  const okCode = pv4OkCode();
  const {sources, drops, tombs, ruins, structs, sites, ctrl, livingCreeps, mem} = ctx;
  const homeRoomName = (ctx.room && ctx.room.name) || (ctrl && ctrl.pos && ctrl.pos.roomName) || null;
  const spnT = typeof STRUCTURE_SPAWN !== 'undefined' ? STRUCTURE_SPAWN : 'spawn';
  const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const eT = pv4EnergyType();

  const tryWork = () => {
    if (slot.work || st.work <= 0) return null;
    const opts = [];
    const curRatio = st.cap > 0 ? slot.estCarry / st.cap : 0;
    const imm = st.isImmobile ? 1 : 0;
    for (const s of sources) {
      if ((s.energy || 0) > 0 && sameRoomCheb(creep.pos, s.pos) <= 1) {
        opts.push({kind: 'harvest', target: s, score: scoreWorkOption(genome, 0, [1, 1 - curRatio, v4Clamp01(s.energy / 3000), imm])});
      }
    }
    if (slot.estCarry > 0) {
      for (const si of sites) {
        if (sameRoomCheb(creep.pos, si.pos) <= 3) {
          const progRatio = (si.progress || 0) / Math.max(1, si.progressTotal || 1);
          opts.push({kind: 'build', target: si, score: scoreWorkOption(genome, 1, [1, curRatio, 0.2 + 0.8 * v4Clamp01(progRatio), imm])});
        }
      }
      for (const su of structs) {
        if (su.hitsMax > 0 && su.hits < su.hitsMax * 0.8 && sameRoomCheb(creep.pos, su.pos) <= 3) {
          opts.push({kind: 'repair', target: su, score: scoreWorkOption(genome, 2, [1, curRatio, v4Clamp01(1 - su.hits / su.hitsMax), imm])});
        }
      }
      if (ctrl && sameRoomCheb(creep.pos, ctrl.pos) <= 3) {
        opts.push({kind: 'upgrade', target: ctrl, score: scoreWorkOption(genome, 3, [1, curRatio, (ctrl.ticksToDowngrade || 99999) < 3000 ? 1 : 0, imm])});
      }
    }
    if (!opts.length) return null;
    opts.sort((a, b) => b.score - a.score);
    const best = opts[0];
    let res = -1;
    if (best.kind === 'harvest') res = creep.harvest(best.target);
    else if (best.kind === 'build') res = creep.build(best.target);
    else if (best.kind === 'repair') res = creep.repair(best.target);
    else if (best.kind === 'upgrade') res = creep.upgradeController(best.target);
    if (res === okCode) {
      slot.work = true;
      if (best.kind === 'harvest') {
        slot.harvestedSourceId = best.target.id;
        const mined = Math.min(best.target.energy || 0, st.work * 2);
        mem.harvestedEnergy = (mem.harvestedEnergy || 0) + mined;
        const sRoom = (best.target.room && best.target.room.name) || (best.target.pos && best.target.pos.roomName) || homeRoomName;
        if (homeRoomName && sRoom && sRoom !== homeRoomName) {
          mem.remoteHarvestedEnergy = (mem.remoteHarvestedEnergy || 0) + mined;
        }
      }
      return best.kind;
    }
    return null;
  };

  let adjActiveSrc = null;
  if (st.work > 0) {
    for (const s of sources) {
      if ((s.energy || 0) > 0 && sameRoomCheb(creep.pos, s.pos) <= 1) { adjActiveSrc = s; break; }
    }
  }
  let didWork = (adjActiveSrc && slot.estCarry === 0) ? tryWork() : null;

  let didTake = false;
  const carryFreeNow = Math.max(0, st.cap - slot.estCarry);
  if (!slot.take && carryFreeNow > 0) {
    const blockedContIds = new Set();
    if (slot.harvestedSourceId) {
      for (const s of structs) {
        if (s.structureType === contT && sameRoomCheb(s.pos, adjActiveSrc ? adjActiveSrc.pos : creep.pos) <= 1) blockedContIds.add(s.id);
      }
    }
    const freeRatio = st.cap > 0 ? carryFreeNow / st.cap : 0;
    const takeOpts = [];
    for (const d of drops) {
      if ((d.amount || 0) > 0 && sameRoomCheb(creep.pos, d.pos) <= 1) {
        takeOpts.push({kind: 'pickup', target: d, avail: d.amount, score: scoreTakeOption(genome, [1, 0, v4Clamp01(d.amount / 200), 0, 0, freeRatio])});
      }
    }
    for (const t of tombs) {
      const e = v4EnergyOf(t);
      if (e > 0 && sameRoomCheb(creep.pos, t.pos) <= 1) {
        takeOpts.push({kind: 'withdraw', target: t, avail: e, score: scoreTakeOption(genome, [1, 0, v4Clamp01(e / 200), 0, 0, freeRatio])});
      }
    }
    for (const r of ruins) {
      const e = v4EnergyOf(r);
      if (e > 0 && sameRoomCheb(creep.pos, r.pos) <= 1) {
        takeOpts.push({kind: 'withdraw', target: r, avail: e, score: scoreTakeOption(genome, [0, 1, v4Clamp01(e / 200), 0, 0, freeRatio])});
      }
    }
    for (const s of structs) {
      if ((s.structureType !== contT && s.structureType !== storT) || sameRoomCheb(creep.pos, s.pos) > 1) continue;
      if (blockedContIds.has(s.id)) continue;
      const nearSrc = v4IsNearAny(s.pos, sources, 1);
      if (nearSrc && adjActiveSrc && s.structureType === contT) continue;
      const e = v4EnergyOf(s);
      if (e < 20) continue;
      const nearCtrl = ctrl && sameRoomCheb(s.pos, ctrl.pos) <= 3 ? 1 : 0;
      takeOpts.push({kind: 'withdraw', target: s, avail: e, score: scoreTakeOption(genome, [0, 0, v4Clamp01(e / 500), nearSrc ? 1 : 0, nearCtrl, freeRatio])});
    }
    if (takeOpts.length) {
      takeOpts.sort((a, b) => b.score - a.score);
      const best = takeOpts[0];
      const res = best.kind === 'pickup' ? creep.pickup(best.target) : creep.withdraw(best.target, eT);
      if (res === okCode) {
        slot.take = true;
        slot.withdrewFromId = best.target.id;
        slot.estCarry += Math.min(carryFreeNow, best.avail);
        didTake = true;
      }
    }
  }

  if (!didWork) didWork = tryWork();

  let didTransfer = false;
  if (!slot.transfer && slot.estCarry > 0) {
    const giverRatio = st.cap > 0 ? slot.estCarry / st.cap : 0;
    const xferOpts = [];
    for (const s of structs) {
      if (sameRoomCheb(creep.pos, s.pos) > 1 || (slot.withdrewFromId && s.id === slot.withdrewFromId)) continue;
      const t = s.structureType;
      if (t !== spnT && t !== extT && t !== contT && t !== storT) continue;
      const free = tc.remainingNeed.has(s.id) ? tc.remainingNeed.get(s.id) : v4FreeOf(s);
      if (free <= 0) continue;
      const isSpnExt = (t === spnT || t === extT) ? 1 : 0;
      const isSrcCont = (t === contT && v4IsNearAny(s.pos, sources, 1)) ? 1 : 0;
      const isCtrlBuf = ((t === contT || t === storT) && ctrl && sameRoomCheb(s.pos, ctrl.pos) <= 3) ? 1 : 0;
      const dCtrl = ctrl ? v4Clamp01(worldCheb(s.pos, ctrl.pos) / 25) : 1;
      xferOpts.push({target: s, free, isCreep: false, isSpnExt: Boolean(isSpnExt), score: scoreTransferOption(genome, [isSpnExt, isCtrlBuf, isSrcCont, 0, v4Clamp01(free / Math.max(1, v4CapOf(s))), isSpnExt, 0, dCtrl])});
    }
    const myKey = creep.id || creep.name;
    for (const other of livingCreeps) {
      if (!other || other === creep || sameRoomCheb(creep.pos, other.pos) > 1) continue;
      const oKey = other.id || other.name;
      if (tickLocks.creepTransfers.has(oKey + '->' + myKey)) continue;
      const ost = v4CreepStats(other);
      if (ost.work <= 0 || ost.carryParts <= 0) continue;
      const inWorkZone = ost.isImmobile || v4IsNearAny(other.pos, sources, 1) || v4IsNearAny(other.pos, sites, 3) || (ctrl && sameRoomCheb(other.pos, ctrl.pos) <= 3);
      if (!inWorkZone) continue;
      const oSlot = pv4SlotState(other, tc);
      const oFree = Math.max(0, ost.cap - oSlot.estCarry);
      if (oFree <= 0 || (ost.cap > 0 ? oSlot.estCarry / ost.cap : 1) >= giverRatio) continue;
      const dCtrl = ctrl ? v4Clamp01(worldCheb(other.pos, ctrl.pos) / 25) : 1;
      xferOpts.push({target: other, free: oFree, isCreep: true, otherKey: oKey, otherSlot: oSlot, score: scoreTransferOption(genome, [0, 0, 0, 1, v4Clamp01(oFree / Math.max(1, ost.cap)), ost.isImmobile ? 1 : 0, ost.isImmobile ? 1 : 0, dCtrl])});
    }
    if (xferOpts.length) {
      xferOpts.sort((a, b) => b.score - a.score);
      const best = xferOpts[0];
      const amt = Math.min(slot.estCarry, best.free);
      if (amt > 0 && creep.transfer(best.target, eT, amt) === okCode) {
        slot.transfer = true;
        slot.estCarry = Math.max(0, slot.estCarry - amt);
        if (best.isCreep) {
          tickLocks.creepTransfers.add(myKey + '->' + best.otherKey);
          best.otherSlot.estCarry += amt;
        } else {
          tc.remainingNeed.set(best.target.id, Math.max(0, best.free - amt));
          if (best.isSpnExt) mem.deliveredSpawnEnergy = (mem.deliveredSpawnEnergy || 0) + amt;
        }
        didTransfer = true;
      }
    }
  }

  let didClaim = false;
  if (!slot.claim && st.claim >= 1 && creep.room && creep.room.controller && !creep.room.controller.my) {
    const rCtrl = creep.room.controller;
    if (sameRoomCheb(creep.pos, rCtrl.pos) <= 1 && typeof creep.reserveController === 'function') {
      if (creep.reserveController(rCtrl) === okCode) {
        slot.claim = true;
        mem.reserveActions = (mem.reserveActions || 0) + 1;
        didClaim = true;
      }
    }
  }
  return {
    didWork: Boolean(didWork), didTake, didTransfer, didClaim,
    handCount: (didWork ? 1 : 0) + (didTake ? 1 : 0) + (didTransfer ? 1 : 0) + (didClaim ? 1 : 0),
  };
}

export {
  runCreepHandSlots,
  v4BuildFootCandidates,
  v4CreepStats,
  v4EnergyOf,
  v4IsNearAny,
  v4ResolveSourcePos,
  v4ScoreAndPickFoot,
};
