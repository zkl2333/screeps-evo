/**
 * evo-v4 foot candidate generator, physical-mask scorer, and 3-slot concurrent hand executor.
 * Enforces anti-pingpong locks: no same-tick withdraw+transfer on same structure, no reciprocal
 * creep-creep transfer, and no withdrawing from a source-adjacent container while mining it.
 */
import {
  scoreFootCandidate,
  scoreTakeOption,
  scoreTransferOption,
  scoreWorkOption,
  v4Clamp01,
} from './genome-v4.js';
import {pv4Cheb, pv4CountPart, pv4EnergyType, pv4OkCode, pv4SlotState} from './physics-v4.js';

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
    if (pv4Cheb(pos, list[i].pos || list[i]) <= range) return true;
  }
  return false;
}

function v4CreepStats(creep) {
  const workT = typeof WORK !== 'undefined' ? WORK : 'work';
  const carryT = typeof CARRY !== 'undefined' ? CARRY : 'carry';
  const moveT = typeof MOVE !== 'undefined' ? MOVE : 'move';
  const work = pv4CountPart(creep, workT);
  const carryParts = pv4CountPart(creep, carryT);
  const move = pv4CountPart(creep, moveT);
  const energy = v4EnergyOf(creep);
  const cap = carryParts * 50;
  const free = Math.max(0, cap - energy);
  return {work, carryParts, move, energy, cap, free, energyRatio: cap > 0 ? energy / cap : 0, isImmobile: move === 0};
}

function v4BuildFootCandidates(ctx, claimedCounts, claimedEnergy) {
  const {sources, drops, tombs, ruins, structs, sites, ctrl, room} = ctx;
  const spnT = typeof STRUCTURE_SPAWN !== 'undefined' ? STRUCTURE_SPAWN : 'spawn';
  const extT = typeof STRUCTURE_EXTENSION !== 'undefined' ? STRUCTURE_EXTENSION : 'extension';
  const contT = typeof STRUCTURE_CONTAINER !== 'undefined' ? STRUCTURE_CONTAINER : 'container';
  const storT = typeof STRUCTURE_STORAGE !== 'undefined' ? STRUCTURE_STORAGE : 'storage';
  const roadT = typeof STRUCTURE_ROAD !== 'undefined' ? STRUCTURE_ROAD : 'road';
  const eDeficit = Math.max(0, (room.energyCapacityAvailable || 0) - (room.energyAvailable || 0));
  const eUrgency = v4Clamp01(eDeficit / Math.max(1, room.energyCapacityAvailable || 1));
  const cands = [];
  for (const s of sources) {
    if ((s.energy || 0) <= 0 && (s.ticksToRegeneration || 999) > 30) continue;
    cands.push({
      id: s.id, type: 0, pos: s.pos, range: 1, target: s,
      valueNorm: (s.energy || 0) > 0 ? v4Clamp01(s.energy / 3000) : 0.2,
      claimedLoad: (claimedCounts.get(s.id) || 0) / Math.max(1, ctx.srcOpenAdj.get(s.id) || 1),
      urgency: 0,
    });
  }
  for (const d of drops) {
    if ((d.amount || 0) < 15) continue;
    cands.push({
      id: d.id, type: 1, pos: d.pos, range: 1, target: d,
      valueNorm: v4Clamp01(d.amount / 500),
      claimedLoad: (claimedEnergy.get(d.id) || 0) / Math.max(1, d.amount),
      urgency: v4Clamp01(d.amount / 200),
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
    if (st === contT || st === storT) {
      const e = v4EnergyOf(s);
      const free = v4FreeOf(s);
      const nearSrc = v4IsNearAny(s.pos, sources, 1);
      const nearCtrl = pv4Cheb(s.pos, ctrl.pos) <= 3;
      if (e >= 20) {
        cands.push({id: 'take:' + s.id, rawId: s.id, type: 1, pos: s.pos, range: 1, target: s, nearSrc, valueNorm: v4Clamp01(e / 500), claimedLoad: (claimedEnergy.get('take:' + s.id) || 0) / Math.max(1, e), urgency: nearSrc ? 0.4 : 0.1});
      }
      if (free > 0 && (nearCtrl || st === storT)) {
        cands.push({id: 'put:' + s.id, rawId: s.id, type: 2, pos: s.pos, range: 1, target: s, valueNorm: v4Clamp01(free / 300), claimedLoad: (claimedEnergy.get('put:' + s.id) || 0) / Math.max(1, free), urgency: 0.25});
      }
    }
    if (st === spnT || st === extT) {
      const free = v4FreeOf(s);
      if (free > 0) {
        cands.push({id: 'put:' + s.id, rawId: s.id, type: 2, pos: s.pos, range: 1, target: s, valueNorm: v4Clamp01(free / 300), claimedLoad: (claimedEnergy.get('put:' + s.id) || 0) / Math.max(1, free), urgency: eUrgency});
      }
    }
    if ((st === contT || st === roadT) && s.hitsMax > 0 && s.hits < s.hitsMax * 0.6) {
      cands.push({id: 'rep:' + s.id, rawId: s.id, type: 3, pos: s.pos, range: 3, target: s, valueNorm: v4Clamp01(1 - s.hits / s.hitsMax), claimedLoad: (claimedCounts.get('rep:' + s.id) || 0) / 2, urgency: v4Clamp01(1 - s.hits / s.hitsMax)});
    }
  }
  for (const si of sites) {
    const rem = Math.max(0, (si.progressTotal || 0) - (si.progress || 0));
    cands.push({id: si.id, type: 3, pos: si.pos, range: 3, target: si, valueNorm: v4Clamp01(rem / 1000), claimedLoad: (claimedCounts.get(si.id) || 0) / 3, urgency: 0.3});
  }
  cands.push({id: ctrl.id, type: 4, pos: ctrl.pos, range: 3, target: ctrl, valueNorm: 1, claimedLoad: (claimedCounts.get(ctrl.id) || 0) / 6, urgency: (ctrl.ticksToDowngrade || 99999) < 3000 ? 1 : 0});
  return cands;
}

function v4ScoreAndPickFoot(creep, st, candidates, genome, claimScale, nearContainerWithEnergy) {
  const prevId = creep.memory ? creep.memory.lt : null;
  const selfVec = [v4Clamp01(st.work / 10), v4Clamp01(st.carryParts / 16), v4Clamp01(st.move / 16), st.energyRatio, st.isImmobile ? 1 : 0];
  let best = null;
  let bestScore = -Infinity;
  for (const c of candidates) {
    if (c.type === 0 && st.work <= 0) continue;
    if (c.type === 1 && (st.free <= 0 || (c.nearSrc && st.work > 0 && pv4Cheb(creep.pos, c.pos) <= 1))) continue;
    if (c.type === 2 && st.energy <= 0) continue;
    if (c.type === 3 || c.type === 4) {
      if (st.work <= 0 || (st.energy <= 0 && st.carryParts <= 0)) continue;
      if (st.move > 0 && st.energy === 0 && !nearContainerWithEnergy) continue;
    }
    if (c.type === 5 && (st.move <= 0 || c.claimed)) continue;
    const isLocked = prevId && prevId === c.id ? 1 : 0;
    const vec = [
      selfVec[0], selfVec[1], selfVec[2], selfVec[3], selfVec[4],
      c.type === 0 ? 1 : 0, c.type === 1 ? 1 : 0, c.type === 2 ? 1 : 0,
      c.type === 3 ? 1 : 0, c.type === 4 ? 1 : 0, c.type === 5 ? 1 : 0,
      v4Clamp01(pv4Cheb(creep.pos, c.pos) / 50), c.valueNorm,
      v4Clamp01(c.claimedLoad * claimScale), c.urgency, isLocked,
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
      if ((s.energy || 0) > 0 && pv4Cheb(creep.pos, s.pos) <= 1) {
        opts.push({kind: 'harvest', target: s, score: scoreWorkOption(genome, 0, [1, 1 - curRatio, v4Clamp01(s.energy / 3000), imm])});
      }
    }
    if (slot.estCarry > 0) {
      for (const si of sites) {
        if (pv4Cheb(creep.pos, si.pos) <= 3) {
          const rem = Math.max(0, (si.progressTotal || 0) - (si.progress || 0));
          opts.push({kind: 'build', target: si, score: scoreWorkOption(genome, 1, [1, curRatio, v4Clamp01(rem / 1000), imm])});
        }
      }
      for (const su of structs) {
        if (su.hitsMax > 0 && su.hits < su.hitsMax * 0.8 && pv4Cheb(creep.pos, su.pos) <= 3) {
          opts.push({kind: 'repair', target: su, score: scoreWorkOption(genome, 2, [1, curRatio, v4Clamp01(1 - su.hits / su.hitsMax), imm])});
        }
      }
      if (ctrl && pv4Cheb(creep.pos, ctrl.pos) <= 3) {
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
        mem.harvestedEnergy = (mem.harvestedEnergy || 0) + Math.min(best.target.energy || 0, st.work * 2);
      }
      return best.kind;
    }
    return null;
  };

  let adjActiveSrc = null;
  if (st.work > 0) {
    for (const s of sources) {
      if ((s.energy || 0) > 0 && pv4Cheb(creep.pos, s.pos) <= 1) { adjActiveSrc = s; break; }
    }
  }
  let didWork = (adjActiveSrc && slot.estCarry === 0) ? tryWork() : null;

  let didTake = false;
  const carryFreeNow = Math.max(0, st.cap - slot.estCarry);
  if (!slot.take && carryFreeNow > 0) {
    const blockedContIds = new Set();
    if (slot.harvestedSourceId) {
      for (const s of structs) {
        if (s.structureType === contT && pv4Cheb(s.pos, adjActiveSrc ? adjActiveSrc.pos : creep.pos) <= 1) blockedContIds.add(s.id);
      }
    }
    const freeRatio = st.cap > 0 ? carryFreeNow / st.cap : 0;
    const takeOpts = [];
    for (const d of drops) {
      if ((d.amount || 0) > 0 && pv4Cheb(creep.pos, d.pos) <= 1) {
        takeOpts.push({kind: 'pickup', target: d, avail: d.amount, score: scoreTakeOption(genome, [1, 0, v4Clamp01(d.amount / 200), 0, 0, freeRatio])});
      }
    }
    for (const t of tombs) {
      const e = v4EnergyOf(t);
      if (e > 0 && pv4Cheb(creep.pos, t.pos) <= 1) {
        takeOpts.push({kind: 'withdraw', target: t, avail: e, score: scoreTakeOption(genome, [1, 0, v4Clamp01(e / 200), 0, 0, freeRatio])});
      }
    }
    for (const r of ruins) {
      const e = v4EnergyOf(r);
      if (e > 0 && pv4Cheb(creep.pos, r.pos) <= 1) {
        takeOpts.push({kind: 'withdraw', target: r, avail: e, score: scoreTakeOption(genome, [0, 1, v4Clamp01(e / 200), 0, 0, freeRatio])});
      }
    }
    for (const s of structs) {
      if ((s.structureType !== contT && s.structureType !== storT) || pv4Cheb(creep.pos, s.pos) > 1) continue;
      if (blockedContIds.has(s.id)) continue;
      const nearSrc = v4IsNearAny(s.pos, sources, 1);
      if (nearSrc && adjActiveSrc && s.structureType === contT) continue;
      const e = v4EnergyOf(s);
      if (e < 20) continue;
      const nearCtrl = ctrl && pv4Cheb(s.pos, ctrl.pos) <= 3 ? 1 : 0;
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
      if (pv4Cheb(creep.pos, s.pos) > 1 || (slot.withdrewFromId && s.id === slot.withdrewFromId)) continue;
      const t = s.structureType;
      if (t !== spnT && t !== extT && t !== contT && t !== storT) continue;
      const free = tc.remainingNeed.has(s.id) ? tc.remainingNeed.get(s.id) : v4FreeOf(s);
      if (free <= 0) continue;
      const isSpnExt = (t === spnT || t === extT) ? 1 : 0;
      const isSrcCont = (t === contT && v4IsNearAny(s.pos, sources, 1)) ? 1 : 0;
      const isCtrlBuf = ((t === contT || t === storT) && ctrl && pv4Cheb(s.pos, ctrl.pos) <= 3) ? 1 : 0;
      const dCtrl = ctrl ? v4Clamp01(pv4Cheb(s.pos, ctrl.pos) / 25) : 1;
      xferOpts.push({target: s, free, isCreep: false, isSpnExt: Boolean(isSpnExt), score: scoreTransferOption(genome, [isSpnExt, isCtrlBuf, isSrcCont, 0, v4Clamp01(free / Math.max(1, v4CapOf(s))), isSpnExt, 0, dCtrl])});
    }
    const myKey = creep.id || creep.name;
    for (const other of livingCreeps) {
      if (!other || other === creep || pv4Cheb(creep.pos, other.pos) > 1) continue;
      const oKey = other.id || other.name;
      if (tickLocks.creepTransfers.has(oKey + '->' + myKey)) continue;
      const ost = v4CreepStats(other);
      if (ost.work <= 0 || ost.carryParts <= 0) continue;
      const inWorkZone = ost.isImmobile || v4IsNearAny(other.pos, sources, 1) || v4IsNearAny(other.pos, sites, 3) || (ctrl && pv4Cheb(other.pos, ctrl.pos) <= 3);
      if (!inWorkZone) continue;
      const oSlot = pv4SlotState(other, tc);
      const oFree = Math.max(0, ost.cap - oSlot.estCarry);
      if (oFree <= 0) continue;
      if ((ost.cap > 0 ? oSlot.estCarry / ost.cap : 1) >= giverRatio) continue;
      const dCtrl = ctrl ? v4Clamp01(pv4Cheb(other.pos, ctrl.pos) / 25) : 1;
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
  return {didWork: Boolean(didWork), didTake, didTransfer, handCount: (didWork ? 1 : 0) + (didTake ? 1 : 0) + (didTransfer ? 1 : 0)};
}

export {
  runCreepHandSlots,
  v4BuildFootCandidates,
  v4CreepStats,
  v4EnergyOf,
  v4IsNearAny,
  v4ScoreAndPickFoot,
};
