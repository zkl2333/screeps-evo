//! Cross-room cursor-cached pathfinder, move physics, two-phase traffic yield/swap, and `pull` tugging.

use crate::intents::{direction_between, IntentBuilder, DIRS8};
use crate::sense::{cheb, world_cheb, ObjInfo};
use crate::world::{SimWorld, WorldMode};
use engine::room_name::RoomXY as EngRoomXY;
use engine::world::RoomIdx;
use pathfinder::{Goal, PathFinder, Pos, RoomCost, RoomXY as PfRoomXY, SearchOpts};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug)]
pub struct MovePhysics {
    pub rt: u8,
    pub pt: u8,
    pub st: u8,
    pub mobile: bool,
}

pub fn compute_move_physics(c: &ObjInfo) -> MovePhysics {
    let mp = 2 * c.move_p;
    let w = c.work + c.claim + (c.energy.max(0.0) / 50.0).ceil() as usize;
    if mp == 0 && w > 0 { return MovePhysics { rt: 255, pt: 255, st: 255, mobile: false }; }
    if w == 0 { return MovePhysics { rt: 1, pt: 1, st: 1, mobile: true }; }
    let mpf = mp.max(1) as f64;
    MovePhysics { rt: (w as f64 / mpf).ceil().clamp(1.0, 254.0) as u8, pt: (2.0 * w as f64 / mpf).ceil().clamp(1.0, 254.0) as u8, st: (10.0 * w as f64 / mpf).ceil().clamp(1.0, 254.0) as u8, mobile: true }
}

pub fn pull_tier(tug: &ObjInfo, pass: &ObjInfo) -> MovePhysics {
    let mp = 2 * tug.move_p;
    if mp == 0 { return MovePhysics { rt: 255, pt: 255, st: 255, mobile: false }; }
    let w = tug.work + tug.claim + (tug.energy.max(0.0) / 50.0).ceil() as usize
        + pass.work + pass.claim + (pass.energy.max(0.0) / 50.0).ceil() as usize;
    if w == 0 { return MovePhysics { rt: 1, pt: 1, st: 1, mobile: true }; }
    let mpf = mp as f64;
    MovePhysics { rt: (w as f64 / mpf).ceil().clamp(1.0, 254.0) as u8, pt: (2.0 * w as f64 / mpf).ceil().clamp(1.0, 254.0) as u8, st: (10.0 * w as f64 / mpf).ceil().clamp(1.0, 254.0) as u8, mobile: true }
}

pub struct RoomNav {
    pub roads: BTreeSet<(u8, u8)>,
    pub impassable: BTreeSet<(u8, u8)>,
    pub sources: BTreeSet<(u8, u8)>,
}

impl RoomNav {
    pub fn build(sources: &[ObjInfo], structs: &[ObjInfo], room: RoomIdx) -> Self {
        let mut rn = Self { roads: BTreeSet::new(), impassable: BTreeSet::new(), sources: BTreeSet::new() };
        for s in sources { if s.room == room { rn.sources.insert((s.x, s.y)); } }
        for s in structs {
            if s.room != room { continue; }
            if s.struct_type == "road" { rn.roads.insert((s.x, s.y)); }
            else if s.struct_type != "container" && !(s.struct_type == "rampart" && s.mine) { rn.impassable.insert((s.x, s.y)); }
        }
        rn
    }
}

#[derive(Clone, Debug)]
struct CachedPath {
    tier: (u8, u8, u8),
    goal: (RoomIdx, u8, u8, u32),
    block_creeps: bool,
    steps: Vec<(RoomIdx, u8, u8)>,
    cursor: usize,
}

#[derive(Clone, Debug, Default)]
pub struct NavCache {
    paths: BTreeMap<String, CachedPath>,
    stuck: BTreeMap<String, (u64, RoomIdx, u8, u8, u32)>,
    tug_stuck: BTreeMap<String, (RoomIdx, u8, u8, u32)>,
    pub pf_calls: u64,
    pub pf_cache_hits: u64,
}

impl NavCache {
    pub fn retain_live(&mut self, live: &BTreeSet<String>) {
        self.paths.retain(|k, _| live.contains(k));
        self.stuck.retain(|k, _| live.contains(k));
        self.tug_stuck.retain(|k, _| live.contains(k));
    }

    pub fn next_step(
        &mut self,
        sim: &SimWorld,
        pf: &mut Option<PathFinder>,
        creep: &ObjInfo,
        goal: (RoomIdx, u8, u8),
        range: u32,
        tier: MovePhysics,
        block_creeps: bool,
        room_nav: &BTreeMap<RoomIdx, RoomNav>,
        living: &[ObjInfo],
    ) -> Option<(RoomIdx, u8, u8)> {
        let gkey = (goal.0, goal.1, goal.2, range);
        let tkey = (tier.rt, tier.pt, tier.st);
        if let Some(entry) = self.paths.get_mut(&creep.id) {
            if entry.tier == tkey && entry.goal == gkey && entry.block_creeps == block_creeps && !entry.steps.is_empty() {
                let start = entry.cursor.min(entry.steps.len().saturating_sub(1));
                for offset in 0..=2 {
                    let i = start + offset;
                    if i >= entry.steps.len() { break; }
                    if entry.steps[i] == (creep.room, creep.x, creep.y) {
                        self.pf_cache_hits += 1;
                        entry.cursor = i + 1;
                        if i + 1 < entry.steps.len() {
                            let nxt = entry.steps[i + 1];
                            if world_cheb(sim, creep.room, creep.x, creep.y, nxt.0, nxt.1, nxt.2) <= 1 { return Some(nxt); }
                        } else if creep.room == goal.0 && cheb(creep.x, creep.y, goal.1, goal.2) as u32 <= range {
                            return None;
                        }
                        break;
                    }
                }
            }
        }
        let cross = goal.0 != creep.room;
        let (max_ops, max_rooms) = if !cross { (1500, 1) } else if sim.mode == WorldMode::Speedrun { (8000, 16) } else { (3000, 8) };
        let opts = SearchOpts::from_js(tier.pt as i32, tier.st as i32, None, max_ops, 0, max_rooms, false);
        let rxy = sim.world.meta.rooms[creep.room as usize].xy;
        let gxy = sim.world.meta.rooms[goal.0 as usize].xy;
        let origin = Pos { room: PfRoomXY { x: rxy.x, y: rxy.y }, x: creep.x, y: creep.y };
        let goals = [Goal { pos: Pos { room: PfRoomXY { x: gxy.x, y: gxy.y }, x: goal.1, y: goal.2 }, range }];

        let relevant: Vec<RoomIdx> = if cross { room_nav.keys().copied().collect() } else { vec![creep.room] };
        let mut matrices: BTreeMap<RoomIdx, Vec<Cell<u8>>> = BTreeMap::new();
        for r in relevant {
            let t = sim.world.terrain.get(r);
            let mut m = vec![0u8; 2500];
            for y in 0..50u8 {
                for x in 0..50u8 {
                    m[x as usize * 50 + y as usize] = if t.is_wall(x, y) { 255 } else if t.is_swamp(x, y) { tier.st } else { tier.pt };
                }
            }
            if let Some(rn) = room_nav.get(&r) {
                for &(x, y) in &rn.roads { m[x as usize * 50 + y as usize] = tier.rt; }
                for &(x, y) in &rn.impassable { m[x as usize * 50 + y as usize] = 255; }
                for &(x, y) in &rn.sources { m[x as usize * 50 + y as usize] = 255; }
            }
            if block_creeps {
                for c in living {
                    if !c.spawning && c.room == r && c.id != creep.id { m[c.x as usize * 50 + c.y as usize] = 255; }
                }
            }
            matrices.insert(r, m.into_iter().map(Cell::new).collect());
        }

        let pf_ref = pf.get_or_insert_with(PathFinder::new);
        self.pf_calls += 1;
        let world = &sim.world;
        let res = pf_ref.search(
            origin,
            &goals,
            &opts,
            |p| world.meta.idx(EngRoomXY::new(p.x, p.y)).map(|i| world.terrain.raw(i)),
            |p| {
                let Some(idx) = world.meta.idx(EngRoomXY::new(p.x, p.y)) else { return RoomCost::Blocked };
                if !cross && idx != creep.room { return RoomCost::Blocked; }
                if sim.mode == WorldMode::Speedrun && idx != sim.room_idx && !sim.adj_rooms.contains(&idx) { return RoomCost::Blocked; }
                match matrices.get(&idx) {
                    Some(v) => RoomCost::Matrix(v.as_slice()),
                    None => RoomCost::Terrain,
                }
            },
        );
        if let Ok(sr) = res {
            let mut steps: Vec<(RoomIdx, u8, u8)> = Vec::with_capacity(sr.path.len() + 1);
            steps.push((creep.room, creep.x, creep.y));
            for p in sr.path {
                if let Some(ridx) = world.meta.idx(EngRoomXY::new(p.room.x, p.room.y)) {
                    steps.push((ridx, p.x, p.y));
                }
            }
            let first = steps.get(1).copied();
            if steps.len() > 1 {
                self.paths.insert(creep.id.clone(), CachedPath { tier: tkey, goal: gkey, block_creeps, steps, cursor: 1 });
                return first;
            }
        }
        self.paths.remove(&creep.id);
        if creep.room == goal.0 { fallback_step(sim, creep, goal.1, goal.2).map(|(x, y)| (creep.room, x, y)) } else { None }
    }
}

fn fallback_step(sim: &SimWorld, c: &ObjInfo, gx: u8, gy: u8) -> Option<(u8, u8)> {
    let t = sim.world.terrain.get(c.room);
    let mut best_d = cheb(c.x, c.y, gx, gy);
    let mut best_m = c.x.abs_diff(gx) + c.y.abs_diff(gy);
    let mut best = None;
    for &(dx, dy, _) in &DIRS8 {
        let (nx, ny) = (c.x as i32 + dx, c.y as i32 + dy);
        if !(1..=48).contains(&nx) || !(1..=48).contains(&ny) { continue; }
        let (ux, uy) = (nx as u8, ny as u8);
        if t.is_wall(ux, uy) { continue; }
        let d = cheb(ux, uy, gx, gy);
        let m = ux.abs_diff(gx) + uy.abs_diff(gy);
        if d < best_d || (d == best_d && m < best_m) { best_d = d; best_m = m; best = Some((ux, uy)); }
    }
    best
}

fn inward_bounce(sim: &SimWorld, c: &ObjInfo, rn: &RoomNav) -> Option<(RoomIdx, u8, u8)> {
    if c.x > 0 && c.x < 49 && c.y > 0 && c.y < 49 { return None; }
    let t = sim.world.terrain.get(c.room);
    let bx = if c.x == 0 { 1 } else if c.x >= 49 { 48 } else { c.x } as i32;
    let by = if c.y == 0 { 1 } else if c.y >= 49 { 48 } else { c.y } as i32;
    let mut cands = vec![(bx, by)];
    if c.x == 0 || c.x >= 49 { cands.push((bx, by - 1)); cands.push((bx, by + 1)); }
    if c.y == 0 || c.y >= 49 { cands.push((bx - 1, by)); cands.push((bx + 1, by)); }
    for (nx, ny) in cands {
        if !(1..=48).contains(&nx) || !(1..=48).contains(&ny) { continue; }
        let (ux, uy) = (nx as u8, ny as u8);
        if cheb(c.x, c.y, ux, uy) > 1 || t.is_wall(ux, uy) || rn.impassable.contains(&(ux, uy)) { continue; }
        return Some((c.room, ux, uy));
    }
    None
}

pub struct PullOrder {
    pub tug_id: String,
    pub pass_id: String,
    pub next_pos: (RoomIdx, u8, u8),
}

#[derive(Default)]
pub struct TrafficCtx {
    pub moves: BTreeMap<String, (RoomIdx, u8, u8)>,
    pub pulls: BTreeMap<String, PullOrder>,
    pub pull_locked: BTreeSet<String>,
}

impl TrafficCtx {
    pub fn lock_pull_pair(&mut self, tug_id: Option<&str>, pass_id: &str) {
        if let Some(t) = tug_id { self.pull_locked.insert(t.to_string()); self.moves.remove(t); }
        self.pull_locked.insert(pass_id.to_string());
        self.moves.remove(pass_id);
    }

    pub fn request_move_to(
        &mut self,
        sim: &SimWorld,
        nav: &mut NavCache,
        pf: &mut Option<PathFinder>,
        c: &ObjInfo,
        goal: (RoomIdx, u8, u8),
        range: u32,
        room_nav: &BTreeMap<RoomIdx, RoomNav>,
        living: &[ObjInfo],
    ) {
        if c.spawning || c.fatigue > 0.0 || self.pull_locked.contains(&c.id) { return; }
        if goal.0 == c.room && cheb(c.x, c.y, goal.1, goal.2) as u32 <= range { return; }
        let phys = compute_move_physics(c);
        if !phys.mobile { return; }
        if goal.0 == c.room && (c.x == 0 || c.x >= 49 || c.y == 0 || c.y >= 49) {
            if let Some(rn) = room_nav.get(&c.room) {
                if let Some(inward) = inward_bounce(sim, c, rn) { self.moves.insert(c.id.clone(), inward); return; }
            }
        }
        let now = sim.world.time;
        let prev = nav.stuck.get(&c.id).copied();
        let stuck = match prev {
            Some((pt, pr, px, py, cnt)) if pt + 1 == now && pr == c.room && px == c.x && py == c.y => cnt + 1,
            _ => 0,
        };
        nav.stuck.insert(c.id.clone(), (now, c.room, c.x, c.y, stuck));
        if let Some(nxt) = nav.next_step(sim, pf, c, goal, range, phys, stuck >= 2, room_nav, living) {
            if nxt != (c.room, c.x, c.y) { self.moves.insert(c.id.clone(), nxt); }
        }
    }

    pub fn execute_tug_step(
        &mut self,
        sim: &SimWorld,
        nav: &mut NavCache,
        pf: &mut Option<PathFinder>,
        tug: &ObjInfo,
        pass: &ObjInfo,
        goal: (RoomIdx, u8, u8),
        range: u32,
        room_nav: &BTreeMap<RoomIdx, RoomNav>,
        living: &[ObjInfo],
    ) {
        if tug.spawning || pass.spawning { return; }
        if pass.room == goal.0 && cheb(pass.x, pass.y, goal.1, goal.2) as u32 <= range { return; }
        if tug.room != pass.room || cheb(tug.x, tug.y, pass.x, pass.y) > 1 {
            self.lock_pull_pair(None, &pass.id);
            self.request_move_to(sim, nav, pf, tug, (pass.room, pass.x, pass.y), 1, room_nav, living);
            return;
        }
        if tug.fatigue > 0.0 { self.lock_pull_pair(Some(&tug.id), &pass.id); return; }
        let r = tug.room;
        let terrain = sim.world.terrain.get(r);
        let rn = room_nav.get(&r);
        let occ: BTreeSet<(u8, u8)> = living.iter().filter(|c| !c.spawning && c.room == r && c.id != tug.id).map(|c| (c.x, c.y)).collect();
        let walkable = |x: u8, y: u8| {
            (1..=48).contains(&x) && (1..=48).contains(&y) && !terrain.is_wall(x, y)
                && rn.is_none_or(|n| !n.sources.contains(&(x, y)) && !n.impassable.contains(&(x, y)))
        };
        let prev = nav.tug_stuck.get(&tug.id).copied();
        let stuck = match prev {
            Some((pr, px, py, cnt)) if pr == r && px == tug.x && py == tug.y => cnt + 1,
            _ => 0,
        };
        nav.tug_stuck.insert(tug.id.clone(), (r, tug.x, tug.y, stuck));
        let mut next_pos: Option<(RoomIdx, u8, u8)> = None;
        if tug.room == goal.0 && cheb(tug.x, tug.y, goal.1, goal.2) as u32 <= range {
            let mut best = i32::MIN;
            for &(dx, dy, _) in &DIRS8 {
                let (nx, ny) = (tug.x as i32 + dx, tug.y as i32 + dy);
                if !(1..=48).contains(&nx) || !(1..=48).contains(&ny) { continue; }
                let (ux, uy) = (nx as u8, ny as u8);
                if (ux, uy) == (pass.x, pass.y) || !walkable(ux, uy) || occ.contains(&(ux, uy)) { continue; }
                let sc = if cheb(ux, uy, goal.1, goal.2) as u32 <= range { 0 } else { 100 } + if rn.is_some_and(|n| n.roads.contains(&(ux, uy))) { 15 } else { 0 };
                if sc > best { best = sc; next_pos = Some((r, ux, uy)); }
            }
            if next_pos.is_none() { next_pos = Some((r, pass.x, pass.y)); }
        } else {
            let tier = pull_tier(tug, pass);
            if let Some(step) = nav.next_step(sim, pf, tug, goal, range, tier, stuck >= 2, room_nav, living) {
                if step != (r, pass.x, pass.y) && world_cheb(sim, tug.room, tug.x, tug.y, step.0, step.1, step.2) == 1 && (stuck < 2 || !occ.contains(&(step.1, step.2))) {
                    next_pos = Some(step);
                }
            }
            if next_pos.is_none() && tug.room == goal.0 {
                let cur_d = cheb(tug.x, tug.y, goal.1, goal.2) as i32;
                let max_delta = if stuck >= 3 { 1 } else { 0 };
                let mut best = i32::MIN;
                for &(dx, dy, _) in &DIRS8 {
                    let (nx, ny) = (tug.x as i32 + dx, tug.y as i32 + dy);
                    if !(1..=48).contains(&nx) || !(1..=48).contains(&ny) { continue; }
                    let (ux, uy) = (nx as u8, ny as u8);
                    if (ux, uy) == (pass.x, pass.y) || !walkable(ux, uy) || occ.contains(&(ux, uy)) { continue; }
                    let nd = cheb(ux, uy, goal.1, goal.2) as i32;
                    if nd > cur_d + max_delta { continue; }
                    let sc = (cur_d - nd) * 20 + if rn.is_some_and(|n| n.roads.contains(&(ux, uy))) { 5 } else { 0 };
                    if sc > best { best = sc; next_pos = Some((r, ux, uy)); }
                }
            }
        }
        if let Some(np) = next_pos {
            self.lock_pull_pair(Some(&tug.id), &pass.id);
            self.pulls.insert(tug.id.clone(), PullOrder { tug_id: tug.id.clone(), pass_id: pass.id.clone(), next_pos: np });
        } else {
            self.lock_pull_pair(Some(&tug.id), &pass.id);
        }
    }

    pub fn flush(&self, sim: &SimWorld, living: &[ObjInfo], room_nav: &BTreeMap<RoomIdx, RoomNav>, ib: &mut IntentBuilder) -> (BTreeSet<String>, u64) {
        let by_id: BTreeMap<&str, &ObjInfo> = living.iter().map(|c| (c.id.as_str(), c)).collect();
        let mut occ: BTreeMap<(RoomIdx, u8, u8), String> = living.iter().map(|c| ((c.room, c.x, c.y), c.id.clone())).collect();
        let plan: BTreeMap<String, (RoomIdx, u8, u8)> = self.moves.iter()
            .filter(|(k, np)| !self.pull_locked.contains(*k) && by_id.get(k.as_str()).is_some_and(|c| !c.spawning && c.fatigue <= 0.0 && **np != (c.room, c.x, c.y)))
            .map(|(k, np)| (k.clone(), *np)).collect();
        let wanted: BTreeSet<(RoomIdx, u8, u8)> = plan.values().copied().collect();
        let (mut reserved, mut decided, mut failed, mut moved) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let mut pull_count = 0u64;

        let commit = |items: &[(String, (RoomIdx, u8, u8))], occ: &mut BTreeMap<(RoomIdx, u8, u8), String>, reserved: &mut BTreeSet<(RoomIdx, u8, u8)>, decided: &mut BTreeSet<String>, moved: &mut BTreeSet<String>, ib: &mut IntentBuilder| {
            for (id, _) in items {
                if let Some(c) = by_id.get(id.as_str()) { occ.remove(&(c.room, c.x, c.y)); }
            }
            for (id, dest) in items {
                let Some(c) = by_id.get(id.as_str()) else { continue };
                occ.insert(*dest, id.clone());
                reserved.insert(*dest);
                decided.insert(id.clone());
                if let Some(dir) = direction_between(c.x, c.y, dest.1, dest.2) {
                    ib.move_dir(c.room, id, dir);
                    moved.insert(id.clone());
                }
            }
        };

        let try_yield = |b_id: &str, a_pos: (u8, u8), occ: &mut BTreeMap<(RoomIdx, u8, u8), String>, reserved: &mut BTreeSet<(RoomIdx, u8, u8)>, decided: &mut BTreeSet<String>, moved: &mut BTreeSet<String>, ib: &mut IntentBuilder| -> bool {
            if decided.contains(b_id) || plan.contains_key(b_id) || self.pull_locked.contains(b_id) { return false; }
            let Some(b) = by_id.get(b_id) else { return false };
            if b.spawning || b.fatigue > 0.0 { return false; }
            let t = sim.world.terrain.get(b.room);
            let rn = room_nav.get(&b.room);
            let mut cands = Vec::with_capacity(8);
            for &(dx, dy, _) in &DIRS8 {
                let (nx, ny) = (b.x as i32 + dx, b.y as i32 + dy);
                if !(1..=48).contains(&nx) || !(1..=48).contains(&ny) { continue; }
                let (ux, uy) = (nx as u8, ny as u8);
                if t.is_wall(ux, uy) || rn.is_some_and(|n| n.impassable.contains(&(ux, uy)) || n.sources.contains(&(ux, uy))) { continue; }
                let rk = (b.room, ux, uy);
                if reserved.contains(&rk) || wanted.contains(&rk) || occ.contains_key(&rk) { continue; }
                let sc = if rn.is_some_and(|n| n.roads.contains(&(ux, uy))) { 0 } else { 20 } + cheb(a_pos.0, a_pos.1, ux, uy) as i32;
                cands.push((sc, ux, uy));
            }
            cands.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
            if let Some(&(_, ux, uy)) = cands.first() {
                commit(&[(b_id.to_string(), (b.room, ux, uy))], occ, reserved, decided, moved, ib);
                return true;
            }
            false
        };

        // Phase 1: atomic pull pairs
        for p in self.pulls.values() {
            if decided.contains(&p.tug_id) || decided.contains(&p.pass_id) { continue; }
            let (Some(tug), Some(pass)) = (by_id.get(p.tug_id.as_str()), by_id.get(p.pass_id.as_str())) else { continue };
            if tug.spawning || pass.spawning || tug.fatigue > 0.0 || reserved.contains(&p.next_pos) { continue; }
            let old_tug = (tug.room, tug.x, tug.y);
            let old_pass = (pass.room, pass.x, pass.y);
            let is_swap = p.next_pos == old_pass;
            if !is_swap {
                if let Some(blocker) = occ.get(&p.next_pos).cloned() {
                    if !try_yield(&blocker, (tug.x, tug.y), &mut occ, &mut reserved, &mut decided, &mut moved, ib) { continue; }
                }
            }
            occ.remove(&old_tug); occ.remove(&old_pass);
            occ.insert(p.next_pos, tug.id.clone()); occ.insert(old_tug, pass.id.clone());
            reserved.insert(p.next_pos); reserved.insert(old_tug);
            decided.insert(tug.id.clone()); decided.insert(pass.id.clone());
            if let Some(dir) = direction_between(tug.x, tug.y, p.next_pos.1, p.next_pos.2) {
                ib.move_dir(tug.room, &tug.id, dir);
                ib.pull(tug.room, &tug.id, &pass.id);
                ib.move_to_creep(pass.room, &pass.id, &tug.id);
                moved.insert(tug.id.clone());
                pull_count += 1;
            }
        }

        // Phase 2: iterative cycle/swap + yield resolver
        fn resolve(
            id: &str,
            stack: &mut Vec<String>,
            plan: &BTreeMap<String, (RoomIdx, u8, u8)>,
            by_id: &BTreeMap<&str, &ObjInfo>,
            occ: &mut BTreeMap<(RoomIdx, u8, u8), String>,
            reserved: &mut BTreeSet<(RoomIdx, u8, u8)>,
            decided: &mut BTreeSet<String>,
            failed: &mut BTreeSet<String>,
            moved: &mut BTreeSet<String>,
            ib: &mut IntentBuilder,
            yield_fn: &impl Fn(&str, (u8, u8), &mut BTreeMap<(RoomIdx, u8, u8), String>, &mut BTreeSet<(RoomIdx, u8, u8)>, &mut BTreeSet<String>, &mut BTreeSet<String>, &mut IntentBuilder) -> bool,
        ) -> bool {
            if decided.contains(id) { return true; }
            if failed.contains(id) { return false; }
            if let Some(at) = stack.iter().position(|s| s == id) {
                let cyc: Vec<(String, (RoomIdx, u8, u8))> = stack[at..].iter().map(|s| (s.clone(), plan[s])).collect();
                for (cid, _) in &cyc { if let Some(c) = by_id.get(cid.as_str()) { occ.remove(&(c.room, c.x, c.y)); } }
                for (cid, dest) in &cyc {
                    let Some(c) = by_id.get(cid.as_str()) else { continue };
                    occ.insert(*dest, cid.clone()); reserved.insert(*dest); decided.insert(cid.clone());
                    if let Some(d) = direction_between(c.x, c.y, dest.1, dest.2) { ib.move_dir(c.room, cid, d); moved.insert(cid.clone()); }
                }
                return true;
            }
            let dest = plan[id];
            if reserved.contains(&dest) { failed.insert(id.to_string()); return false; }
            let blocker = occ.get(&dest).cloned();
            let ok = match blocker {
                None => true,
                Some(ref bid) if bid == id => true,
                Some(ref bid) if plan.contains_key(bid) => {
                    stack.push(id.to_string());
                    let r = resolve(bid, stack, plan, by_id, occ, reserved, decided, failed, moved, ib, yield_fn);
                    stack.pop();
                    r
                }
                Some(ref bid) => by_id.get(id).is_some_and(|a| yield_fn(bid, (a.x, a.y), occ, reserved, decided, moved, ib)),
            };
            if ok && !decided.contains(id) {
                if let Some(c) = by_id.get(id) {
                    occ.remove(&(c.room, c.x, c.y)); occ.insert(dest, id.to_string());
                    reserved.insert(dest); decided.insert(id.to_string());
                    if let Some(d) = direction_between(c.x, c.y, dest.1, dest.2) { ib.move_dir(c.room, id, d); moved.insert(id.to_string()); }
                }
            }
            if !ok { failed.insert(id.to_string()); }
            ok
        }

        let keys: Vec<String> = plan.keys().cloned().collect();
        let mut stack = Vec::new();
        for k in &keys {
            if !decided.contains(k) {
                resolve(k, &mut stack, &plan, &by_id, &mut occ, &mut reserved, &mut decided, &mut failed, &mut moved, ib, &try_yield);
            }
        }
        (moved, pull_count)
    }
}
