import {spawnSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve} from 'node:path';
import {buildBotBundle, KREBS_BIN, MAX_TICKS, NET, PROJECT_ROOT, SEEDS} from '../config.mjs';

const SCRATCH_ROOT = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'replay-tmp')
  : resolve(tmpdir(), 'screeps-replay-tmp');
mkdirSync(SCRATCH_ROOT, {recursive: true});

function extractStaticRoom(dbPath) {
  const db = JSON.parse(readFileSync(dbPath, 'utf8'));
  const terr = db.collections.find(c => c.name === 'rooms.terrain')?.data?.find(t => t.room === 'E1S1')?.terrain || '';
  const objs = (db.collections.find(c => c.name === 'rooms.objects')?.data || []).filter(o => o.room === 'E1S1');
  const spawn = objs.find(o => o.type === 'spawn');
  const ctrl = objs.find(o => o.type === 'controller');
  const sources = objs.filter(o => o.type === 'source').map(s => [s.x, s.y]);
  const mineral = objs.find(o => o.type === 'mineral');
  // Run-length encode terrain string (0=plain, 1=wall, 2=swamp, 3=wall) to keep JSON super compact
  let normTerr = '';
  for (let i = 0; i < terr.length; i++) {
    const ch = terr[i];
    normTerr += (ch === '1' || ch === '3') ? '1' : (ch === '2' ? '2' : '0');
  }
  let rle = '';
  let i = 0;
  while (i < normTerr.length) {
    const ch = normTerr[i];
    let j = i + 1;
    while (j < normTerr.length && normTerr[j] === ch) j++;
    const count = j - i;
    rle += count > 1 ? `${count}${ch}` : ch;
    i = j;
  }
  return {
    room: 'E1S1',
    spawn: spawn ? [spawn.x, spawn.y] : [25, 25],
    ctrl: ctrl ? [ctrl.x, ctrl.y] : [25, 25],
    sources,
    mineral: mineral ? [mineral.x, mineral.y, mineral.mineralType || ''] : null,
    terrainRle: rle,
  };
}

function recordOne({id, title, subtitle, seed, seedLabel, weights, topology, sampleEvery = 10, maxTicks = MAX_TICKS}) {
  const dir = mkdtempSync(resolve(SCRATCH_ROOT, `${id}-`));
  const botFile = resolve(dir, 'main.js');
  const saveDir = resolve(dir, 'save');
  const dbPath = resolve(dir, 'db.json');
  try {
    console.log(`[录制回放] ${title} | ${seedLabel} (seed=${seed}, 每 ${sampleEvery} tick 采样)...`);
    writeFileSync(botFile, buildBotBundle(weights, {maxTicks, record: true, sampleEvery}, topology), 'utf8');
    const res = spawnSync(KREBS_BIN, [
      'bench',
      '--bots', '1',
      '--world', '1x1',
      '--seed', String(seed),
      '--ticks', String(maxTicks),
      '--warmup', '0',
      '--bot', botFile,
      '--save', saveDir,
      '--console',
    ], {
      encoding: 'utf8',
      env: {...process.env, TMPDIR: dir},
      maxBuffer: 128 * 1024 * 1024,
    });
    if (res.status !== 0) {
      throw new Error(`record failed (${id}): ${(res.stderr || res.stdout).slice(0, 500)}`);
    }
    const exp = spawnSync(KREBS_BIN, ['--data', saveDir, 'export', dbPath], {
      encoding: 'utf8',
      env: {...process.env, TMPDIR: dir},
      maxBuffer: 64 * 1024 * 1024,
    });
    if (exp.status !== 0) throw new Error(`export failed (${id}): ${exp.stderr}`);

    const staticRoom = extractStaticRoom(dbPath);
    const frames = [];
    const events = [];
    let summary = null;
    for (const line of (res.stdout || '').split('\n')) {
      let idx = line.indexOf('R_FRM:');
      if (idx !== -1) {
        frames.push(JSON.parse(line.slice(idx + 6)));
        continue;
      }
      idx = line.indexOf('R_EVT:');
      if (idx !== -1) {
        events.push(JSON.parse(line.slice(idx + 6)));
        continue;
      }
      idx = line.indexOf('EVO_END:');
      if (idx !== -1) {
        summary = JSON.parse(line.slice(idx + 8));
      }
    }
    console.log(`  完成 ${id}: ${frames.length} 帧, ${events.length} 事件 | RCL${summary?.rcl} | 累计进度 ${summary?.cumProgress} | 总分 ${summary?.score}`);
    return {
      id,
      title,
      subtitle,
      seed,
      seedLabel,
      sampleEvery,
      maxTicks,
      staticRoom,
      summary,
      events,
      frames,
    };
  } finally {
    rmSync(dir, {recursive: true, force: true});
  }
}

function pickMidGen(history) {
  const gen1 = history[0]?.bestScore ?? 0;
  const genLast = history[history.length - 1]?.bestScore ?? gen1;
  const target = gen1 + (genLast - gen1) * 0.55;
  let best = history[Math.min(history.length - 1, 9)];
  let bestDist = Infinity;
  for (const h of history) {
    if (h.gen < 6 || h.gen > 16) continue;
    const dist = Math.abs(h.bestScore - target);
    if (dist < bestDist) {
      bestDist = dist;
      best = h;
    }
  }
  return best;
}

function main() {
  const evoPath = resolve(PROJECT_ROOT, 'data/evolution.json');
  const evo = JSON.parse(readFileSync(evoPath, 'utf8'));
  const topology = evo.meta?.topology || NET;
  const maxTicks = evo.meta?.maxTicks || MAX_TICKS;
  const history = evo.history;
  const train1 = SEEDS.train[0];
  const blind = SEEDS.blind;

  const gen1 = evo.gen1Typical;
  const mid = pickMidGen(history);
  const finalBest = evo.best;

  const replaysDir = resolve(PROJECT_ROOT, 'replays');
  mkdirSync(replaysDir, {recursive: true});

  const specs = [
    {
      id: 'gen1_typical',
      title: '第 1 代 · 典型随机个体',
      subtitle: `训练图 1（Seed ${train1.seed}）· 排名 #${gen1.rank}/${evo.meta?.config?.population ?? 24}`,
      seed: train1.seed,
      seedLabel: train1.label,
      weights: gen1.weights,
      topology,
      maxTicks,
      sampleEvery: 10,
    },
    {
      id: 'mid_gen_best',
      title: `第 ${mid.gen} 代 · 中期开窍最优`,
      subtitle: `训练图 1（Seed ${train1.seed}）· 当代最高分 ${Math.round(mid.bestScore).toLocaleString()}`,
      seed: train1.seed,
      seedLabel: train1.label,
      weights: mid.bestWeights,
      topology,
      maxTicks,
      sampleEvery: 10,
    },
    {
      id: 'final_best_train1',
      title: `第 ${finalBest.gen} 代 · 最终最强（训练图 1）`,
      subtitle: `训练图 1（Seed ${train1.seed}）· 训练均分 ${Math.round(finalBest.meanScore).toLocaleString()}`,
      seed: train1.seed,
      seedLabel: train1.label,
      weights: finalBest.weights,
      topology,
      maxTicks,
      sampleEvery: 10,
    },
    {
      id: 'final_best_blind',
      title: `第 ${finalBest.gen} 代 · 最终最强（盲测图）`,
      subtitle: `盲测图（Seed ${blind.seed}）· 未参与训练的全新地形`,
      seed: blind.seed,
      seedLabel: blind.label,
      weights: finalBest.weights,
      topology,
      maxTicks,
      sampleEvery: 10,
    },
  ];

  const saved = [];
  for (const spec of specs) {
    const data = recordOne(spec);
    const relFile = `replays/${spec.id}.json`;
    const outPath = resolve(PROJECT_ROOT, relFile);
    writeFileSync(outPath, JSON.stringify(data), 'utf8');
    saved.push({id: spec.id, file: relFile, bytes: readFileSync(outPath).length, frames: data.frames.length, events: data.events.length});
  }

  const indexPath = resolve(replaysDir, 'index.json');
  writeFileSync(indexPath, JSON.stringify({createdAt: new Date().toISOString(), midGen: mid.gen, replays: saved}, null, 2) + '\n', 'utf8');
  console.log('\n全部 4 场真实回放录制完成：');
  for (const s of saved) {
    console.log(`  - ${s.id}: ${s.frames} 帧, ${s.events} 事件, ${(s.bytes / 1024).toFixed(1)} KB`);
  }
}

main();
