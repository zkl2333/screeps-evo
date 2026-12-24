import {spawnSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve} from 'node:path';
import {buildBotBundle, DEFAULT_WORLD, KREBS_BIN, MAX_TICKS, NET, PROJECT_ROOT, SEEDS} from '../config.mjs';

const SCRATCH_ROOT = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'replay-tmp')
  : resolve(tmpdir(), 'screeps-replay-tmp');
mkdirSync(SCRATCH_ROOT, {recursive: true});

function parseArgs(argv) {
  const opts = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--')) continue;
    const eqIdx = arg.indexOf('=');
    if (eqIdx !== -1) {
      opts[arg.slice(2, eqIdx)] = arg.slice(eqIdx + 1);
    } else {
      const key = arg.slice(2);
      if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) {
        opts[key] = argv[++i];
      } else {
        opts[key] = true;
      }
    }
  }
  return opts;
}

function extractStaticRoom(dbPath) {
  const db = JSON.parse(readFileSync(dbPath, 'utf8'));
  const allObjs = db.collections.find(c => c.name === 'rooms.objects')?.data || [];
  const spawn = allObjs.find(o => o.type === 'spawn');
  const homeRoom = spawn?.room || 'E1S1';
  const terr = db.collections.find(c => c.name === 'rooms.terrain')?.data?.find(t => t.room === homeRoom)?.terrain || '';
  const objs = allObjs.filter(o => o.room === homeRoom);
  const ctrl = objs.find(o => o.type === 'controller');
  const sources = objs.filter(o => o.type === 'source').map(s => [s.x, s.y]);
  const mineral = objs.find(o => o.type === 'mineral');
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
    room: homeRoom,
    spawn: spawn ? [spawn.x, spawn.y] : [25, 25],
    ctrl: ctrl ? [ctrl.x, ctrl.y] : [25, 25],
    sources,
    mineral: mineral ? [mineral.x, mineral.y, mineral.mineralType || ''] : null,
    terrainRle: rle,
  };
}

function recordOne({id, title, subtitle, seed, seedLabel, weights, topology, world = DEFAULT_WORLD, sampleEvery = 50, maxTicks = MAX_TICKS}) {
  const dir = mkdtempSync(resolve(SCRATCH_ROOT, `${id}-`));
  const botFile = resolve(dir, 'main.js');
  const saveDir = resolve(dir, 'save');
  const dbPath = resolve(dir, 'db.json');
  try {
    console.log(`[录制回放] ${title} | ${seedLabel} (seed=${seed}, world=${world}, 每 ${sampleEvery} tick 采样)...`);
    writeFileSync(botFile, buildBotBundle(weights, {maxTicks, record: true, sampleEvery}, topology), 'utf8');
    const res = spawnSync(KREBS_BIN, [
      'bench',
      '--bots', '1',
      '--world', world,
      '--seed', String(seed),
      '--ticks', String(maxTicks),
      '--warmup', '0',
      '--bot', botFile,
      '--save', saveDir,
      '--console',
    ], {
      encoding: 'utf8',
      env: {...process.env, TMPDIR: dir},
      maxBuffer: 256 * 1024 * 1024,
    });
    if (res.status !== 0) {
      throw new Error(`record failed (${id}): ${(res.stderr || res.stdout).slice(0, 500)}`);
    }
    const exp = spawnSync(KREBS_BIN, ['--data', saveDir, 'export', dbPath], {
      encoding: 'utf8',
      env: {...process.env, TMPDIR: dir},
      maxBuffer: 128 * 1024 * 1024,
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
    const errMatch = (res.stdout || '').match(/(\d+) runs ended in an error; the first: (.*)/);
    if (summary) summary.errors = errMatch ? Number(errMatch[1]) : 0;
    if (errMatch) throw new Error(`replay ${id} ended with runtime errors: ${errMatch[0]}`);
    console.log(`  完成 ${id}: ${frames.length} 帧, ${events.length} 事件 | RCL${summary?.rcl} | 累计进度 ${summary?.cumProgress} | 总分 ${summary?.score} | errors=${summary?.errors ?? 0}`);
    return {
      id,
      title,
      subtitle,
      seed,
      seedLabel,
      world,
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
  if (!history || history.length === 0) return null;
  const gen1 = history[0]?.bestScore ?? 0;
  const genLast = history[history.length - 1]?.bestScore ?? gen1;
  const target = gen1 + (genLast - gen1) * 0.55;
  let best = history[Math.min(history.length - 1, Math.floor(history.length / 2))];
  let bestDist = Infinity;
  for (const h of history) {
    if (h.gen < 2 || h.gen >= history.length) continue;
    const dist = Math.abs(h.bestScore - target);
    if (dist < bestDist) {
      bestDist = dist;
      best = h;
    }
  }
  return best;
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const evoPath = resolve(PROJECT_ROOT, args.input || 'data/v3-step2-evolution.json');
  const evo = JSON.parse(readFileSync(evoPath, 'utf8'));
  const topology = evo.meta?.topology || NET;
  const world = args.world ? String(args.world) : (evo.meta?.world || DEFAULT_WORLD);
  const maxTicks = args.ticks ? Number(args.ticks) : (evo.meta?.maxTicks || MAX_TICKS);
  const sampleEvery = args['sample-every'] ? Number(args['sample-every']) : (maxTicks >= 10000 ? 50 : 10);
  const history = evo.history;
  const train1 = SEEDS.train[0];
  const train2 = SEEDS.train[1] || SEEDS.train[0];
  const blind = SEEDS.blind;
  const extraBlind = SEEDS.extraBlind || SEEDS.blind;

  const gen1 = evo.gen1Typical || {rank: 1, weights: history[0].bestWeights};
  const mid = pickMidGen(history) || history[0];
  const finalBest = evo.best;

  const replaysDir = resolve(PROJECT_ROOT, 'replays');
  mkdirSync(replaysDir, {recursive: true});

  const specs = [
    {
      id: 'gen1_typical',
      title: '第 1 代 · 典型个体',
      subtitle: `${train1.shortLabel} · 排名 #${gen1.rank}/${evo.meta?.config?.population ?? 24}`,
      seed: train1.seed,
      seedLabel: train1.label,
      weights: gen1.weights,
      topology,
      world,
      maxTicks,
      sampleEvery,
    },
    {
      id: 'mid_gen_best',
      title: `第 ${mid.gen} 代 · 中期最优`,
      subtitle: `${train2.shortLabel} · 当代最高分 ${Math.round(mid.bestScore).toLocaleString()}`,
      seed: train2.seed,
      seedLabel: train2.label,
      weights: mid.bestWeights,
      topology,
      world,
      maxTicks,
      sampleEvery,
    },
    {
      id: 'final_best_train1',
      title: `第 ${finalBest.gen} 代 · 最终最强（训练图 1）`,
      subtitle: `${train1.shortLabel} · 训练均分 ${Math.round(finalBest.meanScore).toLocaleString()}`,
      seed: train1.seed,
      seedLabel: train1.label,
      weights: finalBest.weights,
      topology,
      world,
      maxTicks,
      sampleEvery,
    },
    {
      id: 'final_best_blind',
      title: `第 ${finalBest.gen} 代 · 最终最强（盲测 Seed 11 · ${maxTicks}t）`,
      subtitle: `${blind.shortLabel} · 未参与训练的纵向对照盲测`,
      seed: blind.seed,
      seedLabel: blind.label,
      weights: finalBest.weights,
      topology,
      world,
      maxTicks,
      sampleEvery,
    },
    {
      id: 'final_best_blind15k',
      title: `第 ${finalBest.gen} 代 · 最终最强（盲测 Seed 11 · 15,000t）`,
      subtitle: `${blind.shortLabel} · 与 v2 的 15,000 tick 口径公平对照`,
      seed: blind.seed,
      seedLabel: blind.label,
      weights: finalBest.weights,
      topology,
      world,
      maxTicks: 15000,
      sampleEvery: 50,
    },
    {
      id: 'final_best_blind_extra',
      title: `第 ${finalBest.gen} 代 · 最终最强（第二盲测 Seed ${extraBlind.seed}）`,
      subtitle: `${extraBlind.shortLabel} · 训练全程零触碰的新盲测地形`,
      seed: extraBlind.seed,
      seedLabel: extraBlind.label,
      weights: finalBest.weights,
      topology,
      world,
      maxTicks,
      sampleEvery,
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
  writeFileSync(indexPath, JSON.stringify({createdAt: new Date().toISOString(), world, maxTicks, midGen: mid.gen, replays: saved}, null, 2) + '\n', 'utf8');
  console.log(`\n全部 ${saved.length} 场真实回放录制完成：`);
  for (const s of saved) {
    console.log(`  - ${s.id}: ${s.frames} 帧, ${s.events} 事件, ${(s.bytes / 1024).toFixed(1)} KB`);
  }
}

main();
