import {execFileSync, spawnSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {KREBS_BIN, NET, PROJECT_ROOT, SEEDS, computeScore} from '../config.mjs';
import {extractChampion, loadCheckpoint} from '../src/checkpoint.js';

const SCRATCH = process.env.SCREEPS_EVO_TMP
  ? resolve(process.env.SCREEPS_EVO_TMP, 'benchmark-tmp')
  : resolve(PROJECT_ROOT, 'tmp/benchmark-tmp');

function stripExports(src) {
  return src
    .replace(/^module\.exports\s*=\s*\{[\s\S]*?\};?\s*$/gm, '')
    .replace(/^export\s+\{[\s\S]*?\};?\s*$/gm, '');
}

function buildV2FromRef(ref, checkpointPath, maxTicks) {
  const champ = extractChampion(loadCheckpoint(checkpointPath), NET);
  const files = ['src/planner-v2.js', 'src/worker-roles.js', 'src/remote-workers.js', 'src/commander-bot.js'];
  const parts = files.map(f => stripExports(execFileSync('git', ['show', `${ref}:evo/${f}`], {
    cwd: resolve(PROJECT_ROOT, '..'), encoding: 'utf8', maxBuffer: 32 * 1024 * 1024,
  })));
  return [
    `const __NET_SPEC = ${JSON.stringify(champ.topology)};`,
    `const __WEIGHTS = ${JSON.stringify(champ.weights)};`,
    `const __CFG = ${JSON.stringify({maxTicks, record: false, sampleEvery: 50})};`,
    ...parts,
  ].join('\n\n');
}

function runEval(bundle, seed, maxTicks) {
  mkdirSync(SCRATCH, {recursive: true});
  const dir = mkdtempSync(resolve(SCRATCH, 'run-'));
  const botFile = resolve(dir, 'main.js');
  writeFileSync(botFile, bundle, 'utf8');
  try {
    const res = spawnSync(KREBS_BIN, [
      'bench', '--bots', '1', '--world', '3x3', '--seed', String(seed),
      '--ticks', String(maxTicks), '--warmup', '0', '--bot', botFile, '--console',
    ], {encoding: 'utf8', env: {...process.env, TMPDIR: dir}, maxBuffer: 64 * 1024 * 1024});
    if (res.status !== 0) throw new Error(`krebs failed: ${(res.stderr || res.stdout).slice(-400)}`);
    const errMatch = res.stdout.match(/(\d+) runs ended in an error; the first: (.*)/);
    let end = null;
    for (const line of res.stdout.split('\n')) {
      const idx = line.indexOf('EVO_END:');
      if (idx !== -1) end = JSON.parse(line.slice(idx + 8));
    }
    if (!end) throw new Error(`missing EVO_END: ${res.stdout.slice(-400)}`);
    return {...end, errors: errMatch ? Number(errMatch[1]) : 0, firstError: errMatch ? errMatch[2] : null};
  } finally {
    rmSync(dir, {recursive: true, force: true});
  }
}

function main() {
  const args = process.argv.slice(2);
  const opt = {};
  for (let i = 0; i < args.length; i += 2) opt[args[i].replace(/^--/, '')] = args[i + 1];
  const v2Ref = opt['v2-ref'] || 'f14cc42f210412d54486367513b8498b69043f03';
  const evo = JSON.parse(readFileSync(resolve(PROJECT_ROOT, opt.input || 'data/evolution.json'), 'utf8'));
  const v2ChampPath = resolve(PROJECT_ROOT, 'checkpoints/v2-longrun-gen19.json');
  const seed = SEEDS.blind.seed;

  const v2At10k = runEval(buildV2FromRef(v2Ref, v2ChampPath, 10000), seed, 10000);
  const v2At15k = runEval(buildV2FromRef(v2Ref, v2ChampPath, 15000), seed, 15000);
  const human = {
    label: '人类 RCL 5 无市场全自动竞速世界纪录',
    rcl: 5,
    rcl2Tick: 578,
    rcl3Tick: 2081,
    rcl4Tick: 4143,
    rcl5Tick: 8918,
    cumProgress: 585200,
    scoreAt15000: computeScore({rcl: 5, progress: 0, rcl2Tick: 578, rcl3Tick: 2081, rcl4Tick: 4143, rcl5Tick: 8918, maxTicks: 15000}).score,
  };
  const payload = {
    createdAt: new Date().toISOString(),
    seed,
    v2GitRef: v2Ref,
    humanWorldRecord: human,
    v2Champion: {at10000: v2At10k, at15000: v2At15k},
    v3Step1Champion: {
      blind10k: evo.best.blindRun,
      blindExtra10k: evo.best.blindExtraRun || null,
      blind15k: evo.best.blindRun15k || null,
    },
  };
  const outPath = resolve(PROJECT_ROOT, opt.out || 'data/v3-step1-benchmarks.json');
  writeFileSync(outPath, JSON.stringify(payload, null, 2) + '\n', 'utf8');
  console.log(`基线对照已写入 ${outPath}`);
  for (const [k, r] of [['v2@10k', v2At10k], ['v2@15k', v2At15k], ['v3@10k', payload.v3Step1Champion.blind10k], ['v3@15k', payload.v3Step1Champion.blind15k]]) {
    console.log(`${k}: RCL${r.rcl} cum=${r.cumProgress} R2=${r.rcl2Tick} R3=${r.rcl3Tick} R4=${r.rcl4Tick} R5=${r.rcl5Tick} 外矿=${r.remoteEnergyDelivered} err=${r.errors}`);
  }
}

main();
