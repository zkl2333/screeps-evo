import {after, describe, it} from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync, spawn} from 'node:child_process';
import {chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {EXTENDED_TRAIN_SEEDS, GENOME_WEIGHT_COUNT, KREBS_BIN, SEEDS, buildBotBundle} from '../config.mjs';
import {describeTrainMetaMismatch, extractTrainSeeds} from '../src/checkpoint.js';
import {resolveCarriedElites} from '../src/selection.js';
import {parseTrainSeeds} from '../scripts/evo-options.mjs';
import {guardTempDirCleanup, makeWorldTemplate, prepareWorldCache, renderSnapshotWithSource} from '../scripts/world-cache.mjs';
import {runOneEval, runPool} from '../scripts/evolve.mjs';
import {EventEmitter} from 'node:events';

const EVO_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const EVOLVE_SCRIPT = join(EVO_DIR, 'scripts/evolve.mjs');
const TMP_ROOT = mkdtempSync(join(tmpdir(), 'evo-multiseed-test-'));
after(() => { rmSync(TMP_ROOT, {recursive: true, force: true}); });

const MOCK_TEMPLATE_SRC = '/*__EVO_WORLD_CACHE_TEMPLATE_BOT_9F4E2C71__*/\nmodule.exports.loop = function () {};\n';
const MOCK_KREBS_JS = `#!/usr/bin/env node
const fs = require('node:fs');
const path = require('node:path');
const args = process.argv.slice(2);
const flag = (k) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : undefined; };
const has = (k) => args.includes('--' + k);
if (process.env.MOCK_KREBS_LOG) fs.appendFileSync(process.env.MOCK_KREBS_LOG, JSON.stringify(args) + '\\n');
const ticks = Number(flag('ticks') || 0);
const seed = Number(flag('seed') || 7);
if (process.env.MOCK_FAIL_TICKS && ticks === Number(process.env.MOCK_FAIL_TICKS)) {
  console.error('mock krebs forced failure at ticks=' + ticks);
  process.exit(1);
}
if (has('save')) {
  const dir = flag('save');
  fs.mkdirSync(dir, {recursive: true});
  const sb = Buffer.from(${JSON.stringify(MOCK_TEMPLATE_SRC)}, 'utf8');
  const varint = (n) => { const a = []; do { let b = n % 128; n = Math.floor(n / 128); if (n > 0) b |= 128; a.push(b); } while (n > 0); return Buffer.from(a); };
  const val = Buffer.concat([Buffer.from([5]), varint(sb.length), sb]);
  const head = Buffer.alloc(9); head[0] = 0x43; head.writeBigUInt64LE(BigInt(val.length), 1);
  const magic = Buffer.from('CHITINW\\x01', 'latin1');
  fs.writeFileSync(path.join(dir, 'world.bin'), Buffer.concat([magic, head, val, Buffer.alloc(4), Buffer.from([0])]));
  console.log('world: mock generated');
  console.log('measured: 0 ticks in 0.00 s = 0.0 ticks/s (0.0 ms/tick)');
  process.exit(0);
}
const score = seed * 1000;
console.log('[Bench0 @' + ticks + '] EVO_END:' + JSON.stringify({
  tick: ticks, rcl: 2, progress: 1000, progressTotal: 45000, cumProgress: 1000,
  score, rcl2Tick: 500, rcl3Tick: null, rcl4Tick: null, rcl5Tick: null,
  creeps: 10, ext: 0, remotesActive: 0,
}));
console.log('measured: ' + ticks + ' ticks in 0.01 s = 1000.0 ticks/s (1.0 ms/tick)');
`;

function makeMockKrebs(tag) {
  const p = join(TMP_ROOT, `mock-krebs-${tag}.js`);
  writeFileSync(p, MOCK_KREBS_JS);
  chmodSync(p, 0o755);
  return p;
}

function runEvolve(argv, envExtra = {}) {
  return spawnSync(process.execPath, [EVOLVE_SCRIPT, ...argv], {
    cwd: EVO_DIR,
    encoding: 'utf8',
    timeout: 30000,
    env: {...process.env, ...envExtra},
  });
}

function makeCheckpointObj({trainSeeds, elites = 2, popSize = 4}) {
  const pop = Array.from({length: popSize}, (_, i) => {
    const w = new Array(GENOME_WEIGHT_COUNT).fill(0);
    w[0] = i + 1;
    return w;
  });
  return {
    kind: 'population-checkpoint',
    version: 2,
    generation: 1,
    world: '3x3',
    maxTicks: 100,
    trainSeeds: trainSeeds.slice(),
    stage1Ticks: 0,
    stage1Keep: popSize,
    config: {generations: 2, population: popSize, elites, immigrants: 0, rngSeed: 123, stage1Ticks: 0, stage1Keep: popSize},
    population: pop,
    carriedElites: pop.slice(0, elites).map((w, i) => ({
      idx: i, weights: w.slice(), stage: 2, ticksEvaluated: 100,
      runs: [{seed: 3, score: 888888, rcl: 2, cumProgress: 888888}],
      meanScore: 888888, meanRawScore: 888888, meanCumProgress: 888888,
    })),
    carriedMeta: {world: '3x3', maxTicks: 100, trainSeeds: trainSeeds.slice()},
    history: [],
    globalBest: null,
    rngState: 999,
  };
}

describe('关卡 1：盲测种子默认隔离（严禁 11 / 19 混入训练）', () => {
  it('反例 1：--seeds 含 11 或 19 默认明确报错；仅显式 --allow-blind-seed 才放行', () => {
    for (const raw of ['11', '19', '3,11', '3,2,7,19', '19,3']) {
      assert.throws(() => parseTrainSeeds(raw), /盲测种子|Blind seed/i, `应拦截 ${raw}`);
    }
    assert.deepEqual(parseTrainSeeds('3,11', {allowBlind: true}), [3, 11]);
    assert.deepEqual(parseTrainSeeds('3,2,7'), [3, 2, 7]);

    for (const bad of ['3,11', '19']) {
      const dir = mkdtempSync(join(TMP_ROOT, 'blind-cli-'));
      const r = runEvolve([
        '--seeds', bad, '--pop', '2', '--gens', '1', '--ticks', '20', '--stage1-ticks', '0',
        '--out', join(dir, 'out.json'), '--checkpoint-out', join(dir, 'ckpt.json'),
      ], {KREBS_BIN: makeMockKrebs('never')});
      assert.notEqual(r.status, 0, `CLI --seeds ${bad} 必须非零退出`);
      assert.match(r.stderr, /Blind seed|盲测种子/);
      assert.equal(existsSync(join(dir, 'out.json')), false, '参数拦截发生在任何评估与文件写入之前');
    }
  });

  it('默认训练图与 EXTENDED_TRAIN_SEEDS 形状正确：SEEDS.train 仍为 [3,2,7]，6 图无盲测种子', () => {
    assert.deepEqual(SEEDS.train.map(s => s.seed), [3, 2, 7]);
    assert.equal(EXTENDED_TRAIN_SEEDS.length, 6);
    const seeds = EXTENDED_TRAIN_SEEDS.map(s => s.seed);
    assert.deepEqual(seeds.slice(0, 3), [3, 2, 7]);
    assert.equal(new Set(seeds).size, 6);
    for (const s of EXTENDED_TRAIN_SEEDS) {
      assert.ok(!SEEDS.blinds.some(b => b.seed === s.seed));
      assert.ok(Number.isInteger(s.seed) && s.seed > 0);
      assert.ok(typeof s.desc === 'string' && s.desc.length >= 10);
    }
    const help = runEvolve(['--help']);
    assert.equal(help.status, 0);
    assert.ok(help.stdout.includes(`--seeds ${seeds.join(',')}`));
    assert.ok(help.stdout.includes('--no-world-cache'));
  });
});

describe('关卡 2：非法 --seeds 参数反例拦截', () => {
  it('反例 2：重复、0、负数、空串、非整数、非数字、裸 --seeds 全部明确报错', () => {
    const invalid = ['3,3', '0', '3,0', '-1', 'abc', '3,abc', '', '   ', '3,,2', '3.5', '1e2', ','];
    for (const raw of invalid) {
      assert.throws(() => parseTrainSeeds(raw), /Invalid --seeds|duplicate seed|must not be empty/i, `raw=${JSON.stringify(raw)}`);
    }
    assert.throws(() => parseTrainSeeds(true), /Invalid --seeds/);
    assert.deepEqual(parseTrainSeeds(' 7, 3,2 '), [7, 3, 2]);

    for (const raw of ['3,3', '0', 'abc', '']) {
      const dir = mkdtempSync(join(TMP_ROOT, 'bad-cli-'));
      const r = runEvolve([
        '--seeds=' + raw, '--out', join(dir, 'o.json'), '--checkpoint-out', join(dir, 'c.json'),
      ], {KREBS_BIN: makeMockKrebs('never2')});
      assert.notEqual(r.status, 0, `CLI --seeds="${raw}" 必须失败`);
      assert.match(r.stderr, /Invalid --seeds|duplicate seed|must not be empty/i);
    }
  });
});

describe('关卡 3：续训图集变化时旧精英跨图分数缓存失效强制重评', () => {
  it('纯函数：describeTrainMetaMismatch 检出图集/世界/maxTicks 变化，resolveCarriedElites 拒绝混排', () => {
    const prev = {world: '3x3', maxTicks: 10000, trainSeeds: [3, 2, 7]};
    assert.equal(describeTrainMetaMismatch(prev, {...prev, trainSeeds: [3, 2, 7]}), null);
    const msg = describeTrainMetaMismatch(prev, {...prev, trainSeeds: [3, 2, 7, 5, 10, 13]});
    assert.ok(msg && msg.includes('trainSeeds'));
    assert.ok(describeTrainMetaMismatch(prev, {...prev, maxTicks: 15000}));
    assert.ok(describeTrainMetaMismatch(prev, {...prev, world: '2x2'}));
    assert.ok(describeTrainMetaMismatch(null, prev));

    assert.deepEqual(extractTrainSeeds({trainSeeds: [7, 3]}, [3, 2, 7]), [7, 3]);
    assert.deepEqual(extractTrainSeeds({meta: {trainSeeds: [5, 6]}}, null), [5, 6]);
    assert.deepEqual(extractTrainSeeds({}, [3, 2, 7]), [3, 2, 7]);

    const ck = makeCheckpointObj({trainSeeds: [3, 2, 7]});
    const rejected = resolveCarriedElites({
      pop: ck.population, elites: 2, carriedElites: ck.carriedElites, carriedMeta: ck.carriedMeta,
      currentMeta: {world: '3x3', maxTicks: 100, trainSeeds: [3, 2, 7, 5, 10, 13]},
    });
    assert.equal(rejected, null, '图集不同绝不能沿用旧 3 图缓存');
  });

  it('端到端（mock krebs）：--resume 从 3 图扩到 6 图时 0 直通全量重评，输出记录 trainSeeds；同图集对照直通生效', () => {
    const dir = mkdtempSync(join(TMP_ROOT, 'resume-e2e-'));
    const mock = makeMockKrebs('resume');
    const logFile = join(dir, 'mock.log');
    const baseCk = makeCheckpointObj({trainSeeds: [3, 2, 7]});
    const ckFile = join(dir, 'in.json');
    writeFileSync(ckFile, JSON.stringify(baseCk));

    const out6 = join(dir, 'out6.json'), ck6 = join(dir, 'ck6.json');
    const r6 = runEvolve([
      '--resume', ckFile, '--seeds', '3,2,7,5,10,13', '--gens', '2', '--ticks', '100', '--stage1-ticks', '0',
      '--no-world-cache', '--out', out6, '--checkpoint-out', ck6,
    ], {KREBS_BIN: mock, MOCK_KREBS_LOG: logFile});
    assert.equal(r6.status, 0, r6.stderr);
    assert.match(r6.stdout, /精英直通缓存失效重评/);
    assert.match(r6.stdout, /直通 0\/新人 4/);
    const j6 = JSON.parse(readFileSync(out6, 'utf8'));
    assert.deepEqual(j6.meta.trainSeeds, [3, 2, 7, 5, 10, 13]);
    assert.deepEqual(j6.meta.config.trainSeeds, [3, 2, 7, 5, 10, 13]);
    assert.deepEqual(j6.trainSeeds, [3, 2, 7, 5, 10, 13]);
    assert.equal(j6.best.meanScore, 6666.67, '6 图均分 (3+2+7+5+10+13)/6*1000=6666.67，而非旧 888888');
    assert.deepEqual(j6.best.trainRuns.map(r => r.seed), [3, 2, 7, 5, 10, 13]);

    // 正例对照：不传 --seeds 沿用断点 trainSeeds=[3,2,7] 且 meta 一致时正常直通
    const outSame = join(dir, 'outSame.json');
    const rSame = runEvolve([
      '--resume', ckFile, '--gens', '2', '--out', outSame, '--checkpoint-out', join(dir, 'ckSame.json'),
    ], {KREBS_BIN: mock});
    assert.equal(rSame.status, 0, rSame.stderr);
    assert.match(rSame.stdout, /训练种子: \[3, 2, 7\]/);
    assert.match(rSame.stdout, /直通 2\/新人 2/);
    const jSame = JSON.parse(readFileSync(outSame, 'utf8'));
    assert.deepEqual(jSame.meta.trainSeeds, [3, 2, 7]);
    assert.equal(jSame.best.meanScore, 888888);
  });
});

describe('关卡 4：世界快照缓存生命周期、目录缺失回退、异常退出清理与 --no-world-cache', () => {
  it('快照二进制模板段替换：生成有效 world.bin、可重复渲染、不同 bundle 内容隔离', () => {
    const fake = Buffer.concat([
      Buffer.from('CHITINW\x01', 'latin1'),
      (() => {
        const src = Buffer.from(MOCK_TEMPLATE_SRC, 'utf8');
        const p = Buffer.concat([Buffer.from([5, src.length]), src]);
        const h = Buffer.alloc(9); h[0] = 0x43; h.writeBigUInt64LE(BigInt(p.length), 1);
        return Buffer.concat([h, p, Buffer.alloc(4)]);
      })(),
      Buffer.from([0]),
    ]);
    const tpl = makeWorldTemplate(fake);
    const a = renderSnapshotWithSource(tpl, 'console.log("A")');
    const b = renderSnapshotWithSource(tpl, 'console.log("BBBBB")');
    assert.ok(a.includes(Buffer.from('console.log("A")')));
    assert.ok(b.includes(Buffer.from('console.log("BBBBB")')));
    assert.ok(fake.includes(Buffer.from(MOCK_TEMPLATE_SRC)), '模板原 Buffer 未被污染');
    assert.throws(() => makeWorldTemplate(Buffer.from('bad')), /Invalid krebs snapshot/);
  });

  it('真实 krebs 预生成：并发 --load 只读安全（哈希与目录内容不变），模板目录删除后优雅回退 null 并彻底清理', async () => {
    if (!existsSync(KREBS_BIN)) return; // 无 krebs 环境时仅跑纯逻辑单测
    const root = mkdtempSync(join(TMP_ROOT, 'wc-real-'));
    const cache = await prepareWorldCache({seeds: [3], world: '3x3', krebsBin: KREBS_BIN, rootDir: root, concurrency: 1});
    try {
      const tplDir = resolve(cache.dir, 'seed-3');
      const binBefore = readFileSync(resolve(tplDir, 'world.bin'));
      const filesBefore = readdirSync(tplDir).slice();

      // 多进程并发直接 --load 同一模板目录，验证只读无锁冲突/无脏写
      await new Promise((res, rej) => {
        let done = 0;
        for (let i = 0; i < 4; i++) {
          const bot = resolve(cache.dir, `b${i}.js`);
          writeFileSync(bot, 'module.exports.loop = function() {};');
          const ch = spawn(KREBS_BIN, ['bench', '--bots', '1', '--load', tplDir, '--ticks', '20', '--warmup', '0', '--bot', bot, '--console'], {env: {...process.env, TMPDIR: root}});
          let code = null;
          ch.on('close', c => { code = c; if (++done === 4) (code === 0 ? res() : rej(new Error('exit ' + code))); });
        }
      });
      assert.ok(binBefore.equals(readFileSync(resolve(tplDir, 'world.bin'))), '--load 后模板 world.bin 字节未变');
      assert.deepEqual(readdirSync(tplDir).slice(), filesBefore, '--load 未在模板目录产生新文件或覆盖文件');

      // 短 tick 下 runOneEval 缓存模式 vs 无缓存模式结果精确一致
      const weights = new Array(GENOME_WEIGHT_COUNT).fill(0.01);
      const bundle = buildBotBundle(weights, {maxTicks: 120, record: false});
      const rFresh = await runOneEval(bundle, 3, 120, '3x3', {scratchDir: root});
      const rCache = await runOneEval(bundle, 3, 120, '3x3', {worldCache: cache, scratchDir: root});
      for (const k of ['rcl', 'progress', 'cumProgress', 'score', 'rcl2Tick', 'rcl3Tick', 'rcl4Tick', 'rcl5Tick']) {
        assert.equal(rCache[k], rFresh[k], `字段 ${k} 一致`);
      }

      // 删除模板目录 -> getTemplate 返回 null 触发自动 fresh 回退
      rmSync(tplDir, {recursive: true, force: true});
      assert.equal(cache.getTemplate(3), null);
      assert.equal(cache.getTemplate(12345), null);
    } finally {
      cache.cleanup();
    }
    assert.equal(existsSync(cache.dir), false);
    cache.cleanup();
  });

  it('guardTempDirCleanup：子进程未捕获异常退出与 SIGINT 中断均不留临时目录', async () => {
    const guardUrl = new URL('../scripts/world-cache.mjs', import.meta.url).href;
    for (const mode of ['uncaught', 'sigint']) {
      const parent = mkdtempSync(join(TMP_ROOT, 'guard-parent-'));
      const childCode = `
        import {mkdtempSync, writeFileSync} from 'node:fs';
        import {resolve} from 'node:path';
        import {guardTempDirCleanup} from ${JSON.stringify(guardUrl)};
        const d = mkdtempSync(resolve(${JSON.stringify(parent)}, 'sess-'));
        writeFileSync(resolve(d, 'world.bin'), 'dirty');
        guardTempDirCleanup(d);
        console.log('DIR:' + d);
        setTimeout(() => { if (${JSON.stringify(mode)} === 'sigint') process.kill(process.pid, 'SIGINT'); else throw new Error('boom'); }, 50);
      `;
      const out = await new Promise((res) => {
        const ch = spawn(process.execPath, ['--input-type=module', '-e', childCode], {stdio: ['ignore', 'pipe', 'pipe']});
        let stdout = '';
        ch.stdout.on('data', c => { stdout += c.toString(); });
        ch.on('close', (code, signal) => res({code, signal, stdout}));
      });
      if (mode === 'uncaught') assert.notEqual(out.code, 0, '未捕获异常子进程必须非零退出');
      else assert.equal(out.code !== null || Boolean(out.signal), true, '信号中断子进程已终止');
      const m = out.stdout.match(/DIR:(.+)\n/);
      assert.ok(m, '子进程打印了临时目录路径: ' + out.stdout);
      assert.equal(existsSync(m[1].trim()), false, `${mode} 退出后临时目录必须被彻底清理`);
    }
  });

  it('端到端（mock krebs）：开启快照缓存但训练中失败 -> finally 清理所有临时目录；--no-world-cache 不走 --load/--save', () => {
    const dir = mkdtempSync(join(TMP_ROOT, 'cache-life-'));
    const mock = makeMockKrebs('life');
    const scratch = join(dir, 'scratch');
    const failLog = join(dir, 'fail.log');

    const rFail = runEvolve([
      '--seeds', '3,2,7', '--pop', '2', '--gens', '1', '--ticks', '100', '--stage1-ticks', '0', '--workers', '2',
      '--out', join(dir, 'f.json'), '--checkpoint-out', join(dir, 'fc.json'),
    ], {KREBS_BIN: mock, SCREEPS_EVO_TMP: scratch, MOCK_KREBS_LOG: failLog, MOCK_FAIL_TICKS: '100'});
    assert.notEqual(rFail.status, 0, '仿真 tick 失败时进程必须非零退出');
    const evoTmp = join(scratch, 'evo-tmp');
    assert.equal(existsSync(evoTmp) ? readdirSync(evoTmp).length : 0, 0, '异常退出后 evo-tmp 不得残留 evo-session 或 run 临时目录');
    const failCalls = readFileSync(failLog, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    assert.equal(failCalls.filter(a => a.includes('--save')).length, 3, '3 张训练图预生成各调用一次 --save');
    assert.ok(failCalls.some(a => a.includes('--load')), '训练评估使用了 --load');

    // --no-world-cache：完全不调用 --save / --load，且运行后无残留
    const okLog = join(dir, 'ok.log');
    const rOk = runEvolve([
      '--seeds', '3,2', '--pop', '2', '--gens', '1', '--ticks', '100', '--stage1-ticks', '0', '--workers', '2',
      '--no-world-cache', '--out', join(dir, 'ok.json'), '--checkpoint-out', join(dir, 'okc.json'),
    ], {KREBS_BIN: mock, SCREEPS_EVO_TMP: scratch, MOCK_KREBS_LOG: okLog});
    assert.equal(rOk.status, 0, rOk.stderr);
    assert.match(rOk.stdout, /--no-world-cache/);
    const okCalls = readFileSync(okLog, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    assert.equal(okCalls.filter(a => a.includes('--load')).length, 0);
    assert.equal(okCalls.filter(a => a.includes('--save')).length, 0);
    const jOk = JSON.parse(readFileSync(join(dir, 'ok.json'), 'utf8'));
    assert.deepEqual(jOk.meta.trainSeeds, [3, 2]);
    assert.equal(jOk.meta.worldCacheEnabled, false);
    assert.equal(existsSync(evoTmp) ? readdirSync(evoTmp).length : 0, 0);
  });
});

const sleep = (ms) => new Promise(r => setTimeout(r, ms));

function makeFakeGlobalBest(markerWeight) {
  const w = new Array(GENOME_WEIGHT_COUNT).fill(0);
  w[0] = markerWeight;
  return {
    gen: 1, idx: 0, weights: w, stage: 2, ticksEvaluated: 100,
    runs: [{seed: 3, rcl: 2, progress: 888800, cumProgress: 888888, score: 888888, rcl2Tick: 50, rcl3Tick: null, rcl4Tick: null, rcl5Tick: null}],
    meanScore: 888888, meanRawScore: 888888, meanCumProgress: 888888, maxRcl: 2,
    meanRcl2Tick: 50, rcl2Hits: 1, meanRcl3Tick: null, rcl3Hits: 0, meanRcl4Tick: null, rcl4Hits: 0, meanRcl5Tick: null, rcl5Hits: 0,
  };
}

describe('复审 P1：跨图/换参续训同步清零 globalBest 与停滞基线（同配置保留）', () => {
  it('同配置续训保留非空 globalBest；跨 trainSeeds 续训清零 globalBest 并在新 6 图重选', () => {
    const dir = mkdtempSync(join(TMP_ROOT, 'p1-resume-'));
    const mock = makeMockKrebs('p1');
    const ck = makeCheckpointObj({trainSeeds: [3, 2, 7]});
    ck.globalBest = makeFakeGlobalBest(777);
    ck.lastBestScore = 888888;
    ck.stagnantGens = 2;
    const ckFile = join(dir, 'in.json');
    writeFileSync(ckFile, JSON.stringify(ck));

    // 1) 同配置：globalBest 保留
    const sameOut = join(dir, 'same.json');
    const rSame = runEvolve([
      '--resume', ckFile, '--gens', '2', '--no-world-cache',
      '--out', sameOut, '--checkpoint-out', join(dir, 'same-ck.json'),
    ], {KREBS_BIN: mock});
    assert.equal(rSame.status, 0, rSame.stderr);
    assert.equal(rSame.stdout.includes('清零重置 globalBest'), false);
    const jSame = JSON.parse(readFileSync(sameOut, 'utf8'));
    assert.equal(jSame.best.meanScore, 888888);
    assert.equal(jSame.best.weights[0], 777);

    // 2) 跨图集：carried 与 globalBest 均清零，最终冠军来自新 6 图评测
    const sixOut = join(dir, 'six.json'), sixCkOut = join(dir, 'six-ck.json');
    const rSix = runEvolve([
      '--resume', ckFile, '--seeds', '3,2,7,5,10,13', '--gens', '2', '--ticks', '100', '--stage1-ticks', '0',
      '--no-world-cache', '--out', sixOut, '--checkpoint-out', sixCkOut,
    ], {KREBS_BIN: mock});
    assert.equal(rSix.status, 0, rSix.stderr);
    assert.match(rSix.stdout, /清零重置 globalBest/);
    assert.match(rSix.stdout, /直通 0\/新人 4/);
    const jSix = JSON.parse(readFileSync(sixOut, 'utf8'));
    assert.notEqual(jSix.best.weights[0], 777, '旧图集 globalBest 权重不得进入新配置最终结果');
    assert.equal(jSix.best.meanScore, 6666.67);
    assert.equal(jSix.best.trainRuns.length, 6);
    assert.deepEqual(jSix.best.trainRuns.map(r => r.seed), [3, 2, 7, 5, 10, 13]);
    const ckSix = JSON.parse(readFileSync(sixCkOut, 'utf8'));
    assert.ok(Number.isFinite(ckSix.lastBestScore) && ckSix.lastBestScore < 888888);
  });

  it('换 world 或换 maxTicks 同样清零 globalBest；缺 trainSeeds 的旧断点按默认 [3,2,7] 兼容判定', () => {
    const dir = mkdtempSync(join(TMP_ROOT, 'p1-misc-'));
    const mock = makeMockKrebs('p1m');
    const base = makeCheckpointObj({trainSeeds: [3, 2, 7]});
    base.globalBest = makeFakeGlobalBest(777);
    base.lastBestScore = 888888;
    const baseFile = join(dir, 'base.json');
    writeFileSync(baseFile, JSON.stringify(base));

    const wOut = join(dir, 'w.json');
    const rw = runEvolve(['--resume', baseFile, '--world', '2x2', '--gens', '2', '--no-world-cache', '--out', wOut, '--checkpoint-out', join(dir, 'wc.json')], {KREBS_BIN: mock});
    assert.equal(rw.status, 0, rw.stderr);
    assert.match(rw.stdout, /清零重置 globalBest/);
    assert.equal(JSON.parse(readFileSync(wOut, 'utf8')).best.meanScore, 4000);
    assert.notEqual(JSON.parse(readFileSync(wOut, 'utf8')).best.weights[0], 777);

    const tOut = join(dir, 't.json');
    const rt = runEvolve(['--resume', baseFile, '--ticks', '200', '--gens', '2', '--no-world-cache', '--out', tOut, '--checkpoint-out', join(dir, 'tc.json')], {KREBS_BIN: mock});
    assert.equal(rt.status, 0, rt.stderr);
    assert.match(rt.stdout, /清零重置 globalBest/);
    const jt = JSON.parse(readFileSync(tOut, 'utf8'));
    assert.equal(jt.meta.maxTicks, 200);
    assert.equal(jt.best.meanScore, 4000);

    // 缺字段旧断点：不传 --seeds 时默认 [3,2,7] 与旧默认一致 -> 保留 globalBest
    const legacy = JSON.parse(JSON.stringify(base));
    delete legacy.trainSeeds;
    delete legacy.carriedMeta;
    const legacyFile = join(dir, 'legacy.json');
    writeFileSync(legacyFile, JSON.stringify(legacy));
    const lOut = join(dir, 'l.json');
    const rl = runEvolve(['--resume', legacyFile, '--gens', '2', '--no-world-cache', '--out', lOut, '--checkpoint-out', join(dir, 'lc.json')], {KREBS_BIN: mock});
    assert.equal(rl.status, 0, rl.stderr);
    assert.equal(rl.stdout.includes('清零重置 globalBest'), false);
    assert.equal(JSON.parse(readFileSync(lOut, 'utf8')).best.weights[0], 777);

    // 缺字段旧断点但显式传新 6 图 -> 清零
    const l6Out = join(dir, 'l6.json');
    const rl6 = runEvolve(['--resume', legacyFile, '--seeds', '3,2,7,5,10,13', '--gens', '2', '--no-world-cache', '--out', l6Out, '--checkpoint-out', join(dir, 'l6c.json')], {KREBS_BIN: mock});
    assert.equal(rl6.status, 0, rl6.stderr);
    assert.match(rl6.stdout, /清零重置 globalBest/);
    assert.equal(JSON.parse(readFileSync(l6Out, 'utf8')).best.meanScore, 6666.67);
  });
});

describe('复审 P2：runPool 与 prepareWorldCache 失败停派 + 在跑任务收尾屏障', () => {
  it('runPool：任一任务失败后停止领取新任务、等待在跑 worker 结束再 reject，清理后不被残留任务重建目录', async () => {
    const parent = mkdtempSync(join(TMP_ROOT, 'pool-gate-'));
    const sessDir = mkdtempSync(join(parent, 'session-'));
    const guard = guardTempDirCleanup(sessDir);
    let slowDone = false;
    const started = [];
    const tasks = [
      async () => { started.push(0); await sleep(120); writeFileSync(join(sessDir, 'slow.txt'), 'done'); slowDone = true; return 'ok'; },
      async () => { started.push(1); await sleep(20); throw new Error('boom-first'); },
      async () => { started.push(2); await sleep(5); writeFileSync(join(sessDir, 'late2.txt'), 'late'); },
      async () => { started.push(3); },
      async () => { started.push(4); },
    ];
    let caught = null;
    try {
      await runPool(tasks, 2);
    } catch (err) {
      caught = err;
    } finally {
      guard.cleanup();
    }
    assert.ok(caught && caught.message === 'boom-first', '应抛首个任务错误');
    assert.equal(slowDone, true, 'reject 调用方前必须等慢任务 worker 完成');
    assert.deepEqual(started, [0, 1], '失败后不得再派发新任务');
    assert.equal(existsSync(sessDir), false, 'finally 清理后目录已删除');
    await sleep(200);
    assert.equal(existsSync(sessDir), false, '等待后无任何迟到任务重建 session 目录');

    assert.deepEqual(await runPool([async () => 1, async () => 2], 2), [1, 2]);
  });

  it('prepareWorldCache：部分预生成失败时停派后续种子，等所有在跑 krebs --save 子进程退出后才清理并抛错', async () => {
    const src = Buffer.from(MOCK_TEMPLATE_SRC, 'utf8');
    const payload = Buffer.concat([Buffer.from([5, src.length]), src]);
    const head = Buffer.alloc(9); head[0] = 0x43; head.writeBigUInt64LE(BigInt(payload.length), 1);
    const tinyWorldBin = Buffer.concat([Buffer.from('CHITINW\x01', 'latin1'), head, payload, Buffer.alloc(4), Buffer.from([0])]);

    const spawned = [];
    const writeTimes = [];
    const fakeSpawn = (_bin, args) => {
      const seed = Number(args[args.indexOf('--seed') + 1]);
      const saveDir = args[args.indexOf('--save') + 1];
      spawned.push(seed);
      const child = new EventEmitter();
      child.stdout = new EventEmitter();
      child.stderr = new EventEmitter();
      if (seed === 3) {
        setTimeout(() => { child.stderr.emit('data', Buffer.from('forced fail seed 3')); child.emit('close', 1); }, 20);
      } else {
        setTimeout(() => {
          mkdirSync(saveDir, {recursive: true});
          writeFileSync(join(saveDir, 'world.bin'), tinyWorldBin);
          writeTimes.push(performance.now());
          child.emit('close', 0);
        }, 140);
      }
      return child;
    };

    const rootDir = mkdtempSync(join(TMP_ROOT, 'pwc-root-'));
    let caught = null, rejectedAt = 0;
    try {
      await prepareWorldCache({seeds: [3, 2, 7, 5, 10], krebsBin: '/fake/krebs', rootDir, concurrency: 2, spawnFn: fakeSpawn});
    } catch (err) {
      caught = err;
      rejectedAt = performance.now();
    }
    assert.ok(caught && /exited 1/.test(caught.message), '应抛首个失败子进程错误');
    assert.deepEqual(spawned, [3, 2], '种子 3 失败后不得再派生种子 7/5/10');
    assert.equal(writeTimes.length, 1, '仅慢子进程（种子 2）完成过一次落盘');
    assert.ok(writeTimes[0] < rejectedAt, '所有在跑子进程的写盘必须在 reject 给调用方之前完成');
    const leftover = () => readdirSync(rootDir).filter(n => n.startsWith('evo-world-cache-'));
    assert.deepEqual(leftover(), [], 'reject 时缓存目录必须已彻底清理');
    await sleep(250);
    assert.deepEqual(leftover(), [], 'reject 之后不得有晚退出的 krebs 重建残留目录');
  });
});

describe('复审 P3：--elites 0 边界不产生 NaN', () => {
  it('--elites 0 正常跑通、eliteAvg 记录 null 且日志无 NaN；帮助文案注明支持 0', () => {
    const dir = mkdtempSync(join(TMP_ROOT, 'elite0-'));
    const mock = makeMockKrebs('elite0');
    const outJson = join(dir, 'out.json'), ckJson = join(dir, 'ck.json');
    const r = runEvolve([
      '--seeds', '3,2', '--pop', '4', '--elites', '0', '--immigrants', '1', '--gens', '1',
      '--ticks', '100', '--stage1-ticks', '0', '--no-world-cache', '--out', outJson, '--checkpoint-out', ckJson,
    ], {KREBS_BIN: mock});
    assert.equal(r.status, 0, r.stderr);
    assert.equal(r.stdout.includes('NaN'), false, 'stdout 不应出现 NaN');
    const j = JSON.parse(readFileSync(outJson, 'utf8'));
    assert.equal(j.history[0].eliteAvg, null);
    assert.equal(j.meta.config.elites, 0);
    assert.ok(runEvolve(['--help']).stdout.includes('支持 0'));
  });
});
