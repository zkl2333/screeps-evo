import {after, describe, it} from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {resolveKrebsSpawnCommand, runPool} from '../scripts/evolve.mjs';

const EVO_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const EVOLVE_SCRIPT = join(EVO_DIR, 'scripts/evolve.mjs');
const TMP_ROOT = mkdtempSync(join(tmpdir(), 'evo-cpu-pinning-test-'));
after(() => { rmSync(TMP_ROOT, {recursive: true, force: true}); });

const sleep = (ms) => new Promise(r => setTimeout(r, ms));

describe('runPool 槽位透传与并发语义', () => {
  it('为每个并发 worker 传入合法且不越界的 slot（0..concurrency-1），并保持结果顺序与互斥槽位', async () => {
    const concurrency = 3;
    const delays = [40, 10, 50, 20, 5, 30, 15];
    const activeSlots = new Set();
    const seenSlots = [];
    let overlapError = null;

    const tasks = delays.map((ms, idx) => async (slot) => {
      if (!Number.isInteger(slot) || slot < 0 || slot >= concurrency) {
        overlapError = new Error(`invalid slot: ${slot}`);
      }
      if (activeSlots.has(slot)) {
        overlapError = new Error(`slot ${slot} used concurrently`);
      }
      activeSlots.add(slot);
      seenSlots.push({idx, slot});
      try {
        await sleep(ms);
        return `task-${idx}`;
      } finally {
        activeSlots.delete(slot);
      }
    });

    const results = await runPool(tasks, concurrency);
    assert.equal(overlapError, null, overlapError?.message);
    assert.deepEqual(results, delays.map((_, i) => `task-${i}`));
    assert.equal(seenSlots.length, delays.length);
    for (const {slot} of seenSlots) {
      assert.ok(slot >= 0 && slot < concurrency);
    }
    assert.deepEqual([...new Set(seenSlots.map(s => s.slot))].sort((a, b) => a - b), [0, 1, 2]);
  });

  it('tasks 数量小于 concurrency 时 slot 上界为 tasks.length - 1，且兼容无参回调', async () => {
    const slots = [];
    const out = await runPool([
      async (slot) => { slots.push(slot); await sleep(20); return 'a'; },
      async (slot) => { slots.push(slot); await sleep(10); return 'b'; },
    ], 8);
    assert.deepEqual(out, ['a', 'b']);
    assert.deepEqual(slots.sort((a, b) => a - b), [0, 1]);

    const legacy = await runPool([async () => 10, async () => 20, async () => 30], 2);
    assert.deepEqual(legacy, [10, 20, 30]);
    assert.deepEqual(await runPool([], 4), []);
  });

  it('任一任务异常时正确传播首个错误并停止派发后续任务', async () => {
    const started = [];
    const tasks = [
      async (slot) => { started.push([0, slot]); await sleep(30); return 'ok'; },
      async (slot) => { started.push([1, slot]); await sleep(5); throw new Error('slot-boom'); },
      async (slot) => { started.push([2, slot]); return 'never'; },
    ];
    await assert.rejects(() => runPool(tasks, 2), /slot-boom/);
    assert.deepEqual(started.map(([idx]) => idx), [0, 1]);
    assert.deepEqual(started.map(([, slot]) => slot), [0, 1]);
  });
});

describe('resolveKrebsSpawnCommand 纯函数行为', () => {
  const baseArgs = ['bench', '--bots', '1', '--world', '3x3', '--seed', '3', '--ticks', '100'];

  it('Linux + taskset 可用 + 有效槽位时返回 taskset -c <core> 且追加 --runner-threads 1', () => {
    const inputArgs = baseArgs.slice();
    const res = resolveKrebsSpawnCommand({
      krebsBin: '/opt/krebs',
      args: inputArgs,
      cpuSlot: 5,
      cpuCount: 128,
      platform: 'linux',
      tasksetAvailable: true,
      pinCores: true,
    });
    assert.deepEqual(res, {
      command: 'taskset',
      args: ['-c', '5', '/opt/krebs', ...baseArgs, '--runner-threads', '1'],
      pinnedCore: 5,
    });
    assert.deepEqual(inputArgs, baseArgs, '不得原地修改入参 args');
  });

  it('cpuSlot >= cpuCount 时正确按核心数取模绑定', () => {
    const wrapExact = resolveKrebsSpawnCommand({
      krebsBin: '/opt/krebs',
      args: baseArgs,
      cpuSlot: 128,
      cpuCount: 128,
      platform: 'linux',
      tasksetAvailable: true,
      pinCores: true,
    });
    assert.equal(wrapExact.pinnedCore, 0);
    assert.deepEqual(wrapExact.args.slice(0, 3), ['-c', '0', '/opt/krebs']);

    const wrapRem = resolveKrebsSpawnCommand({
      krebsBin: '/opt/krebs',
      args: baseArgs,
      cpuSlot: 131,
      cpuCount: 64,
      platform: 'linux',
      tasksetAvailable: true,
      pinCores: true,
    });
    assert.equal(wrapRem.pinnedCore, 3);
    assert.deepEqual(wrapRem.args.slice(0, 3), ['-c', '3', '/opt/krebs']);
  });

  it('macOS / 无 taskset / pinCores=false / 无效 cpuSlot 或 cpuCount 时平滑回退直接执行 krebsBin', () => {
    const cases = [
      {label: 'macOS', platform: 'darwin', tasksetAvailable: true, pinCores: true, cpuSlot: 0, cpuCount: 8},
      {label: 'taskset unavailable', platform: 'linux', tasksetAvailable: false, pinCores: true, cpuSlot: 0, cpuCount: 8},
      {label: 'pinCores disabled', platform: 'linux', tasksetAvailable: true, pinCores: false, cpuSlot: 0, cpuCount: 8},
      {label: 'cpuSlot null', platform: 'linux', tasksetAvailable: true, pinCores: true, cpuSlot: null, cpuCount: 8},
      {label: 'cpuSlot undefined', platform: 'linux', tasksetAvailable: true, pinCores: true, cpuSlot: undefined, cpuCount: 8},
      {label: 'cpuSlot negative', platform: 'linux', tasksetAvailable: true, pinCores: true, cpuSlot: -1, cpuCount: 8},
      {label: 'cpuSlot float', platform: 'linux', tasksetAvailable: true, pinCores: true, cpuSlot: 1.5, cpuCount: 8},
      {label: 'cpuCount zero', platform: 'linux', tasksetAvailable: true, pinCores: true, cpuSlot: 0, cpuCount: 0},
      {label: 'cpuCount negative', platform: 'linux', tasksetAvailable: true, pinCores: true, cpuSlot: 0, cpuCount: -4},
    ];
    for (const c of cases) {
      const res = resolveKrebsSpawnCommand({
        krebsBin: '/opt/krebs',
        args: baseArgs,
        platform: c.platform,
        tasksetAvailable: c.tasksetAvailable,
        pinCores: c.pinCores,
        cpuSlot: c.cpuSlot,
        cpuCount: c.cpuCount,
      });
      assert.deepEqual(res, {
        command: '/opt/krebs',
        args: [...baseArgs, '--runner-threads', '1'],
        pinnedCore: null,
      }, `case failed: ${c.label}`);
    }
  });

  it('args 已含 --runner-threads 或 --runner-threads= 时不重复添加', () => {
    const withSeparate = resolveKrebsSpawnCommand({
      krebsBin: '/opt/krebs',
      args: [...baseArgs, '--runner-threads', '1'],
      cpuSlot: 2,
      cpuCount: 8,
      platform: 'linux',
      tasksetAvailable: true,
      pinCores: true,
    });
    assert.equal(withSeparate.args.filter(a => a === '--runner-threads').length, 1);
    assert.equal(withSeparate.pinnedCore, 2);

    const withCustom = resolveKrebsSpawnCommand({
      krebsBin: '/opt/krebs',
      args: [...baseArgs, '--runner-threads', '2'],
      cpuSlot: null,
      cpuCount: 8,
      platform: 'darwin',
      tasksetAvailable: false,
      pinCores: true,
    });
    assert.deepEqual(withCustom.args, [...baseArgs, '--runner-threads', '2']);

    const withEquals = resolveKrebsSpawnCommand({
      krebsBin: '/opt/krebs',
      args: [...baseArgs, '--runner-threads=1'],
      cpuSlot: null,
      cpuCount: 8,
      platform: 'darwin',
      tasksetAvailable: false,
      pinCores: true,
    });
    assert.deepEqual(withEquals.args, [...baseArgs, '--runner-threads=1']);
  });
});

describe('evolve CLI --no-pin-cores 与 --runner-threads 1 透传', () => {
  it('--help 包含 --no-pin-cores 说明；mock krebs 训练与盲测均收到且仅收到一次 --runner-threads 1', () => {
    const help = spawnSync(process.execPath, [EVOLVE_SCRIPT, '--help'], {cwd: EVO_DIR, encoding: 'utf8'});
    assert.equal(help.status, 0);
    assert.ok(help.stdout.includes('--no-pin-cores'));
    assert.ok(help.stdout.includes('--runner-threads 1'));

    const mock = join(TMP_ROOT, 'mock-krebs-pin.js');
    writeFileSync(mock, `#!/usr/bin/env node
const fs = require('node:fs');
const args = process.argv.slice(2);
if (process.env.MOCK_PIN_LOG) fs.appendFileSync(process.env.MOCK_PIN_LOG, JSON.stringify(args) + '\\n');
const flag = (k) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : undefined; };
const ticks = Number(flag('ticks') || 0);
const seed = Number(flag('seed') || 3);
console.log('[Bench0 @' + ticks + '] EVO_END:' + JSON.stringify({
  tick: ticks, rcl: 1, progress: 10, progressTotal: 200, cumProgress: 10,
  score: seed * 10, rcl2Tick: null, rcl3Tick: null, rcl4Tick: null, rcl5Tick: null,
  creeps: 1, ext: 0, remotesActive: 0,
}));
console.log('measured: ' + ticks + ' ticks in 0.01 s = 1000.0 ticks/s (1.0 ms/tick)');
`);
    chmodSync(mock, 0o755);

    for (const extra of [[], ['--no-pin-cores']]) {
      const dir = mkdtempSync(join(TMP_ROOT, 'cli-pin-'));
      const logFile = join(dir, 'calls.log');
      const r = spawnSync(process.execPath, [
        EVOLVE_SCRIPT,
        '--seeds', '3,2', '--pop', '2', '--elites', '0', '--immigrants', '0', '--gens', '1',
        '--workers', '2', '--ticks', '50', '--stage1-ticks', '0', '--no-world-cache',
        ...extra,
        '--out', join(dir, 'out.json'), '--checkpoint-out', join(dir, 'ck.json'),
      ], {
        cwd: EVO_DIR,
        encoding: 'utf8',
        timeout: 30000,
        env: {...process.env, KREBS_BIN: mock, MOCK_PIN_LOG: logFile},
      });
      assert.equal(r.status, 0, r.stderr);
      const calls = readFileSync(logFile, 'utf8').trim().split('\n').map(l => JSON.parse(l));
      assert.ok(calls.length >= 6, '应包含训练与盲测调用');
      for (const argv of calls) {
        const idx = argv.indexOf('--runner-threads');
        assert.notEqual(idx, -1, `缺少 --runner-threads: ${JSON.stringify(argv)}`);
        assert.equal(argv[idx + 1], '1');
        assert.equal(argv.filter(a => a === '--runner-threads').length, 1);
      }
    }
  });
});
