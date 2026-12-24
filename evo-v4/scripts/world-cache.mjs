/**
 * Tick-0 krebs world.bin snapshot cache for fast deterministic multi-seed evaluations.
 * Shared snapshots stay read-only; each run patches its own isolated world.bin copy.
 */
import {spawn} from 'node:child_process';
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import * as nodeZlib from 'node:zlib';

export const TEMPLATE_BOT_SOURCE = '/*__EVO_V4_TEMPLATE_BOT_7C1A9D3B__*/\nmodule.exports.loop = function () {};\n';
const STORE_MAGIC = Buffer.from('CHITINW\x01', 'latin1');

function crc32(buf) {
  if (typeof nodeZlib.crc32 === 'function') return nodeZlib.crc32(buf);
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function encodeVarint(n) {
  const out = [];
  let v = n;
  while (v >= 0x80) { out.push((v & 0x7f) | 0x80); v = Math.floor(v / 128); }
  out.push(v);
  return Buffer.from(out);
}

function encodeStringValue(source) {
  const body = Buffer.from(source, 'utf8');
  return Buffer.concat([Buffer.from([5]), encodeVarint(body.length), body]);
}

export function makeWorldTemplate(templateBuf, templateSource = TEMPLATE_BOT_SOURCE) {
  const needle = encodeStringValue(templateSource);
  if (!Buffer.isBuffer(templateBuf) || templateBuf.length < 9 || !STORE_MAGIC.equals(templateBuf.subarray(0, 8))) {
    throw new Error('Invalid krebs snapshot world.bin');
  }
  let pos = 8;
  let targetSec = null;
  let hits = 0;
  while (pos < templateBuf.length) {
    const tag = templateBuf[pos];
    if (tag === 0) break;
    if (pos + 13 > templateBuf.length) throw new Error('Truncated world.bin section header');
    const len = Number(templateBuf.readBigUInt64LE(pos + 1));
    const payloadStart = pos + 9;
    const end = payloadStart + len + 4;
    if (end > templateBuf.length) throw new Error('Truncated world.bin section payload');
    const payload = templateBuf.subarray(payloadStart, payloadStart + len);
    let idx = payload.indexOf(needle);
    while (idx !== -1) {
      hits++;
      targetSec = {pos, len, tag, payloadStart, needleIdx: idx};
      idx = payload.indexOf(needle, idx + 1);
    }
    pos = end;
  }
  if (hits !== 1 || !targetSec) throw new Error(`Expected 1 template bot slot in world.bin, found ${hits}`);
  const payloadEnd = targetSec.payloadStart + targetSec.len;
  return {
    headPrefix: templateBuf.subarray(0, targetSec.pos),
    beforeNeedle: templateBuf.subarray(targetSec.payloadStart, targetSec.payloadStart + targetSec.needleIdx),
    afterNeedle: templateBuf.subarray(targetSec.payloadStart + targetSec.needleIdx + needle.length, payloadEnd),
    tailAfterCrc: templateBuf.subarray(payloadEnd + 4),
    tag: targetSec.tag,
  };
}

export function writePatchedSnapshot(template, sourceString, destSnapDir) {
  mkdirSync(destSnapDir, {recursive: true});
  const newPayload = Buffer.concat([template.beforeNeedle, encodeStringValue(sourceString), template.afterNeedle]);
  const head = Buffer.alloc(9);
  head[0] = template.tag;
  head.writeBigUInt64LE(BigInt(newPayload.length), 1);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32LE(crc32(newPayload), 0);
  const outFile = resolve(destSnapDir, 'world.bin');
  writeFileSync(outFile, Buffer.concat([template.headPrefix, head, newPayload, crcBuf, template.tailAfterCrc]));
  return outFile;
}

function runKrebsOnce(krebsBin, args, env) {
  return new Promise((resolvePromise, rejectPromise) => {
    const child = spawn(krebsBin, args, {env, stdio: ['ignore', 'pipe', 'pipe']});
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', c => { stdout += c.toString('utf8'); });
    child.stderr.on('data', c => { stderr += c.toString('utf8'); });
    child.on('error', rejectPromise);
    child.on('close', code => {
      if (code !== 0) return rejectPromise(new Error(`krebs snapshot exit ${code}: ${(stderr || stdout).slice(0, 400)}`));
      resolvePromise(stdout);
    });
  });
}

export async function prepareWorldCache({seeds, world = '3x3', krebsBin, rootDir, concurrency = 4}) {
  mkdirSync(rootDir, {recursive: true});
  const dir = mkdtempSync(resolve(rootDir, 'v4-world-cache-'));
  const templates = new Map();
  const botPath = resolve(dir, 'template-bot.js');
  writeFileSync(botPath, TEMPLATE_BOT_SOURCE, 'utf8');
  const cleanup = () => {
    try { rmSync(dir, {recursive: true, force: true}); } catch (_) { /* best effort */ }
  };
  const queue = seeds.slice();
  let stopped = false;
  let firstErr = null;
  async function worker() {
    while (!stopped && queue.length) {
      const seed = queue.shift();
      const snapDir = resolve(dir, `seed-${seed}`);
      const tmpDir = resolve(dir, `tmp-${seed}`);
      try {
        mkdirSync(tmpDir, {recursive: true});
        await runKrebsOnce(krebsBin, [
          'bench', '--bots', '1', '--world', world, '--seed', String(seed),
          '--ticks', '0', '--warmup', '0', '--bot', botPath, '--runner-threads', '1', '--save', snapDir,
        ], {...process.env, TMPDIR: tmpDir});
        const worldBinPath = resolve(snapDir, 'world.bin');
        if (!existsSync(worldBinPath)) throw new Error(`Missing world.bin for seed ${seed}`);
        templates.set(seed, {snapDir, worldBinPath, tpl: makeWorldTemplate(readFileSync(worldBinPath))});
      } catch (err) {
        if (!stopped) { stopped = true; firstErr = err; }
      } finally {
        try { rmSync(tmpDir, {recursive: true, force: true}); } catch (_) { /* best effort */ }
      }
    }
  }
  try {
    const ws = [];
    for (let i = 0; i < Math.max(1, Math.min(concurrency, seeds.length)); i++) ws.push(worker());
    await Promise.allSettled(ws);
    if (stopped) throw firstErr;
  } catch (err) {
    cleanup();
    throw err;
  }
  return {
    dir,
    getTemplate(seed) {
      const e = templates.get(seed);
      return e && existsSync(e.worldBinPath) ? e.tpl : null;
    },
    cleanup,
  };
}
