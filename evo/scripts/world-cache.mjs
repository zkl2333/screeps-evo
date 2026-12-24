import {spawn} from 'node:child_process';
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import * as nodeZlib from 'node:zlib';

export const TEMPLATE_BOT_SOURCE = '/*__EVO_WORLD_CACHE_TEMPLATE_BOT_9F4E2C71__*/\nmodule.exports.loop = function () {};\n';
const STORE_MAGIC = Buffer.from('CHITINW\x01', 'latin1');
const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(buf) {
  if (typeof nodeZlib.crc32 === 'function') return nodeZlib.crc32(buf);
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC32_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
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

/**
 * Parse world.bin once for a fixed template bot source, locating the unique string value slot
 * for `users.code` main module. Returns pre-sliced segments for O(1)-layout per-run rendering.
 */
export function makeWorldTemplate(templateBuf, templateSource = TEMPLATE_BOT_SOURCE) {
  const needle = encodeStringValue(templateSource);
  if (!Buffer.isBuffer(templateBuf) || templateBuf.length < 9 || !STORE_MAGIC.equals(templateBuf.subarray(0, 8))) {
    throw new Error('Invalid krebs snapshot world.bin (bad CHITINW magic or truncated file)');
  }
  let pos = 8;
  let targetSec = null;
  let totalHits = 0;
  while (pos < templateBuf.length) {
    const tag = templateBuf[pos];
    if (tag === 0) break;
    if (pos + 13 > templateBuf.length) throw new Error('Truncated world.bin section header');
    const len = Number(templateBuf.readBigUInt64LE(pos + 1));
    const payloadStart = pos + 9;
    const end = payloadStart + len + 4;
    if (end > templateBuf.length) throw new Error('Truncated world.bin section payload');
    const payload = templateBuf.subarray(payloadStart, payloadStart + len);
    if (payload.length >= needle.length) {
      let idx = payload.indexOf(needle);
      while (idx !== -1) {
        totalHits++;
        targetSec = {pos, len, tag, payloadStart, needleIdx: idx};
        idx = payload.indexOf(needle, idx + 1);
      }
    }
    pos = end;
  }
  if (totalHits !== 1 || !targetSec) {
    throw new Error(`Expected exactly 1 template bot string in snapshot world.bin, found ${totalHits}`);
  }
  const {pos: secPos, tag, payloadStart, needleIdx} = targetSec;
  const payloadEnd = payloadStart + targetSec.len;
  return {
    templateSource,
    headPrefix: templateBuf.subarray(0, secPos),
    beforeNeedle: templateBuf.subarray(payloadStart, payloadStart + needleIdx),
    afterNeedle: templateBuf.subarray(payloadStart + needleIdx + needle.length, payloadEnd),
    tailAfterCrc: templateBuf.subarray(payloadEnd + 4),
    tag,
  };
}

export function renderSnapshotWithSource(template, sourceString) {
  const newPayload = Buffer.concat([template.beforeNeedle, encodeStringValue(sourceString), template.afterNeedle]);
  const head = Buffer.alloc(9);
  head[0] = template.tag;
  head.writeBigUInt64LE(BigInt(newPayload.length), 1);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32LE(crc32(newPayload), 0);
  return Buffer.concat([template.headPrefix, head, newPayload, crcBuf, template.tailAfterCrc]);
}

export function writePatchedSnapshot(template, sourceString, destSnapDir) {
  mkdirSync(destSnapDir, {recursive: true});
  const outFile = resolve(destSnapDir, 'world.bin');
  writeFileSync(outFile, renderSnapshotWithSource(template, sourceString));
  return outFile;
}

function runKrebsOnce(krebsBin, args, env, spawnFn) {
  return new Promise((resolvePromise, rejectPromise) => {
    const child = spawnFn(krebsBin, args, {env, stdio: ['ignore', 'pipe', 'pipe']});
    let stdout = '';
    let stderr = '';
    if (child.stdout) child.stdout.on('data', c => { stdout += c.toString('utf8'); });
    if (child.stderr) child.stderr.on('data', c => { stderr += c.toString('utf8'); });
    child.on('error', err => rejectPromise(err));
    child.on('close', code => {
      if (code !== 0) return rejectPromise(new Error(`krebs snapshot exited ${code}: ${(stderr || stdout).slice(0, 400)}`));
      resolvePromise(stdout);
    });
  });
}

/**
 * Pre-generate tick-0 world snapshots for the given training seeds into a private temp root.
 * Concurrent --load safety: krebs persist::load on world.bin is read-only; evolve still writes
 * per-eval patched copies into each run's own temp dir, never touching shared snapshot files.
 */
export async function prepareWorldCache({seeds, world = '3x3', krebsBin, rootDir, concurrency = 4, spawnFn = spawn, env = process.env}) {
  const dir = mkdtempSync(resolve(rootDir, 'evo-world-cache-'));
  const templates = new Map();
  const templateBotPath = resolve(dir, 'template-bot.js');
  writeFileSync(templateBotPath, TEMPLATE_BOT_SOURCE, 'utf8');

  const cleanup = () => {
    try { rmSync(dir, {recursive: true, force: true}); } catch (_) { /* best effort */ }
  };

  const queue = seeds.slice();
  let stopped = false;
  let firstError = null;
  async function worker() {
    while (!stopped && queue.length) {
      const seed = queue.shift();
      const snapDir = resolve(dir, `seed-${seed}`);
      const tmpDir = resolve(dir, `tmp-${seed}`);
      try {
        mkdirSync(tmpDir, {recursive: true});
        await runKrebsOnce(krebsBin, [
          'bench', '--bots', '1', '--world', world, '--seed', String(seed),
          '--ticks', '0', '--warmup', '0', '--bot', templateBotPath, '--save', snapDir,
        ], {...env, TMPDIR: tmpDir}, spawnFn);
        const worldBinPath = resolve(snapDir, 'world.bin');
        if (!existsSync(worldBinPath)) throw new Error(`Snapshot for seed ${seed} missing world.bin in ${snapDir}`);
        const buf = readFileSync(worldBinPath);
        templates.set(seed, {seed, snapDir, worldBinPath, tpl: makeWorldTemplate(buf)});
      } catch (err) {
        if (!stopped) { stopped = true; firstError = err; }
      } finally {
        try { rmSync(tmpDir, {recursive: true, force: true}); } catch (_) { /* best effort */ }
      }
    }
  }
  try {
    const workers = [];
    for (let i = 0; i < Math.max(1, Math.min(concurrency, seeds.length)); i++) workers.push(worker());
    await Promise.allSettled(workers);
    if (stopped) throw firstError;
  } catch (err) {
    cleanup();
    throw err;
  }

  return {
    dir,
    templates,
    getTemplate(seed) {
      const entry = templates.get(seed);
      if (!entry) return null;
      if (!existsSync(entry.snapDir) || !existsSync(entry.worldBinPath)) return null;
      return entry.tpl;
    },
    cleanup,
  };
}

/**
 * Ensure a session temp directory is removed on normal exit, uncaught error exit or SIGINT/SIGTERM.
 * Returns an idempotent cleanup() that also detaches all process listeners.
 */
export function guardTempDirCleanup(dir) {
  let cleaned = false;
  const removeListeners = () => {
    process.removeListener('exit', cleanup);
    process.removeListener('SIGINT', onSigint);
    process.removeListener('SIGTERM', onSigterm);
  };
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    removeListeners();
    try { rmSync(dir, {recursive: true, force: true}); } catch (_) { /* best effort */ }
  };
  const onSigint = () => { cleanup(); process.exit(130); };
  const onSigterm = () => { cleanup(); process.exit(143); };
  process.once('exit', cleanup);
  process.once('SIGINT', onSigint);
  process.once('SIGTERM', onSigterm);
  return {cleanup};
}
