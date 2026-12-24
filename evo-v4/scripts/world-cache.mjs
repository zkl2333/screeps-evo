/**
 * Tick-0 krebs world.bin snapshot cache with static room geometry probing
 * and zero-length-change Spawn1 coordinate patching (with section CRC32 recompute).
 * Shared snapshots stay read-only; each run patches its own isolated world.bin copy.
 */
import {spawn} from 'node:child_process';
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import * as nodeZlib from 'node:zlib';

export const TEMPLATE_BOT_SOURCE = '/*__EVO_V4_TEMPLATE_BOT_7C1A9D3B__*/\nmodule.exports.loop = function () {};\n';
const STORE_MAGIC = Buffer.from('CHITINW\x01', 'latin1');
const SPAWN1_NAME_MARKER = Buffer.from('\x00\x04name\x05\x06Spawn1', 'latin1');

const GEO_PROBE_SOURCE = [
  'module.exports.loop = function () {',
  '  if (Game.time !== 1) return;',
  '  const sp = Object.values(Game.spawns || {})[0];',
  '  if (!sp || !sp.room) return;',
  '  const r = sp.room;',
  '  const t = r.getTerrain();',
  '  const walls = [];',
  '  const swamps = [];',
  '  for (let y = 0; y < 50; y++) {',
  '    for (let x = 0; x < 50; x++) {',
  '      const v = t.get(x, y);',
  '      walls.push(v === 1 ? "1" : "0");',
  '      swamps.push(v === 2 ? "1" : "0");',
  '    }',
  '  }',
  '  const c = r.controller;',
  '  const srcs = (r.find(FIND_SOURCES) || []).map(s => ({x: s.pos.x, y: s.pos.y}));',
  '  console.log("EVO_GEO:" + JSON.stringify({',
  '    roomName: r.name, sx: sp.pos.x, sy: sp.pos.y,',
  '    ctrl: c ? {x: c.pos.x, y: c.pos.y} : null,',
  '    sources: srcs, walls: walls.join(""), swamps: swamps.join(""),',
  '  }));',
  '};',
].join('\n');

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

function parseSectionHeaders(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 9 || !STORE_MAGIC.equals(buf.subarray(0, 8))) {
    throw new Error('Invalid krebs snapshot world.bin');
  }
  const sections = [];
  let pos = 8;
  while (pos < buf.length) {
    const tag = buf[pos];
    if (tag === 0) break;
    if (pos + 13 > buf.length) throw new Error('Truncated world.bin section header');
    const len = Number(buf.readBigUInt64LE(pos + 1));
    const payloadStart = pos + 9;
    const end = payloadStart + len + 4;
    if (end > buf.length) throw new Error('Truncated world.bin section payload');
    sections.push({pos, tag, len, payloadStart, payloadEnd: payloadStart + len, end});
    pos = end;
  }
  return sections;
}

/**
 * Locate the 1-byte zigzag varint offsets for Spawn1's x and y in the rooms.objects (0x43) section.
 * Coordinates in 0..49 encode as tag 0x04 + (coord * 2), always 1 byte since 98 < 0x80.
 */
function findSpawn1CoordPatch(templateBuf, sections, defaultSpawn) {
  if (!defaultSpawn || !Number.isInteger(defaultSpawn.x) || !Number.isInteger(defaultSpawn.y)) return null;
  const xEnc = defaultSpawn.x * 2;
  const yEnc = defaultSpawn.y * 2;
  if (xEnc < 0 || xEnc >= 0x80 || yEnc < 0 || yEnc >= 0x80) return null;
  for (const sec of sections) {
    if (sec.tag !== 0x43) continue;
    const payload = templateBuf.subarray(sec.payloadStart, sec.payloadEnd);
    let mIdx = payload.indexOf(SPAWN1_NAME_MARKER);
    while (mIdx !== -1) {
      // Canonical krebs layout: <xKey> 0x04 <x*2> <yKey> 0x04 <y*2> 0x00 0x04 "name" 0x05 0x06 "Spawn1"
      if (mIdx >= 6 && payload[mIdx - 5] === 0x04 && payload[mIdx - 4] === xEnc &&
          payload[mIdx - 2] === 0x04 && payload[mIdx - 1] === yEnc) {
        return {
          secPos: sec.pos, secTag: sec.tag, payloadStart: sec.payloadStart,
          payloadEnd: sec.payloadEnd, secEnd: sec.end,
          xRelOff: mIdx - 4, yRelOff: mIdx - 1,
          defaultSpawn: {x: defaultSpawn.x, y: defaultSpawn.y},
        };
      }
      // Fallback scan up to 24 bytes before marker for consecutive <k> 0x04 xEnc <k> 0x04 yEnc
      const floor = Math.max(0, mIdx - 24);
      for (let i = mIdx - 6; i >= floor; i--) {
        if (payload[i + 1] === 0x04 && payload[i + 2] === xEnc &&
            payload[i + 4] === 0x04 && payload[i + 5] === yEnc) {
          return {
            secPos: sec.pos, secTag: sec.tag, payloadStart: sec.payloadStart,
            payloadEnd: sec.payloadEnd, secEnd: sec.end,
            xRelOff: i + 2, yRelOff: i + 5,
            defaultSpawn: {x: defaultSpawn.x, y: defaultSpawn.y},
          };
        }
      }
      mIdx = payload.indexOf(SPAWN1_NAME_MARKER, mIdx + 1);
    }
  }
  return null;
}

export function makeWorldTemplate(templateBuf, templateSource = TEMPLATE_BOT_SOURCE, roomGeo = null) {
  const needle = encodeStringValue(templateSource);
  const sections = parseSectionHeaders(templateBuf);
  let targetSec = null;
  let hits = 0;
  for (const sec of sections) {
    const payload = templateBuf.subarray(sec.payloadStart, sec.payloadEnd);
    let idx = payload.indexOf(needle);
    while (idx !== -1) {
      hits++;
      targetSec = {...sec, needleIdx: idx};
      idx = payload.indexOf(needle, idx + 1);
    }
  }
  if (hits !== 1 || !targetSec) throw new Error(`Expected 1 template bot slot in world.bin, found ${hits}`);
  const spawnPatch = roomGeo && roomGeo.defaultSpawn
    ? findSpawn1CoordPatch(templateBuf, sections, roomGeo.defaultSpawn)
    : null;
  return {
    fullBuf: templateBuf,
    botSec: targetSec,
    headPrefix: templateBuf.subarray(0, targetSec.pos),
    beforeNeedle: templateBuf.subarray(targetSec.payloadStart, targetSec.payloadStart + targetSec.needleIdx),
    afterNeedle: templateBuf.subarray(targetSec.payloadStart + targetSec.needleIdx + needle.length, targetSec.payloadEnd),
    tailAfterCrc: templateBuf.subarray(targetSec.end),
    tag: targetSec.tag,
    spawnPatch,
    roomGeo,
  };
}

function patchSpawnCoordsInSlice(sliceBuf, sliceBaseOffset, patch, spawnPos) {
  const out = Buffer.from(sliceBuf);
  const relPayloadStart = patch.payloadStart - sliceBaseOffset;
  const relPayloadEnd = patch.payloadEnd - sliceBaseOffset;
  out[relPayloadStart + patch.xRelOff] = spawnPos.x * 2;
  out[relPayloadStart + patch.yRelOff] = spawnPos.y * 2;
  const newCrc = crc32(out.subarray(relPayloadStart, relPayloadEnd));
  out.writeUInt32LE(newCrc, relPayloadEnd);
  return out;
}

export function writePatchedSnapshot(template, sourceString, destSnapDir, spawnPos = null) {
  mkdirSync(destSnapDir, {recursive: true});
  const newPayload = Buffer.concat([template.beforeNeedle, encodeStringValue(sourceString), template.afterNeedle]);
  const head = Buffer.alloc(9);
  head[0] = template.tag;
  head.writeBigUInt64LE(BigInt(newPayload.length), 1);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32LE(crc32(newPayload), 0);

  let prefix = template.headPrefix;
  let suffix = template.tailAfterCrc;
  const sp = template.spawnPatch;
  if (sp && spawnPos && Number.isInteger(spawnPos.x) && Number.isInteger(spawnPos.y) &&
      spawnPos.x >= 1 && spawnPos.x <= 48 && spawnPos.y >= 1 && spawnPos.y <= 48 &&
      (spawnPos.x !== sp.defaultSpawn.x || spawnPos.y !== sp.defaultSpawn.y)) {
    if (sp.secEnd <= template.botSec.pos) {
      prefix = patchSpawnCoordsInSlice(prefix, 0, sp, spawnPos);
    } else if (sp.secPos >= template.botSec.end) {
      suffix = patchSpawnCoordsInSlice(suffix, template.botSec.end, sp, spawnPos);
    }
  }
  const outFile = resolve(destSnapDir, 'world.bin');
  writeFileSync(outFile, Buffer.concat([prefix, head, newPayload, crcBuf, suffix]));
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

function decodeRoomGeo(raw) {
  if (!raw || !raw.walls || raw.walls.length !== 2500) return null;
  const walls = new Uint8Array(2500);
  const swamps = new Uint8Array(2500);
  const exits = [];
  for (let y = 0; y < 50; y++) {
    for (let x = 0; x < 50; x++) {
      const i = y * 50 + x;
      const w = raw.walls.charCodeAt(i) === 49 ? 1 : 0;
      walls[i] = w;
      swamps[i] = raw.swamps && raw.swamps.charCodeAt(i) === 49 ? 1 : 0;
      if (!w && (x === 0 || x === 49 || y === 0 || y === 49)) exits.push({x, y});
    }
  }
  return {
    roomName: raw.roomName,
    defaultSpawn: {x: raw.sx, y: raw.sy},
    ctrl: raw.ctrl || null,
    sources: Array.isArray(raw.sources) ? raw.sources : [],
    exits,
    walls,
    swamps,
  };
}

async function probeRoomGeo(krebsBin, baseBuf, baseTpl, tmpDir, world, seed) {
  const probeSnap = resolve(tmpDir, 'geo-snap');
  const probeBot = resolve(tmpDir, 'geo-bot.js');
  writeFileSync(probeBot, GEO_PROBE_SOURCE, 'utf8');
  writePatchedSnapshot(baseTpl, GEO_PROBE_SOURCE, probeSnap);
  const stdout = await runKrebsOnce(krebsBin, [
    'bench', '--bots', '1', '--load', probeSnap, '--world', world, '--seed', String(seed),
    '--ticks', '1', '--warmup', '0', '--bot', probeBot, '--runner-threads', '1', '--console',
  ], {...process.env, TMPDIR: tmpDir});
  for (const line of stdout.split('\n')) {
    const idx = line.indexOf('EVO_GEO:');
    if (idx !== -1) return decodeRoomGeo(JSON.parse(line.slice(idx + 8)));
  }
  return null;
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
        const buf = readFileSync(worldBinPath);
        const baseTpl = makeWorldTemplate(buf);
        const roomGeo = await probeRoomGeo(krebsBin, buf, baseTpl, tmpDir, world, seed);
        templates.set(seed, {snapDir, worldBinPath, roomGeo, tpl: makeWorldTemplate(buf, TEMPLATE_BOT_SOURCE, roomGeo)});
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
    getRoomGeo(seed) {
      const e = templates.get(seed);
      return e ? e.roomGeo : null;
    },
    cleanup,
  };
}
