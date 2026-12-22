import {mkdirSync, writeFileSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import vm from 'node:vm';
import {buildBotBundle, MAX_TICKS, NET, PROJECT_ROOT} from '../config.mjs';
import {extractChampion, loadCheckpoint} from '../src/checkpoint.js';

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

function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log(`用法: node scripts/export-bot.mjs [--input <file>] [--out <file>] [--ticks <n>]
  --input <file>  输入权重/断点/进化结果文件（默认 checkpoints/v1-shortrun-gen21.json）
  --out <file>    导出单文件 Bot 路径（默认 dist/main.js）
  --ticks <n>     写入 __CFG.maxTicks 的归一化周期（默认取权重文件 maxTicks 或 ${MAX_TICKS}）`);
    return;
  }

  const inputPath = resolve(PROJECT_ROOT, args.input || 'checkpoints/v1-shortrun-gen21.json');
  const outPath = resolve(PROJECT_ROOT, args.out || 'dist/main.js');
  const parsed = loadCheckpoint(inputPath);
  const champ = extractChampion(parsed, NET);
  const maxTicks = args.ticks !== undefined ? Number(args.ticks) : (champ.maxTicks ?? MAX_TICKS);
  if (!Number.isInteger(maxTicks) || maxTicks <= 0) {
    throw new Error(`Invalid --ticks: expected positive integer, got ${args.ticks}`);
  }

  const bundle = buildBotBundle(champ.weights, {maxTicks, record: false}, champ.topology);
  // Syntax validation via vm.Script before writing
  new vm.Script(bundle, {filename: outPath});

  mkdirSync(dirname(outPath), {recursive: true});
  writeFileSync(outPath, bundle, 'utf8');
  const bytes = Buffer.byteLength(bundle, 'utf8');
  console.log(`已导出独立 Bot: ${outPath} (${(bytes / 1024).toFixed(1)} KB)`);
  console.log(`来源: ${champ.name} | 拓扑: ${champ.topology.inSize}->${champ.topology.hiddenSize}->${champ.topology.outSize} | maxTicks: ${maxTicks} | record: false | vm.Script 校验通过`);
}

main();
