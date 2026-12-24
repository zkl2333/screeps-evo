import {existsSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {ACTION_LABELS, ACTION_SHORT, PROJECT_ROOT} from '../config.mjs';
import {buildBodyFromRecipe, decodeGenome} from '../src/genome.js';

function escapeJsonForScript(obj) {
  return JSON.stringify(obj).replace(/<\//g, '<\\/');
}

function loadJson(rel) {
  return JSON.parse(readFileSync(resolve(PROJECT_ROOT, rel), 'utf8'));
}

function loadOptionalJson(rel) {
  const fullPath = resolve(PROJECT_ROOT, rel);
  if (!existsSync(fullPath)) return null;
  return JSON.parse(readFileSync(fullPath, 'utf8'));
}

function buildHtml(data) {
  const payloadStr = escapeJsonForScript(data);
  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Screeps 宏观总指挥流 · v3-step3 纯 Speedrun 物理底座进化画布</title>
<style>
  :root {
    --bg: #070b14;
    --bg-elev: #0e1525;
    --bg-card: #111a2e;
    --border: #20304f;
    --border-hi: #334e7d;
    --text: #e6eefc;
    --muted: #8ea4c9;
    --dim: #5f759a;
    --emerald: #34d399;
    --cyan: #22d3ee;
    --amber: #fbbf24;
    --orange: #f59e0b;
    --violet: #c084fc;
    --rose: #fb7185;
    --sky: #38bdf8;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); line-height: 1.5; }
  body { background-image: radial-gradient(circle at 12% 0%, rgba(34,211,238,0.08), transparent 42%), radial-gradient(circle at 88% 8%, rgba(52,211,153,0.07), transparent 40%); }
  .wrap { max-width: 1360px; margin: 0 auto; padding: 24px 20px 64px; }

  /* Header */
  .hero { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px; padding-bottom: 20px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }
  .hero h1 { margin: 0 0 8px; font-size: 26px; font-weight: 700; letter-spacing: -0.02em; background: linear-gradient(90deg, #f8fafc, #7dd3fc 55%, #6ee7b7); -webkit-background-clip: text; color: transparent; }
  .hero-sub { color: var(--muted); font-size: 13px; margin: 0; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge { font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border-hi); background: rgba(17,26,46,0.9); color: #b9d1f7; letter-spacing: 0.02em; }
  .badge.live { border-color: rgba(52,211,153,0.45); color: var(--emerald); background: rgba(52,211,153,0.08); }

  /* KPI Grid */
  .kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 20px; }
  @media (max-width: 1100px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi { background: linear-gradient(180deg, rgba(20,30,52,0.96), rgba(13,20,36,0.96)); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; position: relative; overflow: hidden; }
  .kpi::after { content: ""; position: absolute; inset: 0 0 auto 0; height: 2px; background: var(--accent, var(--cyan)); opacity: 0.85; }
  .kpi-label { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .kpi-val { font-size: 24px; font-weight: 700; font-family: var(--mono); color: #f8fafc; line-height: 1.15; }
  .kpi-note { font-size: 11.5px; color: var(--dim); margin-top: 6px; }
  .kpi-note b { color: var(--muted); font-weight: 600; }
  .up { color: var(--emerald) !important; }
  .warn { color: var(--amber) !important; }

  /* Cards / Sections */
  .section { background: var(--bg-card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; margin-bottom: 20px; }
  .sec-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }
  .sec-title { margin: 0; font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .sec-num { display: inline-flex; width: 22px; height: 22px; align-items: center; justify-content: center; border-radius: 6px; background: rgba(56,189,248,0.16); color: var(--sky); font-family: var(--mono); font-size: 12px; font-weight: 700; }
  .sec-desc { font-size: 12px; color: var(--muted); margin: 2px 0 0; }

  /* Toggle / Tabs */
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab { cursor: pointer; font-family: inherit; font-size: 12px; font-weight: 600; color: var(--muted); background: #0a101f; border: 1px solid var(--border); padding: 6px 12px; border-radius: 8px; transition: all 0.15s ease; display: inline-flex; align-items: center; gap: 6px; }
  .tab:hover { border-color: var(--border-hi); color: var(--text); }
  .tab.active { background: rgba(34,211,238,0.14); border-color: rgba(34,211,238,0.65); color: #e0f9ff; }
  .tab .pill { font-family: var(--mono); font-size: 10.5px; padding: 1px 6px; border-radius: 999px; background: rgba(255,255,255,0.08); color: var(--muted); }
  .tab.active .pill { background: rgba(34,211,238,0.22); color: var(--cyan); }

  /* Charts */
  .chart-box { position: relative; background: #090e1a; border: 1px solid var(--border); border-radius: 10px; padding: 10px 10px 6px; }
  .chart-box svg { display: block; width: 100%; height: auto; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 11.5px; color: var(--muted); margin: 8px 4px 2px; }
  .leg-item { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
  .swatch.dash { height: 0; border-top: 2px dashed; background: none !important; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  .tooltip { position: absolute; pointer-events: none; background: rgba(7,11,20,0.96); border: 1px solid var(--border-hi); border-radius: 8px; padding: 9px 11px; font-size: 11.5px; color: var(--text); box-shadow: 0 10px 26px rgba(0,0,0,0.5); z-index: 20; min-width: 195px; display: none; }
  .tooltip .tt-title { font-weight: 700; color: var(--sky); margin-bottom: 4px; font-family: var(--mono); }
  .tooltip .tt-row { display: flex; justify-content: space-between; gap: 14px; margin: 2px 0; }
  .tooltip .tt-val { font-family: var(--mono); font-weight: 600; }

  /* Tables */
  .table-wrap { overflow-x: auto; margin-top: 14px; border: 1px solid var(--border); border-radius: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 9px 12px; text-align: left; border-bottom: 1px solid rgba(32,48,79,0.7); white-space: nowrap; }
  th { background: #0b1222; color: var(--muted); font-weight: 600; font-size: 11.5px; }
  tr:last-child td { border-bottom: none; }
  td.num { font-family: var(--mono); text-align: right; }
  th.num { text-align: right; }
  tr.hl { background: rgba(52,211,153,0.06); }
  .tag { display: inline-block; font-size: 10.5px; font-weight: 600; padding: 1px 7px; border-radius: 999px; border: 1px solid; }
  .tag.ai { color: var(--emerald); border-color: rgba(52,211,153,0.45); background: rgba(52,211,153,0.1); }
  .tag.base { color: var(--amber); border-color: rgba(251,191,36,0.45); background: rgba(251,191,36,0.1); }
  .tag.g1 { color: var(--rose); border-color: rgba(251,113,133,0.45); background: rgba(251,113,133,0.1); }

  /* Replay Section */
  .replay-grid { display: grid; grid-template-columns: minmax(0, 620px) minmax(0, 1fr); gap: 16px; align-items: start; }
  @media (max-width: 1040px) { .replay-grid { grid-template-columns: 1fr; } }
  .canvas-card { background: #080d18; border: 1px solid var(--border); border-radius: 12px; padding: 12px; }
  .canvas-wrap { position: relative; width: 100%; aspect-ratio: 1 / 1; background: #0b1020; border-radius: 8px; overflow: hidden; border: 1px solid #1b2842; }
  canvas#roomCanvas { width: 100%; height: 100%; display: block; image-rendering: pixelated; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px; }
  .btn { cursor: pointer; font-family: inherit; font-size: 12px; font-weight: 600; color: var(--text); background: #141f36; border: 1px solid var(--border-hi); border-radius: 7px; padding: 6px 11px; transition: background 0.12s; }
  .btn:hover { background: #1d2d4e; }
  .btn.primary { background: rgba(52,211,153,0.16); border-color: rgba(52,211,153,0.6); color: var(--emerald); }
  .btn.speed.active { background: rgba(34,211,238,0.18); border-color: rgba(34,211,238,0.7); color: var(--cyan); }
  .timeline-wrap { margin-top: 10px; position: relative; padding-bottom: 10px; }
  input[type=range].scrubber { width: 100%; accent-color: var(--cyan); cursor: pointer; margin: 0; }
  .scrubber-marks { position: relative; height: 10px; margin-top: 2px; }
  .s-mark { position: absolute; top: 0; width: 3px; height: 8px; border-radius: 2px; transform: translateX(-50%); }
  .map-legend { display: flex; flex-wrap: wrap; gap: 10px 14px; font-size: 11px; color: var(--muted); margin-top: 8px; }

  /* HUD panel */
  .hud { display: flex; flex-direction: column; gap: 12px; }
  .hud-card { background: #0a101f; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .hud-title { font-size: 11.5px; color: var(--muted); font-weight: 600; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
  .hud-tick { font-family: var(--mono); font-size: 20px; font-weight: 700; color: #f8fafc; }
  .hud-stats { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .mini-stat { background: #0f172a; border: 1px solid #1b2a47; border-radius: 8px; padding: 8px 10px; }
  .mini-stat .k { font-size: 11px; color: var(--dim); }
  .mini-stat .v { font-family: var(--mono); font-size: 15px; font-weight: 700; margin-top: 2px; }
  .prog-track { height: 9px; background: #141f36; border-radius: 999px; overflow: hidden; margin-top: 6px; border: 1px solid #1e2f4f; }
  .prog-fill { height: 100%; background: linear-gradient(90deg, var(--sky), var(--emerald)); transition: width 0.12s linear; }
  .role-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px; }
  .role-box { display: flex; justify-content: space-between; align-items: center; padding: 6px 9px; background: #0f172a; border: 1px solid #1b2a47; border-radius: 7px; font-size: 12px; }
  .role-box .rn { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); }
  .role-box .rc { font-family: var(--mono); font-weight: 700; font-size: 14px; }
  .evt-feed { max-height: 220px; overflow-y: auto; font-size: 11.5px; font-family: var(--mono); }
  .evt-row { display: flex; gap: 8px; padding: 4px 6px; border-radius: 5px; border-bottom: 1px solid rgba(32,48,79,0.45); align-items: center; }
  .evt-row.current { background: rgba(34,211,238,0.14); color: #e0f9ff; }
  .evt-row.future { opacity: 0.35; }
  .evt-t { color: var(--sky); min-width: 54px; }
  .evt-k { font-size: 10px; padding: 1px 5px; border-radius: 4px; font-weight: 700; }
  .evt-k.rcl { background: rgba(52,211,153,0.2); color: var(--emerald); }
  .evt-k.ext { background: rgba(251,191,36,0.2); color: var(--amber); }
  .evt-k.spawn { background: rgba(56,189,248,0.18); color: var(--sky); }

  /* Strategy Section */
  .dual-charts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-bottom: 14px; }
  @media (max-width: 980px) { .dual-charts { grid-template-columns: 1fr; } }
  .bar-list { display: flex; flex-direction: column; gap: 7px; }
  .bar-row { display: grid; grid-template-columns: 150px 1fr 56px; gap: 10px; align-items: center; font-size: 12px; }
  .bar-track { height: 14px; background: #0f172a; border-radius: 4px; overflow: hidden; border: 1px solid #1b2a47; }
  .bar-fill { height: 100%; border-radius: 3px; }
  .timeline-scroll { max-height: 290px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; margin-top: 10px; }

  /* Methodology */
  .notes-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 960px) { .notes-grid { grid-template-columns: 1fr; } }
  .note-card { background: #0a101f; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; font-size: 12px; color: var(--muted); }
  .note-card h4 { margin: 0 0 6px; font-size: 12.5px; color: var(--text); }
  .note-card ul { margin: 0; padding-left: 16px; }
  .note-card li { margin: 3px 0; }
  code { font-family: var(--mono); font-size: 11.5px; color: #bae6fd; background: rgba(56,189,248,0.1); padding: 1px 4px; border-radius: 4px; }
  .foot { text-align: center; color: var(--dim); font-size: 11.5px; margin-top: 24px; }
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div>
      <h1>Screeps 宏观总指挥流 · v3-step3 纯 Speedrun 物理底座进化画布</h1>
      <p class="hero-sub" id="heroSub">宏观总指挥神经网络（22 → 28 tanh → 15）在真实 <code>krebs</code> Rust 沙盒中自主摸索发育、基建与外矿扩张策略</p>
    </div>
    <div class="badges">
      <span class="badge live">● 100% 真实 krebs 沙盒</span>
      <span class="badge" id="bMeta1">进化训练</span>
      <span class="badge" id="bMeta2">单局 15,000 tick</span>
      <span class="badge">零外部 CDN · 离线单文件</span>
    </div>
  </header>

  <section class="kpis" id="kpiGrid"></section>

  <!-- Section 1: Evolution Curve & Comparison Table -->
  <section class="section">
    <div class="sec-head">
      <div>
        <h2 class="sec-title"><span class="sec-num">1</span>进化曲线与参考基准对照</h2>
        <p class="sec-desc">展示第 1 代 → 第 25 代在 2 张训练图上的均分演进，悬浮可查看每代明细；基准虚线（如已提供 <code>data/baseline.json</code>）为规则型长跑参考 Bot 同图严格串行实跑结果。</p>
      </div>
      <div class="tabs" id="evoMetricTabs">
        <button class="tab active" data-mode="score">总分口径（含竞速加分）</button>
        <button class="tab" data-mode="cum">纯累计控制器进度口径</button>
      </div>
    </div>
    <div class="chart-box" id="evoChartBox">
      <svg id="evoSvg" viewBox="0 0 1000 320" preserveAspectRatio="xMidYMid meet"></svg>
      <div class="tooltip" id="evoTooltip"></div>
      <div class="legend" id="evoLegend"></div>
    </div>
    <div class="table-wrap">
      <table id="compareTable"></table>
    </div>
    <p class="sec-desc" style="margin-top:8px" id="baselineNote"></p>
  </section>

  <!-- Section 2: 50x50 2D Replay Player -->
  <section class="section">
    <div class="sec-head">
      <div>
        <h2 class="sec-title"><span class="sec-num">2</span>50×50 真实房间 2D 动画回放器</h2>
        <p class="sec-desc">一键切换 4 场真实录制的 <code>krebs</code> 房间回放（每 10 tick 采样一帧），支持拖拽时间轴、倍速播放与单步检视。</p>
      </div>
      <div class="tabs" id="replayTabs"></div>
    </div>
    <div class="replay-grid">
      <div class="canvas-card">
        <div class="canvas-wrap">
          <canvas id="roomCanvas" width="600" height="600"></canvas>
        </div>
        <div class="controls">
          <button class="btn primary" id="btnPlay">▶ 播放</button>
          <button class="btn" id="btnPrev" title="上一帧">◀ 上步</button>
          <button class="btn" id="btnNext" title="下一帧">下步 ▶</button>
          <button class="btn" id="btnReset">↺ 回到开头</button>
          <span style="flex:1"></span>
          <span style="font-size:11.5px;color:var(--dim)">倍速</span>
          <button class="btn speed" data-speed="1">1×</button>
          <button class="btn speed active" data-speed="2">2×</button>
          <button class="btn speed" data-speed="5">5×</button>
          <button class="btn speed" data-speed="10">10×</button>
        </div>
        <div class="timeline-wrap">
          <input type="range" class="scrubber" id="scrubber" min="0" max="100" value="0" />
          <div class="scrubber-marks" id="scrubberMarks"></div>
        </div>
        <div class="map-legend">
          <span class="leg-item"><span class="dot" style="background:#f59e0b;border-radius:2px"></span>能量源</span>
          <span class="leg-item"><span class="dot" style="background:#38bdf8;transform:rotate(45deg);border-radius:1px"></span>控制器</span>
          <span class="leg-item"><span class="dot" style="background:#f8fafc"></span>母巢</span>
          <span class="leg-item"><span class="dot" style="background:#fbbf24;border:1px solid #fff"></span>扩展 / 工地</span>
          <span class="leg-item"><span class="dot" style="background:#fde047"></span>掉落能量</span>
          <span class="leg-item"><span class="dot" style="background:#f59e0b"></span>采矿兵</span>
          <span class="leg-item"><span class="dot" style="background:#22d3ee"></span>搬运兵</span>
          <span class="leg-item"><span class="dot" style="background:#34d399"></span>升级兵</span>
          <span class="leg-item"><span class="dot" style="background:#c084fc"></span>建造兵</span>
        </div>
      </div>

      <div class="hud">
        <div class="hud-card">
          <div class="hud-title">
            <span id="hudReplayTitle">当前回放</span>
            <span id="hudSeedBadge" style="font-family:var(--mono);color:var(--sky)"></span>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px">
            <div class="hud-tick" id="hudTick">tick 1 / 3,000</div>
            <div style="font-family:var(--mono);font-size:14px;color:var(--emerald);font-weight:700" id="hudRcl">RCL 1</div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:11.5px;color:var(--muted)">
            <span id="hudProgText">0 / 200</span>
            <span id="hudCumText">累计进度 0</span>
          </div>
          <div class="prog-track"><div class="prog-fill" id="hudProgBar" style="width:0%"></div></div>
        </div>

        <div class="hud-card">
          <div class="hud-title"><span>房间实时指标</span><span id="hudSpawnState" style="color:var(--amber)"></span></div>
          <div class="hud-stats">
            <div class="mini-stat"><div class="k">可用能量 / 上限</div><div class="v" id="hudEnergy">300 / 300</div></div>
            <div class="mini-stat"><div class="k">扩展 / 工地</div><div class="v" id="hudExt">0 / 0</div></div>
            <div class="mini-stat"><div class="k">在场 creep 总数</div><div class="v" id="hudCreeps">0</div></div>
            <div class="mini-stat"><div class="k">地上掉落能量</div><div class="v" id="hudDrops">0</div></div>
          </div>
        </div>

        <div class="hud-card">
          <div class="hud-title"><span>固定 4 兵种实时人数</span><span>含孵化中</span></div>
          <div class="role-grid">
            <div class="role-box"><span class="rn"><span class="dot" style="background:#f59e0b"></span>采矿兵 harvester</span><span class="rc" id="rc0" style="color:#f59e0b">0</span></div>
            <div class="role-box"><span class="rn"><span class="dot" style="background:#22d3ee"></span>搬运兵 hauler</span><span class="rc" id="rc1" style="color:#22d3ee">0</span></div>
            <div class="role-box"><span class="rn"><span class="dot" style="background:#34d399"></span>升级兵 upgrader</span><span class="rc" id="rc2" style="color:#34d399">0</span></div>
            <div class="role-box"><span class="rn"><span class="dot" style="background:#c084fc"></span>建造兵 builder</span><span class="rc" id="rc3" style="color:#c084fc">0</span></div>
          </div>
        </div>

        <div class="hud-card" style="flex:1">
          <div class="hud-title"><span>关键事件流（孵化 / 放扩展 / 升 RCL）</span><span id="hudEvtCount">0 条</span></div>
          <div class="evt-feed" id="hudEvtFeed"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- Section 3: Strategy Timeline & Role Evolution -->
  <section class="section">
    <div class="sec-head">
      <div>
        <h2 class="sec-title"><span class="sec-num">3</span>AI 悟出的发育时间轴与兵种演变</h2>
        <p class="sec-desc">无需任何人工提示分，观察最强个体在 3,000 tick 内如何自主排布孵化顺序、兵种配比与扩展时机。</p>
      </div>
      <div class="tabs" id="stratTabs"></div>
    </div>

    <div class="dual-charts">
      <div class="chart-box">
        <div style="font-size:12px;color:var(--muted);font-weight:600;margin:2px 6px 6px">4 类兵种人数随 tick 变化曲线</div>
        <svg id="roleSvg" viewBox="0 0 600 220" preserveAspectRatio="xMidYMid meet"></svg>
        <div class="legend">
          <span class="leg-item"><span class="swatch" style="background:#f59e0b"></span>采矿兵</span>
          <span class="leg-item"><span class="swatch" style="background:#22d3ee"></span>搬运兵</span>
          <span class="leg-item"><span class="swatch" style="background:#34d399"></span>升级兵</span>
          <span class="leg-item"><span class="swatch" style="background:#c084fc"></span>建造兵</span>
          <span class="leg-item"><span class="swatch dash" style="border-color:#94a3b8"></span>RCL 升级节点</span>
        </div>
      </div>
      <div class="chart-box">
        <div style="font-size:12px;color:var(--muted);font-weight:600;margin:2px 6px 6px">4 场回放累计控制器总进度对比</div>
        <svg id="progCompareSvg" viewBox="0 0 600 220" preserveAspectRatio="xMidYMid meet"></svg>
        <div class="legend" id="progCompareLegend"></div>
      </div>
    </div>

    <div class="hud-card" style="margin-bottom:14px">
      <div class="hud-title"><span id="actionDistTitle">实际执行动作分布</span><span>仅统计成功孵化或放工地次数</span></div>
      <div class="bar-list" id="actionBars"></div>
    </div>

    <div class="sec-head" style="margin-bottom:6px">
      <div style="font-size:13px;font-weight:600;color:var(--text)">完整发育事件时间轴</div>
      <div class="tabs" id="evtFilterTabs">
        <button class="tab active" data-filter="all">全部</button>
        <button class="tab" data-filter="rcl">RCL 突破</button>
        <button class="tab" data-filter="ext">放置扩展</button>
        <button class="tab" data-filter="cont">矿容器</button>
        <button class="tab" data-filter="road">道路</button>
        <button class="tab" data-filter="remote">外矿</button>
        <button class="tab" data-filter="spawn">孵化 creep</button>
      </div>
    </div>
    <div class="timeline-scroll">
      <table id="stratEvtTable"></table>
    </div>
  </section>

  <!-- Section 4: Methodology -->
  <section class="section">
    <div class="sec-head">
      <div>
        <h2 class="sec-title"><span class="sec-num">4</span>实验设计与口径说明</h2>
        <p class="sec-desc">全部数据均由本机 <code>krebs</code> Rust 沙盒真实跑出，无 Mock、无人工暗示分。</p>
      </div>
    </div>
    <div class="notes-grid" id="notesGrid"></div>
  </section>

  <footer class="foot">
    Screeps 宏观总指挥流第一版进化实验 · 数据来源：本机 krebs Rust 沙盒实跑（<span id="footMeta"></span>）
  </footer>
</div>

<script id="evo-data" type="application/json">${payloadStr}</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById('evo-data').textContent);
  const {meta, history, gen1Typical, best, baseline, replays, actionLabels, actionShort} = DATA;
  const ROLE_NAMES = ['harvester', 'hauler', 'upgrader', 'builder'];
  const ROLE_CN = ['采矿兵', '搬运兵', '升级兵', '建造兵'];
  const ROLE_COLORS = ['#f59e0b', '#22d3ee', '#34d399', '#c084fc', '#fb923c', '#2dd4bf', '#e879f9'];
  const REPLAY_COLORS = ['#fb7185', '#fbbf24', '#34d399', '#38bdf8', '#c084fc', '#2dd4bf'];

  const fmt = (n) => (n === null || n === undefined || Number.isNaN(n)) ? '—' : Math.round(n).toLocaleString('en-US');
  const fmtTick = (t) => (t === null || t === undefined) ? '未达成' : (t.toLocaleString('en-US') + ' tick');
  const pct = (a, b) => b ? (((a - b) / b) * 100).toFixed(1) + '%' : '—';

  // Header & Footer metadata
  const topo = meta.topology || {inSize: 13, hiddenSize: 16, outSize: 8};
  const worldLabel = meta.world || '1x1';
  document.getElementById('heroSub').innerHTML = \`神经网络（\${topo.inSize} → \${topo.hiddenSize} tanh → \${topo.outSize}）在真实 <code>krebs</code> \${worldLabel} 沙盒中自主摸索发育、基建与外矿策略\`;
  document.getElementById('bMeta1').textContent = \`\${meta.config.generations} 代 × \${meta.config.population} 个体 · \${meta.totalRuns} 局\`;
  document.getElementById('bMeta2').textContent = \`\${worldLabel} · 单局 \${fmt(meta.maxTicks)} tick\`;
  document.getElementById('footMeta').textContent = \`总对局 \${meta.totalRuns} 局 · 耗时 \${meta.totalWallSec}s · 错误 \${meta.totalErrors}\`;

  // KPI strip
  const g1Best = history[0].bestScore;
  const gainRatio = g1Best > 0 ? (best.meanScore / g1Best).toFixed(2) + '×' : '—';
  const hasBaseline = Boolean(
    baseline && baseline.summary && Array.isArray(baseline.runs) && baseline.runs.length >= 3 &&
    (!baseline.meta?.maxTicks || baseline.meta.maxTicks === meta.maxTicks)
  );
  const baseLabel = hasBaseline ? (baseline.meta?.botLabel || '规则型长跑参考 Bot') : '';
  const baseTrainCum = hasBaseline ? baseline.summary.trainMeanCumProgress : null;
  const aiTrainCum = best.meanCumProgress;
  const blind = best.blindRun;
  const baseBlind = hasBaseline ? baseline.runs[2] : null;
  const milestoneNote = best.meanRcl5Tick
    ? \`RCL 5：<b>\${fmtTick(best.meanRcl5Tick)}</b>\`
    : (best.meanRcl4Tick
        ? \`RCL 4：<b>\${fmtTick(best.meanRcl4Tick)}</b>\`
        : \`RCL 3：<b>\${best.meanRcl3Tick ? fmtTick(best.meanRcl3Tick) : '未达成'}</b>\`);

  const kpis = [
    {
      label: '最终最强平均总分（训练图）',
      val: fmt(best.meanScore),
      note: \`第 1 代最高 \${fmt(g1Best)} → <b class="up">提升 \${gainRatio}</b>（第 \${best.gen} 代达成）\`,
      accent: '#34d399',
    },
    {
      label: '训练图平均累计控制器进度',
      val: fmt(aiTrainCum),
      note: hasBaseline
        ? \`\${baseLabel} <b>\${fmt(baseTrainCum)}</b>（差值 <b class="\${aiTrainCum >= baseTrainCum ? 'up' : 'warn'}">\${aiTrainCum >= baseTrainCum ? '+' : ''}\${fmt(aiTrainCum - baseTrainCum)}</b>）\`
        : \`最高达到 <b>RCL \${best.maxRcl}</b> · \${worldLabel} 世界实跑\`,
      accent: '#22d3ee',
    },
    {
      label: '盲测图泛化累计进度（Seed ' + meta.seeds.blind.seed + '）',
      val: fmt(blind.cumProgress),
      note: hasBaseline
        ? \`RCL \${blind.rcl} · 总分 <b>\${fmt(blind.score)}</b> · \${baseLabel} <b>\${fmt(baseBlind.cumProgress)}</b>\`
        : \`RCL \${blind.rcl} · 总分 <b>\${fmt(blind.score)}</b> · 未参与训练\`,
      accent: '#38bdf8',
    },
    {
      label: '核心 RCL 里程碑',
      val: best.meanRcl3Tick ? 'R3 ' + fmt(best.meanRcl3Tick) + 't' : (best.meanRcl2Tick ? 'R2 ' + fmt(best.meanRcl2Tick) + 't' : '未达'),
      note: milestoneNote,
      accent: '#fbbf24',
    },
    {
      label: '真实沙盒对局与耗时',
      val: meta.totalRuns.toLocaleString('en-US') + ' 局',
      note: \`进化 \${meta.totalWallSec}s · 错误 <b class="\${meta.totalErrors === 0 ? 'up' : 'warn'}">\${meta.totalErrors}</b>\${meta.stage1Ticks ? ' · 两段式淘汰' : ''}\`,
      accent: '#c084fc',
    },
  ];
  document.getElementById('kpiGrid').innerHTML = kpis.map(k => \`
    <div class="kpi" style="--accent:\${k.accent}">
      <div class="kpi-label">\${k.label}</div>
      <div class="kpi-val">\${k.val}</div>
      <div class="kpi-note">\${k.note}</div>
    </div>
  \`).join('');

  // ===================== SECTION 1: Evolution Chart =====================
  let evoMode = 'score';
  const evoSvg = document.getElementById('evoSvg');
  const evoTip = document.getElementById('evoTooltip');
  const evoLegend = document.getElementById('evoLegend');

  function svgEl(tag, attrs = {}, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function renderEvoChart() {
    evoSvg.innerHTML = '';
    const W = 1000, H = 320;
    const pad = {l: 70, r: 28, t: 22, b: 38};
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const isScore = evoMode === 'score';
    const baseRef = hasBaseline
      ? (isScore ? baseline.summary.trainMeanScore : baseline.summary.trainMeanCumProgress)
      : null;
    const series = isScore ? [
      {name: '最高分（Top 1）', color: '#34d399', vals: history.map(h => h.bestScore), width: 2.8},
      {name: '精英均分（Top 4）', color: '#38bdf8', vals: history.map(h => h.eliteAvg), width: 2.2},
      {name: '群体均分（24 个体）', color: '#a78bfa', vals: history.map(h => h.popAvg), width: 1.9},
    ] : [
      {name: '最强累计进度（Top 1）', color: '#34d399', vals: history.map(h => h.bestCumProgress), width: 2.8},
      {name: '群体累计进度均值', color: '#a78bfa', vals: history.map(h => h.popCumAvg), width: 2.0},
    ];

    const maxVal = Math.max(
      1000,
      baseRef ?? 0,
      ...series.flatMap(s => s.vals)
    ) * 1.12;

    const xOf = (idx) => pad.l + (history.length <= 1 ? pw / 2 : (idx / (history.length - 1)) * pw);
    const yOf = (val) => pad.t + ph - (val / maxVal) * ph;

    // Gridlines
    for (let i = 0; i <= 5; i++) {
      const v = (maxVal * i) / 5;
      const y = yOf(v);
      evoSvg.appendChild(svgEl('line', {x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1c2a44', 'stroke-width': 1}));
      evoSvg.appendChild(svgEl('text', {x: pad.l - 10, y: y + 4, fill: '#7f95b9', 'font-size': 11, 'text-anchor': 'end', 'font-family': 'var(--mono)'}, fmt(v)));
    }
    history.forEach((h, idx) => {
      if (idx === 0 || idx === history.length - 1 || (h.gen % 5 === 0)) {
        const x = xOf(idx);
        evoSvg.appendChild(svgEl('text', {x, y: H - 14, fill: '#7f95b9', 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)'}, 'G' + h.gen));
      }
    });

    // Baseline reference dashed line (optional)
    if (baseRef !== null) {
      const by = yOf(baseRef);
      evoSvg.appendChild(svgEl('line', {x1: pad.l, y1: by, x2: W - pad.r, y2: by, stroke: '#fbbf24', 'stroke-width': 2, 'stroke-dasharray': '7 5'}));
      evoSvg.appendChild(svgEl('text', {
        x: W - pad.r - 6,
        y: Math.max(pad.t + 12, by - 7),
        fill: '#fbbf24',
        'font-size': 11,
        'text-anchor': 'end',
        'font-family': 'var(--mono)',
        'font-weight': 700,
      }, \`\${baseLabel} 基准: \${fmt(baseRef)}\`));
    }

    // Area under top curve
    const topVals = series[0].vals;
    let areaD = \`M \${xOf(0)} \${yOf(0)}\`;
    topVals.forEach((v, i) => { areaD += \` L \${xOf(i)} \${yOf(v)}\`; });
    areaD += \` L \${xOf(topVals.length - 1)} \${yOf(0)} Z\`;
    const defs = svgEl('defs');
    const lg = svgEl('linearGradient', {id: 'evoAreaGrad', x1: 0, y1: 0, x2: 0, y2: 1});
    lg.appendChild(svgEl('stop', {offset: '0%', 'stop-color': '#34d399', 'stop-opacity': 0.24}));
    lg.appendChild(svgEl('stop', {offset: '100%', 'stop-color': '#34d399', 'stop-opacity': 0.01}));
    defs.appendChild(lg);
    evoSvg.appendChild(defs);
    evoSvg.appendChild(svgEl('path', {d: areaD, fill: 'url(#evoAreaGrad)'}));

    // Lines & points
    for (const s of series) {
      const pts = s.vals.map((v, i) => \`\${xOf(i)},\${yOf(v)}\`).join(' ');
      evoSvg.appendChild(svgEl('polyline', {points: pts, fill: 'none', stroke: s.color, 'stroke-width': s.width, 'stroke-linejoin': 'round'}));
      s.vals.forEach((v, i) => {
        evoSvg.appendChild(svgEl('circle', {cx: xOf(i), cy: yOf(v), r: i === s.vals.length - 1 ? 4.2 : 2.5, fill: s.color}));
      });
    }

    // Hover crosshair & overlay
    const cross = svgEl('line', {x1: 0, y1: pad.t, x2: 0, y2: pad.t + ph, stroke: '#94a3b8', 'stroke-width': 1, 'stroke-dasharray': '3 3', visibility: 'hidden'});
    evoSvg.appendChild(cross);
    const overlay = svgEl('rect', {x: pad.l, y: pad.t, width: pw, height: ph, fill: 'transparent', style: 'cursor:crosshair'});
    evoSvg.appendChild(overlay);

    overlay.addEventListener('mousemove', (ev) => {
      const rect = evoSvg.getBoundingClientRect();
      const mx = ((ev.clientX - rect.left) / rect.width) * W;
      const ratio = Math.max(0, Math.min(1, (mx - pad.l) / pw));
      const idx = Math.round(ratio * (history.length - 1));
      const h = history[idx];
      const cx = xOf(idx);
      cross.setAttribute('x1', cx);
      cross.setAttribute('x2', cx);
      cross.setAttribute('visibility', 'visible');

      evoTip.style.display = 'block';
      evoTip.innerHTML = \`
        <div class="tt-title">第 \${h.gen} 代（RCL \${h.maxRcl}）</div>
        <div class="tt-row"><span>最高分</span><span class="tt-val" style="color:#34d399">\${fmt(h.bestScore)}</span></div>
        <div class="tt-row"><span>Top 4 均分</span><span class="tt-val" style="color:#38bdf8">\${fmt(h.eliteAvg)}</span></div>
        <div class="tt-row"><span>群体均分</span><span class="tt-val" style="color:#a78bfa">\${fmt(h.popAvg)}</span></div>
        <div class="tt-row"><span>最强累计进度</span><span class="tt-val">\${fmt(h.bestCumProgress)}</span></div>
        <div class="tt-row"><span>RCL 2 / 3 均值</span><span class="tt-val">\${h.bestRcl2Tick ? h.bestRcl2Tick + 't' : '—'} / \${h.bestRcl3Tick ? h.bestRcl3Tick + 't' : '—'}</span></div>
        <div class="tt-row"><span>变异率 / σ</span><span class="tt-val">\${h.mutationRate} / \${h.mutationSigma}</span></div>
      \`;
      const leftPx = (cx / W) * rect.width;
      evoTip.style.left = (leftPx > rect.width * 0.65 ? leftPx - 215 : leftPx + 18) + 'px';
      evoTip.style.top = '18px';
    });
    overlay.addEventListener('mouseleave', () => {
      cross.setAttribute('visibility', 'hidden');
      evoTip.style.display = 'none';
    });

    evoLegend.innerHTML = series.map(s => \`<span class="leg-item"><span class="swatch" style="background:\${s.color}"></span>\${s.name}</span>\`).join('') +
      (hasBaseline ? \`<span class="leg-item"><span class="swatch dash" style="border-color:#fbbf24"></span>\${baseLabel}（严格串行）</span>\` : '');
  }

  document.getElementById('evoMetricTabs').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-mode]');
    if (!btn) return;
    evoMode = btn.dataset.mode;
    document.querySelectorAll('#evoMetricTabs .tab').forEach(b => b.classList.toggle('active', b === btn));
    renderEvoChart();
  });
  renderEvoChart();

  // Comparison Table
  function buildCompareTable() {
    const tSeeds = meta.seeds.train;
    const bSeed = meta.seeds.blind;
    const g1Runs = gen1Typical?.runs;
    const hasGen1Comparable = Boolean(
      gen1Typical &&
      Array.isArray(g1Runs) &&
      g1Runs.length >= 2 &&
      (gen1Typical.ticksEvaluated === undefined || gen1Typical.ticksEvaluated === null || gen1Typical.ticksEvaluated === meta.maxTicks)
    );
    const g1RoleLabel = gen1Typical?.backfilledToMaxTicks
      ? \`第 1 代典型个体（#\${gen1Typical.rank} 补测满 \${fmt(meta.maxTicks)}t）\`
      : '第 1 代典型个体';
    const aiRuns = best.trainRuns || [];
    const baseRuns = hasBaseline ? baseline.runs : [];
    const rows = [];
    tSeeds.forEach((ts, i) => {
      if (aiRuns[i]) rows.push({map: ts.shortLabel, role: 'AI 最强代 (G' + best.gen + ')', cls: 'ai', r: aiRuns[i], hl: true});
      if (i < baseRuns.length && hasBaseline && baseRuns[i].seed === ts.seed) rows.push({map: ts.shortLabel, role: baseLabel, cls: 'base', r: baseRuns[i]});
      if (i < 2 && hasGen1Comparable && g1Runs[i]) rows.push({map: ts.shortLabel, role: g1RoleLabel, cls: 'g1', r: g1Runs[i]});
    });
    if (best.blindRun) rows.push({map: bSeed.shortLabel + '（盲测 ' + fmt(best.blindRun.tick || meta.maxTicks) + 't）', role: 'AI 最强代 (G' + best.gen + ')', cls: 'ai', r: best.blindRun, hl: true});
    if (best.blindRun15k) rows.push({map: bSeed.shortLabel + '（盲测 15,000t）', role: 'AI 最强代 (G' + best.gen + ')', cls: 'ai', r: best.blindRun15k, hl: true});
    if (best.blindExtraRun && meta.seeds.extraBlind) rows.push({map: meta.seeds.extraBlind.shortLabel + '（新盲测）', role: 'AI 最强代 (G' + best.gen + ')', cls: 'ai', r: best.blindExtraRun, hl: true});
    if (DATA.benchmarks && DATA.benchmarks.v2Champion) {
      const v2 = DATA.benchmarks.v2Champion;
      if (v2.at10000) rows.push({map: bSeed.shortLabel + '（10,000t 对照）', role: 'v2 冠军（历史源码复跑）', cls: 'base', r: {...v2.at10000, score: v2.at10000.scoreCurrentFormula ?? v2.at10000.score}});
      if (v2.at15000) rows.push({map: bSeed.shortLabel + '（15,000t 对照）', role: 'v2 冠军（历史源码复跑）', cls: 'base', r: {...v2.at15000, score: v2.at15000.scoreCurrentFormula ?? v2.at15000.score}});
    }
    if (DATA.benchmarks && DATA.benchmarks.v3Step1Champion) {
      const s1 = DATA.benchmarks.v3Step1Champion;
      if (s1.blind10k) rows.push({map: bSeed.shortLabel + '（v3-step1 对照）', role: 'v3-step1 冠军（原运行时）', cls: 'base', r: {...s1.blind10k, score: s1.blind10k.scoreCurrentFormula ?? s1.blind10k.score}});
      if (s1.blind15k) rows.push({map: bSeed.shortLabel + '（v3-step1 15,000t）', role: 'v3-step1 冠军（原运行时）', cls: 'base', r: {...s1.blind15k, score: s1.blind15k.scoreCurrentFormula ?? s1.blind15k.score}});
    }
    if (DATA.benchmarks && DATA.benchmarks.v3Step2Champion) {
      const s2 = DATA.benchmarks.v3Step2Champion;
      if (s2.blind10k) rows.push({map: bSeed.shortLabel + '（v3-step2 对照）', role: 'v3-step2 冠军（原运行时）', cls: 'base', r: {...s2.blind10k, score: s2.blind10k.scoreCurrentFormula ?? s2.blind10k.score}});
      if (s2.blind15k) rows.push({map: bSeed.shortLabel + '（v3-step2 15,000t）', role: 'v3-step2 冠军（原运行时）', cls: 'base', r: {...s2.blind15k, score: s2.blind15k.scoreCurrentFormula ?? s2.blind15k.score}});
      if (s2.blindExtra10k) rows.push({map: (meta.seeds.extraBlind ? meta.seeds.extraBlind.shortLabel : 'Seed 19') + '（v3-step2）', role: 'v3-step2 冠军（原运行时）', cls: 'base', r: {...s2.blindExtra10k, score: s2.blindExtra10k.scoreCurrentFormula ?? s2.blindExtra10k.score}});
    }
    if (DATA.benchmarks && DATA.benchmarks.humanWorldRecord) {
      const h = DATA.benchmarks.humanWorldRecord;
      rows.push({map: bSeed.shortLabel + '（人类标尺）', role: '人类世界纪录', cls: 'base', r: {rcl: h.rcl, cumProgress: h.cumProgress, rcl2Tick: h.rcl2Tick, rcl3Tick: h.rcl3Tick, rcl4Tick: h.rcl4Tick, rcl5Tick: h.rcl5Tick, ext: '—', containers: '—', roadsBuilt: '—', hasStorage: 0, remotesActive: '—', creeps: '—', score: null}});
    }
    const head = \`<thead><tr>
      <th>地图种子</th><th>选手</th><th class="num">终态 RCL</th><th class="num">累计控制器总进度</th>
      <th class="num">R2</th><th class="num">R3</th><th class="num">R4</th><th class="num">R5</th>
      <th class="num">扩展</th><th class="num">容器</th><th class="num">道路</th><th class="num">仓库</th><th class="num">外矿</th>
      <th class="num">creep</th><th class="num">总分</th>
    </tr></thead>\`;
    const body = rows.map(row => {
      const r = row.r;
      const ext = r.ext ?? r.extensions ?? 0;
      const fTick = (v, src) => (v !== null && v !== undefined ? fmt(v) + 't' : (src === 'unlogged' ? '已达' : '—'));
      return \`<tr class="\${row.hl ? 'hl' : ''}">
        <td>\${row.map}</td>
        <td><span class="tag \${row.cls}">\${row.role}</span></td>
        <td class="num">RCL \${r.rcl}</td>
        <td class="num" style="font-weight:700">\${fmt(r.cumProgress)}</td>
        <td class="num">\${fTick(r.rcl2Tick, r.rcl2TickSource)}</td>
        <td class="num">\${fTick(r.rcl3Tick, r.rcl3TickSource)}</td>
        <td class="num">\${fTick(r.rcl4Tick, null)}</td>
        <td class="num">\${fTick(r.rcl5Tick, null)}</td>
        <td class="num">\${ext}</td>
        <td class="num">\${r.containers ?? 0}</td>
        <td class="num">\${r.roadsBuilt ?? 0}</td>
        <td class="num">\${r.hasStorage ? '有' : '—'}</td>
        <td class="num">\${r.remotesActive ?? 0}</td>
        <td class="num">\${r.creeps}</td>
        <td class="num" style="font-weight:700;color:\${row.cls === 'ai' ? 'var(--emerald)' : (row.cls === 'base' ? 'var(--amber)' : 'var(--rose)')}">\${fmt(r.score)}</td>
      </tr>\`;
    }).join('');
    document.getElementById('compareTable').innerHTML = head + '<tbody>' + body + '</tbody>';

    const anyUnlogged = hasBaseline && baseRuns.some(r => r.rcl2TickSource === 'unlogged' || r.rcl3TickSource === 'unlogged');
    const notes = [];
    if (!hasBaseline) {
      notes.push('当前未包含外部对照基准数据（或与当前 ' + fmt(meta.maxTicks) + ' tick 口径不一致），可通过 <code>node scripts/run-baseline.mjs --bot &lt;path&gt; --ticks ' + meta.maxTicks + '</code> 生成同口径 <code>data/baseline.json</code>。');
    } else if (anyUnlogged) {
      notes.push(\`\${baseLabel} 为匿名外部黑盒参考数值，若其控制台未打印精确 RCL 升级 tick，则表格标注「已达（未打印）」，其「总分」列仅计入精确终态累计控制器进度。\`);
    } else {
      notes.push(\`AI 与\${baseLabel} 均在相同 3 张地图种子上以 \${fmt(meta.maxTicks)} tick 口径实跑，且外部参考 Bot 严格串行单跑。\`);
    }
    if (!hasGen1Comparable && gen1Typical) {
      notes.push(\`第 1 代典型个体评估时长（\${fmt(gen1Typical.ticksEvaluated)} tick）与主实验时长（\${fmt(meta.maxTicks)} tick）不一致，已从同表对比中跳过以免失真。\`);
    } else if (gen1Typical?.backfilledToMaxTicks) {
      notes.push(\`第 1 代典型个体保留原始淘汰名次 #\${gen1Typical.rank}（stage \${gen1Typical.stage}），已按同一组权重在真实 krebs 沙盒补测满 \${fmt(meta.maxTicks)} tick 以对齐对比口径。\`);
    }
    notes.push('人类无市场全自动 RCL 5 竞速世界纪录标尺：RCL 2 = 578 tick、RCL 3 = 2,081 tick、RCL 4 = 4,143 tick、RCL 5 = 8,918 tick（累计灌能 585,200）。v2 历史基线在 Seed 11 为 RCL 3 @ 10,662 tick、15,000 tick 累计进度 62,249、外矿运回 0。');
    document.getElementById('baselineNote').innerHTML = '说明：' + notes.join(' ');
  }
  buildCompareTable();

  // ===================== SECTION 2: 2D Canvas Replay Player =====================
  function decodeTerrainRle(rle) {
    const out = new Uint8Array(2500);
    let idx = 0, i = 0;
    while (i < rle.length && idx < 2500) {
      let num = '';
      while (i < rle.length && rle[i] >= '0' && rle[i] <= '9') num += rle[i++];
      const ch = rle[i++] || '0';
      const val = ch === '1' ? 1 : (ch === '2' ? 2 : 0);
      const count = num ? parseInt(num, 10) : 1;
      for (let k = 0; k < count && idx < 2500; k++) out[idx++] = val;
    }
    return out;
  }

  const terrainCache = new Map();
  function getStaticCanvas(replay) {
    if (terrainCache.has(replay.id)) return terrainCache.get(replay.id);
    const tile = 12;
    const c = document.createElement('canvas');
    c.width = 50 * tile;
    c.height = 50 * tile;
    const g = c.getContext('2d');
    const terr = decodeTerrainRle(replay.staticRoom.terrainRle);
    for (let y = 0; y < 50; y++) {
      for (let x = 0; x < 50; x++) {
        const v = terr[y * 50 + x];
        if (v === 1) {
          g.fillStyle = '#1b263b';
          g.fillRect(x * tile, y * tile, tile, tile);
          g.fillStyle = '#25344f';
          g.fillRect(x * tile + 1, y * tile + 1, tile - 2, tile - 2);
        } else if (v === 2) {
          g.fillStyle = '#1d2b1e';
          g.fillRect(x * tile, y * tile, tile, tile);
          g.fillStyle = '#243825';
          g.fillRect(x * tile + 2, y * tile + 2, tile - 4, tile - 4);
        } else {
          g.fillStyle = ((x + y) & 1) === 0 ? '#0b1120' : '#0d1425';
          g.fillRect(x * tile, y * tile, tile, tile);
        }
      }
    }
    // Subtle grid border around exit edges
    g.strokeStyle = 'rgba(56,189,248,0.12)';
    g.lineWidth = 1;
    g.strokeRect(0.5, 0.5, 50 * tile - 1, 50 * tile - 1);
    terrainCache.set(replay.id, c);
    return c;
  }

  let activeReplayIdx = 2; // default to final best train 1
  let frameIdx = 0;
  let playing = false;
  let speed = 2;
  let lastAnim = 0;
  let accMs = 0;

  const canvas = document.getElementById('roomCanvas');
  const ctx = canvas.getContext('2d');
  const scrubber = document.getElementById('scrubber');
  const marksEl = document.getElementById('scrubberMarks');

  const replayTabsEl = document.getElementById('replayTabs');
  replayTabsEl.innerHTML = replays.map((r, i) => \`
    <button class="tab \${i === activeReplayIdx ? 'active' : ''}" data-ridx="\${i}">
      \${r.title.replace(/^第 \\d+ 代 · /, m => m)}
      <span class="pill">RCL \${r.summary?.rcl ?? 0} · \${fmt(r.summary?.cumProgress ?? 0)}</span>
    </button>
  \`).join('');

  function eventLabel(ev) {
    if (ev.k === 'rcl') return \`突破至 RCL \${ev.l}（能量 \${ev.e}/\${ev.c}）\`;
    if (ev.k === 'ext') return \`放置扩展工地 (\${ev.x},\${ev.y}) · 第 \${ev.n} 个\`;
    if (ev.k === 'cont') return \`放置矿点容器工地 (\${ev.x},\${ev.y})\`;
    if (ev.k === 'ucont') return \`放置升级容器工地 (\${ev.x},\${ev.y})\`;
    if (ev.k === 'storage') return \`放置仓库工地 (\${ev.x},\${ev.y})\`;
    if (ev.k === 'road') return \`铺设主干路工地 \${ev.n} 格\`;
    if (ev.k === 'remote') return \`激活外矿房 \${ev.rm}\`;
    if (ev.k === 'spawn') return \`\${actionShort[ev.a] || ev.r}（\${ev.b} 部件 / \${ev.cost} 能量\${ev.rr ? ' -> ' + ev.rr : ''}）\`;
    return '';
  }

  function renderFrame() {
    const rep = replays[activeReplayIdx];
    const f = rep.frames[frameIdx];
    if (!f) return;
    const tile = 12;
    ctx.drawImage(getStaticCanvas(rep), 0, 0);

    const sr = rep.staticRoom;
    // Sources
    for (const [sx, sy] of sr.sources) {
      const cx = (sx + 0.5) * tile, cy = (sy + 0.5) * tile;
      ctx.fillStyle = 'rgba(245,158,11,0.22)';
      ctx.beginPath(); ctx.arc(cx, cy, tile * 0.9, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath(); ctx.roundRect(sx * tile + 1.5, sy * tile + 1.5, tile - 3, tile - 3, 2.5); ctx.fill();
      ctx.fillStyle = '#fef08a';
      ctx.beginPath(); ctx.arc(cx, cy, 2.4, 0, Math.PI * 2); ctx.fill();
    }

    // Controller
    {
      const [cx0, cy0] = sr.ctrl;
      const cx = (cx0 + 0.5) * tile, cy = (cy0 + 0.5) * tile;
      const pctP = f.pt > 0 ? Math.min(1, f.p / f.pt) : 0;
      ctx.strokeStyle = 'rgba(56,189,248,0.25)';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(cx, cy, tile * 1.15, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(cx, cy, tile * 1.15, -Math.PI / 2, -Math.PI / 2 + pctP * Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#0c4a6e';
      ctx.beginPath();
      ctx.moveTo(cx, cy - tile * 0.62); ctx.lineTo(cx + tile * 0.62, cy);
      ctx.lineTo(cx, cy + tile * 0.62); ctx.lineTo(cx - tile * 0.62, cy);
      ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#7dd3fc'; ctx.lineWidth = 1.2; ctx.stroke();
      ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 8px monospace';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(String(f.l), cx, cy + 0.5);
    }

    // Dropped energy
    for (const [dx, dy, amt] of f.dr) {
      const cx = (dx + 0.5) * tile, cy = (dy + 0.5) * tile;
      const r = Math.max(2, Math.min(4.8, 1.8 + Math.sqrt(amt) * 0.14));
      ctx.fillStyle = 'rgba(253,224,71,0.32)';
      ctx.beginPath(); ctx.arc(cx, cy, r + 2, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#fde047';
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fill();
    }

    // Construction sites
    for (const [sx, sy, sp, spt] of f.st) {
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([2, 2]);
      ctx.strokeRect(sx * tile + 1.5, sy * tile + 1.5, tile - 3, tile - 3);
      ctx.setLineDash([]);
      const frac = spt > 0 ? sp / spt : 0;
      if (frac > 0) {
        ctx.fillStyle = 'rgba(251,191,36,0.45)';
        ctx.fillRect(sx * tile + 2, sy * tile + tile - 2 - (tile - 4) * frac, tile - 4, (tile - 4) * frac);
      }
    }

    // Extensions
    for (const [ex, ey, ee] of f.ext) {
      const cx = (ex + 0.5) * tile, cy = (ey + 0.5) * tile;
      ctx.fillStyle = '#1e293b';
      ctx.beginPath(); ctx.arc(cx, cy, tile * 0.42, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 1.2; ctx.stroke();
      if (ee > 0) {
        const fillR = (tile * 0.34) * Math.min(1, ee / 50);
        ctx.fillStyle = '#fde047';
        ctx.beginPath(); ctx.arc(cx, cy, fillR, 0, Math.PI * 2); ctx.fill();
      }
    }

    // Spawn
    {
      const [spx, spy] = sr.spawn;
      const cx = (spx + 0.5) * tile, cy = (spy + 0.5) * tile;
      ctx.fillStyle = '#0f172a';
      ctx.beginPath(); ctx.arc(cx, cy, tile * 0.78, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = f.sp ? '#34d399' : '#f8fafc';
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.fillStyle = '#f8fafc';
      ctx.beginPath(); ctx.arc(cx, cy, tile * 0.36, 0, Math.PI * 2); ctx.fill();
      if (f.sp) {
        ctx.fillStyle = '#34d399';
        ctx.beginPath(); ctx.arc(cx, cy, tile * 0.2, 0, Math.PI * 2); ctx.fill();
      }
    }

    // Creeps
    for (const [x, y, rIdx, ce, ccap, bLen, spawning] of f.cr) {
      if (spawning) continue;
      const cx = (x + 0.5) * tile, cy = (y + 0.5) * tile;
      const col = ROLE_COLORS[rIdx] || '#e2e8f0';
      const radius = Math.max(3.6, Math.min(5.7, 3.2 + bLen * 0.24));
      ctx.fillStyle = 'rgba(0,0,0,0.45)';
      ctx.beginPath(); ctx.arc(cx, cy + 0.7, radius + 0.6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(cx, cy, radius, 0, Math.PI * 2); ctx.fill();
      if (ce > 0 && ccap > 0) {
        ctx.fillStyle = '#fef9c3';
        ctx.beginPath(); ctx.arc(cx, cy, radius * Math.max(0.28, Math.min(0.62, ce / ccap * 0.62)), 0, Math.PI * 2); ctx.fill();
      }
    }

    // Corner tick watermark
    ctx.fillStyle = 'rgba(7,11,20,0.72)';
    ctx.fillRect(6, 6, 128, 22);
    ctx.fillStyle = '#e6eefc';
    ctx.font = 'bold 11px monospace';
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(\`tick \${f.t}  RCL \${f.l}\`, 13, 17);

    // Update HUD
    document.getElementById('hudReplayTitle').textContent = rep.title;
    document.getElementById('hudSeedBadge').textContent = \`Seed \${rep.seed}\`;
    document.getElementById('hudTick').textContent = \`tick \${f.t.toLocaleString()} / \${rep.maxTicks.toLocaleString()}\`;
    document.getElementById('hudRcl').textContent = \`RCL \${f.l}\`;
    const pctP = f.pt > 0 ? Math.min(100, (f.p / f.pt) * 100) : 0;
    document.getElementById('hudProgText').textContent = \`\${fmt(f.p)} / \${fmt(f.pt)} (\${pctP.toFixed(1)}%)\`;
    document.getElementById('hudCumText').textContent = \`累计进度 \${fmt(f.cp)}\`;
    document.getElementById('hudProgBar').style.width = pctP.toFixed(1) + '%';
    document.getElementById('hudEnergy').textContent = \`\${f.e} / \${f.c}\`;
    document.getElementById('hudExt').textContent = \`\${f.ext.length} / \${f.st.length}\`;
    document.getElementById('hudCreeps').textContent = String(f.cr.length);
    const dropSum = f.dr.reduce((a, d) => a + d[2], 0);
    document.getElementById('hudDrops').textContent = fmt(dropSum);
    document.getElementById('hudSpawnState').textContent = f.sp ? '● 孵化中' : '○ 空闲';
    for (let i = 0; i < 4; i++) document.getElementById('rc' + i).textContent = String(f.rc[i] || 0);
    scrubber.value = String(frameIdx);

    // Event feed centered around current tick
    const evs = rep.events;
    document.getElementById('hudEvtCount').textContent = evs.length + ' 条';
    let lastPastIdx = -1;
    for (let i = 0; i < evs.length; i++) if (evs[i].t <= f.t) lastPastIdx = i;
    const winStart = Math.max(0, lastPastIdx - 6);
    const winEnd = Math.min(evs.length, winStart + 14);
    const feedEl = document.getElementById('hudEvtFeed');
    feedEl.innerHTML = evs.slice(winStart, winEnd).map((ev, k) => {
      const idx = winStart + k;
      const cls = idx === lastPastIdx ? 'current' : (ev.t > f.t ? 'future' : '');
      const kMap = {rcl: 'RCL', ext: '扩展', cont: '矿容器', ucont: '升容', storage: '仓库', road: '道路', remote: '外矿', spawn: '孵化'};
      const kLabel = kMap[ev.k] || ev.k;
      return \`<div class="evt-row \${cls}"><span class="evt-t">@\${ev.t}</span><span class="evt-k \${ev.k}">\${kLabel}</span><span>\${eventLabel(ev)}</span></div>\`;
    }).join('') || '<div style="color:var(--dim);padding:6px">暂无事件</div>';
  }

  function loadReplay(idx) {
    activeReplayIdx = idx;
    frameIdx = 0;
    const rep = replays[idx];
    scrubber.max = String(Math.max(0, rep.frames.length - 1));
    scrubber.value = '0';
    marksEl.innerHTML = rep.events
      .filter(e => e.k === 'rcl' || e.k === 'ext')
      .map(e => {
        const left = (e.t / rep.maxTicks) * 100;
        const col = e.k === 'rcl' ? '#34d399' : '#fbbf24';
        return \`<span class="s-mark" title="tick \${e.t}: \${eventLabel(e)}" style="left:\${left}%;background:\${col}"></span>\`;
      }).join('');
    document.querySelectorAll('#replayTabs .tab').forEach((b, i) => b.classList.toggle('active', i === idx));
    renderFrame();
  }

  replayTabsEl.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-ridx]');
    if (!btn) return;
    loadReplay(Number(btn.dataset.ridx));
  });
  document.getElementById('btnPlay').addEventListener('click', () => {
    playing = !playing;
    document.getElementById('btnPlay').textContent = playing ? '⏸ 暂停' : '▶ 播放';
    if (playing && frameIdx >= replays[activeReplayIdx].frames.length - 1) frameIdx = 0;
    lastAnim = performance.now();
  });
  document.getElementById('btnPrev').addEventListener('click', () => {
    playing = false; document.getElementById('btnPlay').textContent = '▶ 播放';
    frameIdx = Math.max(0, frameIdx - 1); renderFrame();
  });
  document.getElementById('btnNext').addEventListener('click', () => {
    playing = false; document.getElementById('btnPlay').textContent = '▶ 播放';
    frameIdx = Math.min(replays[activeReplayIdx].frames.length - 1, frameIdx + 1); renderFrame();
  });
  document.getElementById('btnReset').addEventListener('click', () => {
    playing = false; document.getElementById('btnPlay').textContent = '▶ 播放';
    frameIdx = 0; renderFrame();
  });
  scrubber.addEventListener('input', () => {
    frameIdx = Number(scrubber.value);
    renderFrame();
  });
  document.querySelectorAll('.btn.speed').forEach(b => {
    b.addEventListener('click', () => {
      speed = Number(b.dataset.speed);
      document.querySelectorAll('.btn.speed').forEach(x => x.classList.toggle('active', x === b));
    });
  });

  function tickAnim(now) {
    if (playing) {
      const dt = now - lastAnim;
      lastAnim = now;
      accMs += dt * speed;
      const stepMs = 110; // ~9 frames/sec at 1x
      if (accMs >= stepMs) {
        const steps = Math.floor(accMs / stepMs);
        accMs -= steps * stepMs;
        frameIdx += steps;
        const maxF = replays[activeReplayIdx].frames.length - 1;
        if (frameIdx >= maxF) {
          frameIdx = maxF;
          playing = false;
          document.getElementById('btnPlay').textContent = '▶ 播放';
        }
        renderFrame();
      }
    } else {
      lastAnim = now;
    }
    requestAnimationFrame(tickAnim);
  }
  loadReplay(activeReplayIdx);
  requestAnimationFrame(tickAnim);

  // ===================== SECTION 3: Strategy Timeline & Role Charts =====================
  let stratIdx = 2; // Final best train 1
  let evtFilter = 'all';

  const stratTabsEl = document.getElementById('stratTabs');
  stratTabsEl.innerHTML = replays.map((r, i) => \`
    <button class="tab \${i === stratIdx ? 'active' : ''}" data-sidx="\${i}">\${r.title}</button>
  \`).join('');

  function renderRoleChart(rep) {
    const svg = document.getElementById('roleSvg');
    svg.innerHTML = '';
    const W = 600, H = 220, pad = {l: 38, r: 16, t: 16, b: 30};
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const maxC = Math.max(4, ...rep.frames.flatMap(f => f.rc)) + 1;
    const xOf = (t) => pad.l + (t / rep.maxTicks) * pw;
    const yOf = (v) => pad.t + ph - (v / maxC) * ph;

    const ySteps = Math.min(6, maxC);
    for (let i = 0; i <= ySteps; i++) {
      const v = Math.round((maxC * i) / ySteps);
      const y = yOf(v);
      svg.appendChild(svgEl('line', {x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1c2a44', 'stroke-width': 1}));
      svg.appendChild(svgEl('text', {x: pad.l - 6, y: y + 4, fill: '#7f95b9', 'font-size': 10, 'text-anchor': 'end', 'font-family': 'var(--mono)'}, String(v)));
    }
    const tickStep = Math.max(500, Math.round(rep.maxTicks / 6 / 500) * 500);
    for (let t = 0; t <= rep.maxTicks; t += tickStep) {
      svg.appendChild(svgEl('text', {x: xOf(t), y: H - 10, fill: '#7f95b9', 'font-size': 10, 'text-anchor': 'middle', 'font-family': 'var(--mono)'}, String(t)));
    }

    // RCL milestone lines
    for (const ev of rep.events.filter(e => e.k === 'rcl')) {
      const x = xOf(ev.t);
      svg.appendChild(svgEl('line', {x1: x, y1: pad.t, x2: x, y2: pad.t + ph, stroke: '#94a3b8', 'stroke-dasharray': '4 3', 'stroke-width': 1}));
      svg.appendChild(svgEl('text', {x: x + 3, y: pad.t + 10, fill: '#cbd5e1', 'font-size': 9.5, 'font-family': 'var(--mono)'}, \`RCL\${ev.l}@\${ev.t}\`));
    }

    for (let r = 0; r < 4; r++) {
      const pts = rep.frames.map(f => \`\${xOf(f.t)},\${yOf(f.rc[r] || 0)}\`).join(' ');
      svg.appendChild(svgEl('polyline', {points: pts, fill: 'none', stroke: ROLE_COLORS[r], 'stroke-width': 2}));
    }
  }

  function renderProgCompareChart() {
    const svg = document.getElementById('progCompareSvg');
    svg.innerHTML = '';
    const W = 600, H = 220, pad = {l: 52, r: 16, t: 16, b: 30};
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const maxP = Math.max(1000, ...replays.flatMap(r => r.frames.map(f => f.cp))) * 1.1;
    const maxT = replays[0].maxTicks;
    const xOf = (t) => pad.l + (t / maxT) * pw;
    const yOf = (v) => pad.t + ph - (v / maxP) * ph;

    for (let i = 0; i <= 4; i++) {
      const v = (maxP * i) / 4;
      const y = yOf(v);
      svg.appendChild(svgEl('line', {x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#1c2a44', 'stroke-width': 1}));
      svg.appendChild(svgEl('text', {x: pad.l - 6, y: y + 4, fill: '#7f95b9', 'font-size': 10, 'text-anchor': 'end', 'font-family': 'var(--mono)'}, fmt(v)));
    }
    const tickStep = Math.max(500, Math.round(maxT / 6 / 500) * 500);
    for (let t = 0; t <= maxT; t += tickStep) {
      svg.appendChild(svgEl('text', {x: xOf(t), y: H - 10, fill: '#7f95b9', 'font-size': 10, 'text-anchor': 'middle', 'font-family': 'var(--mono)'}, String(t)));
    }

    replays.forEach((rep, i) => {
      const pts = rep.frames.map(f => \`\${xOf(f.t)},\${yOf(f.cp)}\`).join(' ');
      svg.appendChild(svgEl('polyline', {
        points: pts,
        fill: 'none',
        stroke: REPLAY_COLORS[i],
        'stroke-width': i === stratIdx ? 2.8 : 1.7,
        opacity: i === stratIdx ? 1 : 0.72,
      }));
    });

    document.getElementById('progCompareLegend').innerHTML = replays.map((r, i) => \`
      <span class="leg-item"><span class="swatch" style="background:\${REPLAY_COLORS[i]}"></span>\${r.title.replace(/（.*?）/, '')}</span>
    \`).join('');
  }

  function renderStrategy() {
    const rep = replays[stratIdx];
    renderRoleChart(rep);
    renderProgCompareChart();

    // Action bars (supports v1 8 actions and v2 15 actions)
    const nActs = actionShort.length;
    const counts = (rep.summary && rep.summary.spawnsByAction) ? rep.summary.spawnsByAction : new Array(nActs).fill(0);
    const activeIndices = [];
    for (let a = 1; a < nActs; a++) activeIndices.push(a);
    const maxAct = Math.max(1, ...activeIndices.map(a => counts[a] || 0));
    const barColors = [
      '#64748b', '#f59e0b', '#22d3ee', '#34d399', '#c084fc', '#ea580c', '#10b981', '#fbbf24',
      '#eab308', '#94a3b8', '#f97316', '#06b6d4', '#fb7185', '#38bdf8', '#a855f7',
    ];
    document.getElementById('actionDistTitle').textContent = \`实际执行动作分布 · \${rep.title}\`;
    document.getElementById('actionBars').innerHTML = activeIndices.map(a => \`
      <div class="bar-row">
        <span style="color:var(--muted)">\${a}. \${actionShort[a]}</span>
        <div class="bar-track"><div class="bar-fill" style="width:\${(((counts[a] || 0)/maxAct)*100).toFixed(1)}%;background:\${barColors[a] || '#38bdf8'}"></div></div>
        <span style="font-family:var(--mono);text-align:right;font-weight:600">\${counts[a] || 0} 次</span>
      </div>
    \`).join('');

    // Timeline table
    const filtered = rep.events.filter(e => evtFilter === 'all' ? true : e.k === evtFilter);
    const thead = '<thead><tr><th class="num">tick</th><th>类型</th><th>动作详情</th><th class="num">当时 RCL</th><th class="num">能量 / 上限</th></tr></thead>';
    const tbody = filtered.map(ev => {
      const kMap = {rcl: 'RCL 突破', ext: '放置扩展', cont: '矿点容器', ucont: '升级容器', storage: '放置仓库', road: '铺设道路', remote: '激活外矿', spawn: '孵化 creep'};
      const kLabel = kMap[ev.k] || ev.k;
      const kCls = ev.k === 'rcl' ? 'ai' : (ev.k === 'spawn' ? '' : 'base');
      return \`<tr>
        <td class="num" style="color:var(--sky);font-weight:600">\${ev.t}</td>
        <td><span class="tag \${kCls}" style="\${kCls ? '' : 'color:#bae6fd;border-color:rgba(56,189,248,0.4);background:rgba(56,189,248,0.1)'}">\${kLabel}</span></td>
        <td>\${eventLabel(ev)}</td>
        <td class="num">RCL \${ev.l}</td>
        <td class="num">\${ev.e} / \${ev.c}</td>
      </tr>\`;
    }).join('') || '<tr><td colspan="5" style="text-align:center;color:var(--dim);padding:14px">该筛选条件下无事件</td></tr>';
    document.getElementById('stratEvtTable').innerHTML = thead + '<tbody>' + tbody + '</tbody>';
  }

  stratTabsEl.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-sidx]');
    if (!btn) return;
    stratIdx = Number(btn.dataset.sidx);
    document.querySelectorAll('#stratTabs .tab').forEach((b, i) => b.classList.toggle('active', i === stratIdx));
    renderStrategy();
  });
  document.getElementById('evtFilterTabs').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-filter]');
    if (!btn) return;
    evtFilter = btn.dataset.filter;
    document.querySelectorAll('#evtFilterTabs .tab').forEach(b => b.classList.toggle('active', b === btn));
    renderStrategy();
  });
  renderStrategy();

  // ===================== SECTION 4: Methodology Cards =====================
  const nWeights = evoWeightCount(topo);
  function evoWeightCount(t) { return t.inSize * t.hiddenSize + t.hiddenSize + t.hiddenSize * t.outSize + t.outSize; }
  document.getElementById('notesGrid').innerHTML = \`
    <div class="note-card">
      <h4>冠军解码策略原语（非人工喂招）</h4>
      <ul>
        \${(DATA.policyLines || []).map(s => '<li>' + s + '</li>').join('')}
      </ul>
    </div>
    <div class="note-card">
      <h4>地图种子与验证边界</h4>
      <ul>
        <li>世界规格：<code>\${worldLabel}</code>（自动过滤公路房，避免误开空房）</li>
        \${meta.seeds.train.map(s => '<li>训练图：<code>Seed ' + s.seed + '</code>（' + s.desc + '）</li>').join('')}
        <li>纵向盲测图：<code>Seed \${meta.seeds.blind.seed}</code>（训练零触碰）</li>
        \${meta.seeds.extraBlind ? '<li>第二盲测图：<code>Seed ' + meta.seeds.extraBlind.seed + '</code>（训练全程零触碰，仅终考一次）</li>' : ''}
      </ul>
    </div>
    <div class="note-card">
      <h4>神经网络与纯结果打分</h4>
      <ul>
        <li>\${topo.inSize} 维归一化输入 → \${topo.hiddenSize} 隐藏节点 (<code>tanh</code>) → \${topo.outSize} 通道 logits；基建/扩张与母巢孵化双物理合法通道按温度 τ 采样</li>
        <li>权重总数 \${fmt(nWeights)} 个\${meta.warmStartFrom ? '，由 <code>' + meta.warmStartFrom + '</code> 无损零初始化扩维热启动' : '（纯随机白板起步）'}</li>
        <li>纯客观 Speedrun 计分（Stage 1/2 同源）：累计控制器总进度 + RCL 2(×0.05) / 3(×12) / 4(×35) / 5(×100) 竞速加分；对照行统一折算为该公式</li>
        <li>底层 4 主房兵种 + 3 外矿兵种纯执行体力活，零硬编码兵种人数上限</li>
      </ul>
    </div>
    <div class="note-card">
      <h4>进化机制与两段式淘汰</h4>
      <ul>
        <li>\${meta.config.generations} 代 × \${meta.config.population} 个体，总对局 \${meta.totalRuns} 局，总报错 \${meta.totalErrors}</li>
        <li>\${meta.stage1Ticks ? '两段式关卡淘汰：全员跑 ' + fmt(meta.stage1Ticks) + 't → Top ' + meta.stage1Keep + ' 跑满 ' + fmt(meta.maxTicks) + 't' : '全员直跑 ' + fmt(meta.maxTicks) + 't'}</li>
        <li>Elite Top \${meta.config.elites} 保留 + 锦标赛选择 + 隐藏神经元整块交叉 / 尾部实数混合交叉 + 尾部强化高斯变异 + \${meta.config.immigrants} 名随机新血</li>
      </ul>
    </div>
  \`;
})();
</script>
</body>
</html>`;
}

function main() {
  const args = process.argv.slice(2);
  const opt = {};
  for (let i = 0; i < args.length; i += 2) opt[args[i].replace(/^--/, '')] = args[i + 1];
  const evo = loadJson(opt.input || 'data/v3-step3-evolution.json');
  const baseline = loadOptionalJson('data/baseline.json');
  const replayIndex = loadJson('replays/index.json');
  const rawReplays = replayIndex.replays.map(r => loadJson(r.file || `replays/${r.id}.json`));
  // 仅在 HTML 内嵌时按 2 帧抽样（保留首末帧与全部事件），磁盘原始 50t 回放不变，保证单文件 <1.5MB
  const replays = rawReplays.map(rep => {
    const src = rep.frames || [];
    const frames = src.filter((_, i) => i % 2 === 0 || i === src.length - 1);
    return {...rep, sampleEvery: (rep.sampleEvery || 50) * 2, embeddedSampleEvery: (rep.sampleEvery || 50) * 2, diskSampleEvery: rep.sampleEvery || 50, frames};
  });

  // Strip weight vectors from embedded HTML payload to keep file compact
  const compactHistory = evo.history.map(({bestWeights, bestRuns, ...rest}) => rest);
  const compactGen1 = {
    gen: evo.gen1Typical.gen,
    rank: evo.gen1Typical.rank,
    stage: evo.gen1Typical.stage ?? null,
    ticksEvaluated: evo.gen1Typical.ticksEvaluated ?? evo.meta?.maxTicks ?? null,
    backfilledToMaxTicks: Boolean(evo.gen1Typical.backfilledToMaxTicks),
    meanScore: evo.gen1Typical.meanScore,
    meanCumProgress: evo.gen1Typical.meanCumProgress,
    runs: evo.gen1Typical.runs,
  };
  const compactBest = {
    gen: evo.best.gen,
    meanScore: evo.best.meanScore,
    meanCumProgress: evo.best.meanCumProgress,
    maxRcl: evo.best.maxRcl,
    meanRcl2Tick: evo.best.meanRcl2Tick,
    meanRcl3Tick: evo.best.meanRcl3Tick,
    meanRcl4Tick: evo.best.meanRcl4Tick ?? null,
    meanRcl5Tick: evo.best.meanRcl5Tick ?? null,
    trainRuns: evo.best.trainRuns,
    blindRun: evo.best.blindRun,
    blindExtraRun: evo.best.blindExtraRun || null,
    blindRun15k: evo.best.blindRun15k || null,
    policyInfo: evo.best.policyInfo || (evo.best.blindRun && evo.best.blindRun.policyInfo) || null,
  };

  const decoded = decodeGenome(evo.best.weights, evo.meta.topology || NET);
  const fmtBody = b => b ? `${b.filter(p => p === 'work').length}W-${b.filter(p => p === 'carry').length}C-${b.filter(p => p === 'move').length}M` : '不孵化';
  const policyLines = [
    `harvester @300/550/800/1300/1800：` + [300, 550, 800, 1300, 1800].map(b => fmtBody(buildBodyFromRecipe('harvester', b, decoded.recipes.harvester))).join(' / '),
    `upgrader @300/550/800/1300/1800：` + [300, 550, 800, 1300, 1800].map(b => fmtBody(buildBodyFromRecipe('upgrader', b, decoded.recipes.upgrader))).join(' / '),
    `hauler @300/550/800/1300/1800：` + [300, 550, 800, 1300, 1800].map(b => fmtBody(buildBodyFromRecipe('hauler', b, decoded.recipes.hauler))).join(' / '),
    `预算比例：主房 ${decoded.spawnBudgetRatio.toFixed(3)}、外矿 ${decoded.remoteBudgetRatio.toFixed(3)}；扩展上限 maxExtCap=${decoded.maxExtCap}（比例 ${decoded.maxExtRatio.toFixed(3)}）`,
    `采样与孵化基因：温度 τ=${decoded.actionTemp.toFixed(3)}，蓄力耐心=${decoded.spawnPatience}t，母巢保能水位 spawnReserveRatio=${decoded.spawnReserveRatio.toFixed(3)}`,
    `续命与回收基因：renewTriggerTTL=${decoded.renewTriggerTTL}t${decoded.renewTriggerTTL < 80 ? '（关闭）' : ''}，recycleEnabled=${decoded.recycleEnabled}`,
    `落点引力：wSpawn=${decoded.placement.wSpawn.toFixed(2)}, wSource=${decoded.placement.wSource.toFixed(2)}, wCtrl=${decoded.placement.wCtrl.toFixed(2)}, wExit=${decoded.placement.wExit.toFixed(2)}, wParity=${decoded.placement.wParity.toFixed(2)}`,
    `开关：主房矿容器=${decoded.homeContainerEnabled}，外矿容器=${decoded.remoteContainerEnabled}，主干路=${decoded.trunkRoadEnabled}，直投升级偏好=${decoded.upgradeDeliveryBias.toFixed(2)}`,
  ];
  const benchmarks = loadOptionalJson(opt.benchmarks || 'data/v3-step3-benchmarks.json');
  const payload = {
    benchmarks,
    policyLines,
    meta: evo.meta,
    history: compactHistory,
    gen1Typical: compactGen1,
    best: compactBest,
    baseline,
    replays,
    actionLabels: ACTION_LABELS,
    actionShort: ACTION_SHORT,
  };

  const html = buildHtml(payload);
  const outPath = resolve(PROJECT_ROOT, 'report.html');
  writeFileSync(outPath, html, 'utf8');
  const bytes = Buffer.byteLength(html, 'utf8');
  console.log(`已生成单文件成果画布: ${outPath}`);
  console.log(`文件大小: ${(bytes / 1024).toFixed(1)} KB (${(bytes / (1024 * 1024)).toFixed(3)} MB) | 预算上限 1.500 MB`);
}

main();
