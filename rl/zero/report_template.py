"""零外部依赖、单文件自包含中文 HTML 交互战报与 50×50 回放面板模板。"""

from __future__ import annotations

import json
from typing import Any


def render_report_html(report_data: dict[str, Any]) -> str:
    """将评测数据与回放关键帧内嵌为 `< 2 MB` 自包含中文 HTML 文档。"""
    payload_json = json.dumps(report_data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>screeps-zero M1 行为克隆盲测战报与回放</title>
<style>
  :root {{
    --bg: #0f1419; --card: #161d24; --line: #27323e;
    --text: #e6edf3; --muted: #8b9bb0; --ok: #3fb950;
    --warn: #d29922; --bad: #f85149; --accent: #58a6ff;
    --swamp: #2e3b1f; --wall: #090c10; --plain: #212a33;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5; padding: 20px;
  }}
  .wrap {{ max-width: 1260px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  h2 {{ font-size: 16px; margin: 24px 0 10px; color: #c9d6e4; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
  .kpi {{
    background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px;
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin: 4px 0; }}
  .kpi .note {{ font-size: 12px; color: var(--muted); }}
  .card {{
    background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px; margin-top: 12px;
  }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
  .btn {{
    background: #1f2933; color: var(--text); border: 1px solid var(--line); border-radius: 6px;
    padding: 6px 12px; font-size: 13px; cursor: pointer;
  }}
  .btn.active, .btn:hover {{ background: #26384d; border-color: var(--accent); }}
  .replay-grid {{ display: grid; grid-template-columns: 520px 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 920px) {{ .replay-grid {{ grid-template-columns: 1fr; }} }}
  canvas {{ width: 100%; max-width: 500px; aspect-ratio: 1 / 1; border: 1px solid var(--line); border-radius: 6px; display: block; background: var(--wall); }}
  .controls {{ display: flex; align-items: center; gap: 8px; margin-top: 10px; flex-wrap: wrap; }}
  .controls input[type=range] {{ flex: 1; min-width: 160px; }}
  .stats-kv {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 13px; }}
  .kv {{ background: #11171d; border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; }}
  .kv span {{ color: var(--muted); font-size: 12px; display: block; }}
  .legend {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px 12px; font-size: 12px; margin-top: 12px; color: var(--muted); }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:last-child, td:last-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: #12181f; position: sticky; top: 0; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .ok {{ background: rgba(63,185,80,.16); color: var(--ok); }}
  .warn {{ background: rgba(210,153,34,.18); color: var(--warn); }}
  .bad {{ background: rgba(248,81,73,.16); color: var(--bad); }}
  .muted {{ color: var(--muted); }}
  .prog-bar {{ height: 8px; background: #0d1217; border-radius: 4px; overflow: hidden; margin-top: 6px; }}
  .prog-fill {{ height: 100%; background: linear-gradient(90deg, #3fb950, #58a6ff); width: 0%; }}
  #hoverInfo {{ margin-top: 8px; font-size: 12px; color: var(--muted); min-height: 18px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>screeps-zero M1 离线行为克隆 · 盲测战报与回放</h1>
  <div class="sub" id="metaLine"></div>
  <div class="kpis" id="kpiGrid"></div>

  <h2>50×50 房间裸控回放（代表性盲测局）</h2>
  <div class="card">
    <div class="tabs" id="replayTabs"></div>
    <div class="replay-grid">
      <div>
        <canvas id="roomCanvas" width="500" height="500"></canvas>
        <div class="controls">
          <button class="btn" id="playBtn">播放</button>
          <button class="btn" id="prevBtn">上一帧</button>
          <button class="btn" id="nextBtn">下一帧</button>
          <select class="btn" id="speedSel">
            <option value="220">1x</option>
            <option value="110" selected>2x</option>
            <option value="45">5x</option>
            <option value="16">10x</option>
          </select>
          <input type="range" id="scrubber" min="0" max="0" value="0" />
        </div>
        <div id="hoverInfo">鼠标悬停画布可查看格子坐标与建筑/单位详情</div>
      </div>
      <div>
        <div class="stats-kv" id="frameStats"></div>
        <div class="kv" style="margin-top:8px;">
          <span>当前控制器等级升级进度</span>
          <div id="ctrlText" style="font-size:13px;font-weight:600;"></div>
          <div class="prog-bar"><div class="prog-fill" id="ctrlBar"></div></div>
        </div>
        <div class="kv" style="margin-top:8px;">
          <span>当前帧建筑统计（官方中文术语）</span>
          <div id="structText" style="font-size:12.5px;color:#c9d6e4;margin-top:2px;"></div>
        </div>
        <div class="legend">
          <div><i class="dot" style="background:#212a33;border:1px solid #3c4b59"></i>平地</div>
          <div><i class="dot" style="background:#2e3b1f"></i>沼泽</div>
          <div><i class="dot" style="background:#090c10;border:1px solid #30363d"></i>天然墙壁</div>
          <div><i class="dot" style="background:#ffe066;border-radius:50%"></i>能量源</div>
          <div><i class="dot" style="background:#b392f0;border-radius:50%"></i>控制器</div>
          <div><i class="dot" style="background:#58a6ff;border-radius:50%"></i>母巢（spawn）</div>
          <div><i class="dot" style="background:#f2cc60;border-radius:50%"></i>扩展（extension）</div>
          <div><i class="dot" style="background:#6e7681"></i>道路（road）</div>
          <div><i class="dot" style="background:#d29922"></i>容器（container）</div>
          <div><i class="dot" style="background:#3fb950"></i>城墙（rampart）</div>
          <div><i class="dot" style="background:#a371f7"></i>建筑墙壁（constructedWall）</div>
          <div><i class="dot" style="background:#ff7b72"></i>塔（tower）</div>
          <div><i class="dot" style="background:#39d353;border-radius:50%"></i>己方 creep（黄圈=载能）</div>
          <div><i class="dot" style="background:transparent;border:1px dashed #ffa657"></i>工地（constructionSite）</div>
        </div>
        <div class="sub" style="margin-top:10px;margin-bottom:0">
          注：模型全程零 Memory、零 role 标签、零 PathFinder 提示；每 tick 裸控 8 方向移动、动作指针与母巢自回归身体拼装。
        </div>
      </div>
    </div>
  </div>

  <h2>盲测终考集逐图对比（seed 1001..1016，全程冻结）</h2>
  <div class="card table-wrap"><table id="testTable"></table></div>

  <h2>验证集逐图对比（seed 501..508，用于选优与温度标定）</h2>
  <div class="card table-wrap"><table id="valTable"></table></div>
</div>

<script id="reportData" type="application/json">{payload_json}</script>
<script>
(() => {{
  const DATA = JSON.parse(document.getElementById("reportData").textContent);
  const STRUCT_ZH = {{
    spawn:"母巢", extension:"扩展", road:"道路", container:"容器",
    rampart:"城墙", constructedWall:"建筑墙壁", tower:"塔", storage:"仓库", link:"Link"
  }};
  const fmt = (v) => (v === null || v === undefined) ? "—" : (typeof v === "number" ? v.toLocaleString("zh-CN") : String(v));
  const pct = (v) => (v === null || v === undefined) ? "—" : (v * 100).toFixed(1) + "%";

  const m = DATA.meta || {{}};
  document.getElementById("metaLine").textContent =
    `模型参数量：${{fmt(m.nParams)}}（导出 fp16：${{m.ckptSizeMB ?? "—"}} MB） · 最优轮次：第 ${{m.bestEpoch ?? "—"}} 轮 · 采样温度：${{JSON.stringify(m.temperatures ?? [0,0,0])}} · 判据：RCL 3 冲线 + 300 tick 不断粮稳态 · 上限 10,000 tick`;

  const ts = DATA.summary.test;
  const vs = DATA.summary.val;
  const aligned = DATA.summary.testOnTeacherPassed;
  const kpis = [
    ["验证集有效通关率", `${{vs.student.steadyPassed}} / ${{vs.student.count}} (${{pct(vs.student.passRate)}})`, `老师：${{vs.teacher.steadyPassed}} / ${{vs.teacher.count}} · 学生中位：${{fmt(vs.student.tRcl3Median)}} tick`],
    ["盲测全集 16 图通关", `${{ts.student.steadyPassed}} / ${{ts.student.count}} (${{pct(ts.student.passRate)}})`, `老师基线：${{ts.teacher.steadyPassed}} / ${{ts.teacher.count}} (${{pct(ts.teacher.passRate)}})`],
    ["老师通关 10 图同台对齐", `${{aligned.studentPassed}} / ${{aligned.count}} (${{pct(aligned.studentPassRate)}})`, `双通配对中位比：${{aligned.pairedMedianRatio ? aligned.pairedMedianRatio.toFixed(3) + "×" : "—"}}`],
    ["盲测全集平均累计能量", fmt(Math.round(ts.student.meanEndCumEnergy)), `老师全集平均：${{fmt(Math.round(ts.teacher.meanEndCumEnergy || 0))}}（RCL3 需 45,200）`],
    ["平均首次孵化能量", fmt(m.meanFirstSpawnEnergy), `用于核验无早产微型残废 creep（满分≥300）`],
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(([l, v, n]) =>
    `<div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div><div class="note">${{n}}</div></div>`
  ).join("");

  function renderTable(id, rows) {{
    const head = `<thead><tr>
      <th>种子</th><th>房间</th><th>矿数</th>
      <th>老师 RCL3</th><th>老师终局能量</th>
      <th>学生 RCL3</th><th>学生终局能量</th>
      <th>耗时比</th><th>孵化/均能</th><th>工地/拆撤/塔</th><th>结论</th>
    </tr></thead>`;
    const body = rows.map(r => {{
      const t = r.teacher, s = r.student;
      const ratio = (t.tRcl3 && s.tRcl3) ? (s.tRcl3 / t.tRcl3).toFixed(3) + "×" : "—";
      let badge = `<span class="badge bad">未通关</span>`;
      if (s.steadyPassed && t.steadyPassed) {{
        badge = s.tRcl3 <= t.tRcl3 ? `<span class="badge ok">反超老师</span>` : `<span class="badge ok">通关</span>`;
      }} else if (s.steadyPassed && !t.steadyPassed) {{
        badge = `<span class="badge ok">破局反杀</span>`;
      }} else if (s.maxRcl >= 3) {{
        badge = `<span class="badge warn">伪冲线</span>`;
      }}
      const ac = s.actionCounts || {{}};
      return `<tr>
        <td>#${{r.seed}}</td><td>${{s.room || t.room}}</td><td>${{r.sources}}</td>
        <td>${{t.steadyPassed ? fmt(t.tRcl3) : (t.tRcl3 ? fmt(t.tRcl3) + "*" : "未通(L" + t.maxRcl + ")")}}</td>
        <td>${{fmt(t.endCumulativeEnergy)}}</td>
        <td>${{s.steadyPassed ? fmt(s.tRcl3) : (s.tRcl3 ? fmt(s.tRcl3) + "*" : "未通(L" + s.maxRcl + ")")}}</td>
        <td>${{fmt(s.endCumulativeEnergy)}}</td>
        <td>${{ratio}}</td>
        <td>${{fmt(ac.spawnCreate)}} / ${{s.meanSpawnEnergy ?? "—"}}</td>
        <td>${{fmt(ac.buildSite)}} / ${{fmt(ac.remove)}} / ${{fmt(ac.towerAct)}}</td>
        <td>${{badge}}</td>
      </tr>`;
    }}).join("");
    document.getElementById(id).innerHTML = head + `<tbody>${{body}}</tbody>`;
  }}
  renderTable("testTable", DATA.rows.test);
  renderTable("valTable", DATA.rows.val);

  // --- 50×50 Canvas 回放 ---
  const replays = DATA.replays || [];
  if (!replays.length) return;
  const tabsEl = document.getElementById("replayTabs");
  const canvas = document.getElementById("roomCanvas");
  const ctx = canvas.getContext("2d");
  const scrub = document.getElementById("scrubber");
  const playBtn = document.getElementById("playBtn");
  const speedSel = document.getElementById("speedSel");
  const hoverEl = document.getElementById("hoverInfo");
  let activeIdx = 0, frameIdx = 0, timer = null;
  const CELL = 10;

  tabsEl.innerHTML = replays.map((rp, i) =>
    `<button class="btn ${{i===0?"active":""}}" data-i="${{i}}">${{rp.label}}（#${{rp.seed}} ${{rp.room}}）</button>`
  ).join("");
  tabsEl.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {{
    stopPlay();
    activeIdx = Number(b.dataset.i);
    frameIdx = 0;
    tabsEl.querySelectorAll("button").forEach(x => x.classList.toggle("active", x === b));
    syncScrubber(); draw();
  }}));

  function stopPlay() {{ if (timer) {{ clearInterval(timer); timer = null; playBtn.textContent = "播放"; }} }}
  function startPlay() {{
    stopPlay();
    playBtn.textContent = "暂停";
    timer = setInterval(() => {{
      const frames = replays[activeIdx].frames;
      if (frameIdx >= frames.length - 1) {{ stopPlay(); return; }}
      frameIdx++; scrub.value = String(frameIdx); draw();
    }}, Number(speedSel.value));
  }}
  playBtn.addEventListener("click", () => timer ? stopPlay() : startPlay());
  speedSel.addEventListener("change", () => {{ if (timer) startPlay(); }});
  document.getElementById("prevBtn").addEventListener("click", () => {{ stopPlay(); frameIdx = Math.max(0, frameIdx - 1); scrub.value = String(frameIdx); draw(); }});
  document.getElementById("nextBtn").addEventListener("click", () => {{ stopPlay(); frameIdx = Math.min(replays[activeIdx].frames.length - 1, frameIdx + 1); scrub.value = String(frameIdx); draw(); }});
  scrub.addEventListener("input", () => {{ frameIdx = Number(scrub.value); draw(); }});

  function syncScrubber() {{
    const len = replays[activeIdx].frames.length;
    scrub.max = String(Math.max(0, len - 1));
    scrub.value = String(frameIdx);
  }}

  function draw() {{
    const rp = replays[activeIdx];
    const fr = rp.frames[frameIdx];
    const ter = rp.terrain;
    ctx.clearRect(0, 0, 500, 500);
    for (let y = 0; y < 50; y++) {{
      for (let x = 0; x < 50; x++) {{
        const c = ter.charCodeAt(y * 50 + x) - 48;
        ctx.fillStyle = (c & 1) ? "#090c10" : ((c & 2) ? "#2e3b1f" : "#212a33");
        ctx.fillRect(x * CELL, y * CELL, CELL, CELL);
      }}
    }}
    // 能量源
    for (const [x, y, e] of fr.sr) {{
      ctx.fillStyle = e > 0 ? "#ffe066" : "#6e6230";
      ctx.beginPath(); ctx.arc(x*CELL+5, y*CELL+5, 4, 0, Math.PI*2); ctx.fill();
    }}
    // 控制器
    const [cx, cy] = rp.controllerXY;
    ctx.fillStyle = "#b392f0";
    ctx.beginPath(); ctx.arc(cx*CELL+5, cy*CELL+5, 4.5, 0, Math.PI*2); ctx.fill();
    // 掉落能量
    for (const [x, y, amt] of fr.rs) {{
      ctx.fillStyle = "#ffdf5d";
      const r = Math.min(3.5, 1.5 + Math.log10(amt + 1) * 0.6);
      ctx.beginPath(); ctx.arc(x*CELL+5, y*CELL+5, r, 0, Math.PI*2); ctx.fill();
    }}
    // 建筑（先路/容器/城墙，再高阶建筑）
    const counts = {{}};
    const drawStruct = ([st, x, y]) => {{
      counts[st] = (counts[st] || 0) + 1;
      const px = x*CELL, py = y*CELL;
      if (st === "road") {{ ctx.fillStyle = "#6e7681"; ctx.fillRect(px+2, py+2, 6, 6); }}
      else if (st === "container") {{ ctx.fillStyle = "#d29922"; ctx.fillRect(px+1, py+2, 8, 6); }}
      else if (st === "rampart") {{ ctx.strokeStyle = "#3fb950"; ctx.lineWidth = 1.5; ctx.strokeRect(px+0.5, py+0.5, 9, 9); }}
      else if (st === "constructedWall") {{ ctx.fillStyle = "#a371f7"; ctx.fillRect(px+1, py+1, 8, 8); }}
      else if (st === "spawn") {{ ctx.fillStyle = "#58a6ff"; ctx.beginPath(); ctx.arc(px+5, py+5, 4.5, 0, Math.PI*2); ctx.fill(); ctx.strokeStyle="#fff"; ctx.lineWidth=1; ctx.stroke(); }}
      else if (st === "extension") {{ ctx.fillStyle = "#f2cc60"; ctx.beginPath(); ctx.arc(px+5, py+5, 3, 0, Math.PI*2); ctx.fill(); }}
      else if (st === "tower") {{ ctx.fillStyle = "#ff7b72"; ctx.fillRect(px+1, py+1, 8, 8); }}
      else {{ ctx.fillStyle = "#79c0ff"; ctx.fillRect(px+2, py+2, 6, 6); }}
    }};
    const bgOrder = new Set(["road", "container", "rampart"]);
    fr.st.filter(s => bgOrder.has(s[0])).forEach(drawStruct);
    fr.st.filter(s => !bgOrder.has(s[0])).forEach(drawStruct);
    // 工地
    ctx.strokeStyle = "#ffa657"; ctx.lineWidth = 1; ctx.setLineDash([2, 2]);
    for (const [, x, y] of fr.cs) ctx.strokeRect(x*CELL+1, y*CELL+1, 8, 8);
    ctx.setLineDash([]);
    // creep
    let myC = 0;
    for (const [, x, y, en, cap, , , mine] of fr.cr) {{
      if (mine) myC++;
      ctx.fillStyle = mine ? "#39d353" : "#f85149";
      ctx.beginPath(); ctx.arc(x*CELL+5, y*CELL+5, 3.2, 0, Math.PI*2); ctx.fill();
      if (cap > 0 && en > 0) {{
        ctx.strokeStyle = "#ffe066"; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.arc(x*CELL+5, y*CELL+5, 4.2, -Math.PI/2, -Math.PI/2 + Math.PI*2*(en/cap)); ctx.stroke();
      }}
    }}
    document.getElementById("frameStats").innerHTML = [
      ["当前 tick", `${{fmt(fr.t)}} / ${{rp.frames[rp.frames.length-1].t}}`],
      ["控制器等级", `RCL ${{fr.lvl}}`],
      ["可用 / 上限能量", `${{fmt(fr.ea)}} / ${{fmt(fr.ec)}}`],
      ["存活己方 creep", `${{myC}}（工地 ${{fr.cs.length}}）`],
    ].map(([k, v]) => `<div class="kv"><span>${{k}}</span><strong>${{v}}</strong></div>`).join("");
    const pctVal = fr.ptot > 0 ? Math.min(100, fr.prog / fr.ptot * 100) : 0;
    document.getElementById("ctrlText").textContent = `RCL ${{fr.lvl}}：${{fmt(fr.prog)}} / ${{fmt(fr.ptot)}}（${{pctVal.toFixed(1)}}%）`;
    document.getElementById("ctrlBar").style.width = pctVal.toFixed(1) + "%";
    document.getElementById("structText").textContent =
      Object.entries(counts).map(([k, v]) => `${{STRUCT_ZH[k] || k}} ×${{v}}`).join(" · ") || "暂无建筑";
  }}

  canvas.addEventListener("mousemove", (ev) => {{
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(49, Math.floor((ev.clientX - rect.left) / rect.width * 50)));
    const y = Math.max(0, Math.min(49, Math.floor((ev.clientY - rect.top) / rect.height * 50)));
    const rp = replays[activeIdx], fr = rp.frames[frameIdx];
    const tcode = rp.terrain.charCodeAt(y * 50 + x) - 48;
    const tname = (tcode & 1) ? "天然墙壁" : ((tcode & 2) ? "沼泽" : "平地");
    const items = [];
    fr.st.filter(s => s[1]===x && s[2]===y).forEach(s => items.push(`${{STRUCT_ZH[s[0]]||s[0]}}(血${{s[3]}},能${{s[4]}})`));
    fr.cs.filter(c => c[1]===x && c[2]===y).forEach(c => items.push(`工地:${{STRUCT_ZH[c[0]]||c[0]}}(${{c[3]}}/${{c[4]}})`));
    fr.cr.filter(c => c[1]===x && c[2]===y).forEach(c => items.push(`creep#${{c[0]}}(体${{c[6]}},能${{c[3]}}/${{c[4]}},TTL${{c[5]}})`));
    fr.sr.filter(s => s[0]===x && s[1]===y).forEach(s => items.push(`能量源(${{s[2]}})`));
    fr.rs.filter(r => r[0]===x && r[1]===y).forEach(r => items.push(`掉落能量(${{r[2]}})`));
    hoverEl.textContent = `(${{x}}, ${{y}}) · ${{tname}}` + (items.length ? ` · ${{items.join(" / ")}}` : "");
  }});

  syncScrubber(); draw();
}})();
</script>
</body>
</html>
"""
