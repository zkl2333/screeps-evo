#!/usr/bin/env python3
"""Record 4 real evo-rs multi-room replays and pack them into a single-file interactive HTML viewer."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_EVO_RS = Path(__file__).resolve().parent.parent
WORKTREE_MAIN_DATA_DIR = REPO_EVO_RS.parent.parent.parent / "screeps-lab" / "evo-rs" / "data"


def _data_dir_candidates() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("EVO_RS_DATA_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    for candidate in (REPO_EVO_RS / "data", WORKTREE_MAIN_DATA_DIR):
        if candidate not in dirs:
            dirs.append(candidate)
    return dirs


def _resolve_main_data_dir() -> Path:
    env_dir = os.environ.get("EVO_RS_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    local_dir = REPO_EVO_RS / "data"
    if local_dir.is_dir() or not WORKTREE_MAIN_DATA_DIR.is_dir():
        return local_dir
    return WORKTREE_MAIN_DATA_DIR


MAIN_DATA_DIR = _resolve_main_data_dir()
MAX_HTML_BYTES = 1_900_000

MATCH_SPECS: list[dict[str, Any]] = [
    {
        "id": "rcl5_seed7",
        "title": "🏆 5级破关局 · 种子 7（46,836 tick 冲破 5 级）",
        "shortTitle": "🏆 5级破关 · 种子7",
        "badge": "RCL 5 突破",
        "tag": "训练集 · 种子 7",
        "desc": "纯黑盒进化精英 elite9 归档权重在 1x1 种子 7 上确定性复现 46,836 tick 冲破 5 级（训练内存态 46,850t，5 位小数落盘后快 14t），跨房采回 15.8 万外矿能量。",
        "weights": "v5-pure-rcl5-50k-6seeds-g30-elite9-rcl5.json",
        "seed": 7,
        "allowBlind": False,
        "color": "#f6c945",
        "assertRcl5Tick": 46836,
    },
    {
        "id": "elite9_blind19",
        "title": "🧪 未见盲测突破 · 盲测 19 号图（32,321 tick 升 4 级 · 30.21 万点）",
        "shortTitle": "🧪 盲测19 · 精英9",
        "badge": "未见盲测",
        "tag": "冻结盲测 · 种子 19",
        "desc": "同一套 5 级破关权重在从未见过的 19 号盲测地形上泛化表现：32,321 tick 冲上 4 级并推进至 30.21 万点。",
        "weights": "v5-pure-rcl5-50k-6seeds-g30-elite9-rcl5.json",
        "seed": 19,
        "allowBlind": True,
        "color": "#38bdf8",
    },
    {
        "id": "champ_blind11",
        "title": "🛡️ 全能冠军盲测 · 盲测 11 号图（自发控兵 168 只 + 老兵续命升 4 级）",
        "shortTitle": "🛡️ 盲测11 · 全能冠",
        "badge": "未见盲测",
        "tag": "冻结盲测 · 种子 11",
        "desc": "30 代全能冠军在 11 号盲测图自发涌现精兵控规模与母巢老兵续命（renew）行为，稳健升上 4 级。",
        "weights": "v5-pure-rcl5-50k-6seeds-g30.json",
        "seed": 11,
        "allowBlind": True,
        "color": "#34d399",
    },
    {
        "id": "champ_seed7",
        "title": "🏗️ 全能冠军重基建 · 种子 7（15 扩展 1,050 容量 + 3,042 次丢能冲 53.01 万点）",
        "shortTitle": "🏗️ 重基建 · 种子7",
        "badge": "高容基建",
        "tag": "训练集 · 种子 7",
        "desc": "30 代全能冠军在种子 7 建成 15 座扩展（1,050 能量容量），并通过 3,042 次主动丢能（drop）接力冲至 53.01 万点。",
        "weights": "v5-pure-rcl5-50k-6seeds-g30.json",
        "seed": 7,
        "allowBlind": False,
        "color": "#a78bfa",
    },
]


def resolve_weights(filename: str, weights_dir: Path | None) -> Path:
    candidates: list[Path] = []
    if weights_dir is not None:
        candidates.append(weights_dir / filename)
    for data_dir in _data_dir_candidates():
        p = data_dir / filename
        if p not in candidates:
            candidates.append(p)
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Weight file not found: {filename} (searched {candidates})")


def compact_replay_for_embed(raw: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Losslessly delta-encode roads (typeCode=4) across frames so 4 full 50k matches stay well under 1.8 MB."""
    rooms_meta = raw["rooms"]
    n_rooms = len(rooms_meta)
    prev_roads: list[set[int]] = [set() for _ in range(n_rooms)]
    packed_frames: list[dict[str, Any]] = []

    for fr in raw["frames"]:
        g = fr["g"]
        packed_rooms = []
        for ri, rm in enumerate(fr["r"]):
            cur_roads: set[int] = set()
            non_roads = []
            for st in rm.get("s", []):
                if st[0] == 4:
                    cur_roads.add(int(st[2]) * 50 + int(st[1]))
                else:
                    non_roads.append(st)
            ra = sorted(cur_roads - prev_roads[ri])
            rd = sorted(prev_roads[ri] - cur_roads)
            prev_roads[ri] = cur_roads

            obj: dict[str, Any] = {}
            if non_roads:
                obj["s"] = non_roads
            if ra:
                obj["ra"] = ra
            if rd:
                obj["rd"] = rd
            if rm.get("cs"):
                obj["cs"] = rm["cs"]
            if rm.get("d"):
                obj["d"] = rm["d"]
            if rm.get("c"):
                obj["c"] = rm["c"]
            if rm.get("e"):
                obj["e"] = rm["e"]
            packed_rooms.append(obj)
        packed_frames.append({"g": g, "r": packed_rooms})

    return {
        "id": spec["id"],
        "title": spec["title"],
        "shortTitle": spec["shortTitle"],
        "badge": spec["badge"],
        "tag": spec["tag"],
        "desc": spec["desc"],
        "color": spec["color"],
        "seed": raw["seed"],
        "world": raw["world"],
        "maxTicks": raw["maxTicks"],
        "sampleEvery": raw["sampleEvery"],
        "rooms": rooms_meta,
        "events": raw["events"],
        "summary": raw["summary"],
        "frames": packed_frames,
    }


def record_one(
    bin_path: Path,
    spec: dict[str, Any],
    weights_dir: Path | None,
    tmp_dir: Path,
    ticks: int,
    sample_every: int,
) -> dict[str, Any]:
    w_path = resolve_weights(spec["weights"], weights_dir)
    out_json = tmp_dir / f"{spec['id']}.json"
    cmd = [
        str(bin_path),
        "replay",
        "--world",
        "1x1",
        "--seed",
        str(spec["seed"]),
        "--ticks",
        str(ticks),
        "--sample-every",
        str(sample_every),
        "--weights",
        str(w_path),
        "--out",
        str(out_json),
    ]
    if spec.get("allowBlind"):
        cmd.append("--allow-blind-seed")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"replay failed for {spec['id']}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    if proc.stdout.strip():
        print(proc.stdout.strip())

    raw = json.loads(out_json.read_text(encoding="utf-8"))
    summary = raw["summary"]
    if summary.get("errors", 0) != 0:
        raise AssertionError(f"{spec['id']} reported errors={summary.get('errors')}")
    if "assertRcl5Tick" in spec:
        exp_t5 = spec["assertRcl5Tick"]
        if summary.get("rcl") != 5 or summary.get("rcl5Tick") != exp_t5:
            raise AssertionError(
                f"{spec['id']} assertion failed: expected rcl=5 & rcl5Tick={exp_t5}, got {summary}"
            )
    return compact_replay_for_embed(raw, spec)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>evo-rs 多房间 2D 回放观看器 · 纯进化冲破 5 级控制器</title>
<style>
:root {
  --bg: #0a0e17;
  --panel: #111827;
  --panel2: #162033;
  --border: #233047;
  --text: #e5edf8;
  --muted: #8b9bb4;
  --gold: #f6c945;
  --cyan: #38bdf8;
  --green: #34d399;
  --orange: #fb923c;
  --purple: #a78bfa;
  --red: #f87171;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 13px; line-height: 1.45; }
.app { max-width: 1460px; margin: 0 auto; padding: 14px 16px 28px; }
.topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border); }
.brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; color: #fff; display: flex; align-items: center; gap: 8px; }
.brand h1 .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: rgba(246,201,69,0.16); color: var(--gold); border: 1px solid rgba(246,201,69,0.45); font-weight: 600; }
.brand .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
.kbd-hint { color: var(--muted); font-size: 11px; background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; }
.kbd { display: inline-block; padding: 1px 5px; border-radius: 4px; background: #1e293b; border: 1px solid #334155; color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }

.match-bar { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 14px; }
@media (max-width: 1080px) { .match-bar { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) { .match-bar { grid-template-columns: 1fr; } }
.match-card { text-align: left; cursor: pointer; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; color: var(--text); transition: border-color .15s, background .15s, transform .12s; position: relative; }
.match-card:hover { border-color: #3b5278; background: #151f33; }
.match-card.active { border-color: var(--gold); background: linear-gradient(180deg, rgba(246,201,69,0.10), rgba(17,24,39,0.95)); box-shadow: 0 0 0 1px rgba(246,201,69,0.3); }
.mc-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 5px; }
.mc-title { font-weight: 700; font-size: 13px; color: #f8fafc; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mc-rcl { font-size: 11px; font-weight: 700; padding: 1px 7px; border-radius: 999px; white-space: nowrap; }
.mc-rcl.r5 { background: rgba(246,201,69,0.2); color: var(--gold); border: 1px solid rgba(246,201,69,0.5); }
.mc-rcl.r4 { background: rgba(56,189,248,0.16); color: var(--cyan); border: 1px solid rgba(56,189,248,0.45); }
.mc-meta { font-size: 11px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px 10px; }
.mc-meta strong { color: #dbe7f5; font-weight: 600; }

.workspace { display: grid; grid-template-columns: minmax(520px, 650px) minmax(0, 1fr); gap: 14px; align-items: start; }
@media (max-width: 1140px) { .workspace { grid-template-columns: 1fr; } }

.panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px; }
.match-banner { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; padding: 8px 10px; background: var(--panel2); border-radius: 8px; border: 1px solid var(--border); }
.match-banner .mb-title { font-weight: 700; color: #fff; font-size: 13px; }
.match-banner .mb-desc { color: var(--muted); font-size: 11.5px; margin-top: 2px; }

.room-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.room-tab { cursor: pointer; background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 600; transition: all .15s; }
.room-tab:hover { color: #fff; border-color: #3b5278; }
.room-tab.active { background: rgba(56,189,248,0.14); border-color: var(--cyan); color: #fff; }
.rt-badge { font-size: 11px; padding: 1px 6px; border-radius: 999px; background: rgba(255,255,255,0.08); color: #d5e2f2; font-family: ui-monospace, monospace; }
.rt-badge.gold { background: rgba(246,201,69,0.18); color: var(--gold); }
.rt-badge.red { background: rgba(248,113,113,0.22); color: var(--red); }

.canvas-wrap { position: relative; width: 100%; aspect-ratio: 1 / 1; background: #0c111b; border-radius: 8px; overflow: hidden; border: 1px solid #26344c; }
#roomCanvas { width: 100%; height: 100%; display: block; cursor: crosshair; }
.tooltip { position: absolute; pointer-events: none; z-index: 20; display: none; min-width: 175px; max-width: 260px; background: rgba(10,14,23,0.95); border: 1px solid #415577; border-radius: 8px; padding: 7px 9px; font-size: 11.5px; color: #e5edf8; box-shadow: 0 8px 24px rgba(0,0,0,0.55); }
.tooltip .tt-coord { font-weight: 700; color: var(--gold); margin-bottom: 3px; font-family: ui-monospace, monospace; }
.tooltip .tt-row { margin: 2px 0; color: #cbd5e1; }
.tooltip .tt-tag { display: inline-block; padding: 0 5px; border-radius: 4px; font-size: 10.5px; margin-right: 4px; background: #1e293b; color: #93c5fd; }

.legend { display: flex; flex-wrap: wrap; gap: 6px 12px; margin-top: 8px; padding: 7px 9px; background: #0d1320; border: 1px solid var(--border); border-radius: 8px; font-size: 11px; color: var(--muted); }
.lg-item { display: inline-flex; align-items: center; gap: 5px; }
.lg-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.lg-sq { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }

.controls { margin-top: 10px; background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 10px; }
.ctrl-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.btn { cursor: pointer; background: #1c283d; border: 1px solid #314360; color: #e5edf8; border-radius: 7px; padding: 5px 10px; font-size: 12px; font-weight: 600; transition: all .12s; }
.btn:hover { background: #263652; border-color: #4b658f; }
.btn.primary { background: rgba(246,201,69,0.18); border-color: rgba(246,201,69,0.65); color: var(--gold); }
.btn.primary:hover { background: rgba(246,201,69,0.28); }
.btn.spd.active { background: rgba(56,189,248,0.2); border-color: var(--cyan); color: #fff; }
.speed-group { display: inline-flex; gap: 4px; margin-left: 4px; }
.frame-readout { margin-left: auto; font-family: ui-monospace, monospace; font-size: 12px; color: #cbd5e1; }
.frame-readout b { color: var(--gold); }

.scrubber-wrap { position: relative; margin: 10px 0 6px; padding-top: 4px; }
#tickSlider { width: 100%; accent-color: var(--gold); cursor: pointer; }
.milestone-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
.ms-btn { cursor: pointer; background: #131c2e; border: 1px solid #2b3b57; color: #b9c8df; border-radius: 6px; padding: 3px 8px; font-size: 11px; transition: all .12s; }
.ms-btn:hover { border-color: var(--gold); color: #fff; }
.ms-btn.rcl5 { border-color: rgba(246,201,69,0.65); color: var(--gold); background: rgba(246,201,69,0.12); font-weight: 700; }

.right-col { display: flex; flex-direction: column; gap: 12px; }
.hud-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
@media (max-width: 680px) { .hud-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.hud-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 9px 10px; }
.hud-label { font-size: 11px; color: var(--muted); margin-bottom: 3px; }
.hud-val { font-size: 17px; font-weight: 700; color: #f8fafc; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.hud-val.gold { color: var(--gold); }
.hud-val.cyan { color: var(--cyan); }
.hud-val.green { color: var(--green); }
.hud-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
.bar-bg { height: 6px; background: #0c1220; border-radius: 999px; overflow: hidden; margin-top: 5px; border: 1px solid #223048; }
.bar-fill { height: 100%; border-radius: 999px; transition: width .08s linear; }

.chart-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 8px; }
.chart-title { font-size: 13.5px; font-weight: 700; color: #fff; }
.chart-legend { display: flex; flex-wrap: wrap; gap: 8px; font-size: 11px; color: var(--muted); }
.cl-item { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }
.cl-line { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
#curveSvg { width: 100%; height: 265px; display: block; background: #0d1320; border: 1px solid var(--border); border-radius: 8px; cursor: pointer; }

.table-title { font-size: 13.5px; font-weight: 700; color: #fff; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
.table-title span { font-size: 11px; color: var(--muted); font-weight: 400; }
table.cmp { width: 100%; border-collapse: collapse; font-size: 11.8px; }
table.cmp th, table.cmp td { padding: 6px 8px; border-bottom: 1px solid #1e2a3f; text-align: left; vertical-align: top; }
table.cmp th { color: var(--muted); font-weight: 600; background: #0e1524; }
table.cmp td:first-child { color: #dbe7f5; font-weight: 600; white-space: nowrap; }
table.cmp tr:last-child td { border-bottom: none; }
.hl-red { color: #fca5a5; font-weight: 600; }
.hl-gold { color: var(--gold); font-weight: 600; }
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div class="brand">
      <h1>evo-rs 多房间 2D 交互回放观看器 <span class="pill">零人工策略拐杖 · 纯黑盒神经进化</span></h1>
      <div class="sub">1,404 维无角色神经基因组（足-手-孵化-基建全连续输出）· 多房间（主房 + 相邻外矿）真实 krebs 确定性沙盒录制</div>
    </div>
    <div class="kbd-hint">快捷键：<span class="kbd">Space</span> 播放/暂停 · <span class="kbd">←</span>/<span class="kbd">→</span> 单帧步进 · 悬浮地图格查看详情 · 点击曲线跳转 tick</div>
  </div>

  <div class="match-bar" id="matchBar"></div>

  <div class="workspace">
    <div class="panel">
      <div class="match-banner">
        <div>
          <div class="mb-title" id="bannerTitle"></div>
          <div class="mb-desc" id="bannerDesc"></div>
        </div>
      </div>

      <div class="room-tabs" id="roomTabs"></div>

      <div class="canvas-wrap" id="canvasWrap">
        <canvas id="roomCanvas" width="600" height="600"></canvas>
        <div class="tooltip" id="tooltip"></div>
      </div>

      <div class="legend">
        <span class="lg-item"><span class="lg-sq" style="background:#fb923c"></span>无腿0移坐矿重工</span>
        <span class="lg-item"><span class="lg-dot" style="background:#38bdf8"></span>高工(采/建/升)</span>
        <span class="lg-item"><span class="lg-dot" style="background:#34d399"></span>纯搬+移运输蚂蚁</span>
        <span class="lg-item"><span class="lg-dot" style="background:#a78bfa"></span>CLAIM 预定</span>
        <span class="lg-item"><span class="lg-dot" style="background:#f87171"></span>敌方入侵者</span>
        <span class="lg-item"><span class="lg-dot" style="background:#facc15"></span>能量/母巢/扩展</span>
        <span class="lg-item"><span class="lg-sq" style="background:#22d3ee"></span>工地</span>
        <span class="lg-item"><span class="lg-sq" style="background:#556175"></span>道路</span>
      </div>

      <div class="controls">
        <div class="ctrl-row">
          <button class="btn primary" id="btnPlay">▶ 播放</button>
          <button class="btn" id="btnPrev" title="上一帧 (←)">◀</button>
          <button class="btn" id="btnNext" title="下一帧 (→)">▶</button>
          <div class="speed-group" id="speedGroup">
            <button class="btn spd" data-spd="1">1×</button>
            <button class="btn spd" data-spd="3">3×</button>
            <button class="btn spd active" data-spd="10">10×</button>
            <button class="btn spd" data-spd="25">25×</button>
            <button class="btn spd" data-spd="60">60×</button>
          </div>
          <div class="frame-readout">Tick <b id="readTick">0</b> · 帧 <span id="readFrame">0/0</span></div>
        </div>
        <div class="scrubber-wrap">
          <input type="range" id="tickSlider" min="0" max="0" value="0" />
        </div>
        <div class="milestone-row" id="milestoneRow"></div>
      </div>
    </div>

    <div class="right-col">
      <div class="panel">
        <div class="hud-grid">
          <div class="hud-card">
            <div class="hud-label">当前控制器等级 & 升级进度</div>
            <div class="hud-val gold" id="hudRcl">RCL 1</div>
            <div class="hud-sub" id="hudRclProg">0 / 200 (0%)</div>
            <div class="bar-bg"><div class="bar-fill" id="barRcl" style="width:0%;background:var(--gold)"></div></div>
          </div>
          <div class="hud-card">
            <div class="hud-label">累计控制器灌能 / 585,200</div>
            <div class="hud-val cyan" id="hudCum">0</div>
            <div class="hud-sub" id="hudCumPct">距 5 级：0.0%</div>
            <div class="bar-bg"><div class="bar-fill" id="barCum" style="width:0%;background:var(--cyan)"></div></div>
          </div>
          <div class="hud-card">
            <div class="hud-label">主房可用能量 / 容量上限</div>
            <div class="hud-val" id="hudEnergy">0 / 300</div>
            <div class="hud-sub" id="hudStructs">扩展 0 · 容器 0 · 仓库 0</div>
            <div class="bar-bg"><div class="bar-fill" id="barEnergy" style="width:0%;background:var(--green)"></div></div>
          </div>
          <div class="hud-card">
            <div class="hud-label">场上存活 creep（主房 / 外矿）</div>
            <div class="hud-val green" id="hudCreeps">0</div>
            <div class="hud-sub" id="hudCreepsSplit">主房 0 · 外矿 0</div>
          </div>
          <div class="hud-card">
            <div class="hud-label">累计总采矿（含外矿占比）</div>
            <div class="hud-val" id="hudHarvest">0</div>
            <div class="hud-sub" id="hudRemote">外矿 0 (0.0%)</div>
          </div>
          <div class="hud-card">
            <div class="hud-label">主动丢能 / 预定控制器</div>
            <div class="hud-val" id="hudDropRes">0 / 0</div>
            <div class="hud-sub" id="hudDelivered">母巢/扩展供能 0</div>
          </div>
        </div>
      </div>

      <div class="panel">
        <div class="chart-head">
          <div class="chart-title">📈 人类世界纪录（_TXR）vs 纯进化 AI 累计灌能推进曲线</div>
          <div class="chart-legend" id="chartLegend"></div>
        </div>
        <svg id="curveSvg" viewBox="0 0 640 265" preserveAspectRatio="none"></svg>
      </div>

      <div class="panel">
        <div class="table-title">⚔️ 人类世界纪录（8,918 tick）vs 当前最强纯进化 AI（46,836 tick）策略对照 <span>同为单房+外矿无市场规则</span></div>
        <table class="cmp">
          <thead>
            <tr>
              <th>维度</th>
              <th>人类无市场世界纪录 _TXR（8,918 tick）</th>
              <th>当前最强纯进化 AI elite9（46,836 tick）</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>冲刺节奏</td>
              <td class="hl-red">R2 578t → R3 2,081t → R4 4,143t → R5 8,918t</td>
              <td class="hl-gold">R2 754t → R3 6,639t → R4 16,471t → R5 46,836t</td>
            </tr>
            <tr>
              <td>决策来源</td>
              <td>资深人类手写状态机 + 精确运筹排班 + 静态蓝图</td>
              <td>零人工策略拐杖：1,404 维连续神经网络全由 CMA-ES 进化涌现</td>
            </tr>
            <tr>
              <td>身体与孵化</td>
              <td>按 tick 精算 5W 矿工 + 极速搬运队列 + 高工冲级小队</td>
              <td>自发演化出 0移坐矿重工、高工多面手、老兵续命（renew）控兵</td>
            </tr>
            <tr>
              <td>外矿开拓</td>
              <td>早期即跨房铺路 + 持续 CLAIM 预定解锁双倍 3,000 矿量</td>
              <td>自发跨房采回超 15 万外矿能量；双倍矿 CLAIM 基因正通过生态位保种合体</td>
            </tr>
            <tr>
              <td>基建与物流</td>
              <td>源旁容器 + 控制器旁链式缓冲 + 最短路径双线接力</td>
              <td>自发开局母巢迁址、热力图铺路、扩展扩容与主动丢能（drop）接力</td>
            </tr>
            <tr>
              <td>差距与意义</td>
              <td>理论效率天花板（平均 ~65.6 能量/tick 净灌控制器）</td>
              <td>首次证明无任何硬编码分工与建造规则的纯黑盒进化可完整打通 RCL 1→5</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
const REPLAY_META = __REPLAY_META__;
const REPLAY_FRAMES_GZ = "__REPLAY_FRAMES_GZ__";
const REPLAY_DATA = { version: REPLAY_META.version, matches: REPLAY_META.matches.map((m) => ({ ...m, frames: [] })) };

async function decodeFramesPayload() {
  const binStr = atob(REPLAY_FRAMES_GZ);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const text = await new Response(stream).text();
  const framesByMatch = JSON.parse(text);
  for (let i = 0; i < REPLAY_DATA.matches.length; i++) {
    REPLAY_DATA.matches[i].frames = framesByMatch[i] || [];
  }
}

const RCL_REQ = { 1: 200, 2: 45000, 3: 135000, 4: 405000, 5: 1215000 };
const STRUCT_NAMES = ["母巢", "扩展", "容器", "仓库", "道路", "防御塔"];
const HUMAN_WR = [
  [0, 0],
  [578, 200],
  [2081, 45200],
  [4143, 180200],
  [8918, 585200],
];

const fmtInt = (n) => Math.round(n || 0).toLocaleString("zh-CN");
const fmtWan = (n) => (n >= 10000 ? (n / 10000).toFixed(2) + "万" : fmtInt(n));

// Pre-expand delta-encoded roads per match lazily once when selected
const expandedCache = new Map();
function getExpandedMatch(match) {
  if (expandedCache.has(match.id)) return expandedCache.get(match.id);
  const nRooms = match.rooms.length;
  const roadSets = Array.from({ length: nRooms }, () => new Set());
  const frames = match.frames.map((fr) => {
    const rooms = fr.r.map((rm, ri) => {
      if (rm.ra) for (const code of rm.ra) roadSets[ri].add(code);
      if (rm.rd) for (const code of rm.rd) roadSets[ri].delete(code);
      return {
        s: rm.s || [],
        roads: Array.from(roadSets[ri]),
        cs: rm.cs || [],
        d: rm.d || [],
        c: rm.c || [],
        e: rm.e || [],
      };
    });
    return { g: fr.g, r: rooms };
  });
  // Pre-render static terrain offscreen canvases per room
  const terrainCanvases = match.rooms.map((rm) => buildTerrainCanvas(rm));
  const res = { match, frames, terrainCanvases };
  expandedCache.set(match.id, res);
  return res;
}

function buildTerrainCanvas(rm) {
  const size = 600;
  const tile = size / 50;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#121824";
  ctx.fillRect(0, 0, size, size);

  const ter = rm.terrain;
  for (let y = 0; y < 50; y++) {
    for (let x = 0; x < 50; x++) {
      const ch = ter.charCodeAt(y * 50 + x);
      const px = x * tile;
      const py = y * tile;
      if (ch === 49) {
        // wall '1'
        ctx.fillStyle = "#263042";
        ctx.fillRect(px, py, tile, tile);
        ctx.fillStyle = "#313e54";
        ctx.fillRect(px, py, tile, 1.5);
        ctx.fillRect(px, py, 1.5, tile);
        ctx.fillStyle = "#19202e";
        ctx.fillRect(px, py + tile - 1.5, tile, 1.5);
        ctx.fillRect(px + tile - 1.5, py, 1.5, tile);
      } else if (ch === 50) {
        // swamp '2'
        ctx.fillStyle = "#1c2f23";
        ctx.fillRect(px, py, tile, tile);
        ctx.fillStyle = "rgba(52,211,153,0.12)";
        ctx.fillRect(px + 2, py + 2, 3, 2);
        ctx.fillRect(px + 7, py + 7, 3, 2);
      } else {
        // plain '0' exit highlight on border
        if (x === 0 || x === 49 || y === 0 || y === 49) {
          ctx.fillStyle = "rgba(56,189,248,0.10)";
          ctx.fillRect(px, py, tile, tile);
        }
      }
    }
  }
  // Subtle grid
  ctx.strokeStyle = "rgba(148,163,184,0.06)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 1; i < 50; i++) {
    const p = i * tile + 0.5;
    ctx.moveTo(p, 0); ctx.lineTo(p, size);
    ctx.moveTo(0, p); ctx.lineTo(size, p);
  }
  ctx.stroke();

  // Static sources
  for (const [sx, sy] of rm.sources || []) {
    const px = sx * tile;
    const py = sy * tile;
    ctx.fillStyle = "rgba(250,204,21,0.22)";
    ctx.fillRect(px - 2, py - 2, tile + 4, tile + 4);
    ctx.fillStyle = "#facc15";
    ctx.fillRect(px + 1.5, py + 1.5, tile - 3, tile - 3);
    ctx.fillStyle = "#fef08a";
    ctx.fillRect(px + 4, py + 4, tile - 8, tile - 8);
  }

  // Static mineral
  if (rm.mineral) {
    const [mx, my, mtype] = rm.mineral;
    const cx = (mx + 0.5) * tile;
    const cy = (my + 0.5) * tile;
    ctx.save();
    ctx.fillStyle = "rgba(45,212,191,0.22)";
    ctx.strokeStyle = "#2dd4bf";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx, cy - 5.5);
    ctx.lineTo(cx + 5.5, cy);
    ctx.lineTo(cx, cy + 5.5);
    ctx.lineTo(cx - 5.5, cy);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#ccfbf1";
    ctx.font = "bold 8px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(mtype || "M"), cx, cy + 0.5);
    ctx.restore();
  }
  return c;
}

const state = {
  matchIdx: 0,
  roomIdx: 0,
  frameIdx: 0,
  playing: false,
  speed: 10,
  lastTs: 0,
  acc: 0,
  hoverTile: null,
};

const els = {
  matchBar: document.getElementById("matchBar"),
  bannerTitle: document.getElementById("bannerTitle"),
  bannerDesc: document.getElementById("bannerDesc"),
  roomTabs: document.getElementById("roomTabs"),
  canvas: document.getElementById("roomCanvas"),
  canvasWrap: document.getElementById("canvasWrap"),
  tooltip: document.getElementById("tooltip"),
  btnPlay: document.getElementById("btnPlay"),
  btnPrev: document.getElementById("btnPrev"),
  btnNext: document.getElementById("btnNext"),
  speedGroup: document.getElementById("speedGroup"),
  tickSlider: document.getElementById("tickSlider"),
  readTick: document.getElementById("readTick"),
  readFrame: document.getElementById("readFrame"),
  milestoneRow: document.getElementById("milestoneRow"),
  hudRcl: document.getElementById("hudRcl"),
  hudRclProg: document.getElementById("hudRclProg"),
  barRcl: document.getElementById("barRcl"),
  hudCum: document.getElementById("hudCum"),
  hudCumPct: document.getElementById("hudCumPct"),
  barCum: document.getElementById("barCum"),
  hudEnergy: document.getElementById("hudEnergy"),
  hudStructs: document.getElementById("hudStructs"),
  barEnergy: document.getElementById("barEnergy"),
  hudCreeps: document.getElementById("hudCreeps"),
  hudCreepsSplit: document.getElementById("hudCreepsSplit"),
  hudHarvest: document.getElementById("hudHarvest"),
  hudRemote: document.getElementById("hudRemote"),
  hudDropRes: document.getElementById("hudDropRes"),
  hudDelivered: document.getElementById("hudDelivered"),
  curveSvg: document.getElementById("curveSvg"),
  chartLegend: document.getElementById("chartLegend"),
};
const ctx = els.canvas.getContext("2d");

function renderMatchBar() {
  els.matchBar.innerHTML = "";
  REPLAY_DATA.matches.forEach((m, idx) => {
    const s = m.summary;
    const btn = document.createElement("button");
    btn.className = "match-card" + (idx === state.matchIdx ? " active" : "");
    const rclCls = s.rcl >= 5 ? "r5" : "r4";
    const t5Txt = s.rcl5Tick ? `R5 <strong>${fmtInt(s.rcl5Tick)}t</strong>` : `R4 <strong>${s.rcl4Tick ? fmtInt(s.rcl4Tick) + "t" : "—"}</strong>`;
    btn.innerHTML = `
      <div class="mc-head">
        <span class="mc-title">${m.shortTitle}</span>
        <span class="mc-rcl ${rclCls}">RCL ${s.rcl}</span>
      </div>
      <div class="mc-meta">
        <span>${t5Txt}</span>
        <span>灌能 <strong>${fmtWan(s.cumProgress)}</strong></span>
        <span>采矿 <strong>${fmtWan(s.harvestedEnergy)}</strong>（外矿 ${fmtWan(s.remoteHarvestedEnergy)}）</span>
      </div>
    `;
    btn.onclick = () => selectMatch(idx);
    els.matchBar.appendChild(btn);
  });
}

function selectMatch(idx) {
  state.matchIdx = idx;
  state.roomIdx = 0;
  state.frameIdx = 0;
  state.playing = false;
  state.acc = 0;
  els.btnPlay.textContent = "▶ 播放";
  const exp = getExpandedMatch(REPLAY_DATA.matches[idx]);
  els.bannerTitle.textContent = exp.match.title;
  els.bannerDesc.textContent = exp.match.desc;
  els.tickSlider.min = "0";
  els.tickSlider.max = String(Math.max(0, exp.frames.length - 1));
  els.tickSlider.value = "0";
  renderMatchBar();
  renderMilestones(exp);
  renderCurveBase();
  renderCurrentFrame();
}

function findFrameIndexForTick(frames, targetTick) {
  let best = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < frames.length; i++) {
    const d = Math.abs(frames[i].g[0] - targetTick);
    if (d < bestDiff) {
      bestDiff = d;
      best = i;
    }
  }
  return best;
}

function renderMilestones(exp) {
  const { match, frames } = exp;
  els.milestoneRow.innerHTML = "";
  const items = [{ label: "T1 开局", tick: frames[0] ? frames[0].g[0] : 1, cls: "" }];
  const seenKinds = new Set();
  for (const ev of match.events || []) {
    if (seenKinds.has(ev.kind)) continue;
    seenKinds.add(ev.kind);
    let label = ev.label;
    let cls = "";
    if (ev.kind === "rcl5") { label = `🏆 冲破 5 级 (${fmtInt(ev.tick)}t)`; cls = "rcl5"; }
    else if (ev.kind === "rcl4") label = `升 4 级 (${fmtInt(ev.tick)}t)`;
    else if (ev.kind === "rcl3") label = `升 3 级 (${fmtInt(ev.tick)}t)`;
    else if (ev.kind === "rcl2") label = `升 2 级 (${fmtInt(ev.tick)}t)`;
    else label = `${ev.label} (${fmtInt(ev.tick)}t)`;
    items.push({ label, tick: ev.tick, cls });
  }
  if (frames.length > 1) {
    const lastT = frames[frames.length - 1].g[0];
    if (!items.some((it) => Math.abs(it.tick - lastT) <= 2)) {
      items.push({ label: `终局 (${fmtInt(lastT)}t)`, tick: lastT, cls: "" });
    }
  }
  for (const it of items) {
    const b = document.createElement("button");
    b.className = "ms-btn " + it.cls;
    b.textContent = it.label;
    b.onclick = () => {
      state.frameIdx = findFrameIndexForTick(frames, it.tick);
      els.tickSlider.value = String(state.frameIdx);
      renderCurrentFrame();
    };
    els.milestoneRow.appendChild(b);
  }
}

function renderRoomTabs(exp, fr) {
  const rooms = exp.match.rooms;
  els.roomTabs.innerHTML = "";
  rooms.forEach((rm, ri) => {
    const rf = fr.r[ri];
    const nCreeps = rf.c.length;
    const dropSum = rf.d.reduce((a, b) => a + b[2], 0);
    const nHostile = rf.e.length;
    const btn = document.createElement("button");
    btn.className = "room-tab" + (ri === state.roomIdx ? " active" : "");
    const icon = rm.isHome ? "🏠 主房" : "⛏️ 外矿";
    let badges = `<span class="rt-badge">🤖 ${nCreeps}</span>`;
    if (dropSum > 0) badges += `<span class="rt-badge gold">⚡ ${fmtInt(dropSum)}</span>`;
    if (nHostile > 0) badges += `<span class="rt-badge red">⚠ ${nHostile}</span>`;
    btn.innerHTML = `<span>${icon} ${rm.name}</span>${badges}`;
    btn.onclick = () => {
      state.roomIdx = ri;
      renderCurrentFrame();
    };
    els.roomTabs.appendChild(btn);
  });
}

function drawRoom(exp, fr) {
  const ri = state.roomIdx;
  const rmMeta = exp.match.rooms[ri];
  const rf = fr.r[ri];
  const tile = 12;
  ctx.clearRect(0, 0, 600, 600);
  ctx.drawImage(exp.terrainCanvases[ri], 0, 0);

  // 1. Roads connected smoothly
  if (rf.roads.length > 0) {
    const roadSet = new Set(rf.roads);
    ctx.strokeStyle = "#5c6b82";
    ctx.lineWidth = 3.2;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const code of rf.roads) {
      const rx = code % 50;
      const ry = (code / 50) | 0;
      const cx = (rx + 0.5) * tile;
      const cy = (ry + 0.5) * tile;
      const dirs = [[1, 0], [0, 1], [1, 1], [-1, 1]];
      for (const [dx, dy] of dirs) {
        const nx = rx + dx;
        const ny = ry + dy;
        if (nx >= 0 && nx < 50 && ny >= 0 && ny < 50 && roadSet.has(ny * 50 + nx)) {
          ctx.moveTo(cx, cy);
          ctx.lineTo((nx + 0.5) * tile, (ny + 0.5) * tile);
        }
      }
    }
    ctx.stroke();
    ctx.fillStyle = "#6c7c94";
    for (const code of rf.roads) {
      const rx = code % 50;
      const ry = (code / 50) | 0;
      ctx.beginPath();
      ctx.arc((rx + 0.5) * tile, (ry + 0.5) * tile, 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // 2. Controller & upgrade laser beams
  if (rmMeta.controller) {
    const [cx0, cy0] = rmMeta.controller;
    const cx = (cx0 + 0.5) * tile;
    const cy = (cy0 + 0.5) * tile;
    const rcl = rmMeta.isHome ? fr.g[1] : 0;

    // Soft yellow upgrade lasers from nearby working creeps carrying energy
    if (rmMeta.isHome) {
      ctx.save();
      ctx.strokeStyle = "rgba(250,204,21,0.55)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([3, 2]);
      for (const cr of rf.c) {
        const [x, y, w, , , , e] = cr;
        if (w > 0 && e > 0 && Math.max(Math.abs(x - cx0), Math.abs(y - cy0)) <= 3) {
          ctx.beginPath();
          ctx.moveTo((x + 0.5) * tile, (y + 0.5) * tile);
          ctx.lineTo(cx, cy);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    ctx.save();
    ctx.fillStyle = rmMeta.isHome ? "rgba(56,189,248,0.22)" : "rgba(148,163,184,0.12)";
    ctx.beginPath();
    ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#111827";
    ctx.strokeStyle = rmMeta.isHome ? "#38bdf8" : "#64748b";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 6.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = rmMeta.isHome ? "#f6c945" : "#94a3b8";
    ctx.font = "bold 9px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(rcl), cx, cy + 0.5);
    ctx.restore();
  }

  // 3. Structures (spawn, extension, container, storage, tower)
  for (const st of rf.s) {
    const [code, x, y, e = 0, cap = 0] = st;
    const cx = (x + 0.5) * tile;
    const cy = (y + 0.5) * tile;
    const ratio = cap > 0 ? Math.max(0, Math.min(1, e / cap)) : 0;

    if (code === 0) {
      // Spawn: large yellow ring + sector fill
      ctx.fillStyle = "#0b0f17";
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(cx, cy, 7.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      if (ratio > 0) {
        ctx.fillStyle = "#facc15";
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, 5.2, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * ratio);
        ctx.closePath();
        ctx.fill();
      }
      ctx.fillStyle = "#111827";
      ctx.beginPath();
      ctx.arc(cx, cy, 2.2, 0, Math.PI * 2);
      ctx.fill();
    } else if (code === 1) {
      // Extension
      ctx.fillStyle = "#111827";
      ctx.strokeStyle = "#eab308";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, 4.3, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      if (ratio > 0) {
        ctx.fillStyle = "#fde047";
        ctx.beginPath();
        ctx.arc(cx, cy, 3.1 * Math.sqrt(ratio), 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (code === 2) {
      // Container
      const px = x * tile + 1.5;
      const py = y * tile + 1.5;
      const w = tile - 3;
      const h = tile - 3;
      ctx.fillStyle = "#182234";
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 1.2;
      ctx.fillRect(px, py, w, h);
      ctx.strokeRect(px, py, w, h);
      if (ratio > 0) {
        const fh = (h - 2) * ratio;
        ctx.fillStyle = "#facc15";
        ctx.fillRect(px + 1, py + h - 1 - fh, w - 2, fh);
      }
    } else if (code === 3) {
      // Storage
      const px = x * tile - 1;
      const py = y * tile - 1;
      const w = tile + 2;
      const h = tile + 2;
      ctx.fillStyle = "#1e293b";
      ctx.strokeStyle = "#f6c945";
      ctx.lineWidth = 1.8;
      ctx.fillRect(px, py, w, h);
      ctx.strokeRect(px, py, w, h);
      if (ratio > 0) {
        const fh = (h - 3) * Math.max(0.08, ratio);
        ctx.fillStyle = "#facc15";
        ctx.fillRect(px + 1.5, py + h - 1.5 - fh, w - 3, fh);
      }
    } else if (code === 5) {
      // Tower
      ctx.fillStyle = "#1e293b";
      ctx.strokeStyle = "#f97316";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // 4. Construction sites
  for (const si of rf.cs) {
    const [, x, y, pct] = si;
    const px = x * tile + 1;
    const py = y * tile + 1;
    const cx = (x + 0.5) * tile;
    const cy = (y + 0.5) * tile;
    ctx.save();
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([2.2, 1.8]);
    ctx.strokeRect(px, py, tile - 2, tile - 2);
    ctx.setLineDash([]);
    if (pct > 0) {
      ctx.strokeStyle = "#67e8f9";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(cx, cy, 3.6, -Math.PI / 2, -Math.PI / 2 + (Math.PI * 2 * pct) / 100);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 5. Ground drops / tombstones
  for (const dr of rf.d) {
    const [x, y, energy] = dr;
    const cx = (x + 0.5) * tile;
    const cy = (y + 0.5) * tile;
    const rad = Math.min(5.2, Math.max(1.8, 1.3 + Math.log10(Math.max(10, energy)) * 1.15));
    ctx.fillStyle = "rgba(250,204,21,0.28)";
    ctx.beginPath();
    ctx.arc(cx, cy, rad + 2.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fde047";
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fill();
  }

  // 6. Own creeps
  for (const cr of rf.c) {
    const [x, y, w, ca, m, cl, e, cap] = cr;
    const cx = (x + 0.5) * tile;
    const cy = (y + 0.5) * tile;
    const eRatio = cap > 0 ? Math.max(0, Math.min(1, e / cap)) : 0;

    if (m === 0) {
      // 0-MOVE seated heavy worker: amber square base
      ctx.fillStyle = "#fb923c";
      ctx.strokeStyle = "#0b0f17";
      ctx.lineWidth = 1.2;
      ctx.fillRect(cx - 4.6, cy - 4.6, 9.2, 9.2);
      ctx.strokeRect(cx - 4.6, cy - 4.6, 9.2, 9.2);
    } else {
      let col = "#38bdf8"; // high WORK worker
      if (cl > 0) col = "#a78bfa"; // CLAIM reserver
      else if (w === 0 && ca > 0) col = "#34d399"; // pure CARRY+MOVE hauler
      ctx.fillStyle = col;
      ctx.strokeStyle = "#0b0f17";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(cx, cy, 4.7, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    if (eRatio > 0.01) {
      ctx.fillStyle = "#fef08a";
      ctx.beginPath();
      ctx.arc(cx, cy, 1.2 + 2.1 * Math.sqrt(eRatio), 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // 7. Hostile invaders
  for (const ho of rf.e) {
    const [x, y] = ho;
    const cx = (x + 0.5) * tile;
    const cy = (y + 0.5) * tile;
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 6.2, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "#f87171";
    ctx.beginPath();
    ctx.arc(cx, cy, 3.2, 0, Math.PI * 2);
    ctx.fill();
  }

  // Hover highlight box
  if (state.hoverTile) {
    const [hx, hy] = state.hoverTile;
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(hx * tile + 0.5, hy * tile + 0.5, tile - 1, tile - 1);
  }
}

function updateHud(exp, fr) {
  const [tick, rcl, prog, cum, eAvail, eCap, alive, harv, remHarv, deliv, drops, res] = fr.g;
  els.readTick.textContent = fmtInt(tick);
  els.readFrame.textContent = `${state.frameIdx + 1}/${exp.frames.length}`;

  const req = RCL_REQ[rcl] || 1215000;
  const rclPct = rcl >= 5 ? 100 : Math.min(100, (prog / req) * 100);
  els.hudRcl.textContent = `RCL ${rcl}`;
  els.hudRclProg.textContent = rcl >= 5 ? "🏆 已达成 5 级冲线！" : `${fmtInt(prog)} / ${fmtInt(req)} (${rclPct.toFixed(1)}%)`;
  els.barRcl.style.width = `${rclPct.toFixed(1)}%`;

  const cumPct = Math.min(100, (cum / 585200) * 100);
  els.hudCum.textContent = fmtInt(cum);
  els.hudCumPct.textContent = `5 级进度：${cumPct.toFixed(1)}%`;
  els.barCum.style.width = `${cumPct.toFixed(1)}%`;

  const ePct = eCap > 0 ? Math.min(100, (eAvail / eCap) * 100) : 0;
  els.hudEnergy.textContent = `${fmtInt(eAvail)} / ${fmtInt(eCap)}`;
  els.barEnergy.style.width = `${ePct.toFixed(1)}%`;
  const homeStructs = fr.r[0].s;
  const extN = homeStructs.filter((s) => s[0] === 1).length;
  const contN = fr.r.reduce((acc, rm) => acc + rm.s.filter((s) => s[0] === 2).length, 0);
  const storN = homeStructs.filter((s) => s[0] === 3).length;
  els.hudStructs.textContent = `扩展 ${extN} · 容器 ${contN} · 仓库 ${storN}`;

  const homeC = fr.r[0].c.length;
  const remC = fr.r.slice(1).reduce((acc, rm) => acc + rm.c.length, 0);
  els.hudCreeps.textContent = `${alive}`;
  els.hudCreepsSplit.textContent = `主房 ${homeC} · 外矿 ${remC}`;

  const remPct = harv > 0 ? (remHarv / harv) * 100 : 0;
  els.hudHarvest.textContent = fmtInt(harv);
  els.hudRemote.textContent = `外矿 ${fmtInt(remHarv)} (${remPct.toFixed(1)}%)`;

  els.hudDropRes.textContent = `${fmtInt(drops)} / ${fmtInt(res)}`;
  els.hudDelivered.textContent = `母巢/扩展供能 ${fmtInt(deliv)}`;
}

// SVG Curve chart
const CH = { W: 640, H: 265, L: 54, R: 16, T: 18, B: 30, MAX_T: 50000, MAX_Y: 600000 };
const mapX = (t) => CH.L + (Math.min(CH.MAX_T, Math.max(0, t)) / CH.MAX_T) * (CH.W - CH.L - CH.R);
const mapY = (y) => CH.H - CH.B - (Math.min(CH.MAX_Y, Math.max(0, y)) / CH.MAX_Y) * (CH.H - CH.T - CH.B);

function polylinePts(pairs) {
  return pairs.map(([t, y]) => `${mapX(t).toFixed(1)},${mapY(y).toFixed(1)}`).join(" ");
}

function renderCurveBase() {
  const parts = [];
  // Horizontal threshold lines
  const thresholds = [
    [45200, "RCL3 4.52万", "#64748b"],
    [180200, "RCL4 18.02万", "#38bdf8"],
    [585200, "RCL5 58.52万", "#f6c945"],
  ];
  for (const [val, lbl, col] of thresholds) {
    const yy = mapY(val).toFixed(1);
    parts.push(`<line x1="${CH.L}" y1="${yy}" x2="${CH.W - CH.R}" y2="${yy}" stroke="${col}" stroke-opacity="0.38" stroke-dasharray="4,4" />`);
    parts.push(`<text x="${CH.L - 5}" y="${Number(yy) + 3}" fill="${col}" font-size="9.5" text-anchor="end">${lbl}</text>`);
  }
  // X-axis ticks
  for (let t = 0; t <= 50000; t += 10000) {
    const xx = mapX(t).toFixed(1);
    parts.push(`<line x1="${xx}" y1="${CH.T}" x2="${xx}" y2="${CH.H - CH.B}" stroke="#1e293b" />`);
    parts.push(`<text x="${xx}" y="${CH.H - 10}" fill="#8b9bb4" font-size="10" text-anchor="middle">${t === 0 ? "0" : (t / 1000) + "k"}</text>`);
  }
  parts.push(`<line x1="${CH.L}" y1="${CH.H - CH.B}" x2="${CH.W - CH.R}" y2="${CH.H - CH.B}" stroke="#334155" />`);
  parts.push(`<line x1="${CH.L}" y1="${CH.T}" x2="${CH.L}" y2="${CH.H - CH.B}" stroke="#334155" />`);

  // Other AI matches (faint)
  REPLAY_DATA.matches.forEach((m, idx) => {
    if (idx === state.matchIdx) return;
    const step = Math.max(1, Math.floor(m.frames.length / 180));
    const pts = [];
    for (let i = 0; i < m.frames.length; i += step) pts.push([m.frames[i].g[0], m.frames[i].g[3]]);
    const last = m.frames[m.frames.length - 1];
    if (last) pts.push([last.g[0], last.g[3]]);
    parts.push(`<polyline fill="none" stroke="${m.color}" stroke-opacity="0.32" stroke-width="1.5" points="${polylinePts(pts)}" />`);
  });

  // Human WR curve
  parts.push(`<polyline fill="none" stroke="#f87171" stroke-width="2" stroke-dasharray="5,3" points="${polylinePts(HUMAN_WR)}" />`);
  const wrX = mapX(8918);
  const wrY = mapY(585200);
  parts.push(`<circle cx="${wrX.toFixed(1)}" cy="${wrY.toFixed(1)}" r="3.5" fill="#f87171" />`);
  parts.push(`<text x="${(wrX + 6).toFixed(1)}" y="${(wrY + 12).toFixed(1)}" fill="#fca5a5" font-size="10" font-weight="700">人类 WR _TXR (8,918t)</text>`);

  // Active AI match curve
  const act = REPLAY_DATA.matches[state.matchIdx];
  const step = Math.max(1, Math.floor(act.frames.length / 260));
  const actPts = [];
  for (let i = 0; i < act.frames.length; i += step) actPts.push([act.frames[i].g[0], act.frames[i].g[3]]);
  const last = act.frames[act.frames.length - 1];
  if (last) actPts.push([last.g[0], last.g[3]]);
  parts.push(`<polyline fill="none" stroke="${act.color}" stroke-width="2.6" points="${polylinePts(actPts)}" />`);

  // Dynamic cursor placeholder
  parts.push(`<line id="cursorLine" x1="${CH.L}" y1="${CH.T}" x2="${CH.L}" y2="${CH.H - CH.B}" stroke="#ffffff" stroke-opacity="0.6" stroke-width="1.2" stroke-dasharray="3,2" />`);
  parts.push(`<circle id="cursorDot" cx="${CH.L}" cy="${CH.H - CH.B}" r="4.5" fill="${act.color}" stroke="#0a0e17" stroke-width="1.5" />`);
  els.curveSvg.innerHTML = parts.join("");

  // Chart legend
  els.chartLegend.innerHTML = `<span class="cl-item"><span class="cl-line" style="background:#f87171"></span>人类WR _TXR</span>` +
    REPLAY_DATA.matches.map((m, idx) =>
      `<span class="cl-item" data-midx="${idx}" style="${idx === state.matchIdx ? "color:#fff;font-weight:700" : ""}">` +
      `<span class="cl-line" style="background:${m.color};opacity:${idx === state.matchIdx ? 1 : 0.45}"></span>${m.shortTitle}</span>`
    ).join("");
  els.chartLegend.querySelectorAll("[data-midx]").forEach((el) => {
    el.onclick = () => selectMatch(Number(el.getAttribute("data-midx")));
  });
}

function updateCurveCursor(fr) {
  const line = document.getElementById("cursorLine");
  const dot = document.getElementById("cursorDot");
  if (!line || !dot) return;
  const cx = mapX(fr.g[0]).toFixed(1);
  const cy = mapY(fr.g[3]).toFixed(1);
  line.setAttribute("x1", cx);
  line.setAttribute("x2", cx);
  dot.setAttribute("cx", cx);
  dot.setAttribute("cy", cy);
}

function updateTooltip() {
  if (!state.hoverTile) {
    els.tooltip.style.display = "none";
    return;
  }
  const [hx, hy] = state.hoverTile;
  const exp = getExpandedMatch(REPLAY_DATA.matches[state.matchIdx]);
  const rmMeta = exp.match.rooms[state.roomIdx];
  const fr = exp.frames[state.frameIdx];
  const rf = fr.r[state.roomIdx];
  const ch = rmMeta.terrain.charCodeAt(hy * 50 + hx);
  const terName = ch === 49 ? "天然墙壁" : ch === 50 ? "沼泽" : "平地";
  const rows = [`<div class="tt-coord">${rmMeta.name} (${hx}, ${hy}) · ${terName}</div>`];

  if ((rmMeta.sources || []).some(([sx, sy]) => sx === hx && sy === hy)) {
    rows.push(`<div class="tt-row"><span class="tt-tag">能量源</span>Source</div>`);
  }
  if (rmMeta.controller && rmMeta.controller[0] === hx && rmMeta.controller[1] === hy) {
    rows.push(`<div class="tt-row"><span class="tt-tag">控制器</span>${rmMeta.isHome ? `RCL ${fr.g[1]}` : "外矿控制器"}</div>`);
  }
  if (rmMeta.mineral && rmMeta.mineral[0] === hx && rmMeta.mineral[1] === hy) {
    rows.push(`<div class="tt-row"><span class="tt-tag">矿物</span>类型 ${rmMeta.mineral[2]}</div>`);
  }
  if (rf.roads.includes(hy * 50 + hx)) {
    rows.push(`<div class="tt-row"><span class="tt-tag">道路</span>已铺设道路</div>`);
  }
  for (const st of rf.s) {
    if (st[1] === hx && st[2] === hy) {
      const name = STRUCT_NAMES[st[0]] || "建筑";
      const capStr = st[4] > 0 ? ` 能量 ${fmtInt(st[3])}/${fmtInt(st[4])}` : "";
      rows.push(`<div class="tt-row"><span class="tt-tag">建筑</span>${name}${capStr}</div>`);
    }
  }
  for (const si of rf.cs) {
    if (si[1] === hx && si[2] === hy) {
      rows.push(`<div class="tt-row"><span class="tt-tag">工地</span>${STRUCT_NAMES[si[0]] || "建筑"}工地 · 进度 ${si[3]}%</div>`);
    }
  }
  for (const dr of rf.d) {
    if (dr[0] === hx && dr[1] === hy) {
      rows.push(`<div class="tt-row"><span class="tt-tag">掉落</span>地面/墓碑能量 ${fmtInt(dr[2])}</div>`);
    }
  }
  for (const cr of rf.c) {
    if (cr[0] === hx && cr[1] === hy) {
      const [, , w, ca, m, cl, e, cap] = cr;
      const parts = [];
      if (w > 0) parts.push(`${w}工`);
      if (ca > 0) parts.push(`${ca}搬`);
      if (m > 0) parts.push(`${m}移`);
      if (cl > 0) parts.push(`${cl}预定`);
      const roleTag = m === 0 ? "坐矿重工" : cl > 0 ? "预定" : w === 0 && ca > 0 ? "运输" : "多面工";
      rows.push(`<div class="tt-row"><span class="tt-tag">${roleTag}</span>${parts.join(" ")} · 携能 ${fmtInt(e)}/${fmtInt(cap)}</div>`);
    }
  }
  for (const ho of rf.e) {
    if (ho[0] === hx && ho[1] === hy) {
      rows.push(`<div class="tt-row"><span class="tt-tag" style="color:#fca5a5">入侵者</span>血量 ${fmtInt(ho[2])}/${fmtInt(ho[3])}</div>`);
    }
  }
  els.tooltip.innerHTML = rows.join("");
  els.tooltip.style.display = "block";
}

function renderCurrentFrame() {
  const exp = getExpandedMatch(REPLAY_DATA.matches[state.matchIdx]);
  const fr = exp.frames[state.frameIdx];
  if (!fr) return;
  renderRoomTabs(exp, fr);
  drawRoom(exp, fr);
  updateHud(exp, fr);
  updateCurveCursor(fr);
  updateTooltip();
}

function togglePlay() {
  const exp = getExpandedMatch(REPLAY_DATA.matches[state.matchIdx]);
  if (!state.playing && state.frameIdx >= exp.frames.length - 1) {
    state.frameIdx = 0;
  }
  state.playing = !state.playing;
  state.lastTs = performance.now();
  els.btnPlay.textContent = state.playing ? "⏸ 暂停" : "▶ 播放";
}

function stepFrame(delta) {
  const exp = getExpandedMatch(REPLAY_DATA.matches[state.matchIdx]);
  state.playing = false;
  els.btnPlay.textContent = "▶ 播放";
  state.frameIdx = Math.max(0, Math.min(exp.frames.length - 1, state.frameIdx + delta));
  els.tickSlider.value = String(state.frameIdx);
  renderCurrentFrame();
}

els.btnPlay.onclick = togglePlay;
els.btnPrev.onclick = () => stepFrame(-1);
els.btnNext.onclick = () => stepFrame(1);
els.tickSlider.oninput = () => {
  state.frameIdx = Number(els.tickSlider.value);
  renderCurrentFrame();
};
els.speedGroup.querySelectorAll(".spd").forEach((btn) => {
  btn.onclick = () => {
    state.speed = Number(btn.getAttribute("data-spd"));
    els.speedGroup.querySelectorAll(".spd").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  };
});

els.canvas.addEventListener("mousemove", (ev) => {
  const rect = els.canvas.getBoundingClientRect();
  const tx = Math.floor(((ev.clientX - rect.left) / rect.width) * 50);
  const ty = Math.floor(((ev.clientY - rect.top) / rect.height) * 50);
  if (tx >= 0 && tx < 50 && ty >= 0 && ty < 50) {
    state.hoverTile = [tx, ty];
    const left = ev.clientX - rect.left + 14;
    const top = ev.clientY - rect.top + 14;
    els.tooltip.style.left = (left + 210 > rect.width ? Math.max(6, left - 220) : left) + "px";
    els.tooltip.style.top = (top + 110 > rect.height ? Math.max(6, top - 115) : top) + "px";
    renderCurrentFrame();
  }
});
els.canvas.addEventListener("mouseleave", () => {
  state.hoverTile = null;
  els.tooltip.style.display = "none";
  renderCurrentFrame();
});

els.curveSvg.addEventListener("click", (ev) => {
  const rect = els.curveSvg.getBoundingClientRect();
  const svgX = ((ev.clientX - rect.left) / rect.width) * CH.W;
  const ratio = (svgX - CH.L) / (CH.W - CH.L - CH.R);
  const targetTick = Math.max(0, Math.min(CH.MAX_T, ratio * CH.MAX_T));
  const exp = getExpandedMatch(REPLAY_DATA.matches[state.matchIdx]);
  state.frameIdx = findFrameIndexForTick(exp.frames, targetTick);
  els.tickSlider.value = String(state.frameIdx);
  renderCurrentFrame();
});

window.addEventListener("keydown", (ev) => {
  if (ev.target && ["INPUT", "TEXTAREA"].includes(ev.target.tagName)) return;
  if (ev.code === "Space") { ev.preventDefault(); togglePlay(); }
  else if (ev.code === "ArrowLeft") { ev.preventDefault(); stepFrame(-1); }
  else if (ev.code === "ArrowRight") { ev.preventDefault(); stepFrame(1); }
});

function rafLoop(ts) {
  if (state.playing) {
    const dt = Math.min(0.1, (ts - state.lastTs) / 1000);
    state.lastTs = ts;
    // 1x = 4 frames/sec (200 ticks/sec), 10x = 40 frames/sec, 60x = 240 frames/sec
    state.acc += dt * state.speed * 4;
    const step = Math.floor(state.acc);
    if (step >= 1) {
      state.acc -= step;
      const exp = getExpandedMatch(REPLAY_DATA.matches[state.matchIdx]);
      if (state.frameIdx + step >= exp.frames.length - 1) {
        state.frameIdx = exp.frames.length - 1;
        state.playing = false;
        els.btnPlay.textContent = "▶ 播放";
      } else {
        state.frameIdx += step;
      }
      els.tickSlider.value = String(state.frameIdx);
      renderCurrentFrame();
    }
  }
  requestAnimationFrame(rafLoop);
}

decodeFramesPayload()
  .then(() => {
    selectMatch(0);
    requestAnimationFrame(rafLoop);
  })
  .catch((err) => {
    els.bannerTitle.textContent = "回放解码失败（需支持原生 DecompressionStream 的现代浏览器）";
    els.bannerDesc.textContent = String(err);
  });
</script>
</body>
</html>
"""


def default_output_paths() -> list[Path]:
    outs: list[Path] = []
    for env_key in ("CANVAS_ARTIFACT_DIR", "CANVAS_TASK_ARTIFACTS"):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = Path(val) / "evo-rs-rcl5-viewer.html"
            if p not in outs:
                outs.append(p)
    main_out = MAIN_DATA_DIR / "evo-rs-rcl5-viewer.html"
    if main_out not in outs:
        outs.append(main_out)
    return outs


def resolve_binary(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(REPO_EVO_RS / "target/release/evo-rs")
    env_td = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if env_td:
        candidates.append(Path(env_td) / "release/evo-rs")
    for cfg_root in [os.environ.get("CARGO_HOME", ""), str(Path.home() / ".cargo")]:
        if not cfg_root:
            continue
        cfg = Path(cfg_root) / "config.toml"
        if cfg.is_file():
            m = re.search(r'^\s*target-dir\s*=\s*"([^"]+)"', cfg.read_text(encoding="utf-8", errors="ignore"), re.M)
            if m:
                candidates.append(Path(m.group(1)).expanduser() / "release/evo-rs")
    candidates.append(Path.home() / ".cache/cargo-target/release/evo-rs")
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"evo-rs release binary not found (searched {[str(c) for c in candidates]})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build single-file evo-rs 2D multi-room replay viewer HTML.")
    parser.add_argument("--bin", dest="bin_path", default=None, help="Path to compiled evo-rs release binary")
    parser.add_argument("--weights-dir", default=None, help="Directory containing weight JSON files")
    parser.add_argument("--ticks", type=int, default=50000)
    parser.add_argument("--sample-every", type=int, default=50)
    parser.add_argument("--out", action="append", default=[], help="Output HTML path (repeatable)")
    args = parser.parse_args()

    try:
        bin_path = resolve_binary(args.bin_path)
    except FileNotFoundError as exc:
        print(f"error: {exc}; build release first", file=sys.stderr)
        return 1
    print(f"[viewer] using binary: {bin_path}")

    weights_dir = Path(args.weights_dir) if args.weights_dir else None
    out_paths = [Path(p) for p in args.out] if args.out else default_output_paths()

    with tempfile.TemporaryDirectory(prefix="evo_rs_replay_") as td:
        tmp_dir = Path(td)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(MATCH_SPECS)) as ex:
            futs = [
                ex.submit(record_one, bin_path, spec, weights_dir, tmp_dir, args.ticks, args.sample_every)
                for spec in MATCH_SPECS
            ]
            matches = [f.result() for f in futs]

    meta_matches = []
    frames_by_match = []
    for m in matches:
        frames_by_match.append(m["frames"])
        meta = {k: v for k, v in m.items() if k != "frames"}
        meta["frameCount"] = len(m["frames"])
        meta_matches.append(meta)

    meta_json = json.dumps({"version": 1, "matches": meta_matches}, ensure_ascii=False, separators=(",", ":"))
    meta_json = meta_json.replace("</", "<\\/")
    frames_raw = json.dumps(frames_by_match, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    frames_gz = gzip.compress(frames_raw, compresslevel=9)
    frames_b64 = base64.b64encode(frames_gz).decode("ascii")
    print(
        f"[viewer] frames raw={len(frames_raw):,} B -> gzip={len(frames_gz):,} B -> b64={len(frames_b64):,} B "
        f"(ratio {len(frames_raw) / max(1, len(frames_gz)):.1f}x)"
    )

    html = HTML_TEMPLATE.replace("__REPLAY_META__", meta_json).replace("__REPLAY_FRAMES_GZ__", frames_b64)
    html_bytes = html.encode("utf-8")
    size_mb = len(html_bytes) / (1024 * 1024)
    print(f"[viewer] packed {len(matches)} matches: {len(html_bytes):,} bytes ({size_mb:.2f} MB)")
    if len(html_bytes) >= MAX_HTML_BYTES:
        raise RuntimeError(f"HTML size {len(html_bytes):,} bytes exceeds limit {MAX_HTML_BYTES:,} bytes")

    for out in out_paths:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(html_bytes)
        print(f"[viewer] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
