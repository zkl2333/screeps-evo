# screeps-evo

> Neuroevolution workbench for a Screeps macro commander neural network running on the `krebs` sandbox.

本项目探索**宏观总指挥神经进化**方案：将 Screeps 的底层打工人执行器与高层决策彻底解耦，让一个纯 JavaScript、零外部依赖的前馈神经网络（v2 默认 `22 → 28 (tanh) → 15`，1,079 权重）在本地 `krebs` Rust 沙盒中通过客观冲级得分自主进化孵化配比、基建节奏与外矿扩张策略。

## 核心设计思路

- **宏观 / 微观解耦与模块化组装**：
  - [`src/planner-v2.js`](src/planner-v2.js)：纯 JS 几何选址（矿点容器、升级容器、仓库、扩展）、`PathFinder` 主干路规划、公路房过滤（避免误激活无矿空房）、跨房防抖导航（防止 `x=0/49`、`y=0/49` 边界来回抖动）与分角色身体构造（预算上限 `1,800`）。
  - [`src/worker-roles.js`](src/worker-roles.js)：主房 4 兵种（`harvester`、`hauler`、`upgrader`、`builder`）纯体力执行器，支持大号坐矿容器、仓库/升级容器存取溢出能量与无工地自动修容器/道路（耐久 `< 50%`）。
  - [`src/remote-workers.js`](src/remote-workers.js)：外矿 3 兵种（`remoteHarvester`、`remoteHauler`、`reserver`）纯体力执行器，无视野安全导航、首次入房自动缓存能量源/控制器坐标、外矿容器建造滞回切换与运回能量记账。
  - [`src/commander-bot.js`](src/commander-bot.js)：每个 tick 将房间状态归一化为 22 维向量（严格保留 v1 索引 `0..12` 语义并将时间特征索引 `11` 固定在 `Game.time / 3000`），经 MLP 前向推理并 `argmax` 选择 15 个宏观动作之一。
  - [`src/checkpoint.js`](src/checkpoint.js)：统一的权重/断点序列化、热启动种群构建与零初始化无损扩维 `widenWeights(weights, oldNet, newNet)`。
- **纯结果导向适应度**：
  - `总分 = 累计控制器进度 + RCL 2 竞速加分 (×2) + RCL 3 竞速加分 (×10) + RCL 4 竞速加分 (×25) + RCL 5 竞速加分 (×60)`。
- **两段式关卡淘汰（Successive Halving）与断点续训**：
  - [`scripts/evolve.mjs`](scripts/evolve.mjs) 支持 `--world 3x3 --ticks 15000 --stage1-ticks 3000 --stage1-keep 8`；晋级个体（跑满完整赛程）排序严格位于淘汰个体之前，并支持 `--warm-start` 自动无损扩维与 `--resume` 无损续训（精确恢复 `rngState` 与代数）。
- **零外部运行时依赖**：仅依赖 Node.js（>= 20）内置模块与本地 `krebs` 沙盒二进制。

## 目录结构

以下为 `screeps-lab` 仓库内 `evo/` 子目录的结构（MIT `LICENSE` 位于仓库根目录 `../LICENSE`）：

```text
evo/
├── config.mjs                       # 环境变量解析、拓扑/动作单一真源、评分与打包组装
├── package.json                     # 标准 npm scripts（含 evolve:v2）
├── src/
│   ├── planner-v2.js                # 几何选址、主干路、公路房过滤与跨房防抖导航
│   ├── worker-roles.js              # 主房 4 兵种纯体力执行器
│   ├── remote-workers.js            # 外矿 3 兵种纯体力执行器
│   ├── commander-bot.js             # 宏观总指挥神经网络运行时（兼容 v1/v2 拓扑）
│   └── checkpoint.js                # 权重/断点读写、热启动、无损扩维与参考前向推理
├── scripts/
│   ├── evolve.mjs                   # 两段式并行进化训练（支持 3x3、热启动与续训）
│   ├── export-bot.mjs               # 导出可直接运行的单文件 dist/main.js
│   ├── run-baseline.mjs             # 运行外部对照 Bot（需通过 --bot 或 BASELINE_BOT 指定）
│   ├── record-replays.mjs           # 录制 50×50 房间 2D 回放数据（支持 --world/--ticks）
│   └── build-report.mjs             # 构建零外部 CDN 的离线单文件 report.html
├── checkpoints/
│   ├── v1-shortrun-gen21.json       # v1 短局（3,000 tick）第 21 代冠军权重归档
│   └── v2-longrun-gen19.json        # v2 长局（3x3, 15,000 tick）第 19 代冠军权重归档
├── data/
│   ├── evolution.json               # 最新进化实验日志与冠军权重
│   └── baseline.json                # 规则型长跑参考 Bot 的匿名公开数值对照（3,000 tick 口径）
├── replays/
│   ├── index.json                   # 相对路径回放索引
│   └── *.json                       # 4 场真实录制的 krebs 房间回放
├── test/
│   └── evo.test.mjs                 # Node 原生单元测试（node:test）
└── report.html                      # 离线交互式进化曲线与 2D 动画回放画布
```

## 环境准备

1. **Node.js**：推荐 Node.js `>= 20`（无需执行 `npm install`，零外部依赖）。
2. **`krebs` 沙盒**：优先读取环境变量 `KREBS_BIN`，其次按序检查 `../../krebs/target/fast/release/krebs`（`screeps-lab/evo` 合仓平级结构）与 `../krebs/target/fast/release/krebs`（旧平级结构），最后回退到 `PATH` 中的 `krebs`。

```bash
export KREBS_BIN=/path/to/krebs
```

## 快速开始

```bash
# 1. 运行单元测试（含逆向反例不变量）
npm test

# 2. 启动 v2 长局进化训练（从 v1 冠军无损扩维热启动，3x3 世界 15,000 tick）
npm run evolve:v2

# 3. 导出独立单文件 Bot（自动读取权重拓扑与 maxTicks，record=false）
node scripts/export-bot.mjs --input checkpoints/v2-longrun-gen19.json --out dist/main.js --ticks 15000

# 4. 重新录制回放并构建离线 report.html
node scripts/record-replays.mjs --world 3x3 --ticks 15000 --sample-every 50
npm run report
```

## v2 首轮长局实测战绩（`3x3` · `15,000 tick` · 两段式淘汰）

- **训练配置**：`22 → 28 (tanh) → 15`（1,079 权重），由 [`checkpoints/v1-shortrun-gen21.json`](checkpoints/v1-shortrun-gen21.json) 无损扩维热启动；20 代 × 24 个体 × 2 训练图（`stage1Ticks=3000` → Top 8 跑满 `15,000 tick`），共 **1,281 局真实沙盒评估**（含 1 局盲测），**0 运行报错**，总耗时 `1,460.37s`。
- **关键结果（第 19 代全局最强个体，归档于 [`checkpoints/v2-longrun-gen19.json`](checkpoints/v2-longrun-gen19.json)）**：

| 地图种子 | 终态 RCL | 累计控制器进度 | RCL 2 到达 | RCL 3 到达 | RCL 4 / 5 | 扩展 / 容器 / 道路 / 仓库 / 外矿 | 报错 | 总分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练图 1 · Seed 3（`swampRatio=0.0704`） | RCL 2 | 37,667 | 599 tick | 未达成 | — / — | 0 / 0 / 0 / 0 / 0 | 0 | 66,469 |
| 训练图 2 · Seed 2（`swampRatio=0.0160`） | **RCL 3** | **55,785** | 537 tick | **12,799 tick** | — / — | 0 / 0 / 0 / 0 / 0 | 0 | **106,721** |
| 盲测图 · Seed 11（`swampRatio=0.0144`） | **RCL 3** | **62,249** | 588 tick | **10,662 tick** | — / — | 0 / 0 / 0 / 0 / 0 | 0 | **134,453** |

- **进化观察与后续方向**：
  - 热启动第 1 代训练最高 `66,798`（未达 RCL 3），第 10 代首次突破 RCL 3（`78,025`，`13,844 tick`），第 19 代升至 **`86,595`**（`12,799 tick`），并在从未见过的盲测图 Seed 11 上取得 **`10,662 tick` 升 RCL 3、累计进度 `62,249`**。
  - 由于 v1 热启动基因已深陷「零扩展纯 `harvester + upgrader`」局部最优盆地，且 `stage1Ticks=3000` 筛选偏重早期冲刺，首轮 20 代尚未自发跃迁至建容器/修路/开外矿分支（全部新增动作 `8..14` 已通过真实 `krebs` `3x3` 压力冒烟并确认外矿能量运回与 0 报错）。后续可通过更长 Stage 1 窗口（如 `6,000`–`8,000 tick`）、从白板/混合种群重训或提高探索率突破基建盆地、进一步冲刺 RCL 4～5。

## v1 短局归档基线（`1x1` · `3,000 tick`）

v1 第 21 代冠军权重完整保留于 [`checkpoints/v1-shortrun-gen21.json`](checkpoints/v1-shortrun-gen21.json)（`13 → 16 → 8`，360 权重）：

| 地图种子 | 终态 RCL | 累计控制器进度 | RCL 2 到达 | 扩展数 | 总分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练图 1 · Seed 3 | RCL 2 | 13,524 | 528 tick | 0 | 18,468 |
| 训练图 2 · Seed 2 | RCL 2 | 5,740 | 535 tick | 0 | 10,670 |
| 盲测图 · Seed 11 | RCL 2 | 9,267 | 507 tick | 0 | 14,253 |

## 许可证

本仓库基于 [MIT License](../LICENSE) 开源。
