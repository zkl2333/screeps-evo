# screeps-evo

> Neuroevolution workbench for a Screeps macro commander neural network running on the `krebs` sandbox.

本项目探索**宏观总指挥神经进化**方案：将 Screeps 的底层打工人执行器与高层决策彻底解耦，让一个纯 JavaScript、零外部依赖的前馈神经网络（默认 `13 → 16 (tanh) → 8`）从随机白板出发，仅凭客观冲级得分，在本地 `krebs` Rust 沙盒中自主进化孵化配比、兵种顺序与扩展节奏。

## 核心设计思路

- **宏观 / 微观解耦**：
  - [`src/worker-roles.js`](src/worker-roles.js)：固定 4 兵种（`harvester`、`hauler`、`upgrader`、`builder`）纯体力执行器，不包含孵化规则或人数上限。
  - [`src/commander-bot.js`](src/commander-bot.js)：每个 tick 将房间状态归一化为 13 维向量，经 MLP 前向推理并 `argmax` 选择 8 个宏观动作之一（待命、孵化 4 种小号兵、孵化大号采矿兵 / 升级兵、放置 1 个扩展工地）。
- **纯结果导向适应度**：
  - 仅按客观进度计分：`总分 = 累计控制器进度 + RCL 2 竞速加分 + RCL 3 竞速加分`（无人工兵种奖励或阶段引导分）。
  - RCL 升级阈值对齐官方规则：RCL 1→2 需 `200`，RCL 2→3 需 `45,000`，RCL 3→4 需 `135,000`。
- **可无损扩维与断点续训**：
  - [`src/checkpoint.js`](src/checkpoint.js) 提供统一的权重 / 种群断点序列化、热启动种群构建（保留原始精英 + 小幅扰动 + 随机新血），以及零初始化无损扩维 `widenWeights(weights, oldNet, newNet)`——扩容输入、隐藏或输出维度后，对任意相同输入，原有输出通道的 logits 与原网络逐位一致。
- **零外部运行时依赖**：仅依赖 Node.js（>= 20）内置模块与本地 `krebs` 沙盒二进制。

## 目录结构

```text
screeps-evo/
├── config.mjs                       # 环境变量解析、地图种子、拓扑与遗传算子、单文件打包
├── package.json                     # 标准 npm scripts（零运行时外部依赖）
├── LICENSE                          # MIT License (Copyright 2026 zkl2333)
├── src/
│   ├── worker-roles.js              # 固定 4 兵种纯体力执行器
│   ├── commander-bot.js             # 宏观总指挥神经网络运行时
│   └── checkpoint.js                # 权重/断点读写、热启动、无损扩维与参考前向推理
├── scripts/
│   ├── evolve.mjs                   # 多进程并行进化训练（支持热启动与断点续训）
│   ├── export-bot.mjs               # 导出可直接运行的单文件 dist/main.js
│   ├── run-baseline.mjs             # 运行外部对照 Bot（需通过 --bot 或 BASELINE_BOT 指定）
│   ├── record-replays.mjs           # 录制 50×50 房间 2D 回放数据
│   └── build-report.mjs             # 构建零外部 CDN 的离线单文件 report.html
├── checkpoints/
│   └── v1-shortrun-gen21.json       # v1 短局（3,000 tick）第 21 代冠军权重归档
├── data/
│   ├── evolution.json               # v1 完整 25 代进化实验日志与冠军权重
│   └── baseline.json                # 规则型长跑参考 Bot 的匿名公开数值对照
├── replays/
│   ├── index.json                   # 相对路径回放索引
│   └── *.json                       # 4 场真实录制的 krebs 房间回放（每 10 tick 采样）
├── test/
│   └── evo.test.mjs                 # Node 原生单元测试（node:test）
└── report.html                      # 离线交互式进化曲线与 2D 动画回放画布
```

## 环境准备

1. **Node.js**：推荐 Node.js `>= 20`（无需执行 `npm install`，零外部依赖）。
2. **`krebs` 沙盒**：需要可用的开源 `krebs` 可执行文件。[`config.mjs`](config.mjs) 的解析顺序为：
   - 优先使用环境变量 `KREBS_BIN`；
   - 若未设置且相对路径 `../krebs/target/fast/release/krebs` 存在，则自动选用；
   - 否则回退到 `PATH` 中的 `krebs`。

```bash
export KREBS_BIN=/path/to/krebs
```

## 快速开始

### 1. 运行单元测试

```bash
npm test
```

### 2. 从归档权重导出独立 `main.js`

```bash
npm run export-bot
# 自定义输入权重、输出路径与目标 tick 上限
node scripts/export-bot.mjs --input checkpoints/v1-shortrun-gen21.json --out dist/main.js --ticks 3000
```

导出脚本会生成关闭录像开关（`record: false`）的单文件 Screeps 脚本，并在写盘前使用 `vm.Script` 校验语法。

### 3. 启动进化训练（支持热启动与断点续训）

```bash
# 默认配置：25 代 × 24 个体 × 3,000 tick
npm run evolve

# 从 v1 冠军权重热启动（如目标拓扑更宽会自动无损扩维）
node scripts/evolve.mjs \
  --warm-start checkpoints/v1-shortrun-gen21.json \
  --gens 10 --pop 16 --ticks 3000 --workers 4 \
  --out data/evolution-warm.json \
  --checkpoint-out data/checkpoint-latest.json

# 从完整种群断点无损续训到第 20 代
node scripts/evolve.mjs \
  --resume data/checkpoint-latest.json \
  --gens 20 \
  --out data/evolution-warm.json \
  --checkpoint-out data/checkpoint-latest.json
```

支持的 CLI 参数：`--gens`、`--pop`、`--ticks`、`--workers`、`--seed`、`--out`、`--checkpoint-out`、`--resume <file>`、`--warm-start <file>`。

### 4. 运行外部对照 Bot（可选）

`scripts/run-baseline.mjs` 不内置任何默认 Bot 路径，必须显式传入 `--bot <path>` 或设置环境变量 `BASELINE_BOT`；写入 `data/baseline.json` 时仅记录匿名标签 `botLabel`，不会保存本机绝对路径。

```bash
node scripts/run-baseline.mjs --bot /path/to/your-bot/main.js --label "reference-rule-bot"
```

### 5. 录制回放并生成离线报告

```bash
# 重新录制 4 场关键代数回放（写入相对路径索引 replays/index.json）
npm run replay

# 生成零外部 CDN 的单文件 report.html（data/baseline.json 缺失时自动隐藏对照基准）
npm run report
```

## v1 实测战绩

第一版短局实验（25 代 × 24 个体 × 2 张训练图 = 1,200 局训练 + 1 局盲测，单局 `3,000 tick`，总耗时 `437.94s`，0 报错）在 3 张拓扑完全连通的种子地图上取得如下真实结果。

**地图种子（地形分类遵循：城墙=`rampart`、建筑墙壁=`constructedWall`、自然地形墙称「天然墙壁」）：**

- 训练图 1（`Seed 3`，开阔平原）：天然墙壁 475 / 沼泽 90 / 平地 1935
- 训练图 2（`Seed 2`，沼泽泥泞）：天然墙壁 721 / 沼泽 421 / 平地 1358
- 盲测图（`Seed 11`，重墙迷宫，未参与训练）：天然墙壁 1330 / 沼泽 48 / 平地 1122

**v1 第 21 代最强个体（归档于 `checkpoints/v1-shortrun-gen21.json`）对照数据：**

| 地图种子 | 选手 | 终态 RCL | 累计控制器进度 | RCL 2 到达 | 扩展数 | 终态 creep | 总分（含竞速） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练图 1 · Seed 3 | AI 最强代 (G21) | RCL 2 | 13,524 | 528 tick | 0 | 12 | 18,468 |
| 训练图 1 · Seed 3 | 规则型长跑参考 Bot | RCL 2 | 2,979 | 已达（未打印） | 5 | 24 | 2,979 |
| 训练图 1 · Seed 3 | 第 1 代典型个体 (#15/24) | RCL 2 | 7,696 | 1,990 tick | 0 | 38 | 9,716 |
| 训练图 2 · Seed 2 | AI 最强代 (G21) | RCL 2 | 5,740 | 535 tick | 0 | 9 | 10,670 |
| 训练图 2 · Seed 2 | 规则型长跑参考 Bot | RCL 2 | 2,600 | 已达（未打印） | 4 | 17 | 2,600 |
| 训练图 2 · Seed 2 | 第 1 代典型个体 (#15/24) | RCL 1 | 0 | 未达成 | 0 | 14 | 0 |
| 盲测图 · Seed 11 | AI 最强代 (G21) | RCL 2 | 9,267 | 507 tick | 0 | 9 | 14,253 |
| 盲测图 · Seed 11 | 规则型长跑参考 Bot | RCL 2 | 2,763 | 已达（未打印） | 5 | 21 | 2,763 |

- **显著结论**：仅靠纯结果打分，AI 从第 1 代最高 `10,790` 分进化至第 21 代训练均分 `14,569` 分（累计控制器进度均值 `9,632`，为规则型长跑参考 Bot 均值 `2,789.5` 的 3.45 倍）；在从未见过的重墙迷宫盲测图上同样达到 `507 tick` 升 RCL 2、`9,267` 累计进度。
- **典型局限（短视局部最优）**：由于单局仅 `3,000 tick`，AI 自发悟出了「早冲纯 `upgrader`、不建扩展」的极端短跑策略，尚未触及 `RCL 3`（需要 `45,000` 升级进度）与高能容经济循环。

> 注：`data/baseline.json` 中规则型长跑参考 Bot 为严格串行单跑的匿名参考数值；因其控制台未打印精确 RCL 2 升级 tick，总分列仅计入精确终态累计控制器进度。对比核心能力时请以「累计控制器进度」列为准。

## 后续演进路线

1. **拉长赛程突破 RCL 3**：将单局评估窗口扩展至 `10,000–20,000 tick` 或引入课程学习（先短局热启动再逐步拉长），倒逼网络学会放置扩展、孵化大号身体与维持能量运输链。
2. **无损扩维引入更多观测与动作**：利用 `widenWeights` 在保留既有策略的基础上扩展输入特征（如能量源开采槽位饱和度、creep 剩余寿命、容器/掉落分布）与宏观动作（修建容器/道路、修复建筑墙壁与城墙）。
3. **多地形泛化与对抗评测**：扩大训练种子池并引入更严格的盲测集，探索防守、多房间扩张与跨策略自博弈。
4. **更丰富的搜索算法**：在保留简单可复现基线的同时，对比 CMA-ES / OpenAI-ES 与当前精英遗传算法在长程稀疏奖励下的样本效率。

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
