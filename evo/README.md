# screeps-evo

> Neuroevolution workbench for a Screeps macro commander neural network running on the `krebs` sandbox.

本项目探索**宏观总指挥神经进化**方案：让一个纯 JavaScript、零第三方运行时依赖的前馈神经网络在本地 `krebs` Rust 沙盒中，通过客观冲级得分自主进化孵化、基建与外矿扩张策略。**v3-step1** 在保留宏观 MLP（`22 → 28 (tanh) → 15`，1,079 权重）的同时，在扁平权重尾部追加 **22 个连续策略基因**（合计 **1,101** 个 [-6, 6] 进化基因位），拆除 v2 的 5 道人工枷锁，且不向 AI 喂入任何人工最优答案。

## 核心设计思路（v3-step1）

- **扁平基因组 + 纯函数解码（向后兼容）**：
  - `weights = [...mlpWeights, ...strategyGenes]`，策略基因与 MLP 权重共用同一套随机初始化、均匀交叉与高斯截断变异算子。
  - [`src/genome.js`](src/genome.js) 提供纯函数 `decodeGenome(weights, netSpec)` 与通用身体构造器 `buildBodyFromRecipe(role, availableBudget, recipe)`：所有偏置经 `tanh` 映射到 `[-1, 1]`、预算比例经 `sigmoid` 映射到 `[0.35, 1.0]`，基因值 `0` 对应中性中心点，不写死“8 扩展”等魔法答案。
  - 当传入权重长度恰为 `netWeightCount(netSpec)`（如 `v1-shortrun-gen21.json`、`v2-longrun-gen19.json`）时自动补零策略基因；[`src/checkpoint.js`](src/checkpoint.js) 同步支持加载含策略基因的归档。
- **4 组开放原语（零人工策略答案）**：
  1. **连续身体配方与抢孵预算**：`harvester` / `remoteHarvester` 可演化出 `0-CARRY` 纯 `WORK+MOVE` 掉地体（WORK 上限 6 贴合单矿吞吐），`upgrader` 可演化 `1-MOVE` 高 `WORK` 重装体，`hauler` / `remoteHauler` 连续覆盖 `1C:1M`～`2C:1M` 配比；任何 `>=200` 能量预算下硬护栏保证 `1 <= 部件数 <= 50`、造价不超预算、`MOVE>=1`、功能部件下限。
  2. **4 维空间引力 + 防堵死护栏**（[`src/placement.js`](src/placement.js)）：删除矿坑 `3x3` 与控制器 `3x3` 扩展禁区，按 `wSpawn*(-distSpawn) + wSource*(-distNearestSource) + wCtrl*(-distCtrl) + wExit*(-distActiveExit) + wParity*parityMatch` 打分；全图 BFS 护栏确保放置扩展/容器后母巢与各矿坑仍保留原有可达邻格（至少 2 个或原有全部）、不封死唯一走廊、不侵入出口前 2 格。
  3. **坐矿直充 / 0 容器掉地 / 直投升级区 / 窄矿口让位**：采矿兵 `range<=1` 持续坐矿，邻格未满母巢/扩展顺手直充，其余掉在脚下或入脚下容器；外矿容器改为独立基因开关且**绝不中断坐矿去强修容器**；搬运按量/距离/认领数去拥挤，并按基因偏好决定先喂扩展还是直投控制器 `range<=3` / 邻近升级兵；当矿口满且新兵多 `>=2 WORK` 且已到 `range<=2` 时旧小兵**单向降级为 `upgrader`**，绝不回切震荡。开局 `hauler===0` 时触发保底 CARRY/互保送能，杜绝断代饿死。
  4. **基建定额封顶与按缺口外矿**：`maxExtRatio` 连续控制 RCL 扩展配额封顶比例（可 0 个也可全满），主房矿容器、外矿容器与主干路各有独立基因开关；外矿允许 RCL 1/2 极早激活，`remoteHarvester` 按目标矿源 `WORK` 缺口（未知房先派 1 名探路兵）、`remoteHauler` 按地面/容器积压与在途容量缺口、`reserver` 按剩余预定时间最短（`energyAvail>=650`）派兵，废除 `remoteSpawnCursor % remotes.length` 盲轮询。
- **多地形白板与防早筛误杀**：
  - 训练集 3 张地形迥异 `3x3` 种子：`Seed 3`（单矿主房、控制器东南）、`Seed 2`（双矿分散主房）、`Seed 7`（单矿偏南、沼泽 `4.12%`、邻房双 2 矿布局）；盲测集 `Seed 11`（与 v2 纵向同图对照）+ `Seed 19`（训练全程零触碰的第二盲测图）。
  - 默认从随机白板起跑（不 `--warm-start`），`pop=20, gens=16, workers=8`，单局 `10,000 tick`，第 1 关 `stage1Ticks=3,500`、晋级 `Top 6` 跑满全程。Stage 1 排序分仅温和附加已运回外矿能量（`score + min(5000, 1.5*remoteEnergyDelivered)`）防早筛误杀；**Stage 2 严格保持原 `computeScore` 纯结果公式**，晋级个体排序严格位于淘汰个体之前，进化结束后额外补测 `Seed 11` 的 `15,000 tick` 与 `Seed 19` 的 `10,000 tick`。
  - 所有 Bot 运行时 `evo/src/*.js` 与 `evo/config.mjs` 均保持 `< 500` 行。
- **零外部运行时依赖**：仅依赖 Node.js（>= 20）内置模块与本地 `krebs` 沙盒二进制。

## 目录结构

以下为 `screeps-lab` 仓库内 `evo/` 子目录的结构（MIT `LICENSE` 位于仓库根目录 `../LICENSE`）：

```text
evo/
├── config.mjs                       # 环境变量解析、拓扑/动作单一真源、评分与打包组装
├── package.json                     # 标准 npm scripts（含 evolve:v2）
├── src/
│   ├── genome.js                    # v3 22 维连续策略基因解码、通用身体构造与让位/保底原语
│   ├── placement.js                 # 连续落点引力、全图 BFS 防堵死护栏与缺口外矿选择
│   ├── planner-v2.js                # 容器/仓库几何选址、主干路、公路房过滤与跨房防抖导航
│   ├── worker-roles.js              # 主房 4 兵种执行器（直充/掉地/互保/让位）
│   ├── remote-workers.js            # 外矿 3 兵种执行器（可选容器、掉地外矿与搬运）
│   ├── commander-bot.js             # 宏观总指挥运行时（MLP 22->28->15 + 策略基因调度）
│   └── checkpoint.js                # 权重/断点读写、热启动、无损扩维与参考前向推理
├── scripts/
│   ├── evolve.mjs                   # 两段式并行进化训练（支持 3x3、热启动与续训）
│   ├── export-bot.mjs               # 导出可直接运行的单文件 dist/main.js
│   ├── run-baseline.mjs             # 运行外部对照 Bot（需通过 --bot 或 BASELINE_BOT 指定）
│   ├── record-replays.mjs           # 录制 50×50 房间 2D 回放数据（含逐场 errors 校验）
│   ├── run-v3-benchmarks.mjs        # 从基线提交取历史 v2 源码做同图串行对照与人类标尺归档
│   └── build-report.mjs             # 构建零外部 CDN 的离线单文件 report.html（含冠军解码卡）
├── checkpoints/
│   ├── v1-shortrun-gen21.json       # v1 短局（3,000 tick）第 21 代冠军权重归档
│   ├── v2-longrun-gen19.json        # v2 长局（3x3, 15,000 tick）第 19 代冠军权重归档
│   └── v3-step1-champion.json       # v3-step1 纯白板第 16 代全局最强（含 22 策略基因与解码摘要）
├── data/
│   ├── evolution.json               # 最新进化实验日志与冠军权重
│   └── baseline.json                # 规则型长跑参考 Bot 的匿名公开数值对照（3,000 tick 口径）
├── replays/
│   ├── index.json                   # 相对路径回放索引
│   └── *.json                       # 4 场真实录制的 krebs 房间回放
├── test/
│   ├── evo.test.mjs                 # v1/v2 兼容与计分单元测试（node:test）
│   └── v3-step1.test.mjs            # v3 三道逆向反例先败后通单测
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

# 2. 启动 v3-step1 纯白板进化（3 训练图，10,000 tick，Stage1 3,500 tick）
npm run evolve:v3

# 复现 v2 与 v3 在盲测 Seed 11 的 10,000 / 15,000 tick 串行对照
npm run benchmarks:v3

# 3. 导出独立单文件 Bot（自动读取权重拓扑与 maxTicks，record=false）
node scripts/export-bot.mjs --input checkpoints/v2-longrun-gen19.json --out dist/main.js --ticks 15000

# 4. 重新录制回放并构建离线 report.html
node scripts/record-replays.mjs --world 3x3 --ticks 15000 --sample-every 50
npm run report
```

## v3-step1 实测战报（纯白板 · 3 训练图 · 双盲测 · 真实 `krebs`）

### 1. 实验口径与总览

- **起跑与超参**：纯随机白板起步（`warmStartFrom: null`，绝不从 v1/v2 热启动），`rngSeed=20261224`，`pop=20`、`gens=16`、`elites=4`、`immigrants=2`、`workers=8`。拓扑 `22 → 28 (tanh) → 15`（1,079 MLP 权重）+ 22 连续策略基因 = **1,101** 个 `[-6, 6]` 基因位。
- **地图与赛程**：训练集 `Seed 3 / Seed 2 / Seed 7`；默认单局 `10,000 tick`，Stage 1 全员跑 `3,500 tick`（排序分 `score + min(5000, 1.5*remoteEnergyDelivered)`）晋级 Top 6 跑满 `10,000 tick`（Stage 2 严格使用未改动的 `computeScore`）。进化完全结束后才首次运行盲测 `Seed 11`（10k、15k）与新盲测 `Seed 19`（10k）。
- **运行总量**：共 **1,251 局**真实 `krebs` 对局，`totalErrors = 0`（终考与全部回放同样 `errors = 0`），总墙钟 **`934.3s`（15 分 34 秒）**，符合 12～18 分钟小步快跑窗口。归档：[`checkpoints/v3-step1-champion.json`](checkpoints/v3-step1-champion.json)（含解码策略与样本身体），完整日志 `data/evolution.json`，串行基线复跑 `data/v3-step1-benchmarks.json`，离线画布 `report.html`。
- **进化曲线**：训练期当代最高均分从第 1 代 `21,358`（累计进度 `6,153`）升至第 16 代训练评估时的 `42,861.67`（累计进度 `23,689`）；关键跃迁在第 6 代（`31,927`）、第 9 代（`35,725`）、第 11 代（`38,349`）和第 15 代（`42,351`）。训练图平均 RCL 2 到达时间为 **`413.7 tick`**（最快 `Seed 7` 为 `326 tick`）。
- **R1 复审修复后的同权重重评口径**：修复外矿选址 TDZ、外矿容器护栏与 `0-WORK` 搬运捡取边界后，未重跑 `evolve.mjs`，而是用最新运行时在原权重上重跑终态评估并刷新 `best` / `gen1Typical` / 冠军存档 `metrics` 与本页表格（`meta.postReviewRefresh` 有标记，训练曲线 `history` 与训练期 `1,251` 局总账保留原记录）。重评后冠军训练三图均分为 **`42,735.67`**、平均累计进度 **`23,563`**（较训练时微降 0.3%，R2 速度不变）；`npm test` 已扩至 **27 项全绿**。

### 2. 与 v2 和人类世界纪录对照

盲测 `Seed 11` 同图纵向对照（v2 数值为用 `f14cc42` 历史源码重新串行实跑核验，与 v2 归档完全一致）：

| 选手 / 口径 | 终态 RCL | RCL 2 | RCL 3 | RCL 4 / 5 | 累计控制器进度 | 总分 | 扩展 / 容器 / 道路 / 外矿（运回能量） | 报错 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `evo` v2 冠军 · 10,000t | RCL 2 | 588 | — | — / — | 43,457 | 62,281 | 0 / 0 / 0 / 0（0） | 0 |
| `evo` v2 冠军 · 15,000t | **RCL 3** | 588 | **10,662** | — / — | **62,249** | **134,453** | 0 / 0 / 0 / 0（0） | 0 |
| **`evo` v3-step1 冠军 · 10,000t** | RCL 2 | **497** | — | — / — | 18,228 | 37,234 | 0 / 0 / 0 / 0（0） | 0 |
| **`evo` v3-step1 冠军 · 15,000t** | RCL 2 | **497** | — | — / — | 28,266 | 57,272 | 0 / 0 / 0 / 0（0） | 0 |
| 人类 RCL 5 世界纪录标尺* | **RCL 5** | 578 | **2,081** | **4,143 / 8,918** | **585,200** | — | — | — |

\* 人类世界纪录是异图竞速参考标尺（非 `Seed 11` 实跑），用于对照里程碑速度标尺。

其余地图上的冠军表现：

| 地图 | 角色 | 赛程 | 终态 RCL | RCL 2 | 累计进度 | 总分 | 扩展 / 容器 / 外矿 | 报错 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `Seed 3` | 训练图 | 10,000t | RCL 2 | 519 | 19,067 | 38,029 | 0 / 0 / 0 | 0 |
| `Seed 2` | 训练图 | 10,000t | RCL 2 | 396 | 23,035 | 42,243 | 0 / 0 / 0 | 0 |
| `Seed 7` | 训练图 | 10,000t | RCL 2 | **326** | 28,587 | 47,935 | 0 / 0 / 0 | 0 |
| `Seed 19` | 第二盲测图（训练零触碰） | 10,000t | RCL 2 | 584 | 12,632 | 31,464 | 0 / 0 / 0 | 0 |

**如实结论**：
- **突破点**：拆枷锁后的前 500 tick 爆发力显著提升——盲测 `Seed 11` RCL 2 仅 `497 tick`（比 v2 的 `588` 快 `91 tick`，也快于人类异图标尺 `578`），训练图平均 RCL 2 仅 `413.7 tick`（`Seed 7` 甚至 `326 tick`）。这说明早孵化与廉价低预算身体自由度确实打开了开局上限。
- **未追上部分**：v3-step1 冠军未能在 10k/15k 内升到 RCL 3，15k 累计进度 `28,266` 仅为 v2（`62,249`）的 `45.4%`；距人类 `RCL 3 = 2,081 / RCL 5 = 8,918` 仍有数量级差距。它不是基建/外矿完全跑不通（前置物理压测已验证外矿 10k 可运回 2.3～3.5 万能量），而是最终胜出的 MLP **策略表达坍缩**。

### 3. 冠军到底进化出了什么策略？（基因解码 + 回放交叉验证）

- **身体基因：进化出了纯 `0-CARRY` 采矿体，但最终 MLP 没有用它**：
  - `harvester` 配比 `workBias=0.850, carryBias=-0.697, moveBias=-0.221`，预算比例 `0.579`：在 `200/300/550/800/1300/1800` 预算下分别构造出 `1W0C1M(150)` / `1W0C1M(150)` / `2W0C2M(300)` / `3W0C3M(450)` / `5W0C4M(700)` / `6W0C4M(800)`，确为纯 `WORK+MOVE` 掉地体；`remoteHarvester` 预算比例更高（`0.727`），同样为 `0C` 坐矿体（如 800 预算 `4W0C3M`）。
  - 然而 `Seed 11` 全场 `roleCounts.harvester = 0`（回放从 tick 500 起 `harvester` 人数即为 `0`），MLP 几乎不选 `action 1/5/12`。
- **真正被执行的策略是“零专职矿工、超轻量 hauler + upgrader 自采自升 + 爆量孵化”**：
  - `upgrader` 基因：`workBias=-0.583, carryBias=0.526, moveBias=0.688`（偏高机动轻体），预算比例 `0.579`。虽然在 1,800 预算下理论可造 `4W3C9M`，但因为 MLP 在房间能量刚回到 ~200 时就反复点 `action 3`，`Seed 11` 15k 回放里的 **76 次 upgrader 孵化全部是造价 `200` 的 `1W1C1M`**（合计 `15,200` 能量）；**13 次 hauler 也全部是造价 `100` 的 `1C1M`**（合计 `1,300` 能量）。
  - 动作分布：`Seed 11` 10k 中 `action 3` 被选中 **`9,230 / 10,000` tick**，`actionTicks[7]`（放扩展）与 `actionTicks[11..14]`（外矿与预定）均为 **`0`**。所以尽管基因组里三个基建开关全为 `true`、扩展封顶比例 `maxExtRatio=0.457`（RCL2 理论上限 `round(5*0.457)=2` 个），实际一局建成 **0 扩展、0 容器、0 主干路、0 外矿**。
- **扩展落点引力解码**（虽未被本局 MLP 触发）：`wSpawn=+0.963`（强烈向母巢靠拢）、`wSource=-0.314`（负权重反而偏好离矿稍远）、`wCtrl=+0.197`、`wExit=-0.003`（近中性）、`wParity=+0.240`，整体偏“母巢邻域安全圈”而非贴矿。外矿容器、主房矿容器、主干路开关基因均为 `true`。

### 4. 从回放看到的下一小步瓶颈（Step 2 候选方向）

1. **单动作 `argmax` 吸引子锁死（最核心）**：MLP 坍缩到 `action 3`（~90% tick 选它），把在更早年份演化出的 `0-CARRY` 采矿体、贴矿/外矿自由度全部“关进抽屉”。下一棒可在**不改 Stage 2 纯结果计分公式**的前提下，改进宏观动作探索/动作熵多样性或交叉变异的邻域保持，避免单一动作先验吞掉其他动作通道。
2. **零扩展下的固定阈值退化**：房间能量上限因 `0` 扩展恒为 `300`，而搬运逻辑中固定的低能保护线 `homeEnergyAvailable < 350` 永远为真，使 `preferUpgrade`（`upgradeDeliveryBias=0.197` 本来已越过 `0.15` 门槛）永远关闭，搬运兵只回填母巢以维持不停刷兵，升级兵只能在矿坑与控制器之间频繁往返、平均携带能量仅约 `29.5`。下一棒应把这类生存阈值改为相对房间容量/母巢状态的连续量，并观察是否自然涌现出“少量扩展保容量 vs 全 `0` 扩展”的真正选择压力。
3. **`1W` 超小体周转吞吐天花板**：`1W1C1M` 仅 `1 WORK`（2 能量/tick 采集）与 `1 CARRY`（50 容量），扣除往返、采集装满与 ~9 个并发 creep 的寿命补充成本后，净灌入控制器的功率只够维持 `~2 energy/tick` 量级（15k 累计进度从 2k 的 `2,270` 线性爬到 `28,266`）。此外原 `computeScore` 中 RCL 2 竞速奖励在 10k 窗口约占冠军总分 `51.0%`（`19,006 / 37,234`），纯结果公式按任务要求本轮保持不变，但纯白板下它强化了“早熟 R2 后快速坍缩刷小兵”的局部最优；后续可通过动作探索与更长程多样性保持寻找 RCL 3～5 的跳迁。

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
