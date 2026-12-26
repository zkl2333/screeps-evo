# screeps-lab

Screeps 游戏 AI 统一实验仓库（单仓多实验）。仓库包含四条递进实验支线：纯 Rust 免 V8 直连 `krebs` 引擎的零角色连续微操神经进化现役主线（`evo-rs/`）、Node.js + V8 零角色神经进化原型（`evo-v4/`）、宏观总指挥神经进化基线（`evo/`）与端到端模仿学习/强化学习对照基线（`rl/`）。**当前 `rl/` 已作为原子级端到端对照基准正式封存归档（盲测集 `1001..1016` 始终 100% 零触碰未拆封），主探索重心在 `evo-rs/` 的纯 Rust 免 V8 零角色连续微操与公平速通神经进化（相比 Node.js V8 版提速 `15~17x`）。**

## 目录结构

```text
screeps-lab/
├── LICENSE            # MIT License
├── README.md          # 仓库总览与快速开始（本文件）
├── evo-rs/            # 现役主线：纯 Rust 免 V8 直连 krebs 引擎的零角色连续微操神经进化（提速 15~17x）
├── evo-v4/            # 原型基线：零角色标签、连续身体拼装与「1脚+4手」并发神经进化（Node.js + krebs）
├── evo/               # 基线一：宏观总指挥神经进化（15 宏观动作 + 规则化角色执行器）
└── rl/                # 基线二：模仿学习 + 在线强化学习（Rust zero-sim + Python PyTorch，已封存）
```

## 两条路线横向对比

| 维度 | `evo/`（神经进化） | `rl/`（模仿学习 + 强化学习） |
| --- | --- | --- |
| 核心路线 | 宏观指挥神经进化：训练低维前馈神经网络 logits 在物理合法集上做双通道孵化/基建/扩张采样，底层由规则化角色执行器完成微操 | 端到端模仿学习（Behavior Cloning，行为克隆）+ 免 V8 并行在线 PPO（Proximal Policy Optimization，近端策略优化）强化学习：网络直接输出原子操作与目标坐标/建筑选择 |
| 运行与仿真底座 | Node.js（>= 20，零第三方运行时依赖）+ `krebs` 沙盒 | Rust `zero-sim` 仿真桥（免 V8 `gym-pipe` 直连）+ Python PyTorch（支持 Apple MPS 加速） |
| 决策频率与抽象 | 每个 `tick`（游戏逻辑帧）输出 15 个宏观动作之一（如孵化特定兵种、`spawn`（母巢）扩展、容器与道路工地等） | 逐 `tick` 输出多动作头策略分布，含 16 种建筑掩码（如 `rampart`（城墙）、`constructedWall`（建筑墙壁）等）与身体部位自回归拼装 |
| 当前进展 | v3-step3 纯物理执行底座（精确疲劳寻路与缓存、双阶段交通解算、手脚双槽并发、27 维基因）+ 精英直通两段式进化，盲测 Seed 11 白板首次冲上 RCL 3 @7,994t（详见 `evo/README.md` 最新战报） | **已封存归档**：M2 免 V8 在线 PPO 在 Apple M4 MPS 向量化提速 `+21.7%`（`N=16, R=128` 达 `108.8 envSteps/s`）；100 轮（20.48 万步）多图长训在 `val (501..508)` 纯贪心 `8/8` 破 RCL 2、最高均能 `3,801.5`，但单机逐 tick 176 万参数全裸原子动作约 99% 算力耗于底层移动/交互，且出现建造探索死锁（`ent_build_type=0`、放工地数 `0`）。封存期间零源码/权重改动，盲测集 `1001..1016` 保持 100% 冻结未拆封 |
| 许可证 | MIT | MIT |

> 术语约定：本文档对齐 Screeps 官方汉化——`spawn` 译为母巢、`extension` 译为扩展、`storage` 译为仓库、`terminal` 译为终端、`tower` 译为塔、`rampart` 译为城墙、`constructedWall` 译为建筑墙壁；`creep`（游戏单位）、`tick`、`Link`、`Shard` 保留英文。

## 外部依赖：`krebs` 沙盒

各实验路线都依赖外部本地 Rust 沙盒引擎 **`krebs`**（用于确定性房间仿真与基准评测，需单独获取并在其仓库内编译）：

- 期望的平级目录布局为 `<工作区根>/krebs/` 与 `<工作区根>/screeps-lab/`（本仓库克隆到 `screeps-lab` 目录）。
- `evo-rs/` 通过 `./scripts/link-krebs.sh` 创建 `evo-rs/.krebs` 软链接，直接依赖 `krebs` 的 `util`、`pathfinder`、`engine` 三个 Rust crate，**完全免 V8、零外部 crates.io 依赖**。
- `evo/` 与 `evo-v4/` 查找 `krebs` 可执行文件的顺序：
  1. 环境变量 `KREBS_BIN`（推荐显式指定）；
  2. `../../krebs/target/fast/release/krebs`（相对 `evo/` 目录的合仓主目录平级布局）；
  3. `../../../krebs/target/fast/release/krebs`（相对 `evo/` 目录的 worktree 合仓布局）；
  4. `../krebs/target/fast/release/krebs`（相对 `evo/` 目录的旧平级布局）；
  5. 系统 `PATH` 中的 `krebs`。
- `rl/` 编译 Rust `zero-sim` 时通过 `rl/.krebs` 软链接引用 `krebs` 的源码 crate 与预编译 V8（V8 是 JavaScript 引擎，编译后位于 `rl/.krebs/vendor/v8`），运行二进制与录制轨迹路径由 `rl/bridge/paths.py` 动态解析，可用环境变量覆盖。

## 快速开始与测试

### `evo-rs/`：纯 Rust 免 V8 零角色神经进化（现役主线 · 第四～五轮公平速通里程碑）

依赖：Rust 工具链（`cargo`）+ 本地 `krebs` 源码仓库（零 V8 依赖、零外部 crates.io 依赖）。`evo-rs` 将 1,404 维零角色连续微操网络与 `Sep-CMA-ES` 进化器原生迁移至 Rust 并直连 `krebs` 物理与寻路引擎，相比 Node.js V8 版提速 **`15~17x`**，支持零拷贝 COW 内存分支漏斗、三核周期退火 `Sep-CMA-ES`、外科器官移植、`28,000 tick` 中盘基建冲刺保护与 5 桶生态位保种：

```bash
cd evo-rs
./scripts/link-krebs.sh
RUSTFLAGS="-C target-cpu=native" cargo test --release

# 确定性复现公平速通 46,066 tick 冲破 5 级里程碑（种子 5）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- eval \
  --world speedrun --seeds 5 --ticks 50000 --score-mode v5 --threads 1 \
  --weights data/v5-speedrun-r4-50k-6seeds-g40-best-sprint.json

# 确定性复现第五轮多图冲 5 级先锋 E10（种子 5/13/7 分别达 440,268 / 421,818 / 330,153）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- eval \
  --world speedrun --seeds 5,13,7 --ticks 50000 --score-mode v5 \
  --weights data/v5-speedrun-r5-50k-6seeds-g45-best-multi.json
```

- **公平速通赛场（`--world speedrun`，星区腹地双矿主房 + 2 圈 11 间外矿、全图 18~21 颗矿）实证战果**：
  - **公平大图单图 5 级完赛耗时压缩至 `46,066 tick`**：竞速冠军权重（`data/v5-speedrun-r4-50k-6seeds-g40-best-sprint.json`）在种子 5 上达成 `793 tick` 升 2 级、`7,141 tick` 升 3 级、`20,892 tick` 升 4 级、`46,066 tick` 升满 5 级（落盘 JSON 确定性复现 `46,147 tick` 升满 5 级），反超早期 `1x1` 5 矿小图的 `46,836 tick` 纪录；
  - **多图冲 5 级先锋 `E10` 三图齐超 `33 万 ~ 44 万`**：第五轮全精度先锋权重（`data/v5-speedrun-r5-50k-6seeds-g45-best-multi.json`）单套参数在种子 5 达 **`440,268`（`75.2%`，`24,230 tick` 升 4 级）**、种子 13 达 **`421,818`（`72.1%`，`27,354 tick` 升 4 级）**、种子 7 达 **`330,153`（`56.4%`，`32,012 tick` 升 4 级）**；
  - **6 张训练地图全能与盲测泛化同步提升**：第五轮全能冠军（`data/v5-speedrun-r5-50k-6seeds-g45.json`）6 图平均控制器进度突破 **`307,476`**（`6/6` 全图存活，较第四轮 `+6,994`），冻结盲测 11 号图提升至 **`217,579`**（`44,905 tick` 升 4 级，盲测综合得分较第四轮全能冠军 **`+21.0%`**）；竞速冠军在盲测 `11, 19` 双图全活零灭族（盲测 11 号图 `36,100 tick` 升 4 级并建满 20 座扩展，双图均分 `243,097.4`）。
- 完整架构、`--world speedrun` 规则、三核退火 `Sep-CMA-ES` + 外科器官移植 + 5 桶生态位保种、多房间 2D 回放导出与 5 套归档里程碑权重复现命令见 [`evo-rs/README.md`](evo-rs/README.md)。

### `evo-v4/`：零角色连续微操神经进化（Node.js 原型 · 第 40 代里程碑）

依赖：Node.js `>= 20`（零第三方运行时依赖）+ 可执行的 `krebs` 二进制。`evo-v4` 彻底移除工种角色标签与固定兵种模板，由 **1,404 维**连续前馈网络直接驱动每只 `creep` 的移动场、4 个正交手部动作槽、连续身体配比、第 `0 tick` 母巢自主迁址、扩展（`extension`）连续势能场选址、主动丢能补给与母巢残寿续命：

```bash
cd evo-v4
npm test
```

- **第 40 代大种群多图里程碑（`pop=96 × 40 代 × 6 图`，`25,000 tick`，`totalErrors = 0`）**：
  - 6 张训练图（`Seeds 3, 2, 7, 5, 10, 13`）总冠军均分达 **`217,211.5`**（6 图开局母巢全部自主贴矿迁址，单代触发 `9,707` 次母巢续命与 `109,460` 次无腿重工拖车牵引）；
  - 重基建杂交亚军 `#1`（均分 `206,887.3`）在同一套纯连续权重中自主建成至多 **7 座扩展 + 2 座容器（能量容量 `650`）**、批量孵化 **`500 ~ 550` 造价重型工兵（`3W3C2M`、`3W2C2M`）**，单局最快 **`7,880 tick` 升 3 级并推进至 3 级 `68.8%`**；
  - **冻结盲测图（`Seed 11 / 19`，`25,000 tick`）终验**：盲测最高均分达 **`236,575.4`**（精英 `#4`）与 **`235,526.2`**（总冠军 `#0`），较 Phase 3 热启动基座（`38,941.2`）提升 **`6.08` 倍**；`Seed 11` 最快 **`7,424 tick` 冲上 3 级**，且未见地图上自主复现 **2 ~ 4 座扩展建成（`400 ~ 500` 容量）** 与重工孵化。
- 详细架构、三套互补里程碑权重与复现命令见 [`evo-v4/README.md`](evo-v4/README.md)。

### `evo/`：宏观指挥神经进化（v3 基线）

依赖：Node.js `>= 20`（纯 Node 内置模块，`npm test` 无需 `npm install`）+ 可执行的 `krebs` 二进制。

```bash
cd evo

# 单元测试（纯 Node 原生 node:test，无需 krebs）
npm test

# 显式指定 krebs 二进制（若未在平级默认路径）
export KREBS_BIN=/path/to/krebs/target/fast/release/krebs

# 运行 v3-step3 纯白板 Speedrun 进化（默认输出 data/v3-step3-evolution.json，不覆盖历史归档）
npm run evolve

# 默认 v3-step3 四代原运行时盲测对照、回放录制与离线报告（均读取 v3-step3 默认数据）
npm run benchmarks
npm run replays
npm run report

# 导出独立单文件 Bot（默认输出 dist/main.js）
node scripts/export-bot.mjs --input checkpoints/v2-longrun-gen19.json --out dist/main.js --ticks 15000
```

详细说明见 [`evo/README.md`](evo/README.md)。

#### `evo/` v3-step3 最新实验速览（纯物理底座 · 精英直通两段式 · 真实 `krebs`）

`v3-step3` 保持 `22→28→15` MLP 拓扑与双物理通道温度采样不变，尾部连续策略基因扩至 **27 个**（合计 1,106 维，新增 `renewTriggerTTL` 与 `recycleEnabled` 由基因自决）。本轮**零人类运营套路/兵种比例/过程引导加分**，只打磨底层物理执行手柄：

- **底座改造**：道路工地与核心建筑槽位隔离（扩展/容器/仓库上限 `<30`，道路受 `roadSiteCount<6` 且总工地 `<22` 独立约束）+ 1,200t 零进度死工地自动腾槽；主房矿工 WORK/站位物理容量过滤与第 22 维开采率观测；按精确疲劳公式算地形耗时、按 `tierKey` 缓存路径（空车 `1:1:1` 飞跃沼泽、满载踩路）、双阶段交通统一解算（对穿/环路互换、保射程 2 层链式让道、`pinned` 坐矿锁位）；手脚双槽并发（`remainingNeedMap` 防重复塞扩展、路过顺手充能/拾取、满/空零停顿转身、余粮预补给、`build/harvest` 互斥）；墓碑/废墟提能、母巢定向 `directions` 出舱（`ERR_BUSY` 自动回退）与带铁栓的续命/受控回收。
- **两段式赛制修复**：上代满时长精英凭确定性结果缓存直通决赛（随断点持久化，旧断点自动回退），下代 `16` 个纯新人跑 `4,500t` 海选、前 `6` 个纯新人晋级满时长决赛，与 `4` 名直通老精英统一按 `10k` 均分排序。实测 `bestScore` 跨代严格单调不降。
- **计分与确定性**：`computeScore` 与 `v3-step2` 一字不改，Stage 1/2 完全同尺。训练共 **1,071 局 `totalErrors=0`**，赛后四代原运行时盲测与 6 场回放也全部 `errors = 0`，`deterministicMatch = true`，`v3-step1`/`v3-step2` 历史原运行时重跑与归档 100% 吻合。进化实际耗时 `2,556.19s`（**42 分 36 秒**，超插单预估窗口，因后期存活 45–80 只 creep、累计孵 263–390 只导致单局变重，如实记录）。

**盲测 `Seed 11` 与第二盲测 `Seed 19` 对照**（四代冠军均用各自历史源码原运行时重跑，总分统一折算 `computeScore`，报错全 0）：

| 选手 / 赛程 | 终态 RCL | RCL 2 / RCL 3 | 累计进度 | 统一公式总分 | 建成 扩展/容器/路 | 外矿（运回能量记账） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 冠军 · Seed 11 10k | RCL 2 | 588 / — | 43,457 | 43,927.6 | 0 / 0 / 0 | 0（0） |
| v2 冠军 · Seed 11 15k | RCL 3 | 588 / 10,662 | 62,249 | 115,025.6 | 0 / 0 / 0 | 0（0） |
| v3-step1 冠军 · Seed 11 10k | RCL 2 | 497 / — | 18,228 | 18,703.15 | 0 / 0 / 0 | 0（0） |
| v3-step2 冠军 · Seed 11 10k | RCL 2 | 1,657 / — | 24,828 | 25,245.15 | 0 / 0 / 0 | 2（22,190） |
| **v3-step3 冠军 · Seed 11 10k** | **RCL 3** | 1,005 / **7,994** | **59,959** | **84,480.75** | 0 / 0 / 0 | **2（62,277）** |
| **v3-step3 冠军 · Seed 11 15k** | **RCL 3** | 1,005 / **7,994** | **96,837** | **181,608.75** | 0 / 0 / 0 | **2（103,127）** |
| v2 冠军 · Seed 19 10k | RCL 2 | 710 / — | 12,829 | 13,293.5 | 0 / 0 / 0 | 0（0） |
| v3-step2 冠军 · Seed 19 10k | RCL 2 | 1,159 / — | 10,218 | 10,660.05 | 0 / 0 / 0 | 2（19,714） |
| **v3-step3 冠军 · Seed 19 10k** | RCL 2 | 713 / — | 9,575 | 10,039.35 | 0 / 0 / 0 | 2（78,932） |
| 人类 RCL 5 世界纪录（异图标尺） | **RCL 5** | **578 / 2,081**（R4 `4,143`、R5 `8,918`） | 585,200（阈值和） | ≥1,729,144.1（15k 折算） | — | — |

- **突破点（不夸大）**：`Seed 11` 首次由纯白板进化冲上 RCL 3（`7,994t`，比 `v2` 快 `2,668t`），10k/15k 累计进度比 `v2` 分别高 `38.0%` 和 `55.5%`，外矿吞吐翻倍以上。物理槽位锁已解开（每局成功放置 24–39 个扩展工地，不再被道路工地顶死按钮）。
- **短板（不隐瞒）**：`Seed 19` 进度 `9,575` 仍低于 v2/v3-step1/v3-step2；全场 **0 扩展/0 容器/0 道路建成**（回放峰值即 0，MLP 一局只孵 0–2 个 builder，工地放了没人建被定期清理腾槽）；`R2` 速度 `1,005t` 慢于 v2 与 step1；进化墙钟 42.6 分钟超预估。新增回收基因被进化自决为 `false`（关闭），续命阈值 320t 但因母巢高占用很少触发。
- 完整策略解剖与历史轮次战报见 [`evo/README.md`](evo/README.md)，冠军存档 `evo/checkpoints/v3-step3-champion.json`，数据 `evo/data/v3-step3-evolution.json` 与 `evo/data/v3-step3-benchmarks.json`，交互画布 `evo/report.html`（1.04 MB `< 1.5 MB`）；v2、v3-step1、v3-step2 归档均只读保留。

### `rl/`：模仿学习与在线强化学习

依赖：Python `>= 3.11` 与 [`uv`](https://docs.astral.sh/uv/)、Rust 工具链（`cargo`）、外部 `krebs` 源码仓库。以下命令均在 `rl/` 目录下执行：

```bash
cd rl

# 1. 链接 krebs 源码仓库（已被 .gitignore 忽略）
# 主仓库位于 <world>/screeps-lab 时，git common dir 的祖父级即 <world>
# 若上级目录名非标准或处于 worktree 中，也可先 export SCREEPS_WORLD_ROOT=/path/to/world
WORLD_ROOT="${SCREEPS_WORLD_ROOT:-$(dirname "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")")}"
ln -sfn "$WORLD_ROOT/krebs" .krebs

# 2. 编译免 V8 仿真二进制 zero-sim（可选：已有编译产物时会自动回退查找）
cargo build --release -p zero-sim

# 3. 安装/同步 Python 依赖
uv sync

# 4. 运行全量 pytest 测试
uv run pytest -q
```

补充说明：

- 若在 git worktree 中缺少编译产物 `zero-sim` 或录制轨迹，`rl/bridge/paths.py` 会自动按序回退查找主工作树的 `rl/` 以及平级遗留 `screeps-zero/` 目录；也可通过 `ZERO_SIM_BIN`、`ZERO_TRACES_DIR` 环境变量显式指定。
- `rl/` 自带已归档的验证集最优权重 `rl/checkpoints/m1_bc_best.pt`，无需下载额外大模型即可运行模型相关单元测试。
- 盲测集 `seed 1001..1016` 为严格冻结终考集，常规测试与训练流程不会触碰。

详细架构与训练命令见 [`rl/README.md`](rl/README.md) 与 [`rl/DESIGN.md`](rl/DESIGN.md)。

## 许可证

本仓库基于 [MIT License](LICENSE) 开源。
