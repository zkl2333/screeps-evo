# screeps-lab

Screeps 游戏 AI 统一实验仓库（单仓多实验）。仓库曾并行探索两条 AI 路线：基于进化算法的宏观指挥路线（`evo/`）与端到端模仿学习/强化学习路线（`rl/`）。**当前 `rl/` 已作为原子级端到端对照基准正式封存归档（盲测集 `1001..1016` 始终 100% 零触碰未拆封），主探索重心转向 `evo/` 的高自由度神经进化。**

## 目录结构

```text
screeps-lab/
├── LICENSE            # MIT License
├── README.md          # 仓库总览与快速开始（本文件）
├── evo/               # 路线一：宏观指挥神经进化（Node.js + krebs 沙盒）
└── rl/                # 路线二：模仿学习 + 在线强化学习（Rust zero-sim + Python PyTorch）
```

## 两条路线横向对比

| 维度 | `evo/`（神经进化） | `rl/`（模仿学习 + 强化学习） |
| --- | --- | --- |
| 核心路线 | 宏观指挥神经进化：训练低维前馈神经网络输出高层孵化/基建/扩张决策，底层由规则化角色执行器完成微操 | 端到端模仿学习（Behavior Cloning，行为克隆）+ 免 V8 并行在线 PPO（Proximal Policy Optimization，近端策略优化）强化学习：网络直接输出原子操作与目标坐标/建筑选择 |
| 运行与仿真底座 | Node.js（>= 20，零第三方运行时依赖）+ `krebs` 沙盒 | Rust `zero-sim` 仿真桥（免 V8 `gym-pipe` 直连）+ Python PyTorch（支持 Apple MPS 加速） |
| 决策频率与抽象 | 每个 `tick`（游戏逻辑帧）输出 15 个宏观动作之一（如孵化特定兵种、`spawn`（母巢）扩展、容器与道路工地等） | 逐 `tick` 输出多动作头策略分布，含 16 种建筑掩码（如 `rampart`（城墙）、`constructedWall`（建筑墙壁）等）与身体部位自回归拼装 |
| 当前进展 | v3-step1 拆除 5 道人工硬编码枷锁，开放 22 维连续身体/落点/基建/物流策略基因，3 张训练图白板进化 + 双盲测图终考（详见 `evo/README.md` 最新战报） | **已封存归档**：M2 免 V8 在线 PPO 在 Apple M4 MPS 向量化提速 `+21.7%`（`N=16, R=128` 达 `108.8 envSteps/s`）；100 轮（20.48 万步）多图长训在 `val (501..508)` 纯贪心 `8/8` 破 RCL 2、最高均能 `3,801.5`，但单机逐 tick 176 万参数全裸原子动作约 99% 算力耗于底层移动/交互，且出现建造探索死锁（`ent_build_type=0`、放工地数 `0`）。封存期间零源码/权重改动，盲测集 `1001..1016` 保持 100% 冻结未拆封 |
| 许可证 | MIT | MIT |

> 术语约定：本文档对齐 Screeps 官方汉化——`spawn` 译为母巢、`rampart` 译为城墙、`constructedWall` 译为建筑墙壁；creep（游戏单位）、tick、Link、Shard 保留英文。

## 外部依赖：`krebs` 沙盒

两条路线都依赖外部本地 Rust 沙盒引擎 **`krebs`**（用于确定性房间仿真与基准评测，需单独获取并在其仓库内编译）：

- 期望的平级目录布局为 `<工作区根>/krebs/` 与 `<工作区根>/screeps-lab/`（本仓库克隆到 `screeps-lab` 目录）。
- `evo/` 查找 `krebs` 可执行文件的顺序：
  1. 环境变量 `KREBS_BIN`（推荐显式指定）；
  2. `../../krebs/target/fast/release/krebs`（相对 `evo/` 目录的合仓主目录平级布局）；
  3. `../../../krebs/target/fast/release/krebs`（相对 `evo/` 目录的 worktree 合仓布局）；
  4. `../krebs/target/fast/release/krebs`（相对 `evo/` 目录的旧平级布局）；
  5. 系统 `PATH` 中的 `krebs`。
- `rl/` 编译 Rust `zero-sim` 时通过 `rl/.krebs` 软链接引用 `krebs` 的源码 crate 与预编译 V8（V8 是 JavaScript 引擎，编译后位于 `rl/.krebs/vendor/v8`），运行二进制与录制轨迹路径由 `rl/bridge/paths.py` 动态解析，可用环境变量覆盖。

## 快速开始与测试

### `evo/`：宏观指挥神经进化

依赖：Node.js `>= 20`（纯 Node 内置模块，`npm test` 无需 `npm install`）+ 可执行的 `krebs` 二进制。

```bash
cd evo

# 单元测试（纯 Node 原生 node:test，无需 krebs）
npm test

# 显式指定 krebs 二进制（若未在平级默认路径）
export KREBS_BIN=/path/to/krebs/target/fast/release/krebs

# 运行 v3-step1 白板自由原语进化（3 训练图、10,000 tick、双盲测终考）
npm run evolve:v3

# 历史 v2 热启动训练命令仍保留
npm run evolve:v2

# 导出独立单文件 Bot（默认输出 dist/main.js）
node scripts/export-bot.mjs --input checkpoints/v2-longrun-gen19.json --out dist/main.js --ticks 15000
```

详细说明见 [`evo/README.md`](evo/README.md)。

#### `evo/` v3-step1 实验速览（真实 `krebs` 纯白板）

`v3-step1` 拆除 v2 的 5 道硬编码枷锁，开放 22 个连续策略基因（身体配方/抢孵预算、扩展落点引力、坐矿直充与 0-CARRY 掉地/让位、扩展封顶与按缺口外矿），从纯随机白板在 `Seed 3 / 2 / 7` 三张训练图上进化 16 代（`pop=20, stage1=3,500t → Top 6 × 10,000t`），总耗时 **15 分 34 秒**、**1,251 局 0 报错**。

- 盲测 `Seed 11` 冠军 RCL 2 到达时间 **`497 tick`**（v2 为 `588`，人类异图标尺 `578`），训练图平均 RCL 2 为 `413.7 tick`（`Seed 7` 达 `326 tick`），展现极强开局爆发力。
- 但冠军 MLP 坍缩到频繁刷 `1W1C1M` 小 upgrader（0 专职 harvester、0 扩展、0 外矿），`Seed 11` 在 `10,000t / 15,000t` 累计进度为 `18,228 / 28,266`（未达 RCL 3，R1 复审修复后同权重最新运行时重评值），低于 v2 的 `62,249`（RCL 3 @ `10,662 tick`），也远未触及人类 `RCL 5 = 8,918 tick` 标尺。第二盲测 `Seed 19` 为 RCL 2 @ `584 tick`、累计进度 `12,632`。
- 冠军存档 [`evo/checkpoints/v3-step1-champion.json`](evo/checkpoints/v3-step1-champion.json)，完整解码分析、瓶颈定位与回放说明见 [`evo/README.md`](evo/README.md)，可视化画布见 `evo/report.html`。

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
