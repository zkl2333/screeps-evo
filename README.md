# screeps-lab

Screeps 游戏 AI 统一实验仓库（单仓多实验）。本仓库将两条独立的 AI 技术路线放在同一个 monorepo（单一代码仓库）下并行探索：一条是基于进化算法的宏观指挥路线（`evo/`），另一条是端到端模仿学习与强化学习路线（`rl/`）。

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
| 当前进展 | v2 长局（3x3 世界、15,000 tick、两段式淘汰）冠军在盲测图 Seed 11 达成 RCL 3（RCL 即房间控制等级，Room Control Level） | 已完成 M0 无头桥接底座、逐帧回放等价校验与现役老师 Bot 验证集 8/8 RCL3 基线；M1 行为克隆权重已落地并消除误回收、作为 M2 热启动基线，当前验证集 RCL3 通关为 0/8；M2 免 V8 在线 PPO 底座已落地、R1 试跑后暂缓；盲测集 `1001..1016` 保持 100% 冻结（未参与调参或拆封评估） |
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

# 运行 v2 长局进化训练（从归档权重热启动）
npm run evolve:v2

# 导出独立单文件 Bot（默认输出 dist/main.js）
node scripts/export-bot.mjs --input checkpoints/v2-longrun-gen19.json --out dist/main.js --ticks 15000
```

详细说明见 [`evo/README.md`](evo/README.md)。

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
