# screeps-zero

基于本地 `krebs` 引擎的无头桥接底座，包含确定性观测编码、全物理合法动作屏蔽、100% 逐帧回放等价校验与现役 Bot RCL 3 竞速基准评测工具（M0 阶段，架构规范唯一真源见 [DESIGN.md](DESIGN.md)）。

## 目录结构

- `crates/zero-sim/` — 自包含 Rust CLI 桥接引擎，封装 `.krebs/crates/engine`（录制老师模式额外使用 `.krebs/crates/runtime`）：
  - `inspect-seeds`（种子扫描校验）— 按确定性递增顺序检查 `1x1` 普通无主控制器房，确保无 `keeperLair` 且存在合法 `spawn_spot`（母巢出生点）。
  - `record-teacher`（模式 A，V8 录制）— 运行现役机器人（`dist/main.js`），逐 `tick` 导出房间快照 $S_t$ 与原生 `UserIntents`（玩家意图）。
  - `gym-pipe`（模式 B，免 V8 直连）— **完全不启动 V8**，通过标准输入输出 JSONL 管道接收外部 `UserIntents`，送入完全相同的 `P1..P6` 物理结算管线。
- `zero/` — 单一真源 Python 核心模块：
  - `schema.py` — 官方 16 种可建建筑（`spawn` 母巢、`extension` 扩展、`road` 道路、`constructedWall` 建筑墙壁、`rampart` 城墙、`container` 容器、`tower` 塔、`storage` 仓库、`Link` 等）、8 种身体部位、动作枚举、造价与 RCL 1～8 配额表。
  - `obs.py` — 将房间状态确定性编码为 `29 × 50 × 50` `float32` 空间网格、`N_max × D_e` 实体表与全局标量特征。
  - `mask.py` / `mask_room.py` — 纯函数计算全部动作头的布尔合法掩码（含唯一母巢防自杀硬锁）。
  - `metrics.py` — RCL 3 冲线后 `+300 tick` 不断粮稳态校验器。
- `bridge/` — 动态路径解析（`paths.py`）、结构化动作与原生意图双向编解码（`codec.py`）、老师动作对齐审计（`audit.py`）与免 V8 管道客户端（`env.py`）。
- `scripts/` — `verify_replay.py`（M0 第一铁律：100% 逐帧回放等价校验）与 `eval_teacher.py`（冻结 64/8/16 种子池并评测现役老师基准）。
- `data/benchmarks/rcl3_teacher_baseline.json` — 冻结的种子池元数据与现役老师基准成绩（大体积原始轨迹存放在 `.gitignore` 忽略的 `data/traces/` 下）。
- `tests/` — 覆盖词表与观测、防自杀反例与二阶边界、伪冲线拦截、老师动作对齐审计与多图逐帧回放的 `pytest` 测试集。

## 环境准备与构建

同级仓库 `krebs` 与 `screeps-bot` 通过 `git rev-parse --path-format=absolute --git-common-dir` 动态定位，代码与配置中不写死任何本机绝对路径（可用环境变量 `SCREEPS_WORLD_ROOT`、`KREBS_ROOT`、`TEACHER_BOT_PATH`、`ZERO_SIM_BIN` 覆盖）。

```bash
# 1. 在工作树根目录创建指向同级 krebs 的软链接（已被 .gitignore 忽略）
WORLD_ROOT="$(dirname "$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")")"
ln -sfn "$WORLD_ROOT/krebs" .krebs

# 2. 编译 zero-sim（自动复用 .krebs/vendor/v8 预编译静态库）
cargo build --release -p zero-sim

# 3. 同步 Python 环境（uv）
uv sync
```

> 红线提醒：保持同级 `krebs` 与 `screeps-bot` 仓库严格只读，不要修改其中任何文件。

## 常用命令

```bash
# 运行全部单元、边界、对齐与回放校验测试
uv run pytest -v

# 录制现役老师完整轨迹（模式 A，启用 V8）
zero-sim record-teacher --seed 3 --bot "$WORLD_ROOT/screeps-bot/dist/main.js" \
  --max-ticks 10000 --post-rcl3-ticks 300 --trace data/traces/replay_seed_3.jsonl

# 校验 100% 逐帧物理回放等价性（模式 A 轨迹 -> Python -> 模式 B 免 V8 管道）
uv run python -m scripts.verify_replay data/traces/replay_seed_1.jsonl \
  data/traces/replay_seed_2.jsonl data/traces/replay_seed_3.jsonl

# 复现冻结的 64/8/16 现役老师 RCL 3 基准评测（低并发 <= 2，避免 CPU 桶耗尽失真）
uv run python -m scripts.eval_teacher --workers 2 --max-ticks 10000 --post-rcl3-ticks 300 \
  --out data/benchmarks/rcl3_teacher_baseline.json
```

## 引擎等价性要点

- **同帧意图顺序敏感**：Screeps 处理器按意图到达顺序结算同 `tick` 冲突动作（例如同格的 `harvest`（采集）与 `pickup`（拾取掉落资源））；`zero-sim` 原样保留引擎意图顺序，不按对象 ID 重排。
- **母巢 `recycleCreep`（回收 creep）与 `renewCreep`（续命 creep）差异**：按官方引擎规则，`recycleCreep` 在母巢正在孵化时依然合法，而 `renewCreep` 会被阻塞。
- **无物理效果意图过滤**：`createFlag` / `removeFlag`、`say`、`signController`、`notifyWhenAttacked`、`RoomVisual` 与 `Memory` 不影响物理结算，不纳入神经网络动作头。
- **多房间侦查意图透传**：现役老师会把侦查 `creep` 派进 `1x1` 星区内的邻房；轨迹中通过 `allRoomIntents` 记录这些邻房物理意图用于 100% 回放校验，而单房 RL 策略依然只需调用精简的 `step(intents)` 接口。
