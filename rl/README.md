# screeps-zero（screeps-lab / `rl/`）— 已封存归档

> **阶段性封存声明（2026-12-24）**：`rl/` 端到端原子动作对照基准正式**封存归档**，仅作对照基线保留，不再作为主探索路线继续扩训；仓库探索重心转向 [`../evo/`](../evo/README.md) 的高自由度宏观进化路线。封存期间不修改本目录任何 `.py` / `.rs` 源码或 `checkpoints/*.pt` 权重，冻结盲测集 `test (1001..1016)` 始终 **100% 零触碰未拆封**。
>
> - **工程提速**：M2 免 V8 在线 PPO 完成 Apple M4 MPS 向量化提速（冻结 `bc_anchor` 参考前向跨 epoch 复用、rollout 单次搬运与合并统计读回等），训练吞吐提升 **`+21.7%`**，`N=16, R=128` 配置达 **`108.8 envSteps/s`**。
> - **100 轮（20.48 万步）多图长训实测结论**：在验证集 `val (501..508)` 上纯贪心达到 **`8/8` 破 RCL 2**，最高平均累计升级能量达 **`3,801.5`**；但单机算力下逐 tick 驱动约 **176 万参数**的全裸原子动作空间，约 **99% 算力消耗于底层移动/交互**，且面临长因果链建造探索死锁（`ent_build_type=0`、实际放置工地数 `0`），无法在不拆解宏观与微观职责的前提下高效冲向 RCL 3～5。

> 本目录是 `screeps-lab` 单仓中的 `rl/` 子项目（原 `screeps-zero` 独立仓库，完整 Git 历史已通过 `git subtree` 合入保留）。以下构建与运行命令均在 `rl/` 目录下执行，封存后主要用于回归验证与对照复现。

基于本地 `krebs` 引擎的无头桥接底座，包含确定性观测编码、全物理合法动作屏蔽、100% 逐帧回放等价校验、现役 Bot RCL 3 竞速基准评测工具，以及 M1 离线行为克隆（Behavior Cloning）网络、M4 MPS 截断 BPTT 训练器、D4 八对称空间增强与自包含中文回放战报生成器（架构规范唯一真源见 [DESIGN.md](DESIGN.md)）。

> **当前架构原则（目标级移动 + 原生 `PathFinder`）**：Screeps 官方原生 API 全部合法可用（不含人工手写矿工/升级工脚本），按 RCL 发育阶段逐步解锁动作头。移动采用「神经网络选目标指针 `move_target`（`0=stay`，`1..N` 实体目标）+ 原生 `PathFinder` 寻路小盒执行步进」，训练先跑 RCL 1→2 开局课程切片（截断至 RCL 2 后 +300 tick），盲测 `1001..1016` 严格冻结。

## 目录结构

- `crates/zero-sim/` — 自包含 Rust CLI 桥接引擎，封装 `.krebs/crates/engine`（录制老师模式额外使用 `.krebs/crates/runtime`）：
  - `inspect-seeds`（种子扫描校验）— 按确定性递增顺序检查 `1x1` 普通无主控制器房，确保无 `keeperLair` 且存在合法 `spawn_spot`（母巢出生点）。
  - `record-teacher`（模式 A，V8 录制）— 运行现役机器人（`dist/main.js`），逐 `tick` 导出房间快照 $S_t$ 与原生 `UserIntents`（玩家意图）。
  - `gym-pipe`（模式 B，免 V8 直连）— **完全不启动 V8**，通过标准输入输出 JSONL 管道接收外部 `UserIntents`，送入完全相同的 `P1..P6` 物理结算管线。
- `zero/` — 单一真源 Python 核心模块：
  - `pathfinder.py` — 原生 `PathFinder` 目标级移动执行小盒（A* 纯函数核 + 显式 `PathCache` + MECE 状态机 + 静态地形 BFS 步数网格）。
  - `move_labels.py` — 从既有老师 `.npz` 轨迹按 `ent_prev` 身份链反推未来工作交互目标，生成目标级移动监督标签。
  - `schema.py` — 官方 16 种可建建筑（`spawn` 母巢、`extension` 扩展、`road` 道路、`constructedWall` 建筑墙壁、`rampart` 城墙、`container` 容器、`tower` 塔、`storage` 仓库、`Link` 等）、8 种身体部位、动作枚举、造价与 RCL 1～8 配额表。
  - `obs.py` — 将房间状态确定性编码为 `29 × 50 × 50` `float32` 空间网格、`N_max × D_e` 实体表与全局标量特征（已修复中立道路/容器/建筑墙壁未计入剩余配额的问题）。
  - `mask.py` / `mask_room.py` — 纯函数计算全部动作头的布尔合法掩码（含唯一母巢防自杀硬锁）。
  - `metrics.py` — RCL 3 冲线后 `+300 tick` 不断粮稳态校验器。
  - `heads.py` / `model.py` — 端到端全裸原生 API 策略网络（`1,753,121` 参数，导出 `fp16` 权重 `3.55 MB`）：`CoordConv` + 多尺度 `ConvResNet`、2 层带相对坐标偏置与 `SDPA` 加速的 `Entity Transformer`、房间 `256` 维 `GRU` + 按 `object_id` 追踪的个体 `64` 维 `GRU`、母巢 50 步自回归身体部位拼装器与 `17` 类放工地/`50×50` 热力图头。
  - `packer.py` / `dataset.py` / `augment.py` — 老师轨迹紧凑 `.npz` 打包、整窗向量化解包、后台线程预取 `ThreadPrefetchLoader` 与 `D4` 二面体群 8 种精确旋转/镜像无损增强。
  - `learner_bc.py` — 零 CPU↔MPS 同步的截断 `BPTT` 行为克隆损失（每步最多 1 次 `.detach().cpu()` 批量读回，支持 Apple M4 `bfloat16` AMP 与主动移动/工作温和类别均衡）。
  - `rollout.py` / `report_template.py` — 免 V8 `ZeroSimPipe` 多进程闭环评测器与零外部依赖单文件中文 HTML `50×50` Canvas 回放模板。
- `scripts/` — `verify_replay.py`（逐帧回放校验）、`eval_teacher.py`（现役老师基准）、`record_dataset.py`（录制并打包 `seed < 500` 老师通关轨迹）、`train_bc.py`（M4 MPS 截断 BPTT 训练与 `val` 选优）、`build_report.py`（冻结盲测评估与 HTML 战报生成）。
- `checkpoints/m1_bc_best.pt` — 当前 `val (501..508)` 最优精简 `fp16` 权重（`3.55 MB`，仅放行此唯一最优文件供后续热启动）。
- `data/benchmarks/rcl3_teacher_baseline.json` — 冻结的 64/8/16 种子池元数据与现役老师基准成绩（大体积轨迹 `data/traces/` 与训练过程产物 `data/runs/` 均被 `.gitignore` 忽略）。
- `tests/` — 覆盖词表与观测、防自杀反例、D4 对称等变、目标级移动标签与 `PathFinder` 状态机反例、提速零同步、模型/个体 `GRU` 生命周期/掩码自回归边界、伪冲线拦截、老师动作对齐审计与多图逐帧回放及 monorepo 路径解析。

## 环境准备与构建

同级仓库 `krebs` 与外部老师 Bot 路径通过 `git rev-parse --path-format=absolute --git-common-dir` 及目录层级动态定位，代码与配置中不写死任何本机绝对路径（可用环境变量 `SCREEPS_WORLD_ROOT`、`KREBS_ROOT`、`TEACHER_BOT_PATH`、`ZERO_SIM_BIN`、`ZERO_TRACES_DIR` 覆盖）。当当前 worktree 的 `rl/` 下尚无编译产物或轨迹时，`bridge/paths.py` 会自动回退查找主工作树的 `rl/` 或同级遗留 `screeps-zero/` 目录。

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
./target/release/zero-sim record-teacher --seed 3 --bot "$WORLD_ROOT/screeps-bot/dist/main.js" \
  --max-ticks 10000 --post-rcl3-ticks 300 --trace data/traces/replay_seed_3.jsonl

# 校验 100% 逐帧物理回放等价性（模式 A 轨迹 -> Python -> 模式 B 免 V8 管道）
uv run python -m scripts.verify_replay data/traces/replay_seed_3.jsonl

# 复现冻结的 64/8/16 现役老师 RCL 3 基准评测（低并发 <= 2，避免 CPU 桶耗尽失真）
uv run python -m scripts.eval_teacher --workers 2 --max-ticks 10000 --post-rcl3-ticks 300 \
  --out data/benchmarks/rcl3_teacher_baseline.json

# M1：录制并打包训练集通关轨迹（严格 seed < 500，默认 52 局，--extra-count 可从 65..256 扩录）
uv run python -m scripts.record_dataset --workers 6 --extra-start 65 --extra-count 60 --keep-replay-seeds 2,3,14

# 阶段 1（Gate 1）：RCL 1→2 课程行为克隆（目标级 move_target + 原生 PathFinder 执行层，达标自动早停）
uv run python -m scripts.train_bc --device mps --rcl2-curriculum --rcl2-post-ticks 300 \
  --seq-len 24 --stride 12 --batch-size 12 --epochs 14 --max-steps-per-epoch 120 \
  --eval-every 1 --eval-max-ticks 2500 --eval-workers 8 --augment-d4 \
  --early-stop-gate1 --gate1-min-pass 6 --gate1-min-cume 200 \
  --run-dir data/runs/pf_rcl2 --best-out data/runs/pf_rcl2/best_fp16.pt

# 阶段 2（Gate 2，过 Gate 1 后）：解冻全 10000 tick 轨迹（可叠加 RCL1→2 课程权重热续训）冲刺 RCL 3
uv run python -m scripts.train_bc --device mps --resume data/runs/pf_rcl2/best_fp16.pt \
  --seq-len 32 --stride 16 --batch-size 8 --epochs 8 --max-steps-per-epoch 200 \
  --eval-every 2 --eval-max-ticks 10000 --eval-workers 8 --augment-d4 \
  --run-dir data/runs/pf_rcl3 --best-out data/runs/pf_rcl3/best_fp16.pt

# 逐图物理诊断（严格拒绝 seed >= 1001）
uv run python -m scripts.diagnose_policy --ckpt data/runs/pf_rcl2/best_fp16.pt \
  --seeds 501,502,503,504,505,506,507,508 --max-ticks 2500 --workers 8

# M1：待 val (501..508) 稳定跑通 RCL 3 后，再执行唯一一次冻结盲测终考与中文回放战报生成
uv run python -m scripts.build_report --ckpt checkpoints/m1_bc_best.pt \
  --eval-out data/benchmarks/rcl3_m1_bc_eval.json --report-out data/reports/m1_bc_report.html
```

## M1 离线行为克隆当前实测进展（`test 1001..1016` 严格冻结未拆封）

### 修复 12 位掩码错配与孵化先验后的复测（2026-12-23 第二轮）

- 修复（零物理硬禁）：`dataset.py` 解包旧 12 位 `mc_wk_mask` 时经 `mask.backfill_legacy_work_masks` 按 `mask.py` 同规则补齐 `dismantle`/`suicide` 掩码位，消除训练期零梯度与推理期零样本正反馈偏差；`BCLossWeights.spawn_op_create_boost` 调回 `1.0`、`oversample_spawn` 默认调回 `0`（消除 `createCreep` 触发先验抬升），`spawn_body` 权重加强到 4.0。`mask.py` 在线物理掩码与 `compute_body_step_mask` 未加任何人工禁令。
- 结果：从 `pf_rcl2_gate1_r2/best_fp16.pt` 热续 5 轮（80 步/轮）后最佳 `best_fp16.pt`（epoch 3）在 `val (501..508)` 纯贪心（`temp=0.0`）：
  - 2500 tick 训练评测窗：**4/8** 突破 RCL 2（504/505/506/507，`cumE` 241/475/389/488，`tRcl2` 2409/2219/2303/1402）；平均孵化能量升至 270~291（基本消除低能早产）。
  - 4000 tick 延伸观测：数值上 **6/8** 达到 `RCL 2 且 cumE>=200`（另含 503 `tRcl2=3350` 与 508 `tRcl2=2793`），但 506/507 末帧存活 `creep` 降为 0，稳态采矿未完全成立。按 4~6 轮未过稳态红线规则停止扩训，未推进 Gate 2。

### 方案 A（目标级 `move_target` + 原生 `PathFinder`）Gate 1 实测记录

- 架构与单测：`pytest` 全量 53 项通过；反推非零目标抽样 A* 可达率 1600/1600；`zero-sim` 闭环执行层测试可稳定绕墙采矿并升级控制器。
- Gate 1（RCL 1→2 课程切片 `t_rcl2+300`、共 15 个 epoch 短训）未过红线：`val (501..508)` 全部 `maxRcl=1`、`cumE=0`（旧基线同样为 0/8）。按 1 小时硬止损闸停止扩训并做逐图物理诊断：训练标签非 `stay` 占 42.6%，但闭环中模型 `move_target=0`（stay）占绝大多数、`work_op=noop` 超 96%，并出现无 `MOVE` 身体（如 `work+work`）与未被老师监督的 `suicide`/`dismantle` 误触发。寻路执行层本身零 `unreachable`、零撞墙，瓶颈在政策侧闭环泛化与未训练动作头偏置。后续改进须先验证：对无监督 `work_op`（`dismantle`/`suicide`）默认掩码关闭或加强负样本约束、对孵化身体施加含 `MOVE` 的合法性/训练强化、以及目标指针闭环状态对齐（如目标级 DAgger）。

- 训练集：94 局通过稳态校验的现役老师通关轨迹（严格 `seed < 500`，累计 `719,708 tick`，`211.53 MB`，`99.998%` 掩码兼容率）。
- 已实装两项关键根治修复：① **分头温度解码**（将 `spawn_op`/`build_type` 触发温度与 `body_temperature`/`build_xy_temperature` 条件参数温度解耦，默认 `0.0` 贪心）；② **整局跨窗传递 GRU 记忆（Stateful TBPTT）**（`keep_first_prev=True` 保留续窗首帧 `prev_slot`、`StatefulStreamBatcher` B 路连续流与单局固定 D4 `sym_id`、`reset_mask` 零残留隔离）。
- 当前最优 M2 PPO 热启动权重 `checkpoints/m1_bc_best.pt`（`m1_bc_r6_stateful_best`，`3.56 MB fp16`，最优验证温度 `[0.0, 0.35, 0.35, 0.0, 0.0]`）：
  - `val (501..508)`：`0 / 8` RCL 3 稳态通关（纯离线 BC 受限于长时程曝光偏差）；但 **贪心 `all=0.0` 下跨 32 tick 持续孵化升至 `spC=26`（较 `r5` 的 `8` 提升 3.25×）**，分头微采样 `(0.0, 0.35, 0.35, 0.0, 0.0)` 下 **误回收降至 `0 / 92`（较 `r5` 耦合高温 `378 / 521` 下降 100%）**，`firstSpE=[300×8]`、`meanSpE=270~289`，全部损失大幅低于 `r5`（`mv=0.716, wk=0.139, sp=0.257, bd=0.299, bt=0.041, bxy=0.234`）。
  - 注：`r5` 在耦合高温 `(0.25, 1.0, 1.0)` 下曾在 `#502` 偶然探索至 RCL 2（`cumE=988, bd=7`，全集均能 `136.8`），但伴随 `378 / 521` 误回收自杀与残缺体；`r6_stateful` 为干净无漂移的 M2 PPO 热启动基线。
  - 按门禁要求，**盲测终考集 `test (1001..1016)` 保持 100% 零触碰未拆封**，移交 M2 在线 PPO 闭环在 `val` 上突破 RCL 3 后再执行唯一一次盲测与 HTML 战报生成。

## 引擎等价性要点

- **同帧意图顺序敏感**：Screeps 处理器按意图到达顺序结算同 `tick` 冲突动作（例如同格的 `harvest`（采集）与 `pickup`（拾取掉落资源））；`zero-sim` 原样保留引擎意图顺序，不按对象 ID 重排。
- **母巢 `recycleCreep`（回收 creep）与 `renewCreep`（续命 creep）差异**：按官方引擎规则，`recycleCreep` 在母巢正在孵化时依然合法，而 `renewCreep` 会被阻塞。
- **无物理效果意图过滤**：`createFlag` / `removeFlag`、`say`、`signController`、`notifyWhenAttacked`、`RoomVisual` 与 `Memory` 不影响物理结算，不纳入神经网络动作头。
- **多房间侦查意图透传**：现役老师会把侦查 `creep` 派进 `1x1` 星区内的邻房；轨迹中通过 `allRoomIntents` 记录这些邻房物理意图用于 100% 回放校验，而单房 RL 策略依然只需调用精简的 `step(intents)` 接口。
