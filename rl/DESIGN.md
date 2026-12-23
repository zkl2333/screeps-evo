# screeps-zero 立项设计方案（第一关：1x1 单房全裸原生 API 冲 RCL 3 反超现役 Bot）

> 状态：**已拍板立项 · M0 实施中**（严禁改动 `screeps-bot` 源码）
> 定案日期：2026-12-22
> 运行硬件基线：Apple M4（10 核 CPU / 16 GB 统一内存 / PyTorch MPS GPU 加速）

---

## 一、北极星目标与三条硬边界

1. **唯一游戏目标（Speedrun 竞速）**：在相同地图种子下，用最少 `tick` 将首房控制器升至目标等级（第一关为 **`1x1` 单房 RCL 3**，第二关扩展至 **`3x3` 九宫格 RCL 5**），并通过冲线后的「不断粮稳态校验」。
2. **唯一老师（现役 `screeps-bot`）**：不编写任何人工规则新老师或简化脚本老师；第一阶段模仿学习（行为克隆，Behavior Cloning）的全部示范数据均由现役 `screeps-bot`（`dist/main.js`）在本地 `krebs` 引擎中原封不动实跑生成。
3. **全官方原生 API 合法可用、按发育阶段分批解锁（零手写角色脚本）**：
   - **开放原生 `PathFinder` 寻路执行层 + 目标级移动决策**：废除早期「禁用寻路、死守 8 方向 `move`」的人为限制。Screeps 官方原生 API 在单房内全部合法可用（不含任何人工手写矿工/升级工角色脚本），按 RCL 发育阶段逐步解锁动作头，避免给当前发育阶段塞无用空头浪费算力；
   - **AI 选目标，原生寻路小盒走位**：神经网络为每只 `creep` 输出目标移动指针 `move_target`（`0=stay`，`1..N` 指向实体表中的源/控制器/母巢/扩展/容器/工地/掉落物等实体）并同时决定 `work_op` 与工作目标指针；独立执行模块（`zero/pathfinder.py`，纯函数 A* 核 + 显式 `PathCache`）按官方通行代价（道路 1、平地 2、沼泽 10、天然墙与 `OBSTACLE_STRUCTURES` 禁行、其他 `creep` 软避让）计算下一步并翻译为标准原生 `UserIntents` 中的 `move: {direction}`；
   - **观测几何先验零老师信息**：实体特征末尾附带纯静态地形 8 连通 BFS 步数距离（到最近能量源、控制器、母巢，每局仅算一次，不含任何老师策略信息）；
   - **零固定兵种与配方池**：母巢（`spawn`）不选预设兵种，直接按剩余可用能量逐个自由拼装身体部位（全 8 种官方部位词表）并自主选择出生朝向；
   - **零角色状态机与建筑模板**：不读取老师的 `Memory` 与 `role` 标签，不内置基地蓝图，所有分工、让路、采运衔接、扩展/容器/塔选址与挡路拆建全部由神经网络端到端涌现。

---

## 二、第一关赛道规则与胜负判据（防背图、防临终拆家）

### 2.1 地图池隔离

全部采用 `krebs` 标准 `1x1` 单房生成器（普通无主控制器房、无 Source Keeper 巢穴；标准开局为 1 座满 `300` 能量母巢 + 1 级控制器 + `20,000 tick` 安全模式）：

| 数据集 | 种子范围 | 用途 | 隔离纪律 |
| --- | --- | --- | --- |
| 训练集 | `seed 1 .. 64`（可扩展至 `256`） | 录制老师示范轨迹 + PPO 在线采样 | 仅用于梯度更新 |
| 验证集 | `seed 501 .. 508`（8 张） | 训练中早停、超参与奖励系数筛选 | 不参与梯度更新 |
| **盲测终考集** | `seed 1001 .. 1016`（16 张） | **学生 vs 现役 `screeps-bot` 最终同图 PK** | 全程冻结，严禁据此调参 |

注：若个别随机种子在 `krebs` `1x1` 下未生成合法无主控制器房（如落入星区中心/SK 房），按确定性递增顺延规则补齐固定种子清单并在 M0 基准JSON中永久冻结。

### 2.2 通关终点线与「不断粮稳态校验」

- **冲线时刻 $T_{\text{RCL3}}$**：房间控制器首次升至 `level === 3`（累计灌入 `200 + 45,000 = 45,200` 点能量）的 `tick`。
- **不断粮稳态校验（防临终停产矿工、自杀式梭哈）**：到达 $T_{\text{RCL3}}$ 后引擎不停表，**继续实跑 `300 tick`** 至 $T_{\text{RCL3}} + 300$，必须同时满足：
  1. 在 $T_{\text{RCL3}} + 300$ 时刻，场上存活己方 `creep` 合计仍保有至少 `2` 个有效 `WORK` 部位；
  2. 在 $[T_{\text{RCL3}}, T_{\text{RCL3}} + 300]$ 期间，控制器累计新增升级进度 `>= 600` 点（或房内己方建筑总存量能量较冲线刻净增 `>= 600` 点）。
  - 未通过该校验的局判定为**伪冲线（崩盘未通关）**，不计入有效通关成绩。
- **单局超时上限**：`10,000 tick`（超出未达标按未通关截断）。

### 2.3 阶段毕业硬指标

- **M0 毕业线**：回放校验 **`100%` 逐帧物理一致**——把录制下来的老师物理 `UserIntents` 原样灌回 `krebs` 外部直连管道，跑满整局（含冲上 RCL 3 后的 `300 tick` 稳态窗口）后的房间对象状态、建筑/工地坐标、控制器进度与 $T_{\text{RCL3}}$ 与 V8 原生跑出的结果分毫不差。
- **M1（行为克隆）毕业线**：16 张盲测图有效通关率 **≥ 85%**，中位 $T_{\text{RCL3}}$ 进入现役 `screeps-bot` 同图成绩的 **1.15 倍以内**。
- **M2（PPO 强化学习）毕业线**：彻底脱离老师后，16 张盲测图有效通关率 **100%**，**盲测平均与中位 $T_{\text{RCL3}}$ 正面低于现役 `screeps-bot`**（且单挑胜率 > 75%）。

---

## 三、`krebs` 极薄桥接架构（基于真实源码切面）

基于 `krebs` 源码（`crates/server/src/tick.rs`、`crates/engine/src/runner/mod.rs`、`crates/engine/src/intents.rs`），每 `tick` 的玩家执行与物理结算之间已有现成干净切面 `Stages::run_phase(&mut self, w: &World, jobs: &[RunJob]) -> Vec<RunOutput>`：

```text
                ┌── 模式 A：录制老师轨迹（V8 跑现役 screeps-bot）
                │     P1 前导出可见房间快照 S_t ──┐
World (tick t) ─┤                                 ├─► 写入紧凑二进制轨迹 (S_t, UserIntents_t)
                │     P1 后截获 RunOutput.intents ┘
                │
                └── 模式 B：外部直连（彻底跳过 V8 虚拟机）
                      S_t ──(本地高速二进制管道 / UDS / stdio)──► Python / PyTorch (MPS)
                      RunOutput.intents ◄─────────────────────── 吐回原生 UserIntents
                              │
                              ▼
             P2 make::save_run ──► P3 processor::process_room（100% 同一套官方物理结算）
```

**边界与兼容性约定**：
1. **零模拟器偏差**：老师录制的动作与神经网络输出的动作进入**完全相同的 `make::save_run` → `processor::process_room`**。
2. **忽略纯视觉/无物理效果项**：`createFlag / removeFlag`、`RoomVisual`、`notify` 邮件与 `Memory` 写入不影响 `process_room` 的任何物理结算，神经网络不为其建立输出头；M0 回放测试直接验证仅灌回物理 `UserIntents` 即可与原局 `100%` 物理状态等价。
3. **不破坏既有 `krebs` 命令**：新增子命令或可选参数独立封装，确保既有 `krebs bench` 与 `screeps-bot/scripts/krebs-sim.mjs` 行为零回归。

---

## 四、神经网络输入表示（一次定死全 16 种建筑与全 8 种身体部位词表）

严禁输入任何老师私有信息（无 `Memory`、无 `role`、无路径缓存）。为保证将来从第一关（RCL 3）无缝扩到第二关（RCL 5）乃至 RCL 8 都**无需扩维重构主干网络**，所有基础枚举词表一步到位对齐 Screeps 官方全集：

- **官方 16 种可建建筑固定词表**：
  - RCL 1～5 激活（9 种）：`spawn`（母巢）、`extension`（扩展）、`road`（道路）、`constructedWall`（建筑墙壁）、`rampart`（城墙）、`container`（容器）、`tower`（塔，RCL 3）、`storage`（仓库，RCL 4）、`link`（Link，RCL 5）；
  - RCL 6～8 预留位（7 种，RCL 1～5 期间建房头自动屏蔽为 0）：`extractor`（采矿机）、`lab`（实验室）、`terminal`（终端）、`factory`（工厂）、`observer`（观察器）、`nuker`（核弹发射井）、`powerSpawn`（Power Spawn）。
- **官方 8 种身体部位固定词表**：
  `MOVE, WORK, CARRY, ATTACK, RANGED_ATTACK, HEAL, CLAIM, TOUGH`。

### 4.1 空间网格路（`29 × 50 × 50` `float32`，进轻量卷积残差网络）

| 通道组 | 通道数 | 内容说明 |
| --- | ---: | --- |
| 静态地形 | 3 | 平地、沼泽、天然墙壁（0/1 掩码） |
| 固定资源与控制器 | 4 | 能量源剩余比例、再生倒计时比例、控制器掩码、矿物位置预留掩码 |
| 16 种建筑分布 | 16 | 官方全部 16 种建筑的空间分布掩码（同格可叠加道路/容器/城墙独立占层） |
| 建筑与工地数值 | 3 | 建筑生命值比例、建筑存储能量比例（`log1p`）、工地剩余建造进度比例（`log1p`） |
| 动态地面与单位 | 3 | 地面掉落/墓碑/废墟可拾取能量（`log1p`）、己方 `creep` 占位、非己方单位占位 |

### 4.2 实体清单路（`N_max × D_e`，单房默认 `N_max = 96`，进 2 层 Transformer 自注意力）

纳入房内所有可交互对象（己方/非己方 `creep`、全部 16 类建筑、工地、地面掉落资源堆、墓碑、废墟、能量源、控制器），每个实体拼接自身属性向量与所在格 `(x, y)` 的 CNN 空间特征：
- 通用属性：实体大类与 16 种建筑子类型 one-hot、敌我归属、归一化坐标 `(x/49, y/49)`、生命值比例、当前能量与容量（`log1p` 及满载率）、冷却 `cooldown`（用于 `Link` 等）、母巢孵化剩余比例。
- `creep` 专属属性：`TTL/1500`、`fatigue` 归一化、8 种官方身体部位各自存活数与未受损有效数（`/50`）。
- 通用追加 3 列静态 BFS 距离特征（宽度 `D_e=59`；历史 `.npz` 前 56 列原样保留，末 3 列由 `obs.py` 与 `dataset.py` 共用同一 `bfs_step_distance_grids` 现算）：到最近能量源、控制器、母巢的真实地形步数 `/50`，让策略一眼识别就近目标。

### 4.3 全局标量与双层 `GRU` 短期记忆（替代 `Memory` 记事本）

- **全局标量**：当前 `tick / 10000`、RCL 1～8 one-hot、控制器升级进度比例、`energyAvailable` 与 `energyCapacityAvailable`、存活 `creep` 数、在建工地数、16 种建筑在当前 RCL 下的剩余可建配额（由官方公开配额表扣减场上已有建筑+工地实时算出）。
- **双层循环记忆**：
  1. **房间全局 `GRU`（256 维）**：跟踪房间宏观发育阶段；
  2. **每个己方 `creep` 绑定个体 `GRU`（64 维，按引擎 `object_id` 跨 `tick` 持续，出生置零、死亡释放）**：让无角色标签的单个 `creep` 记住自己跨 `tick` 的目标意图与作业进度，消除墙角往返抽搐。

---

## 五、全裸原生动作输出头与物理合法屏蔽（RCL 1～5 物理闭环）

所有物理不合法选项在采样前直接将 logit 置为 `-inf`；RCL 1～5 期间资源参数统一锁定为 `RESOURCE_ENERGY`（RCL 6+ 专属的 40+ 种化合物反应 `LabHead`、终端跨房与市场 `TerminalHead`、工厂与 `Power Creep` 留待 RCL 8 阶段以外挂动作头接入，不污染前期动作空间）。

### 5.1 每个己方活跃 `creep`（目标级移动 + 工作动作 + 工作指针，3 个子头）

1. **目标级移动指针头 `move_target`（`1 + N` 选 1）**：`0 = stay`（原地不动），`1..N` 指向实体表槽位 `0..N-1`。
   - *合法屏蔽*：`spawning` 或 `fatigue > 0` 或无有效 `MOVE` 部位时仅放行 `0`；其余时刻放行全部有效非自身实体槽位。指针以实体槽位为下标、D4 增强不改变实体顺序，故标签与掩码对 D4 天然不变（无需方向置换表）。
   - *原生 `PathFinder` 执行小盒（`zero/pathfinder.py`）*：到达范围由本 tick `work_op` 决定（`harvest/transfer/pickup/withdraw/dismantle` 为 `range=1`，`build/upgradeController/repair` 为 `range=3`，`noop` 时控制器/工地取 `3` 其余取 `1`），已在范围内返回 `stay(0)` 并在同 tick 照常输出 `work_op` 交互意图（引擎在同一 tick 先结算移动再结算工作动作）。
   - *MECE 移动执行状态机*：
     | 编号 | 状态 | 触发条件 | 输出与缓存动作 |
     |---|---|---|---|
     | S0 | `stay` 无目标/目标消失 | `goal_xy` 或 `goal_id` 为空、`arrive_range<=0`（上层目标槽位无效） | 清除该 `creep` 缓存，返回 `0` |
     | S1 | `已达交互范围` | `chebyshev(creep, goal) <= arrive_range` | 清除旧路径，返回 `0`，上层输出工作动作 |
     | S2 | `不可达冷却` | 上次 A* 无解且 `tick < retry_tick` 且目标未变 | 返回 `0`，防死循环与每 tick 空跑 A* |
     | S3 | `已有缓存有效` | 目标 `id` 与坐标均未变、路径非空、下一格可通行且无其他 `creep` 占用 | 弹出已到站位并复用缓存下一步方向 |
     | S4 | `目标切换/堵路/缓存耗尽重算` | 目标切换、下一格遇障碍/被其他 `creep` 堵住或缓存耗尽 | 立即 A* 重算（其他 `creep` 格加软避让惩罚），更新路径缓存；无路进入 S2 返回 `0` |
2. **工作/交互动作头 `work_op`（14 选 1）**：
   `[noop, harvest, pickup, withdraw, transfer, build, upgradeController, repair, drop, attack, rangedAttack, heal, dismantle, suicide]`（尾部追加 `dismantle`/`suicide`，旧 0..11 下标与打包位掩码完全不变）。
   - *合法屏蔽*：按 `creep` 有效身体部位、携带能量/容量及距离合法候选目标实时屏蔽；`suicide` 对所有非孵化中己方 `creep` 开放，输出 `{"suicide": {}}`。
   - *演进预留位*：RCL 3+ 的防御塔联动已由 `tower` 头覆盖；跨房战斗、RCL 6～8 的 `Lab`/终端/工厂/强化与 `powerCreep` 原生接口在文档层保留后续按 RCL 解锁位，不给当前单房模型塞无用空头。
3. **工作目标指针头 `target_ptr`（指向实体表 `0 .. N-1`）**：
   - *合法屏蔽*：严格按官方切比雪夫距离与目标状态过滤（`harvest / pickup / withdraw / transfer / attack / dismantle` 距离 `<= 1`；`build / upgradeController / repair / rangedAttack / heal` 距离 `<= 3`）。

### 5.1.1 目标级移动监督与 RCL 1→2 课程

- **确定性未来目标反推（`zero/move_labels.py`，无需重录老师）**：沿 `ent_prev` 身份链向前查找同一 `creep` 接下来 80 tick 内的首个有效工作交互（`harvest/transfer/withdraw/pickup/build/upgradeController/repair/dismantle` 且目标指针合法）的目标实体 `(x, y, 类型签名)`，映射回当前帧实体表槽位；已在交互范围内标 `0`，未在范围内且当前帧存在该实体则标 `槽位+1`，否则 `-1` 忽略监督。这样把老师 `Memory` 分工造成的分歧显式化为逐实体目标指针，消除相反方向平均成 `stay` 的问题。
- **RCL 1→2 课程切片（`apply_rcl2_curriculum`）**：把每局有效长度截断到 `首个 RCL 2 tick + post_ticks(300)`，并对前 256 tick 开局窗与孵化窗过采样，根治全轨迹 `<0.8%` 开局稀释；盲测 `1001..1016` 100% 冻结，所有选择仅用 `val (501..508)`。

### 5.2 每座己方母巢 `spawn`（自由拼装身体 + 出生方向 + 贴身续命/回收）

1. **母巢主动作头 `spawn_op`（4 选 1）**：
   `[无动作, createCreep(孵化), renewCreep(贴身续命), recycleCreep(贴身回收)]`
   - *合法屏蔽*：母巢正在孵化中时屏蔽后 3 项；`energyAvailable < 50` 时屏蔽 `createCreep`；距离 `<= 1` 内无符合条件的己方 `creep`（或能量不足续命）时屏蔽 `renewCreep / recycleCreep`。
2. **自由部位序列头 `body_seq`（仅当 `spawn_op == createCreep` 时激活，最多 50 步自回归）**：
   从 `[STOP` + 官方 8 种身体部位 `]` 中逐步追加并实时扣减剩余 `energyAvailable`；第 1 步屏蔽 `STOP`，单价超剩余预算的部位实时屏蔽，满 50 格强制停止。
3. **出生方向头 `spawn_dir`（8 选 1，映射为 `directions`）**：
   从母巢周围 8 格中选优先出生方向（屏蔽天然墙壁与阻塞建筑格），支持贴矿母巢让新矿工直接出生在矿点相邻格；当选中 `renewCreep / recycleCreep` 时，改由实体指针从贴身己方 `creep` 中点选 1 个目标。

### 5.3 每座己方塔 `tower`（RCL 3 解锁 1 座，RCL 5 解锁 2 座）

- **塔动作头 `tower_op`（4 选 1）** + **目标指针 `tower_target`（指向实体表）**：
  `[不动, attack(攻击敌方), heal(治疗己方单位), repair(维修受损建筑)]`
  - *合法屏蔽*：塔内能量 `< 10` 时强制仅保留 `不动`；房内无敌方单位时屏蔽 `attack`；无受损己方 `creep` 时屏蔽 `heal`；无 `hits < hitsMax` 建筑时屏蔽 `repair`。

### 5.4 每座己方 `Link`（RCL 5 解锁 2 座；第一关无 `Link` 时零开销跳过）

- **`Link` 动作头 `link_target`**：`[不传能, 点选同房另一座己方未满 Link]`（自身 `cooldown > 0` 或 `energy == 0` 时强制屏蔽传能）。

### 5.5 房间全局建造与拆撤头（含防自杀锁）

1. **放工地头 `build_type`（17 选 1：`不放工地` + 16 种官方全建筑）** + **选址热力图 `build_xy`（`50 × 50`）**：
   - *合法屏蔽*：按当前 RCL 官方配额上限扣减「已有建筑 + 在建工地」实时屏蔽满额或未解锁类型（RCL 1～5 期间后 7 种后期建筑恒被屏蔽）；天然墙壁、禁建边界、已有工地或不可叠加建筑格在 `50 × 50` 图上屏蔽。
2. **拆建筑 / 撤工地指针头 `remove_ptr`（`[不拆撤, 点选实体表第 k 个可拆建筑或己方工地]`）**：
   - 兼容现役老师开局清理挡路废墙（`constructedWall.destroy()`）与 RCL 5 控制器旁拆旧容器换装 `Link`（`container.destroy()` / `site.remove()`），同时给神经网络留出纠错后悔药；
   - **防自杀硬护栏**：当房内己方母巢总数 `<= 1` 时，合法屏蔽**永久锁死该唯一母巢不可被拆**！

---

## 六、两阶段训练策略（先模仿入门，再竞速反超）

### 6.1 M1 离线行为克隆（Behavior Cloning）

1. **稀有关键决策重加权**：对低频但决定全局生死的动作（母巢 `createCreep`、房间 `createConstructionSite`、拆撤清障、塔开火/维修）做正样本平衡加权（`10x ~ 20x`），防止被占 98% 帧数的常规移动/挖矿梯度淹没。
2. **同帧多工地/多拆撤展开**：若老师在升 RCL 2 / RCL 3 当帧一次性连拍多个工地或连拆多格废墙，按距母巢由近到远选取首个目标作为当帧监督标签（后续目标在下一帧状态中自然递补）。

### 6.2 M2 在线强化学习（PPO）

从 M1 模型热启动，先预热 Critic 价值头再联合微调：
- **每 `tick` 时间惩罚**：`-0.01`；
- **控制器升级稠密势能奖励**：$+10.0 \times (\Delta p / 45200)$（整局总额封顶 $+10.0$）；
- **有效通关终局大奖**：仅通过「RCL 3 + 300 tick 不断粮稳态校验」时发放 $+20.0 + 0.005 \times (10000 - T_{\text{RCL3}})$；
- **前期 KL 退火护栏**：训练前段施加温和的 $\beta \cdot \text{KL}(\pi_\theta \,\|\, \pi_{\text{BC}})$ 并线性退火至 `0`，稳步过渡后彻底放开探索以削掉老师身上的保守冗余动作。

---

## 七、独立项目目录结构与 M0 → M2 路线图

```text
rl/                           # 原 screeps-zero/，现位于 screeps-lab 单仓的 rl/ 子目录
├── DESIGN.md                 # 本立项与架构规范真源
├── pyproject.toml            # uv 管理的 Python 环境（PyTorch MPS / numpy / msgpack / pytest）
├── data/
│   └── benchmarks/           # 冻结的 64/8/16 种子清单与现役 screeps-bot 老师基准成绩 JSON
├── bridge/                   # 与本地 krebs 通信的协议编解码与 Python Gym 环境封装
├── scripts/
│   ├── eval_teacher.py       # 跑现役 screeps-bot 产出 64/8/16 种子基准表并录制示范轨迹
│   ├── verify_replay.py      # M0 铁律验收：老师物理 UserIntents 回灌直连管道 100% 逐帧一致校验
│   ├── train_bc.py           # M1 离线行为克隆训练与盲测评估
│   ├── train_ppo.py          # M2 多进程并行 krebs + MPS 批量 PPO 竞速训练
│   └── build_report.py       # 学生 vs 现役 screeps-bot 逐图对比战报与回放可视化
├── zero/
│   ├── schema.py             # 16 种全建筑、8 种身体部位与动作枚举常量单一真源
│   ├── obs.py                # 29x50x50 网格 + 实体表 + 全局标量编码器
│   ├── mask.py               # 物理合法动作屏蔽纯函数（含禁拆唯一母巢锁）
│   ├── model.py              # ConvResNet + Entity Transformer + 双层 GRU + 全动作头
│   └── ppo.py                # 支持复合动作空间 + Mask + 截断 BPTT 的 PPO 核心
└── tests/                    # 回放等价、协议编解码与 Action Mask 逆向边界单测
```

### 里程碑划分

1. **M0 · 底座打通与老师靶子定标（当前阶段）**
   - 在本地 `krebs` 增加极薄的「状态+物理 `UserIntents` 录制」与「外部进程直连注入 `UserIntents`（免 V8）」能力，保持原 `krebs bench` 零回归；
   - 初始化 `screeps-zero`（`uv` Python 环境 + `bridge` 协议层 + `schema/mask` 基础单测）；
   - 冻结 `64` 训练 / `8` 验证 / `16` 盲测合法 `1x1` 单房种子，实跑现役 `screeps-bot` 产出完整 $T_{\text{RCL3}}$（含 `+300 tick` 不断粮稳态校验）老师基准成绩表；
   - 通过 **M0 铁律校验**：抽取多张代表地图（含升 RCL 3 后拍塔与 `+300 tick` 尾巴），将录制的老师物理 `UserIntents` 经 Python 直连管道原样灌回免 V8 的 `krebs`，逐帧校验控制器进度、存活 `creep` 坐标/能量与建筑/工地状态 **`100%` 完全一致**。
2. **M1 · 单房全裸原生 API 行为克隆**
   - 录满训练轨迹并在 Apple M4 MPS 上训出 BC 模型，16 张盲测图有效通关率 `≥ 85%`、中位耗时 `≤ 1.15x` 老师，附可视化回放。
3. **M2 · PPO 断奶竞速反超现役 `screeps-bot`**
   - 并行环境 PPO 微调，16 张盲测图 `100%` 通关且平均/中位 $T_{\text{RCL3}}$ 正面快于现役 `screeps-bot`。
