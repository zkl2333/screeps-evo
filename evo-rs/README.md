# evo-rs

纯 Rust 免 V8 直连 `krebs` 物理与寻路引擎的 1,404 维零角色连续微操神经进化引擎（现役主线，相比 Node.js V8 版提速 **`15~17x`**）。

> 术语约定：对齐 Screeps 官方汉化——`spawn` 译为母巢、`extension` 译为扩展、`storage` 译为仓库、`terminal` 译为终端、`tower` 译为塔、`rampart` 译为城墙、`constructedWall` 译为建筑墙壁；`creep`、`tick`、`Link`、`Shard` 保留英文。

## 核心架构与特性

- **零 V8 与零外部 crates.io 依赖**：仅直接链接本地 `krebs` 的 `util`、`pathfinder`、`engine` 三个 crate（不依赖 `runtime` 或 `v8`），纯 Rust `std` 离线可编译。
- **单进程多核线程池**：基于 `std::thread::scope` + `AtomicUsize` 任务队列实现无锁并行仿真调度。
- **零拷贝 COW 内存分支续跑**：利用 `krebs::engine::world::World` 的 COW `Arc` 快照与确定性驱动状态克隆，支持多级漏斗无缝续跑且比特级等价。
- **3 段精确因式分解脚部打分**：每 `tick` 预计算候选格（16 维）与 `creep`（8 维）投影，内层仅算 4 个成对交互权重，与完整 `28x16` 矩阵误差 `< 1e-11`。
- **纯赛博孟德尔零人工拐杖进化**：无硬编码孵化急救、无基建覆写、无器官解锁偏置或人工门控唤醒，工地紧迫度仅由建造进度驱动；`0 tick` 母巢迁址、扩展与仓库选址、主动丢能接力、母巢续命（`renew`）、0 移坐矿重工拖车牵引（`pull`）及跨房外矿采掘均由连续网络自发涌现。
- **`--world speedrun` 公平速通赛场模式**：
  - 主房固定生成在星区腹地双矿房间，周围展开 **2 圈共 11 间外矿**（全图 18~21 颗能量矿）；
  - 遵循无入侵者公平速通规则，禁用 `genInvaders` 与 8 项无关全局 MMO 定时任务（保留 `roomsForceUpdate`），并冻结赛场边界外房间以消除无关算力损耗。
- **三核周期退火 `Sep-CMA-ES` + 外科器官移植 + 5 桶生态位保种**：
  - 同时维护全能中心（`general_cma`）、单图极速中心（`sprint_cma`）与多图破壁先锋中心（`multi_cma`），每连续停滞 4 代自动回锚至细步长退火精调，配合 8 器官块交叉、跨流派 1~2 器官外科定向移植、`28,000 tick` 中盘基建冲刺晋级保护与 `f64` 双精度无损权重落盘；
  - 精英库按 **5 桶生态位**保留多样性并执行表型去重与双图冲刺锁席：总分榜（`top`）、高容量基建（`infra`，综合能量容量、仓库与容器建设）、外矿采掘与预定（`remote`）、单图极速与多图破壁冲级（`sprint`）以及最弱图保底（`floor`）。
- **三刀零损提速与 `50,000 tick` 冲线停表**：
  - **缓存精英直通**：3 级漏斗从第 2 代起，上代精英的确定性满时长评测结果直接进入决赛池，不再重复仿真，保证跨代最优适应度单调不降；
  - **5 级冲线与灭族早停**：达成 5 级控制器立即停表并保留 `(max_ticks - rcl5_tick) * 120.0` 速通加分；仅在永久掉回 `RCL 0` / 失控（`time > 2`）时提前止损，绝不在 `RCL >= 1` 期间误停以保护母巢自然回能；
  - **多精英断点热启动**：`--warm-start` 自动展开检查点中的 `champion` 与全部去重 `elites` 注入首代种群，同时兼容单基因组权重 JSON。

## 第四～五轮公平速通里程碑实证战果

训练配置：`--world speedrun`、6 张训练图（种子 `5, 13, 7, 2, 10, 3`）、`50,000 tick`、40~45 代多中心竞速与器官移植进化（`totalErrors = 0`）：

| 维度 | 实测结果 | 对应归档权重 |
| --- | --- | --- |
| 公平大图单图 5 级破关（种子 5） | **`46,066 tick` 升满 5 级**（`793 tick` 升 2 级、`7,141 tick` 升 3 级、`20,892 tick` 升 4 级、`46,066 tick` 升满 5 级；落盘 JSON 确定性复现 `46,147 tick` 升满 5 级），反超早期 `1x1` 5 矿小图的 `46,836 tick` 纪录 | `data/v5-speedrun-r4-50k-6seeds-g40-best-sprint.json` |
| 多图冲 5 级破壁先锋（第五轮 `E10`） | 单套全精度权重在 **3 张大图同时冲上 `33 万 ~ 44 万` 控制器进度**：种子 5 **`440,268`（`75.2%`）**（`24,230 tick` 升 4 级）、种子 13 **`421,818`（`72.1%`）**（`27,354 tick` 升 4 级）、种子 7 **`330,153`（`56.4%`）**（`32,012 tick` 升 4 级） | `data/v5-speedrun-r5-50k-6seeds-g45-best-multi.json` |
| 6 张训练图全能均分与盲测提升（第五轮 `E00`） | 6 图平均控制器进度突破 **`307,476`**（`6/6` 全图零灭族，较第四轮 `+6,994`）；冻结盲测 11 号图控制器进度提升至 **`217,579`**（`44,905 tick` 升 4 级，盲测综合得分较第四轮全能冠军 **`+21.0%`**） | `data/v5-speedrun-r5-50k-6seeds-g45.json` |
| 冻结未见盲测图竞速终验（种子 `11, 19`） | 竞速冠军**两图全活零灭族**：盲测 11 号图 **`36,100 tick` 升 4 级**并建满 **20 座扩展（`1,300` 能量容量）**，盲测 19 号图升上 **3 级（`49,534` 进度）**；盲测平均适应度 **`243,097.4`**（较第三轮翻倍 **`2.00x`**） | `data/v5-speedrun-r4-50k-6seeds-g40-best-sprint.json` |
| 第四轮 40 代全能基线 | 6 图平均控制器进度 **`300,482`**，12 名生态位精英 **`12/12` 全图 100% 存活** | `data/v5-speedrun-r4-50k-6seeds-g40.json` |
| 早期 `1x1` 5 矿小图基线（种子 7） | 纯进化首次冲破 5 级：**`46,836 tick` 升满 5 级** | `data/v5-pure-rcl5-50k-6seeds-g30-elite9-rcl5.json` |

### 已归档权威权重白名单（`data/*.json`）

`evo-rs/.gitignore` 默认忽略实验过程中产生的临时权重、断点与回放文件（`data/*.json`、`data/*.html`），仅通过白名单保留以下 5 个可确定性复现的权威里程碑权重：

1. `data/v5-speedrun-r5-50k-6seeds-g45.json`：第五轮 45 代进化全精度完整归档（含 6 图平均控制器进度 `307,476` 的全能冠军 `E00`、种子 5 破 5 级竞速精英 `E08`、3 图齐超 `33 万` 的多图先锋 `E10` 等 12 名生态位精英及演化历史）。
2. `data/v5-speedrun-r5-50k-6seeds-g45-best-multi.json`：第五轮多图冲 5 级先锋 `E10` 独立全精度权重（种子 5 `440,268` / `75.2%`、种子 13 `421,818` / `72.1%`、种子 7 `330,153` / `56.4%`）。
3. `data/v5-speedrun-r4-50k-6seeds-g40-best-sprint.json`：第四轮公平速通单图竞速冠军（种子 5 `46,066 tick` 升满 5 级，冻结盲测 `11, 19` 双图全活且平均适应度 `243,097.4`）。
4. `data/v5-speedrun-r4-50k-6seeds-g40.json`：第四轮 40 代全能进化完整归档（平均控制器进度 `300,482`，12 名生态位精英全图存活）。
5. `data/v5-pure-rcl5-50k-6seeds-g30-elite9-rcl5.json`：早期 `1x1` 小图 `46,836 tick` 破 5 级历史基线权重。

## 环境准备

在 `evo-rs/` 目录下链接本地 `krebs` 源码仓库（`.krebs` 已被 `.gitignore` 忽略）：

```bash
./scripts/link-krebs.sh
```

脚本优先读取环境变量 `KREBS_ROOT`，未设置时依次查找相对路径 `../../krebs`、`../../../krebs`、`../krebs`。

## 常用命令与一键复现

为了获得最佳原生 CPU 吞吐（结合 `[profile.release]` 的 fat LTO 与单 codegen unit），建议所有 Release 编译与运行均加上 `RUSTFLAGS="-C target-cpu=native"`：

```bash
# 1. 运行全量单元测试与不变式校验（39 项测试：因式分解精度、COW 分支隔离、5 桶生态位、三核退火 CMA、中盘基建冲刺保护、外科器官移植、盲测防火墙、回放导出等）
RUSTFLAGS="-C target-cpu=native" cargo test --release

# 2. 一键复现公平速通冲破 5 级（种子 5：训练内存态 46,066 tick；落盘 JSON 确定性复现 r5=Some(46147)，r2/r3/r4=793/7141/20892）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- eval \
  --world speedrun --seeds 5 --ticks 50000 --score-mode v5 --threads 1 \
  --weights data/v5-speedrun-r4-50k-6seeds-g40-best-sprint.json

# 3. 复现第五轮多图冲 5 级先锋 E10（种子 5,13,7 控制器进度分别达 440,268 / 421,818 / 330,153）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- eval \
  --world speedrun --seeds 5,13,7 --ticks 50000 --score-mode v5 \
  --weights data/v5-speedrun-r5-50k-6seeds-g45-best-multi.json

# 4. 复现第五轮 6 张训练图（5,13,7,2,10,3）全能冠军评测（平均控制器进度 307,476）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- eval \
  --world speedrun --seeds 5,13,7,2,10,3 --ticks 50000 --score-mode v5 \
  --weights data/v5-speedrun-r5-50k-6seeds-g45.json

# 5. 复现冻结未见盲测图终验（种子 11, 19，必须显式传入 --allow-blind-seed）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- eval \
  --world speedrun --seeds 11,19 --ticks 50000 --score-mode v5 --allow-blind-seed \
  --weights data/v5-speedrun-r4-50k-6seeds-g40-best-sprint.json,data/v5-speedrun-r5-50k-6seeds-g45.json

# 6. 复现早期 1x1 5 矿小图 46,836 tick 破 5 级历史基线（种子 7）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- eval \
  --world 1x1 --seeds 7 --ticks 50000 --score-mode v5 --threads 1 \
  --weights data/v5-pure-rcl5-50k-6seeds-g30-elite9-rcl5.json
```

### 多房间 2D 回放导出与交互观看器

`evo-rs` 内置 `replay` 子命令，可将任意 `1x1`、`3x3` 或 `speedrun` 对局的多房间地形、建筑、工地、道路、地面掉落、`creep` 与事件序列导出为紧凑 JSON；配套的 `scripts/build-replay-viewer.py` 可将多场对局打包为离线单文件交互式 2D HTML 观看器（默认优先查找 `EVO_RS_DATA_DIR` 环境变量，其次使用当前仓库 `evo-rs/data` 与 worktree 平级主仓回退，零硬编码本机路径）：

```bash
# 导出公平速通种子 5 的多房间 2D 回放 JSON（每 50 tick 采样一帧）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- replay \
  --world speedrun --seed 5 --ticks 50000 --sample-every 50 \
  --weights data/v5-speedrun-r4-50k-6seeds-g40-best-sprint.json \
  --out data/replay-speedrun-s5.json

# 构建离线单文件 2D 多房间交互观看器 HTML（可通过 EVO_RS_DATA_DIR 或 --weights-dir 指定权重目录）
python3 scripts/build-replay-viewer.py --out data/evo-rs-rcl5-viewer.html
```

### 启动新一轮进化与性能基准

```bash
# 在公平速通赛场运行 50,000 tick 3 级漏斗三核退火进化（支持多精英全精度热启动）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- evolve \
  --world speedrun --seeds 5,13,7,2,10,3 \
  --warm-start data/v5-speedrun-r5-50k-6seeds-g45.json \
  --pop 56 --elites 12 --gens 45 --rungs 14000,28000,50000 \
  --score-mode v5 --threads 10 \
  --out data/v5-speedrun-next.json --checkpoint-out data/v5-speedrun-next-ckpt.json

# 可选：中局母体分支快筛后再做 0 -> rung3 决赛确认
RUSTFLAGS="-C target-cpu=native" cargo run --release -- evolve \
  --world 3x3 --seeds 3,2,7,5,10,13 \
  --pop 48 --elites 12 --gens 20 --rungs 4000,10000,25000 --slice-ticks 9000 \
  --score-mode v5 --threads 10 --out data/v5-slice.json --checkpoint-out data/v5-slice-ckpt.json

# 单核仿真吞吐基准（支持 1x1 / 3x3 / speedrun / both）
RUSTFLAGS="-C target-cpu=native" cargo run --release -- bench-single --world speedrun --seed 5 --ticks 10000

# 多核线程池吞吐基准（6 图 x 8 扰动 = 48 局）
/usr/bin/time -l cargo run --release -- bench-pool --world speedrun --ticks 10000

# COW 内存克隆续跑比特级确定性校验（0 -> 4,000 tick 克隆续跑到 10,000 tick vs 全程直跑）
cargo run --release -- bench-clone --world speedrun --seed 5 --split 4000 --ticks 10000
```
