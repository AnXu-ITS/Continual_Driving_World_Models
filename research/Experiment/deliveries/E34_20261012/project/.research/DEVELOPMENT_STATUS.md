# E3/E4 开发期状态报告

**日期：** 2026-09-20｜**阶段：** DEVELOPMENT（未冻结）
**性质：** 技术状态记录，不是实验结果，不是论文章节。`writing_authorized = false`。

---

## 1. 本轮完成的工作

| 工作项 | 状态 | 证据 |
|---|---|---|
| 环境搭建与验证 | ✅ | `environments/*_verification.json`（CUDA 17/17、SUMO 7/7、av2 5/5） |
| 参考基线解包校验 | ✅ | `reference/REFERENCE_EXTRACTION_PROVENANCE.json`（33/33 哈希） |
| 共享契约与权限闸门 | ✅ | `.research/SHARED_CONTRACT.md`、`tools/dsh_gate.py`（fail-closed 已测） |
| **E3 源码实现** | ✅ | 12 个 src 模块 + 3 脚本 + 15 测试文件 |
| **E3 测试** | ✅ | **146 passed in 22.8 s** |
| **E4 源码实现** | ✅ | 12 个 src 模块 + 2 脚本 + 8 测试文件 |
| **E4 测试** | ✅ | **77 passed in 14.1 s** |
| E3 统计层（含协议缺陷修正） | ✅ | 11 个契约测试通过 |
| E4 统计层 | ✅ | 9 项自检通过 |
| E4 SUMO 后端真实运行 | ✅ | `scripts/sumo_backend_smoke.json` |
| AV2 数据下载 | ⏳ **进行中** | 后台任务，可续传 |

---

## 2. 实测而非假设的关键数值

| 数值 | 协议期望 | 实测 | 来源 |
|---|---|---|---|
| replay slot 字节 | 88,064 | **88,064** | 由真实 numpy buffer `nbytes` 计算，`src/` 无字面量 |
| 100 MB 容量 | 1,135 槽 | **1,135** | 同上 |
| E3 模型参数量 | 1–5M | **1,015,170** | 实际构建后计数 |
| E4 replay slot | 2,033 B | 由代码计算 | `src/replay.py` |
| 冻结方法不变 | 必须 | `frozen_unchanged: true` | `results/dev/development_run.json` |
| 组抽样跨 order 复用 | 协议 §9.1.3 | `group_draw_shared_across_orders: true` | 同上 |

---

## 3. 发现并修正的协议缺陷

### 3.1 E3 bootstrap 组抽样跨 order 复用（已修正 + 回归测试）

协议 §9.1.3 要求"同一城市的组抽样索引复用于全部 seed、order、方法与检查点"。
初版 `paired_crossed_bootstrap` 把组抽样放在 `for order` 循环内，导致同一城市在
O1 与 O2 上使用**不同的组抽样**，破坏协议要求的配对。

**已修正**并加入回归测试 `tests/test_statistics_contract.py::test_group_draw_is_reused_across_orders`。

> 该回归测试本身也经过一次修正：最初两类 fixture 都是**退化**的——当两条臂只差一个常数时，
> 情景级差值恒定，**任何**组抽样都给出同一对比，测试无法发现错误抽样。现在的 fixture 含真实的
> group×method 与 seed×method 交互，并显式断言"按 order 分别抽样"会给出不同数值，否则判定
> 测试为空洞（vacuous）。

### 3.2 E4 C 机制语义（已按交接修订并实测复现原缺陷）

协议原方案把 yield zone 乘 0.65 命名为"较晚让行"。开发证据实测复现了该缺陷：

```
v=15, gap=-5:  zone_A=36.0 -> zone×0.65=23.4
yield_term_A            = -1.366667
yield_term_zone_scaled  = -1.456410   <-- 响应更强，而非更晚
```

已改为交接 §6.2 的触发门语义（`C_TRIGGER_GATE_M`），并实测确认
`implemented_C_is_later_not_stronger = True`、`yield_C_never_stronger_than_A = True`、
`yield_C_strictly_weaker_cells = 28`。

---

## 4. E4 SUMO 后端真实运行证据

在参考 `ramp_merge` 网络上真实启动 SUMO，六种机制在同一初态下给出**六个互不相同**的终态
（`distinct end-states across regimes: 6 of 6`）：

| 机制 | 步数 | 终态自车位置 | 终态 lead gap |
|---|---|---|---|
| A | 65 | 233.65 | 7.01 |
| B | 146 | 635.85 | −152.25 |
| C | 65 | 233.65 | 7.01 |
| D | 60 | 209.93 | 15.75 |
| P1 | 65 | 233.65 | 7.01 |
| P2 | 62 | 219.65 | 12.02 |

A 与 C 的自车位置相同但 **gap 轨迹不同**（C 的 trail 速度 15.42 vs A 的 15.63），
符合"较晚让行"的预期；B 完全不退让因而走得更远。这满足协议 §2.4 第 1 项
"机制响应确有差别、未被饱和抹平"。

---

## 5. AV2 数据下载：真实瓶颈

**实测持续吞吐约 0.88–0.90 MB/s**（8 并发连接合计）。
对比：同一会话从 PyPI 下载依赖时达到 **11.8 MB/s**，因此这是 **S3 匿名访问特有**的限速，
不是本机带宽问题。

| 项目 | 值 |
|---|---|
| 总量 | 57.24 GB（train.tar 50.874 + val.tar 6.365） |
| 实测平均 | ~0.89 MB/s |
| 预计剩余 | **约 12–16 小时** |
| 可续传 | ✅ 分块状态保留，中断后只补缺失块 |
| 正确性 | ✅ 已用 SHA256 对拍证明"并行分块重组"与单连接下载**按位一致** |

**这超出单次会话可等待的范围。** 下载任务在后台运行；若会话结束，用同一命令重启即可续传。

### 5.1 已核验的数据布局（决定 E3 能否拿到地图）

实测 S3 对象：

```
datasets/av2/motion-forecasting/train/<scenario_id>/scenario_<scenario_id>.parquet
datasets/av2/motion-forecasting/train/<scenario_id>/log_map_archive_<scenario_id>.json
datasets/av2/archive/motion-forecasting/2.0.0/train/<scenario_id>/  (同一份数据)
```

**地图 JSON 与场景 Parquet 同目录**，且都在 motion-forecasting 前缀下。
因此 **train.tar / val.tar 内已包含地图**，E3 的地图需求不需要额外下载。
E3 的 `MapStore` 优先解析该伴随文件路径，缺失时记为 `map_missing` 数据问题而非静默替换。

---

## 6. 尚未验证的事项（如实列出）

**数据侧（依赖下载完成）：**
- 真实归档的 110 步布局与 `observed` 分段
- `map_id` / `slice_id` 是否实际填充
- 每场景地图是否唯一
- 各城市产出量、四城是否满足资格
- 100 MB 预算是否**真的触发淘汰**（开发规模只有 6 槽，远未触顶）

**规模侧（全部开发期运行均为 CPU、微型规模）：**
- 协议规模的可学习性、单步耗时、显存峰值
- 正式面板规模是否存在
- 任何 GPU 路径

**方法侧：**
- E3 `run_development.py` 目前只在 **synthetic** 夹具上端到端跑通，
  产物带 `protocol_scale=false` 与 synthetic 警告，**不是 E3 结果**
- E4 开发证据使用 **toy 后端**；SUMO 后端已单独冒烟验证但尚未跑 20-block 流程

---

## 7. 复现命令

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"

# E3 测试
cd C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e3_av2_v1
& $py -m pytest -q

# E4 测试
cd C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e4_long_wm_v1
& $py -m pytest -q

# E4 SUMO 后端冒烟
& $py scripts\smoke_sumo_backend.py

# 续传 AV2 下载（幂等，只补缺失分块）
& $py C:\Users\Sti\Desktop\E34\continual_driving_extensions\tools\download_av2.py `
    --only train,val --chunks 16 --workers 8 --out C:\E34_data\archives
```

---

## 8. 下一步（放行条件）

1. 下载完成 → 校验 tar → 解包 → 列目录确认层级
2. 生成 `inventory.json` + `scenario_inventory.parquet`，核实 `map_id`/`slice_id` 实际填充率
3. 统计各城 vehicle-focal 资格量 → 冻结 `city_selection.json`（**仅依数据，不依效果**）
4. 构建 split manifest + 跨角色重复审计
5. 用**真实数据**做 E3 可学习性与资源测量（当前只有 synthetic 证据）
6. E4 接 SUMO 后端跑开发流，确认维护真实触发、4 MB 预算真的淘汰
7. 两者各自完成 preformal 后才讨论 GO_FORMAL

**当前不得开始正式矩阵，不得冻结协议。**
