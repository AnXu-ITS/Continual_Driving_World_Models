# E3_AV2_v1 技术交接

**阶段：** FORMAL｜**性质：** 技术交接，**不是**论文章节、不是 Discussion
**`writing_authorized = false`｜`manuscript_export_enabled = false`**

本文件回答四件事：**做了什么、局限在哪、怎么复算、需要用户审什么**。
数字结果见 `results/RESULTS_FORMAL.md` 与 `results/formal_matrix/reports/`。

---

## 1. 做了什么

### 1.1 正式矩阵

| 项 | 值 |
|---|---|
| 单元 | 5 seeds × 2 orders = 10 条方法轨迹（每 seed/order 预训练一次 M0） |
| 每单元 | 预训练 1,000 次更新 + 4 个阶段 × 1,000 次更新（每方法 5,000 次） |
| 方法 | Frozen / Sequential / FIFO / Reservoir |
| 城市（D1..D4） | PIT, MIA, ATX, DTW |
| 评价面板 | 密封的 `formal_evaluation`：4,030 场景（PIT 1001 / MIA 1018 / ATX 1005 / DTW 1006） |
| 检查点 | M0..M4 + 返回阶段 0/250/500/750/1000 快照 |
| 回放预算 | 100,000,000 B（1,135 槽 × 88,064 B） |
| 主终点 | `focal_ADE_m` @ M3_before_return，旧三城 |
| 主对比 | FIFO − Reservoir，paired crossed bootstrap，10,000 次，RNG 91301 |

### 1.2 源树哈希差异：B 类判定 → 统一修订重跑 → 聚合缺陷修复

第一次正式尝试启动时重算的源树哈希与冻结记录**不一致**：

```
frozen      a89944df6f0b5003005a425c5e19c6dd8baedd93651a816ec583e185889c59df
recomputed  0396990345260a062df2280b7ed2454231af87ceb89d9133dbad3f911782bdfb
```

同时核验为**逐位一致**：可执行配置 `protocol_hash`、split manifest sha256、
inventory sha256。冻结列表中唯一在冻结时点之后有写时间的文件是 `scripts/run_preformal.py`。

**判定不是 A 类。** 第一版分类脚本只解析 `ImportFrom.module`、丢掉了被导入的名字，
因此漏掉了 `scripts/run_formal.py` 第 105 行的
`from run_preformal import (...)`——被导入的 10 个符号（`evaluate_and_capture`、
`load_manifest`、`pooled_dataset`、四个 check 与两个 sampler）**全部在正式路径上使用**。
所以那次尝试的 3 个单元不能进入正式记录，已只读归档为
`results/formal_matrix_invalidated_by_source_revision/`（48 文件 / 2.31 GiB + `INVALIDATION.json`），
其算力单独记账、不与本次结果混用。

随后的修订链（全部记录在 `protocol/PROTOCOL_FREEZE.json` 的 `revision` 块）：

| 修订 | 源树哈希 | 原因 |
|---|---|---|
| revision 4（revision 3 的更正） | `96d44a15…` | 把冻结绑定到扩展声明的 20 文件 canonical 执行面；整条链在统一版本下重做（重新 preformal → 重新冻结 → 10/10 重跑） |
| **revision 5** | **`08b92ac4…`** | 修复断点续跑聚合缺陷（见 §1.3）；`protocol_hash` 未变，10 个单元行文件的 `protocol_hash`/`source_hash`/`split_hash` 三列逐行相同 |

### 1.3 断点续跑聚合缺陷（已修复，revision 5）

10 个单元训练完成后，驱动在**跨单元聚合**处失败：`PairingError: missing cell for
seed=71001 order=forward_then_first_city_return city=PIT checkpoint=M3`。
原因是单元循环里"该单元已完成则跳过"的分支**没有把该单元已落盘的行读回聚合列表**：
第一次尝试单进程跑完 10 个单元所以聚合完整，而本次是在 8 个单元已由前一进程训练完之后
重启的，于是聚合只看到本进程训练的 2 个单元。

修复方式：跳过的单元用 `_resume_unit_rows` 读回自己的行文件与记录；训练、评测、指标、
估计量、面板、城市、种子、顺序、更新数、bootstrap 一律未改。回归测试
`tests/test_formal_resume.py`（3 项），扩展套件 **191 passed**。
聚合结果由独立复算逐项对齐：主终点 delta `0.0`、每 seed `max_abs_delta = 0.0`、
FDE delta `1.94e−16`、verdict **PASS**。

### 1.4 交付物

`completion_manifest.json`、`artifact_hashes.json`、`run_attempt_index.json`、
`reports/independent_recomputation.json`、`reports/tables_and_figures.json`、
`tables/`、`figures/`（3 图）、`source_identity.json`、`throughput_accounting.json`、
`audit_in_flight.json`。由 `scripts/validate_package.py` 判定（verdict **PASS**），
**不以驱动退出码 0 作为验收**；`delivery_status.py` 报告 **25/25 到位、0 欠账**。

> 交付索引本身修正过三处：`make_figures.py` 写的是 `reports/tables_and_figures.json`
> 而不是根目录；`run_formal.py` 写的表名是 `tables/stage_city_ade_fde.csv` 而不是索引里
> 写的 `stage_city_matrix.csv`；`source_identity.json` 未被登记因而被报成"意外产物"。
> 索引与脚本产物对齐后，欠账由 3 变 0。

---

## 2. 局限（不得粉饰）

* **吞吐记录是事后重建的。** 本次尝试没有在运行中生成 `throughput_accounting.json`；
  现在的版本由运行自己的单元记录（`train_seconds`、`elapsed_seconds`）与报告里的面板预热
  数据重建，并明确区分"实测"与"两个实测值之差"，不编造它无法支撑的分阶段拆分。
  实测合计：训练 **134,315.6 s（37.31 h）**，单元总计 **140,796.6 s（39.11 h）**，
  评测+落盘 **6,481.0 s**，面板预热 121.8 s（4,030 场景，30.22 ms/场景）。
* **成本是 I/O 主导的。** 早期运行中实测稳态约 8.28 MiB/s、约占满一个 CPU 核；
  每方法每次更新约 1.06 s 花在读取场景与地图上。原因：`E3ScenarioDataset` 的 LRU 缓存为
  `cache_size = 256`，而每城池约 4,038 场景且更新抽到不同场景，多数读取不命中。
  缓存大小与加载路径属冻结配置与冻结源码，**未改动**。
* **一次中断损失。** 09-23 19:48 之后队列被杀，`forward…seed71005` 已训练的约 1.8 h
  没有产出，该单元重训；这段时间记为损失而不是进度。单元记录里的 `units_started = 11`
  就是这个重训（10 个单元 + 1 次重跑），不是 11 个单元。
* **单 seed 无法给出区间宽度。** 本实验用 5 个 seed，较 preformal 的单 seed 已有改善；但
  "5 个 seed × 10,000 次重采样"不等于大量独立证据，区间只反映训练随机性与所定义场景组的
  有限抽样变异，不能外推为"所有城市"的随机抽样推断。
* **两个 order 是固定条件**，不是同一轨迹的独立重复；分析保留它们之间的依赖。
* **编码器的时间歧义**（历史被压实，无法区分"origin 刚观测"与"很久前观测"）是已记录的
  数据表示局限，未被消除。
* **不做等效性、因果中介、真实驾驶安全或城市风格因果归因**；`equivalence_claims = false`。
* 无效预测（NaN/Inf）保留在记录并计入分母，未删除、未插值；本次为 **0** 行。

---

## 3. 怎么复算

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"
$e3 = "C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e3_av2_v1"
cd $e3

# 1) 独立复算：从逐单元样本级原始行重建 city/order/seed 均值、主效果量与区间
& $py scripts\recompute_formal.py --out results\formal_matrix

# 2) 表与图（3 组：阶段×城市、保持 vs 适应、返回曲线与回放来源）
& $py scripts\make_figures.py --out results\formal_matrix

# 3) 交付验收
& $py scripts\validate_package.py --out results\formal_matrix

# 4) 测试套件
& $py -m pytest
```

复算脚本**不加载模型、不重跑训练**；它只读 `units/*.csv` 的样本级行，走
`src/statistics.py` 的规范估计器。若存储的行与报告不符，verdict 变为 `REVIEW`。

---

## 4. 需要用户审查的事项

1. **修订链是否接受**（§1.2、§1.3）。源树哈希差异被判为 **B 类**（科学执行依赖），
   因此整条链在统一版本下重跑；随后因驱动的一个**断点续跑聚合缺陷**做了 revision 5。
   `protocol_hash` 未变、10 个单元的行文件哈希三列逐行相同、聚合由独立复算逐项对齐，
   但"正式矩阵跑完后仍有一次源码修订"这件事需要人判断是否接受。
2. **主区间类型**：paired crossed bootstrap 已在冻结时设固定，不因结果更换；审查者应确认
   这一选择在正式前确实是预定的。当前区间 **[−0.0075, +0.1064]** 包含 0，
   **本记录不作等价性声明**。
3. **成本**：见 `throughput_accounting.json`（事后重建，已注明）。若审查者希望缩短后续同类
   运行，可考虑提高 `cache_size` 或做批量预取——两者都是冻结配置/加载路径的改动，本轮
   **未做**，且必须对全部单元一致应用。
4. **返回阶段快照是否纳入阶段×城市矩阵**：已纳入并以虚线区分（此前版本会静默丢弃，
   已修复并加测试）。
5. **09-23 09:19 与 09-24 的两次中断**：前者使第 9 单元重训（损失约 1.8 h 算力），
   后者暴露聚合缺陷。两次都在本文件与 `RESULTS_FORMAL.md` 中如实记录，没有被写成正常进度。

---

## 5. 边界

* 未重跑、未覆盖 E1/E2；`reference/charter_v1/` 只读。
* 未加入保留外部域 PAO/WDC，未重切评价面板，未按结果增加 seed 或延长计划。
* 未写论文正文、摘要、Discussion；`writing_authorized` 全程 `false`。
* 完成技术交付后停在 `WAITING_FOR_USER_OPTIMIZATION`。
