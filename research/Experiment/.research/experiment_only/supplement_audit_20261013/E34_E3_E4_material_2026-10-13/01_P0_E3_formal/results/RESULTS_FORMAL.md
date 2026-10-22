# E3_AV2_v1 技术结果

**阶段：** FORMAL｜**性质：** 技术结果记录，**不是**论文章节、不是 Discussion
**`writing_authorized = false`｜`manuscript_export_enabled = false`**

本文件由正式矩阵的产物生成/核对：`results/formal_matrix/`。
凡是本文件中的数字，都能在下列文件中逐行复算：

| 内容 | 文件 |
|---|---|
| 冻结与门禁核对 | `results/formal_matrix/freeze_verification.json` |
| 密封面板门禁 | `results/formal_matrix/formal_panel_gate.json` |
| 逐单元轨迹与检查点清单 | `results/formal_matrix/units/<order>_seed<seed>.json` |
| 样本级指标原始行 | `results/formal_matrix/units/<order>_seed<seed>.csv` |
| 完整 learner 状态 | `results/formal_matrix/checkpoints/<unit>/M<k>.npz` |
| 主终点与区间 | `results/formal_matrix/reports/primary_contrast.json` |
| 独立复算 | `results/formal_matrix/reports/independent_recomputation.json` |
| 表与图 | `results/formal_matrix/tables/`、`results/formal_matrix/figures/` |
| 运行期源码身份 | `results/formal_matrix/source_identity.json` |

---

## 1. 冻结量（正式矩阵启动前即固定）

| 项 | 值 |
|---|---|
| 协议 | E3-AV2-DESIGN-v1.0 |
| `protocol_hash`（冻结）= 运行期重算 | `0de8f206967f350602a5c79d9d5b96a495f788033a3e9c019bad9cb59fb71009` |
| 执行配置哈希（10 个单元逐行相同） | `5df34098cebd2498e72fa82a4a85c1c25d8260b5c41f05c0088335a633497a7a` |
| 城市（D1..D4） | PIT, MIA, ATX, DTW |
| 保留外部域（未加入） | PAO, WDC |
| split manifest sha256 | `5800a3b470434df5d587772f031a0ecd05cd3a9395dc976312be85c958dd71eb` |
| inventory sha256 | `6f50da312e7682e46486670e3d3e90497d70920c6ff58d2347175e33d3566368` |
| 正式种子 | 71001–71005 |
| 顺序 | forward_then_first_city_return / reverse_then_first_city_return |
| 方法 | Frozen, Sequential, FIFO, Reservoir |
| 更新预算 | 预训练 1000；每阶段 1000；每 order 5 阶段（每方法每 order 5000） |
| 回放预算 | 100,000,000 B（1,135 槽，88,064 B/槽） |
| 主终点 | `focal_ADE_m` @ `M3_before_return`，旧三城 |
| 主对比 | FIFO − Reservoir |
| bootstrap | paired crossed seed × provenance group，10,000 次，RNG 91301 |

冻结记录**不声称**这四城最好、最不同或最有代表性；PAO/WDC 通过全部门禁但被保留，
正式矩阵不得因结果加入。

### 1.1 源树哈希差异：分类、修复与统一修订（如实记录）

第一次正式尝试启动时重算的源树哈希与冻结记录**不一致**（`a89944df…` 对 `03969903…`）。
逐项核验为一致的量：`protocol_hash`、split manifest、inventory（全部逐位相同）；
唯一在冻结时点之后有写时间的文件是 `scripts/run_preformal.py`。

**该差异的最终判定是 B 类（科学执行依赖），不是 A 类。** 第一版分类脚本只解析了
`ImportFrom.module` 而丢掉了被导入的名字，因此漏掉了 `scripts/run_formal.py` 第 105 行
`from run_preformal import (GpuSampler, RssSampler, check_ade_recompute, check_checkpoint_restore,
check_frozen_unchanged, check_role_disjointness, check_shared_m0, evaluate_and_capture,
load_manifest, pooled_dataset)`——这 10 个符号**全部在正式路径上被使用**。因此那次尝试的
3 个单元不能进入正式记录，已移入只读归档：

```
results/formal_matrix_invalidated_by_source_revision/   （48 文件 / 2.31 GiB / 3 单元 + INVALIDATION.json）
```

修复动作：在**统一源码版本**下重做整条链——canonical 源树
`96d44a15fd870c9446c99a571717391fcf1b851800c6b6a0074b8e563149e740`（20 文件）→ 重新
preformal（`results/preformal_unified_source/`，PASS，独立验证 38/38）→ 重新冻结 →
正式矩阵从 0/10 重跑 10/10。失效尝试的算力只进 `invalidated_compute_accounting`，
不与本次结果混用。

### 1.2 第二次修订（revision 5）：断点续跑聚合缺陷

10 个单元全部训练完成后，正式驱动在**跨单元聚合**处失败：

```
PairingError: missing cell for seed=71001 order=forward_then_first_city_return
city=PIT checkpoint=M3: paired inputs must be complete
```

原因不是数据缺失，而是驱动的一个缺陷：单元循环里的"该单元已完成则跳过"分支**没有把该单元
已落盘的行读回聚合列表**。第一次尝试是单进程跑完全部 10 个单元，所以聚合完整；09-24 那次
是在 8 个单元已被前一个进程训练完之后重启的，于是 `all_metric_rows` 只含本进程训练的 2 个单元。

修复只动这一处：跳过的单元用新助手 `_resume_unit_rows` 读回它自己的行文件与记录
（`scripts/run_formal.py`），训练、评测、指标、估计量、面板、城市、种子、顺序、更新数、
bootstrap 均未改动。回归测试 `tests/test_formal_resume.py`（3 项：行与记录读回、
同一 scenario 身份重复即停止、只有记录没有行即停止），扩展套件 **191 passed**。

修订记录写入 `protocol/PROTOCOL_FREEZE.json` 的 `revision`（revision 5，
`previous_record_sha256`、归档 `protocol/PROTOCOL_FREEZE.revision4.json`、
`formal_matrix_started_before_this_revision: true`）。`protocol_hash` **未变**；
10 个单元的行文件里 `protocol_hash` / `source_hash` / `split_hash` 三列**逐行相同**，
即全部单元出自同一执行配置，不存在跨版本混用。聚合本身随后由
`REPORTS/independent_recomputation.json` 从原始行独立重建并逐项对齐（见 §7）。

---

## 2. 正式矩阵执行

10 个单元（5 seeds × 2 orders），每单元 145,080 条样本级指标行，共 1,450,800 行；
`invalid_reason` 非空的行数：**0**。

| 单元 | 训练秒 | 单元总秒 | 指标行 |
|---|---|---|---|
| forward…seed71001 | 20,976.0 | 22,388.2 | 145,080 |
| reverse…seed71001 | 18,425.8 | 18,981.8 | 145,080 |
| forward…seed71002 | 11,834.0 | 12,384.0 | 145,080 |
| reverse…seed71002 | 11,771.3 | 12,328.2 | 145,080 |
| forward…seed71003 | 11,659.1 | 12,216.9 | 145,080 |
| reverse…seed71003 | 11,901.0 | 12,489.4 | 145,080 |
| forward…seed71004 | 12,848.5 | 13,445.9 | 145,080 |
| reverse…seed71004 | 11,597.7 | 12,164.3 | 145,080 |
| forward…seed71005 | 11,556.7 | 12,102.9 | 145,080 |
| reverse…seed71005 | 11,745.6 | 12,295.0 | 145,080 |

单元级判据（在 10 个单元上全部 PASS，逐单元记录在 `units/*.json` 的 `checks`）：

* `frozen_unchanged`：`Frozen` 权重哈希在 M0..M4 全部相同
  （`8d1f846d0c836ec2094727ea3258dfc900167401ff3e702e86f9fb16de63f155`，
  `n_distinct_hashes_across_checkpoints = 1`，`frozen_updates_counter = 0`）——10/10 PASS；
* `shared_m0`：四方法在 M0 的权重与优化器哈希两两相同——10/10 PASS；
* `role_disjointness`：训练池与密封评价面板角色不相交——10/10 PASS；
* `checkpoint_restore`：检查点落盘后重新加载可复现——10/10 PASS；
* 每个检查点在**密封的** `formal_evaluation` 面板（4,030 场景：PIT 1001 / MIA 1018 /
  ATX 1005 / DTW 1006）上评价全部四城；尚未学习的域标为前向泛化，不叫遗忘。

---

## 3. 主终点

`ΔE = mean_old_cities(FIFO − Reservoir)` @ `M3_before_return`，`focal_ADE_m`（米）：

| 量 | 值 |
|---|---|
| 点估计 | **+0.0489925576101002 m** |
| 95% paired crossed bootstrap | **[−0.007534019649397865, +0.10635255503936042]** |
| resamples / RNG | 10,000 / 91301 |
| 每 seed | 71001: +0.00290605, 71002: −0.01646494, 71003: +0.11715855, 71004: +0.03238292, 71005: +0.10898021 |
| 每城分组数 | ATX 52, DTW 89, MIA 46, PIT 57 |
| FDE 次终点（同式） | +0.1434303763110438，区间 [−0.03258655805568456, +0.31019412585771716] |

正值有利于 Reservoir。区间包含 0；**本记录不据此区间作等价性声明**
（`equivalence_claims = false`，冻结时即如此）。

四方法在 M3 旧三城上的原始均值（米，供核对）：

| 方法 | 均值 | 每 seed |
|---|---|---|
| Frozen | 3.7593 | 3.7583 / 3.7463 / 3.8667 / 3.6770 / 3.7483 |
| Sequential | 3.4181 | 3.4310 / 3.3898 / 3.4241 / 3.3368 / 3.5086 |
| FIFO | 3.4599 | 3.4188 / 3.4499 / 3.4949 / 3.3932 / 3.5429 |
| Reservoir | 3.4110 | 3.4159 / 3.4663 / 3.3777 / 3.3608 / 3.4339 |

---

## 4. 相对首次掌握的遗忘

`F = E[M3] − E[τ_o(d)]`，旧三城，两 order 先平均再对 seed 平均；τ 取该城市在
`stage_sequence` 中的阶段（forward: PIT→M0, MIA→M1, ATX→M2；reverse: DTW→M0, ATX→M1, MIA→M2）。
表中"τ=M4"的单元**不参与**该对比——M4 是返回阶段，不属于"首次掌握"。

| 方法 | F（米） |
|---|---|
| FIFO | +0.06421742946990064 |
| Reservoir | −0.012963740298375132 |
| FIFO − Reservoir | **+0.07718116976827577** |

逐 (order, city) 分解（两方法，均值）：

| 方法 | order | city | τ | E[M3] | E[τ] | F |
|---|---|---|---|---|---|---|
| FIFO | forward | MIA | M1 | 3.5670 | 3.5978 | −0.0308 |
| FIFO | forward | ATX | M2 | 3.3360 | 3.3407 | −0.0046 |
| FIFO | reverse | ATX | M1 | 3.3330 | 3.3932 | −0.0602 |
| FIFO | reverse | MIA | M2 | 3.5043 | 3.4535 | +0.0507 |
| Reservoir | forward | MIA | M1 | 3.5138 | 3.6766 | −0.1628 |
| Reservoir | forward | ATX | M2 | 3.3302 | 3.3460 | −0.0158 |
| Reservoir | reverse | ATX | M1 | 3.2899 | 3.4673 | −0.1774 |
| Reservoir | reverse | MIA | M2 | 3.4395 | 3.4908 | −0.0514 |

`Frozen` 的 F 恒为 0（不更新，逐位相同）。约束：M3 绝对误差更低**不必然**表示相对自身
历史退化更小；不把"未曾学会"写成"后来忘了"。

---

## 5. 新域适应与返回曲线

**首次接触某域的进步**（该方法在该城自己的阶段检查点上，`Frozen − 方法`，米；正=该法优于
未训练的基线）：

| order | 检查点 | 城市 | Frozen − Sequential |
|---|---|---|---|
| forward | M0 | PIT | +0.0000 |
| forward | M1 | MIA | +0.4416 |
| forward | M2 | ATX | +0.5617 |
| forward | M3 | DTW | +0.8543 |
| reverse | M0 | DTW | +0.0000 |
| reverse | M1 | ATX | +0.3054 |
| reverse | M2 | MIA | +0.3868 |
| reverse | M3 | PIT | +0.6243 |

M0 处两者相同是设计使然：四方法共享同一 M0。从未训练过的城在 M3 上：
forward/DTW Frozen 4.2412 对 Sequential 3.3869；reverse/PIT Frozen 3.7813 对
Sequential 3.1570（米）。

**返回旧城后的误差—更新数曲线**（RET0 → RET1000，每 250 次更新一个快照；旧三城，
每条曲线先按城市内 scenario-equal 聚合，再对 30 条曲线取梯形 AULC）：

| 方法 | AULC（米） | RET0 | RET1000 |
|---|---|---|---|
| Sequential | 3.3540 | 3.4181 | 3.3233 |
| FIFO | 3.3916 | 3.4599 | 3.3678 |
| Reservoir | 3.3984 | 3.4110 | 3.3430 |

`Frozen` 没有返回阶段（不施加任何更新），只有 RET0 = 3.7593，因此**没有** AULC 可比。
本记录不预设恢复阈值，不报告单一"恢复时间"。

---

## 6. 回放暴露与成本

回放审计逐阶段记录在 `units/*.json` 的 `replay_audit`
（10 单元 × 各阶段，字段含 `capacity_slots`、`billed_bytes`、`seen_count`、
`evictions`、`duplicate_offers`、`city_counts`、`content_hash`、`source_counts`）。
全 10 单元、全部阶段合计：

| 策略 | 槽位实例合计 | evictions 合计 | 出现过的城市 |
|---|---|---|---|
| FIFO | 45,400 | 522,300 | ATX, DTW, MIA, PIT |
| Reservoir | 45,400 | 112,644 | ATX, DTW, MIA, PIT |

两策略容量与计费相同（1,135 槽 × 88,064 B = 99,952,640 B ≤ 100,000,000 B），
`duplicate_offers = 0`；`source_counts` 在阶段边界处记录（未在阶段内插值）。

资源（`reports/resource_report.json`）：

| 项 | 值 |
|---|---|
| 设备 | NVIDIA GeForce RTX 4090（25,756,696,576 B，结束时空闲 24,104,665,088 B） |
| 进程 RSS 峰值 / 结束 | 1,656,901,632 B / 4,039,682,688 B |
| 面板预热 | 4,030 场景，121.78 s，30.22 ms/场景 |
| 池规模 | PIT 4038/4104, MIA 4043/4152, ATX 4078/4001, DTW 4051/4055（core/return） |
| 运行期源码身份 | `source_identity.json`：start = end = 冻结修订，`verdict = PASS` |

**成本与取舍**：10 个单元训练合计 **134,315.6 s（约 37.31 h）**，加评测与数据构建后单元总
**140,796.6 s（约 39.11 h）**；本次（断点续跑后的）聚合重建额外 1102.2 s，其中密封面板加载
121.8 s、训练池与 return 池重建约 12 min（每个进程启动都要重建一次，另计而不混入单元耗时）。
09-23 19:48 之后重启过一次队列：9 号单元中断时已训练的约 1.8 h 无产出，
记为损失而不是进度。

---

## 7. 独立复算

由 `scripts/recompute_formal.py` 从**样本级原始行**（1,450,800 行）重建全部主量与区间，
不使用训练器 summary，不加载模型、不重跑训练：

| 核对项 | 报告值 | 复算值 | delta |
|---|---|---|---|
| 主终点 | +0.0489925576101002 | +0.0489925576101002 | 0.0 |
| bootstrap 点 | — | +0.04899255761010036 | 0.0 |
| 区间下/上 | −0.007534019649397865 / +0.10635255503936042 | 同 | 逐位相同 |
| 每 seed | 5 个值 | 同 | `max_abs_delta = 0.0` |
| FDE 次终点 | +0.1434303763110438 | +0.143430376311044 | 1.94e−16 |
| 原始预测重算 ADE 聚合 | `max_abs_delta_m = 0.0` | — | 0.0 |
| resamples | 10,000（报告自记） | 10,000（本次） | 一致 |

**verdict：PASS**（`reports/independent_recomputation.json`）。

---

## 8. 边界

* 本实验**未**重跑、未覆盖 E1/E2；`reference/charter_v1/` 只读。
* 未加入保留外部域，未重切评价面板，未按结果增加种子或延长计划。
* 无效预测（NaN/Inf 等）保留在记录中并计入分母，未删除、未插值；本次为 0 行。
* 第一次尝试（源树哈希不一致）的 3 个单元只读归档，**未**与本次结果混用；
  其算力单独记账。
* `scripts/run_formal.py` 的断点续跑聚合缺陷已修复并记为 revision 5，
  `protocol_hash` 与全部单元行未变；详细差异见 §1.2 与冻结记录的 `revision` 块。
* 聚合阶段曾以 v1 写盘一次并生成本文件对应报告；因该缺陷，v1 报告不是最终记录，
  最终记录以 `source_identity.json` 中 `verdict = PASS` 的那次为准。
* 未写任何论文正文、摘要、Discussion；`writing_authorized` 全程为 `false`。
