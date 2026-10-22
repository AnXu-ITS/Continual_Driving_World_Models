# E4_LONG_WM_v1 技术交接

**阶段：** FORMAL｜**性质：** 技术交接，**不是**论文章节、不是 Discussion
**`writing_authorized = false`｜`manuscript_export_enabled = false`**

本文件回答四件事：**做了什么、局限在哪、怎么复算、需要用户审什么**。
数字结果见 `results/RESULTS_FORMAL.md` 与 `results/formal_matrix/reports/`。

---

## 1. 做了什么

### 1.1 正式矩阵

| 项 | 值 |
|---|---|
| 单元 | 5 seeds × {O1, O2} + A20 平稳控制 = 11 条链 |
| 每链 | 20 blocks × 20,000 转移；每 1,000 转移触发 25 次更新（每臂 10,000 次） |
| 共同 M0 | 20,000 转移 / 2,000 次更新，不执行 CBP |
| 方法 | Frozen / Sequential / Reservoir / DualMemoryInspired / ReservoirCBPInspired |
| 回放预算 | 4,000,000 B（1,967 槽 × 2,033 B） |
| 检查点年龄 | 0/4/8/12/20 |
| 探针 | P1/P2；年龄 0/4/8/12/20；u = 0/50/100/250/500；500 次适应更新 |
| `rho` | `1e-05` |

### 1.2 正式启动前的三次已记录修订（冻结记录 revision 3、4）

**revision 3a — 机制 B 的分析角色。** 审计实测：B 的意图相关通道恒等于零
（`yield_gain = 0`），在真实 SUMO 场景里凡机制盲控制器加速度 `a ≤ 0.6`，A/C/D 均能合流、
**B 合流 0/20**。因此主 pooled 行为指标取 **A/C/D**，B 保留在面板内并按自身分母完整报告。
**这是分析角色修订，不是测量修订**：面板、机制集、控制器、安全层、五个年龄都没动。

**revision 3b — 探针在 CUDA 上的阻断缺陷。** `ProbeRunner._fit` 的重参数化生成器建在
CPU 上，而探针副本在 CUDA 上，冻结的探针矩阵在正式硬件上**无法运行**。已改为与模型同
device 构造生成器；seed 未变，抽样序列不变。

**revision 4 — 闭环评估规模。** 实测规划器 **1.207 s / 次决策**，"每个 (method, age) 单元
都测"需 697 h。改为：每机制 10 个初态（同一冻结抽样的固定前缀），且两个单元模型状态
哈希相同时复用同一次测量。

三项修订全部记录在新冻结记录的 `revision` 块中，含旧记录哈希、旧 analysis-spec 哈希、
新增/变更字段与**被复核为未变**的字段清单；旧记录另存为
`protocol/PROTOCOL_FREEZE.rev1.json`，**没有被覆盖**。

### 1.3 交付物

`completion_manifest.json`、`artifact_hashes.json`、`run_attempt_index.json`、
`PACKAGE_VALIDATION_FORMAL.json`、`reports/independent_recomputation.json`、
`tables/`、`figures/`。全部由 `scripts/validate_package.py` 判定，
**不以驱动退出码 0 作为验收**。

---

## 2. 局限（不得粉饰）

* **闭环行为是小样本读数。** 每机制 10 个初态 × 4 机制 × 每状态一次，远小于面板定义的
  60 个初态。区间会很宽，`success_ratio` 的最小非零分辨率为 1/40。它给的是"方向 + 每机制
  分母"，不是精确成功率。
* **闭环控制器是冻结的规划器**（20 候选 × 8 粒子 × horizon 15）。更换控制器会改变绝对
  成功率，尽管每机制分母结构不变。
* **B 的合流在极端动作下非零。** 实测 `a = 0.8` 时 1/20、`a = 1.0` 时 4/20。所以
  "B 恒为常数"只在中低动作区间成立；报告必须同时给出 B 的实测分母，不得只写"B 不可能合流"。
* **AULC 高不等于学习慢。** 起点更差但下降更快的曲线会有高 AULC，因此每条曲线同时报告
  `E(0)`、`E(U)` 与绝对改善（协议 §9.6 的区分）。
* **5 个 seed bundle 的区间精度有限。** 10,000 次重采样不会把 5 个 seed 变成大量独立证据。
* **RSS 在本机不可测**（进程内存探针返回 0）；显存峰值来自 torch 自己的分配器计数。
* O1 开发链的 CBP 恢复检查曾 FAIL（还原路径丢事件历史），缺陷由该检查发现并修复，
  O2 与直接往返测试均 PASS；该缺陷不在训练路径上。

---

## 3. 怎么复算

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"
$e4 = "C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e4_long_wm_v1"
cd $e4

# 1) 独立复算：从逐单元原始行重建 AULC / D_m / ΔP / 历史 E_gap / 行为面板
#    并断言 B 不在主 pooled 指标内
& $py scripts\recompute_formal.py --out results\formal_matrix

# 2) 表与图
& $py scripts\make_figures.py --out results\formal_matrix

# 3) 交付验收
& $py scripts\validate_package.py --out results\formal_matrix

# 4) 测试套件
& $py -m pytest
```

复算脚本**不加载模型、不重跑训练**；它只读存储的行，走规范估计器
（`src/statistics.py`，单一实现）。任何一处不一致都会让 verdict 变成 `REVIEW`，
而不是打印一个看起来合理的数字。

---

## 4. 需要用户审查的事项

1. **三次修订是否接受**（§1.2）。它们是正式启动前做的、有实测证据支撑、且未改任何
   科学常数；但它们是**对冻结记录的修订**，审查者应自己判断是否越界。
2. **闭环面板缩至每机制 10 个初态**（revision 4）。这是成本与覆盖的取舍，代价是行为读数
   的分辨率；协议 §8.1 写的是 60 个初态。
3. **B 的分列处理**（revision 3a）。若审查者认为 B 必须进入主 pooled 数值，则本实验的
   主行为指标定义需要再次修订，且 `validate_package.py` 会因此判 FAIL。
4. **O1 的恢复检查 FAIL 记录**是否接受"缺陷由检查发现并修复、O1 训练不受影响"的说明。
5. **成本**：见 `runs/formal_cost_projection.json`（约 106 h，其中训练 43.9 h、闭环 46.4 h）。

---

## 5. 边界

* 主 A–D 流从未包含 P1/P2；探针数据不回流主模型。
* 未按结果增加 block、替换种子、延长计划。
* 未写论文正文、摘要、Discussion；`writing_authorized` 全程 `false`。
* 完成技术交付后停在 `WAITING_FOR_USER_OPTIMIZATION`。
