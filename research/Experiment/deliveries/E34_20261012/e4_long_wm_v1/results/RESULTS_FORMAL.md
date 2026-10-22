# E4_LONG_WM_v1 技术结果

**阶段：** FORMAL｜**性质：** 技术结果记录，**不是**论文章节、不是 Discussion
**`writing_authorized = false`｜`manuscript_export_enabled = false`**

本文件由正式矩阵的产物生成/核对：`results/formal_matrix/`。

| 内容 | 文件 |
|---|---|
| 冻结核对（含 driver 自身哈希） | `results/formal_matrix/freeze_verification.json` |
| 逐单元轨迹（流审计、每块更新/损失、内存账本） | `results/formal_matrix/units/<unit>.json` |
| 完整 learner 状态 | `results/formal_matrix/checkpoints/<unit>/age<k>.pt` |
| 历史预测与闭环 | `results/formal_matrix/history_eval.json`、`behavior_eval.json` |
| 探针逐曲线行 | `results/formal_matrix/probe_seed_<seed>.json` |
| 主量与区间 | `results/formal_matrix/reports/formal_report.json` |
| 独立复算 | `results/formal_matrix/reports/independent_recomputation.json` |
| 完成清单与产物哈希 | `results/formal_matrix/completion_manifest.json`、`artifact_hashes.json` |
| 表与图 | `results/formal_matrix/tables/`、`figures/` |

---

## 1. 冻结量

| 项 | 值 |
|---|---|
| 协议 | E4-LONG-WM-DESIGN-v1.0 |
| 冻结修订 | revision 4（见 §2） |
| 主量 | `C_{m,k,p}`：探针 `E_gap` 曲线的归一化梯形 AULC |
| 主年龄差 | `D_m = C_{m,20} − C_{m,0}` |
| 主对比 | `ΔP = D_Reservoir − D_ReservoirCBPInspired`（正值有利于 CBP） |
| 推断 | paired seed-bundle bootstrap，10,000 次，RNG 91401 |
| 正式种子 | 81001–81005；顺序 O1/O2；平稳控制 A20 |
| 流 | 20 blocks × 20,000 转移；每 1,000 转移触发 25 次更新；每链 10,000 次更新 |
| 预训练 | 20,000 转移 / 2,000 次更新（共同 M0，不执行 CBP） |
| 回放预算 | 4,000,000 B（1,967 槽，2,033 B/槽） |
| 探针 | P1/P2；年龄 0/4/8/12/20；u = 0/50/100/250/500；500 次适应更新 |
| `rho` | `1e-05`（开发期按五条预声明判据 + 塑性否决权冻结） |

---

## 2. 正式矩阵启动前的两次已记录修订

### 2.1 分析角色：机制 B 不进入主 pooled 行为指标（revision 3）

**审计结论：** 在协议原文下，B **会**进入 A–D 单一成功比例，而它不应进入。

证据（实测，非推断）：

* 机制 B 的意图相关通道**恒等于零**（`yield_gain = 0`）：在冻结的
  `src/regimes.py` 公式上对状态网格逐点核验，B 的 `yield_term` 恒为 0，
  而 A/C/D 严格为负（`B_yield_channel_is_identically_zero = true`）。
* 真实 SUMO ramp_merge 场景，20 个协议初态 × 6 个机制盲常加速度控制器：
  凡 `a ≤ 0.6`，A/C/D 均能合流（分别 83 / 82 / 86 次，共 120 次机会），
  **B 合流 0/20**；B 仅在 `a = 0.8` 达到 1/20、`a = 1.0` 达到 4/20。

**因此修订为：** 主 pooled 行为指标取 **A/C/D**；机制 B **保留在面板内**并按自身
分母完整报告（merged/timeout/collision/tailgate）；报告中任何 A–D 汇总量必须标注为
包含"不主动让行"机制的混合物。预测量 `E_gap` 一律按机制分列（协议 §8.3 禁止把两个
不同驾驶状态集合混为一列）。

### 2.2 探针在 CUDA 上的阻断缺陷（revision 3 同时记录）

冻结的探针矩阵在 CUDA 上**无法运行**：`ProbeRunner._fit` 用 `torch.Generator()`
构造重参数化生成器（恒为 CPU），而探针副本在 tracked device 上，首次采样即
`RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'`。
这与开发期 D-1（训练侧同类缺陷）同源，因开发探针矩阵跑在 CPU 上而未被发现。
已改为在与模型相同的 device 上构造生成器：**seed 未变，抽样序列不变**。
E4 套件重修：**151 passed**。

### 2.3 闭环评估规模（revision 4）

实测冻结规划器代价：**1.21 s/次决策**（20 候选 × 8 粒子 × horizon 15），
83.6 s/episode；60×4 面板单次 5.57 h，若每个 (method, age) 单元都测需 697 h。
因此 revision 4 记录该实测并把**被测量的**闭环面板降为每机制 10 个初态
（同一冻结抽样的固定前缀），并在两个 (method, age) 单元模型状态哈希相同时复用
同一次测量。五个年龄、每机制分母、控制器与安全层均未改。

---

## 3. 历史预测与行为

**留待填：** 每机制 `E_gap` 随训练年龄的曲线（分机制，附标注为混合物的总曲线）；
闭环每机制成功/超时/碰撞/贴尾分母；主 pooled（A/C/D）与 B 分列；
`{0,4,8,12,20}` 五年龄。

---

## 4. 主塑性结果

**留待填：** `C_{m,k,p}` 曲线、`D_m`、`ΔP` 及其 95% seed-bundle 区间、
每 seed 数值。每条曲线同时给出 `E(0)`、`E(U)` 与绝对改善——
**AULC 从不单独解读**（协议 §9.6）。

---

## 5. 平稳控制

**留待填：** A20（全 A 序列）同预算结果。它是诊断，**不是第五种方法**；
用于区分"训练年龄"与"持续非平稳性"。

---

## 6. 成本与维护账本

**留待填：** 采集/训练秒数、每块内存账本（payload/capacity/slots/evictions）、
CBP 替换与重置计数、峰值显存。

---

## 7. 独立复算

`scripts/recompute_formal.py` 从存储的逐单元原始行重建 AULC、`D_m`、`ΔP`、
历史 `E_gap` 与行为面板，并**断言 B 不在主 pooled 指标内**。

**留待填：** verdict 与逐项 delta。

---

## 8. 边界

* 主 A–D 流从未包含 P1/P2；探针数据不回流主模型。
* 未按结果增加 block、替换种子或延长计划。
* 未写任何论文正文、摘要、Discussion；`writing_authorized` 全程为 `false`。
