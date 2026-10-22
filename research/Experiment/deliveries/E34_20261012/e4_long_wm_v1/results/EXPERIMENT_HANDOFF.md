# E4_LONG_WM_v1 技术交接文档

**版本：** 1.0｜**日期：** 2026-09-20｜**阶段：** DEVELOPMENT（**未冻结**）
**性质：** 技术交接，**不是**实验结果、**不是**论文章节。`writing_authorized = false`。

---

## 0. 当前状态一句话

E4 **全部代码已实现**（131 项测试通过），并已在**真实 SUMO 后端**上跑通开发链与探针路径。
**尚未做**：20-block 正式矩阵、平稳控制、协议冻结。

**没有任何 E4 科学结果。** 现有数字全部是开发期证据。

---

## 1. 环境与运行方式

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"
cd C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e4_long_wm_v1
& $py -m pytest -q                      # 131 tests
& $py scripts\develop.py --backend sumo # 开发链
& $py scripts\run_probes.py --backend sumo --adapt-source independent
```

| 项 | 值 |
|---|---|
| 解释器 | `environments/e34-py312/Scripts/python.exe` |
| SUMO | **1.27.1（与来源机基线完全一致，无版本差）** |
| traci / sumolib | 1.27.1 |
| 参考基线 | `reference/charter_v1/`（**只读**，哈希已复核） |

**两个 TraCI 陷阱（已踩过）：**
- `simulationStep` 是**模块级** `traci.simulationStep()`，**不存在** `traci.simulation.simulationStep`
- `traci.start()` 会自行附加 `--remote-port`，**不可再传**，否则 SUMO 报错退出

---

## 2. 已在真实 SUMO 后端验证

| 项 | 证据 | 结果 |
|---|---|---|
| 六机制可分 | `protocol/sumo_regime_audit.json` | 同初态下 **6/6 终态互不相同** |
| C 机制语义 | `protocol/gate_separability_under_policy.json` | 真实采集策略下 **120/120 格点可分**（均值 0.71 m，约 22 判别步）|
| 流与截断 | `results/dev_sumo` | 1200 转移、15 episodes、**1 次截断 → 1 片段** |
| 探针独立性 | `runs/dev_probes_sumo` | **600 请求 → 600 采集**，与主流 **disjoint OK** |
| 回放预算 | `results/dev_sumo` | slot 2033 B、1967 槽；实测 26.67 片段/1000 转移 → 20 块外推 10,667 片段（**链内触发淘汰**）|

### 2.1 C 机制的设计缺陷（协议原文有误，已修）

协议原方案把 yield zone 乘 0.65 称为"较晚让行"。实测复现了其错误：

```
v=15, gap=-5:  zone_A=36.0 → zone×0.65=23.4
yield_term_A           = -1.366667
yield_term_zone_scaled = -1.456410   ← 响应更强，不是更晚
```

已改为**触发门**语义：`trigger_gap_m = -6.5`（= 0.65 × A 的 onset −10.0）。
**保留协议自己的 0.65 系数，只把作用点从 zone 移到 onset**；zone 永不缩放。
**−6.5 是开发候选值，不是已验证的驾驶参数。**

### 2.2 执行层：一条撤回 + 一条更正

- **撤回**：早先"SUMO 跟驰约束造成系统性执行偏置（均值 −0.34 m/s²）"**是测量假象**。原因：某脚本在环境记账之外用速度差除以 dt。
- **事实**：自车由 `setSpeed(EGO, clip(v + clip(a_req,−4.5,+2.6)·dt, 0, 25))` 驱动，**实现值 ≡ clip(请求值)**（越界命令 +5.0→+2.6、−5.0→−4.5 已验证）。**参考基线同样如此**，后端忠实。
- **但确实存在**一种真实偏差：**SUMO 换道安全层**（`lane_change_mode 256`，bit 8 避撞）在自车刚换入**被前车占用**的车道时以最大减速度刹车（实测前车距 7.17→5.83→4.66 m），实现 −4.5 而请求 +1.0/1.5。
- **处置**：不抑制、不过滤；`info['action_residual']` 必须带入执行层报告，避免少数被覆盖的步被误读为**遗忘**。

---

## 3. 已修正缺陷（全部含回归测试）

1. **`probe_adapt` 不独立（协议 §9.3）** —— 原复用 M0 机制 A 数据，等于让每个年龄在**已预训练过的数据**上适应，摧毁探针要测的东西。新增 `src/probe_data.py`，用 `(seed, probe_id)` 派生专用 RNG 流真实采集；发现与主流重叠即**拒绝运行**。
2. **因果流末端数据丢失** —— block 预算非触发间隔整数倍时，残留缓冲永不进 packet（12 个片段仅 10 个可见）。已加收尾包（`is_final_partial`）。
3. **`collector_cutoff` 标错片段** —— `_build()` 硬编码 `False`，且 `flush()` 无条件改标 `_last_seg_ref`，导致正常满段被误标、真正含截断步的片段漏标。

**测试：** **131 passed**。

---

## 4. 关键设计常量（**待冻结**）

| 项 | 值 |
|---|---|
| planner 候选数 | **20**（源码实数：7 恒加速 + 9 等待后加速 + 4 加速后巡航；`n_candidates=7` 只是分组）|
| switch | 6 |
| C 触发门 | −6.5 m |
| 评分函数 | **含起点**（`safety` 覆盖全 H+1 行）|
| replay slot | 2033 B → 4 MB = 1967 槽 |
| CBP | `rho=1e-5`、成熟 500、512 单元、10,000 updates → 约 48.6 次替换 |

---

## 5. 待办（按顺序）

1. **`regime_registry.json` 冻结评审**（含 C 门值与 C/D 语义裁定）
2. **开发收束**：CBP `rho = 1e-5` vs `1e-4` 选择；**必须用 `Pdev`，不得看 P1/P2 正式曲线**
3. **回放预算复核**：协议 §7.2 要求用**真实每块片段数**确认 4 MB 真的约束 —— 当前是外推
4. **执行层报告**：把 `action_residual` 纳入；并裁定"自车是否应被允许换入前车约 7 m 的车道"（**场景设计问题**）
5. **平稳控制是否纳入 age-20 标准探针**（+20 次适应/10,000 updates）—— 受资源限制可放弃，但**必须在看到正式方向前**决定并记录
6. 精简重复的 AULC/bootstrap 实现，**冻结前合并**
7. `CausalStream.state_dict` 存在但**不能从中断续跑**；跨 packet 中断恢复仅部分实现
8. AMP 关闭（FP32 路径）；仅"AMP skip 不计有效更新"的契约已实现并测试

---

## 6. 边界

- 参考源码树**只读**；旧 pipeline **未运行**。
- **未做**：20-block 矩阵、平稳 A×20 链、正式 seed、协议冻结、任何写作。
- 完成正式交付后应置 `WAITING_FOR_USER_OPTIMIZATION`，`writing_authorized=false`；**不追加**到 50/100 块寻找预期形状。
