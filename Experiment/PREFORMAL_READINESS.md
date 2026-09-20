> **2026-09-18 实施更新**：以下为历史记录。当前 B 可行性、精确参考规划与 SUMO 本域模型均已有开发证据；见 [首轮实施报告](7TIV_Execution_Report_20260918.md) 与新版 `readiness.json`。正式矩阵尚未解封。

# 正式前集成验收（PREFORMAL READINESS）

**日期：** 2026-09-17
**对象：** 反应式匝道合流"预测保持—决策保持"比较的修复后正式前验收
**结论一句话：** 比较协议的核心接口错误已修复并被自动化测试覆盖；本轮进一步发现并修复了
lane/intent 来源与 cue 时间权限两个问题，并完成了预测充分性、SUMO planner、正式回放预算、
SUMO 排序审计四项开发诊断。**当前不足以解封正式盲测**：SUMO 可行性需用 SUMO 训练模型复核，
one-step 预测充分性结论要求把主指标主张重新定位到多步自由滚动/决策层。

## 1. 已满足条件

| 项 | 状态 | 证据 |
|---|---|---|
| 归档本轮日志/源码/测试 | ✅ | `development_v1/`（63 文件 + MANIFEST.json + TEST_OUTPUT.md） |
| 协议测试 | ✅ | 11/11 protocol + smoke（见 `development_v1/TEST_OUTPUT.md`） |
| episode 感知切片 / 真实 next_obs / episode 级划分 | ✅ | `tests/test_protocol.py` |
| 真实历史接口 + 候选分支隔离 | ✅ | 同上 |
| 统一部署转移 + 运动学覆盖 + 正确缩放条件 NLL | ✅ | 同上 |
| lane/intent 来源确定性 | ✅ | `WorldModel._apply_flags` + `test_flag_dims_deterministic_in_rollout` |
| cue 时间权限 | ✅ | 移除子总体 `cue_helps`（`identifiability.py` 三态化） |
| 共同 M0 + hash 记录 | ✅ | dev 运行 phase-0 hash 一致 |
| 正式回放预算真实触发 | ✅ | `formal_buffer_audit.jsonl`（phase1 起 FIFO 驱逐 512、reservoir 替换 351，训练前已分化） |
| SUMO 排序审计：前缀重放 + 置换不变 | ✅ | `ranking_audit_dev.jsonl`（3 决策点 replay_ok/perm_ok 全 True） |
| 报告措辞修正 | ✅ | `REPAIR_LOG.md` §6（Δ方向、负 NLL、R=0、相对 M0 遗忘 F_m） |

## 2. 未满足条件 / 阻塞项（ready_for_formal = false）

1. **SUMO 可行性未用适当模型验证。** 开发检查用 toy 训练模型 + planner 在 SUMO 闭环运行无错误、
   安全清洁、残差≈0、代价可分（spread 3.9–16.6），但该模型在 512 下未实现合流（全部 timeout）。
   这**不是**"A 成功/B 失败"的 gate 失败（已按 §4.1 删除该硬目标），而是"未展示存在可行驾驶行为"。
   正式 SUMO 运行前需用 SUMO 训练模型复核可行性；若 512 在规划策略下仍过严，回退 256 并另存配置版本。
2. **正式 toy 主比较未运行。** 正式前至少应以 `--formal` 跑一个 toy 种子做端到端校验。
3. **主指标主张需重新定位。** one-step 条件层结论为"未观察到历史/标签增益"（见 §3.1），
   **不**等于状态充分性或 regime 无信息；"预测保持"是否在规划时域内显现，须由多步自由滚动/
   决策层测量，主指标叙事需据此修订（改为主预测指标 = H 步间隙误差，NLL 保留为辅助）后再解封。

## 3. 科学解释（四项开发诊断）

### 3.1 预测充分性（`predictive_adequacy.csv`）
同样本、同目标下：`fixed_delta0=0.919`、`current_state=−2.025`、`history=−1.978`、`labeled_upper=−2.026`
（nats，两维 v_trail/v_lead 条件 NLL）。含义（按"未观察到"措辞，不做状态充分性结论）：
- 三个学习模型均优于 delta0 对照（学到有效预测）。
- **未观察到**历史模型优于当前状态模型（`history − current_state ≈ −0.047` nats）。
- 标签参考模型与当前状态模型平均单步条件 NLL 接近（`current_state − labeled_upper ≈ −0.001`、
  `history − labeled ≈ 0.048`，二者不是同一个 gap）。`labeled_upper` 是受模型容量/数据/优化约束的
  **带标签参考模型**，不是已证明的 Bayes 上界，论文中需解释该用语。
- `min_std_hit_rate=1.0`：本开发评价中方差输出恒达下限，据此只能写"该概率头在这些样本上
  **未展示可变的不确定性表达**（NLL 差异在此评价下主要由均值误差变化驱动，而非调大方差）"；
  是否失准须由留出残差与预测尺度的匹配判断，不据此断言"过度自信"。
- **结论：在本开发样本/模型/预算下，one-step 条件层未观察到历史或 regime 标签增益。**
  这**不**证明当前观测是充分状态、历史在数学上无额外信息、或标签在所有条件无价值。
  A/B 差异是否在规划时域内显现，仍由多步自由滚动/决策层测量，**不预设方向**。

### 3.2 SUMO planner 开发验证（`sumo_planner_dev.csv` + `_intervention.jsonl`）
- toy 训练模型 + planner 在 SUMO 闭环端到端无错误：无碰撞/teleport，`executed_as_planned=150`，
  请求/实际加速度残差≈0（未触发安全约束时的机械一致性）。
- 候选代价在时域内显著分化（spread 3.9–16.6），所选候选随状态变化。
- 模型干预（在运动学覆盖**前**给 v_trail/v_lead 加偏置）：偏置 ±1 已改变候选代价（Δmax≈1.6），
  偏置 ±5 → Δmax≈19.4；部分决策点所选候选索引从 18 变为 6。**证明 planner 确实消费预测**
  （早期一版干预只改最终轨迹 v 列、不影响 gap，代价不变——已修正，见脚本注释）。
- **候选索引与首命令的对应须区分**：候选 18=(a1=+2.0, a2=0.0)、候选 6=(a1=+2.0, a2=+2.0)，
  二者首命令都是 +2.0（`candidate_manifest.json`，候选集 hash `9496b5c0…`）。因此 18→6 只说明
  **完整计划后半段**改变，**本步已执行首动作未变**。此前把 18→6 记作"动作翻转/action_changed"是不准确的，
  已更正：该证据只支持"预测改变影响候选代价与选中的完整计划"，不支持"首段执行命令已改变"。

### 3.3 正式回放预算账本（`formal_buffer_audit.jsonl`）
正式容量 `1_000_000` B + 正式阶段长度 `steps_per_phase=20000` 下：phase0 541 段（0.95MB）未触发；
phase1 起 FIFO `evictions=512`（首次于流位置 567）、reservoir `replacements=351`；二者内容 hash 在
**phase1 训练前**已分化，来源分布 FIFO={A:29,B:537}、reservoir={A:280,B:286}。
→ 正式预算在该数据规模下是**真实内存约束**（非近乎完整历史存储），且分化发生在训练抽样之前，
可解释主时点 checkpoint 差异。

### 3.4 SUMO 排序审计（`ranking_audit_dev.jsonl`）
3 个真实 SUMO 决策点：`reset+step` 前缀重放全部复现决策点观测（不用 set_state/moveTo）；
候选顺序置换不变量（env_costs 一致）；`R ∈ {0.0, 0.0, 1.62}`。
→ R=0 的准确含义（§7.3）成立：所选候选实测代价与有限候选集最小值相等；不推断全序最优。

## 4. 交付物

| 产物 | 路径 |
|---|---|
| 一页结论 | `PREFORMAL_READINESS.md` |
| 机器可读就绪状态 | `readiness.json` |
| 预测充分性 | `results/predictive_adequacy.csv` |
| SUMO planner 开发 | `results/sumo_planner_dev.csv`、`results/sumo_planner_dev_intervention.jsonl` |
| 正式回放账本 | `results/formal_buffer_audit.jsonl` |
| SUMO 排序审计 | `results/ranking_audit_dev.jsonl` |
| 本轮归档 | `development_v1/`（源码/config hash + 测试输出） |

## 5. 建议下一步（解封前）

1. 用 SUMO 采集流训练模型，复核 512 下的可行驾驶/合流与 A/B 交互差异（不设 A 成功/B 失败 gate）。
2. `--formal` 跑一个 toy 种子做端到端校验。
3. 按 §3.1 把主预测指标从 one-step 条件 NLL 改为与部署接口一致的 H 步间隙误差（单位：米；
   冻结量纲/分母/终止遮罩/数据角色），条件 NLL 保留为辅助；把 one-step"未观察到增益"作为限定性发现写入方法/结果。

（综述写作本身不必等待案例验收；实验结果段待正式版本产生后补入。）
