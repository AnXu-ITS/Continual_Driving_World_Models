# 比较协议修复日志（REPAIR_LOG）

日期：2026-09-17
范围：`Experiment/`（TIV 持续驾驶世界模型叙述性调查——反应式匝道合流用例）
原则：**保留研究方向与四臂设置，不新增算法、不增加算力，先修比较协议，再重训。**
（未按审查报告 Part 5 扩大到正式规模；正式规模运行显式推迟。）

---

## 1. 已完成的修复（对照审查 gate）

### G1 · 时序数据不再跨 reset、使用真实 next_obs
- `src/training/data.py`：新增 `Transition(episode_id, step_id, obs, action, next_obs, terminated, truncated)`；
  `transitions_to_segments` 在**单个 episode 内**做非重叠窗口，窗口目标 `obs[i+1] = transition.next_obs`（真实下一帧），
  并修复了窗口长度 off-by-one（此前最后一个窗口可能只含 `T` 个观测、`T-1` 个动作，导致 `to_batch` 形状不一致）。
- 短于 `seq_len+1` 的 episode 被显式排除并计数（`n_episodes_excluded`）。
- 验证：`tests/test_protocol.py::test_no_cross_reset_windows_and_real_next_obs`（审计反例"3→4→100→101"路径）、
  `test_short_episodes_excluded_and_counted`。真实 next_obs 一致性另由 toy env 确定性对拍。

### G2 · 真实历史进入预测与规划、候选分支隔离
- `WorldModel.encode_history(obs_seq, act_seq) -> h`、`rollout(..., h0=h)`、`rollout_from_history`；
  `Planner.plan_from_history` / `plan(model, obs, h)` 统一走"共享 h + 批量展开候选"。
- 审计矩阵闭环 `closed_loop_episode` 维护 obs/act 双端队列并在每个决策步 `encode_history`。
- 验证：`test_history_enters_model`（不同历史 → 不同 h）、`test_batch_rollout_branch_isolation`
  （同一 h 批量展开 N 个候选 == 逐个展开，无分支污染）。

### G3 · 统一模型接口：运动学先验不再进入主损失
- `WorldModel.transition` 统一为 `(h, obs, act) -> (h_next, deployed_mean_raw, logstd)`；
  确定性维度 `KINEMATIC_DIMS=(x_e,v_e,gap_trail,gap_lead)` 由动作 + 上一状态 + 预测 `v_trail/v_lead` 派生；
  决策相关可学习维度 `LEARNED_DIMS=(v_trail,v_lead)`。
- `conditional_nll(model, obs_seq, act_seq, burn_in, dims=LEARNED_DIMS)` **只在可学习维度上**求条件 NLL，
  且含正确的 `0.5` Gaussian 因子；自由滚动误差 `free_roll_error` 单独报告（`v_e,gap_trail,gap_lead,v_trail,v_lead`）。
- 验证：`test_overridden_heads_do_not_change_conditional_nll`（只改 4 个被覆盖输出头 → NLL 不变、rollout 不变）、
  `test_nll_half_factor`（`=0.5·log(2π)`，区分旧的无 1/2 公式）。
- 说明：修复后 toy dev 的 E 为**负值**（约 −1.4 ~ −2.0）。这是 2 个归一化维度上的正确对数密度，
  不是错误；论文中只报 E 的**跨检查点差值**，不报绝对值。

### G4 · 回放缓冲：字节预算 + 真实淘汰/替换 + 完整账本
- `BufferConfig.capacity_bytes`（默认 1_000_000，与训练分离）；`make_buffer(kind, capacity_bytes, seed)`。
- `FIFOBuffer` 按字节驱逐最旧；`ReservoirBuffer` 槽数 = `capacity_bytes // seg.nbytes()`，按算法 R 替换。
- `BufferAudit` 全字段：流位置、唯一/插入 segment、槽数、payload/总估计字节、驱逐/替换/拒绝计数、
  segment 年龄与年龄分布、来源阶段分布、内容 hash。
- 验证：`test_buffer_eviction_and_divergence`（60 段进 5 槽：FIFO 驱逐 >0、reservoir 替换 >0、内容 hash 与年龄分布分化、
  reservoir 保留早期来源）。dev 运行实测：主比较时点前 FIFO `evict=6`、reservoir `replace=6`，二者内容 hash 与年龄分布不同。

### G5 · 四臂公平：共同预训练 M0 + 分叉
- `run_full_experiment.py::run_order`：`pretrain_m0` 一次 → 复制模型+优化器 → 四臂 `train_arm`。
- 记录 `m0_hash` 与每检查点 `checkpoint_hashes`（dev 实测四臂 phase-0 hash 一致 = `9825e376…`）。

### G6 · 可辨识性：三态 verdict，不再默认通过
- `_has_cue = intent>0.5 且 gap<yield_zone(v_trail)`；episode 级 train/test 划分；`_baseline_nll`（δ=0）。
- `_verdict`：先判 `labeled_learned`（否则 BROKEN）→ 再判 `gap > 0.5·improvement`（UNIDENTIFIABLE）→
  再判 `unlabeled_learned 且 cue_helps`（SUPPORTED）→ 否则 INSUFFICIENT。
- 验证：`test_verdict_does_not_default_pass`（审查"gap=0 两模型都没学好 → 充分"的反例现在判 BROKEN/INSUFFICIENT）。
- dev 实测：`gap=0.0074, cue_helps=False` → 判 **证据不足（INSUFFICIENT）**（旧代码会判"充分"）。

### G7 · 候选排序审计：完整候选 + 相同前缀重放 + 置换不变
- `ranking_diagnostic`：完整 `candidate_action_seqs()`（20 条 H 步序列）、相同 `cost_from_gaps`、相同 H、
  相同主检查点 `k_main`；分支代价经 `env.reset(regime, init) + step(prefix)` 从**起点重放**（非 `set_state`/`moveTo`）。
- 验证：`test_prefix_replay_and_permutation_invariance`（前缀重放复现决策点观测；候选顺序置换 → env_costs 不变）。

### G8 · SUMO：换道模式位定义修正 + 安全审计
- `LC_MODE_EGO = 512`（bit9,bit8 = `10` = "尊重他车速度/刹车间距、必要时调整自车速度"），
  依据 SUMO 官方 TraCI 文档 `Change_Vehicle_State.html`（256=碰撞避免、512=碰撞避免+安全间距）。
  原值 41 被误标且其 bit9,bit8=`00`（不尊重他车），已更正 docstring 与常量。
- 移除 `_attempt_lane_change` 中的惰性 `setLaneChangeMode`；`reset` 内统一 `setLaneChangeMode(EGO, 512)`。
- 新增 `SafetyAudit.accel_residuals / mean_abs_accel_residual / max_abs_accel_residual` 与
  `SumoRampMerge.verify_safety_modes()`（读回换道/速度模式位）。
- 验证：`scripts/verify_sumo_scenario.py` **ALL PASS** —— `lane_change_mode=512, respect_others_on_traci=2`、
  `response_differs(A)=True`、`check_reproducibility=True`、SafetyAudit 无碰撞/无异常移除、残差≈0。
- 说明：`verify_sumo_scenario.py` 的"恒定加速度 A/B 分离"降级为 INFO（恒定策略非实验规划策略；
  512 会拒绝不安全换道，恒定策略追尾属预期）。**正式规模须用训练后的 planner 复核"规划策略下 A 合流/B 不合流"**；
  若 512 在规划策略下仍过严，回退候选为 256（碰撞避免）。

---

## 2. 自动化测试结果

| 测试 | 结果 |
|---|---|
| `py -3.14 tests/test_smoke.py` | smoke tests passed（训练 + 审计端到端） |
| `py -3.14 tests/test_protocol.py` | 10/10 passed（G1/G2/G3/G4/G6/G7 + NLL 因子 + 符号） |
| `py -3.14 scripts/run_identifiability.py` | verdict=证据不足（非默认通过） |
| `py -3.14 scripts/run_pipeline.py` | step1 + 可辨识性 + 冻结 → `config/frozen.json` |
| `py -3.14 scripts/run_full_experiment.py --env toy --seeds 2 --orders ABA` | 正常产出结果 |
| `py -3.14 scripts/verify_sumo_scenario.py` | ALL PASS（含换道模式位读回） |
| `py -3.14 scripts/make_figures.py --env toy` | 三张 PNG 正常生成（新 schema） |

运行环境：`py -3.14`（Python 3.14.7 + torch 2.14.0+cpu + numpy 2.5.2 + traci 1.27.1）；**勿用**工作区根 `.venv`（缺 torch/yaml）。

---

## 3. 开发规模检查结论（诚实表述，不夸大）

- 机制验证目标**达成**：四臂从同一 M0 分叉（hash 一致）；主比较时点前 FIFO 真实驱逐、reservoir 真实替换，
  且内容/年龄分布分化；可辨识性不再默认通过；排序审计置换不变。
- toy dev 的 `mean_R=0 / pct_zero_R=1` 仅表示"该 toy 任务上候选排序未退化"，**不是**"排序最优"的证明；
  不下"toy 证明明显遗忘"或"R=0 证明最优"的结论。
- dev `capacity_bytes=30_000`（≈17 段）仅为**强制触发淘汰的机制验证预算**，不是正式冻结预算；
  正式冻结预算见 `config/frozen.json`（`buffers.capacity_bytes=1_000_000`）。

## 4. 推迟到正式规模的项（按用户指令）

1. 正式规模运行（`--formal`，读取 `config/frozen.json`，拒绝 demo 覆盖）。
2. SUMO 规划策略下的 A/B 合流行为复核（含 512→256 回退预案）。
3. 正式规模论文图（当前 `results/` 仅含 toy dev 图；`sumo_fig_*` 已从结果目录移除、保留在 `development_v0/`）。
4. 旧版结果已归档至 `development_v0/results/`（SHA256 manifest 见 `development_v0/MANIFEST.json`）。

## 5. 关键设计记录（冻结项）

- `burn_in = min(history_steps=10, seq_len−1)`，预测窗 = 15 步，与规划时域 H 一致。
- 条件 NLL 只在 `LEARNED_DIMS=(v_trail,v_lead)` 上评估（含 0.5）；自由滚动误差单独报（5 维）。
- heldout/test RNG 偏移 +1_000_000 / +2_000_000，强制 episode 级 train/test 隔离。
- 主比较检查点 `k_main=1`（旧情境 order[0] 上"B 已学、A 未重学"）；排序诊断在同一检查点/情境/完整候选上执行。

## 6. 报告措辞修正（§7，不改原始数据）

- **主差值方向**：`ΔE = E_FIFO − E_reservoir`、`ΔS = S_reservoir − S_FIFO`（主时点）。
  两者为**正**均表示 **reservoir 在对应指标上优于 FIFO**（ΔE>0=FIFO 预测更差，ΔS>0=reservoir 成功更高），
  不可省略参照对象写成"正值表示保持更差"。
- **相对共同 M0 的遗忘量**：`F_m^E = E_{m,k_main,old} − E_{M0,old}`、`F_m^S = S_{M0,old} − S_{m,k_main,old}`。
  二者为正才分别表示方法 m 相对初始掌握的预测/行为退化。跨方法主差值只解释"保持差异"，
  不直接等于绝对遗忘（两组都相对 M0 改善时仍可有相对优势）。
- **负 NLL 可报告**：两维条件 NLL 是"动作条件速度预测"的概率评分（正确缩放、含常数项与方差下限），
  连续密度下为负属正常，不隐藏。正文重点展示配对差，补充材料保留完整绝对矩阵、评价维度、
  归一化、对数底、常数项、方差下限与聚合方式；不把两维条件 NLL 命名为"完整八维场景联合密度"。
- **R=0 的准确含义**："在当前模型版本、已审计历史和完整候选集合中，所选候选的实测代价与该集合
  最小实测代价相等（在设定容差内）。"它不证明全序正确、所有状态或连续动作空间最优，
  也不证明长期排序保持。

## 7. 正式前轮次修订（2026-09-17 二次，见 PREFORMAL_READINESS.md）

- **G3 补充 · lane/intent 来源**：`WorldModel._apply_flags` 在部署转移中确定性覆盖 `l_e`（保留上一步观测）
  与 `intent`（由预测 gap_trail + l_e 按 env 规则推导），不再把无监督网络输出反馈进循环状态。
  纵向动作空间下 lane 状态在 H 步内不变的近似已注明。测试：`test_flag_dims_deterministic_in_rollout`。
- **G6 补充 · cue 时间权限**：移除上一版基于"有线索子组 vs 无线索子组平均 NLL"的 `cue_helps`
  （子总体难度不同、且 cue 窥视预测起点后未来观测）。`run_identifiability` 现只回答"部分可观测性"
  （带标签上界 gap），verdict 三态化；"历史相对当前状态是否增值"交由 `predictive_adequacy.py` 同样本诊断。
- 其它诊断/验收产物见 `PREFORMAL_READINESS.md` 与 `results/*.csv|jsonl`。
