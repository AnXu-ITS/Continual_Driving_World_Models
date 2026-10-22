# E4_LONG_WM_v1 实现契约

**版本：** 1.0｜**阶段：** DEVELOPMENT（未冻结）
**性质：** 代码与接口约定索引。研究设计以 `E4_Long_Horizon_WM_Retention_and_Plasticity_Protocol.md`
为准；本文件说明**代码实际怎么实现**，不重写协议。`writing_authorized = false`。

---

## 1. 模块索引

| 模块 | 职责 |
|---|---|
| `src/regimes.py` | A/B/C/D + P1/P2/Pdev 的响应公式与参数；导出 `regime_registry()` |
| `src/sumo_env.py` | SUMO 环境适配（`SumoRampMergeEnv`）与 toy 后端（`ToyRampMergeEnv`）、`InitCondition`、终止审计 |
| `src/stream.py` | 20-block 因果流、`EpisodeSegmentBuilder`、`collection_policy`、packet 交付 |
| `src/rssm.py` | RSSM-style 潜在世界模型（encoder / GRU / latent / prior-posterior / 速度预测器） |
| `src/hybrid_transition.py` | 公共运动学 + 学习变量的状态推进 |
| `src/replay.py` | Reservoir / FIFO / DualMemory，按真实字节计费 |
| `src/cbp_adapter.py` | CBP-inspired 局部单元维护 |
| `src/probe_runner.py` | 标准探针 / carryopt / fresh-weight |
| `src/probe_data.py` | **独立** probe_adapt 采集（协议 §9.3） |
| `src/planner.py` | 固定候选规划器（H=15、20 候选） |
| `src/train.py` | boundary-blind 固定节奏训练循环 |
| `src/evaluate.py` | E_gap 与闭环行为指标 |
| `src/statistics.py` | AULC / D_m / ΔP / paired seed-bundle bootstrap |

---

## 2. 观测与状态契约

```
obs = [x_e, v_e, l_e, gap_trail, v_trail, gap_lead, v_lead, intent]
gap_trail = x_ego - x_trail      gap_lead = x_lead - x_ego
```
保持**参考点距离**约定，**不得**悄悄换成保险杠净间距。
`lane` 与 `intent` 来自冻结的确定性规则，**不得**回流到潜在状态。

**片段张量（≤50 转移 / 51 状态）：**
```
obs [51,8] f32 | actions [50,1] f32 | valid_obs [51] bool
valid_step [50] bool | terminated [50] bool | truncated [50] bool
=> 2,033 bytes/slot ; 4 MB => 1,967 slots（由真实 nbytes 计算，非硬编码）
```

---

## 3. 时间与权限

- 主序列：`O1/O2`，20 blocks × 20,000 转移；每 1,000 到达触发 25 updates。
- 触发**不读** block 边界标志；真实机制标签、block ID、训练年龄**不进模型**。
- 块边界做 `collector_cutoff`：**不是**碰撞、**不是**失败、**不是** terminal。
- 未来分支只用 **prior**，**不读**未来真实观测。

**教训（已修）：** 截断标志必须落在**包含截断步的片段**上；块预算非触发间隔整数倍时，
残留缓冲必须作为收尾包交付，否则**静默丢数据**。

---

## 4. 方法矩阵

| ID | 当前包 | 记忆 | 结构维护 |
|---|---|---|---|
| F | Frozen | — | — |
| S | Sequential | 32 段/update | 无 |
| R | Reservoir | 16 当前 + 16 buffer（总预算 B）| 无 |
| D | DualMemory-inspired | 16 当前 + 8 近期 + 8 长期（合计 B）| 无 |
| C | Reservoir + CBP-inspired | 同 R、同预算、同抽样 RNG | 局部低效用单元更新 |

**共同起点（硬约束）：** 同一 seed 的 M0 只训练一次；R/D/C 的记忆用**相同首城顺序**初始化，
每段**仅接纳一次**；只复制权重而不初始化记忆**不合格**。

**CBP：** 仅速度预测器 512 维隐藏层。效用 = EMA(|激活|均值 × |出边权重|均值)（做年龄 bias correction），
`credit += rho × eligible_count`，够 1 才替换**成熟**的最低效用单元。
只清被选单元的入边/bias/出边及对应 AdamW moments，**保留 tensor 级 step**，称"局部 moment 重置"。
**梯度累积 microstep 与 AMP skipped step 都不算有效更新。**

---

## 5. 探针（协议 §9.3–9.5）

- `probe_adapt`：每 seed/probe **独立**采集（专用 RNG 流，盐 `0x9E3779B9`），
  与主流**不可能碰撞**；发现重叠即**拒绝运行**。
- `probe_eval`：~200 独立固定 episode，仅供评分。
- 标准探针：复制权重与固定规范化，**不复制主 buffer**；**全新一致 optimizer**、常数 lr；
  **禁用**主 replay / DualMemory / CBP；所有年龄**相同数据顺序**、batch=32、相同 500 updates；
  在 u=0/50/100/250/500 评分；**主模型/optimizer/buffer/RNG 哈希前后必须不变**。
- 主量 `C = (1/U)∫E du`；`D_m = C_{m,20} − C_{m,0}`；`ΔP = D_R − D_C`（正有利 C）。

---

## 6. 口径与陷阱

- **自车是速度指定制**：`setSpeed(EGO, clip(v + clip(a_req,−4.5,+2.6)·dt, 0, 25))`，
  故**实现值 ≡ clip(请求值)**；参考基线同样如此。
- **唯一真实执行偏差**来自**换道安全层**（`lane_change_mode 256` bit 8）：自车换入被占用车道时
  以最大减速度刹车，实测可致残差 −6.0 m/s²。**必须报告，不得当作遗忘。**
- **planner 候选数 = 20**（源码实数：7 + 9 + 4）；`n_candidates=7` 只是恒加速分组。
  评分函数**含起点**（`safety` 覆盖全 H+1 行）。
- TraCI：`simulationStep` 为**模块级**；`traci.start()` **自行附加** `--remote-port`，不可再传。

---

## 7. 交付物索引

`results/{RESULTS.md, EXPERIMENT_HANDOFF.md, PACKAGE_VALIDATION.json}`、
`protocol/{regime_registry.json, method_diff.md, dev_evidence.json, *_audit*.json, *_trace.json}`、
`.research/{STATE.json, DECISIONS.jsonl}`（含 1 条撤回记录）。
