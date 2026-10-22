# E4-LONG-WM-v1 方法差异说明（method_diff）

**状态：** 开发阶段文档；`writing_authorized = false`；本文只记录技术差异，不含论文正文内容。
**对象：** `extensions/e4_long_wm_v1/` 相对只读参考树 `reference/charter_v1/` 与
协议 `E4-LONG-WM-DESIGN-v1.0`、交接 `E3_E4_Test_Machine_Engineering_Handoff.md` 的全部已知差异。

本文分三部分：**A. 与参考实现（charter_v1）的差异**、**B. 与 E4 协议/交接文字的差异或解析**、
**C. 已在代码中固化但必须在正式前复核的开发选择与已知限制**。

---

## A. 与只读参考实现的差异

### A1. `src/regimes.py`（响应模型）

| 项目 | 参考 `charter_v1/src/env/regimes.py` | E4 实现 | 理由 |
|---|---|---|---|
| 机制集合 | A、B 两个 | A、B、C、D + P1、P2、Pdev | 协议 §2.2 + §9.2 |
| `follow` | `headway_gain*(headway_to_front − (1.6·v + 4))` | 同公式，另加 `headway_scale` 只乘**时间项**：`headway_scale*(1.6·v) + headway_standstill_m` | 交接 §6.2 要求 D 的 headway_scale 明确为时间项倍率 |
| `yield_zone` | `2.0·v + 6.0` | 同公式，`yield_zone_scale` 对 **E4 全部机制固定为 1.0** | 交接 §6.2：不缩放让行区（原 0.65×zone 会变强而不是变晚） |
| 让行触发 | 仅 `intent > 0.5` 且 `gap < zone` | 追加可选门 `trigger_gap_m`：`gap_to_ego > trigger_gap_m` 才让行 | 交接 §6.2 默认修订方向 |
| A / B 数值 | `yield_gain` 1.2 / 0.0，`headway_gain` 0.5 | **完全一致** | 保持 A/B 是同一基线 |

**A/B 的逐位一致性**由 `tests/test_regimes.py::test_A_and_B_bitwise_match_reference` 在
4 档速度 × 13 档间隙 × 4 档 intent × 4 档 headway 网格上验证（最大绝对差 = 0.0）。

**C 的门值来源：** 协议原定系数是 0.65，但作用对象错误（让行区）。E4 把该系数作用到
**触发起点**上：A 的让行在实际闭环中完全由可观测 `intent` 决定，而 `intent` 的开启条件是
`x_trail − x_ego < APPROACH_M = 10`，即 `gap_to_ego > −10.0`。因此

```
trigger_gap_m(C) = 0.65 × (−10.0) = −6.5 m
```

`−6.5` 是交接 §6.2 明确给出的**开发候选值**，不是已验证的驾驶参数；它以常量
`C_TRIGGER_GATE_M` 与字段 `trigger_gap_m` 参数化，并在 `protocol/regime_registry.json` 中登记。

**P1/P2/Pdev 的 `trigger` 字段使用同一语义**：`trigger_gap_m = trigger_scale_vs_A × (−10.0)`
（P1 0.80 → −8.0；P2 1.00 → −10.0；Pdev 0.90 → −9.0）。
代码中不存在"一处乘 zone、一处改 intent"的第二套路径：`yield_zone_scale` 对全部机制恒为 1.0，
并有测试断言 `trigger_gap_m >= A_EFFECTIVE_TRIGGER_GAP_M`（不允许比 A 更早）。

### A2. `src/sumo_env.py` 中的 toy 后端（**重要的已知偏离**）

参考 `toy_env.RampMergeEnv.step` 先推进自车位置，再把"自车已前移、trail 未前移"的 gap 传给
`main_lane_accel`，而 `intent` 仍取自**决策时刻**的状态。也就是说参考 toy 的响应输入时间索引
不一致（gap 是 t+dt 的，intent 是 t 的）。SUMO 后端的 `_apply_traffic_response` 则统一读取
决策时刻的位置与 intent。

E4 的 toy 后端统一为**决策时刻的 gap**（`gap_to_ego = s[I_XT]`），与 SUMO 后端一致。理由：

- C 的触发门是一个硬阈值；若两个后端传给 `main_lane_accel` 的 gap 定义不同（相差约 `v_e·dt`，
  典型 3.5 m），同一个 `trigger_gap_m = −6.5` 在两个后端就代表不同的驾驶语义；
- 开发核验显示：沿用参考 toy 的约定时，C 的门在 ego 接近过程中几乎立即打开，C 与 A 轨迹逐点相同
  （见开发记录），"较晚让行"无法被观测。

**保留与不保留的声明：**

- A/B 的**函数级**逐位一致性**保留**（见 A1）。
- 与参考 toy 的**闭环**逐位一致性**不声明**：在让行项生效的窗口内，E4 toy 与参考 toy 会有差异。
  该差异只影响开发/测试环境；正式数据一律来自 SUMO 后端。

**SUMO 后端的其他工程差异：**

| 项目 | 参考 | E4 | 理由 |
|---|---|---|---|
| SUMO 可执行路径 | 由调用方传 `sumo_binary` | `sumolib.checkBinary("sumo")` 解析，失败才退回裸名 | 本机 SUMO 由 wheel 提供，PATH 上没有 `sumo`（已实测） |
| `--remote-port` | 不传 | 不传，并在 `_cmd()` 中显式断言禁止 | `traci.start` 自行追加，重复传入会让 SUMO 直接退出（已实测） |
| `traci.simulationStep` | 模块级调用 | 同（模块级） | 1.27.1 中 `traci.simulation.simulationStep` 不存在（已实测） |
| 碰撞计数 | `_audit_physics` 与 `_termination` 各 +1 | 只在 `_termination` 每步最多 +1（合并 `_collision_now` 与 gap 信号） | 避免同一次碰撞被重复计数 |
| 终止输出 | `done` + 若干布尔 | 追加 `terminated` / `truncated` / `reason` / `collector_cutoff=False` | 协议 §2.1 要求碰撞、贴尾、异常移除、超时、命令约束分别记录 |
| `set_state`（moveTo 摆位） | 有 | **未实现** | 参考自身文档说明 SUMO 状态不可完整恢复；协议 §8.5 采用**前缀重放**，本实现提供 `replay_to_branch` |
| 参考 pipeline / batch runner | 不运行 | 不运行 | 交接 §3：只读审查、选择性复制组件 |

### A3. `src/planner.py`（候选数目的真实解析）

交接 §6.1 写"7 恒加速度 + 9 等待后加速 + 4 加速后巡航，共 20"。E4 不照抄该句，而是逐行核对
`reference/charter_v1/src/model/planner.py`：

```python
accel_set = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]        → 7
for a1 in (-0.8, -0.4, 0.0): for a2 in (1.0, 1.5, 2.0)     → 9
for a1 in (1.5, 2.0):        for a2 in (0.0, 0.5)          → 4
合计                                                          20
```

**结论：参考源码本身就是 20 个候选，无需修正交接文字。** 旧配置中的 `PlannerConfig.n_candidates = 7`
只表示"基础恒定加速度组"的数量，**不能**当成总候选数（`planner.py` 中已把这一点写成常量与注释，
并由 `planner_registry()["handoff_claim_matches_source"] == True` 断言）。
`switch = max(1, int(horizon × 0.4)) = 6`（H = 15），与参考一致。

**评分函数是否含起点：** 参考 `planner.plan` 把 `model.rollout(...)` 返回的 `(H+1, obs_dim)` 整段
交给 `cost_from_gaps`，第 0 行就是当前观测。因此

- `safety = max_t max(0, tailgate − gap_trail_t)` **包含起点**；
- `goal` 只用 `gap_trail[-1]`、`gap_lead[-1]`（最后一步）。

E4 用常量 `INCLUDE_START_POINT = True` 显式记录该事实，并有测试
`test_cost_function_includes_start_point` 断言起点违规计入 safety。

### A4. 模型与训练

参考 `WorldModel`（GRU + MLP，hidden=192，单步状态分布）**不被复用**：E4 按协议 §5 另建
RSSM-style 模型（`src/rssm.py`）。共同保留的是**预测接口与评价口径**：观测布局、
`E_gap` 的 gap 维等权、自由滚动误差、`lane/intent` 由确定性规则给出而不反馈进潜在状态。

---

## B. 与协议/交接文字的差异或解析

| # | 协议/交接原文 | E4 实现 | 说明 |
|---|---|---|---|
| B1 | §2.2 C：让行触发距离尺度 0.65 | 改为触发门 `gap_to_ego > −6.5`，让行区不缩放 | 交接 §6.2 已判定原写法会变强；0.65 系数改为作用在触发起点 |
| B2 | §2.2 D：期望 headway 尺度 1.25 | `1.25·(1.6·v) + 4`，静止距离 4 不变 | 整段距离倍率 `1.25·(1.6v+4)` 含义不同（静止距离变 5），未采用 |
| B3 | §2.1 "异常移除、超时"分别记录 | `terminated/truncated/reason`：`merged/collision/tailgate/abnormal_removal/normal_arrival` 为 terminated，`timeout` 为 truncated | timeout 是时间上限截断而非环境语义终止；`collector_cutoff` 同样为 truncated 且单独成 reason |
| B4 | §4.3 "片段最多 50 转移/51 状态" | 非重叠 50 转移窗口 + 末尾不足长度 padding 尾段 | 协议允许 ≤50；非重叠规则简单可审计，正式前可改并须统一冻结 |
| B5 | §4.3 短段 burn-in | `burn_in = min(10, L−1)`，保证至少 1 个有效转移 | 交接 §6.3 指定的解析决定，全方法一致 |
| B6 | §5.4 prior rollout "未来 1/5/15 步" | 起点集合 = scored 步中步长 5 的子集；horizon 集合 {1,5,15}；起点状态对 posterior 图 `detach` | 步长 5 是开发解析（默认 `roll_origin_stride=5`）；detach 与 DreamerV3 `stop_grad` 一致，避免 15 步想象梯度回传整段过滤图 |
| B7 | §5.4 prior rollout 产生"外部速度／gap 误差" | 损失只对**学习变量（速度）**取 NLL；gap 误差作为诊断上报（`prior_rollout_gap_mae_m`），不计入损失 | gap 是预测速度经共享运动学的确定性函数，同时计入会重复计权 |
| B8 | §5.4 "KL free-bits 若使用必须写清" | **不使用** free bits（`free_bits=0`） | 显式写清 |
| B9 | §5.4 对数尺度上下界 | 裁剪到 `[log 0.05, log 25.0]` | 上界取物理速度上界 25 m/s |
| B10 | §5.5 随机模型评价 | 真实历史用 **posterior 均值**编码（确定性、零 RNG 消耗）；每粒子随机性只存在于未来 prior 展开，由 `(eval_id, candidate_id, particle_id)` 决定 | 使历史状态在所有候选/粒子/方法/检查点间完全共享；评价不消耗训练 RNG |
| B11 | §6.3 DualMemory "重复副本占双份字节" | 第二库保存数组的**物理副本**（不是同一对象引用） | 双份计费成为真实内存事实 |
| B12 | §6.4 credit 累积 | `credit += rho × eligible_count`，`eligible = age ≥ maturity`；成熟前 `eligible_count = 0`，因此成熟前 credit 恒为 0 | 直接由协议公式推出，非额外规则 |
| B13 | §6.4 "每有效 update 才更新年龄/credit" | `MethodRunner.train_step` 只在真正 `optimizer.step()` 后调用一次 `on_valid_update`；microstep 与 AMP skip 都不计数 | 由 `test_microsteps_and_amp_skip_do_not_count_as_valid_updates` 覆盖 |
| B14 | §6.5 局部 moment 重置 | 只清被选单元的行/列 `exp_avg/exp_avg_sq`，保留 tensor 级 `step`；打印 scope 字符串 `selected_rows_and_cols_only_tensor_step_kept` | 不声称 fresh-Adam bias correction |
| B15 | §6.4 "作者实现含自定义 AdamGnT" | **不移植**，全部方法统一普通 AdamW | 协议允许；避免只给 C 换 optimizer |
| B16 | §9.4 标准探针 lr | 取主 lr 常数 3e-4（`PROBE_LR`），不承接任何 schedule | Pdev 是确定探针 lr/预算的机制；本轮**未**用 Pdev 选择不同 lr，也未查看任何 P1/P2 学习曲线 |
| B17 | §9.5 主量 | 归一化梯形 AULC `C = (1/U)∫E du`；`D_m = C_{m,20} − C_{m,0}`；`ΔP = D_R − D_C` | 同时输出 `E(0)`、`E(U)`、绝对改善（`curve_summary`） |
| B18 | §11.2 统计 | 实现 10,000 次 paired seed-bundle bootstrap，RNG=91401；聚合前按 ID 排序 | 输入行顺序不影响结果 |
| B19 | §13 AMP | 默认 **不启用** AMP（FP32 路径）；仅实现并测试"AMP skip 不计有效更新"的计数契约 | AMP 未在本轮开发中启用 |
| B20 | §3.1 M0 20,000 转移 / 2,000 updates | 代码默认值一致；开发脚本使用缩短配置 | 未运行正式规模 |

---

## C. 开发选择、未决项与已知限制

1. **未运行正式 20-block 矩阵，未冻结协议。** 所有 `protocol/*`、`data_manifests/*` 中的开发产物
   都标记为 `DEVELOPMENT_SCALE_ONLY`。
2. **`probe_adapt` 的开发捷径（必须在正式前改掉）。** `scripts/run_probes.py` 在开发规模下直接
   复用 M0 片段当作 probe_adapt。协议 §9.3 要求 probe_adapt 为**独立的 10,000 个真实转移**，
   且主经验流中不存在这些记录。正式前必须生成独立 probe_adapt 数据，并把该事实写入 manifest。
3. **toy 后端的定位。** 只用于开发与单元测试；`make_env("sumo")` 缺依赖时**报错**而不是回退。
   正式数据必须来自 SUMO 后端。参考 toy 的闭环逐位一致性不再声明（见 A2）。
4. **SUMO 后端的开发核验规模有限。** 开发证据中的 SUMO 执行只跑了极短 episode；正式前需按
   协议 §2.4 第 3 条做一次完整的 A–D 执行误差审计（申请 vs 实际加速度、裁剪率、异常移除）。
5. **回放预算需按真实每块片段数复核。** 开发外推给出每 20 块约 12,000 个片段，远大于 4 MB 的
   1,967 槽，因此预算在第一个 block 内就会绑定；但这是**开发外推**（协议 §7.2 要求正式前用真实
   每块片段数复核）。
6. **恢复（resume）只做了部分实现。** `CausalStream.state_dict()` 记录流位置与两个 RNG 状态，
   但生成器本身不可中途续跑；恢复策略是"用同一 seed 确定性重放前缀到包边界"。协议 §16 的
   "中断前后一致"测试需要在正式前补一条端到端恢复对拍。
7. **未实现 `set_state` 反事实摆位。** 协议 §8.5 的分支审计采用前缀重放
   （`BaseRegimeEnv.replay_to_branch`），与参考 §9.2 推荐一致。
8. **超时/到达的语义选择。** `timeout` 记为 truncated；`normal_arrival`（自车驶出网络但未完成
   合流）记为 terminated 且单独成 reason，不计为碰撞。正式前需确认这两个选择并冻结。
9. **`closed_loop_metrics` 的分母口径。** 成功率与各类违例各有分母；`EpisodeAudit` 的计数是
   **步级**，闭环记录里的布尔是 **episode 级**（逐步累计后取该 episode 是否出现过），两者不混用。
10. **CBP 的 `eligible` 定义。** 采用 `age ≥ maturity`（协议只写"成熟单元"）。作者的 loss-of-plasticity
    实现在若干细节上不同（贡献效用、逐元素 optimizer 计数、输出 bias 补偿），E4 未做这些移植；
    第 11 条列出主要差异。
11. **与作者 CBP 实现的主要差异（协议 §6.4 要求单列）：**
    - 只作用于速度预测器隐藏层（`Linear → ReLU → Linear`），不作用于整网；
    - 效用 = `EMA(mean|h_i| × mean_j |W_out[j,i]|)`，带年龄 bias correction；
    - 使用**分数 credit** 累积，而不是每个 update 取整/概率触发；
    - 出边置零、bias 置零、入边按初始同分布 `U(−1/√fan_in, 1/√fan_in)` 重初始化；
    - 局部 moment 重置（`exp_avg/exp_avg_sq` 对应行/列清零），**保留 tensor 级 step**，
      不移植作者的逐元素计数 optimizer（`AdamGnT`）；
    - 不作额外输出 bias 补偿；
    - 维护 RNG 与采集/回放/训练 RNG 完全分离。
12. **先验分辨力（可直接复用的量）。**

    | 量 | 开发实测值 |
    |---|---|
    | 每槽 array payload | 2,033 B（由真实 dtype/shape 计算） |
    | 4 MB 可容纳槽数 | 1,967 |
    | 解析替换次数（512 单元、ρ=1e-5、10,000 updates） | ≈ 48.6（受成熟期 500 限制） |
    | 每 update credit 增量（512 单元满资格） | 0.00512 |
    | 开发块实测片段密度 | ≈ 0.6 片段/转移 → 每 20,000 转移 ≈ 12,000 片段（外推） |

13. **未做的工作（明确记录，避免被误读为已完成）：** 正式种子矩阵、平稳控制链、正式统计、
    完整闭环评价、preformal 端到端、冻结、任何论文写作。
