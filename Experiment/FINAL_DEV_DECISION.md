> **2026-09-18 实施更新**：以下为历史记录。当前 B 可行性、精确参考规划与 SUMO 本域模型均已有开发证据；见 [首轮实施报告](7TIV_Execution_Report_20260918.md) 与新版 `readiness.json`。正式矩阵尚未解封。

# 最终开发运行决定（FINAL DEV DECISION）

**日期：** 2026-09-18
**依据：** `4TIV_Preformal_Closure_Decision_Memo.md`（§9 任务 A–E）
**决定：** **ONE_LOCAL_FIX**（已定位并修复一个阻塞原因，已在同一开发检查上复验）。

一句话：定位到"并线安全门 `LC_SAFE_GAP=14m` 与执行模式 `LC_MODE_EGO=512`（尊重他车制动间隙）不一致"，
导致 512 下合流无法完成；已把执行模式统一为 256（仅避免即时碰撞 + 速度自适应，语义与并线任务一致），
同一规则下 A 情境出现合流可行性见证。**B 情境可行性与 A 的可行初态覆盖是随后暴露的第二个问题，
单独追踪，不并入本次修复。**

---

## 1. 决定与边界

- **不是 GO_FORMAL**：B（no-yield）情境尚未展示可行性，且 A 的可行初态区间偏窄（见 §5），
  对称 ABA/BAB 设计会退化，故不能解封正式运行。
- **不是 CLOSE_OPTIONAL_CASE**：不需要新规划器、大规模场景重建或持续扩展工程；阻塞原因是
  单个可定位、一行可修的执行约束失配，且修复后 A 情境端到端完成合流。
- **是 ONE_LOCAL_FIX**：唯一阻塞原因 = `512（尊重他车制动间隙）` 与并线任务本质冲突；修复 = 统一到
  `256（避免即时碰撞 + 速度自适应）`；已复验。

## 2. 解释修订与候选索引核对（任务 A）

### 2.1 措辞修订（A1/A2/A4）
- one-step 结论改写为**"未观察到历史/标签增益"**，不再写"状态充分性/历史无信息"（`PREFORMAL_READINESS.md` §3.1、`readiness.json`）。
- 删除"`min_std_hit_rate=1 => 过度自信`"与"多步必然有 regime 信号"推断：只写"该概率头在这些样本上未展示可变的不确定性表达；是否失准由留出残差与预测尺度匹配判断"。
- lane/intent 来源已注明：部署转移中 `l_e` 保持上一步观测（**显式车道保持近似**，不是学习型横纵向并线模型）、`intent` 由预测 gap_trail 按 env 规则确定性推导（`REPAIR_LOG.md` §7）。

### 2.2 候选索引核对（A3）——修正此前错误
`n_profiles=20`、`switch=6`、`horizon=15`。候选集 hash = `9496b5c04ad5cb2917ed9a57fdb829dbe93f20b74a848e2dfa4c45043d92f2a6`（见 `results/candidate_manifest.json`）：

| idx | a1(前6步) | a2(后9步) | 首命令 |
|---|---|---|---|
| 6 | +2.0 | +2.0 | **+2.0** |
| 18 | +2.0 | 0.0 | **+2.0** |

**此前把干预的 18→6 记为"动作翻转/action_changed=True 是不准确的**：候选 6 与 18 首命令都是 +2.0，
18→6 只改变完整计划的**后半段**，本步已执行首动作未变。已更正（`PREFORMAL_READINESS.md` §3.2、
`readiness.json`、`candidate_manifest.json`）。模型干预证据只支持"预测改变影响候选代价与选中的完整计划"。

## 3. 核心定位（任务 B1 · 第一层：环境是否有可行行为）

### 3.1 诊断（`scripts/sumo_lc_mode_probe.py`）
同一规则（速度封顶在主线流附近 ~16.5 m/s、按间隙分阶段）把自车开进并线窗口（`gap_trail≥14` 且 `gap_lead≥14`），
在三种 lane-change mode 下发起 `changeLane`：

| mode | 语义（SUMO [Change Vehicle State](https://sumo.dlr.de/docs/TraCI/Change_Vehicle_State.html)） | 窗口内结果 |
|---|---|---|
| 512 | 尊重他车速度/制动间隙 + 速度自适应 | **换道始终被拒**（gap_trail=14.45/gap_lead=15.04，超时） |
| 256 | 避免即时碰撞 + 速度自适应 | **合流完成**（final_lane=0） |
| 0 | 不尊重其他车 + 速度自适应 | 合流完成 |

### 3.2 定位结论
`LC_SAFE_GAP=14m` 来自 toy 的 Krauss 间隙启发（`0.5*15+1≈8.5m + 车长 5m ≈ 13.5→14m`），
而 SUMO-512 的"尊重他车制动间隙"在该速度下要求**更大**纵向间隙，故 512 下即使处于几何上的最佳位置
（lead 仅 32m 前，`gap_trail+gap_lead≈29.5m` 的窗口内）也被拒。**512 与 14m 门不一致，使任务不可行。**

### 3.3 修复（ONE_LOCAL_FIX，已落源码）
`LC_MODE_EGO` 512→256（`src/env/sumo_scenario.py`，含修订注释）。建模理由：**匝道合流本质要求
trailing 车辆配合减速让行**，"尊重他车制动间隙"（512）恰好禁止并线所需的跟随车适应行为；
"避免即时碰撞 + 速度自适应"（256）才是并线任务的安全契约（高层安全由 env 安全审计兜底：碰撞移除/贴尾/加速度残差）。

### 3.4 复验（同一检查，`scripts/sumo_feasibility_witness.py`，已用提交后的 256）
- **A/g14、A/g16：合流成功**（`merged=True`，`lc_requests=1/lc_executed=1`，无碰撞）→ 可行性见证成立。
- A/g18–g24：未达窗口（初距过大，追不上）→ 可行初态区间偏窄。
- **B：全部超时，未展示可行性**（见 §5）。

## 4. A/B 多步响应与换道日志（任务 C）

- 换道请求/成功对应（`results/sumo_feasibility_witness.csv`）：A 成功例在窗口打开时 `changeLane` 一次即执行
  （`lc_requested=1, lc_executed=1`）；512 诊断中请求 8 次全被拒（`lc_requested=8, lc_executed=0`）。
- A/B 同初态同命令的 H 步响应分歧（`results/sumo_ab_response.jsonl`）：共同前缀 ~47–83 步完全一致，
  之后 15 步内 trail 速度最大分歧 **1.1 m/s**、`gap_trail` 最大分歧 **~2.0 m**。→ **情境变化真实存在于
  数据与评价时域**（A 让行 `yield_gain=1.2` vs B `0`，不是仅配置名不同）。

## 5. 剩余未解决（单独追踪，不并入本次修复）

1. **B 可行性未展示。** no-yield 下 trail 以 +2.0 m/s² 追近 lead（desired headway 26.4m），
   trail–lead 间隙收敛到 **26.4m < 2×14m=28m**，并线窗口几何性消失；B 下未找到成功例。
   按 §5.1 纪律，只写"未展示可行性"，不写"物理不可能"。**后续二选一**：① `LEAD_GAP` 32→≈40m
   使 B 也有窗口（第二次 one-local-fix，单独改、单独复验）；② 明确案例范围为"A 为唯一可合流情境、
   B 为 no-yield 压力情境"，并说明 ABA/BAB 中 B 作为旧情境时的退化。
2. **A 可行初态区间窄**（g14/g16 可行，g18+ 超时）。正式 test-inits（`initial_gap∈[12,22]`）会大量落在
   不可行区。需与第 1 项一并决定（是拓宽几何，还是把 test-inits 限定在可行区并登记）。
3. **第二/三层（参考规划、SUMO 训练 WM）本次未展开**：按 memo §5.2 决策树第一行"可行行为尚未展示 →
   查约束和行为覆盖；**不要先扩大 WM 训练**"，在可行性定位后暂停第二/三层。修复 256 后 A 已可行，
   下一轮应先跑"模拟器精确后果参考规划 + SUMO 训练 WM"以走完决策树。

## 6. 主预测指标修订（任务 D，已登记）

见 `config/metrics_freeze.json`（revision 1）：
- **主预测指标 = `E_gap`**：H 步 trail/lead 间隙平均绝对误差，单位**米**，分母 `2×|T_i|`（两维 × 有效预测步），
  终止遮罩 = 有效预测步（短轨迹透明报告），分项 = trail/lead gap 各报。实现原语：`free_roll_error` 已返回 `gap_mae`。
- **辅助指标**：两学习维条件 NLL（0.5 因子 + min_std 下限）、各速度 RMSE、trail/lead 间隙分项、行为成功率 S 及违规/超时分项。
- **主差值方向不变**：`ΔE=E_FIFO−E_reservoir`、`ΔS=S_reservoir−S_FIFO`（正 = reservoir 更好）；相对 M0 遗忘 `F_m^E/F_m^S` 单报。
- **数据角色**：train（M0+四臂）/ heldout（seed+1e6）/ test（seed+2e6，正式评价集保持未接触）。
- **修订原因**：部署接口一致性（规划代价只读间隙）+ one-step 未观察到增益（不预设多步差异）。

## 7. formal 技术冒烟与数据隔离（任务 D 后半）

- `config/frozen.json` sha256 = `5a3d81eb23596d818babebfed2429ac88bbccd60bc04433b883b2db6c069a13a`；
  `--formal` 分支读 frozen.json 且 demo 覆盖**只在 `else` 分支**（源码核对：`run_full_experiment.py`）。
- 本轮**未**在正式种子(0..4)上跑 formal 冒烟（避免触碰正式评价场景）；技术冒烟应使用独立
  `preformal_dev` 数据/随机性与开发输出目录（不在正式 `experiment_results.json` 上写）。
  `preformal_dev` 是数据角色建议，当前代码无同名 CLI 参数（不照搬不存在的命令）。

## 8. 原始日志清单（本轮）

| 产物 | 路径 |
|---|---|
| 候选集 manifest + hash | `results/candidate_manifest.json` |
| 可行性见证（提交后 256） | `results/sumo_feasibility_witness.csv` / `.json` |
| 512/256/0 换道模式诊断 | `scripts/sumo_lc_mode_probe.py`（运行输出见上） |
| A/B H 步响应分歧 | `results/sumo_ab_response.jsonl` |
| 指标冻结注册 | `config/metrics_freeze.json` |
| 措辞修正 | `PREFORMAL_READINESS.md`、`readiness.json` |
| 修复日志 | `REPAIR_LOG.md` §6/§7 |

## 9. 下一步（走向 GO_FORMAL 的条件）

1. 对 B 情境作一次单独决策（`LEAD_GAP` 拓宽 或 明确 A-only 合流 + B 压力情境），单独改、单独复验。
2. 走完第二/三层：模拟器精确后果参考规划、SUMO 训练 WM 接入同一规划器（A 情境 g14/g16 组）。
3. 用独立 `preformal_dev` manifest 跑 `--formal` toy 技术冒烟，不触碰正式评价集。
4. 全部通过后解封正式运行；正式数据仍隔离，不要求方法间显著差异。

（综述写作不依赖本案例正结果；若后续判定案例需场景重建规模，则按 [S4] §12 以 `CLOSE_OPTIONAL_CASE`
收束为文献综合，不把开发失败包装成"持续驾驶 WM 无效"的领域结论。）
