# 单一受控实验：循环交互变化下，预测保持是否对应驾驶决策保持？

> **当前状态（2026-09-19）**：配对统计、恢复快照、资源计量和独立 preformal 验证已完成；新协议 `charter_v1` 已通过可执行验收并启动 E1/E2 正式队列。**运行中不等于结果已完成**。请先读 [实时状态](.research/STATE.json)、[滚动计划](.research/EXEC_PLAN.md)及[冻结协议](config/charter_v1/analysis_spec.json)。9 月18 日早期审查、下文旧演示和旧快速开始命令均为历史材料，不作为重新开工入口，也不作为正式结果。

**最新工作流：EXPERIMENTS_ONLY。** 论文写作与自动镜像已撤销，参见 [WORKFLOW_CONTROL](.research/WORKFLOW_CONTROL.json) 和[最新用户指令](TIV_Codex_Experiment_Only_Stop_Before_Writing.md)。确认实际进程及创建时间，只有受控调度器已停止时，才使用 `python .research/experiment_only/run_experiments_only.py` 恢复；不重复启动健康实验。旧 `scripts/run_charter_batch.py` 和 `scripts/collect_charter_results.py` 保留为冻结来源，不再作为运行入口。受控队列完成技术验收后进入 `WAITING_FOR_USER_OPTIMIZATION`，不会生成或继续论文。正式科学源码和配置保持原哈希。

narrative survey《Continual Learning for World Models in Autonomous Driving》的受控实证案例（G2 检验）。

> **主问题**：同一动作条件驾驶世界模型连续更新后，旧情境预测损失更低，是否也对应更正确地选择并线动作？

## 快速开始（toy env，无 SUMO 依赖）

```bash
cd Experiment
pip install -r requirements.txt        # numpy, torch（可选 PyYAML、SUMO/traci 仅 SUMO 场景需要）
python scripts/check_reproducibility.py   # §9.2 可复现性 gate
python scripts/run_identifiability.py     # §7.5 可辨识性前置 gate
python scripts/run_pipeline.py            # 完整管线（step1→identifiability→主比较→排序诊断）
python scripts/run_full_experiment.py --env toy --seeds 3 --orders ABA,BAB  # 开发规模；输出路径问题见审查
python scripts/run_full_experiment.py --env sumo --seeds 2 --orders ABA,BAB  # SUMO 场景主比较（需 SUMO 1.18+）
python scripts/make_figures.py --env toy    # 由 results/experiment_results.json 生成论文用图
python scripts/make_figures.py --env sumo   # 由 results/experiment_results_sumo.json 生成 SUMO 用图
python scripts/verify_sumo_scenario.py      # SUMO 场景验证清单（一条命令跑完 §9 自检）
python -m pytest tests/ -q                # 冒烟测试
```

## 目录

- [`1EXPERIMENT_PLAN.md`](1EXPERIMENT_PLAN.md) —— 初始设计文档（主预测指标已在后续登记中修订）。
- `config/default.yaml` —— 起始开发参数（§7.4）；正式主比较前须冻结为 `config/frozen.json`。
- `src/env/toy_env.py` —— 确定性对象状态匝道并线（A/B 情境响应）。
- `src/env/sumo_scenario.py` —— SUMO + TraCI 反应式匝道并线（加速车道+换道，§9 安全层/反事实/replay-to-branch，本机 SUMO 1.27.1 实测通过）。
- `config/sumo/` —— SUMO 场景文件（net/rou/sumocfg 等）与 `generate_sumo_network.py` 生成器。
- `src/model/` —— 世界模型（GRU+MLP，含观测内部标准化）、回放缓冲（FIFO/Reservoir）、固定规划器（分段"等待→并入"候选剖面）。
- `src/training/` —— 四臂训练、可辨识性诊断。
- `src/eval/` —— 版本×情境审计矩阵、候选排序诊断、统计。
- `src/pipeline.py` —— 编排。
- `scripts/run_full_experiment.py` + `scripts/make_figures.py` —— 多种子×多顺序主比较与论文用图。
- `results/` —— 原始结果 JSON 与三张图（审计矩阵 / 主比较 / 排序诊断）。

## 四臂对照（§7.6）

| 方法 | 更新方式 |
|---|---|
| Frozen | 首情境训练后冻结全部预测权重 |
| Sequential | 只按固定配额训练当前数据，无回放 |
| Recent-FIFO | 固定容量近期窗口回放 |
| Reservoir-Replay | 同容量历史蓄水池回放 |

## 纪律（不可省略）

1. 学习器不接收 regime ID / 切换时刻 / 全局时间 / 文件名 / 种子；评价器可知 A/B。
2. 返回 A 并重新训练**之前**测试 A（审计矩阵按阶段末 checkpoint 展开）。
3. 所有分支 = 测试侧审计，不回流到模型/回放采样/风险阈值/候选模板。
4. 有限零碰撞不能推断真实部署安全；所有失败/超时进入成本与性能分母。
5. 结果不显著时写"不确定"，不把"不显著"称作"脱节已证明"。

## 状态

当前为**设计 + 可运行骨架 + toy/SUMO 演示规模主比较（已出图）**。

- 观测采用 **ego 相对坐标**（有界）：`obs=[x_e(里程), v_e, l_e, gap_trail, v_trail, gap_lead, v_lead, intent]`，
  其中 `gap_trail=x_e−x_trail`、`gap_lead=x_lead−x_e`；避免绝对位置无界导致 WM 归一化失配。
- 世界模型带**运动学先验**：rollout 时自车速度/位置与纵向 gap 由精确相对运动学
  `v_e'=clip(v_e+a·dt)`、`gap_trail'=gap_trail+(v_e'−v_trail')·dt`、`gap_lead'=gap_lead+(v_lead'−v_e')·dt`
  覆盖模型噪声预测，只有他车速度（让行/巡航响应）与 lane/intent 来自模型。否则无界里程逐点预测
  误差在闭环多步展开中污染 GRU → planner 选出反号动作 → 全情境 S=0。
- toy 演示规模（120 updates, 3 seeds）已出非退化结果：BAB 序下 sequential 遗忘最重、fifo/reservoir 更轻。
- SUMO 演示规模（120 updates, 2 seeds）已出非退化结果：frozen 学不会新情境 B，continual 臂学会 B 且未遗忘 A。
- 正式实验仍须：① 完成 §7.5 可辨识性诊断；② 冻结 `config/frozen.json`；③ 提高 updates（default.yaml 2000）/
  种子/分层测试集后跑正式主比较。toy 与 SUMO 演示规模 S 均为演示用途，不代表真实部署结果。
