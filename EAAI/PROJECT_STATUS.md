> **当前ACME方向**：[三项计算方法分析](../ACME/README.md)已完成；主库191项、189份本地PDF。以下保留前一阶段写作/历史实验状态，不将历史实验转为本篇结果。

# EAAI当前项目状态

2026-10-24：当前文章是**不包含自有实验的纯综述**；已完成报告所列补读、元数据修订、比较表和产业补充。[逐项结果](../docs/RESOLUTION_20261024.md) · [定位](POSITIONING.md)。

190条登记；本轮46项定向核读；170份仓库提取文本、188份本地PDF。N08使用HTML，C90缺全文并排除核心论证。产业合并114条论断，本轮新增22条来源记录、21条论断。旧核查日期和原始数据保留。

## 写作状态

可以开始正文。优先组织范围/方法、机制比较、评价证据和产业角色，再回写引言。C90和新候选Open-World Pedestrian Trajectory Prediction没有全文核验，已做明确排除，不阻塞核心论证。当前任务没有启动训练或硬件实验。

## 历史科学状态（不作为本篇文章结果）


| 分支 | 状态 | 支持范围 | 限制与依据 |
|---|---|---|---|
| E1 | `HISTORICALLY_ACCEPTED` | 局部受控预测与决策诊断；5个训练种子。 | 不支持等效、道路安全或真实道路泛化。 [依据1](../research/Experiment/results/charter_v1/RESULTS.md) |
| E2 | `HISTORICALLY_ACCEPTED_WITH_LIMITS` | 两组预算对照，各5个与E1共享的种子。 | 4 MB在M1未触发容量约束，不能称纯粹有效预算对照。 [依据1](../research/Experiment/results/charter_v1/tables/buffer_ledger.csv) |
| E3_AV2 | `OFFLINE_RESULTS_WITH_PROVENANCE_GAPS` | 已有离线跨城预测与历史统计复算。 | 许可/来源与部分交付源码版本链仍缺；区间跨零。 [依据1](../research/Experiment/.research/experiment_only/supplement_audit_20261013/WRITING_MATERIAL_READINESS.txt) |
| E4_v1 | `NOT_ACCEPTED` | 历史数值可复算，但不符合冻结的正式协议。 | 缺age0；60个检查点提前475次主更新；正式数据来源不完整。 [依据1](../EAAI/E4_AUDIT_AND_REBUILD.md)、[依据2](../project_admin/e4_audit_20261014/checkpoint_timing.json) |
| E4_v2 | `DESIGN_NOT_EXECUTED` | 独立重做与验收设计。 | 没有v2正式训练或台架结果。 [依据1](../EAAI/E4_V2_DESIGN.md) |
| E5_v1 | `LIMITED_DIAGNOSTIC` | 23个部署种子包，3种方法共69个单元，共享1个基础模型。 | 读出与规划耦合受限；事后身份映射不能证明事前冻结。 [依据1](../research/Experiment/deliveries/E5_supplement/04_Status/E5_FINAL_STATUS_SUMMARY.md)、[依据2](../research/Experiment/.research/experiment_only/supplement_audit_20261013/WRITING_MATERIAL_READINESS.txt) |
| E5_v2 | `NO_GO_FORMAL` | Gate B失败，按停止规则结束。 | 没有v2正式矩阵，不构成驾驶或安全效用证明。 [依据1](../research/Experiment/deliveries/E5_paper_package/03_E5_v2_Development/Gate_B_FAIL/gate_b_planner.json) |
| HIL_v1 | `PREFORMAL_INCOMPLETE` | 有主机模拟与单目标合置监督的开发记录。 | 双独立目标集成尚未通过；正式实验未启动。 [依据1](../hil_v1/STATE.json)、[依据2](../hil_v1/evidence/hardware_single_wm_batch_01/wm_normal_01/analysis.json)、[依据3](../hil_v1/evidence/live_session_01/session_final.json) |

状态优先级：当前审计与明确范围的验收记录 > 对应版本的结果与交付记录 > 旧提案、状态快照及文件名。尤其10-14的E4审计优先于10-13综合报告的旧表述；HIL后续单目标开发不等于原设计中的双独立目标验证。


历史实验后续修复属于其他研究范围，不能改写成已完成或本篇必做任务。
