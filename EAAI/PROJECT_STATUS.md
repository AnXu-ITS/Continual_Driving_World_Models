# EAAI 当前项目状态

整理日期：2026-10-22。目标期刊：Engineering Applications of Artificial Intelligence。当前方向：工程导向的批判性综述，连接产业部署、持续适应与更新后验证。工作题目与正文组织见 [POSITIONING](POSITIONING.md)。

## 证据与材料

171条文献登记、146条编码账本记录、151份提取文本、170份本地PDF分别计数；C90正文缺失。产业语料有93条论断、42条归档来源和66条含重叠的核查记录，保留2026-10-16来源核查日期。[语料指南](../docs/CORPUS_GUIDE.md)说明这些数量的口径。

旧迁移报告仅证明相对于原清单的文件恢复，不能代替科学复算或许可核验。本次Git版本提供可阅读的小型资产，外部大文件见[可用性说明](../docs/DATA_AVAILABILITY.md)。

## 科学状态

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

## 后续工作

1. 用统一文献索引组织部署—更新—保持—评价证据，保留新增来源的访问日期、版本和读取范围。
2. E3补齐AV2来源/许可记录与交付源码差异链；E5保留事前记录缺失，不伪造补建时间。
3. E4 v2先完成新的数据来源链、age0与精确时点保存逻辑、独立探针和开发验收，再决定正式矩阵。
4. HIL先完成双独立目标集成、时序和回退证据，不能以主机模拟或单目标结果替代。
5. 稿件中将主要结果、协议偏离与结论限制放正文；旧结果版本与新研究设计清晰区分。

本次完成仓库整理、字节与索引检查及另列的轻量软件/统计验证，没有训练模型、操作目标机、改写历史实验数据或完成投稿稿件。
