# 历史实验归档与恢复

2026-10-24。当前文章为ACME纯综述；以下状态保留为项目历史，不进入本文结果，也不要求补做。

| 分支 | 原状态 | 原限制与证据 |
|---|---|---|
| E1 | `HISTORICALLY_ACCEPTED` | 不支持等效、道路安全或真实道路泛化。 [依据1](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/research/Experiment/results/charter_v1/RESULTS.md) |
| E2 | `HISTORICALLY_ACCEPTED_WITH_LIMITS` | 4 MB在M1未触发容量约束，不能称纯粹有效预算对照。 [依据1](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/research/Experiment/results/charter_v1/tables/buffer_ledger.csv) |
| E3_AV2 | `OFFLINE_RESULTS_WITH_PROVENANCE_GAPS` | 许可/来源与部分交付源码版本链仍缺；区间跨零。 [依据1](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/research/Experiment/.research/experiment_only/supplement_audit_20261013/WRITING_MATERIAL_READINESS.txt) |
| E4_v1 | `NOT_ACCEPTED` | 缺age0；60个检查点提前475次主更新；正式数据来源不完整。 [依据1](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/EAAI/E4_AUDIT_AND_REBUILD.md)、[依据2](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/project_admin/e4_audit_20261014/checkpoint_timing.json) |
| E4_v2 | `DESIGN_NOT_EXECUTED` | 没有v2正式训练或台架结果。 [依据1](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/EAAI/E4_V2_DESIGN.md) |
| E5_v1 | `LIMITED_DIAGNOSTIC` | 读出与规划耦合受限；事后身份映射不能证明事前冻结。 [依据1](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/research/Experiment/deliveries/E5_supplement/04_Status/E5_FINAL_STATUS_SUMMARY.md)、[依据2](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/research/Experiment/.research/experiment_only/supplement_audit_20261013/WRITING_MATERIAL_READINESS.txt) |
| E5_v2 | `NO_GO_FORMAL` | 没有v2正式矩阵，不构成驾驶或安全效用证明。 [依据1](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/research/Experiment/deliveries/E5_paper_package/03_E5_v2_Development/Gate_B_FAIL/gate_b_planner.json) |
| HIL_v1 | `PREFORMAL_INCOMPLETE` | 双独立目标集成尚未通过；正式实验未启动。 [依据1](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/hil_v1/STATE.json)、[依据2](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/hil_v1/evidence/hardware_single_wm_batch_01/wm_normal_01/analysis.json)、[依据3](https://github.com/AnXu-ITS/Continual_Driving_World_Models/blob/09f5ed4044c3b788c208719e36f53f00ef4d59bd/hil_v1/evidence/live_session_01/session_final.json) |

## 恢复位置

- 整理前Git提交：`09f5ed4044c3b788c208719e36f53f00ef4d59bd`；[该版本完整目录](https://github.com/AnXu-ITS/Continual_Driving_World_Models/tree/09f5ed4044c3b788c208719e36f53f00ef4d59bd)。
- 工作区完整Git快照：`archive/retired_experiments_20261024/github_before_cleanup.zip`；SHA-256：`db32fd3046410f2062224691c2d4d47a64645302d87b114a109f4d2c312c0eb5`。
- 移出的Git文件：工作区`archive/retired_experiments_20261024/repository/`；原工作区文件：同级`workspace/`。
- 旧运行目录的1,869个文件在移入回收站前逐文件对照完整迁移ZIP验证；保留包为`archive/migration_packages/verified_20261014/TIV_Migration_Part2_Experiment_Data.zip`，包内前缀`TIV_Continual_Driving_World_Models_survey/Experiment/runs/`。
- 从ZIP恢复时解压至新的专用恢复目录，再按记录路径取用；不要覆盖当前综述目录。回收站也可还原，但长期恢复依据是保留ZIP与Git历史。
- [机器可读归档清单](../catalog/retired_assets_20261024.json)逐项保存移出的Git路径、当前本地路径和哈希；工作区管理目录还保存17,065项移动前哈希及完整移动清单。

历史源码、配置、结果与审计均有恢复渠道。旧章程或PASS标签不是当前自动执行指令；E4拒收、E5停止、HIL未完成状态不会因为归档而提升。
