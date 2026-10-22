# E1–E5：已有数据、受控实证与审计

先读 [当前状态与结论边界](../../EAAI/PROJECT_STATUS.md)。本目录是原有研究资产和交付版本的整理，不因改投EAAI而改写数据、补齐缺失实验或升级验收结论。

| 分支 | 直接入口 | 使用条件 |
|---|---|---|
| E1/E2 | [结果](results/charter_v1/RESULTS.md)、[统计表](results/charter_v1/tables)、[交接](results/charter_v1/EXPERIMENT_HANDOFF.md) | 三组各5个种子、15个逻辑单元；跨组共享种子，重试不增加样本量 |
| E3 | [交付结果](deliveries/E34_20261012/e3_av2_v1/results/RESULTS_FORMAL.md)、[代码](deliveries/E34_20261012/e3_av2_v1/src) | 离线AV2；许可/数据来源和部分版本链仍缺 |
| E4 v1 | [审计结论](../../EAAI/E4_AUDIT_AND_REBUILD.md)、[交付版本](deliveries/E34_20261012/e4_long_wm_v1) | 不通过正式验收；旧RESULTS_FORMAL命名不覆盖后续缺age0/提前检查点判定 |
| E4 v2 | [重做设计](../../EAAI/E4_V2_DESIGN.md) | 未执行正式训练 |
| E5 v1 | [69个单元](deliveries/E5_paper_package/02_E5_v1_Formal_Results/Bundle_Level_Data)、[统计](deliveries/E5_paper_package/02_E5_v1_Formal_Results/Statistical_Analysis)、[补充修正](deliveries/E5_supplement/01_CORRECTIONS) | 23个部署种子包共享一个基础模型；历史来源链和读出/规划边界保留 |
| E5 v2 | [Gate B](deliveries/E5_paper_package/03_E5_v2_Development/Gate_B_FAIL)、[停止记录](deliveries/E5_paper_package/03_E5_v2_Development/NO_GO_FORMAL_Record) | NO_GO_FORMAL，无正式矩阵 |
| 综合分析 | [10月报告原文](.research/experiment_only/e1_e5_all_in_one_20261013/report_content.txt)、[结构化分析](.research/experiment_only/e1_e5_all_in_one_20261013/analysis_results.json) | 2026-10-13历史分析，E4结论必须结合10-14后续审计 |

`src/`、`scripts/`、`config/`保留E1/E2历史实现；`deliveries/`分别保存E34写作包、E5研究包和E5修正包，不混并不同时间版本的源代码。`runs/`提供运行元数据，原始轨迹和多数权重保持本地。交付包展开记录及排除项见 [assets.json](../../catalog/assets.json)。

无需模型或仿真器的检查，在仓库根运行：

```bash
python scripts/recompute_e12_summary.py
python tools/test_e4_acceptance_contract.py
```

前者复算保留逐种子表的均值和区间，后者验证实际缺项和提前保存缺陷会被拒绝。这不等于重训、样本级全量复现或安全验证。完整复现范围见 [数据说明](../../docs/DATA_AVAILABILITY.md)。
