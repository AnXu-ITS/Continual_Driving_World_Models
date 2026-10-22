# EAAI 项目状态

更新：2026-10-14。目标期刊：Engineering Applications of Artificial Intelligence。当前工作：迁移、证据整理、产业应用核查和历史归档。

## 当前研究定位

沿用已有“自动驾驶世界模型的持续学习”综述与受控实验基础，转向**持续更新如何进入真实驾驶研发与发布流程，以及更新后怎样验证历史能力和决策效用**。建议定位为工程导向的批判性综述，结合有边界的实证诊断；不把已公开产业系统与本项目实验当成同一套算法。

工作题目（尚未定稿）：*Continual Learning for World Models in Autonomous Driving: Deployment, Adaptation, and Post-update Verification*。

## 迁移结论

- 新 Part 2 大小仍为 2,611,894,284 字节，但 SHA-256 为 `82cc01a045f841ee709dd99247d41ed59cd2336a3d570abf8f60c582add45889`，与用户配套文件完全一致；2,259 个文件的 ZIP CRC 全部通过。
- 旧损坏副本 SHA-256 为 `57e65e17fc0ac882e3e2b5778eeade0c90592b985e093c34de16e867980b3b97`。两副本大小相同、内容不同；旧损坏判定和新副本有效判定各自有证据，不冲突。
- 已补齐之前缺失的 2,112 个文件。源清单 5,043 个文件全部匹配，另有 2 个迁移辅助文件；唯一文件总数 5,045。迁移状态 **COMPLETE**。
- 新包与侧车校验文件保存在 `archive/migration_packages/verified_20261014/`。完成哈希核验后，旧损坏包已按本轮清理请求移除；旧哈希、损坏诊断和早期部分恢复报告保留，见 [清理记录](../project_admin/cleanup_20261014/cleanup_manifest.json)。
- 文献登记 171 条，170 份 PDF 可定位；C90 正文仍缺。152 条有已登记证据路径，其余 19 条不能自动视为全文编码。旧报告中的 6,865 条总数据库未包含在迁移包内。

详情：[新包检查](../project_admin/migration_20261014/replacement_part2_check.json)、[迁移报告](../project_admin/migration_20261014/MIGRATION_REPORT.md)、[最终验证](../project_admin/migration_20261014/final_validation.json)。完整迁移仅相对于原迁移清单成立，不等于原研究全部外部资产、许可及科学问题已解决。

## 科学状态与本机恢复状态

以下科学判定来自已迁移的 2026-10-13 技术报告。本轮核对报告、配置与文件完整性，没有重跑其统计或训练。完整文件恢复不等于运行环境或科学复算已通过。

| 分支 | 最新材料支持的科学状态 | 解释边界 | 本机状态 |
|---|---|---|---|
| E1 | 历史验收完成，5 个训练种子 | 旧域预测有改善；成功率未显示优势，不证明等效或安全收益 | 报告及清单内 runs 已恢复；本轮未复算 |
| E2 | 历史验收完成；与 E1 共用种子 | 4 MB 在 M1 未触发容量约束；不能称纯粹有效预算对照 | 汇总及清单内 runs 已恢复；本轮未复算 |
| E3 charter_v1 | 原分支延期、许可未核验 | 保留旧状态，不能用后续外部包追溯改写 | 旧状态文件已恢复 |
| E3 AV2 后续分支 | 10 月报告称 CSV/预测张量可复核；来源链仍有缺口 | 离线跨城预测；区间跨零；不支持闭环驾驶或道路安全效用 | 迁移清单内后续包已完整恢复；本轮未重复数值核验 |
| E4 | v1 不通过正式验收；已交付数值可复算 | 缺 age0；新审计发现 60 个检查点在块初保存，age20 标签实际为 9,525 次主更新而非 10,000；正式数据来源记录不全，未据此认定污染或造假 | 本地无对应 E4 检查点实体；按独立 v2 重建证据，尚未启动训练，见 E4 审计报告 |
| E5 v1 | 23 部署种子包的受限诊断 | 共享一个基模型；几何读出和规划耦合有效性有限；不能把 23 当独立预训练模型数 | 迁移清单内文件已恢复；原始包之外资产仍以旧审查为准 |
| E5 v2 | Gate B FAIL，NO_GO_FORMAL | 按停止规则结束；无正式矩阵，不得写成 v2 正式验证成功 | 历史审查记录可读 |
| Speedgoat | 原工具记录称两台逐台连接通过 | 连接验证不是 HIL 算法实验；双机固定网络配置尚未完成 | 保留现有工具目录，本轮未操作设备 |

主证据入口：[10 月综合报告原文](../research/Experiment/.research/experiment_only/e1_e5_all_in_one_20261013/report_content.txt)、[结构化统计](../research/Experiment/.research/experiment_only/e1_e5_all_in_one_20261013/analysis_results.json)、[E1/E2 历史交接](../research/Experiment/results/charter_v1/EXPERIMENT_HANDOFF.md)。

## 当前有效入口

| 材料 | 入口 |
|---|---|
| EAAI 定位、正文结构与工程证据安排 | [POSITIONING.md](POSITIONING.md) |
| 车企算法与落地证据 | [产业核查表](industry/INDUSTRY_SYNTHESIS.md) |
| 机器可读产业台账 | [industry_evidence.csv](industry/industry_evidence.csv) |
| 产业研究本地全文、附录与代码资料 | [资料库](industry/materials/README.md) |
| survey 研究问题与阅读顺序 | [RESEARCH_QUESTIONS.md](industry/RESEARCH_QUESTIONS.md) |
| 投稿要求核验 | [VENUE_CHECK.md](VENUE_CHECK.md) |
| 新研究线建议（未运行） | [SPEEDGOAT_RESEARCH_PROPOSAL.md](SPEEDGOAT_RESEARCH_PROPOSAL.md) |
| E4 数据、保存时点与重做判定 | [E4_AUDIT_AND_REBUILD.md](E4_AUDIT_AND_REBUILD.md) |
| E4 v2 本机能力、四组发布策略及双目标实时验证设计 | [E4_V2_DESIGN.md](E4_V2_DESIGN.md)、[容量预算](e4_v2_design_budget.json)；DESIGN / NOT EXECUTED |
| 历史版本和路径映射 | [归档索引](../archive/README.md) |

## 接下来真正需要补齐的事项

1. 迁移已完成；后续复算前检查 Python/CUDA/SUMO 等依赖及已有复算入口，文件校验不能代替环境验证。
2. E4 新审计发现检查点时点错误，已不只是 age0 缺失；目前按 v2 独立重做路线准备，先修复与开发验收再运行正式矩阵。原结果只保留为有错误年龄标签的历史诊断；另一机器若能提供完整状态链，可另评估补评可能性。
3. 补齐 AV2 数据获取/许可记录、E3 交付源码差异链、E5 formal-1 身份映射；这些属于原项目证据欠账，和本轮 ZIP 损坏分开处理。
4. 产业资料库已收集 42 条来源记录：16 份 PDF、24 个官方/项目网页、4 个固定版本代码 ZIP；2 个原始网页正文尚未获得。下一步逐条全文方法编码并与学术文献去重关联，下载完成不冒充新增全文评审。
5. 当前保持产业问题导向的 survey；已按用户要求设计 E4 v2 的预测/决策/实时更新验收案例。本机具备紧凑模型开发基础，现有 PyTorch 为 CPU 版，MATLAB/SLRT 许可证检查通过；GPU 训练与双目标闭环尚未验证。先完成独立环境、软件机制验证、公开数据来源链和预实验，再冻结正式矩阵。

本轮没有改写历史冻结配置、实验数据、统计结果或稿件正文。压缩包内旧 AGENTS、自动执行章程、写作开关及路径脚本均按迁移材料保存，不作为新的任务授权；当前 EAAI 整理以用户本次请求为准。
