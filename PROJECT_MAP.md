> **当前文献状态（2026-09-18 用户导入）**：[归档与证据准备报告](process/user_import/2026-09-18/README.md)。8 篇用户正文已移入总库，7 个目标正文缺口解决；总库 6,853 条。新版项目登记 159 条（134 核心 + 24 检索增补 + 用户前作 1），不将全部登记项视为已完成纳入。以下旧轮次数字保留为历史。

> **实验状态更新（2026-09-19）**：优先读取 [STATE](Experiment/.research/STATE.json)、[EXEC_PLAN](Experiment/.research/EXEC_PLAN.md)和[研究章程](Experiment/9TIV_Codex_Autonomous_Research_Charter.md)。新 `charter_v1` 已 GO_FORMAL，E1/E2 队列运行中。下列早期审查的“门槛关闭/待修复”属于历史状态，不覆盖最新源码与运行证据。已形成[可审阅实验相关章节](Survey_paper/Continual_Update_Empirical_Sections.md)。

# 项目目录与版本导航

日期：2026-09-18。当前目标按本轮要求为 **survey + 受控实验，面向 IEEE T-IV**。历史提案将实验列为可选，不能据此把本轮实验目标自动取消。

## 推荐阅读顺序

1. [项目审查报告](project_audit/2026-09-18/PROJECT_REVIEW.md)：当前结论及优先问题。
2. [研究提案 v2.0](TIV_Continual_Driving_World_Models_Narrative_Proposal.md)：研究范围、RQ1–RQ4、C1–C3。
3. [证据综合与实验计划](TIV_Evidence_Synthesis_and_Driving_Experiment_Plan.md)：主线和案例理由，其中数量和实验指标需按最新审查更新。
4. [证据账本](evidence/evidence_ledger.csv)与[研究单元映射](project_audit/2026-09-18/study_manifest.csv)：当前类别以账本字段为准，不按 A/B/C/D 文件名前缀推断。
5. [最新开发决定](Experiment/FINAL_DEV_DECISION.md)及[审查中的实验问题](project_audit/2026-09-18/PROJECT_REVIEW.md#5-实验设计与实现审查)：最新决定不等于 formal 已解封。
6. [实验扩展与执行路线](Experiment/5TIV_Experiment_Expansion_and_Execution_Roadmap.md)：本轮研究目标、科学有效性问题、受控主实验及真实驾驶数据扩展；是设计建议，未改动冻结协议或运行正式实验。
7. [实验协议 vNext 草案](Experiment/6TIV_Protocol_vNext_Draft.md)及[机器可读设计规格](Experiment/design/protocol_vnext.draft.json)：主对比、开发网格、正式矩阵、数据权限、统计和实施验收。JSON 是规格而非当前 runner 可执行配置；正式门槛仍关闭。
8. [首轮实际实施报告](Experiment/7TIV_Execution_Report_20260918.md)：入口/指标修复、288 个 SUMO 可行性 episode、精确参考规划、本域模型与信息歧义诊断，以及原始结果和验证入口。

## 当前目录分工

| 目录或文件 | 应存放内容 | 使用说明 |
|---|---|---|
| 根目录两份提案 | 范围与设计 | 保留日期、替代关系，不充当运行记录 |
| `Survey_paper/Selected_Papers_Survey_v2.xlsx` | 136 条初选条目 | 两对版本合并后为 134 研究单元；不是最终证据底账 |
| `Survey_paper/` | 未来正文、补充材料、图和参考文献 | 当前有选文表和 README，没有正文稿 |
| `evidence/evidence_ledger.csv` | 当前分类与能力摘要 | 134 行，A10/B31/C83/D10；字段定义仍需修订 |
| `evidence/{id}.md` | 逐篇证据笔记 | 140 份；稳定 ID 不随分类变化重命名 |
| `evidence/_md/{id}.md` | 源文表示 | 本轮已修复 C84/D07 的全文源表示；其余原记录未重新精读 |
| `evidence/_INDEX.md` | 当前证据索引 | 已按当前核心账本刷新，补充项另列 |
| `evidence/independent_evaluation_recoding.csv` | 独立评价重编码 | 需重新区分公开代码、公开数据、外部动力学和独立复现 |
| `Experiment/src/`、`scripts/`、`tests/` | 当前实验实现 | 本轮仅审查与运行现有测试，没有修改科学代码 |
| `Experiment/config/frozen.json` | 正式参数草案 | CLI 尚未完整执行冻结约束；存在文件不代表正式协议有效 |
| `Experiment/config/metrics_freeze.json` | 指标修订登记 | E_gap 尚未接通主结果与图表 |
| `Experiment/results/` | 当前开发结果 | 不应自动视为正式论文结果；toy 当前为 2 seeds × ABA |
| `Experiment/development_v0/`、`development_v1/` | 历史源码/报告/结果快照 | 不与当前结果混合汇总 |
| `process/` | 文献筛选和证据构建过程 | 部分脚本仍依赖旧路径或 Excel 行号，需修复后才能重跑 |
| `evidence.zip` | 历史证据包 | 不能替代展开目录的最新修订 |
| `project_audit/2026-09-18/` | 本轮审查、映射、检查结果 | 与科研结果隔离 |

## 实验文档时间线

| 文档 | 作用 |
|---|---|
| [1EXPERIMENT_PLAN.md](Experiment/1EXPERIMENT_PLAN.md) | 初始实验协议；主指标 NLL 已被后续登记修订 |
| [2TIV_Merge_Experiment_Audit_and_Repair_Plan.md](Experiment/2TIV_Merge_Experiment_Audit_and_Repair_Plan.md) | 第一轮问题与修复建议 |
| [3TIV_Preformal_Readiness_and_Next_Run_Plan.md](Experiment/3TIV_Preformal_Readiness_and_Next_Run_Plan.md) | 正式前准备建议 |
| [4TIV_Preformal_Closure_Decision_Memo.md](Experiment/4TIV_Preformal_Closure_Decision_Memo.md) | 有限开发诊断与收束要求 |
| [FINAL_DEV_DECISION.md](Experiment/FINAL_DEV_DECISION.md) | 2026-09-18 ONE_LOCAL_FIX；B 可行性和域内 WM 闭环未闭合 |
| [readiness.json](Experiment/readiness.json) | ready_for_formal=false；部分描述仍停留在 9 月 17 日 |

## 下一轮采用的目录约定

无需立即大搬家。先在现有结构内建立一个真实入口：

```text
Survey_paper/                 正文、引用、投稿图表
evidence/                    已审核的研究单元与证据
Experiment/
  config/                    版本化协议、开发和正式数据角色
  results/dev/<run_id>/       以后新增的开发运行
  results/formal/<run_id>/    解封后新增的正式运行
  development_v0,v1/         历史归档
project_audit/<date>/         项目审查与验收记录
```

运行目录应保存实际解析参数、代码/配置/数据哈希、环境版本、随机种子列表、指标版本、每 episode 结果及检查点文件。正式结果只新增，不覆盖现有 `experiment_results.json`。以上 run 目录为建议约定，本轮未制造空的正式结果。

> 2026-09-18 后续更新：[文献补充、修复及失败清单](process/literature_repair/2026-09-18/README.md)。8 篇正文取得（2 修复、6 新增），5 篇正文和 2 项 SI 待解决。
