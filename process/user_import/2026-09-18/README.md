# 用户下载文献归档与证据准备

完成日期：2026-09-18。

**8 篇正文已从 `新增下载/` 移入总库，解决 7 篇既有目标的缺失正文，新增用户前作 U01。** 总库当前 **6,853 条**；旧记录按 DOI 更新，未重复增加这 7 篇。另取得 C2INet 的 5 页出版社 SI 和 Nature 论文的 40 页公开审稿文件。

## 主要交付

- [新版项目 Excel 清单](../../../Survey_paper/outputs/user-import-20260918/Selected_Papers_Survey_v3.xlsx)：159 条登记，保留核心/检索增补/用户前作的区别，附本轮阅读与引用表。
- [对应 CSV](../../../Survey_paper/Selected_Papers_Survey_v3.csv)：机器可读的当前状态。
- [用户前作完整证据卡](../../../evidence/U01.md)与[引用整合及英文段落](SELF_CITATION_INTEGRATION.md)。
- [8 篇参考文献 BibTeX](imported_references.bib)、[逐条主张与页码](evidence_claims.csv)、[当前材料缺口](DOWNLOAD_FAILURES_CURRENT.md)。
- [移动记录](migration_manifest.csv)、[数据库变更](database_changes.csv)、[核验记录](VALIDATION.md)。修改前的数据库、账本和受影响旧清单保存在 `backups/`。

## 本轮处理的论文

| ID | 论文简称 | 正文页数 | 处理结果 |
|---|---|---:|---|
| C84 | CLTP-MAN / memory augmented networks | 13 | 由待核验背景改为 C 类跨领域持续预测；补齐保持协议 |
| D07 | Progressive Robustness-Aware World Models | 21 | TechRxiv v1 全文；仍为近邻综述，非持续学习实证 |
| S02 | Rethinking Trajectory Prediction / OTFCL | 7 | 单遍、任务 ID 隐藏和保持测试的协议依据 |
| S03 | DESN | 12 | 结构扩展与车辆预测保持；预印本；成本/性能配置差异保留 |
| S09 | C2INet | 13 | 期刊正文 + 5 页 SI；核对多任务、多 epoch 实际协议 |
| X11 | Dynamic adjustment of feature weights | 15 | 保持与成本消融；记录任务协议、表号/数值一致性限制 |
| X15 | Loss of plasticity | 26 | 含 Methods / Extended Data；另有 40 页公开审稿文件 |
| U01 | From Foresight to Reactive Traffic Worlds | 24 | 含 6 页 SI；完整综述卡；整合进 3 份项目设计文档 |

核心集仍为 **134 个研究单元**，现全部有有效本地 PDF；当前类别 A10/B31/C83/D10。新版登记总数 **159 = 134 核心 + 前两轮24个检索增补 + 用户前作1**。这不是“159 篇均已完成正式纳入”：未在本轮精读的增补文献仍标为待完整编码。历史 v1/v2 工作簿保留，不静默覆盖原始筛选历史。

## 用户前作如何服务当前选题

前作解释“模拟器具有什么干预响应、策略循环与评价能力”。当前 survey + 实验研究“这些能力经过持续更新后能否保持，以及保持是否支持驾驶决策”。已在研究提案、证据综合、实验计划中明确引用，并提供 Related surveys、Evidence coding、Experimental rationale、Limitations 四个英文落笔位置。

前作作为已有概念框架，持续学习效果仍引用原始实证与将来完成的本项目实验。未把前作分类再次写成本项目首次贡献；未宣称当前正式实验已经成功。最新主预测指标按冻结文件为 E_gap，条件 NLL 为辅助；正式实验仍未解封。

## 重要元数据问题

**U01 本地 PDF 有 6 位作者，SSRN/Crossref 有 5 位，缺少 Hanrong Zhang。** 本轮按用户本地版本保留六作者顺序，BibTeX 注明差异并标为 SSRN 预印本。后续用户已明确要求忽略此差异：保留来源记录，不再作为待确认事项或项目阻塞项；没有改动外部 SSRN 页面。

D07 的 “JOURNAL OF LATEX CLASS FILES / AUGUST 2021” 是模板页眉，年份采用 TechRxiv 封面 2025。C84 的第五作者沿用前轮已核实的规范名 Chu Kiong Loo，原 PDF 印作 Loochu Kiong，保留这一差异，不当成两位作者。

## 对文献准备和实验论证的实际影响

1. **S02 应优先进入持续协议节**：零样本泛化、在线适应和历史保持是三种不同测试；One-Shot 与 Few-Shot 的数据重复次数也不同。
2. **S09 的 online 标签需限定**：SI 算法按任务域、每任务多 epoch 运行，不能与 S02 的单遍 task-free 不加区分地比较。
3. **结构扩展和记忆机制要记完整成本**：S03 每任务增加参数，C84 的外部 key–value 记忆不包含在“1% 回放”数字中；X11 的 10.8 ms 只是前向推理。
4. **预测保持、驾驶结果和塑性分开**：X11 的 FR 不等于碰撞安全，X15 的长期学习能力也不能由 ABA 三阶段推出。

当前未取得正文目标为 **0**。仍有 A12/S01/X03/X10 的材料缺口和 X14 的最终版附件比对；详细状态与前轮/本轮尝试见[当前失败与缺口清单](DOWNLOAD_FAILURES_CURRENT.md)。
