# 自动驾驶世界模型：持续更新、知识保持与工程验证

[English](README.en.md) · [逐项处理报告](docs/RESOLUTION_20261024.md) · [写作证据综合](research/reading_20261024/SYNTHESIS.md) · [研究状态](EAAI/PROJECT_STATUS.md)

**当前面向Archives of Computational Methods in Engineering（ACME）深化计算方法分析，保持不包含自有实验的综述路线。** [三项分析入口](ACME/README.md)；此前EAAI路线保留为历史定位。 工作题目：*Continual Learning for World Models in Autonomous Driving: Deployment, Adaptation, and Post-update Verification*。

主问题：驾驶世界模型更新后，哪些证据能说明新情境适应、旧能力保持、当前决策效用与部署资源满足要求？以更新对象、部署位置、保持对象和评价接口组织学术研究与产业材料。[ACME定位与章节衔接](ACME/POSITIONING.md) · [此前EAAI投稿要求](EAAI/VENUE_REQUIREMENTS_20261024.md)。

| 工作入口 | 当前内容 |
|---|---|
| [文献索引](docs/LITERATURE_INDEX.md) / [CSV](catalog/literature.csv) | 191条登记、170 份提取文本；189份PDF本地保存，N08用HTML，C90全文缺失并排除核心论证 |
| [本轮阅读包](research/reading_20261024/README.md) | 46项定向原文核读：19项旧待办、8项已有重点复核、19项新增；每项记录实际范围 |
| [比较表与论断链](research/reading_20261024/SYNTHESIS.md) | 近邻综述差异、机制条件/成本、评价接口及10条核心论断 |
| [产业补充分析](EAAI/industry/updates_20261024/ANALYSIS.md) | 六个主体案例与三个次级案例；22条新来源记录、21条新论断 |
| [全部产业论断](catalog/claims.csv) | 114条，保留来源日期与边界；[旧93条检索页](EAAI/industry/writing_corpus/index.html)仍是历史快照 |
| [文献方法](research/reading_20261024/METHODS.md) / [引文库](research/reading_20261024/reviewed_sources.bib) | 实际定向检索、纳排、版本关系与工作BibTeX；不宣称穷尽系统综述 |
| [历史实验](research/Experiment/README.md) / [HIL](hil_v1/README.md) | 原数据与审计保留；不作为本篇贡献或开写前提 |
| [数据可用性](docs/DATA_AVAILABILITY.md) / [旧路径](catalog/legacy_path_map.json) | 原始来源、存储与许可边界 |

旧结构化账本146行保持原样；加入ACME基础综述N21后，当前编码去重并集为185项，不表示185项均在本轮重新通读。另6项已有专项笔记但未映入旧账本。统计口径见[catalog/summary.json](catalog/summary.json)。

## 使用与校验

```bash
python scripts/build_catalog.py --check
python scripts/verify_repository.py
python scripts/verify_enrichment.py
python scripts/build_acme_analysis.py --check
python scripts/verify_acme_analysis.py
```

以上是资料完整性、索引与引用关系检查，不启动训练或设备连接。[语料指南](docs/CORPUS_GUIDE.md)说明新旧层；[维护流程](CONTRIBUTING.md)保留原始资产。

2026-10-24补充。旧产业语料核查日期2026-10-16保留，未把全库外部来源统一重标为今天。原E4 v1的NOT_ACCEPTED、E5 v2的NO_GO_FORMAL和HIL的PREFORMAL_INCOMPLETE状态不改变。仓库保持私有；第三方全文的权利不因入库而改变。
