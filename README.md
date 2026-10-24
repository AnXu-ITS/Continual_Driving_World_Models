# 自动驾驶世界模型的持续学习：ACME综述

[English](README.en.md) · [写作蓝图](ACME/WRITING_BLUEPRINT.md) · [当前状态](ACME/PROJECT_STATUS.md)

**面向 Archives of Computational Methods in Engineering（ACME）的纯综述，不包含自有模型、仿真或硬件实验。**

主问题：驾驶世界模型怎样吸收新经验、保留仍然有效的旧能力，并让更新后的预测继续服务于可靠的驾驶决策？研究范围是AD，机器人学提供可迁移机制，主机厂和算法公司的公开实践提供部署约束与问题来源。

工作题目：*Continual Learning for World Models in Autonomous Driving: Computational Methods, Transfer from Robotics, and Deployment Validation*。

| 写作入口 | 内容 |
|---|---|
| [全文蓝图](ACME/WRITING_BLUEPRINT.md) | 中心论点、能力维度、机器人迁移、产学问题、研究议程与9章安排 |
| [计算方法分析](ACME/README.md) | 统一形式化、7组接口案例、22条资源证据、验证与不确定性 |
| [文献索引](docs/LITERATURE_INDEX.md) / [CSV](catalog/literature.csv) | 191条登记、170 份提取文本、189份本地PDF；N08使用HTML，C90排除核心论证 |
| [证据综合](research/reading_20261024/SYNTHESIS.md) / [文献方法](research/reading_20261024/METHODS.md) | 46项定向核读、机制条件、评价接口和论断链；另补ACME基础文献N21 |
| [产业入口](industry/README.md) / [论断CSV](catalog/claims.csv) | 114条可追溯论断；按计算职责和证据范围比较企业 |
| [语料使用](docs/CORPUS_GUIDE.md) / [数据可用性](docs/DATA_AVAILABILITY.md) | 来源、版本、核读范围、权利与存储边界 |
| [整理记录](docs/CLEANUP_20261024.md) / [历史索引](archive/EXPERIMENT_HISTORY.md) | 实验/HIL移出当前树；历史状态、完整快照和恢复路径保留 |

原146行账本保持原样；当前编码去重并集185项不表示本轮全部重新通读。`EAAI/industry`和`EAAI/literature`保留原路径以维持来源定位，当前期刊方向以ACME为准。

## 资料校验

```bash
python scripts/build_catalog.py --check
python scripts/verify_repository.py
python scripts/verify_enrichment.py
python scripts/build_acme_analysis.py --check
python scripts/verify_acme_analysis.py
python scripts/verify_cleanup.py
```

检查仅涉及综述资料、索引、公式/资源口径与归档引用；不训练模型、不连接设备。历史实验不再是当前CI的依赖。

2026-10-24。仓库保持私有，第三方材料各自的许可不变。当前为写作材料与蓝图，尚非完成的投稿稿件。
