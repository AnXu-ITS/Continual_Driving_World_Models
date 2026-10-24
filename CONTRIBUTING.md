# 更新本研究仓库

1. 原始171条登记、146行账本、旧笔记与源语料保持可追溯。新文献和修订先进入独立增量层，记录URL、实际版本、日期、核读范围和纳排理由；用构建器合并当前索引。新ID不可复用。
2. 产业论断保留`source_ids / source_urls / local_locators / evidence_type / cl_status / limitation / survey_use`；区分公司披露、作者实验、综述推论。新来源日期不覆盖旧核查日期。
3. 当前文章为纯综述。历史E1–E5/HIL结果、冻结配置、失败与中断记录不覆盖；修复旧实验不是本篇写作前提。
4. 对当前导航的改写先保存旧字节，记录快照和哈希，再更新`assets.json`。不能只刷新哈希掩盖原始证据变化。
5. 执行`python scripts/build_catalog.py`，然后`python scripts/build_catalog.py --check`、`python scripts/verify_repository.py`和`python scripts/verify_enrichment.py`。本机可用`--local-sources`复核已读PDF哈希。
6. 提交只选本任务路径，检查差异与来源/论断链接。第三方PDF/权重/数据继续按已有权利与可用性保存；当前新PDF不随Git再分发。

[本轮文献方法](research/reading_20261024/METHODS.md)说明真实检索与单一编码范围。旧章程、PASS标签和自动执行开关都具有历史版本范围，不构成新的实验授权。
