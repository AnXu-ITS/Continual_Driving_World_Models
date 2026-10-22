# 更新本研究仓库

1. 新文献先进入原始登记层，保留来源、版本与评审状态；提取文本不自动升级为全文审读。新ID不可复用。
2. 新产业论断沿用 `source_ids / source_urls / local_locators / evidence_type / cl_status / limitation / survey_use` 字段；来源事实、作者报告、本文推断和建议分开。
3. 更新或新增科学结果时建立独立版本与数据来源链，保留失败和中断记录。不要覆盖历史数值、冻结配置或把事后映射标为事前冻结。
4. 维护 [research_status.json](catalog/research_status.json) 与 [当前状态页](EAAI/PROJECT_STATUS.md)；状态变更必须指向证据。旧日期不能自动改成整理日期。
5. 对新/变动资产更新 [assets.json](catalog/assets.json)，说明是否进Git以及排除原因。原始字节改变必须有可解释的新版本，不能只刷新哈希掩盖差异。
6. 运行 `python scripts/build_catalog.py` 更新派生索引，再运行首页列出的检查。CI不启动训练或硬件任务。
7. 提交前检查 `git diff --stat` 和明确的变动路径；第三方PDF/模型/数据的可用性或许可没有变化时，继续保留本地清单状态。

核心入口使用相对路径，完整历史内容保留原路径作为溯源。请先阅读当前入口再使用旧脚本；旧章程、PASS标签和自动执行开关均有版本范围，不是新的实验授权。
