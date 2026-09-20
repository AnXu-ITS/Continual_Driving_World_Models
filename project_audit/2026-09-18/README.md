# 2026-09-18 项目审查

- [PROJECT_REVIEW.md](PROJECT_REVIEW.md)：主要报告，含修改优先级和验收条件。
- [VALIDATION.md](VALIDATION.md)：实际执行的检查及审查边界。
- [study_manifest.csv](study_manifest.csv)：134 单元的来源与类别映射；PDF header 标识只证明格式头，不证明全文正确。
- [evidence_structure_checks.csv](evidence_structure_checks.csv)：笔记与源文覆盖、模板字段检查。
- [inventory_summary.json](inventory_summary.json)：可复核的统计和结果文件哈希。
- `audit_inventory.py`：只读扫描现有研究资料，写入本审查目录；不会运行实验。
- `support/`：工作簿只读抽取与扫描终端输出，不作为新的选文事实来源。

没有修改科学代码、配置、原始结果或原始工作簿。导航及状态注记的修改位于项目/实验/稿件 README 和 evidence/_INDEX.md；项目中其他已有未提交修改不属于本轮改动。
