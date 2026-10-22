# 机器可读目录

| 文件 | 用途 |
|---|---|
| [summary.json](summary.json) | 当前计数，分别报告登记、编码、提取与来源核查记录 |
| [literature.csv](literature.csv) | 171条文献的便携索引；原ID、评审状态、笔记/提取路径、PDF哈希 |
| [claims.csv](claims.csv) | 93条产业与学术桥接论断；命名空间避免与论文ID混淆 |
| [research_status.json](research_status.json) | E1–E5与HIL状态、限制及证据路径 |
| [assets.json](assets.json) | 导入/本地保留资产及SHA-256，ZIP成员的来源映射 |
| [legacy_path_map.json](legacy_path_map.json) | 重构前431个GitHub文件的归档路径与哈希 |
| [import_summary.json](import_summary.json) | 原始导入快照的数量与字节数，不包含后续新写导航 |
| [navigation.json](navigation.json) | 当前导航的严格链接检查范围；历史资料按原样保留 |

`literature.csv`、`claims.csv`、`summary.json` 和文献索引页面由 `python scripts/build_catalog.py` 生成；其他清单与状态需以证据为依据维护。来源日期和仓库整理日期分别保存。
