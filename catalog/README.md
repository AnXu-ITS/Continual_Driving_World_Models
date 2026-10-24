# 机器可读目录

| 文件 | 用途 |
|---|---|
|[summary.json](summary.json)|当前计数；登记、原账本、本轮核读、PDF、提取和产业来源分别统计|
|[literature.csv](literature.csv)|191条当前登记，含版本/核读范围；不是191次新审读|
|[literature_updates_20261024.json](literature_updates_20261024.json)|新增19条与原表元数据/状态覆盖；不改原表|
|[claims.csv](claims.csv)|114条产业及学术桥接论断；新旧来源日期分别保留|
|[research_status.json](research_status.json)|纯综述范围和历史E1–E5/HIL状态|
|[assets.json](assets.json)|原始/当前资产哈希；修改过的导航指向旧字节快照|
|[legacy_path_map.json](legacy_path_map.json)|最早431个GitHub文件的归档映射|
|[navigation.json](navigation.json)|当前导航的严格链接检查范围|

[46项编码矩阵](../research/reading_20261024/evidence_matrix.csv)、[核心论断链](../research/reading_20261024/claim_evidence.json)、[版本记录](../research/reading_20261024/version_relationships.json)和BibTeX补充当前目录。

运行`python scripts/build_catalog.py`生成索引/矩阵/引文导出，再运行完整性检查。历史日期不因重新构建而改变。

ACME增量见[acme_extension_20261024.json](acme_extension_20261024.json)，含N21；[分析入口](../ACME/README.md)保存7组接口、22条资源与12条分析判断。
