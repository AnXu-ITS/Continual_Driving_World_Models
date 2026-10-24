# 自动驾驶世界模型：持续学习、产业应用与更新后验证

[English](README.en.md) · [研究状态](EAAI/PROJECT_STATUS.md) · [语料使用指南](docs/CORPUS_GUIDE.md) · [数据与复现范围](docs/DATA_AVAILABILITY.md)

**目标期刊：Engineering Applications of Artificial Intelligence（EAAI）。** 当前定位为工程导向的批判性综述，结合有边界的受控实证诊断。工作题目：*Continual Learning for World Models in Autonomous Driving: Deployment, Adaptation, and Post-update Verification*。

研究主问题：**驾驶世界模型持续更新后，如何验证旧能力保持、当前决策效用与部署资源约束？** 以“更新对象—部署位置—保持对象—验证接口”串联学术机制、产业实践和本项目实验。研究方向见 [POSITIONING](EAAI/POSITIONING.md)，章节与证据对应见 [研究地图](docs/RESEARCH_MAP.md)。

## 从这里开始

| 研究任务 | 入口 | 当前内容 |
|---|---|---|
| 查论文与提取文本 | [文献目录](docs/LITERATURE_INDEX.md) / [CSV](catalog/literature.csv) | 171 条登记、146 条编码账本记录、151 份提取文本；170 份 PDF 保存在本地，C90 正文缺失 |
| 查逐篇证据与纳入边界 | [学术证据库](research/evidence/README.md) | 原始评审状态、方法与评价编码；登记数不等于全文纳入数 |
| 查企业算法与部署用途 | [产业分析](EAAI/industry/writing_corpus/SURVEY_ANALYSIS.md) / [产业入口](EAAI/industry/README.md) | 整车企业、供应商、自动驾驶开发者及研究平台，按部署环节组织 |
| 找可用于写作的论断 | [93 条论断 CSV](catalog/claims.csv) / [JSONL](EAAI/industry/writing_corpus/claims.jsonl) / [离线检索页](EAAI/industry/writing_corpus/index.html) | 42 条归档来源、66 条含重叠的核查记录；来源、定位、限制及建议写作位置逐项保留 |
| 看已经完成的数据与审计 | [实验入口](research/Experiment/README.md) | E1/E2 统计表；E3/E4 交付与审计；E5 v1 数据和 v2 停止记录 |
| 看实时更新验收进度 | [HIL v1](hil_v1/README.md) | 主机模拟和单目标开发记录；双独立目标预实验未完成 |
| 复查旧版本 | [历史归档](archive/README.md) / [旧路径映射](catalog/legacy_path_map.json) | 旧 GitHub 提案、语料、实验和过程文件按原字节归档 |

## 实验状态必须连同限制阅读

| 分支 | 当前判断 | 可支持的范围 |
|---|---|---|
| E1 / E2 | 历史验收完成，三组各 5 个种子；跨组共享种子 | 局部受控预测与决策诊断；E2 的 4 MB 设置在 M1 未触发容量限制 |
| E3 AV2 | 已有离线统计与历史复算；来源/许可、交付版本链仍有缺口 | 离线跨城预测，不能外推为闭环驾驶或道路安全收益 |
| E4 v1 | **NOT_ACCEPTED** | 缺 age0、检查点提前保存；旧数据仅作有协议偏离的诊断 |
| E4 v2 | DESIGN / NOT EXECUTED | 独立重做方案，尚无新正式结果 |
| E5 v1 | 23 个部署随机种子包的受限诊断 | 共用一个基础模型；读出、规划耦合与事前溯源存在限制 |
| E5 v2 | **NO_GO_FORMAL** | Gate B 失败并停止；没有正式矩阵 |
| HIL v1 | **PREFORMAL_INCOMPLETE** | 有主机模拟与单目标硬件开发证据；没有双独立目标正式验证 |

[完整状态及原始依据](EAAI/PROJECT_STATUS.md) · [机器可读状态](catalog/research_status.json)。论文正文、正式实验结果与企业披露分别记录。OTA、缓存更新、策略更新、预测模型持续学习不能混用；预测改善不能自动推导驾驶安全收益。

## 本地使用与维护

克隆后可直接阅读 Markdown、CSV 和 JSON。下载仓库后在浏览器打开产业语料 `index.html` 即可离线搜索；GitHub 文件页面本身不会执行 HTML。

```bash
python scripts/build_catalog.py --check
python scripts/verify_repository.py
python -m pip install -r requirements-validation.txt
python scripts/recompute_e12_summary.py
python tools/test_e4_acceptance_contract.py
python -m pytest hil_v1/tests/test_guard.py -q
```

上述命令检查索引、文件完整性、E1/E2 聚合统计和验收逻辑，不启动训练或连接设备。完整重训需要另行准备数据、权重、环境及相应分支的运行条件。更新流程见 [CONTRIBUTING](CONTRIBUTING.md)。

仓库整理日期：2026-10-22。产业论断的来源核查日期保留为 2026-10-16；本次重构没有重新核查全部外部网页。旧仓库名 `TIV_Continual_Driving_World_Models_Survey` 保存在溯源记录中，当前研究名称不绑定期刊。仓库保持私有；原论文、网页、模型和数据的权利与许可不因入库而改变。
