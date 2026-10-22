# 产业世界模型与持续学习：写作语料库

完成日期：2026-10-16。基于现有 42 条产业资料记录，结合论文全文、代码文档、官方新闻/年报/手册及持续学习文献，形成 **93 条结构化论断**。覆盖小鹏、蔚来、Momenta、华为、Waymo、Wayve、小米、理想、Tesla、NVIDIA，以及 OpenDriveLab 研究平台。它们包括整车企业、供应商、自动驾驶开发者/运营者和研究机构，不统称车企。

**建议先打开 [可搜索语料库](index.html)，再读 [survey 分析主稿](SURVEY_ANALYSIS.md)。** 页面支持按关键词、主体和证据类型筛选；搜索“遗忘”“后训练”“缓存”“OTA”“版本”“闭环”等可定位具体论断。无需网络即可筛选；原始网页链接需要联网。

## 交付内容

| 文件 | 作用 |
|---|---|
| [SURVEY_ANALYSIS.md](SURVEY_ANALYSIS.md) | 中心论点、跨企业角色比较、六组技术矛盾、关键实证、正文组织和贡献边界 |
| [CONTINUAL_LEARNING_BRIDGE.md](CONTINUAL_LEARNING_BRIDGE.md) | 八篇重点学术文献及 EWC/DER 基础机制，映射到产业难题，列适用条件和失败方式 |
| [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) | 更新事件、顺序场景、保持矩阵、模型到行为接口、成本及发布评价建议；未执行 |
| [WRITING_PARAGRAPHS.md](WRITING_PARAGRAPHS.md) | 按论证功能组织的11组英文段落及中文说明；公司分册另有专属英文语料 |
| [算法分册](companies/technical_models.md) | 小鹏 X-Foresight/X-World/X-Cache、小米 JWM、WorldEngine 的机制、实验与局限 |
| [仿真与车队分册](companies/simulation_fleet.md) | MILE/GAIA 1–4、Waymo WM/Waymax、Cosmos 的输入输出、评价范围和迭代问题 |
| [量产证据分册](companies/production_evidence.md) | NIO、Momenta、Huawei、Li Auto、Tesla 的版本时间线、产品/研发用途及保持问题 |
| [claims.jsonl](claims.jsonl) | 93条论断，可供检索、写作辅助或后续编码；每行一条JSON |
| [source_registry.json](source_registry.json) | 原42条归档索引及本轮66条核查/学术记录；含重叠，不能相加当独立文献数 |
| [corpus_sources.bib](corpus_sources.bib) | 引文入口集合；正式投稿前仍需统一作者、出版状态、版本和题名格式 |
| [validation.json](validation.json) | JSON字段、ID、文件链接和SHA-256检查；不代表实验复现通过 |
| [浏览器检查](qa/browser_check.json) | 93条展示、关键词/主体/证据筛选、展开/重置和390px移动显示检查通过 |

## 最重要的分析结果

1. **WorldEngine 已直接指出多轮后训练的不稳定问题。** 单轮成功和可循环训练设施，不足以证明循环多次后仍稳定；常见场景与长尾收益要共同报告。
2. **仿真收益有作用范围。** Waymax 提供策略利用对手模型的例子；Cosmos 的 policy 主指标是离线轨迹 minADE；两者都要求把训练收益与闭环驾驶收益分开。
3. **“memory/online”必须辨认对象。** X-Cache 更新运行缓存、小米更新场景记忆、理想升级迁移用户路线，均不能不加区分地称为网络持续学习。
4. **新闻应连到版本和状态。** 华为 D18 当前是 ADS5/WEWA2.0；NIO D09 与 Tesla D34 的原文已在本轮恢复核查。原10-14抓取失败记录仍然成立，不能倒写为当时已获取。
5. **最有力的综述主线是“更新后怎样验证”。** 用更新对象、部署位置、保持对象和验证接口，将工业流程与持续学习机制连接起来。

## 编码及证据规则

`T001–T029` 为技术模型论断，`F01–F30` 为仿真/车队论断，`P01–P24` 为产品/发布论断，`A01–A10` 为本语料的学术桥接论断。**A01 等 corpus claim ID 与原学术库 A01 无关**；机器字段 `source_ids` 用 `materials:`、`literature:`、`method:` 或本轮增补命名区分来源。显示论断编号时最好带“corpus”前缀，避免误接旧文献ID。

每条含：主体、议题、中文论断、证据类型、来源ID与URL、本地页码/行号或在线章节、持续学习判断、限制、建议写作位置。企业声明、作者实验、本文推断、本文建议分开。`research_author_report` 不是第三方复现；`unknown/not established` 不是技术不存在。

这是定向深读与补充检索，非穷尽式系统综述或行业普查；不进行企业性能排名。数值只在原论文相同设置内比较。部分现有正文/附录指标与项目文档存在差异，分册已保留。各来源本轮读取范围见 registry，不能把66条核查记录写成66篇新全文纳入论文。

## 使用方法

先根据主稿选择论点，再找1–3条能够支持该论点的 claims，进入分册核对方法和条件，最后回到原论文/公告引用。英文段落是原创草稿，引用应落到原始来源，而非把本语料当外部学术文献。推荐把关键角色比较、保持定义和局限放正文，不只放补充材料。

不要把事实与建议合并成“厂商已采用 replay/LoRA/回滚”。只有材料明确披露时才能如此归属，例如 WorldEngine 仓库的参数高效更新配置；其完整性、版本和执行范围仍见分册限制。

## 本轮完成与未执行范围

完成：资料关键方法/实验/局限编码，当前一手网页核查，学术机制桥接，原创中英文段落，结构化语料和离线搜索页。未进行企业模型训练/复现、API实验、HIL、道路测试、论文正文替换或远程发布。

原始 `materials/`、历史实验与冻结记录保留。新增核查状态记在本目录，没有把当前网页内容伪装成10-14归档。已有研究的实验状态仍以 [PROJECT_STATUS.md](../../PROJECT_STATUS.md) 及审计报告为准。

重建方法（在本项目环境下）：先运行 `python EAAI/industry/writing_corpus/prepare_academic.py` 生成学术条目，再运行 `python EAAI/industry/writing_corpus/build_corpus.py` 汇总公司分册JSON、生成离线页和完整性报告。脚本不会下载资料或运行训练；本地PDF哈希由现有文件计算。
