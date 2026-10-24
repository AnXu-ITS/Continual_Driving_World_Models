# 三项分析交付与使用说明

用户要求补齐ACME方向的三项分析。本轮已完成可用于正文的分析稿、结构化证据、来源补读与数据检查；没有新增模型训练、仿真或硬件实验。

## 1. 模型与更新接口

[FORMALIZATION.md](FORMALIZATION.md)区分运行时间与发布版本，统一编码、转移、读出、策略、奖励和长期状态；将训练器权限与接口兼容作为比较前提。给出10组编号关系及各自假设，包含条件性误差递推和有限候选代价界，不把这些基础关系包装成新定理或无条件保证。7组[接口案例](interface_cases.json)把企业材料连接到具体计算问题。

## 2. 资源条件

[COMPUTATIONAL_RESOURCES.md](COMPUTATIONAL_RESOURCES.md)提供分阶段资源核算和部署时钟分析。[22条资源台账](RESOURCE_TABLE.md)记录设备、精度、工作负载、计时范围、排除项与缺失字段；可用[CSV](resource_evidence.csv)筛选。

[派生核对](DERIVED_RESOURCE_CHECKS.md)包含8组OmniDreams设备扩展配置与WorldEngine口径审查。OmniDreams的105FPS为每相机吞吐；KV更新排除在报告Total之外；MV的8GPU行另有时间与FPS的算术不一致，已单列。WorldEngine并行总时间、累计GPU小时和总吞吐的解释未统一，本文将该聚合结果限定使用，未猜测真实调度。

## 3. 验证与不确定性

[VALIDATION_UNCERTAINTY.md](VALIDATION_UNCERTAINTY.md)将实现验证、参数/概率校准、现实适用性确认和应用外推分开；按误差来源、关注量与参考独立性分析企业和学术案例。补入[N21精读](notes/N21.md)，采用出版方版本，在线2020年、卷期2021年。

## 来源与计数

主库从190增至191项，本地PDF从188增至189份；N21是唯一新增论文。本轮对已有产业论文和N16做资源/接口定向补核，其他引用继承此前明确范围，不能计成新的独立研究。[来源索引](SOURCE_INDEX.md)、[来源哈希](sources.json)、[引文](references.bib)及[判断台账](analysis_claims.json)分别保存。

原46项阅读包和19项新增文献统计是上一阶段快照；本轮没有将其追溯改称“全库已重新精读”。当前完整目录见[文献索引](../../docs/LITERATURE_INDEX.md)。

## 检查与复用

运行python scripts/build_acme_analysis.py --check与python scripts/verify_acme_analysis.py；本机加--local-sources检查实际PDF哈希。全库索引与历史资产仍由原有检查器验证。算术分析的输入来自论文表格，程序没有加载模型或产生新的性能实验。

核心公式、主要条件表及关键限制应留正文，完整来源台账与机器可读记录存仓库。当前模块仍需纳入全篇叙事、期刊模板及最终引文校对，不能将本次交付称作已完成稿件。
