# 产业补充与工程比较：2026-10-24

本轮围绕已有产业库的缺口，补充 Waabi、Pony.ai、NVIDIA、Aurora、Li Auto、Helm.ai 六个重点案例，并对地平线、WeRide、DeepRoute 做范围核对。新增22条来源记录和21条可追溯论断。数量包括同一公司的产品页、技术文章与论文，不能解释为22项独立验证。旧库93条论断的核查日期仍为原日期；合并入口见 [114条论断](../../../catalog/claims.csv)。

## 正文可用的比较表

| 公司/体系 | 可核查的部署或研发角色 | 更新对象与触发线索 | 保持/决策证据到哪一层 | 适合的正文用途 |
|---|---|---|---|---|
| Waabi World | 重建场景、传感器仿真、场景生成、Driver训练；官方关联UniSim | 公开描述根据策略弱点生成训练情境；具体持续参数更新协议未披露 | UniSim有传感器闭环示例；N13提供成对真实/模拟的开环下游差异分析；无长期旧域矩阵 | 说明仿真有效性必须检查到下游接口 |
| PonyWorld2.0 | 云端训练与车端模型的迭代体系 | 意图—动作—交互不一致诊断，定向实采、云端校准、再训练 | 公开工作流较明确，逐版本保持/预算/回滚结果仍未披露 | 把漂移诊断连接到更新对象和数据选择 |
| NVIDIA | NuRec重建、OmniDreams生成、AlpaSim闭环、AlpaGym策略后训练 | 有明确策略权重更新、导出与评测接口；WM多阶段训练另记 | OmniDreams有受限闭环比较；AlpaGym有可检查工程配方；未证明多阶段WM历史保持 | 组件职责、评测参照和资源代价 |
| Aurora | 可解释预测、失败定位、场景变体、回归测试 | 内部预测帮助区分感知/预测/行为故障，再补训练和测试数据 | 公司披露回归工作流；不提供统一WM持续学习论文级协议 | 更新后验证和版本放行的工程动机 |
| Li Auto | MindVLA产品名称关联；U1研究为流式VLA策略 | U1运行时FIFO记忆；模型离线训练 | 日志轨迹/RFS评价；无跨域参数持续更新证据；U1量产同一性未建立 | 防止把缓存、策略和世界模型混为一谈 |
| Helm.ai | WorldGen-1多传感器生成及模态外推 | 产品页没有足够更新机制细节 | 产品能力披露；无可复核保持或闭环有效性协议 | 代表数据生成用途，避免过度扩写算法 |

这一比较是公开证据深度与适用范围的比较，不是企业能力或安全排名。未公开不等于未实施。

## Waabi：补上“仿真接近真实”的检验对象

[Waabi World技术说明](https://waabi.ai/insights/how-waabi-world-works)描述四个研发环节，[UniSim关联说明](https://waabi.ai/insights/introducing-unisim-one-of-the-core-groundbreaking-technologies-powering-waabi-world)提供论文到产品组件的直接连接。应把这一产品关联与论文实证分开：X09的场景拟合、渲染与闭环示例并未公开Waabi World全部生产实现。

[N13](../../../research/reading_20261024/notes/N13.md)最适合充实评价章节：传感器层差异、聚合检测分数和逐例预测/规划偏差不是同一个对象。其20段US101片段和特定LiDAR设置是分析范围，真实输入下的模型输出也不是绝对物理真值。论文中依赖成对真实观测的oracle点云修改只用于定位误差，不能包装成可部署生成算法。

[DIO](../../../research/reading_20261024/notes/N14.md)和[TriO](../../../research/reading_20261024/notes/N15.md)补足占据/流预测组件，但不放入“已证实持续保持”的格子。DIO的实例分解依赖框标注；TriO的AV2/STU实验没有RADAR，三模态证据主要依赖另一数据设置。正文需要列出这些条件，才能解释为何不宜将“无监督”“开放集”或预训练后微调直接等同于可持续更新。

## Pony.ai：更新需求如何被定位

[官方技术文章](https://blog.pony.ai/the-evolution-of-pony-ais-world-model/)的价值在于描述具体诊断路径：区分意图错误、执行错误和模拟交互错误；第三类错误推动定向真实数据采集，再校准云端场景生成模型。这为本综述的“更新对象选择”提供产业动机。

可据此提出的综述判断是：数据采集分布随当前策略行为而改变，更新流程需要区分策略问题与模型问题。不能据此声称该体系已实现某种特定replay算法、已量化长期无遗忘，或“人类数据已经没有价值”。后一句属于公司的论述，公开文章没有给出可推广的一般因果对照。需要的缺失证据包括旧场景返回测试、更新前后相同测试套件、失败更新处置及资源预算。

## NVIDIA：把栈拆到能够检查的接口

当前官方栈应分成四类：NuRec从记录构建场景；OmniDreams按世界状态/动作生成观测；AlpaSim连接物理、交通、传感器与策略；[AlpaGym](https://developer.nvidia.com/blog/how-to-post-train-autonomous-vehicle-models-in-closed-loop-with-nvidia-alpamayo/)把仿真经历变成策略训练数据并导出检查点。后训练对象主要是策略，不能据此自动证明仿真器WM进行持续参数学习。

[OmniDreamsv3精读](../../../research/reading_20261024/notes/N16.md)记录了一个有价值但有边界的比较：同一AlpaSim栈中的501个可兼容场景、20秒闭环、NuRec/生成器后端互换。事故只在距日志轨迹4米内统计，三个策略配置来自同一个Alpamayo家族的相机子集；因此它提供的是有限参照下的策略排序证据，而非真实道路安全等价。大偏离轨迹的FVD也只评价视觉分布。

资源表必须把模型、视角数、分辨率、GPU数量、生成块长和策略重规划间隔并列。报告中单相机68FPS使用1块GB300，四相机最高105FPS使用16块GB300，策略重规划为533ms；这些不能压缩成“实时WM已解决”。AlpaGym教程给出的训练输出和检查点转换步骤可用于讨论可追溯发布，但示例能运行不等于已公开多阶段保持实验。本轮没有安装或运行该栈。

官网“Cosmos-Dreams”条目的链接与OmniDreams报告相关联，不能把它们与旧“Cosmos-Drive-Dreams”的所有版本功能合并引用。每个论断绑定访问日期和论文版本。

## Aurora：保留可检查的中间预测和回归案例

[AI Transparency](https://aurora.tech/newsroom/ai-transparency-the-why-and-how)用绿灯不前进示例说明如何区分信号识别、其他车辆预测与行为决策错误；[Virtual Testing](https://aurora.tech/newsroom/virtual-testing-the-invisible-accelerator)说明道路事件向虚拟场景的转化。它们适合支撑“为何版本更新还需要失败归因与回归”的工程论证。

这些是公司披露的工作方式，不是本文独立验证。中间预测的透明性不意味着每个网络内部状态都可解释，反事实事故模拟也不能直接变成已测道路事故降低量。该案例不必被强行归为生成式世界模型。

## Li Auto与Helm.ai：明确论文、产品和推理记忆的边界

[Li Auto官方财报](https://ir.lixiang.com/news-releases/news-release-details/li-auto-inc-announces-unaudited-first-quarter-2026-financial)的L9产品段落能建立MindVLA名称与车型关联。它没有证明研究稿[MindVLA-U1](../../../research/reading_20261024/notes/N17.md)就是同一生产模型。U1的有界FIFO记忆在推理期间更新上下文，论文中的世界模型专家仍是扩展方向；不要写成车端世界模型持续学习。RFS高于某个记录驾驶者参照值也不能推出道路安全超人。

[Helm.ai产品页](https://helm.ai/products/worldgen-1)可支撑多传感器数据生成、模态外推与未来行为预测的用途分类。缺少完整协议时，将其留在产品披露层，比根据演示补想训练机制更准确。无需用更多新闻篇数填补缺失的技术证据。

## 次级案例及覆盖取舍

| 对象 | 本轮取得的内容 | 处理 |
|---|---|---|
| [地平线HSD](https://www.horizon.auto/solutions/horizon-superdrive) | 辅助驾驶、端到端、RL与WM的官方产品表述 | 纳入供应商背景；不推定无人驾驶或无遗忘 |
| [WeRide One](https://wr-www.weride.ai/technology) | 通用平台、数据反馈、World Simulator | 纳入平台复用/压力测试背景；未公开参数级持续学习协议 |
| [DeepRoute](https://www.deeproute.ai/technology) | 可访问技术页只有简要路线对照 | 标为本轮证据不足，不参与技术有效性比较 |

原产业库已有的XPENG、NIO、Momenta、Wayve、Waymo等继续作为既有材料使用，不将其旧核查日期统一改为今天。新增案例优先解决仿真参照、更新诊断、策略/WM区分及回归流程四类缺口。

## 写作可直接采用的综合判断

公开产业实践已能说明数据、预测、仿真、策略训练与回归测试之间存在具体工程接口；它们不能单独回答持续更新后的旧能力是否保持。学术研究提供较细的顺序预测任务证据，产业披露提供部署位置和发布流程线索。两类材料应通过相同的更新对象、持久状态、历史返回测试、决策接口和资源字段连接，避免把任一类证据外推为完整系统保证。

逐条来源、定位及措辞限制见 [claims.json](claims.json) 和 [sources.json](sources.json)。
