> **初审快照**：以下保留当时发现与候选状态；后续逐项处理已完成，当前结论见[处理报告](RESOLUTION_20261024.md)。

# 产业调研补充审查：纯综述路线

核查日期：2026-10-24。目标是补足会影响“部署位置—更新对象—保持目标—验证接口”分析的产业证据，不以公司数量或新闻数量为完成标准。本轮核对现有42条归档资料、66条含重叠的核查/学术来源记录及171条学术登记，定向检索公司官方技术材料与作者论文。

## 结论

**优先补三块：Waabi、小马智行PonyWorld、NVIDIA的闭环仿真与后训练链。** 随后补Aurora的回归验证实践、理想的新技术论文与发布对应、Helm.ai的多传感器生成路线。已有Wayve GAIA-1–4、Waymo World Model/Waymax，以及小鹏、华为、Momenta等材料已能形成主文案例，不需要等待行业全覆盖才开始写。

“缺少”是指当前产业登记中没有相应独立来源/案例记录。Waabi相关的UniSim已经在学术库X09，属于产业映射未接通，不应重复新增同一论文。新建议与原始来源的读取范围见[机器清单](../catalog/industry_gap_audit_20261024.json)。

## 第一优先级

### 1. Waabi：把神经仿真、交互训练和仿真有效性连起来

建议补成完整产业案例。Waabi官方将Waabi World分为数据驱动数字孪生、传感器仿真、压力场景生成和闭环训练；这是公司披露的工作流，不能把其宣传中的逼真度或规模形容词直接当成独立验证结果。[官方技术说明](https://waabi.ai/insights/how-waabi-world-works)

材料组合：

- **复用已有X09 UniSim**，通过[Waabi研究目录](https://waabi.ai/research)建立公司与公开方法的关联；不把论文实现视为完整生产Waabi World源码。
- **新增 Towards Zero Domain Gap: A Comprehensive Study of Realistic LiDAR Simulation for Autonomy Testing，ICCV 2023**。配对真实/仿真场景用于检查传感器差异如何影响感知、预测和规划，可直接充实综述的“模拟器有效性”论证。[CVF原始记录](https://openaccess.thecvf.com/content/ICCV2023/html/Manivasagam_Towards_Zero_Domain_Gap_A_Comprehensive_Study_of_Realistic_LiDAR_ICCV_2023_paper.html)
- 根据正文篇幅选读[DIO](https://waabi.ai/research/dio)与[TriO](https://waabi.ai/research/trio-tri-modal-unsupervised-occupancy-world-model-for-anything-perception)：它们补足占据/流预测的多传感器技术底座。本轮读取作者方法页面；静态预测或零样本泛化不等于持续学习。

与本survey的连接是：模拟器版本、场景生成器和驾驶策略都可能更新，因此需要分别检查历史场景、传感器真实性与下游行为。**这是综述的综合分析，不是声称Waabi已公开完整抗遗忘协议。**

### 2. 小马智行：PonyWorld 2.0的定向改进流程

2026-04-10官方公告明确描述自诊断、针对薄弱场景的数据采集和困难案例训练；还说明采集任务由模型引导、人类团队收集真实样本并反馈云端。[发布公告](https://ir.pony.ai/zh-hant/news-releases/news-release-details/ponyai-launches-ponyworld-20-self-improving-physical-ai-engine)

建议配合[官方技术长文](https://blog.pony.ai/the-evolution-of-pony-ais-world-model/)编码：世界模型与驾驶策略各自的角色、交互数据来源、触发更新的诊断信号、真实数据采集与云端训练、版本验证。特别注意，文章中“人类数据不再有用”等强观点是公司立场，不能直接转写为综述共识。

这补足国内L4运营者的训练与迭代案例。公开公告中的“self-improving”不等于已经证明长期知识保持；本轮未建立回放预算、连续版本遗忘矩阵或独立复现证据。

### 3. NVIDIA：从合成数据扩展到重建—生成—闭环—后训练

当前资料以Cosmos-Drive-Dreams为主。建议新增以下相互独立的组件记录：

| 组件 | 角色 | 需要回答的问题 |
|---|---|---|
| NuRec | 从真实传感器数据重建、渲染交互场景 | 日志锚定、视点变化与场景编辑的有效范围 |
| AlpaSim | 闭环仿真编排，连接渲染、交通参与者与策略 | 策略动作怎样改变后续观测；如何冻结评价条件 |
| OmniDreams | 动作条件的实时自回归传感器生成 | 超出重建日志的变化怎样生成，长期闭环误差怎样评价 |
| AlpaGym / Alpamayo | 策略后训练基础设施 / 驾驶策略模型 | 实际更新的是策略、生成器还是二者；不要把VLA策略本身自动称为WM |

来源：[NVIDIA仿真技术入口](https://developer.nvidia.com/drive/simulation/)、[NuRec官方说明](https://developer.nvidia.com/omniverse/nurec)、[DRIVE开发入口](https://developer.nvidia.com/DRIVE)、[OmniDreams技术报告](https://arxiv.org/abs/2606.03159)。本轮确认OmniDreams当前arXiv v3为2026-09-23修订；报告明确描述与Alpamayo策略及AlpaSim的闭环连接。AlpaGym本轮核查到官方总览/下载说明，专门技术博客两次读取超时，未核对其完整训练配置。

命名注意：本轮官方仿真入口的“Cosmos-Dreams”链接指向题为“OmniDreams”的研究页面；应按技术报告题名和版本引用，不能自行推定所有同名/近名产品版本完全相同。库内**Cosmos-Drive-Dreams**的旧实验结论仍限定于原论文，不能用它概括后续整个NVIDIA体系。

这些材料增加闭环与后训练证据，但不自动证明世界模型的多阶段更新抗遗忘或实际道路安全收益。NuRec是重建组件、AlpaSim是框架、Alpamayo是策略，这些角色应在正文表中分列。

## 第二优先级

| 主体 | 补充内容 | 为什么有用 | 结论边界 |
|---|---|---|---|
| **Aurora** | Verifiable AI、Virtual Testing Suite、回归与失效定位 | 给“更新后怎样确认改进且没有回退”提供工程流程案例。官方技术文明确讨论识别错误内部预测、收集训练/测试数据和验证修复。[技术文](https://aurora.tech/newsroom/ai-transparency-the-why-and-how) · [虚拟测试](https://aurora.tech/newsroom/virtual-testing-the-invisible-accelerator) | 这是工程验证/治理参照，不据此把全部系统分类为生成式WM或持续学习算法。公司碰撞反事实声明不是独立因果安全证明。 |
| **理想** | MindVLA-U1论文；2026年MindVLA车型发布对应 | 现有资料集中于年报、VLA手册与OTA。论文可补流式记忆、语言—动作接口和后训练机制；官方季报补部署声明。[论文](https://arxiv.org/abs/2605.12624) · [官方季报](https://ir.lixiang.com/news-releases/news-release-details/li-auto-inc-announces-unaudited-first-quarter-2026-financial) | 作者包含Li Auto，论文标为work in progress。研究U1与量产MindVLA不自动是同一模型版本；流式记忆不是参数持续学习，VLA也不自动满足动作条件世界模型定义。 |
| **Helm.ai** | WorldGen-1多模态生成与传感器外推 | 给商业工具供应商增加代表性，补视频、LiDAR、分割和轨迹等多模态输出角色。[官方产品页](https://helm.ai/products/worldgen-1) | 当前读取到的是公司产品能力披露；需单列公开方法细节、评价协议、权重/代码与持续学习证据是否建立。 |

理想的MindSim细节本轮尚未找到足够的一手方法材料，暂不依据转载补写其网络结构。MindVLA-U1本轮核对作者/版本及架构章节，并未完成全部实验编码。

## 可选补充，不作为开写门槛

- **地平线HSD**：官方产品页明确提及强化学习与世界模型，可作为量产供应链的工作流声明；公开网络与保持协议仍需独立核对。[官方产品页](https://www.horizon.auto/solutions/horizon-superdrive)
- **WeRide**：官方WeRide One材料可讨论跨车型/传感器配置迁移与统一平台；不能由“复用同一算法”直接推导具体持续学习机制。[官方技术页](https://wr-www.weride.ai/technology)
- **DeepRoute.ai**：VLA与数据闭环可作为“产业迭代术语”的边界案例；本轮未建立其预测世界模型内部机制。[官方技术页](https://www.deeproute.ai/technology)
- **Zoox**：可补工程验证流程，但本轮检索未找到比以上P0材料更直接、足以改变本survey主线的WM更新证据；这不是断言其内部没有相关技术。

地平线开发者社区的相关文章中有注明转载自第三方公众号的内容。域名属于企业并不意味着正文就是该企业的一手技术披露；本轮没有将这些转载用于确认别家公司的算法或量产机制。

## 如何写进纯综述

建议以三个工程问题组织案例，而非一企一章：

1. **世界模型用于什么环节？** 区分车端预测/动作、云端场景生成、传感器仿真、策略后训练。
2. **什么驱动更新，什么被更新？** 区分新数据采集、参数训练、策略优化、场景记忆与发布版本。
3. **怎样证明更新后仍可用？** 检查新域收益、历史保持、独立仿真校准、决策效用、资源与回归流程。

每条产业记录至少保存：主体/系统版本、部署位置、输入输出、更新对象、顺序更新证据、历史保持证据、决策/闭环证据、验证/回归流程、来源类型、核查日期及限制。企业新闻证明发布事实；论文证明其报告设置内的方法与结果；二者来自同一团队时不作为独立重复验证。

这轮最低补充范围为：**Waabi与PonyWorld各一个完整案例，NVIDIA现有案例扩展为分组件链条；Aurora、理想和Helm.ai各补一个有边界的小节或表格条目。** 对缺失的持续学习字段保留“本次检索范围内未建立”，无需自行运行实验来填满。

本轮新增的是调研缺口审查，尚未将新来源纳入原42条材料或93条论断，不升级原有全文审读状态，也不修改历史实验。
