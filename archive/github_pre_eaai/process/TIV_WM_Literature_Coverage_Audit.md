# T-IV 自动驾驶持续世界模型 narrative survey：文献覆盖审计与补选建议

**核验日期：2026-09-15**  
**依据提案：** `TIV_Continual_Driving_World_Models_Narrative_Proposal.md`，v2.0。  
**输入库：** `Selected_Papers_Survey.xlsx`（筛选库）；`9d6e6d53-3e43-4038-ab99-d4be18074fcb.xlsx`（总库）。  
**配套工作簿：** `TIV_WM_Literature_Coverage_Audit.xlsx`。  
**任务边界：** 本次核对文献目录与提案的匹配程度，并用公开一手来源补查遗漏。没有论文正文稿，也未将两库所有 PDF 全文读完，因此不评价正文是否完整，不声称完成系统综述或全网穷尽检索。

## 1. 结论

**筛选库尚不完整；核心问题不是篇数不足，而是驾驶主线的证据不均衡。**

现有库已覆盖一部分模型式强化学习、回放和通用持续世界模型。但相对于提案要求的“驾驶变化 → 失配归因 → 更新与保持 → 驾驶决策和模拟器重新验证”，仍缺少三组重要证据：驾驶生成器的遗忘与能力权衡；车辆动力学和交通交互预测组件的持续更新；动作条件、反事实边界与更新后的评价。

优先做的是补足这些驾驶问题的事实锚点，然后有选择地保留跨领域机制；不是继续无差别下载通用 WM，也不是把所有新架构都塞入正文。

本轮整理 **38 条候选/研究组**：**12 条 P0、24 条 P1、2 条 P2**。其中 **36 条建议进入补选与正式全文筛选，2 条为有条件候选**；**5 组在总库已有，33 条在两库均未匹配**。这些是本轮可追溯的建议，不是宣布所有候选已经完成最终科学纳入。

## 2. 原库事实：记录数不是领域覆盖率

以下数字由两份工作簿逐行比较得到。行号均为原文件的 Excel 行，包含表头占用的第1行。

| 项目 | 核对结果 | 解释 |
|---|---:|---|
| 原筛选库 | 98 条 | 全部能关联到总库 |
| 原标 A 类 | 7 条 | 驾驶适应标签仍需细分更新对象 |
| 原标 B 类 | 11 条 | 驾驶设计底座，不自动是持续学习证据 |
| 原标 C 类 | 80 条 | 占原筛选记录的 81.6% |
| 原标 D 类 | 0 条 | 近邻综述与背景评价记录缺位 |
| 已识别同研究重复 | 2 对 | 合并后为 96 个记录单元；不保证不存在其他版本关系 |
| 总库 | 897 行 | 879 行有题名；18 行 `[Orphan File]` 占位 |
| 提案中的论文种子 | 19 篇 | 排除 R01 期刊页面与 R20 讲座 |
| 其中已选 | 5 篇 | 另1篇仅在总库，13篇两库均未匹配 |
| 种子未进入筛选库 | 14 篇 | 是执行偏差提示，不等于全领域仅覆盖5/19 |

提案 §4.3 的“约70%技术讨论用于驾驶证据与驾驶化分析”是写作方向，而非参考文献篇数配额。因此，本审计不建议机械凑成70%驾驶论文。不过，C类占比高、直接驾驶种子缺失、D类为零，合起来表明筛选结果尚未充分落实提案边界。

### 2.1 两组明确重复

- 筛选第 **18、19 行**：同为 **arXiv:2211.15944**。规范研究题名为 *The Effectiveness of World Models for Continual Reinforcement Learning*；旧题名与版本记录应保留关联，但不计两份独立证据。
- 筛选第 **32、33 行**：同为 **arXiv:2303.08690**，即局部遗忘回放研究。文件名/DOI导入差异不能产生独立研究计数。
- 筛选第 **17–20 行**的题名字段实际是文件名，应恢复书目信息。第17行的用户界面自适应研究尤其需要重新说明驾驶迁移价值。

来源核验：`https://arxiv.org/abs/2211.15944`；`https://arxiv.org/abs/2303.08690`。

## 3. 相对于提案，哪些主题还欠缺？

| 叙述主题 | 现有基础 | 缺口/处理 | 补选ID |
| --- | --- | --- | --- |
| 驾驶WM适应与失配归因 | AdaWM（72）；SAGE（74）；DynaDreamer（96，需细分） | 有起点，但在线车辆模型和选择性更新谱系缺失 | ADD-01、02、07、22 |
| 驾驶生成器遗忘与知识保持 | 通用回放：Continual-Dreamer、WMAR、DRAGO、ARROW；直接生成器遗忘锚点缺失 | 缺驾驶生成器微调导致能力权衡的直接证据 | ADD-03 |
| 连续交通交互与运动预测 | 已选目录未匹配本轮关键持续运动预测论文 | 漏检标题未写world model的预测组件 | ADD-04、05、06；38条件候选 |
| 驾驶WM预测与规划技术底座 | Vista、CarDreamer、Raw2Drive等已在；OccWorld与Think2Drive未入 | 占据、潜在策略学习、对象交互、几何多模态代表链条不完整 | ADD-08、09、10、13–18 |
| 分解、模块、时间抽象与迁移 | 有大量通用C类，但提案中的AgentOWL、TMoW等未匹配 | 迁移锚点与驾驶端接入设计脱节 | ADD-07、19–21、25、27–29 |
| 模型—策略共同变化与组件定位 | World-VLA-Loop（91）、更新效用协议（92）、SAGE（74） | 有较好起点，缺组件遗忘反例和清晰驾驶参照 | ADD-26、30；13、22辅助 |
| 动作后果、独立评价与时间协议 | Bench2Drive-R、ReSim已选 | 动作遵从、反事实边界、跨版本历史审计的证据链需补 | ADD-10、11、23、24、31 |
| 近邻综述与文章差异 | 原筛选D类为0；提案的5篇近邻综述/后训练文章均未入 | 无法充分支撑范围差异与新颖性论证 | ADD-12、32–36 |

**A类需细分，而不是扩张概念。** 本轮将车辆动力学和运动/轨迹预测标注为“驾驶预测组件”，以落实提案 §4.4、§9.2 对未采用 world model 名称的预测机制的纳入要求。它们能支撑更新、保持、交互知识等论点，但并非天然具有完整场景演化、动作反事实和闭环仿真能力。写作时建议使用 `A-整体WM`、`A-动力学组件`、`A-交互预测组件`、`A-缩比车辆` 等子标签。

未报告动作条件或长期保持，并不是将论文排除后制造空白的理由；正确做法是保留其相关机制，并明确证据范围。

## 4. 先从总库补回的五组

这部分不需要再次当作全新论文下载；应先关联已有记录、规范版本并安排全文筛选。

| 优先级 | 研究 | 总库Excel行 | 建议分组 | 处理要点 |
| --- | --- | --- | --- | --- |
| P0 | Locally Weighted Regression Pseudo-Rehearsal for Online Learning of Vehicle Dynamics | 817 | A / 车辆动力学预测组件 | 是车辆动力学组件；仿真及1/5缩比车数据不能写成真实道路汽车持续闭环部署。 |
| P1 | Uncertainty-Aware Model-Based Reinforcement Learning with Application to Autonomous Driving | 686 | B / 动作条件不确定性与模型rollout截断 | 自适应截断/跨场景鲁棒性不等于长期历史保持。 |
| P1 | InDRiVE: Reward-Free World-Model Pretraining for Autonomous Driving via Latent Disagreement | 158; 195 | B / 驾驶探索预训练与迁移 | 零样本时冻结参数；少样本主要训练任务策略，不能概括为WM持续更新。总库两个InDRiVE按同一研究谱系管理，非独立验证。 |
| P1 | Continual Reinforcement Learning by Planning with Online World Models | 146 | C / 在线浅层动力学+MPC | 无遗忘与regret论证有模型/特征等假设，不能直接套到视觉驾驶基础WM。 |
| P2 | LiloDriver: A Lifelong Learning Framework for Closed-loop Motion Planning in Long-tail Autonomous Driving Scenarios | 327 | D / 驾驶规划持续改进的相邻对照 | 仅在模型/策略/外部记忆区分段落需要时纳入；不要作为直接WM更新核心。 |

其中 InDRiVE 的第158行和第195行具有共同研究谱系，应关联早期/后续题名和版本，不当作两次独立验证；这不等于未经全文核对就武断删除其中一篇。LiloDriver 是条件候选：它可帮助讨论记忆与规划，但不能仅凭 lifelong 标题认定世界模型自身更新。

## 5. P0：优先补足的十二个锚点

P0 表示对提案论证的重要性，不是论文质量或发表级别排名。对于全文尚未核验的条目，P0意味着“优先取得全文、核对并决定纳入”，而不是已经审核通过。

| ID | 论文 | 位置 | 为何优先 |
| --- | --- | --- | --- |
| ADD-01 | Locally Weighted Regression Pseudo-Rehearsal for Online Learning of Vehicle Dynamics | 总库已有、未选 | 在线车辆模型、灾难性遗忘与伪回放直接相连；补足标题不含world model的车辆控制研究谱系。 |
| ADD-02 | Online Adaptation of Learned Vehicle Dynamics Model with Meta-Learning Approach | 两库均未匹配 | 将元学习在线适应接到学习型车辆动力学与控制；比普通机器人域适应更直接。 |
| ADD-03 | Seeing Clearly, Forgetting Deeply: Revisiting Fine-Tuned Video Generators for Driving Simulation | 两库均未匹配 | 直接展示驾驶视频微调的视觉质量—动态空间准确性权衡，并讨论跨域回放；是第五章关键驾驶证据。 |
| ADD-04 | Continual Learning for Motion Prediction Model via Meta-Representation Learning and Optimal Memory Buffer Retention Strategy | 两库均未匹配 | 补足驾驶预测模型中的持续表征学习与记忆选择；不应因题名没有WM而漏筛。 |
| ADD-05 | H2C: Hippocampal Circuit-inspired Continual Learning for Lifelong Trajectory Prediction in Autonomous Driving | 两库均未匹配 | 直接驾驶轨迹预测的长期学习与记忆组织；为现有大量通用C类回放文献提供驾驶对照。 |
| ADD-06 | Toward zero-forget continual learning for interactive trajectory prediction: A dynamically expandable approach | 两库均未匹配 | DEITP直接研究案例级遗忘、专家动态扩展与任务识别；会改变关于驾驶结构维护空白的表述。 |
| ADD-07 | Vehicle Dynamics Embedded World Models for Autonomous Driving | 两库均未匹配 | 自车动力学与环境转移分离，是讨论选择性更新对象的直接驾驶设计底座。 |
| ADD-08 | Think2Drive: Efficient Reinforcement Learning by Thinking in Latent World Model for Quasi-Realistic Autonomous Driving (in CARLA-v2) | 两库均未匹配 | 论文主体需要明确驾驶WM如何提供策略训练环境；不能只用通用Dreamer解释。 |
| ADD-09 | OccWorld: Learning a 3D Occupancy World Model for Autonomous Driving | 两库均未匹配 | 提案明确列出的占据预测底座；用于说明需要保持的几何、场景演化与自车接口。 |
| ADD-10 | End-to-End Driving with Online Trajectory Evaluation via BEV World Model | 两库均未匹配 | WoTE提供预测接入驾驶决策的具体接口，是第VI章关联预测变化与决策效果的好锚点。 |
| ADD-11 | WorldLens: Full-Spectrum Evaluations of Driving World Models in Real World | 两库均未匹配 | 覆盖生成、重建、动作跟随、下游与人类偏好；为更新前后不同能力的审计提供实际评价维度。 |
| ADD-12 | Latent World Models for Automated Driving: A Unified Taxonomy, Evaluation Framework, and Open Challenges | 两库均未匹配 | 与本文的潜在模型、闭环评价和资源讨论高度相邻，必须正面对照而不是仅改标题。 |

### 5.1 最容易被遗漏的不是新架构，而是预测组件的持续学习

`ADD-01/02` 补在线车辆动力学与控制，`ADD-04/05/06` 补运动/交互轨迹预测中的保持和扩展。它们对“驾驶世界模型应更新什么、保持什么”直接有用，优先级高于没有明确驾驶接口的大量游戏或通用智能体论文。

但这里必须留住三个边界：车辆动力学只是自车转移的一部分；轨迹预测不必然受自车干预条件控制；缩比车、数据集预测和道路汽车闭环不是等价证据。

### 5.2 会改变缺口表述的直接近邻：DEITP

`ADD-06` 已经在交互轨迹预测中研究动态扩展和案例级遗忘，并在**任务 ID 已知**的设置下报告零遗忘结果。因此，后续不能笼统声称“自动驾驶预测模型没有研究结构增长或动态扩展”。

更合适的问题是：这些组件级机制是否能接入动作条件驾驶世界模型？任务身份未知、连续变化、有界容量或独立闭环评价下能支持什么结论？这些是需要全文对照的验证条件，不能提前写成该论文“一定没有做”。

来源：`https://www.sciopen.com/article/10.26599/COMMTR.2026.9640015`。

### 5.3 驾驶生成器遗忘必须进入主线

`ADD-03` 的驾驶视频生成研究报告微调后的视觉质量与动态元素空间准确性之间存在权衡，并考察跨域回放。这比单独援引 Atari 上的遗忘更能支撑提案 §7.2。

其结果仍然不能直接改写成真实驾驶安全或完整闭环决策已退化。本文应把“保持了哪些预测属性”和“驾驶策略是否受影响”分开。

来源：`https://arxiv.org/html/2508.16512v1`。

## 6. P1不是继续扩张架构大全，而是补特定章节接口

P1可按功能选择代表，不要求38条每篇在正文都写一段。

| 章节缺口 | 推荐阅读组 | 在叙述中承担的作用 |
|---|---|---|
| 驾驶WM底座 | ADD-13–18 | 不确定性、预训练复用、MILE、Drive-WM、多模态几何、交互仿真 |
| 可选择更新的结构 | ADD-19–21、25 | 运动/外观分解、层级潜在状态、可控/非可控因素 |
| 决策与动作评价 | ADD-22–24 | 风险规划、反事实能力边界、动作遵从，而非只看生成质量 |
| 跨领域可迁移机制 | ADD-26–30 | 在线浅层建模、潜在测试时更新、模型混合路由、option预测、组件遗忘定位 |
| 背景与近邻 | ADD-31–36 | 时间数据流、已有WM综述、后训练边界、开放世界鲁棒性范围 |

这些 B 类底座可以帮助解释“持续更新时必须保持哪些接口”，但不得因被本综述引用就重新命名为 continual learning 方法。C类必须填写提案规定的迁移五问；D类是范围和评价参照，不计入直接驾驶WM实证。

## 7. 原筛选库还需纠正的标签

| 筛选Excel行 | 原类别 | 建议类别/处理 | 原因 | 核验层级 |
| --- | --- | --- | --- | --- |
| 26 | A | A（待细分）；核验WM与策略分别更新什么 | safe self-driving与meta-RL标签不足以证明预测WM跨阶段保持；需检查预测模型、策略和任务边界权限。 | 目录范围核对；关键机制待全文 |
| 30 | A | A（待细分）/D；区分driver model与world model | 题目强调continual policy improvement；不能仅凭driver model一词认定预测世界模型自身持续学习。 | 目录范围核对；关键机制待全文 |
| 35 | A | A（待细分）；核验预测模型与MPC/策略边界 | RL与MPC联用不自动等于WM持续学习；应核对更新对象、历史能力与重置协议。 | 目录范围核对；关键机制待全文 |
| 72 | A | A；保留核心驾驶适应证据 | AdaWM是模型/策略失配归因的重要入口；仍需把单次适应与多阶段历史保持分开编码。 | 提案与原论文范围核验；完整协议待编码 |
| 73 | A | B（鲁棒性/失配检测）；重标学习变化类型 | 方法在推断时识别惊讶并选择传感器表示；结合预训练dropout，不能仅据此认定持久WM参数更新或长期保持。 | 原论文HTML方法核验 |
| 74 | A | A（模型—策略共同更新）；保留；分组件编码 | SAGE的动力学ensemble使用实际回放数据按NLL训练，策略也更新；不能误标为WM完全冻结，也不能把行为改善直接当WM记忆保持。 | 原论文HTML训练与方法核验 |
| 87 | C | A（缩比车辆/机器人）；从纯C改为带应用域标签的A | 残差触发后微调WM和策略；包含模型车辆实验。缩比车不是道路汽车，保持协议与驾驶规模需单列。 | 原论文HTML适应环核验 |
| 96 | A | B（在线情境辨识/零样本适应）；区分辨识与持久WM学习 | DynaDreamer通过车辆动力学上下文进行zero-shot cross-embodiment adaptation；不能据适应标签推断跨阶段WM参数保持。采用arXiv v2题名。 | 原论文摘要及版本核验 |

尤其不能把 SAGE 简化为“只更新策略、WM冻结”：其原方法明确训练动力学 ensemble。反过来，模型和策略共同训练，也不等于论文已经逐项证明世界模型历史知识保持。二者都要按原文分别编码。

原库中 Continual-Dreamer、WMAR、DRAGO、ARROW、World-VLA-Loop 和更新效用协议仍有明确价值，应保留作为机制代表。建议压缩的是“无法回答迁移五问且与关键机制重复”的C类，而不是按C类标签一刀切删除。

核验来源：
- Surprise Recognition：`https://arxiv.org/html/2512.01119v1`
- SAGE：`https://arxiv.org/html/2608.29772v1`
- 模型车辆在线适应：`https://arxiv.org/html/2603.04029v1`
- DynaDreamer：`https://arxiv.org/abs/2607.13410`

## 8. 近邻综述与新颖性：必须补查，不能只换分类名

至少把 `ADD-12、32–36` 纳入范围对照。其中潜在驾驶WM综述已涉及分类、评价和资源，鲁棒性综述的作者框架已涉及开放世界。因此，单独使用“面向决策”“闭环评价”“有限资源”或“开放世界”并不能充分证明本文区别。

本文更可辨识的组织贡献仍是提案原定的**时间维度**：驾驶世界模型更新什么知识，如何保持仍然有效的旧知识，模型—策略接口如何改变，以及跨版本验证如何支持决策可用性。这个差异需要逐篇阅读全文后成立，不能仅凭邻近综述摘要没有 continual 一词就断言不存在重合。

Robustness Review 本轮只核验作者仓库、题名、DOI和组织框架；正文获取未成功，故不能判定其持续学习章节覆盖深度，更不能宣布完全撞题。

## 9. 建议的补库与阅读顺序

先处理同ID重复与题名字段，再把P0纳入正式全文阅读队列；随后按“主题覆盖”表选择P1补足接口。P2必须先确认对具体章节有不可替代的作用，再决定保留。

筛选表至少新增以下字段，而不是继续只写“与持续学习相关”：

```text
研究单元ID / 版本关系
主体类别 + 组件/规模子标签
驾驶问题 / 世界模型使用位置
预测变量 / 动作条件接口
knowledge_changed（模型、编码器、路由、记忆、策略等）
persistence_or_reset（跨阶段保留还是每回合重置）
shift_type / task_id_and_boundary_access
new_context_evidence / historical_retention_evidence
decision_evidence / independent_evaluation
memory_and_compute_reporting
transferable_module / transfer_assumptions / missing_driving_evidence
原文证据位置 / 核验状态 / 纳入章节
```

不要把统计表写成一个“是/否持续学习”列。许多有价值的文献只能支持单次适应、组件更新、表征鲁棒性或推理期路由；它们依然可以纳入，但应使用正确论证位置。

### 9.1 Narrative survey 的收束标准

每个主要章节都应有驾驶事实锚点、机制比较、限制或反例，并能说明跨领域设计如何接入。关键缺口能够对照最接近方法，而不是只写“没找到”。

达到这个状态后，就应开始写作综合，而非为了追求“全网全收”继续扩库。没有要求固定篇数，也没有必要把同一架构谱系的所有版本逐篇展开。

## 10. 核验方法与限制

本轮对98条筛选记录和897行总库做程序化匹配，综合文件名、题名归一化、arXiv、DOI和版本信息。公开检索围绕驾驶适应与遗忘、在线车辆模型、持续运动预测、生成器微调、动作与反事实评价、跨领域可迁移预测结构及近邻综述展开。作者仓库用于发现原论文和核验元数据；方法结论尽量回到原论文、出版页面或HTML。

对关键边界查看了原HTML，包括驾驶生成器遗忘、SAGE的模型/策略更新、Surprise Recognition的推理期机制和缩比车辆适应环。多数候选仍只核验到摘要及出版页面；每条状态均在配套表中明示。CVPR运动预测的官方页面抓取、CLTP-MAN出版全文和Robustness Review DOI正文存在访问限制，未补造实验细节。

“两库均未匹配”表示在提供的两份清单中按标识符和题名未找到，不代表用户其他磁盘目录没有文件。本次没有下载全部论文PDF，也没有验证用户本地PDF路径是否存在。总库相关性分数和已有筛选理由均未作为已验证事实使用。

## 附录A：全部38条补选记录

下列日期、版本和发表状态保留不同口径。仅核验到题名或摘要的条目，不据此填报具体遗忘率、闭环提升或长期资源保证。

### ADD-01｜P0｜Locally Weighted Regression Pseudo-Rehearsal for Online Learning of Vehicle Dynamics

**位置：** 总库已有、未选；总库Excel第817行。  
**建议：** 建议补选；A类 / 车辆动力学预测组件；章节 IV/V。  
**日期与版本：** 2019-05-13；预印本；正式版本待核验。  
**标识符：** `1905.05162`。  
**纳入理由：** 在线车辆模型、灾难性遗忘与伪回放直接相连；补足标题不含world model的车辆控制研究谱系。  
**主张边界：** 是车辆动力学组件；仿真及1/5缩比车数据不能写成真实道路汽车持续闭环部署。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/1905.05162`

### ADD-02｜P0｜Online Adaptation of Learned Vehicle Dynamics Model with Meta-Learning Approach

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；A类 / 车辆动力学预测组件；章节 IV/VI。  
**日期与版本：** 2024-09-23；IROS 2024；arXiv页面标注。  
**标识符：** `2409.14950`。  
**纳入理由：** 将元学习在线适应接到学习型车辆动力学与控制；比普通机器人域适应更直接。  
**主张边界：** 继续核对适应数据量、历史保持协议与实验车辆规模；不能仅凭online声称长期保持。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2409.14950`

### ADD-03｜P0｜Seeing Clearly, Forgetting Deeply: Revisiting Fine-Tuned Video Generators for Driving Simulation

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；A类 / 驾驶生成器适应/遗忘；章节 V/VI。  
**日期与版本：** 2025-08-22；预印本；正式版本待核验。  
**标识符：** `2508.16512`。  
**纳入理由：** 直接展示驾驶视频微调的视觉质量—动态空间准确性权衡，并讨论跨域回放；是第五章关键驾驶证据。  
**主张边界：** 生成/语义预测证据，不直接证明车辆闭环风险或道路安全。  
**核验状态：** 已核验摘要及HTML §1/§3–5；实验全文仍需逐项编码。  
**一手来源：** `https://arxiv.org/abs/2508.16512`

### ADD-04｜P0｜Continual Learning for Motion Prediction Model via Meta-Representation Learning and Optimal Memory Buffer Retention Strategy

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；A类 / 运动预测组件；非完整WM；章节 IV/V。  
**日期与版本：** 2024；CVPR 2024。  
**标识符：** `CVPR2024-Kang`。  
**纳入理由：** 补足驾驶预测模型中的持续表征学习与记忆选择；不应因题名没有WM而漏筛。  
**主张边界：** 仅作驾驶预测组件证据；动作条件、历史任务设置与闭环效果须全文核验。  
**核验状态：** CVF原出版检索条目核验；HTML抓取失败；具体实验待全文核验。  
**一手来源：** `https://openaccess.thecvf.com/content/CVPR2024/html/Kang_Continual_Learning_for_Motion_Prediction_Model_via_Meta-Representation_Learning_and_CVPR_2024_paper.html`

### ADD-05｜P0｜H2C: Hippocampal Circuit-inspired Continual Learning for Lifelong Trajectory Prediction in Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；A类 / 轨迹预测组件；非完整WM；章节 V/VI。  
**日期与版本：** 2025-08-02；预印本；正式版本待核验。  
**标识符：** `2508.01158`。  
**纳入理由：** 直接驾驶轨迹预测的长期学习与记忆组织；为现有大量通用C类回放文献提供驾驶对照。  
**主张边界：** 轨迹预测改善不能自动外推为动作反事实正确或驾驶闭环保持。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2508.01158`

### ADD-06｜P0｜Toward zero-forget continual learning for interactive trajectory prediction: A dynamically expandable approach

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；A类 / 交互轨迹预测组件；非完整WM；章节 V/VII。  
**日期与版本：** 2026-03；Communications in Transportation Research 6(1), 9640015。  
**标识符：** `10.26599/COMMTR.2026.9640015`。  
**纳入理由：** DEITP直接研究案例级遗忘、专家动态扩展与任务识别；会改变关于驾驶结构维护空白的表述。  
**主张边界：** 零遗忘结果有已知任务ID条件；控制增长不等于证明全生命周期固定容量；非完整视觉WM。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://www.sciopen.com/article/10.26599/COMMTR.2026.9640015`

### ADD-07｜P0｜Vehicle Dynamics Embedded World Models for Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 自车/环境动力学分解；章节 III/IV。  
**日期与版本：** 2025-12-02；预印本；正式版本待核验。  
**标识符：** `2512.02417`。  
**纳入理由：** 自车动力学与环境转移分离，是讨论选择性更新对象的直接驾驶设计底座。  
**主张边界：** 分解与部署适配不是已验证多阶段持续保持；不要把迁移潜力写成已实现。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2512.02417`

### ADD-08｜P0｜Think2Drive: Efficient Reinforcement Learning by Thinking in Latent World Model for Quasi-Realistic Autonomous Driving (in CARLA-v2)

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 用于策略训练的潜在驾驶模拟器；章节 III/VI。  
**日期与版本：** 2024-02-26；ECCV 2024；arXiv页面标注。  
**标识符：** `2402.16720`。  
**纳入理由：** 论文主体需要明确驾驶WM如何提供策略训练环境；不能只用通用Dreamer解释。  
**主张边界：** 训练阶段WM更新不等于跨环境长期持续学习；闭环平台及策略数据权限需分别说明。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2402.16720`

### ADD-09｜P0｜OccWorld: Learning a 3D Occupancy World Model for Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 占据演化与规划接口；章节 III/V。  
**日期与版本：** 2023-11-27；预印本；正式版本待核验。  
**标识符：** `2311.16038`。  
**纳入理由：** 提案明确列出的占据预测底座；用于说明需要保持的几何、场景演化与自车接口。  
**主张边界：** 不是持续学习证据；离线规划指标不能一概当作交互闭环验证。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2311.16038`

### ADD-10｜P0｜End-to-End Driving with Online Trajectory Evaluation via BEV World Model

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / BEV预测—候选轨迹评价；章节 III/VI。  
**日期与版本：** 2025-04-02；ICCV 2025；作者仓库标注。  
**标识符：** `2504.01941`。  
**纳入理由：** WoTE提供预测接入驾驶决策的具体接口，是第VI章关联预测变化与决策效果的好锚点。  
**主张边界：** Online指运行时轨迹评价，不表示在线训练；区分NAVSIM与Bench2Drive评估。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2504.01941`

### ADD-11｜P0｜WorldLens: Full-Spectrum Evaluations of Driving World Models in Real World

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 驾驶WM评价基准；章节 VI。  
**日期与版本：** 2025-12-11；CVPR 2026 Oral；采用arXiv v2（2026-06-01）。  
**标识符：** `2512.10958`。  
**纳入理由：** 覆盖生成、重建、动作跟随、下游与人类偏好；为更新前后不同能力的审计提供实际评价维度。  
**主张边界：** 静态基准不是持续学习协议；标题Real World不代表实车长期部署。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2512.10958`

### ADD-12｜P0｜Latent World Models for Automated Driving: A Unified Taxonomy, Evaluation Framework, and Open Challenges

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；D类 / 最近邻综述；章节 II/VII。  
**日期与版本：** 2026-03-10；预印本；正式版本待核验。  
**标识符：** `2603.09086`。  
**纳入理由：** 与本文的潜在模型、闭环评价和资源讨论高度相邻，必须正面对照而不是仅改标题。  
**主张边界：** 它是范围对照，不是直接证明持续学习有效的实验证据。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2603.09086`

### ADD-13｜P1｜Uncertainty-Aware Model-Based Reinforcement Learning with Application to Autonomous Driving

**位置：** 总库已有、未选；总库Excel第686行。  
**建议：** 建议补选；B类 / 动作条件不确定性与模型rollout截断；章节 IV/VI。  
**日期与版本：** 2021-06-23；预印本；正式版本待核验。  
**标识符：** `2106.12194`。  
**纳入理由：** 补充较早的动作条件模型集成、不确定性与虚拟rollout截断驾驶研究。  
**主张边界：** 自适应截断/跨场景鲁棒性不等于长期历史保持。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2106.12194`

### ADD-14｜P1｜InDRiVE: Reward-Free World-Model Pretraining for Autonomous Driving via Latent Disagreement

**位置：** 总库已有、未选；总库Excel第158; 195行。  
**建议：** 建议补选；B类 / 驾驶探索预训练与迁移；章节 III/IV。  
**日期与版本：** 2025-12-21；预印本；采用v2（2025-12-27）。  
**标识符：** `2512.18850`；关联ID：`2503.05573`。  
**纳入理由：** 将通用Plan2Explore式分歧探索联系到CARLA驾驶WM的可复用预训练；补选当前较完整版本。  
**主张边界：** 零样本时冻结参数；少样本主要训练任务策略，不能概括为WM持续更新。总库两个InDRiVE按同一研究谱系管理，非独立验证。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2512.18850`

### ADD-15｜P1｜Model-Based Imitation Learning for Urban Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 潜在世界模型与模仿策略联合学习；章节 III。  
**日期与版本：** 2022-10-14；预印本；正式版本待核验。  
**标识符：** `2210.07729`。  
**纳入理由：** MILE可用少量篇幅交代离线驾驶WM和想象规划的历史底座，避免只介绍游戏WM。  
**主张边界：** 离线训练及跨城泛化不是持续学习；不要重复完整架构介绍。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2210.07729`

### ADD-16｜P1｜Driving into the Future: Multiview Visual Forecasting and Planning with World Model for Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 可控多视角预测与规划；章节 III/VI。  
**日期与版本：** 2023-11-29；预印本；正式版本待核验。  
**标识符：** `2311.17918`。  
**纳入理由：** Drive-WM连接机动条件、多未来视频与轨迹选择；用于界定更新时需要保留的动作语义。  
**主张边界：** 可控生成不自动证明真实交互因果响应或长期适应。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2311.17918`

### ADD-17｜P1｜MUVO: A Multimodal Generative World Model for Autonomous Driving with Geometric Representations

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 多传感器融合与几何预测；章节 III/IV。  
**日期与版本：** 2023-11-20；IV 2025；采用v4（2025-04-24）。  
**标识符：** `2311.11762`。  
**纳入理由：** 支撑提案的传感器变化、融合接口及几何预测讨论；避免全篇局限于视频或Dreamer。  
**主张边界：** 融合比较是设计底座，不是已验证传感器持续适应。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2311.11762`

### ADD-18｜P1｜TrafficBots: Towards World Models for Autonomous Driving Simulation and Motion Prediction

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 多智能体交互模拟与运动预测；章节 III/IV/VI。  
**日期与版本：** 2023-03-07；ICRA 2023；采用v2（2023-09-28）。  
**标识符：** `2303.04116`。  
**纳入理由：** 连接交通参与者行为、可配置人格与驾驶模拟；为交互行为变化提供车辆级而非宏观交通接口。  
**主张边界：** 可配置行为或固定潜在人格不是持续学习；反应性及因果验证须另标。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2303.04116`

### ADD-19｜P1｜MAD: Motion Appearance Decoupling for efficient Driving World Models

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 驾驶生成器单次适配与运动/外观分离；章节 IV/V。  
**日期与版本：** 2026-01-14；预印本；正式版本待核验。  
**标识符：** `2601.09452`。  
**纳入理由：** 与Seeing Clearly形成机制对照：把结构运动学习与外观渲染分开，再讨论何处应更新。  
**主张边界：** 效率比较与单次域适配不能写成长程防遗忘结论。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2601.09452`

### ADD-20｜P1｜Orbis 2: A Hierarchical World Model for Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 驾驶多时间尺度层级预测；章节 III/V。  
**日期与版本：** 2026-07-17；预印本；正式版本待核验。  
**标识符：** `2607.15898`。  
**纳入理由：** 为时间抽象章节补充直接驾驶层级模型，而不只援引Atari options。  
**主张边界：** 层级结构与两阶段训练不等于自主option发现或持续结构增长。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2607.15898`

### ADD-21｜P1｜Drive-HWM: Hierarchical World Models for Dynamic-Latent Guided Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 快慢层级预测与驾驶决策；章节 III/V。  
**日期与版本：** 2026-09-03；预印本；正式版本待核验。  
**标识符：** `2609.03572`。  
**纳入理由：** 补充较新的驾驶分层表示和快慢决策接口；可与Orbis 2择主次叙述。  
**主张边界：** 输入随时间变化和连续决策不等于参数持续学习。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2609.03572`

### ADD-22｜P1｜Risk-Aware World Model Predictive Control for Generalizable End-to-End Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 风险感知WM规划；章节 VI/VII。  
**日期与版本：** 2026-02-26；预印本；正式版本待核验。  
**标识符：** `2602.23259`。  
**纳入理由：** RaWMPC提供从模型预测到候选风险评价的驾驶接口，有助于讨论更新后关键能力。  
**主张边界：** 风险规划或泛化不是跨版本风险保持证明，更非道路安全认证。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2602.23259`

### ADD-23｜P1｜How Can Driving World Models Do Counterfactual Prediction?

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 动作条件与反事实证据边界；章节 VI。  
**日期与版本：** 2026-08-12；预印本；正式版本待核验。  
**标识符：** `2608.11601`。  
**纳入理由：** 直接澄清动作条件预测与特定已观测事件的反事实预测之间的差距，适合更新后评价章节。  
**主张边界：** 原实验限于短时域、替代自车动作不改变周车演化；不能声称已解决强交互反事实。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2608.11601`

### ADD-24｜P1｜ACT-Bench: Towards Action Controllable World Models for Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；B类 / 动作跟随评价与驾驶模型；章节 VI。  
**日期与版本：** 2024-12-06；预印本；正式版本待核验。  
**标识符：** `2412.05337`。  
**纳入理由：** 为更新前后动作条件语义是否仍然有效提供专门动作保真评价，而不是只看FVD。  
**主张边界：** 动作保真不是持续性或交通参与者因果反应证明。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2412.05337`

### ADD-25｜P1｜Iso-Dream: Isolating and Leveraging Noncontrollable Visual Dynamics in World Models

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；C类 / 可控/非可控动力学分解的迁移设计；章节 IV/VII。  
**日期与版本：** 2022；NeurIPS 2022。  
**标识符：** `10.52202/068431-1684`。  
**纳入理由：** 为自车影响与外生视觉变化的分解提供机制；可联系VDD与观测失配定位。  
**主张边界：** 互动周车不一定独立于自车动作，不能把所有他车统一当作非可控背景；驾驶证据强度需按全文任务编码。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://proceedings.neurips.cc/paper_files/paper/2022/hash/9316769afaaeeaad42a9e3633b14e801-Abstract-Conference.html`

### ADD-26｜P1｜Continual Reinforcement Learning by Planning with Online World Models

**位置：** 总库已有、未选；总库Excel第146行。  
**建议：** 建议补选；C类 / 在线浅层动力学+MPC；章节 IV/V。  
**日期与版本：** 2025；ICML 2025, PMLR 267。  
**标识符：** `PMLR267-liu25p`。  
**纳入理由：** FTL在线世界模型是回放/深度参数更新以外的重要机制；可迁移到紧凑车辆预测模块。  
**主张边界：** 无遗忘与regret论证有模型/特征等假设，不能直接套到视觉驾驶基础WM。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://proceedings.mlr.press/v267/liu25p.html`

### ADD-27｜P1｜AdaJEPA: An Adaptive Latent World Model

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；C类 / 闭环执行反馈驱动测试时潜在模型更新；章节 IV。  
**日期与版本：** 2026-06-30；预印本；正式版本待核验。  
**标识符：** `2606.32026`。  
**纳入理由：** 提供预测—执行—观察转移—更新—重规划的具体轻量机制；与驾驶在线MPC接口相接。  
**主张边界：** 原实验非驾驶；单段测试时适应不等于历史保持；需明确是否episode重置。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2606.32026`

### ADD-28｜P1｜Test-Time Mixture of World Models for Embodied Agents in Dynamic Environments

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；C类 / 模型专家路由和少样本扩展；章节 V/VII。  
**日期与版本：** 2026-01-30；ICLR 2026；arXiv页面标注。  
**标识符：** `2601.22647`。  
**纳入理由：** TMoW将测试时路由、既有模型重组与新增专家具体化；与驾驶情境切换及DEITP形成跨领域对照。  
**主张边界：** 原基准含语言式具身接口；实时几何精度、驾驶风险及长期容量边界尚需迁移验证。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2601.22647`

### ADD-29｜P1｜Joint Learning of Hierarchical Neural Options and Abstract World Model

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；C类 / 时间抽象及其可预测模型；章节 V/VII。  
**日期与版本：** 2026-02-02；预印本；采用v2（2026-05-11）。  
**标识符：** `2602.02799`。  
**纳入理由：** AgentOWL是options与abstract WM的直接近邻；避免将两者结合作为作者原创缺口。  
**主张边界：** Object-Centric Atari证据；不能直接证明驾驶机动抽象、持续有界库或自动安全保持。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2602.02799`

### ADD-30｜P1｜The World Model Remembers, the Actor Forgets: Dream Rehearsal for Continual Model-Based RL

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；C类 / 组件级遗忘定位；章节 V/VI。  
**日期与版本：** 2026-07-22；预印本；正式版本待核验。  
**标识符：** `2607.19749`。  
**纳入理由：** 为模型知识、actor行为与恢复渠道分开评价提供干预式研究示例，与AdaWM相互补充。  
**主张边界：** 结论限于never-clear回放、少量种子；不是驾驶结论，也不代表所有世界模型都不遗忘。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2607.19749`

### ADD-31｜P1｜CLAD: A realistic Continual Learning benchmark for Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；D类 / 驾驶持续评价背景；章节 II/VI。  
**日期与版本：** 2022-10-07；预印本；正式版本待核验。  
**标识符：** `2210.03482`。  
**纳入理由：** 补充真实时间顺序驾驶数据流、类别/域变化及评测组织背景。  
**主张边界：** 任务是分类和检测；不是驾驶WM多步预测或驾驶闭环基准。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2210.03482`

### ADD-32｜P1｜World Models for Autonomous Driving: An Initial Survey

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；D类 / 驾驶WM近邻综述；章节 II。  
**日期与版本：** 2024；预印本；正式版本待核验。  
**标识符：** `2403.02622`。  
**纳入理由：** 完成提案已有综述对照及历史范围，帮助避免从零重复架构目录。  
**主张边界：** 引用作综述范围对照，关键方法结论仍需回到原论文。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2403.02622`

### ADD-33｜P1｜A Survey of World Models for Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；D类 / 驾驶WM近邻综述；章节 II。  
**日期与版本：** 2025；预印本；正式版本待核验。  
**标识符：** `2501.11260`。  
**纳入理由：** 对照场景生成、行为规划及二者关系的既有组织方式。  
**主张边界：** 不能因摘要未出现continual就认定全文未讨论该主题。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2501.11260`

### ADD-34｜P1｜The Role of World Models in Shaping Autonomous Driving: A Comprehensive Survey

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；D类 / 驾驶WM近邻综述；章节 II。  
**日期与版本：** 2025；预印本；正式版本待核验。  
**标识符：** `2502.10498`。  
**纳入理由：** 对照预测模态、驾驶应用与指标，避免新稿只是换一个分类表。  
**主张边界：** 不是原始持续学习实验证据；采用正式出版版本前核对元数据。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2502.10498`

### ADD-35｜P1｜Post-Training in End-to-End Autonomous Driving

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；D类 / 驾驶后训练近邻与模型/策略边界；章节 II/IV/VI。  
**日期与版本：** 2026-07-09；预印本；正式版本待核验。  
**标识符：** `2607.08072`。  
**纳入理由：** 解释策略后训练与预测知识更新的关系；防止叙述扩张为整个E2E后训练领域。  
**主张边界：** 策略持续进步不等于世界模型持续进步。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2607.08072`

### ADD-36｜P1｜Progressive Robustness-Aware World Models in Autonomous Driving: A Review and Outlook

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 建议补选；D类 / 鲁棒性与开放世界近邻综述；章节 II/VII。  
**日期与版本：** 2025；TechRxiv 2025预印本；作者仓库所列。  
**标识符：** `10.36227/techrxiv.176523308.84756413/v1`。  
**纳入理由：** 作者给出的框架已涉及开放世界鲁棒性；必须加入新颖性/范围对照，防止把鲁棒性包装成独有主线。  
**主张边界：** 本轮核验到作者仓库与元数据；正文内容及持续学习覆盖尚未全文核验，不能判定完全撞题。  
**核验状态：** 作者仓库题名/作者/DOI/框架核验；DOI正文抓取失败。  
**一手来源：** `https://github.com/MoyangSensei/AwesomeRobustDWM`

### ADD-37｜P2｜LiloDriver: A Lifelong Learning Framework for Closed-loop Motion Planning in Long-tail Autonomous Driving Scenarios

**位置：** 总库已有、未选；总库Excel第327行。  
**建议：** 有条件补选；D类 / 驾驶规划持续改进的相邻对照；章节 II/VI。  
**日期与版本：** 2025-05-22；预印本；采用v2（2026-04-09）。  
**标识符：** `2505.17209`。  
**纳入理由：** 用作边界反例：记忆增强规划器可持续适应，但不等于持续训练预测世界模型。  
**主张边界：** 仅在模型/策略/外部记忆区分段落需要时纳入；不要作为直接WM更新核心。  
**核验状态：** 已核验原论文摘要/出版页面；全文待编码。  
**一手来源：** `https://arxiv.org/abs/2505.17209`

### ADD-38｜P2｜Continual learning-based trajectory prediction with memory augmented networks

**位置：** 两库均未匹配；未匹配原库行。  
**建议：** 有条件补选；C类 / 行人轨迹预测的记忆维护迁移；章节 V。  
**日期与版本：** 2022；Knowledge-Based Systems 258 (2022), 110022。  
**标识符：** `10.1016/j.knosys.2022.110022`。  
**纳入理由：** CLTP-MAN为行人预测的持续学习和记忆组织提供较早相关机制；仅补充与H2C/DEITP不同的点。  
**主张边界：** 行人轨迹基准不等于完整驾驶WM；原出版全文本轮403，方法和实验细节需再核验。  
**核验状态：** 原出版检索索引核验；全文抓取403；仅列条件候选。  
**一手来源：** `https://www.sciencedirect.com/science/article/pii/S0950705122011157`

## 附录B：提案种子覆盖

| 提案编号 | 论文 | 规范ID | 覆盖状态 | 筛选行 | 总库行 |
| --- | --- | --- | --- | --- | --- |
| R02 | World Models for Autonomous Driving: An Initial Survey | 2403.02622 | 两库均未匹配 |  |  |
| R03 | A Survey of World Models for Autonomous Driving | 2501.11260 | 两库均未匹配 |  |  |
| R04 | The Role of World Models in Shaping Autonomous Driving: A Comprehensive Survey | 2502.10498 | 两库均未匹配 |  |  |
| R05 | Latent World Models for Automated Driving: A Unified Taxonomy, Evaluation Framework, and Open Challenges | 2603.09086 | 两库均未匹配 |  |  |
| R06 | Post-Training in End-to-End Autonomous Driving | 2607.08072 | 两库均未匹配 |  |  |
| R07 | AdaWM: Adaptive World Model based Planning for Autonomous Driving | 2501.13072 | 已选 | 72 | 176 |
| R08 | Seeing Clearly, Forgetting Deeply: Revisiting Fine-Tuned Video Generators for Driving Simulation | 2508.16512 | 两库均未匹配 |  |  |
| R09 | OccWorld: Learning a 3D Occupancy World Model for Autonomous Driving | 2311.16038 | 两库均未匹配 |  |  |
| R10 | Think2Drive: Efficient Reinforcement Learning by Thinking in Latent World Model for Quasi-Realistic Autonomous Driving (in CARLA-v2) | 2402.16720 | 两库均未匹配 |  |  |
| R11 | Vista: A Generalizable Driving World Model with High Fidelity and Versatile Controllability | 2405.17398 | 已选 | 42 | 379 |
| R12 | Self-adapting Robotic Agents through Online Continual Reinforcement Learning with World Model Feedback | 2603.04029 | 已选 | 87 | 35 |
| R13 | Vehicle Dynamics Embedded World Models for Autonomous Driving | 2512.02417 | 两库均未匹配 |  |  |
| R14 | The Effectiveness of World Models for Continual Reinforcement Learning | 2211.15944 | 已选 | 18; 19 | 610; 611 |
| R15 | Continual Reinforcement Learning by Planning with Online World Models | 2507.09177 | 总库已有、未选 |  | 146 |
| R16 | Joint Learning of Hierarchical Neural Options and Abstract World Model | 2602.02799 | 两库均未匹配 |  |  |
| R17 | AdaJEPA: An Adaptive Latent World Model | 2606.32026 | 两库均未匹配 |  |  |
| R18 | Test-Time Mixture of World Models for Embodied Agents in Dynamic Environments | 2601.22647 | 两库均未匹配 |  |  |
| R19 | World-VLA-Loop: Closed-Loop Learning of Video World Model and VLA Policy | 2602.06508 | 已选 | 91 | 44 |
| R21 | CLAD: A realistic Continual Learning benchmark for Autonomous Driving | 2210.03482 | 两库均未匹配 |  |  |

---

**最终判断：当前库适合开始搭建章节，但还不能据此稳妥地宣称已经覆盖提案的关键证据。补库优先级是驾驶证据与主张边界，不是增加通用WM数量。**
