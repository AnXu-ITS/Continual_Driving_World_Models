# 量产体系中的世界模型与持续学习：NIO、Momenta、Huawei、Li Auto、Tesla

核查截止：2026-10-16。范围：本地 materials:D08–D18、D33、D34、D37，以及本轮补充的官方发布和用户手册。本文中的 **reported** 表示企业公开陈述；**inferred** 表示由公开事实推导的研究问题；**recommended** 表示综述作者建议的验证方法。企业能力声明不是独立实验结果。文中的本地行号统一为 `rg -n` 所用的 LF 行号；HTML 抽取文件含 CRCRLF，PowerShell `Get-Content` 的逐行计数可能不同。PDF 页码均为文件物理页码，另注明印刷页码。

## 可以成立的总体判断

这组资料已经超过“企业发布一个世界模型概念”的证据水平：蔚来披露了模型训练阶段和多代车型的实际版本推送；Momenta 披露了预训练、闭环仿真、仿真内强化学习三层流程及量产车型；华为公开了云端世界引擎和车端行为模型的分工，并在 WEWA 2.0 中明确提出云端在线强化学习；理想把世界模型用于仿真评估和强化学习，并披露驾驶风格适应；Tesla 的官方会议信息可以核实交互式生成仿真展示，但没有据此公开生成器与 FSD 的内部连接关系。

**综述最有价值的论点是：产业正在形成持续改进所需的数据、仿真、训练和发布基础设施，而公开资料对“更新之后旧能力是否保持”的回答仍明显弱于对“新版本增加了什么”的回答。** 本轮所检索材料未提供可复现的顺序任务协议、旧域性能矩阵、遗忘曲线及统一资源预算。这是公开证据缺口，不能写成企业没有内部回归测试或没有持续学习能力。

OTA 是发布机制；闭环数据是学习基础设施；在线 RL 是交互式优化方式；跨版本的稳定性–可塑性结果才是严格持续学习评价需要的证据。这四个概念应在 survey 中分开编码。

## 1. 发布时间、交付状态与更新对象

| 企业/事件 | 原始日期与状态 | 可支持的具体内容 | 证据定位与写作边界 |
|---|---|---|---|
| NIO 第一版 NWM | 2025 年 5 月下旬开始分批推送；2025-06-03 业绩公告追认，属于 rollout | Banyan 平台的辅助驾驶、泊车和安全能力 | materials:D08 `fulltext.txt:181–185`，PDF p.2；[官方 PDF](https://ir.nio.com/node/11191/pdf)。不是全部平台同日交付。 |
| NIO 新 ET5/ET5T | 页面日期 2025-05-26；新车发布与 Cedar S 智驾计划分开 | NT.Cedar S、NX9031、NWM；页面写 NWM 智驾将在 6 月下旬推送 | materials:D09 本地旧记录无正文；本轮恢复官方正文，见 [原页](https://www.nio.com/news/20250525001) “More Intelligent and Intuitive”。URL 中 20250525001 不能替代正文发布日期。 |
| NIO 新版 NWM | 2026-01-28 rollout；2026-02-01 报道 | Banyan 已向超过 46 万辆逐步推送；Cedar/Cedar S 后续跟进；引入全闭环 RL | materials:D10 `fulltext.txt:12–17`，PDF p.1；[官方公告](https://ir.nio.com/news-releases/news-release-details/nio-inc-provides-january-2026-delivery-update)。不要把计划跟进写成当时已覆盖。 |
| NIO 三层训练框架升级 | 2026-06-18 rollout；2026-07-01 报道 | world model + SFT + closed-loop RL；通用/自研芯片平台同步开发发布，企业报告超过 70 万用户获升级 | materials:D11 `fulltext.txt:14–18`，PDF p.1；[官方 PDF](https://ir.nio.com/node/11921/pdf)。用户数不是测试样本数。 |
| Momenta R7 / ID. ERA 9X | 2026-03-16 announcement | 宣布即将推出、首发搭载及先锋体验安排 | materials:D16 `fulltext.txt:92–102`；[官方页](https://www.momenta.ai/article/424.html)。保留将来时。 |
| Momenta R7 三层路线 | 2026-04-25 活动，2026-04-26 发文；量产首发声明 | 真实数据预训练→闭环仿真→仿真内 RL | materials:D14 `fulltext.txt:92–106`；[官方页](https://www.momenta.cn/article/476.html)。技术层次不等于三个模型都在车端运行。 |
| Momenta R7 / Cadillac XT5 PHEV | 2026-09-07 车型上市，2026-09-08 发文；量产落地声明 | R7 适配凯迪拉克车型，联合真实驾驶数据调校 | materials:D15 `fulltext.txt:92–116`；[官方页](https://www.momenta.cn/article/609.html)。此处“上市/搭载”没有给出每车软件版本或激活日期。 |
| Huawei ADS 4 / WEWA | 2025-04-22 发布 | 云端 World Engine 与车端 World Action Model；难例生成/云车协同 | materials:D17 `fulltext.txt:35–43`；[官方页](https://auto.huawei.com/cn/news/2025/huawei-qiankun-intelligent-technology-launch)。发布会上 L3 方案准备状态不能自动转写为所有搭载车的 L3 获准运行。 |
| Huawei ADS 5 / WEWA 2.0 | 2026-04-23 发布；2026-07-16 官方仍称“即将陆续开始 OTA 商用推送” | 云端多智能体博弈和在线 RL；车端安全风险场 | [4 月发布](https://auto.huawei.com/cn/news/2026/2026-04-23-jishu)、[7 月媒体日](https://auto.huawei.com/cn/news/2026/2026-7-16-media-open-day)。产品页最新内容不能反推 4 月已经全量交付。 |
| Li Auto VLA / 世界模型 | 2025 年报，2026-04-10 提交 | Li AD Max 使用 VLA；世界模型是研发中的仿真评估/RL 基础；声明学习驾驶风格 | materials:D33 `fulltext.txt:5290–5315`，PDF pp.80–81，印刷 pp.77–78；[年报](https://ir.lixiang.com/static-files/fb9e1598-72c6-4d7e-8a5a-b125a759104b)。世界模型的云端研发用途比车端部署细节更明确。 |
| Li Auto OTA 8.2 | 2026 年 1 月推送，2026-02-01 官方交付更新 | 更新包含强化版 VLA Driver | [官方 PDF](https://ir.lixiang.com/static-files/90e3ebf9-5eaa-431e-b7a4-dcd9263992a3)。本轮官方域搜索摘要可核验，直接 open 返回 403；只能作为补充，不能据“强化版”断定具体 RL 算法。 |
| Tesla CVPR 2026 | 2026-06-02 至 06-07 活动，技术讲座 06-03；research/demo | 方向盘操控的 Video Generation 仿真展示，与 FSD V14.2 试乘分别列出 | [官方活动页](https://www.tesla.com/event/tesla-x-cvpr-2026)。materials:D34 于 10-14 的 EVENT CLOSED 记录属实；10-16 本轮 web 读取恢复历史正文，不覆盖旧记录。 |

## 2. NIO：把多平台版本演进转化为“保持约束下的更新”问题

**reported。** 年报将 NWM 描述为多变量自回归生成模型，并披露车端数据闭环与生成/闭环仿真共同支持训练数据覆盖；NADArch2.0、闭环 RL 和模型在多个功能模块中的应用构成架构迭代。[年报](https://ir.nio.com/static-files/0b22de32-5bdd-4fa7-84c5-2203ef6d1327)，materials:D12 `fulltext.txt:5249–5287`，PDF p.122，印刷 p.121。2026 年 6 月公告进一步提供三阶段训练和跨芯片版本发布的证据（P01–P05）。

**inferred：需要更新哪些对象。** 可能同时涉及世界模型参数、驾驶策略参数、感知表征、执行端适配及训练数据分布；公开资料不能确定某一次推送中各对象是否全部更新。因此应分别标注 `world-model update`、`policy update`、`deployment adaptation` 为已说明或未说明，避免把 NWM 品牌名当作唯一可比较网络。

**recommended：可写成两条具体研究问题。**

1. 新城市、长尾交互或泊车能力加入后，旧城市/天气/高速域是否保留？建立“版本 × 场景域”的冻结回归矩阵，比较最新版本对每个历史域的闭环成功率、碰撞代理风险、接管、舒适性与延迟；记录初始旧版、顺序微调、真实样本回放、生成回放及全量联合重训的结果。
2. 同一学习成果向不同芯片迁移时，量化和端侧压缩是否导致功能性遗忘？把模型学习误差和部署实现误差分开，冻结云端教师、在各芯片执行相同回放/闭环集，报告精度–延迟–功耗约束下的旧域损失。这是多硬件系统的保持问题，不宜用“同步发布”直接替代“能力一致”。

**最值得写的难题：** 训练模型和车端策略可能共同漂移；只用最新世界模型测最新策略可能产生共同偏差。至少保留历史模拟器版本及未参与训练的真实片段，用固定评价环境比较新旧策略，再在升级环境中做外推验证。上述方案是作者建议，不是 NIO 已公开采用的算法。

## 3. Momenta：从数据闭环到仿真内学习，关键是“谁被更新、谁当裁判”

**reported。** 技术页的 CLA 负责从量产数据回流中选择高价值数据，驱动算法迭代；R7 的技术说明进一步区分真实数据预训练、动作条件闭环仿真及世界模型中的强化学习。[技术路线](https://momenta.cn/technology.html)，materials:D13 `fulltext.txt:92–117,137–141`；[R7 说明](https://www.momenta.cn/article/476.html)，materials:D14 `fulltext.txt:103–106`。这组证据适合支持数据–训练流程叙述，尚不支持识别其具体 replay buffer、正则化或参数隔离方法（P06–P09）。

**inferred：技术价值。** 动作影响未来交通响应的仿真，可以把罕见交互从“只能等待车队遇到”转为“可主动构造和训练”。它为持续学习提供候选经验来源，但难例采样过密也会改变训练分布；策略可能把普通交通误判成对抗环境，增加保守停车、过度制动或激进博弈。

**recommended：算法与试验映射。**

- 数据选择：比较不确定性/新颖性/失败严重度驱动选样，与随机回流和频率比例回放；报告获得相同安全改进所需新增真实片段数，而不只报告车队规模。
- 回放混合：真实旧域锚点 + 新域数据 + 可控生成难例；按场景稀有度和严重性分层，约束旧域覆盖，避免只追逐新失败。
- 模型偏差：对世界模型生成的“危险动作获高奖励”案例做真实数据一致性检查；用多模型分歧、短视界 rollout 或保守奖励降低策略利用模拟器漏洞的风险。
- 防止循环自证：训练模拟器与独立评价模拟器/真实回归集分开；同时学习世界模型和策略时，固定一方做消融，识别改进来源。

**跨车型意义。** R7 从 ID. ERA 9X 的预告到 XT5 PHEV 的量产声明，为讨论多 OEM/车型动力学、底盘控制风格和数据分布迁移提供案例。不能把品牌合作数量当作跨域泛化的独立验证；应要求同任务、同道路难度、跨车型的保持与迁移矩阵。Momenta 所述“物理理解”“超越人类”属于能力主张或目标，不能替代因果干预和人类基线实验。

## 4. Huawei：WEWA 的云车分工清楚，但“在线”必须标明发生位置

**reported。** ADS 4 新闻和 2025 年报一致将 World Engine 放在云端，将 World Action Model 放在车端。年报亦把长尾样本稀缺、数据采集效率和高维感知–动作生成作为难题。[2025 年报](https://www-file.huawei.com/admin/asset/v1/pro/view/dec782afd1544f558c32fc76e3141334.pdf)，materials:D37 `fulltext.txt:5700–5715`（PDF p.68，印刷 p.66）、`5865–5875`（PDF p.71，印刷 p.69）。2026 年 4 月官方发布把多智能体博弈和在线强化学习放在 WEWA 2.0 云端流程中，车端加入安全风险场；当前 D18 页面已是 ADS 5，不是静态 ADS 4 档案（P10–P13）。

**不能偷换的术语。** 华为公开的“在线强化学习”不能直接写为车辆在公共道路上实时改权重，也不能证明任务不断到达时没有遗忘。在线交互、训练新样本、发布新模型是不同时间尺度。WEWA 中的 World Engine 是该企业体系名称，与 OpenDriveLab 的 WorldEngine 开源研究项目不能因同名而合并；也不能把后者论文的实验成绩转给华为量产系统。

**recommended：综述讨论重点。** 多智能体训练提出非平稳性问题：对手策略、驾驶策略和生成环境可能同时变化。可研究固定历史对手池、跨版本经验回放、场景课程混合以及受约束策略更新；评价必须同时包含新交互类型的适应和历史交互策略的保持。安全风险场可作为研究约束接口，但公开名称不能推出其使用哪一种可证明安全控制算法。

**如何处理新闻数字。** ADS 4 的“1000 倍难例密度”、ADS 5 的训练效率倍数/碰撞风险下降均是企业陈述，缺少本轮可复算的比较协议，宜进入“企业自报、基线和分母未公开”列，不宜放入横向 SOTA 排名。产品页明确存在实验室数据、AI 生成视频以及分车型/未来 OTA 适用限制（D18 `fulltext.txt:52–54,225–231`）；生成视频只能支持展示方式，不能充当道路安全验证样本。

## 5. Li Auto：把模型适应、用户记忆与版本迁移分开

**reported。** 年报将 VLA 风格偏好适应、真实驾驶数据云端分析、以及世界模型用于仿真评估/RL 分别陈述。VLA 驾驶员适应是公司能力声明；公开材料没有解释它是权重更新、个体偏好向量、检索记忆还是上下文条件化（P14–P16）。不能因一句“学习驾驶习惯”就认定已经实现个体层面的在线 continual learning。

**一个很有分析价值的新证据。** 官方 VLA 泊车手册明确说明，VLA 泊车架构升级会清除此前保存的空间记忆路线。[官方手册](https://manuals.lixiang.com/zh-cn/X032025ULTRA/20260731142514/topic-2022-526575EF-023.html)，章节“空间记忆”中的版本升级提示；本轮直接读取官方完整 HTML 成功（HTTP 200，64,123 bytes），并核实原句“之前版本保存的空间记忆路线会主动清除”；网页工具的部分后续 fetch 会超时（P17）。手册路径含版本目录，但不据路径自行推断正式发布日期或车型名称。

**inferred。** 这支持“更新可能改变持久状态兼容性”的工程问题，而不是“神经网络发生灾难性遗忘”的实证。空间路线记录被主动清除与参数学习造成旧任务性能下降是两种机制，应分别计量。

**recommended。** 建立三层保持指标：模型参数层的旧域驾驶表现；偏好/路线等持久状态的可迁移率与重新学习成本；软件接口与传感器/芯片的兼容性。个性化学习可比较全局策略 + 本地偏好状态、轻量适配器和受约束更新，但安全约束不能随个人激进偏好放宽。每次软件发布都应披露哪些状态保留、迁移、重建，以及用户恢复原有可用功能所需的路线次数和里程。

理想世界模型的直接产业证据更适合放在“训练和评估设施”段；VLA 的风格学习适合放在“用户适应的可观察性”段；空间记忆版本迁移可用来扩展持续学习讨论，使其覆盖产品生命周期中的状态保持，而不仅限于网络权重。

## 6. Tesla：生成仿真展示可核实，FSD 的内部世界模型用途仍需更直接证据

**reported。** 本轮官方活动页恢复了 CVPR 2026 的技术说明：用户操纵方向盘在生成世界里驾驶的展示、FSD V14.2 试乘，以及面向车队数据策展/端到端策略训练的讲座摘要被分别列出。[活动页](https://www.tesla.com/event/tesla-x-cvpr-2026)。旧 materials:D34 只保存 EVENT CLOSED 通知，故正文只用本轮 live verification，不能伪造本地全文 locator（P18–P19）。

**可写结论。** Tesla 提供了交互式生成仿真方向的公开研发/演示证据，并表明车队数据策展与策略训练是其技术议题。活动页并未说明展示生成器是否参与 FSD 车端推理、是否用于某一 FSD 版本的策略梯度训练，或其持续更新算法。因此将其列为 `interactive generative simulation: demonstrated; production-policy linkage: undisclosed in inspected source` 更准确。

**recommended。** 讨论可转向三种应分开的世界模型角色：①用于数据扩增；②用于策略闭环训练和回归；③车端规划器内部的前向模型。每一种用途的证据门槛不同：①看合成–真实差距和学习增益；②看动作响应及回归可信度；③看延迟、闭环收益和部署图。把演示归入第一或第二类的潜在设施即可，不应凭画面相似断言第三类已量产。

## 7. 从产业需求到算法议题的写作矩阵

以下均为 **recommended**；是作者由企业公开需求提出的研究设计，不是披露企业算法。

| 由产业资料揭示的需求 | 持续学习对象与潜在失败 | 可比较算法/机制 | 必须报告的验证量 |
|---|---|---|---|
| 不断出现的道路变化与长尾事件（NIO/Momenta/Huawei） | 世界模型和驾驶策略；新域改进伴随旧域退化 | 分层真实回放、生成回放、正则约束、模块化适配；与顺序微调/联合重训比较 | 版本–域矩阵、平均/最坏域遗忘、适应速度、训练预算 |
| 世界模型作为 RL 环境（Momenta/Li Auto） | 策略利用生成器偏差；真实旧域被合成经验覆盖 | 真实锚点、置信度筛选、短 rollout、固定历史环境、独立评价器 | 动作响应误差、长视界漂移、真实闭环迁移、每类难例暴露量 |
| 环境和多智能体策略共同更新（Huawei） | 训练目标非平稳；对旧交互策略过拟合/遗忘 | 历史对手池、对手混合、自适应课程与保持约束 | 新/旧对手交叉测试、安全–通行效率、策略循环和振荡 |
| 跨芯片/车型同步部署（NIO/Momenta） | 表征到控制接口及量化误差迁移 | 固定教师下蒸馏/校准、平台适配器、性能合同 | 各平台旧域风险、尾部延迟、功耗、部署前后差值 |
| 用户偏好和路线记忆（Li Auto） | 参数、外部记忆、缓存/配置混淆 | 全局模型与个体状态分离、状态版本化、受安全约束的个性化 | 偏好适应增益、安全违规率、状态保留率、再学习成本 |
| 新版本必须可审查和可回退（全部） | 只测新版本新场景，无法识别倒退来源 | 冻结真实回归集 + 历史模拟器 + 分阶段/影子验证 | 新增收益、历史域最大退化、置信区间、版本与数据溯源 |

这里“域”至少覆盖地区/道路类型、天气/光照、交互行为、传感器配置和车型动力学。区分协变量变化、行为策略变化、物理动力学变化，才可以说明应更新感知、世界模型、奖励还是控制策略。把所有变化合并成“场景增加”会掩盖真正的持续学习难度。

## 8. 可直接改写入英文 survey 的段落

### 8.1 Production update loops are evidence of infrastructure, not retention by themselves

NIO's disclosures connect world-model-based driving to a sequence of production releases: an initial Banyan rollout in 2025, closed-loop reinforcement learning in early 2026, and a later framework combining world-model training, supervised fine-tuning, and closed-loop reinforcement learning. Its cross-platform release process highlights an additional retention problem: improvements must survive both changing traffic distributions and heterogeneous deployment hardware. However, release cadence and fleet coverage do not quantify backward transfer. A continual-learning evaluation would require version-controlled tests on previously mastered domains under comparable training and inference budgets. [NIO June release](https://ir.nio.com/node/11921/pdf); materials:D08/D10/D11.

中文解释：第一部分是 reported；“跨硬件保持问题”和所需评测是 inferred/recommended。不要改写为“蔚来已证明克服遗忘”。

### 8.2 Generative training changes the bottleneck from collection to trustworthy experience

Momenta describes R7 as combining real-driving pretraining, closed-loop world-model simulation, and reinforcement learning within the simulated environment. This design makes rare interactions available for deliberate training rather than relying solely on passive fleet collection. For continual learning, the central question is how new synthetic experience is balanced against retained real-world knowledge. Evaluation should therefore test whether gains on newly generated edge cases persist on independent real scenarios, while monitoring regressions in ordinary traffic and preventing the policy from exploiting simulator errors. [Momenta R7](https://www.momenta.cn/article/476.html).

中文解释：最后三句是综述推导的研究议题。官方没有公开真实/合成混合比例、历史回放策略或独立保持基准。

### 8.3 The location of learning matters

Huawei's WEWA architecture separates a cloud World Engine from an on-vehicle World Action Model. The WEWA 2.0 announcement places multi-agent interaction and online reinforcement learning in the cloud-side development pipeline. This distinction matters: online optimization in a training environment should not be interpreted as unrestricted weight adaptation in deployed vehicles. The relevant continual-learning questions concern historical-scenario retention, non-stationary interaction partners, and the validation of updated policies before release. Public deployment descriptions should be kept separate from reproducible evidence that these requirements are satisfied. [Huawei ADS 5 announcement](https://auto.huawei.com/cn/news/2026/2026-04-23-jishu).

中文解释：适合放在 cloud–vehicle learning/deployment interface 小节，并明确 Huawei World Engine 不等于 OpenDriveLab WorldEngine。

### 8.4 Persistence includes user state, not only network weights

Li Auto reports using a world model for simulation-based evaluation and reinforcement learning, alongside VLA-based adaptation to driving preferences. A separate parking manual states that an architecture upgrade clears previously saved spatial-memory routes. This is evidence of a state-migration constraint, not a demonstration of catastrophic forgetting in network parameters. A lifecycle view of continual learning should distinguish predictive-model retention, personalized-state persistence, and software compatibility, and quantify the user effort required to restore previously available behavior after an update. [Li Auto annual report](https://ir.lixiang.com/static-files/fb9e1598-72c6-4d7e-8a5a-b125a759104b); [parking manual](https://manuals.lixiang.com/zh-cn/X032025ULTRA/20260731142514/topic-2022-526575EF-023.html).

中文解释：这个段落能让 survey 超出“列举模型名”，但必须保留“状态迁移≠参数遗忘”的区别。

### 8.5 A demonstration does not identify the deployed computation graph

Tesla's CVPR 2026 event page lists an interactive video-generation driving demonstration separately from FSD demonstration rides. This supports the availability of a generative simulation demonstration, but does not identify its role in the deployed FSD computation graph or establish a continual-learning mechanism. Surveys should distinguish world models used for data generation, policy development, and on-vehicle decision-making, requiring role-specific evidence before inferring connections between research demonstrations and production systems. [Tesla CVPR 2026](https://www.tesla.com/event/tesla-x-cvpr-2026).

## 9. 推荐的正文组织与可复核结论边界

正文采用问题主线，避免逐家新闻流水账：先用一张时间/角色/成熟度表给出量产证据，再讨论（1）新经验获取与选择，（2）世界模型–策略共同更新，（3）跨车型和用户状态保持，（4）验证与发布。上面五个企业分别承担不同论证角色，不应以同一个“是否有世界模型”二元标签排名。

建议将公开证据编码为四个独立字段：`release evidence`、`learning mechanism disclosed`、`sequential update protocol disclosed`、`historical retention quantified`。在本组受检资料中，前两项存在不同程度支持；后两项没有达到可复现级别。这个结论只能覆盖受检来源和截止日期。

尤其避免以下表述：

- “OTA 次数多，所以持续学习能力强。”应改为“存在持续发布机制，算法更新与旧域保持仍需独立证据”。
- “云端在线 RL 说明车辆边开边训练。”应标明训练发生位置与发布门槛。
- “能生成危险场景，所以解决了长尾。”应要求生成真实性、动作条件有效性、训练收益与真实迁移。
- “保存路线被清除证明模型灾难性遗忘。”应改为外部状态兼容性事件。
- “企业安全倍数可以横向比较。”需对齐 ODD、事故/干预定义、暴露里程与对照组选择。
- “没有公开遗忘结果，所以企业没有持续学习。”应限定为公开证据不足。

## 10. 本轮核查增量和证据缺口

1. **D09 状态更新：** 本地 10-14 抓取失败；10-16 可读取 NIO 新 ET5/ET5T 原文，发布日期为 2025-05-26，明确 Cedar S 上的 NWM 智驾为后续 6 月推送计划。保留旧抓取记录，不倒写取得时间。
2. **D34 状态更新：** 本地 10-14 仅 EVENT CLOSED；本轮恢复 Tesla 官方历史活动正文，能够支持研究展示及讲座主题，仍不足以连接到 FSD 内部图。
3. **D18 版本澄清：** 本地及 live 当前页面均为 ADS 5/WEWA 2.0。用 2025 新闻/年报重建 ADS 4，新增 2026-04-23 与 07-16 官方页区分发布和计划推送。
4. **新增手册证据：** 理想 VLA 泊车的空间记忆清除提示可用于状态迁移讨论；网页工具获取存在间歇性超时，但本轮直接 HTTP GET 已核实完整 HTML 中的原句；sources.json 保留核查方式、短摘录和章节定位，不伪造本地全文。
5. **有限检索后的共同缺口：** 没有获得这五家的统一顺序更新测试集、公开训练回放比例、遗忘矩阵、带对照的跨版本长期结果或数据–模型版本可追溯清单。该陈述描述本次检索结果，不断言它们在企业内部不存在。

机器可读事实、限制及推荐用法见同目录 `production_evidence.claims.json`；原始 URL、时间与本轮核查状态见 `production_evidence.sources.json`。所有正文英文段落均为原创转述，不是原文摘录。
