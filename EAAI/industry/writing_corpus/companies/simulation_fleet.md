# Wayve、Waymo 与 NVIDIA：仿真、车队迭代和持续学习写作语料

核查截止：2026-10-16（Asia/Shanghai）。本文读取本地材料 D21–D30、D35–D36、D38–D40、L_B21、L_X08，并回查官方网页、作者论文与官方代码库。`materials:Dxx` 指 industry/materials 下的材料编号，不是 survey 文献编号。行号指冻结的 fulltext.txt 或 repository_docs；PDF 页码按文件实际页序。本文没有运行模型、下载权重、训练或测量新结果。相关 README 中的安装、认证和运行命令仅作为资料。

证据措辞：**reported** 是作者/公司报告；**inferred** 是基于所列证据的分析；**recommended** 是本 survey 提出的研究要求。作者自设 held-out 测试不称作第三方独立验证。技术可复现性与生产部署证据分别评价。

## 1. 可直接用于全文的中心论点

这些材料最有价值的共同主题是：世界模型正在成为驾驶策略持续迭代所需的数据生成和评估基础设施，但公开资料对“吸收新能力且保留旧能力”的直接证据明显少于对合成质量、泛化或单次模型改进的证据。应把 **world-model learning、world-model-assisted policy learning、fleet-level model iteration、parameter-level continual learning** 分开讨论。

| 层次 | 参数/状态究竟发生什么变化 | 本组资料支持什么 | 不能由此推导什么 |
|---|---|---|---|
| 单次 rollout 的状态更新 | 固定参数模型更新隐状态、物体状态和观测 | MILE recurrent latent、Waymax step、GAIA action-conditioned generation | 不能称参数持续学习，也不能据此讨论灾难性遗忘已经解决 |
| 一次离线适配或增广训练 | 用扩充的静态数据训练/微调一次 | MILE 离线模仿；Cosmos 域后训练与 SDG 下游训练 | 不能等同于多阶段非平稳任务序列 |
| 车队迭代工作流 | 采集、训练、评估、发布新版本 | Wayve 官方 fleet learning loop；GAIA 支持候选模型复测 | 尚不能得出有限存储/算力条件下历史能力保持的结论 |
| 严格持续学习 | 有序任务/域流上的参数更新，同时评估旧域保持与新域学习 | 本组材料未直接给出完整证据 | 不应把版本号、训练频率、数据规模当作 CL 指标 |

可写作的判断不是“产业没有持续学习”，而是“已公开证据主要覆盖持续迭代的使能环节；本次检索范围内尚缺少可审核的长期保留评价”。参见 F01、F04、F08、F23–F28。

## 2. 方法定位：把不同角色放到同一学习回路中

| 系统 | 方法与输入输出 | 学习回路中的主要位置 | 最强公开证据 | 持续学习边界 |
|---|---|---|---|---|
| Wayve 2018 Dreaming | VAE 压缩图像；概率 RNN 预测动作条件状态；在想象中改进策略 | 学习动力学后进行模型内策略优化 | 官方真实车辆概念演示 | 晴天训练、雨天演示是迁移证据，不能证明在线适配；演示披露过转向扭矩安全限制触发接管 |
| MILE | 图像特征经几何提升进入 BEV，再压缩为紧凑潜变量；联合学习概率动态模型、动作和 BEV 语义 | 策略内部的预测表示与离线模仿 | CARLA 闭环、消融、代码及权重 | 不需在线环境交互训练；隐状态更新不是参数更新 |
| GAIA-1 | 图像离散 token + 文本/动作编码；自回归 next-token world model；视频 diffusion decoder | 可控场景生成、动作条件未来建模 | 技术报告及生成示例 | 不能仅凭可生成危险动作就认定策略学会危险恢复 |
| GAIA-2 | 连续视频潜空间、时空分解 transformer、flow matching；动作、几何、框、语义多条件 | 多视角数据生成与压力测试 | 地理留出生成评价、条件遵循指标 | 生成保真度不等于闭环驾驶性能，更不等于 CL 保留 |
| GAIA-3 | 日志锚定、ego 轨迹扰动、其他交通参与者保持原行为；跨相机配置重渲染 | 反事实评测集与跨车型评测迁移 | 公司方法说明及“相对策略表现相关”的声明 | 公开正文未给完整相关系数/样本范围；world-on-rails 不是交互响应模型 |
| GAIA-4 | 让 AI Driver 的动作决定后续传感器输入；camera + radar；可切换固定他车/反应式他车 | 原始传感器端到端闭环回归和接管反事实 | 2026-08-03 官方闭环机制及保真度层次说明 | 工业能力报告；缺公开长期版本序列、遗忘表、完整统计协议 |
| Waymax | WOMD 物体框/道路图，JAX 动力学、回放或 IDM/用户 agents | 低维行为层面的快速训练和闭环评价 | NeurIPS 2023、代码、仿真 agents 消融 | 不生成原始传感器；不是 Waymo World Model 的开源版本 |
| Waymo World Model | Genie 3 先验经驾驶领域后训练；动作/布局/语言控制；camera + lidar | 多模态日志重演、反事实及长尾环境生成 | 2026-02-06 官方技术说明 | 没有公开对应训练损失、模型权重或 CL 基准，不能用运营里程补足这些缺口 |
| Cosmos-Drive-Dreams | 驾驶域 WFM、结构条件 ControlNet、视图扩展、自动标注、VLM 筛选 | 可复用的合成数据生产和训练集扩充 | 论文下游实验、模型/工具/数据发布 | policy learning 主实验是离线轨迹预测；不是实车闭环安全或顺序学习证明 |

## 3. Wayve：从潜在动力学到候选驾驶模型的回归基础设施

### 3.1 Dreaming 与 MILE 不应被合并成同一种学习算法

**reported — 2018 概念演示。** Dreaming about driving（2018-09-05）描述先用离线真实数据训练 VAE 与概率 RNN，再在预测模型产生的经验中训练策略。其意义是把昂贵的真实交互部分转移到模型内；它没有给出受控的跨时间知识保持实验。晴天到雨天只支持该演示中的迁移，并有安全限幅触发接管的说明。来源：[官方文章](https://wayve.ai/thinking/dreaming-about-driving/)，D25 fulltext L301–342，特别 L314。（F02）

**reported — MILE 是联合模型学习与离线模仿。** 观测编码器使用几何先验把像素特征提升至三维并聚合到 BEV，再压缩到潜变量；确定性历史 h 与随机状态 s 联合表达动态。推断后验使用新图像，先验根据历史和预测动作外推；训练通过观测/BEV 重建、专家动作拟合与先验—后验匹配联系表示、动力学和控制。它无需奖励函数或在线交互来学习策略，但训练使用 BEV 语义标签。没有奖励的明确世界模型内规划仍被作者列为后续问题，不能把“可想象未来”直接写成“已完成基于奖励的搜索规划”。来源：[MILE](https://arxiv.org/abs/2210.07729)，L_B21 PDF pp.3–6、10，fulltext L115–185、296–377、699–707；[代码](https://github.com/wayveai/mile)，D30 repository_docs/README.md L1–18、40–74。（F03）

**量化摘录，可按需使用。** 在作者 CARLA Town05 的 10 条路线、4 种未见天气、3 次运行平均设置中，MILE 的 driving score 为 61.1，LAV 为 46.5，作者报告约 31% 相对改善；不是提高 31 个百分点，也不是事故率降低 31%。训练使用 CARLA 专家 RL 数据，训练城市为 Town01/03/04/06；MILE 训练为 8 张 V100、50,000 iterations、batch 64。此处只报告均值，不把表内 ± 值擅自解释为置信区间，也不声称跨方法训练算力完全匹配。该结果属于作者仿真实验。来源：L_B21 PDF p.7，Table 1，fulltext L384–476。（F05）

**inferred — 稳定状态估计与长期知识保持是两类问题。** MILE 讨论 recurrent 部署时需要丢弃过时信息并吸收新观测；这指 rollout 内的隐状态，不是训练后权重的学习/遗忘。相反，论文对大潜空间造成先验—后验匹配困难的观察提示：更丰富表示未必带来更稳健长程 rollout。survey 可用它讨论世界模型表示容量、可预测性和闭环误差累积之间的取舍。来源：L_B21 PDF p.10，L658–696。（F04）

### 3.2 GAIA-1 → GAIA-2：从 token 预测到多条件一致生成

**reported。** GAIA-1 把视频、文本和动作放入共同序列，自回归预测图像 token，再以视频扩散解码器提高视觉和时间分辨率。GAIA-2 改用连续潜空间中的 flow matching，空间注意力覆盖相机视图，时间注意力处理演化；动作以 adaptive layer norm 注入，其他条件以 cross-attention 注入，显式编码相机时间戳、内外参与畸变。技术差别应落在压缩表示、条件接口和跨视图一致性，而非仅用“下一代更大”叙述。来源：[GAIA-1](https://arxiv.org/abs/2309.17080)，D27 PDF pp.3–5，L152–174、198–260；[GAIA-2](https://arxiv.org/abs/2503.20523)，D28 PDF pp.3–6，L79–138、207–234。（F06–F07）

**reported。** GAIA-2 使用英、美、德多车型/不同相机配置的数据，并通过地理围栏留出验证区域。正文评价是图像分布距离、运动分布距离、条件框与生成语义分割的对齐；验证样本属于生成任务。它说明模型在未见位置上的生成泛化，并不直接测量部署策略的碰撞、接管或长期保留。来源：D28 PDF pp.8–9、13–14，L357–388、580–609。（F08）

**reported + inferred。** 作者明确承认长程/复杂场景的语义和时间不一致、实时生成算力以及更细致社会交互建模的难点。因此可在 survey 中提出：更好的 FID/FDD 不保证关键路牌、遮挡行人和碰撞几何正确；严格的动作干预还要求区分条件遵循与因果有效性。后一判断是本 survey 的推论。来源：D28 PDF p.18，L729–741。（F09）

### 3.3 GAIA-3 → GAIA-4：从可控扰动走向闭环验证

**reported。** GAIA-3（2025-12-02）把真实日志中的 ego 轨迹改写，同时固定其他参与者原来的运动，形成 world-on-rails 反事实；还展示从少量非配对目标相机样本进行 embodiment transfer。文章称合成干预与道路实验能够反映策略相对表现，但没有在正文给出足以重算的相关系数、样本量、场景抽样方法或不确定性区间。因此正文可写“Wayve reports correlation”，不能写“已被独立证明与现实高度一致”。来源：[GAIA-3](https://wayve.ai/thinking/gaia-3/)，D29 L299–323、352–388。（F10–F11）

**reported。** GAIA-4（2026-08-03）明确把驾驶模型放入反馈环：ego 动作改变下一时刻传感器流。world-on-rails 固定他车行为用于保持日志情景；可选择启用 reactive agents 来研究协商并线等响应过程。新增 radar 与 camera 联合生成，官方按 outcome、closed-loop trajectory、component fidelity 分层描述验证。来源：[GAIA-4](https://wayve.ai/thinking/gaia-4/)，D40 L309–354、391–437。（F12–F14）

**inferred — 必须区分两种反事实问题。** 固定他车的实验回答“在同一段已观测交通演化下，本车换一个策略会怎样”；反应式实验回答“本车改变行为后，他车如何响应”。前者便于版本对比，后者更接近交互，却引入响应模型失配。官方把固定他车描述为 conservative；survey 应保留其条件性：固定轨迹未必对所有交通交互都形成风险上界，它也可能产生真实人类本会避免的碰撞。因此不能把“更少反应”直接等同为“全局更安全/更保守的估计”。这是结合 F12 和 Waymax F18 的分析。

**写作限制。** GAIA-4 正文出现记录保持能力改善倍数，但未明确完整指标定义、基线配置和统计范围；本语料不把该倍数用于跨公司比较。其“industry-first”等优先权表述也不转述为学术事实。闭环案例与 fidelity 框架是可引用内容，完整安全有效性仍需披露场景覆盖、误差尾部和真实道路校准。

### 3.4 Fleet learning 的证据和 CL 的缺口

Wayve technology 页面明确说明记录数据、云端训练、评估、部署更新的循环，并列出场景分析和仿真测试工具。这是工程层持续迭代证据；没有披露缓冲区容量、新旧数据混合策略、参数冻结/正则化、任务边界检测或遗忘矩阵。GAIA-4 的历史场景库使版本回归在技术上可行，但“可用于保留评估”是推论，“已完成长期无遗忘评估”则没有证据。来源：[Wayve Technology](https://wayve.ai/technology/)，D38 L328–374。D26 Labs 是研究项目入口，不能作为对同一产品声明的第二份独立证据。（F01、F15、F28）

## 4. Waymo：行为仿真与生成式传感器仿真应分层比较

### 4.1 Waymax 的核心贡献是行为环境的可控性和计算效率

**reported。** Waymax 从 WOMD 日志初始化物体框、道路图与目标路径，支持状态控制或自行车运动学，并用 JAX 把模型与仿真放进同一计算图。默认交通参与者可以回放日志，或沿原路径使用 IDM 改变速度；用户可以接入自己的行为模型。它面向行为研究，明确不提供 camera/lidar/radar 原始传感器仿真。来源：[作者论文](https://arxiv.org/abs/2310.08710)，L_X08 PDF pp.2、5–7，L74–109、298–354；[官方仓库](https://github.com/waymo-research/waymax)，D23 README L11–22。（F16–F17）

**reported — 很适合 survey 的失败证据。** Waymax Table 5 比较 DQN 在 logged agents 和 IDM agents 下训练/评价，观察到对较容易让行的 IDM 训练可使策略利用模拟他车的行为；把该策略换到日志回放环境，碰撞表现恶化。这不是证明所有反应式仿真无用，而是证明行为模型选择会改变策略激励。应同时设置日志回放、反应式 agents、不同响应模型和真实记录的检查，避免生成器/策略共同适应同一种缺陷。来源：L_X08 PDF p.9，L727–763。（F18）

**量化边界。** 如需引用吞吐，论文 Table 2 的 2.86 ms 是 NVIDIA V100、batch 16、多 agent 环境、最多 128 个对象、JIT 编译、含状态更新和所列指标奖励计算的 Step；不能把它写成包含视觉生成的端到端驾驶系统延迟。基线是文中 Intel Xeon W-2135@3.7GHz 配置；不同硬件和 batch 均影响比较。本语料不据此排速度名次。来源：L_X08 PDF p.7，L420–533。（F19）

**reported。** 作者明确指出真实日志初始化并不能保证仿真性能/安全迁移到现实。工程效率、输入真实性和评价有效性是三条不同证据链。来源：L_X08 PDF p.10，L784–790。（F20）

### 4.2 Waymo World Model 是另一条技术线

**reported。** 2026-02-06 官方介绍的 Waymo World Model 以 Genie 3 为基础，经驾驶领域后训练，把广泛视频先验适配为 Waymo 的相机和 lidar 输出；控制接口包括动作、场景布局和语言。该报道还描述从普通视频构造多模态仿真、支持更长 rollout 的高效变体。它适合讨论从通用视频知识到特定传感器几何的迁移。来源：[Waymo World Model](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation/)，D21 L29–39、112–127、192–207。（F21）

**inferred。** 此处泛化面临的关键难题是：视频中合理的世界不一定为特定 lidar 配置提供正确深度/遮挡/返回率；罕见天气的可视化覆盖也不等同于其概率、动力学和风险被校准。没有公开架构细节时，不宜猜测使用了某一蒸馏损失、replay 方法或在线参数更新。Waymax、Waymo World Model 和生产 Driver 不能互相代替证据。

**reported — 新闻的正确作用。** 2026-02-12 第六代 Driver 公告说明多模态传感器及多车辆平台适配需求；当时正文还说明先为员工和访客提供乘坐体验。可据此引出 sensor/embodiment shift 和生产校验需求；不以这一新闻断言当前所有公众部署状态，也不把累计运营里程归因为世界模型或 CL 的效果。来源：[第六代 Driver 公告](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver/)，D24 L21–60；实时官方页结尾的员工/访客范围需与标题共同读取。（F22）

## 5. NVIDIA：用 Cosmos 把长尾失败变成可训练数据

### 5.1 数据生产机制比“生成逼真视频”更值得写

**reported。** Cosmos-Drive 是驾驶域后训练的模型族，Cosmos-Drive-Dreams 是使用这一模型族的 SDG 管线。结构标签或普通视频首先转换为 HDMap 条件视频，语言模型改写天气/光照提示，ControlNet 引导单视角生成，再扩展为多视角，最后以 VLM 筛除明显伪影。相机内外参投影的车道、3D 框和道路结构提供标签对齐；这使生成样本能直接服务感知训练，而不是只有观赏价值。来源：[论文](https://arxiv.org/abs/2506.09042)，D36 PDF pp.2–6、11–14，L101–136、270–322、540–549、625–632；[项目页](https://research.nvidia.com/labs/toronto-ai/cosmos_drive_dreams/)。（F23–F24）

**reported + inferred。** ControlNet 训练冻结驾驶域基础生成器；单视角扩展以干净观测 token 和待去噪 token 联合注意力实现跨视角条件。LiDAR 分支另考虑 range map、扫描角度、运动补偿和模态精度。上述机制说明几何和传感器物理不能仅靠通用图像先验替代。然而冻结底座只能说明某阶段参数被保留，不能直接证明新能力无遗忘，也无法保证下游策略不会遗忘。来源：D36 PDF pp.5–6、9–10，L270–322、476–518。（F24–F25）

### 5.2 证据最强的是下游训练效用；policy learning 需准确命名

**reported。** 论文报告合成数据对 3D 车道/物体检测和驾驶策略学习的效用。后者具体使用前视历史帧预测未来轨迹、无目标/路线条件，以作者不重叠的 RDS-Bench[Policy] 数据集上的 5 s minADE 评价。针对 VRU/急左转的增广实验也在此类离线评价上检查目标情景和整体表现。因此可写“improved offline trajectory prediction”，不能写“reduced real-world collisions”或“improved closed-loop safety”。来源：D36 PDF pp.19–20，L1271–1300、1367–1374。（F26）

**inferred。** 针对弱项挖掘未标注片段、自动标注、生成变体、重训并检查整体集，是持续适配可借鉴的链条。但该实验没有展示按时间顺序更新的多版本系统，也没有历史任务性能矩阵/有界记忆约束。增广后总体指标不降，只是单次训练的数据集权衡证据；它不等同于长期抗灾难性遗忘。（F27）

**reported — 可复现边界。** 官方仓库提供模型权重、工具和数据链接；本地快照固定在 commit `915f79f2e34b5420c654ca9851e466c823409459`，本次没有执行。README 同时记录 2025-10-22 LiDAR 相关脚本与 2025-10-29 World Scenario Rendering 更新，表明代码已超出 2025-06 论文版本；不能把后来的工具变更当作原论文实验配置。论文描述的完整内部训练集也不等于公开子集。来源：[官方仓库](https://github.com/nv-tlabs/Cosmos-Drive-Dreams)，D39 README L15–44、109–120；D36 PDF p.23，L1505–1525。（F29）

### 5.3 不能让质量筛选消灭所需长尾

**inferred。** VLM rejection sampling 侧重连续性和视觉伪影，有可能把真实但罕见的危险形态判为异常，或放过视觉上合理但几何上错误的场景。其 false reject/false accept 应按长尾类型报告；可以用真实事故/接管切片校准筛选器，而不是只计算接受视频比例。自动标注错误也会同时进入条件输入、生成图像和训练监督，形成相互一致但共同错误的样本。原论文报告筛选器和结构条件机制，风险分析及校准方案属于本 survey 的建议，不是作者已报告的失败事实。计算方面，论文自身明确承认扩散生成仍耗时耗资源。（F24、F30）

## 6. Survey 中应展开的技术难题与评价设计

| 实质难题 | 为何这组材料使它具体化 | 建议写成什么研究问题 | 建议证据/实验；均为 recommended |
|---|---|---|---|
| 新域覆盖与旧域保留 | Fleet 数据不断流入；GAIA/Cosmos 可增广弱项，但没有顺序保留表 | 新天气/城市进入后，旧的稀有接管情景会否退化？ | 冻结旧域真实测试集 + 分阶段新域集，按版本给性能矩阵；同时报新域增益、旧域退化及最坏切片 |
| 世界模型和策略同时漂移 | 新生成器可能改变历史评测难度 | 策略变好，还是“考卷”变容易？ | 交叉评估 policy_i × simulator_j；保留旧仿真器、真实日志和种子；固定一组外部于当前训练流程的实车锚点 |
| 合成回放与记忆失真 | world model 可生成历史风格，但不保证罕见关键约束 | 用合成旧域样本替代原始 replay 会遗漏什么？ | 等内存/算力下比较全量重训、真实 replay、合成 replay、混合 replay；审查稀有物体、交通规则及传感器故障 |
| 反事实可识别性 | on-rails 和 reactive 回答不同问题 | 日志外的新动作改变他车反应时，原日志还能作为真值吗？ | 区分固定外部轨迹与交互响应；在有观测支持的干预区域验证，给出离日志距离和失效边界 |
| agent exploitation | Waymax 证明策略可能利用 IDM 让行 | 改善是否依赖某一种响应模型？ | 跨 agent 模型、规则/学习混合群体、保守和主动驾驶者组合；冻结一组不参与训练的行为模型 |
| 几何/模态一致性 | GAIA-4 radar；Waymo camera+lidar；Cosmos lidar range map | 视频看似正确时，速度/深度/遮挡能否同时正确？ | camera 重投影、lidar 深度、radar Doppler、同步误差，以及传感器差异对闭环决策的影响 |
| 可生成长尾与风险覆盖 | 生成罕见天气不代表知道真实发生率 | 能否用合成事件估计实际风险？ | 明确生成分布与部署分布，报告覆盖而不把合成频次当真实发生率；真实暴露量与风险率另行估计 |
| 合成数据的监督有效性 | 控制条件、自动标注和过滤器可能共错 | 标签一致是否等于真值正确？ | 独立几何检查、真实切片人工审核、分类型滤除率/漏检率；评价器与生成器避免共享同一失误源 |
| 效率与长期可用性 | Waymax 快但无传感器；扩散丰富但昂贵 | 有限更新预算下，何时值得重训练生成器？ | 报每次新增能力所需数据/训练/推理费用、吞吐硬件、失败重采样开销；不能跨任务比较裸 FPS |

可采用以下最低限度的 CL 协议：依次引入新城市、天气或传感器配置；每阶段只开放当期训练数据和声明大小的历史缓冲；评价旧域、新域、混合域和固定危险切片；固定策略与仿真器版本并登记两者更新；以真实 held-out 锚点校准仿真排名。比较 full retraining（成本参考上界）、naive fine-tuning、real replay、generated replay 和 hybrid replay。该协议是研究议程，不应伪装为任一家公司的既有实现。

## 7. 可直接改写到英文正文的原创段落

### P1 — 工业迭代与严格 CL 的分界

Industrial world models increasingly support the infrastructure needed for repeated policy improvement. Wayve describes a fleet loop that connects data collection, cloud training, evaluation, and deployment, while its GAIA models provide tools for generating and revisiting driving scenarios. Such infrastructure enables continual iteration, but it does not by itself establish continual learning in the stricter sense of acquiring new capabilities while retaining previously learned behavior under constrained access to historical data. The public sources reviewed here do not provide a longitudinal retention matrix or a controlled comparison of replay and parameter-update strategies. We therefore distinguish the availability of an update pipeline from empirical evidence of knowledge retention. [Wayve Technology](https://wayve.ai/technology/)

中文用途：放在产业案例节开头或持续学习小节的证据标准段；明确“公开资料未给”，避免宣判企业内部能力不存在。对应 F01/F28。

### P2 — MILE 与生成式仿真的功能区别

World models contribute to driving systems in different ways. MILE jointly learns latent dynamics and a driving policy from offline expert demonstrations, using geometric structure to connect visual observations to a compact predictive state. In contrast, GAIA-1 and GAIA-2 emphasize controllable synthesis of driving observations, with GAIA-2 extending the conditioning interface to camera geometry, agents, and scene attributes. These approaches should not be compared solely by visual quality or parameter count: one evaluates a policy supported by learned dynamics, whereas the others primarily evaluate the generation and controllability of candidate experiences. [MILE](https://arxiv.org/abs/2210.07729), [GAIA-1](https://arxiv.org/abs/2309.17080), [GAIA-2](https://arxiv.org/abs/2503.20523)

中文用途：避免把所有 world models 当成统一规划器；与“表征—生成—规划—评估”分类衔接。对应 F03/F06/F07/F08。

### P3 — 固定世界和反应式世界的取舍

Counterfactual evaluation requires an explicit account of what is held fixed. Wayve's GAIA-4 describes closed-loop ego control under either logged behavior of surrounding agents or selectively enabled reactive behavior. The former facilitates comparisons within a recorded traffic evolution, while the latter introduces assumptions about how other road users respond. The distinction matters because a policy can exploit the response model used during training: Waymax reports sensitivity to whether surrounding vehicles follow logged trajectories or an IDM-based model. Accordingly, robust policy evaluation should test across response models and state the support of each counterfactual, rather than treating interactivity as sufficient evidence of real-world validity. [GAIA-4](https://wayve.ai/thinking/gaia-4/), [Waymax](https://arxiv.org/abs/2310.08710)

中文用途：放在闭环评价的批判性讨论；“conservative”必须有假设，不能无条件认作风险上界。对应 F12/F18/F20。

### P4 — 合成数据有效性与闭环有效性

Cosmos-Drive-Dreams offers evidence that world-model-generated data can improve downstream learning. Its pipeline couples structured scene control, environmental variation, multi-view expansion, and automated filtering, allowing existing scenes to produce additional labeled training examples. However, the reported policy-learning experiments evaluate offline trajectory prediction using minADE, not interactive driving outcomes. This distinction is essential when discussing continual adaptation: a gain on an augmented training set may support data efficiency or targeted generalization, yet retention across sequential updates and improvements in closed-loop safety require separate experiments. [Cosmos-Drive-Dreams](https://arxiv.org/abs/2506.09042)

中文用途：在合成 replay 或长尾增广节引用，严格保留任务范围。对应 F23/F26/F27。

### P5 — 多模态生成和传感器演进

Sensor-level world modeling introduces a different validation burden from object-level simulation. Waymax operates on compact object and road representations, whereas Waymo's 2026 world-model announcement describes jointly generated camera and lidar observations derived from a general video-model prior. This transition expands the scope of testing, but it also requires consistency in geometry, occlusion, timing, and sensor-specific responses. For continual deployment across vehicle platforms, a useful evaluation must determine whether a new sensor configuration preserves previously validated behavior, rather than relying on the realism of generated observations alone. [Waymax](https://arxiv.org/abs/2310.08710), [Waymo World Model](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation/)

中文用途：连接 domain shift、embodiment shift 与 regression validation；末句是本 survey 的评价建议。对应 F16/F21/F22。

## 8. 使用约束和还需补的证据

- 不写“GAIA-4/Waymo World Model 已解决持续学习”，应写“提供反事实和闭环回归工具，能够支持持续迭代的评价环节”。
- 不把 MILE recurrent state、GAIA temporal context、Waymax online RL interaction 或 Cosmos frozen backbone 当作抗遗忘证据。
- 不把 Cosmos 的“general driving performance”直接译为实车综合驾驶性能；该段以 RDS-Bench 离线 minADE 定义。
- 不把 GAIA-3 的相对表现相关声明扩写为经过第三方验证的绝对事故风险预测。
- 不把 GAIA-4 的 radar 生成推断为已公开 lidar 生成；也不把 Waymo camera/lidar 推断为已公开 radar/audio 仿真。
- 不将 Wayve Labs、技术页、GAIA 新闻稿对同一功能的重复表述当作多源独立验证。
- 必补信息：明确版本序列、新旧任务/场景划分、更新规则、历史数据可用量、训练预算、遗忘指标、最坏安全切片、生成器版本漂移、真实道路校准及误差条。缺失本身可以构成 survey 的研究议程，不能编造补齐。

结构建议：先用上述角色表解释产业如何把世界模型嵌入学习回路；随后用 Waymax agent exploitation、Cosmos 指标范围、GAIA-4 反事实假设三个具体例子讨论有效性；最后提出同时审计策略和世界模型更新的持续学习协议。新闻用于时间线与工程动机，算法论文用于机制和实验，二者不互相替代。
