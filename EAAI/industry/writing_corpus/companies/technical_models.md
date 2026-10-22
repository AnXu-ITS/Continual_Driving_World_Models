# 小鹏、小米与 World Engine：可追溯技术写作语料

**核查截止：2026-10-16（Asia/Shanghai）。** 本文基于用户已归档的 materials:D01–D07、D19–D20、D31–D32 全文及相关仓库文档，结合当前原论文/官方网页核查。所有结果属于**作者报告**；本文没有运行训练、仿真、benchmark、道路测试或权重验证。下述英文段落为原创改写，可按 claim ID 追溯，不是原文引述。

机器可读条目见 [29条claim](technical_models.claims.json)，当前核查记录见 [20个来源](technical_models.sources.json)。本文件中的 Dxx 均指 **materials:Dxx**，不是 survey 主文献表中可能同名的 Dxx。

## 1. 建议放入 survey 的中心论点

当前材料支持的最有价值叙事，是**世界模型如何改善“发现失败—构造经验—更新策略—评估回归”的工程链条，以及哪些环节仍不足以构成稳定持续学习**。用“企业都有世界模型，所以都具备持续学习”串联材料，会掩盖几种完全不同的更新对象。

| 系统 | 核心输入 → 输出 | 实际发生更新的对象 | 已公开证据 | survey定位 |
|---|---|---|---|---|
| X-Foresight | 多摄历史、指令、自车状态 → 即时动作、BEV、未来相机tokens，再渲染未来图像 | 离线LDM参数；后续renderer适配参数 | 内部同规模对照、课程/采样消融、短期渲染指标 | 世界预测监督如何塑造当前策略 |
| X-World | 多摄历史、动作、可选主体/道路/文本条件 → 多摄未来视频 | 离线生成器及蒸馏后的因果生成器；运行时KV状态 | 生成与可控性例子、24秒rollout、RL应用描述 | 可编辑学习/评测环境 |
| X-Cache | 当前DiT状态及条件 → 重算或复用残差 | 运行时残差cache、KV、EMA门限；不更新模型权重 | 单硬件、13条约22秒片段的速度与保真度 | 学习基础设施的计算效率与持久状态污染 |
| Xiaomi JointWM | 新观测与场景cache → 扩展4D Gaussian；渲染先验 → 条件生成 | 离线WorldRec/WorldGen参数；在线场景tokens与几何状态 | 重建与生成benchmark；联合模型一致性图示 | 显式空间记忆与生成模型耦合 |
| World Engine | 当前policy在真实日志中的失败 → 场景重建、交互变体 → policy后训练 | 驾驶policy；公开RLFT配置包含planning-head LoRA | 公共基准单轮收益、common回测、产业HIL/小规模路测；多轮不稳定披露 | 最接近持续改进闭环，但仍有直接稳定性障碍 |

**分析推断（T028）：** 应把“state adaptation / world-model adaptation / policy adaptation / release governance”分开。缓存增长不是网络知识增长，视频流式生成不是在线梯度更新，预训练后的多阶段训练不是多轮任务流，单次RL提升也不是对历史技能的长期保持。

## 2. 小鹏：三个模块回答三个不同问题

### 2.1 X-Foresight：让未来预测成为策略的训练信号

**作者报告的机制（T002–T004）。** X-Foresight 的 Large Drive Model（LDM）在统一token序列中接受多摄观测、导航语言与自车状态，同时学习动作、未来相机表征和辅助BEV。其关键不是单纯“增加一个视频生成器”，而是改变监督的时间结构：1秒chunk内部保留稠密运动信息，chunk之间逐步加大到3秒stride，使模型必须预测语义上变化更大的未来；动作输出仍保持即时控制所需的时间密度。相机latent用L2监督，动作使用L1，BEV作为结构约束，减少只靠视觉纹理拟合的倾向。半因果block sparse attention保留chunk内双向交互、限制跨chunk依赖，并将头分组降低长序列计算量。[D02 PDF pp5–9，全文461–622行](https://arxiv.org/abs/2605.24892v4)

Temporal Importance Sampling 把横纵向峰值加速度在近未来、中期与近期历史三个窗口聚合，对候选chunk温度采样。因此它是**对预算如何分配给机动变化的明确算法**，不是没有定义的“自动发现长尾”。其优势在于简单、可规模化且容易从车辆轨迹获得监督；**分析推断**是它可能对平缓运动中的遮挡危险、静止障碍、低速语义误判敏感性不足。survey应问“哪些失败会被采样代理漏掉”，而不只强调挖掘效率。[D02 PDF p7，479–524行](https://arxiv.org/abs/2605.24892v4)

训练分三阶段：LDM先学习联合目标；renderer独立适配；最终冻结LDM，只把renderer从真值动作条件改为LDM预测的camera tokens。renderer刻意不接收动作tokens，避免低熵动作条件成为绕过预测表征的捷径。这个设计有助于把几何/动作含义压进LDM latent，也使“视觉是否表达了动作意图”可以被检查。但renderer本身具有生成先验，其漂亮画面不能替代latent正确性的验证；作者为此另训练轻量Camera Latent Decoder检查表征。[D02 PDF pp9–11,14–15，638–768、1030–1099行](https://arxiv.org/abs/2605.24892v4)

**实质批判。**

1. 这里“causal”首先体现为时间因果mask、动作条件和预测顺序；使用观测轨迹回归未来，并不自动识别干预因果。需要固定背景下改变动作、观察后果的反事实检验，才有更强行动因果证据。
2. renderer受同一LDM latent控制、生成图像又回送LDM，可能形成内部自洽但物理上错误的反馈。动作轨迹叠加在自身生成图像上是对齐诊断，不能视为独立世界真值。
3. 冻结LDM并微调renderer防止该阶段直接改变policy，但这不回答新城市、新交通规则到来时LDM如何更新而不遗忘；更新负担也可能被推给renderer，造成世界状态和策略知识的不一致。
4. 文中的CL是 **curriculum learning**，不能在survey表中直接记作 **continual learning**。

**可引用结果（T005–T006）。**

| 实验 | 作者报告 | 基线/协议 | 限制 |
|---|---|---|---|
| 1024 GPU production-scale对照 | 碰撞fail-rate 0.228%→0.191%；横向ADE 0.1675→0.1567m | 同训练规模；完整H=21、CLEF、TIS | 所有模型single forward step评估；不是自然道路事故率 |
| H延长 | H=1→21使Safety比例1→0.9481 | 同架构/数据/128 GPU/训练steps | Comfort在H=21变为1.0416，说明长时监督有多目标代价 |
| 加入TIS | CLEF碰撞0.230%→TIS 0.216% | 从H=6 checkpoint继续、128 GPU | 代理覆盖偏差未用独立风险类型漏检率检验 |
| renderer | 1秒FID/FVD 1.51/11.28；6秒2.84/29.52 | 7摄、4Hz；真值参考来自200k随机测试clips | 图像分布相似不等于危险事件概率校准 |
| 训练注意力 | 24.50→15.40秒/step，1.59× | FA2标准causal mask与BSA自定义mask | 算子和mask一起变化；不是单纯硬件提速 |

碰撞下降的**16.2%是相对量**，绝对量为0.037个百分点。CCES按各指标相对H=1参考的比值聚合，Total为四类之和；不要把3.8296→3.6535解释成碰撞率下降。[D02 PDF pp12–16，803–1155行](https://arxiv.org/abs/2605.24892v4)

另有一处应避免照抄：D02 p17把Table5的latent-decoder基线数写成renderer“减少量”；写作采用Table5的原始数值即可。

### 2.2 X-World：可编辑仿真器如何生成训练经验

**作者报告的机制（T007–T009）。** X-World从WAN2.2 5B类latent video结构出发，使用16倍空间、4倍时间压缩的3D causal VAE；在DiT中交替进行视角和时间attention。速度、曲率、roll、pitch经symlog/Fourier特征编码，用adaLN注入；动态主体与静态道路经类别/坐标编码走独立cross-attention，文本保留为外观条件，camera内外参经加性嵌入进入模型。分离条件路径的意义是把动作、交通参与者、路网和外观变成可分别控制的干预轴。[D03 PDF pp5–6，258–379行](https://arxiv.org/abs/2603.19979v2)

初阶段为双向短片生成；后阶段转为chunk causal、4-step生成，并在自身生成历史上做self-forcing/DMD。这样既压缩采样成本，也将训练暴露到自身误差造成的条件分布。FIFO rolling KV控制内存增长。**这解决的是生成器exposure bias和长rollout误差，不是已学旧任务的参数遗忘。** 作者还明确区分：L=0的C2V没有当前观测，不严格构成状态转移世界模型，只是受控合成的副产物。[D03 PDF pp7–9，380–530行](https://arxiv.org/abs/2603.19979v2)

论文展示绕过停放车辆、插入遮挡骑行者后制动等案例，说明编辑接口可以支持反事实policy测试；但没有提供严格的RL更新前后综合表、跨版本回归曲线或跨国家规则迁移结果。文本改成Germany/China或改变天气，检验的是外观条件控制，不能直接说明让行规则、标志意义或左侧通行政策已经正确迁移。[D03 PDF pp10–13，545–681行](https://arxiv.org/abs/2603.19979v2)

**survey中值得展开的难题：** 自由生成周围主体能提供多样性，但可能牺牲交通反应真实性；强制输入主体轨迹提高重现性，却可能弱化真正的interactive response。应分别评估“given-scene control adherence”和“learned-agent response validity”。否则，一个会跟随外部指定轨迹的生成器容易被误写成已经学会多主体交互规律。

### 2.3 X-Cache：计算更便宜，但缓存污染会跨时间放大

**机制（T010–T012）。** 当去噪已压到4步，跨去噪步的冗余不足，X-Cache改为重用相邻生成chunk中相同block/去噪位置的残差。门控结合结构采样指纹的余弦相似度与局部最大偏差，额外加入全局均值和动作条件；EMA允许阈值随运行上下文调整。关键保护是写入持久KV的chunk必须完整计算，以免近似残差污染以后所有步骤的注意力记忆。[D04 PDF pp4–7，191–405行](https://arxiv.org/abs/2604.20289v2)

其13条内部片段包含7城市、3高速、3掉头，每条约22秒；动作按日志逐chunk提供。作者报告2.65–2.70× **DiT部分**加速，七摄PSNR约51–55dB。排除了VAE、加载、传输和后处理，因此不能据此宣称整套世界模型或RL训练都提速2.7倍。移除KV保护的单片段消融中PSNR约53.4→21.5dB，显示“持久记忆写入质量”比普通临时中间结果近似更关键。[D04 PDF pp7–8,11–12](https://arxiv.org/abs/2604.20289v2)

**可写的算法问题：** 稀疏指纹可能错过局部新物体；动态/道路/text条件不是全部直接进入指纹，依赖anchor与级联传播变化；域移可能改变相似度分布，使EMA自适应滞后。论文明确尚未验证夜间、恶劣天气、更长时域等。因此应在相同rollout预算下报告“有效安全场景数/秒”，而非仅报告帧级保真度或block skip率。

**复现注意：** 方法章节称默认step0全算、阈值floor=0.95；Table3却使用step0 off、floor=0.97。2026-10-16当前HTML也存在该冲突。机制和指定配置结果可以引用，默认实现不可视为已统一。项目页D07本次web访问失败，原论文可读；本地D07为2026-10-14冻结快照。

## 3. 小米：几何记忆与生成先验的组合

### 3.1 从逐像素Gaussian到共享场景tokens

**作者报告（T013、T016）。** WorldRec以稀疏3D queries为空间索引，投影到多视角、多尺度图像特征，通过可见性/质量权重融合跨视角与时间证据；MLP输出Gaussian位置偏移、RGB、透明度、尺度、旋转，并通过可微渲染的像素与感知loss训练。相比每帧独立预测再堆叠Gaussian，共享查询把多个观测绑定到同一场景位置，目标是减少重影和冗余。[D31 PDF pp5–6，249–312行](https://arxiv.org/abs/2605.18137v5)

Table2的Waymo PSNR/SSIM为28.48/0.861，DGGT为27.41/0.846；nuScenes zero-shot为26.54/0.821，fine-tuning后27.50/0.826。此处适合论述**跨数据集泛化与适配**，但nuScenes微调后没有对Waymo回测，不能用来证明跨域持续学习保持。约10秒完成10秒clip重建与约4小时逐场景优化的比较，说明方法意图是摊薄场景构建成本，但硬件/完整预算可比性不足，不宜推为通用固定倍率。[D31 PDF p11，563–649行](https://arxiv.org/abs/2605.18137v5)

### 3.2 WorldGen中的三阶段各解决什么

**作者报告（T014）。** 双向预训练获取视频先验，teacher forcing完成因果mask适配，ODE蒸馏将约50步减少到4步，DMD用自生成历史降低暴露偏差。Ego trajectory、camera内外参、layout和文本共同提供条件。这个分工很适合survey：**生成先验、计算压缩和rollout分布匹配是三个目标，不能用同一个“持续学习”概念替代。**[D31 PDF pp6–9，313–509行](https://arxiv.org/abs/2605.18137v5)

WorldGen在nuScenes表中为FID7.04/FVD64.97、81帧；Epona为7.5/82.8、16帧。表中比较并非相同视频长度，不能脱离样本数、提取器和窗口设置宣称普适质量优势。H20上的0.19秒/帧（单视角）或0.46秒/帧（三视角）是推理时耗；演示视频标称10/30Hz是视频时间采样。**0.19秒/帧约等于5.26fps，不等于30fps实时生成。**[D31 PDF p15，675–759行](https://arxiv.org/abs/2605.18137v5)

### 3.3 JointWM的增量性应如何表述

**作者报告（T015）。** 新观测tokens与缓存scene tokens通过cross-attention融合，从而更新既有Gaussian并扩展未观测区域。随后按目标ego位姿渲染部分RGB先验，将其作为WorldGen额外条件；还用重建场景在held-out target poses上的部分渲染专门微调生成器，让它兼顾已有几何和缺失区域补全。[D31 PDF pp10–11，526–632行](https://arxiv.org/abs/2605.18137v5)

**分析推断：** 这里最有研究价值的是“证据绑定的外部场景记忆”：真实观测锚定已见区域，生成模型扩展未见区域。但持续变化环境会提出更困难的问题：施工拆除后如何撤销旧几何，动态主体残留如何清除，回环观测冲突如何融合，生成内容能否写回同一记忆，以及必须保留怎样的真实/生成来源标签。原报告主要展示联合模型的时序、跨视角与重复生成一致性，没有对这些长期记忆冲突或下游policy保持提供定量验证。

**survey建议：** 把JointWM列为**incremental scene-state maintenance**案例；只有在证明学习参数按新域顺序更新并对旧域回测之后，才升级为parameter-level continual learning。长期视觉稳定与长期知识保持分别需要不同测试。

## 4. World Engine：最有讨论价值的是正结果与负结果同时出现

### 4.1 学习闭环是真实机制，但当前主要是单轮

World Engine是OpenDriveLab研究合作框架，产业验证涉及Huawei ADS和AITO M9开发模式，不应并入小鹏或小米的部署能力。其机制是：基础policy在真实日志上作非反应式box/map rollout找碰撞/越界失败；3DGS重建失败片段；条件扩散行为模型生成多主体轨迹，以goal constraints和采样引导控制交互；再用真实/合成混合经验和行为正则RL更新policy。随机性负责多样性，目标条件负责场景覆盖，奖励决定希望强化哪种驾驶行为。[D19 PDF pp4–5,8–10，175–267、430–549行](https://arxiv.org/abs/2606.19836v1)

**保留机制（T019）。** 论文目标有相对预训练policy的KL惩罚，真实日志混合维持common覆盖，课程权重限制稀有噪声样本的影响；产业设置是100万合成clips与500万common clips。与只说“闭环自学习”相比，KL参照对象、replay比例、hard-case loss分配都是可审计的技术点。但固定参考会抑制必要新行为，滚动参考又可能累积漂移，因此不能把正则项存在当作遗忘已解决。[D19 PDF pp5,9–11,29](https://arxiv.org/abs/2606.19836v1)

**公开实现文档进一步细化更新对象（T025）。** D20的config guide写明冻结image backbone/neck/BN/BEV encoder，planning transformer decoder使用rank16 LoRA；保留IL loss，而hard_case_no_imi会将失败样本IL项置零，让这些样本主要接受RL信号。文档同时承认PG与entropy loss权重对数据分布敏感，默认值尚不是完全稳定配置。这里应写“公开配置文档披露”，不能无证据外推所有工业训练都采用同一配置。[配置文档](https://github.com/OpenDriveLab/WorldEngine/blob/main/docs/config_guide.md)，本地95–146、173–181行。

### 4.2 同一表里读出安全、保持与进度的冲突

下表依据D19 Table1的**表格值**与D20 README；论文附近段落有个别末位舍入差异。本基准使用288个失败倾向test场景，每个闭环窗口4秒；common为标准navtest的开环PDMS，rare为失败子集。

| 方法 | common开环PDMS | rare开环PDMS | rare闭环SR(%) | rare闭环EP | rare闭环PDMS* |
|---|---:|---:|---:|---:|---:|
| base | 85.64 | 47.14 | 73.66 | 46.71 | 60.98 |
| 真实rare logs的监督微调 | 87.50 | 52.55 | 74.51 | 47.59 | 61.87 |
| common logs后训练 | 87.69 | 49.36 | 69.63 | 51.02 | 60.21 |
| rare logs后训练 | 88.51 | 59.20 | 73.35 | 51.86 | 62.78 |
| rare synthetic replay后训练 | 82.61 | 62.69 | 87.20 | 32.49 | 63.22 |
| rare rollout，不含BWM | 88.53 | 61.88 | 77.96 | 56.74 | 67.33 |
| 完整World Engine | 88.95 | 59.83 | 88.89 | 47.66 | 70.12 |

来源：[D19 PDF pp10–11,14](https://arxiv.org/abs/2606.19836v1)，本地555–573、594–607、737–806行；[D20 README](https://github.com/OpenDriveLab/WorldEngine)，本地68–93行。

**可以展开三层分析（T020–T021）：**

- **闭环经验比开环拟合更有区分力。** rare logs使rare开环PDMS从47.14提高到59.20，但rare闭环SR没有改善；不能以轨迹拟合或开环分数替代交互安全。
- **单一“成功”可能掩盖行为收缩。** synthetic replay使SR上升，却使common PDMS降低3.03点、EP降低14.22点；较少碰撞可能伴随退化的前进能力或旧分布表现。
- **完整pipeline仍不是各指标同时最优。** 它的EP=47.66低于无BWM消融的56.74；因此“最佳”应限定为文中rare闭环SR/PDMS*，不能写成所有驾驶质量全面占优。BWM可能改变所学风险—进度权衡，需要按场景拆解。

### 4.3 对持续学习最关键的负证据

**作者明确报告（T022）：主要结果验证的是一轮post-training；58.3M模型在多轮post-training时倾向于出现policy不稳定。** 作者认为模型可能无法吸收修正而不干扰已有行为，但把容量/正则化改进作为开放问题，而不是已经证明的解决方案。[D19 PDF pp16,18，891–894、938–947行；当前HTML Section5也已核查](https://arxiv.org/html/2606.19836v1)

这应成为survey论证的转折：工业学习闭环的部件齐全，不代表反复运行该闭环会持续单调提高系统质量。值得研究的是新失败采样造成的分布集中、固定reference约束、replay覆盖、adapter容量与老技能干扰之间的关系。需要逐轮学习曲线和旧任务矩阵才能区分“新任务还没学会”“reward优化失败”“仿真偏差”“旧知识遗忘”，不能把所有不稳定都直接命名为catastrophic forgetting。

### 4.4 产业证据强在哪里、不能推到哪里

作者报告约60小时、约3000公里**等价**的HIL仿真；643个rare cut-in用例碰撞下降45.5%，1206个rare interaction中行人/骑行者碰撞下降15.8%；10986个common用例的dynamic/static碰撞也降低。另有上海三次、合计约200公里路测，post-trained模型零接管，baseline有一次安全关键干预。[D19 PDF pp11,13,16，579–593、704–732、878–889行](https://arxiv.org/abs/2606.19836v1)

这比纯图像质量更接近真实驾驶效用，但200公里和一例基线事件不足以估计稳定事故率；不同真实交通交互也不是严格重复试验，作者承认无法穷尽路线级训练去重。survey应区分公共仿真、产业HIL、真实道路三层；不要把3000公里写成道路测试，也不要把开发模式验证写成用户车队已持续自更新。

“相当于10倍数据”的说法来自12k–103k预训练规模趋势的**外推**；实测是约50k基础模型经后训练超过约103k预训练baseline。仿真构建/合成/RL也消耗算力，不能将其写成已测总成本下降十倍。[D19 PDF p11，608–621行](https://arxiv.org/abs/2606.19836v1)

### 4.5 可复现资源不等于已经复现

D20归档了commit **3eded7e8ac64e5bed817860765089b5914ab698f**。当前README称2026-09-15发布stable checkpoints；config/algorithm/simulation docs说明失败挖掘、rollout导出和RLFT工作流。但installation仍将BWM标为coming soon，测试R模式明确是IDM，NR是日志回放。因此“BWM用于训练变体扩增”和“闭环评测中的周围车辆由谁驱动”必须分别说明。[Installation](https://github.com/OpenDriveLab/WorldEngine/blob/main/docs/installation.md)，[SimEngine](https://github.com/OpenDriveLab/WorldEngine/blob/main/docs/simengine_usage.md)

README补充的HydraMDP表有可用的跨planner线索：common PDMS93.86→93.89、rare SR75.15→81.63、PDMS*68.69→74.49。但README称来自paper TableS1，而冻结D19 PDF TableS1是p29奖励gate；应以“仓库补充作者报告”单列，不能混作主论文已定位表格。当前sources.json已记录此差异。

## 5. 如何组织 survey 讨论与研究议程

### 5.1 按问题递进，而不是逐家宣传材料串联

建议放在“Industrial world models as learning infrastructure”或已有工业应用小节，按如下顺序讨论：

1. **学习信号从哪里来：** X-Foresight的未来监督与机动加速度采样，对照World Engine的当前policy失败发现。前者在现有数据中重新分配监督，后者用policy失效定义合成目标。
2. **经验怎样扩增：** X-World的动作/主体/道路/外观控制、JointWM的几何锚定生成、World Engine的行为扩散与3DGS重建。比较可控性、视觉可信度、周围主体反应和未见区域支持。
3. **到底更新什么：** renderer、world model、policy adapter、scene tokens、runtime cache分栏。将训练/推理/发布频率分别记录。
4. **改进如何验证：** 世界模型分布指标 → counterfactual fidelity → 当前policy闭环收益 → common/历史域回归 → 多轮稳定性。World Engine的负结果应与正结果同段出现。
5. **规模化瓶颈转移到哪里：** X-Cache显示去噪成本能降低，但也引入cache污染与域移敏感性；JointWM降低重建成本却需要管理几何记忆；后训练减少真实rare-data需求却增大合成分布和reward偏差的影响。

### 5.2 推荐的最小持续学习证据包（本文建议，未执行）

| 问题 | 最小设计 | 为什么这些材料要求它 |
|---|---|---|
| 新域是否真正学会 | 按月份/地区/天气/道路结构顺序引入数据；冻结测试时点 | 静态数据集fine-tuning不等于时间持续学习 |
| 旧能力是否保持 | 每轮更新后回测所有历史域；报告平均与最坏域退化 | World Engine单轮common改善与多轮不稳定并存 |
| 收益来自何处 | 固定policy换world model；固定world model换policy；独立环境交叉评测 | 排除共同生成/策略偏差和内部自洽 |
| 合成样本是否有价值 | 同预算real replay、synthetic replay、reactive rollout、BWM增强四种对照 | Table1显示replay与interactive experience效果不同 |
| 风险是否只是更保守 | 碰撞/SR联报progress、comfort、rule compliance与干预类型 | synthetic replay的SR上升伴随EP下降 |
| 记忆是否可信 | 新旧观测冲突、施工变更、回环、遮挡主体、生成内容溯源测试 | JointWM场景融合没有等价的长期知识保持证明 |
| 计算是否值得 | 每轮总GPU/PPU小时、重建/生成/更新/验证成本与有效失败修复数 | DiT加速不等于端到端学习效率 |
| 多轮是否可维护 | 发布gate、版本化回归集、回滚条件、策略/仿真器同步版本 | 单轮改善不能保证反复更新稳定 |

对高为好的score，持续学习矩阵可定义为R[t,j]：第t轮模型在第j个历史域的表现；新域收益与历史域相对其最佳历史分数的下降应并报。安全事件还应单独报告计数、暴露量和不确定性。不要用一个加权总分吞掉罕见但严重的旧域回归。

## 6. 可直接改写进入英文 survey 的段落

### 6.1 工业系统的角色分层（T001、T007–T011、T028）

Industrial world models support learning through several distinct mechanisms. In the XPENG materials, X-World provides an action-conditioned environment for scenario editing and simulated interaction, X-Foresight introduces future-state supervision into a driving policy, and X-Cache reduces the computational cost of the denoising backbone. These roles should be evaluated separately: simulator controllability, policy improvement, and inference efficiency require different evidence. A streaming simulator or an adaptive cache can enable more frequent experiments, but neither establishes that a deployed policy retains earlier competencies after successive updates.

**中文解释：** 用于工业小节开头，先建立三个模块的因果角色。证据见D01 44–51行；D03 pp5–9；D04 pp7–12。

### 6.2 X-Foresight的技术贡献与保持边界（T002–T006）

X-Foresight illustrates how predictive supervision can shape a driving policy without requiring a full visual rollout for every reported planning evaluation. Its chunk-based training preserves short-range motion cues while increasing the separation between supervised visual futures, and acceleration-based sampling concentrates learning on pronounced manoeuvres. The authors report improved collision-related and trajectory metrics against a baseline trained at the same production scale. However, these comparisons concern the quality of a trained model; they do not measure retention across a sequence of new driving domains. Moreover, acceleration-based importance is a proxy for safety relevance, whose coverage of low-motion hazards remains to be established.

**中文解释：** 适合“world modeling作为policy learning signal”；保留same-scale和single-step评估语境，不把作者的causal wording直接提升为因果识别。证据D02 pp7,12–13。

### 6.3 小米显式记忆的准确表述（T013–T017）

Xiaomi's Joint World Model couples a sparse Gaussian scene representation with conditional video generation. Newly observed tokens are fused with cached scene tokens, while rendered geometric priors constrain the generator in regions supported by reconstruction. This provides a concrete mechanism for maintaining scene state during extended rollouts. The relevant distinction is between accumulating spatial evidence and updating transferable model parameters: the reported incremental reconstruction does not by itself demonstrate continual policy learning. Future evaluation should therefore separate scene-memory consistency, cross-domain adaptation, and retention of previously acquired driving behaviours.

**中文解释：** 可用于memory小节；把可增长场景表征与跨任务知识保持明确分开。证据D31 pp5–11。

### 6.4 World Engine单轮提升与多轮困难（T019–T022）

World Engine provides a more direct connection between failure discovery and policy adaptation by reconstructing failure-prone logs, augmenting interactions, and applying reinforcement post-training. Its reported gains on rare closed-loop scenarios are accompanied by common-case evaluation, making the adaptation–retention trade-off partially observable. Nevertheless, the paper validates its main pipeline for a single post-training round and reports instability when the 58.3-million-parameter model undergoes multiple rounds. This observation highlights a central gap between an operational improvement loop and a stable continual learner: repeatedly correcting newly discovered failures can interfere with earlier behaviours even when a single update is beneficial.

**中文解释：** 建议作为持续学习讨论核心段落；“instability”保留作者术语，不虚构标准forgetting分数。证据D19 pp14,16,18。

### 6.5 指标和合成经验的权衡（T020–T021）

The World Engine ablations show why collision avoidance alone is insufficient for assessing adaptation. Post-training on rare synthetic replays increases closed-loop success but reduces common-case performance and ego progress. Interactive rollouts and behaviour-model augmentation alter this trade-off, and the full pipeline achieves the strongest reported rare-case success and closed-loop PDM score, although it does not maximize every individual metric. A survey should therefore evaluate synthetic experience by its downstream effects on safety, progress, and historical-domain performance, rather than by visual realism or the number of generated scenarios alone.

**中文解释：** 用于评价方法小节；说明生成质量与学习效用之间必须有policy层证据。证据D19 Table1，D20 README 80–93行。

### 6.6 推理效率与持续学习预算（T010–T012、T029）

Inference acceleration can increase the volume of simulated experience available under a fixed budget, but the benefit depends on where computation is saved and how approximation errors propagate. X-Cache reports substantial acceleration of the DiT backbone through cross-chunk residual reuse, while protecting updates to persistent key–value memory. Its evaluation excludes several other simulation costs and covers short internal rollouts. For continual-learning systems, the more informative target is the cost of a validated safety improvement, including scenario construction, policy updating, and regression testing, together with the robustness of the accelerator under distribution shift.

**中文解释：** 适合工程挑战/效率小节；将“更快生成”关联到“单位预算有效修复”，而非将2.7×直接乘到整个RL过程。

## 7. 引用与核查索引

| ID | 本地定位重点 | 官方来源与当前版本 |
|---|---|---|
| materials:D01 | fulltext 44–60行 | [XPENG新闻，2026-06-03](https://www.xpeng.com/pressroom/news/019e95aed2899e8226228a028d650112) |
| materials:D02 | PDF pp5–17 | [X-Foresight v4，2026-07-07](https://arxiv.org/abs/2605.24892v4) |
| materials:D03 | PDF pp5–13 | [X-World v2，2026-03-31](https://arxiv.org/abs/2603.19979v2) |
| materials:D04 | PDF pp4–12 | [X-Cache v2，2026-05-05](https://arxiv.org/abs/2604.20289v2) |
| materials:D05 | fulltext / demos/results | [X-Foresight项目页](https://x-foresight-1.github.io/en/) |
| materials:D06 | fulltext / demos | [X-World项目页](https://x-world-1.github.io/) |
| materials:D07 | 2026-10-14本地冻结页 | [X-Cache英文页](https://x-cache-1.github.io/en/)，本次web未成功获取 |
| materials:D19 | PDF pp4–18,29–33 | [World Engine v1，2026-06-18](https://arxiv.org/abs/2606.19836v1) |
| materials:D20 | pinned README及docs | [WorldEngine仓库](https://github.com/OpenDriveLab/WorldEngine) |
| materials:D31 | PDF pp5–18 | [Xiaomi JointWM v5，2026-05-27](https://arxiv.org/abs/2605.18137v5) |
| materials:D32 | fulltext 68–113,174–272行 | [JointWM项目页，May2026](https://jointwm.github.io/) |

完整本地路径以工作区根目录 C:/Users/xuan1/Desktop/continental_WM_AD/ 为前缀；每条claim的local_locators提供文件与行/页定位。引用时优先论文机制与原始表格，官方新闻用于产品关系/发布时间，项目页用于演示与发布说明，repository用于实现披露；这些均属于作者或企业的一手材料，不是第三方独立实验验证。

