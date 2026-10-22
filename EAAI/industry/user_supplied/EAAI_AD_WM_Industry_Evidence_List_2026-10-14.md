# EAAI 综述研究底账：车企与自动驾驶公司 World Model 资料清单

**版本**：2026-10-14，公开网页核验版。  
**文章核心**：Continual Learning for World Models in Autonomous Driving。  
**使用目的**：为 Deployment Landscape、Transferable Mechanisms、Post-update Verification 三部分建立产业证据。  
**重要边界**：车企产品名称中的 World Model 不一定对应明确公开的生成式/动作条件模型；量产推送不是车端自主梯度更新；公开源代码项目不一定等于量产源码。以下“未检索到”仅说明此轮未验证到公开资料，不是不存在的证明。

## A. 证据编码与纳入规则

- **P（产品）**：OEM、供应商或监管披露有量产/道路测试。其技术性能通常属于公司披露，需标明。
- **M（方法）**：有可阅读的原论文/技术报告，能追踪模型接口、训练信号与评价。
- **O（开放）**：具体匹配的代码、模型/权重或可重建平台已公开；只提供演示视频或项目页不算开源。
- **C（持续性）**：公开存在多个版本更新、持续/增量训练、历史知识保持的直接证据。**OTA 多版本只能支持“版本发布”，不能自动支持“车端在线持续学习”**。
- **V（验证）**：更新后跨旧场景独立保持、闭环决策、时间成本、回滚/验收的可核验结果。仿真测得与道路实测分开列。

所有系统至少问：**真正更新的是什么**（WM / 策略 / 世界模拟器 / 离线数据引擎）、**部署在何处**（车端/云端）、**发布是否持续**、**如何核实新旧能力**。不存在某一项公开证据时写 `not publicly established`。

## B. 一级核心：车端 WM／世界预测架构与真实产品

### B1｜小鹏 XPENG：X-Foresight / VLA 2.0（高优先级）

- **类型**：车端联合未来预测/动作架构；同时有云端生成式模拟器 X-World。两者不可混称。
- **先读官方**：[XPENG CVPR 2026 技术与量产声明](https://www.xpeng.com/pressroom/news/019e95aed2899e8226228a028d650112)（2026-06-03）；声明 X-Foresight 集成进 VLA 2.0，X-World 进入闭环仿真/在线 RL/合成数据流程。
- **核心论文 M**：[X-Foresight: A Joint Vision-Action Causal Forecasting Network via Predictive World Modeling](https://arxiv.org/abs/2605.24892)（2026，技术报告）。重点提取：联合预测字段、视觉与动作输出、长时域 chunk/课程、训练与推理接口。
- **配套论文 M**：[X-World: Controllable Ego-Centric Multi-Camera World Models for Scalable End-to-End Driving](https://arxiv.org/abs/2603.19979)（2026）；[X-Cache: Cross-Chunk Block Caching for Few-Step Autoregressive World Models Inference](https://arxiv.org/abs/2604.20289)（2026）。
- **项目**：[X-Foresight 项目](https://x-foresight-1.github.io/en/)；[X-World 项目](https://x-world-1.github.io/)；[X-Cache 项目](https://x-cache-1.github.io/en/)。本次未核实到量产完整端到端算法权重或可复现源代码。
- **与你文章的联系**：部署时的预测—动作耦合；在线 RL 数据引擎 vs 车端 WM；长时域与实时性；更新后旧场景预测与决策是否同步保持。
- **不能写**：X-World 整个多视角扩散视频生成器已量产车端实时执行；官方未公开持续 WM 参数更新时，不能推断其存在。

### B2｜蔚来 NIO：NIO World Model / NWM（高优先级）

- **类型**：品牌明确命名的车端智能驾驶 WM 架构，具有连续产品版本发布的官方时间线。
- **产品 P**：[NIO 2025 Q1 财报](https://ir.nio.com/news-releases/news-release-details/nio-inc-reports-unaudited-first-quarter-2025-financial-results)：2025-05 宣布 NWM 向部分车型逐步推送；[官方车型公告](https://www.nio.com/news/20250525001)：NT.Cedar S 与 NWM 驾驶/泊车。
- **版本 C（谨慎）**：[NIO 2026-01 更新](https://ir.nio.com/news-releases/news-release-details/nio-inc-provides-january-2026-delivery-update)；[NIO 2026-06 更新](https://ir.nio.com/zh-hant/news-releases/news-release-details/nio-inc-provides-june-and-second-quarter-2026-delivery-update/)：公开称多车辆群同步推送新版本，增加 world model、SFT、closed-loop RL 训练阶段。
- **补充**：[NIO 2025 Annual Report PDF](https://ir.nio.com/static-files/0b22de32-5bdd-4fa7-84c5-2203ef6d1327)（发行人官方披露）。
- **方法/开源**：本次未核实与所述量产 NWM 严格对应的公开完整实现/权重/独立方法论文。不要把 Meta 的 `Navigation World Models (NWM)` 错认作蔚来 NWM。
- **与你文章的联系**：**OTA 迭代 vs 车端持续学习**的典型对照；跨车辆芯片版本部署、旧场景独立验证、升级批准/回滚所需证据。
- **不能写**：46 万/70 万辆 OTA 就证明每辆车在行驶中会持续更新 WM 参数。

### B3｜Momenta：R7 World Model（高优先级）

- **类型**：自动驾驶技术供应商的量产 WM 品牌；公开描述涉及物理、运动因果与交互预测。
- **官方技术 P**：[Momenta 技术路线与 R7](https://momenta.cn/technology.html)；[2026-04 R7 量产声明](https://www.momenta.cn/article/476.html)；[2026-09 凯迪拉克 XT5 PHEV 搭载](https://www.momenta.cn/article/609.html)。
- **车型关联**：[ID. ERA 9X R7 公告](https://www.momenta.ai/article/424.html)（发布计划须与实际上车时间区分）。
- **方法/开源**：本次未核验到 **R7 完整网络、训练协议、权重、独立可运行实现**的官方论文/源码；优先按产品披露研究。
- **与你文章的联系**：从“可预测物理交互”产品声明提出可测试的指标：条件相同下模型跨版本的动作后果一致性、历史交互保持、与规划器的关系。
- **不能写**：企业对因果理解/性能的市场宣传是独立因果实验或持续学习评估。

### B4｜华为：ADS 4/5 的 WEWA（高优先级）

- **类型**：**云端 World Engine + 车端 World Action Model** 的分层架构。World Action Model 不是默认等于车端生成式 WM。
- **官方 P**：[华为 2025-04 ADS 4/WEWA 技术发布](https://auto.huawei.com/cn/news/2025/huawei-qiankun-intelligent-technology-launch)；[ADS 5 官方 WEWA 2.0](https://auto.huawei.com/en/ads)。
- **相关学术 M**：[World Engine: Towards the Era of Post-Training for Autonomous Driving](https://arxiv.org/abs/2606.19836)（2026）。研究长尾采掘、交互仿真、RL 后训练、量产规模系统验证。
- **相关开源 O**：[OpenDriveLab/WorldEngine](https://github.com/OpenDriveLab/WorldEngine)（Apache-2.0 的研究平台；含部分数据、代码/模型）。**它不能代表华为 WEWA 完整生产源码开源。**
- **与你文章的联系**：云端生成/验证→模型后训练→车端发布的生命周期；如何分别验收更新后的模型与驾驶策略；Speedgoat HIL 研究最直接的产业场景。
- **不能写**：WEWA 自己完整开源；WorldEngine 研究版可直接按原样运行 ADS 量产二进制。

## C. 二级核心：云端 WM、学习型模拟与验证

### C1｜Waymo：Waymo World Model / Waymax（高优先级）

- **类型**：Waymo World Model 是云端生成式多传感器交互仿真工具；Waymax 是独立的、对象级可复现研究仿真框架。
- **World Model 官方说明**：[The Waymo World Model: A New Frontier for Autonomous Driving Simulation](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation/)（2026-02-06）。重点读多模态/动作/布局/语言控制，以及反事实评估与长时域。
- **Waymax 方法＋开源**：[Waymo Waymax 研究页](https://waymo.com/intl/zh-cn/research/waymax/)；[waymo-research/waymax](https://github.com/waymo-research/waymax)。**不能等同于 2026 生成式 Waymo World Model 的完整源码。**
- **车上路证据**：[第六代 Waymo Driver 运行公告](https://waymo.com/blog/2026/02/ro-on-6th-gen-waymo-driver/)；该公告证明 Driver 上路，**不证明生成式 WM 在车端实时运行**。
- **与你文章的联系**：对历史长尾风险场景的重新生成与更新后测试、反事实对照、版本回归、仿真世界本身的持续一致性。
- **方法/开源**：未核实生成式 Waymo World Model 完整方法论文和权重的官方公开版本，Waymax 则可复现。

### C2｜Wayve：GAIA 系列 / MILE / Dreaming about Driving（高优先级）

- **类型**：学术线索最连续的一家：早期实车模型式学习演示、可复现 MILE，再到云端 GAIA 生成式驾驶世界模拟。
- **早期实车 P**：[Dreaming about Driving](https://wayve.ai/thinking/dreaming-about-driving/)（2018）。要点：世界模型离线学习、想象训练策略、车辆实测，**不等于 WM 在车端实时逐候选展开**。
- **研究史**：[Wayve Labs 研究索引](https://wayve.ai/labs/)。
- **核心论文 M**：[GAIA-1: A Generative World Model for Autonomous Driving](https://arxiv.org/abs/2309.17080)（2023）；[GAIA-2: A Controllable Multi-View Generative World Model for Autonomous Driving](https://arxiv.org/abs/2503.20523)（2025）；[GAIA-3 工程博客](https://wayve.ai/thinking/gaia-3/)（2025，博客而非本文核验的同行评审论文）。
- **真正开源 O**：[wayveai/mile](https://github.com/wayveai/mile)；论文 *Model-Based Imitation Learning for Urban Driving*（NeurIPS 2022），带 CARLA 训练/评估与检查点说明。
- **与你文章的联系**：预测器是否始终在闭环中；世界模型的用途从训练策略转向模拟评价；在新地区、新版本后怎样确保历史/罕见场景可靠性。
- **不能写**：MILE 是 GAIA 的源代码；GAIA 必然运行在当前道路车辆实时控制回路中。

### C3｜小米汽车：WorldRec / WorldGen / Joint World Model（次高优先级）

- **类型**：多视角场景重建＋条件视频生成的混合世界模拟器，主要是训练/仿真/数据合成方向。
- **技术报告 M**：[Xiaomi EV World Model: A Joint World Model Integrating Reconstruction and Generation for Autonomous Driving](https://arxiv.org/abs/2605.18137)（2026）。
- **项目页**：[Xiaomi Auto WorldModel](https://jointwm.github.io/)；提供 WorldRec/WorldGen/JWM 的设计和实证图示。
- **开源与车端**：本轮未核验完整官方可复现实现/权重，亦无该完整生成式 JWM 在量产车实时运行的直接公开证据。
- **与你文章的联系**：世界模型的组件化更新；重建场景表征和视频生成器更新后彼此是否兼容；历史场景跨版本保真与一致性。

### C4｜理想汽车：自研 World Model（次高优先级）

- **类型**：发行人年报直接描述用于**仿真评价和强化学习**的自研 WM。
- **一级资料 P**：[Li Auto 2025 Form 20-F / 2026-04 提交](https://ir.lixiang.com/static-files/fb9e1598-72c6-4d7e-8a5a-b125a759104b)；检索 `proprietary world model`。声明其生成物理合理的交通场景来补充道路数据，用于仿真验证、RL 与长尾覆盖。
- **方法/开源**：本轮未验证该专属生成模型的完整方法论文与权重或实时车端推理证据。
- **与你文章的联系**：在量产驾驶研发中，WM 可是“训练／验证环境”，而非“车端模型”；验证生成式 WM 本身更新后是否保持历史情境。

## D. 对照边界：真实上路的端到端系统 ≠ 已证实的车端显式 WM

### D1｜Tesla：FSD / 生成式仿真演示（对照研究）

- **官方资料**：[Tesla x CVPR 2026 活动与技术演讲](https://www.tesla.com/event/tesla-x-cvpr-2026)。同时展示 FSD 实车演示以及用户可控制的 Video Generation 模型。
- **核心区分**：FSD 驾驶模型的车端部署，与独立可控生成式 WM 演示是**不同公开事实**。本轮未找到足以证实量产 FSD 每个控制周期独立运行完整生成式 WM 的公开结构与可复现源代码。
- **与你文章的联系**：为何不能把端到端策略、潜在世界知识、云端视频模拟器都笼统标作“车端世界模型”。

## E. 非整车企业但非常重要的可复现基础设施

- **OpenDriveLab/WorldEngine**：论文 https://arxiv.org/abs/2606.19836 ；代码 https://github.com/OpenDriveLab/WorldEngine 。研究 post-training、闭环场景再生成、长尾验证（论文中的道路测试属于原作者报告，非用户复现实验）。
- **Wayve/MILE**：https://github.com/wayveai/mile 。世界模型与驾驶策略可运行基线，CARLA 环境依赖需按原版本配置。
- **Waymo/Waymax**：https://github.com/waymo-research/waymax 。开放对象级仿真，区分公司另一款私有生成式 WM。
- **NVIDIA Cosmos-Drive-Dreams**：https://research.nvidia.com/labs/toronto-ai/cosmos_drive_dreams/ 。论文/模型/工具链，服务仿真与长尾合成，不应写成量产车端 WM；NVIDIA 不是车企。

## F. 这篇 EAAI 文章怎样使用：产业资料 → 持续学习缺口 → 实证

| 工程链条 | 对应产业案例 | 需要从资料提取的证据 | 你的研究对应点 |
|---|---|---|---|
| **1 车端预测与规划** | XPENG X-Foresight、Momenta R7、NIO NWM、华为车端 WAM | 学习的预测量、是否明确规划接口、部署车型、更新方式 | E1：旧情境预测/决策保持；E5：episodic/persistent 更新 |
| **2 有界资源** | 小鹏 X-Cache、车端计算平台公告 | 内存、时延、吞吐、更新与推理是否同时发生 | E2：buffer；Speedgoat：时序和截止期限 |
| **3 云端世界仿真** | Waymo World Model、Wayve GAIA、小米 JWM、理想 WM、X-World | 动作条件、长时生成、可控交通、旧场景回归 | E3：真实数据组件；独立模拟与回归测试 |
| **4 训练与发布** | 华为 WEWA、WorldEngine、NIO 多次 OTA | 新模型发布、历史验证、是否 shadow test、回退是否公开 | E4：长期可塑性；HIL：shadow→gate→accept/reject/rollback |

**原则**：论文可以以“已有车端 WM / 云端世界模型部署”为动机，但**研究对象仍应是 driving WM 的持续学习能力**，而非厂商产品导购/商业排名。

## G. 建议的实际阅读顺序（12 条起步，先读一手）

1. **XPENG X-Foresight paper** → 联合未来预测与车端动作： https://arxiv.org/abs/2605.24892
2. **XPENG CVPR 2026 官方材料** → 算法与量产对应程度： https://www.xpeng.com/pressroom/news/019e95aed2899e8226228a028d650112
3. **NIO 2026-06 OTA 公告** → 已上车版本演进： https://ir.nio.com/zh-hant/news-releases/news-release-details/nio-inc-provides-june-and-second-quarter-2026-delivery-update/
4. **NIO 年报** → 长期部署与平台约束： https://ir.nio.com/static-files/0b22de32-5bdd-4fa7-84c5-2203ef6d1327
5. **Momenta 技术页＋R7 量产公告**： https://momenta.cn/technology.html ; https://www.momenta.cn/article/609.html
6. **华为 WEWA ADS 4/5 官方架构**： https://auto.huawei.com/cn/news/2025/huawei-qiankun-intelligent-technology-launch ; https://auto.huawei.com/en/ads
7. **World Engine 论文和代码**： https://arxiv.org/abs/2606.19836 ; https://github.com/OpenDriveLab/WorldEngine
8. **Waymo World Model 技术博客**： https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation/
9. **Wayve 2018 Dreaming about Driving**： https://wayve.ai/thinking/dreaming-about-driving/
10. **Wayve GAIA-1/GAIA-2**： https://arxiv.org/abs/2309.17080 ; https://arxiv.org/abs/2503.20523
11. **Xiaomi EV JWM 技术报告**： https://arxiv.org/abs/2605.18137
12. **Li Auto 正式年报世界模型段落**： https://ir.lixiang.com/static-files/fb9e1598-72c6-4d7e-8a5a-b125a759104b

## H. 建议录入到文献库的列

```text
company,company_type,system,release_date,ad_role,
vehicle_runtime_evidence,cloud_training_sim_evidence,
wm_form,predicted_future,action_conditioning,
model_or_policy_updated,persistence_reset,update_location,
older_scenario_retention_reported,post_update_decision_evidence,
latency_memory_hardware,version_history,rollback_or_gate,
source_type,source_title,source_url,paper_venue_status,
code_available,weights_available,license_verified,
claim_verbatim,scope_limit,verification_level,checked_date
```

`not reported`、`reported by manufacturer`、`verified by academic experiment`、`code reproducible` 四种证据状态不能合并成简单的“有/无”。量产广告不是同行评审；论文也不自动证明所报告模型进入了量产二进制。

## I. 论文中的建议边界表达

> This review distinguishes on-vehicle predictive world-model components, world-action driving policies, and cloud-hosted generative world simulators. Public evidence of commercial deployment or OTA updates is not, by itself, evidence of persistent on-vehicle world-model learning or post-update retention guarantees. We therefore examine what update, retention, decision, and deployment-validation claims are actually supported by accessible technical and industry sources.

**资料使用纪律**：这份清单是公开资料阅读起点，并非所有文献已全文方法编码完毕；所有“未核验”保留待审状态。正式稿中用官方发布支撑产品部署，用原始论文支撑技术结构，用源码/运行日志支撑可复现性；相互之间不得移用证据。
