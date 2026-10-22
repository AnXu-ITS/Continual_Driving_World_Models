# 可改写进 survey 的中英文论证语料

这些段落为原创综合写作，不是来源原文引语。使用时保留引用和限定语，并将来源替换为稿件的 BibTeX key。企业专属算法段落另见三个 [公司分册](companies/technical_models.md)。以下以论证功能组织，避免重复整段材料。

## W01 引言：问题从训练转向更新

**中文论点：** 世界模型的工程价值既可能发生在车端预测，也可能发生在云端合成、仿真和策略训练。持续学习应围绕各组件的更新及验收展开。

**English draft:** Industrial world models participate in several distinct parts of the driving lifecycle, including future prediction, controllable simulation, synthetic-data generation, and policy post-training. This diversity changes the unit of analysis for continual learning. The relevant question is which component acquires new knowledge, which previously useful capabilities should remain available, and how the resulting update is validated at its downstream interface. A lifecycle view therefore connects adaptation methods to deployment responsibilities rather than treating every world-model announcement as evidence of the same capability.

引用：使用 [产业角色分析](SURVEY_ANALYSIS.md) 对应的 XPENG、Waymo、Huawei 和 Li Auto 官方来源。性质：跨来源综合分析；不陈述行业采用比例。

## W02 证据方法：产品与方法互补

**English draft:** We separate product association from algorithmic validation. Official releases establish that a named system was announced, introduced, or distributed on a specified platform; technical papers provide evidence about a particular method and experimental configuration. Neither source alone identifies the full production computation graph. We consequently code evidence by system version, operational role, update target, and evaluation scope, while retaining undisclosed fields as unknown.

引用：正文方法定义及 [量产证据分册](companies/production_evidence.md)。性质：本综述方法，不能写成现有统一行业标准。

## W03 版本迭代与持续学习

**English draft:** Repeated software releases demonstrate an iteration process, but do not specify whether learning proceeds incrementally, which historical data remain available, or whether earlier capabilities are retained. Conversely, continual learning need not occur inside a moving vehicle: sequential cloud updates can pose the same stability–plasticity problem. We therefore distinguish update location from learning persistence and require an explicit historical evaluation before interpreting an update as evidence of retention.

引用：NIO 版本/训练框架披露及 [评价定义](EVALUATION_PROTOCOL.md)。性质：解释性综合；不能由公开缺失推断企业没有回归测试。

## W04 生成质量与驾驶效用

**English draft:** Visual improvement is an incomplete criterion for updating a driving generator. Chang et al. examine how driving-domain fine-tuning affects both appearance and the spatiotemporal properties of critical actors, motivating separate evaluation of these objectives. For an industrial simulator, the corresponding retention target should include action-conditioned responses and decision-relevant scene properties. Their study provides component-level evidence from a single adaptation setting, rather than a closed-loop assessment of any commercial system.

引用：[Seeing Clearly, Forgetting Deeply](https://arxiv.org/abs/2508.16512)。性质：第一、三句为本文分析，第二、四句为论文范围转述。

## W05 后训练中的模拟器依赖

**English draft:** A policy can improve against the simulator used for training without improving under a different model of traffic response. This makes simulator versioning part of the evaluation problem. Cross-version tests of old and updated policies can help expose dependence on changed interaction assumptions, provided that interfaces remain compatible and an external reference is retained. Such tests are diagnostic controls; they do not make an older simulator a universal ground truth.

引用：Waymax 的 actor-behavior 对照，见 [仿真分册](companies/simulation_fleet.md)；交叉版本设计为本文建议。

## W06 持久测试时适应的边界

**English draft:** JEPA-TTT illustrates how predictor updates can persist across episodes while the visual representation and task objective remain fixed. Its experiments study a single changed dynamics regime and explicitly leave retention across repeated changes or a return to earlier dynamics untested. Persistent adaptation and continual retention should therefore be recorded separately. For driving, the open questions include recurrent shifts, bounded replay, observation changes, and the cost of validating each update.

引用：[JEPA-TTT](https://arxiv.org/abs/2610.00722)。性质：前两句为论文证据，后两句为驾驶迁移分析。

## W07 保持对象的时间有效性

**English draft:** Retention should preserve knowledge that remains applicable without rewarding obsolete predictions. A road closure, for example, changes the validity of a location-specific fact while leaving other reusable driving mechanisms relevant. Inspired by stratified-retention proposals, we recommend reporting historical-capability regression separately from the latency of revising changed facts. The assignment of these categories requires explicit temporal labels and remains an evaluation design choice.

引用：[What Should World Models Forget?](https://arxiv.org/abs/2610.03713)。性质：借鉴概念后提出驾驶评价建议；不是论文已运行的道路实验。

## W08 模型保持不等于行为保持

**English draft:** Retained predictive knowledge does not ensure that a downstream policy continues to express an earlier skill. Component-level studies of continual model-based reinforcement learning motivate measuring the model and actor separately. In driving systems, this suggests tracing an update through prediction, candidate ranking, the executed action, and closed-loop behaviour. Evidence at one interface should not be silently promoted to a claim about all subsequent interfaces.

引用：[Dream Rehearsal](https://arxiv.org/abs/2607.19749)；驾驶接口链为本文综合设计。避免写成该论文已证明驾驶安全收益。

## W09 长期资源约束

**English draft:** The computational benefit of continual adaptation must include more than the optimizer step. Historical storage, synthetic replay, regression testing, and version recovery can dominate the cost of a release. Likewise, faster generation does not establish that an update can meet a vehicle's timing constraints. We recommend reporting inference, learning, and acceptance costs separately, with deployment conditions and latency tails attached to each result.

引用：X-Cache 的测量范围见 [算法分册](companies/technical_models.md)；其余为本文工程评价建议。

## W10 研究缺口：可验证的联合更新

**English draft:** A central research gap is the joint evolution of the generator, predictor, policy, and evaluation environment. When several components change together, aggregate performance cannot identify whether gains arise from better knowledge, a changed readout, or an easier test distribution. Future studies should publish version-linked update traces and evaluate both new capabilities and still-valid historical slices. The resulting evidence would support claims about the update process, beyond the quality of an isolated checkpoint.

引用：综合公司分册和 [评价协议](EVALUATION_PROTOCOL.md)。性质：作者研究议程，不写成已被产业普遍解决。

## W11 结论边界

**English draft:** The reviewed industrial disclosures establish diverse uses of world models and substantial investment in iterative development. Within the inspected material, however, these uses do not by themselves establish persistent world-model learning with quantified historical retention. This is a limitation of the available evidence, not proof that such capabilities are absent internally. The survey therefore pairs industrial requirements with explicitly bounded algorithmic evidence and post-update evaluation criteria.

引用：各公司证据记录。仅适用于本语料的定向集合；不能扩大为“所有企业都没有持续学习”。

## 高频词的安全替换

| 容易过度表述 | 可用表述 |
|---|---|
| 已实现自进化/自主持续学习 | 企业描述了迭代/后训练流程；具体持久更新与历史保持协议尚未由本次资料建立 |
| 世界模型理解因果关系 | 方法使用动作条件或因果时间掩码；是否具备可识别的因果泛化需另行评价 |
| 在线生成证明在线学习 | 模型在线生成观测；参数或可学习记忆是否持续更新需单独说明 |
| 开源生产算法 | 公开研究实现/接口，生产系统对应关系和完整性另行核查 |
| 提升了安全性 | 在指定仿真/离线任务和指标上改善；道路安全外推未建立 |
| 没有遗忘 | 在指定历史面板、更新次数和预算下未观察到所定义的退化 |
| 独立评测证实 | 作者在独立于训练的测试集上报告；是否第三方复现另列 |
| 实时生成 | 在给定硬件、分辨率、相机数、batch 和时域下报告某种吞吐/时延 |
