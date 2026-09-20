# 用户前作的引用整合

## 建议引用的位置与边界

前作 U01：*From Foresight to Reactive Traffic Worlds: A Survey of Driving World Models for Closed-Loop Simulation*，SSRN 2026，DOI [10.2139/ssrn.7383662](https://doi.org/10.2139/ssrn.7383662)。引用键：`Xu2026ReactiveTrafficWorlds`，见同目录 `imported_references.bib`。

| 位置 | 前作提供的依据 | 当前论文应增加的内容 |
|---|---|---|
| Introduction / Related surveys | 反馈依赖、策略循环、交通尺度及主张—证据对应 | 持续更新对象、旧知识有效性、更新后的再验证 |
| Scope / Evidence coding | 已评价配置作为分析单元，未知证据状态保留 | 每次更新后的配置与历史检查点配对 |
| Experiment protocol | 匹配干预区分真实他车响应与日志回放 | 固定环境/规划器下比较持续学习策略的保持及动作排序 |
| Discussion / Limitations | 局部交互不能推出走廊/网络表现 | 将 ABA 案例结论限定在已检验机制、预算及场景 |

这是四个可用位置，不要求在同一段或同一个论点上重复自引。把前作框架写成已有基础，避免再次宣称该分类是当前论文首次贡献。自引不替代相关原始实验论文。

## 可用于英文稿的段落

**Related surveys / contribution boundary**

Xu et al. distinguish driving simulation settings by their demonstrated intervention dependencies and separately record policy recurrence and transportation scale [U01, Sec. II and Supplementary Material]. Building on these distinctions, the present survey examines how model updates affect the persistence of prediction, interaction, and decision-relevant capabilities. The unit of analysis is therefore an evaluated model configuration at a specified point in its update history. Our empirical case study tests the relationship between predictive retention and decision retention under recurring interaction regimes.

**Evidence coding**

Following the distinction between traffic response and policy recurrence in [U01], we code these properties separately. Action conditioning alone is insufficient to establish either property. For each update sequence, we additionally record the updated component, access to task identity, retained data or parameters, historical evaluation protocol, and the cost of adaptation. Unreported properties remain unknown rather than being inferred from the architecture.

**Experimental rationale**

The intervention criterion in [U01, Eq. (2)] motivates a qualification test for the evaluation environment. From matched preceding conditions, feasible alternative ego actions must induce a measurable change in relevant surrounding-agent behavior. This test establishes that the experimental setting exercises the intended interaction mechanism. It does not establish real-world causal validity. We then evaluate whether continual updates preserve prediction quality and candidate-action selection under a fixed planner and an external simulator.

**Scope of conclusions**

Following the scale-specific evidence requirements in [U01, Table IV], conclusions from the ramp-merging experiment are restricted to the tested encounter family, interaction regimes, and computational budgets. They do not establish corridor-level traffic propagation, network performance, or real-world safety. Likewise, retention across the tested update sequence does not demonstrate indefinite plasticity.

以上为本项目拟写文字，不是原文引语，也不预告实验已完成。正式结果产生前使用“tests / evaluates”描述设计，避免“demonstrates improved safety”。

## 版本与署名

本地 PDF：An Xu; Zekai Jin; **Hanrong Zhang**; Xiaoning Sun; Chengbo Zhang; Yunfei Yin。SSRN/Crossref 登记：An Xu; Zekai Jin; Xiaoning Sun; Chengbo Zhang; Yunfei Yin。本轮 BibTeX 以用户提供的六作者 PDF 为准，并在 note 保留差异；当前引用仍标为 SSRN 预印本，不写成 TIV 已发表论文。后续用户已明确要求忽略作者数差异，不再列为待确认事项或项目阻塞项。没有修改外部 SSRN 记录。

## 已落地的引用

已写入项目当前提案“前作引用与贡献边界”、证据综合“持续更新与已有仿真评价框架的衔接”、实验计划“评价依据与外推边界”。本项目尚无完整投稿正文，因此本轮交付的是已嵌入设计文档的引用和可粘贴的英文段落。
