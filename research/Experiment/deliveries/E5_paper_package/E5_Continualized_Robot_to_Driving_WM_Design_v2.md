# E5 设计建议 v2.0：从机器人 episodic adaptation 到持续驾驶世界模型

**英文工作名：** *From Episodic Robot World-Model Adaptation to Continualized Driving World Models*  
**副标题：** *Transferability, Persistence, Retention, and Decision Utility*  
**版本：** E5-CONTINUALIZATION-DESIGN-v2.0  
**日期：** 2026-10-06  
**状态：** 研究设计建议；未运行、未冻结，不是实验结果或正式执行授权。  
**定位：** 面向 T-IV 自动驾驶持续世界模型 narrative survey 的一个有限、明确边界的跨领域迁移案例。  
**约束：** E1/E2 结果只读；不修改 E3/E4 的冻结代码、数据、协议或运行队列；`writing_authorized=false` 继续有效。

---

## 0. 为什么需要修改原 E5

原 E5 的表述是：

> “验证机器人世界模型算法能否迁移到自动驾驶。”

在 2026 年现有文献下，这个问题已经过宽，不能再作为主要新颖性。

已经存在三类直接相关工作：

1. **AD-L-JEPA** 已将 JEPA 用于自动驾驶 LiDAR/BEV 自监督世界建模，并验证 Waymo→KITTI 的表征迁移与下游检测收益。
2. **AD-E2E-JEPA** 已将 action-conditioned JEPA 世界模型用于自动驾驶的 zero-shot goal-conditioned planning，并验证世界模型中的 projector 表征可迁移到下游 imitation learning。
3. **D-JEPA** 已在机器人、物理机器人和自动驾驶中验证统一的 decision-aligned latent world-model framework，并包含 restricted predictor adaptation / predictive plasticity。
4. **JEPA-TTT** 已明确研究 latent dynamics predictor 的跨 episode 持续 test-time training，并使用经验 replay 应对 dynamics shift。

因此，E5 不能再声称：

- 首次把 JEPA/机器人世界模型迁到自动驾驶；
- 首次把 episodic adaptation 变成 persistent adaptation；
- 首次研究 predictor adaptation 对驾驶决策的影响；
- 首次验证跨机器人与驾驶的世界模型机制。

### E5 v2.0 的真正问题

> **机器人世界模型中的 episodic self-supervised adaptation，在迁入驾驶后，如果被“持续化（continualized）”为跨 episode 保留的部署更新，会发生什么？它能否在适应新交互机制的同时保持旧驾驶知识，并继续提供可用的决策接口？**

即：

\[
\boxed{
\text{robot episodic adaptation}
\rightarrow
\text{driving transfer}
\rightarrow
\text{persistent deployment}
\rightarrow
\text{retention audit}
\rightarrow
\text{decision utility}
}
\]

E5 的贡献不是一个新算法，而是**对“迁移后如何持续使用”这一生命周期问题的受控验证**。

---

# 1. E5 的最终定位

## 1.1 一句话研究问题

> **Can an episodic adaptation rule developed for robotic latent world models be transferred to autonomous driving and continualized across deployment episodes without sacrificing previously acquired driving knowledge?**

中文：

> **机器人潜在世界模型中面向单次任务的局部适应规则，能否迁移到自动驾驶，并进一步转化为跨部署 episode 持续积累的更新，而不破坏历史驾驶能力？**

---

## 1.2 E5 不做什么

E5 **不再**尝试证明：

- “JEPA 能用于自动驾驶”；
- “机器人世界模型能迁到汽车”；
- “persistent JEPA adaptation 是首次提出”；
- “D-JEPA/JEPA-TTT 的替代算法”；
- “新 SOTA 驾驶方法”；
- “真实车端实时 continual learning 已实现”。

E5 是一个 survey 内的 **empirical transfer-and-continualization case study**。

---

## 1.3 E5 只回答三个问题

### RQ5.1 — Transferability

机器人来源的局部 self-supervised predictor adaptation，在驾驶交互变化中是否产生可测的即时适应收益？

### RQ5.2 — Continualizability

把同样的更新跨 episode 保留下来以后，收益会累积、饱和，还是开始破坏旧情境？

### RQ5.3 — Decision utility

预测更新是否真正传递到固定驾驶决策接口，还是只改善 latent/prediction loss 而没有形成实际控制收益？

---

# 2. 与四类近邻工作的边界

## 2.1 AD-L-JEPA：不是主要撞题

AD-L-JEPA 的核心是：

\[
\text{LiDAR self-supervised JEPA pretraining}
\rightarrow
\text{BEV representation}
\rightarrow
\text{3D detection / dataset transfer}.
\]

它研究的是 **representation transfer / label efficiency**，不是在线 continual adaptation。

E5 与其区别：

| AD-L-JEPA | E5 |
|---|---|
| 离线预训练 | 部署期在线更新 |
| Waymo→KITTI 表征迁移 | robot adaptation rule→driving lifecycle transfer |
| 下游检测 | 世界模型预测＋固定规划 |
| 无历史保持问题 | 显式 old-context retention audit |

因此 AD-L-JEPA 应作为“JEPA 已进入 driving”的背景，而不是 E5 的直接 baseline。

---

## 2.2 AD-E2E-JEPA：提供驾驶 JEPA 接口，而不是 E5 的新颖性

AD-E2E-JEPA 已定义非常清晰的 action-conditioned driving JEPA 形式：

\[
z_t = Enc(o_t),\qquad
\hat z_{t+1}=Pred(z_{t-K:t},a_{t-K:t})
\]

并用候选轨迹 rollout 做 zero-shot planning。

E5 可以借鉴其**接口原则**：

- action-conditioned latent prediction；
- fixed encoder / predictor decomposition；
- world-model rollout enters planning；
- prediction 与 decision metric 分开报告。

但 E5 不复现其大规模 DINOv3 ViT-L/NAVSIM 系统，也不声称改进 AD-E2E-JEPA。

E5 的新增问题是：

\[
\theta_0
\rightarrow
\theta_1
\rightarrow
\theta_2
\rightarrow
\dots
\]

即**部署过程中持续改变 predictor 后，模型生命周期发生什么**。

---

## 2.3 D-JEPA：最重要的撞题边界

D-JEPA 已经跨：

- simulation control；
- manipulation；
- physical robot；
- autonomous driving

验证 decision-aligned latent world models。

其核心问题是：

> predictive latent distance 未必与实际更优 action 对齐，因此需要学习 decision-relevant relations / representation alignment。

D-JEPA 还包含 **predictive plasticity / restricted predictor adaptation**。

因此 E5 **不得**声称：

> “首次将机器人 predictor adaptation 迁到驾驶决策。”

### E5 与 D-JEPA 的关键区别

D-JEPA 的主时间尺度：

\[
\text{candidate futures at decision time}
\rightarrow
\text{better candidate ordering}
\]

E5 的主时间尺度：

\[
\text{experience over many deployment episodes}
\rightarrow
\theta_t
\rightarrow
\theta_{t+1}
\rightarrow
\text{future adaptation + historical retention}.
\]

D-JEPA 研究 **decision alignment**。

E5 研究 **continualized adaptation lifecycle**。

### E5 必须避免复制 D-JEPA

本实验：

- 不训练 relational candidate-ranking operator；
- 不使用 executed success/failure outcome 作为在线 adaptation 标签；
- 不学习 decision supervision；
- 不使用 D-JEPA 的 ordinal realization 作为主方法；
- 不将 D-JEPA 作为必须击败的 competitor。

D-JEPA 只作为：

1. 证明“机器人/驾驶跨域 world-model decision mechanism 已经存在”的近邻；
2. 提醒 E5 必须评价 decision utility，而不能只看 prediction loss。

---

## 2.4 JEPA-TTT：对“persistent adaptation 首创性”的直接约束

JEPA-TTT 已经：

- 只更新 latent dynamics predictor；
- encoder 保持冻结；
- self-supervised test-time updates 跨 episode 累积；
- 使用经验 replay；
- 在 dynamics shifts 下持续改善 planning。

因此 E5 **不能**声称：

> “首次将 episodic JEPA adaptation persistent 化。”

### E5 与 JEPA-TTT 的区别必须明确

E5 不竞争其算法贡献，而测试一个不同问题：

> **当机器人来源的 episodic adaptation 被带入驾驶交互，并在 N→S→N_return 的循环环境中持续保留以后，旧驾驶知识是否仍然存在？**

重点是：

- driving interaction；
- cyclic return；
- explicit old-context audit；
- fixed driving decision interface；
- adaptation / retention / return 分离；
- 不把 replay 扩大到算法大全。

如果后续全文核验显示 JEPA-TTT 已经系统做了 cyclic old-domain return / retention，则 E5 的 claims 还要进一步收窄；正式冻结前必须完成这一核验。

---

# 3. 来源算法：AdaJEPA 仍然最合适

## 3.1 为什么仍选 AdaJEPA

E5 需要一个明确的**机器人来源**。

AdaJEPA 的 plan–act–adapt–replan 很适合：

\[
\text{predict}
\rightarrow
\text{act}
\rightarrow
\text{observe actual consequence}
\rightarrow
\text{self-supervised update}
\rightarrow
\text{replan}.
\]

它本身适合研究：

- dynamics mismatch；
- local adaptation；
- predictor/encoder update boundary；
- execution-feedback learning。

与 D-JEPA/JEPA-TTT 相比，AdaJEPA 在 E5 中不是为了证明“方法更先进”，而是作为一个**清楚可追踪的机器人 episodic adaptation source**。

---

## 3.2 迁移的不是权重

E5 迁移：

- update rule；
- update timing；
- parameter boundary；
- self-supervised target semantics；
- recent execution window；
- plan–act–adapt ordering。

E5 **不迁移机器人预训练权重**。

机器人端与驾驶端各自训练自己的 base WM。

---

## 3.3 主版本只迁 predictor-only

为了隔离 persistent adaptation：

- encoder 固定；
- geometric readout 固定；
- planner 固定；
- 只更新 predictor 的预先指定末端模块。

这样：

\[
\text{representation coordinates}
\]

不会在主实验中随 encoder 同时漂移。

如果 predictor-only 在源域完全失去所选 AdaJEPA 配置的基本可运行性，则在开发期重新定义来源变体并完整记录；不能正式跑完以后再换。

---

# 4. E5 的整体实验结构

E5 由三部分构成：

## E5-A — Source Fidelity Check

一个机器人源任务，验证：

> 我们实际迁移的是一个可辨认、可对拍的 AdaJEPA adaptation rule。

## E5-B — Driving Transfer

在一个受控 SUMO latent driving WM 中验证：

> 同一个局部更新规则，在第一次遭遇驾驶 interaction shift 时是否仍有 adaptation value。

## E5-C — Continualization Stress Test

在循环情境中比较：

> episode 后重置 vs 参数持续保留。

核心序列：

\[
\boxed{
N
\rightarrow
S
\rightarrow
N_{\mathrm{return}}
}
\]

其中最关键的 retention measurement 位于：

\[
\boxed{
\text{after }S
\text{ but before any }N_{\mathrm{return}}\text{ relearning}
}
\]

---

# 5. E5-A：机器人源域核验

## 5.1 源任务

默认：

**PointMaze-Medium**

条件：

- base dynamics；
- 一个作者支持的动力学变化（例如 damping shift）。

不增加：

- PushT；
- 机械臂；
- RoboTwin；
- physical robot；
- 多个视觉扰动。

E5 需要的是来源核验，不是机器人 benchmark paper。

---

## 5.2 三个源域核验组

1. **Frozen source WM**
2. **AdaJEPA default episodic**
3. **AdaJEPA predictor-only episodic**

第 3 组才是驾驶迁移配置。

目标：

- 核验可训练参数；
- 核验更新触发时机；
- 核验 recent-window 语义；
- 核验 stop-gradient；
- 核验 loss；
- 核验 optimizer 生命周期；
- 核验一次更新后的参数差。

不要求严格复现论文 headline score。

---

## 5.3 单步对拍

在同一：

- checkpoint；
- observation/action segment；
- RNG；
- preprocessing

下，比较作者实现和迁移 adapter：

- trainable parameter names；
- parameter count；
- pre-update loss；
- gradient norm；
- post-update delta；
- effective temporal window；
- action token treatment；
- optimizer creation；
- discontinuity handling。

数值以预先定义容差判断，不要求跨设备 bitwise equality。

---

# 6. E5-B：驾驶目标域

## 6.1 为什么继续用 SUMO

默认不增加 CARLA。

原因：

E5 的问题不是视觉 SOTA，而是：

\[
\text{adaptation lifecycle}.
\]

使用 SUMO 可以：

- 控制 interaction mechanism；
- 构造 N→S→N_return；
- 获得真实 action consequence；
- 设置固定安全合同；
- 做独立 counterfactual/audit panel；
- 控制计算成本。

---

## 6.2 Driving WM 接口

采用：

```text
observable traffic state
→ semantic BEV + ego state
→ fixed encoder
→ action-conditioned JEPA-style predictor
→ fixed geometric readout
→ fixed planner
```

建议开发起点：

- semantic BEV: 128×128；
- fixed local coordinate frame；
- ego state；
- observed neighboring vehicles；
- lane geometry；
- no hidden mechanism labels。

语义 BEV 来自仿真中的允许观测状态，因此必须称：

> **idealized state-derived semantic BEV**

不能称 camera perception。

---

## 6.3 Action-conditioned latent dynamics

统一定义：

\[
z_t=E_{\phi_0}(o_t)
\]

\[
\hat z_{t+1}
=
F_{\theta}
(z_{t-H:t},a_{t-H:t})
\]

其中：

- \(E_{\phi_0}\) 冻结；
- \(F_\theta\) 是可适应 predictor；
- action 必须对应真实可执行控制；
- future target 只来自实际执行后观察到的结果。

online adaptation：

\[
\mathcal L_{\mathrm{adapt}}
=
\frac{1}{|\mathcal B_t|}
\sum_{i\in\mathcal B_t}
\left\|
F_\theta(z_{i-H:i},a_{i-H:i})
-
\operatorname{sg}(E_{\phi_0}(o_{i+1}))
\right\|_2^2.
\]

实际 horizon、mask、action chunk 和 recent-window 在开发验证后冻结。

---

## 6.4 Fixed geometric readout

从 latent future 读取：

- gap；
- relative speed；
- ego displacement / state；
- planner 需要的少量固定几何量。

readout 只在 E5 offline base training 阶段训练一次。

正式部署过程中：

- 不重训；
- 不用 test labels 调整；
- 不随 predictor 一起更新。

这是重要的接口保持测试。

---

# 7. 主方法：只保留三个

## F — Frozen

\[
\theta_e=\theta_0
\]

不更新。

---

## E — AdaJEPA-Episodic-Pred

每个 episode：

\[
\theta_0
\rightarrow
\theta'_e
\]

episode 结束：

\[
\theta'_e
\rightarrow
\theta_0.
\]

recent execution window 清空。

---

## P — AdaJEPA-Persistent-Weights

每个 episode：

\[
\theta_e
\rightarrow
\theta'_e
\]

下一 episode：

\[
\theta_{e+1}=\theta'_e.
\]

但：

- recent window 清空；
- optimizer 按核验的 AdaJEPA 语义重新创建；
- 不保留 Adam moments；
- 不引入长期 replay。

### 为什么不默认加 replay

因为：

- E1/E2 已经研究 replay；
- E4 已经研究 memory/plasticity；
- JEPA-TTT 已经有 persistent replay；
- E5 的主问题是**参数持续性本身**。

如果开发阶段证明无 replay 导致 P 完全无法形成可解释运行，则可在正式冻结前加入一个**预先定义的 secondary bounded-replay variant**，但必须作为次级扩展，不得正式失败后再追加。

---

# 8. Driving sequence：N → S → N_return

## N — Normal

基础交互机制。

用于：

- 建立部署起点；
- 检查 adaptation 是否在无 shift 时产生无意义漂移。

---

## S — Shift

一个预定 interaction shift。

默认可从已经开发过的迟让行机制中选择一个**开发可行**版本。

要求：

- 变化只涉及周车交互响应；
- 不同时改视觉、奖励、车辆动力学和道路；
- shift label 不输入模型。

---

## N_return — Return

回到原基础机制，但：

- 使用新的初态；
- 使用新的 episode draws；
- 不复用完全相同轨迹。

它用于测：

- 真正部署恢复；
- 是否存在 accumulated bias；
- 是否能重新适应。

---

# 9. 最关键的 retention audit

E5 的主要新意不是 N_return 最终表现，而是：

\[
\boxed{
M_{\text{after }S}
\rightarrow
D_N^{audit}
}
\]

在 S 完成后、任何 N_return 更新发生之前：

- 复制当前模型；
- 禁止更新；
- 在固定独立 N audit panel 上评价。

得到：

\[
R_N=
E(M_{\text{after }S},N)
-
E(M_{\text{before }S},N).
\]

这才是：

> 学 S 后，原来的 N 知识是否还存在？

不能用“回来 N 后又很快学会”代替 retention。

---

# 10. 三类评价必须分开

## 10.1 Online adaptation-stream performance

N/S/N_return 的真实部署 episode。

指标：

- success；
- timeout；
- collision / safety violation；
- safety intervention；
- completion steps/time；
- planner cost；
- update count；
- total computation latency。

这些 episode 的数据参与在线适应，因此不能冒充 held-out evaluation。

---

## 10.2 Frozen independent audit

在：

- M0；
- after N；
- after S；
- after N_return

进行固定 panel 评价。

panel：

- N audit；
- S audit。

不做任何梯度更新。

输出：

- latent prediction error；
- readout geometry error；
- closed-loop or replayable fixed-policy audit；
- planner action preference。

---

## 10.3 Decision-utility check

这是吸收 D-JEPA 教训后必须加入的，但不能变成 D-JEPA 复现。

对预先确定的一小组 audit states：

\[
M^{hold}
\qquad
vs
\qquad
M^{update}
\]

比较：

1. latent prediction；
2. geometric readout；
3. candidate cost/ranking；
4. selected trajectory；
5. first executable command；
6. actual executed consequence（如该 protocol 允许独立 execution）。

目的：

> 确认 predictor adaptation 真正进入驾驶决策接口。

这不是 decision alignment training，也不是因果中介证明。

---

# 11. RQ 与主要对比

## RQ5.1 — transferability

主要对比：

\[
E-F
\]

在 **S 的 deployment block**。

主要报告：

- S success-rate difference；
- fixed S audit prediction error；
- failure type；
- compute cost。

解释：

> episodic robot adaptation rule 在目标 driving shift 中是否保持实际 adaptation value。

---

## RQ5.2 — continualizability

主要对比：

\[
P-E
\]

关注两个方面：

### 新域积累

P 是否在 S 后续 episode 中获得更好的 episode-start capability？

### 历史保持

S 后、N_return 前：

\[
\Delta R_N
=
R_N^{P}-R_N^{E}.
\]

E 的真实部署 episode-start 会恢复 M0，因此：

- E 的 post-episode snapshot；
- E 的 next-episode deployment state

必须分开报告。

---

## RQ5.3 — decision utility

定义：

\[
\Delta_{\text{pred}}
\]

\[
\Delta_{\text{readout}}
\]

\[
\Delta_{\text{plan}}
\]

\[
\Delta_{\text{execute}}
\]

并明确：

- prediction improvement ≠ decision improvement；
- selected candidate change ≠ first action change；
- first action change ≠ better outcome。

这条链必须按层级报告。

---

# 12. 最小正式实验规模

以下是开发起点，正式前冻结。

## 12.1 Source check

PointMaze：

- base；
- one dynamics shift；
- 3 evaluation seeds；
- 30 paired starts / condition。

如果使用单一官方 pretrained checkpoint，这些 seed 是 evaluation repeats，不是独立训练重复。

---

## 12.2 Driving

主方法：

- F；
- E；
- P。

建议：

- 5 independent driving M0 / run seed bundles；
- 3 blocks：N/S/N_return；
- 20 deployment episodes / block / method；
- common paired initial-state list at block entry；
- fixed N/S audit panels；
- fixed checkpoint schedule。

大致：

\[
5\times3\times3\times20
=
900
\]

method-block deployment episodes。

实际规模必须由开发成本和方差测量后冻结，不运行到显著为止。

---

# 13. 统计

以 seed bundle 为独立统计单位。

不把：

- episode；
- planning candidate；
- checkpoint；
- state；
- latent patch

当独立训练重复。

主要效应：

1. \(E-F\) on S；
2. \(P-E\) on S；
3. \(P-E\) on post-S N retention audit。

使用：

- paired bundle effects；
- full bundle table；
- 10,000 paired bootstrap；
- fixed RNG。

五个 bundle 下区间精度有限，必须报告 individual bundle values。

---

# 14. 资源和实时边界

测量：

- adapted parameters；
- gradient steps；
- adaptation samples；
- update latency；
- planner latency；
- end-to-end cycle latency；
- peak VRAM；
- peak RAM；
- buffer size。

如果 SUMO 在梯度计算期间暂停：

> 只能称为 synchronous simulated plan–act–adapt。

如果周期超过目标车辆控制周期：

> 只能称为 non-real-time prototype。

不通过异步隐藏时间开销。

---

# 15. Integrity protocol

E5 必须继承 E3/E4 已经建立的 source-integrity 经验。

正式前冻结：

- source tree hash；
- source manifest；
- AdaJEPA upstream commit；
- source checkpoint ID/hash；
- driving M0 hashes；
- environment version；
- SUMO version；
- scenario config hashes；
- audit panel hashes；
- analysis spec；
- seeds；
- stopping rule。

开发、preformal、formal 必须有明确版本身份。

任何 scientific execution dependency 在 formal 后改变：

> fail closed；不同 source revision 的 seed 不混合。

---

# 16. 与 E1–E4 的最终分工

| 实验 | 回答的问题 |
|---|---|
| **E1** | 驾驶 WM 学新 interaction 后会不会忘旧知识？ |
| **E2** | retention 对 replay memory budget 有多敏感？ |
| **E3** | continual retention 问题在真实 AV2 跨城市预测中是否仍存在？ |
| **E4** | 长期更新后模型还能不能继续学习？跨领域 memory/plasticity mechanisms 是否有用？ |
| **E5** | **机器人 episodic adaptation 迁入驾驶后，能否被 continualized；持续保留更新是否同时带来 adaptation、retention 和 decision utility？** |

E5 不再是“第五个 continual algorithm benchmark”。

它承担的是：

\[
\boxed{
\text{cross-domain mechanism}
\rightarrow
\text{driving lifecycle evidence}
}
\]

---

# 17. Survey 中如何呈现 E5

正文只作为一个 compact empirical case study。

推荐结构：

### 17.1 Literature premise

- robotic episodic adaptation；
- persistent TTT；
- decision-aligned WM；
- driving JEPA interfaces。

### 17.2 Transfer mapping

一张表：

| Source assumption | Driving adaptation |
|---|---|
| episode feedback | executed vehicle transition |
| action-conditioned predictor | driving action-conditioned latent predictor |
| local self-supervised loss | same semantic role |
| per-episode reset | E |
| persistent predictor weights | P |
| latent planner interface | fixed driving planner/readout |

### 17.3 Results

一张组合图即可：

- left: source-domain fidelity；
- center: S adaptation；
- right: post-S N retention + decision utility。

不要用 5–6 张实验图把 survey 变成方法论文。

---

# 18. 可以声称什么

如果结果支持，可以说：

> A robotic episodic world-model adaptation mechanism remained operational after adaptation to a controlled driving WM interface.

以及：

> Persisting the adaptation across driving episodes changed the balance between target-domain adaptation and historical-context retention.

如果 prediction 与 driving behavior 同时改善：

> The transferred predictor update propagated through the fixed planning interface to measurable driving benefits under the studied shift.

---

# 19. 不能声称什么

无论结果如何，都不能写：

- robotic world-model algorithms generally transfer to autonomous driving；
- first persistent JEPA adaptation；
- first robot-to-driving world-model transfer；
- first JEPA driving WM；
- D-JEPA/JEPA-TTT have not studied adaptation；
- lifelong autonomy demonstrated；
- real-time vehicle deployment demonstrated；
- persistent adaptation universally improves retention。

---

# 20. Formal 前的 stop/go gate

E5 只有满足以下条件才允许 formal：

## Source fidelity

- AdaJEPA commit 固定；
- one-step update 对拍；
- predictor-only variant 定义明确；
- source task 可运行。

## Driving interface

- action-conditioned prediction 可学习；
- Frozen base 能完成基本任务；
- adaptation update 实际改变 predictor；
- update 不读取 hidden mechanism labels / future oracle；
- readout / planner 固定。

## Mechanism-use

至少存在预先选定的开发诊断状态，证明：

\[
\text{predictor update}
\rightarrow
\text{prediction/readout change}
\]

是否进一步改变 plan/action可以是 0，但必须被测量。

## Continualization

- E 每 episode 确实 reset；
- P 确实只持久化 predictor weights；
- optimizer lifecycle identical；
- recent window lifecycle identical；
- no hidden replay difference。

## Audit

- N/S audit 不参与训练；
- post-S N audit 位于任何 N_return relearning 之前；
- all methods use same audit panel。

## Integrity

- preformal source == freeze source == runtime source；
- writing remains disabled。

---

# 21. 推荐执行顺序

E1–E4 不受 E5 影响。

E5 独立执行：

1. 完整核验 AdaJEPA / JEPA-TTT / D-JEPA 的 method boundary；
2. 固定 AdaJEPA upstream commit；
3. PointMaze source fidelity smoke；
4. predictor-only one-step parity；
5. build compact SUMO action-conditioned JEPA WM；
6. verify base learnability；
7. verify fixed readout/planner；
8. verify E/P lifecycle semantics；
9. small N→S→N dev chain；
10. verify post-S N audit；
11. resource measurement；
12. independent preformal；
13. protocol freeze；
14. formal matrix；
15. raw recomputation；
16. package validation；
17. STOP at `WAITING_FOR_USER_OPTIMIZATION`.

正式结果不能用于增加第四主方法。

---

# 22. 最终建议

**E5 保留，而且修改后的核心不再是“机器人算法能否迁移到自动驾驶”。**

最终应定义为：

> **A controlled continualization study of a robot-origin episodic world-model adaptation rule after transfer to autonomous driving.**

或者中文：

> **机器人来源的 episodic 世界模型适应机制，在迁入驾驶后能否持续化，以及这种持续化对新域适应、历史保持和决策效用的影响。**

这使 E5 与 AD-L-JEPA、AD-E2E-JEPA、D-JEPA 和 JEPA-TTT 都有清晰边界，同时直接服务本 survey 的核心主题：

\[
\boxed{
\text{Continual Learning Capability of Driving World Models}
}
\]

---

# 23. 主要来源

1. **Wang, Y., Bounou, O., LeCun, Y., Ren, M.**  
   *AdaJEPA: An Adaptive Latent World Model.* arXiv:2606.32026, 2026.  
   https://arxiv.org/abs/2606.32026

2. **Zhang, Z. et al.**  
   *JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts.* arXiv:2610.00722, 2026.  
   https://arxiv.org/abs/2610.00722

3. **Liu, S. et al.**  
   *D-JEPA: A Decision-Aligned Latent World Model.* arXiv:2609.24749, 2026.  
   https://arxiv.org/abs/2609.24749  
   Project: https://nebulis-lab.com/D-JEPA/

4. **Zhu, H. et al.**  
   *AD-L-JEPA: Self-Supervised Spatial World Models with Joint Embedding Predictive Architecture for Autonomous Driving with LiDAR Data.* arXiv:2501.04969, 2025/2026 publication lineage.

5. **Zhu, H., Zhang, W., LeCun, Y., Choromanska, A.**  
   *AD-E2E-JEPA: A Joint-Embedding Predictive Architecture for End-to-End Autonomous Driving.* arXiv:2609.34085, 2026.

---

**最终执行边界：E5 v2.0 只授权研究设计和后续独立实验准备；不修改 E1–E4，不自动写论文，不启动正式 E5，直到开发与 preformal 完成并由用户明确授权。**
