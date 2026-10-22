# E4｜长期驾驶世界模型更新：知识保持、可塑性与跨领域机制迁移

**英文工作名：** Retention and Continued Learnability of a Driving World Model under Recurrent Interaction Changes  
**版本：** E4-LONG-WM-DESIGN-v1.0  
**编制日期／公开资料核验：** 2026-09-20  
**性质：** 详细实施设计；尚未实现、运行或冻结，不是对现有 E1/E2 结果的改写。  
**用途：** 单篇 T-IV narrative survey 的受控实证扩展，不新建大型 WM 横向榜单。  
**硬件：** RTX 4090、24 GB；主机与软件能力以本地盘点为准。  
**写作权限：** 关闭；技术实验及审查包完成后等待用户优化，不进入论文写作。

---

## 0. 本版的范围与几个重要收束

E4 使用现有 SUMO 工程生成新的长经验流，不需要外部真实轨迹许可。只增加一个紧凑动作条件潜在 WM，以及少量“记忆／可塑性维护”机制。不训练相机 diffusion，不训练新 actor，不加入 CARLA、E5、E6 或完整 OaK。

本版相对前期口头方案作了以下有理由的具体化：

| 项目 | 本版选择 | 目的 |
|---|---|---|
| 长度 | 20 个学习块，每块 20,000 真实执行转移 | 固定观察窗口，不运行到出现崩溃为止 |
| 变化 | 四个分段固定的交互机制 | 先隔离交互变化，不同时研究外观、车辆执行与奖励变化 |
| 主顺序 | 两条 20-block 序列，4-block 小周期末都回到 A | 使探针快照的最近情境可比较 |
| 探针年龄 | 0、4、8、12、20，而非原草案 0、5、10、20 | 避免“刚学过哪个域”与年龄完全混杂 |
| 主模型 | 单个 RSSM-style 对象状态模型，固定规划器 | 验证潜在预测机制，不做 Dreamer 整套 actor–critic |
| 主方法 | Frozen、Sequential、Reservoir、DualMemory、Reservoir＋CBP-inspired | 分离长期覆盖、近期覆盖、继续学习能力的维护 |
| 主探针 | 各年龄副本采用同一优化器重新初始化、同一适应规则 | 主动排除不同 optimizer 年龄和不同训练策略的混杂 |
| 副探针 | 仅关键年龄／方法保留原 optimizer | 定位 optimizer 状态可能造成的差异 |
| 结论 | 有限经验流中的 retained performance 与 continued learnability | 不将 20 块升级为终身智能证明 |

**E4 的跨领域迁移对象是机制，不是机器人权重。** DualMemory 受到通用持续模型式 RL 的记忆设计启发；CBP 来自持续学习及模拟控制证据。没有额外机器人任务时，只能说“将跨领域机制适配到驾驶 WM”，不能说“已经完成机器人与驾驶双域验证”。[R1–R4]

## 1. 为什么需要 E4，而不是重复 E1/E2

### 1.1 与其他实验的分工

| 实验 | 能直接支持的证据 |
|---|---|
| E1 | 一次跨交互更新后的旧域预测与驾驶结果 |
| E2 | 固定接口下回放容量与维护策略的关系 |
| E3-AV2 | 真实驾驶记录中预测组件的多域适应与保持 |
| E4 | 更长更新历程中，历史表现与继续学习新机制的能力是否一并保持 |

E1/E2 已完成且结果可见；本实验另设数据、源码、统计和冻结版本。不能更换 E1/E2 骨干后用新结果覆盖旧结论。[I1–I3]

### 1.2 主问题

> 在固定的数据、模型和更新预算下，帮助世界模型保留旧知识的机制，是否也帮助它在经历许多次更新后继续学习同一组未见机制？

“旧域误差低”和“新问题学得快”是不同性质。Nature 的可塑性工作以及 ReDo 提供相关失效与干预的原始证据；它们没有直接证明本驾驶模型必然出现该失效。[R2,R4]

### 1.3 研究问题

- **E4-RQ1，保持：** 随学习块增加，模型对仍有效的历史机制预测及驾驶表现如何变化？
- **E4-RQ2，继续学习：** 不同学习年龄的模型接受同一新机制和相同适应预算，学习曲线有什么差别？
- **E4-RQ3，迁移机制：** 有界双记忆与局部单元更新是否分别改善近期适应、历史保持或继续学习？额外成本与损害是什么？

方法是这些问题的干预手段。正式结果可同向、权衡、不确定或未观察到退化；不以预期答案作为完成条件。

## 2. 环境、机制与信息边界

### 2.1 基础场景

复用已经有可行性证据的 SUMO 合流场景、观测布局、20 个候选计划和执行记录接口。复制到新扩展目录，不改 `charter_v1` 的已冻结源码或结果。

固定道路、交通数量、车辆长度、初态支持范围、目标定义、episode 最大长度与安全模式。只改变已明确指定的他车交互响应参数。默认沿用已形成可行性证据的 mode 256；512 若保留，仅作为事先限定的开发／附属约束敏感性，不混入主比较。[I2,R6]

mode 256 与 512 的安全约束不同；本实验不能将模拟器执行约束当作学习模型的安全能力。碰撞、贴尾、异常移除、超时与命令约束分别记录。[R6]

### 2.2 四个机制

从冻结环境中读取 `A_base` 的响应参数和公式。用相对参数构造 E4 机制，避免猜测当前本机代码数值：

| 机制 | 设计语义 | 默认变动 |
|---|---|---|
| A | 基础让行 | 全部相对系数为 1 |
| B | 不主动让行 | 仅让行增益设为 0，其余跟驰与物理约束同 A |
| C | 较晚让行 | 让行触发距离尺度为 A 的 0.65；让行增益、跟驰同 A |
| D | 较保守跟驰 | 期望 headway 尺度为 A 的 1.25；其他同 A |

0.65／1.25 是开发起点，不是已验证的驾驶参数。各机制必须能产生可测响应差别，并有合理驾驶行为支持；不能让 C/D 变为故意撞车或所有策略都无法完成的任务。

正式前冻结 `regime_registry.json`，记录公式、全部物理参数、改动字段、来源基线 hash。机制区别是人工设定，不将其称为从真实驾驶数据辨识得到的人类类型。

### 2.3 信息和观测

默认保持八维对象状态：自车纵向位置与速度、车道状态、前后间隙、前后车速度和可观测 intent。间隙沿用原实验明确的参考点距离，不悄悄换为保险杠净间距。

模型历史默认最近 10 个转移，预测 15 步，dt=0.2 s。真实机制标签、block ID、regime 配置、文件名、episode 种子、当前训练年龄和未来执行结果都不进入模型。

标签只供流生成器及评价器组织审计。隐藏标签不等于证明有限历史可辨识；E1/E2 已发现的局部信息歧义不能被忘记。本实验不通过加入隐藏标签来美化可塑性结果。

### 2.4 三项有限开发核验

1. 在共同初态和动作前缀上确认 A/B/C/D 反应确有差别，而非同一个响应因饱和而相同。
2. 用现有参考规划及本域训练模型确认各机制中存在非退化的决策机会；不要求每个初态都成功。
3. 记录新机制是否显著提高请求／实际执行偏差；若共享自车运动学明显失配，应在开发阶段统一修正或缩小机制变化，不将执行误差误判为网络遗忘。

只作一轮针对性修正并保留证据；不为得到更强失败不停加大机制差异。

## 3. 20-block 学习流与控制序列

### 3.1 共同 M0 与主序列

先用独立 A 数据预训练一次共同 M0，默认 20,000 transitions、2,000 updates。每个 seed 保存相同 M0 分给各方法；同一 seed 的两种顺序也可复用 M0，分析保留相关性。

主流共有 20 块，每种机制出现 5 次：

```text
O1:
B C D A | B D C A | C B D A | C D B A | D B C A

O2:
D C B A | C D B A | D B C A | B D C A | C B D A
```

每块使用新的独立 episode 记录，不循环播放同一批旧原始轨迹。重复机制是环境机制复现，不等于训练样本完全重现。

各 4-block 末端为 A，故主探针快照 `M0/M4/M8/M12/M20` 的最近机制对齐；这降低最近任务混杂，仍不意味着控制了全部学习历程。

### 3.2 固定长度和 episode 边界

每块目标为 20,000 转移，共 400,000。为严格控制总样本预算，可在第 20,000 步将当时 episode 标为 `collector_cutoff`，随后重新 reset 并切换机制。`collector_cutoff` 是采集截断，不是驾驶失败或环境 terminal；保存真实最后一个 next_obs 和原因。

不得在同一 transition 内突然用新机制产生标签，也不跨 episode 拼接状态。切片允许最后不足长度的段，通过 padding/mask 保留；预算边界截断造成的额外重置应在限制中披露。

如果本地采集器采用完成整 episode 后切换的版本，则必须在正式前将其作为唯一规则冻结、记录实际步数，并统一全方法的更新配额，不能两种规则混用。

### 3.3 为什么主版不再加渐变段

先前建议包含复现与渐变，本版将主流收束为分段固定机制：先检查保持与继续学习，不同时引入变化速率和不可见中间机制。渐变不是本稿的必做内容；正式后不能因为未观察到可塑性下降再追加更剧烈漂移。

### 3.4 一个同预算的平稳控制

对 **Reservoir 和 Reservoir＋CBP-inspired** 另做 A×20 的等数据／等更新平稳控制，5 个种子。它用于判断某些后期变化是否也在重复同机制训练时出现，不需要为所有方法再复制全控制矩阵。

主机制差只代表有限的两个顺序；平稳控制能提供对照，但不单独识别所有历史复杂度的因果作用。

## 4. 数据到达、更新节奏与样本权限

### 4.1 主协议为固定节奏的持续流更新

全部方法读取相同外生采集流。采集策略使用当前可见状态，不读取真实 regime ID，不依赖被比较的 WM。外生流可以事先归档，但训练只能通过因果迭代器看到当前已到位置。

默认每到达 1,000 个新的真实转移，进行 25 次 optimizer updates，即每块 500 updates、20 块 10,000 updates。更新触发不读取真实 block 切换标志。

称为 **boundary-blind, fixed-cadence updates on a block-generated episodic stream**。环境生成器知道区块，且会在边界 reset；因此不称为不受控制的真实任务自由终身系统，也不称为只训练一遍数据——回放和当前包都可能被重复采样。

### 4.2 流处理伪代码

```python
for transition in causal_stream:
    # 尚未看 next_obs 时形成的预测，可用于 prequential 诊断。
    log_preupdate_prediction(visible_history, transition.requested_action)
    observe_next_state_and_finalize_transition(transition)
    append_to_episode_safe_segment_builder(transition)

    if arrival_counter_reaches_fixed_cadence():
        # 只有已完成、只含过去数据的 segments 才可以进入学习。
        current_packet = release_available_segments()
        for method in updating_methods:
            method.admit_each_new_segment_once(current_packet)
            method.run_exactly_fixed_updates(current_packet)
        expire_packet_after_updates()
```

主流 prequential loss 只能作辅助，因为此处目标延迟、多步预测和模型年龄交织。固定独立预测面板是主要可比较指标。

### 4.3 当前包、切片与短轨迹

每个片段最多 50 个转移，含 51 个状态；前 10 步可用于 burn-in，后续有效转移参与损失。片段只来自同一 episode；不足长度保留并 mask，不将跨 reset 的状态当动力学目标。

未闭合片段暂存，但不能偷读未来来补足。当前包只暂留已到达的固定节奏数据；更新结束后，未进入有界记忆的旧包不允许再从归档读取。

按真实有效转移报告样本利用率。片段均匀抽样使短 episode 的有效目标数不同，必须记录，而不是假称每个 batch 都有同样多目标。

## 5. 单一 RSSM-style 骨干与驾驶预测接口

### 5.1 明确不是完整 Dreamer

官方 DreamerV3 包括世界模型和在想象中学习的 actor–critic；这里仅借鉴潜在动力学结构，使用本项目固定候选规划器。不称为复现 DreamerV3，也不复制其整体任务成绩。[R5]

主实现优先沿用本项目 PyTorch。官方 Dreamer 实现依赖 JAX，迁移其全部运行框架不是此实验的必要条件。[R5]

### 5.2 状态更新结构

设计的基本结构为：

\[
d_t=f_\theta(d_{t-1},z_{t-1},a_{t-1}),\quad
p_\theta(z_t\mid d_t),\quad
q_\theta(z_t\mid d_t,e_\theta(o_t)).
\]

真实历史通过 posterior 得到当前位置的潜在状态。未来分支仅使用 prior，不读取未来真实观测；动作是请求命令，不是预知的实际执行量。

解码学习变量为下一时刻前后车速度；自车运动和 gap 由公共运动学及所预测速度推进。`lane` 和 `intent` 的来源使用已冻结的确定性规则，不让未监督输出反馈到潜在状态。

### 5.3 初始规模

| 组件 | 默认开发配置 |
|---|---|
| 对象编码器 | 8→256→256 MLP |
| 确定性 recurrent state | GRU hidden=1024 |
| 随机 latent | 32 维对角高斯 |
| prior/posterior 网络 | 512 维前馈隐藏层 |
| 速度预测器 | 单个 512 维 ReLU 隐藏层＋两维均值／尺度输出 |
| 可重置层 | 仅速度预测器的 512 维隐藏层 |
| 规划时域 | H=15；20 个固定候选 |

这是约数百万参数量级的实现目标，实际数量由代码计算。保持一个骨干；如果本机显存／计算不足，可在开发阶段将 recurrent width 共同降为 512，记录所有方法一致的新配置，不为参数量命名而堆空参数。

### 5.4 训练损失

统一采用：

\[
\mathcal L=
\mathcal L_{posterior\ reconstruction}
+\beta\,\mathcal L_{KL}
+\lambda_{roll}\,\mathcal L_{prior\ rollout}.
\]

重构只针对明确学习变量；KL 平衡 posterior 与 prior；prior rollout 在有效起点未来 1／5／15 步产生外部速度／gap 误差，确保 prior 而非仅有读取当前真值的 posterior 学会预测。

起点默认 `β=0.1, λ_roll=1`，各项按有效元素平均，尺度只用 M0 训练数据／固定物理范围。KL free-bits、对数尺度上下界若使用，必须写清；调参仅在开发流。不能把 latent loss 下降单独当驾驶预测改善。

训练 rollout 使用 sampled latent 的可重参数化梯度；未来不能 posterior-condition 真值。单步条件 NLL、KL、自由滚动误差分别保存。标准差触底不是自动过度自信，要看残差与尺度。

### 5.5 随机模型评价与规划的统一

主评价每个历史／候选使用 K=8 个 prior rollout samples，随机流由固定的 `(eval_id, candidate_id, particle_id)` 产生，并在方法和检查点间匹配。粒子数是近似精度，不是独立 seed。

输出粒子平均轨迹，主 gap 误差与 MPC 代价都使用该平均轨迹。明确这不是机会约束或风险敏感规划；也不把“解码 latent 均值”当成非线性解码后的严格预测期望。

预测面板的固定动作序列和候选规划使用同一 rollout API。批量候选共享的真实历史状态要复制，不因某个分支改变其他分支。eval 不改变训练 RNG、buffer、优化器或 CBP 状态。

### 5.6 请求动作与终止语义

记录 requested/realized acceleration 与执行约束。先在开发 A–D 中审计共同运动学近似误差；无法解释的系统偏差不能归咎为遗忘。

当前模型不预测完整横向换道，MPC 仍是 gap 代理控制＋外部换道执行规则。真实闭环成功有定义，但候选 regret 仅属于固定候选与 gap 代价，不声称完整驾驶最优性。[I2]

## 6. 五种方法：保留什么，改变什么

### 6.1 主矩阵

| ID | 方法 | 当前包 | 记忆 | 结构维护 |
|---|---|---|---|---|
| F | Frozen | 不更新 | 不使用训练回放 | 无 |
| S | Sequential | 32 段／update | 无跨包记忆 | 无 |
| R | Reservoir | 16 当前＋16 buffer | 总预算 B | 无 |
| D | DualMemory-inspired | 16 当前＋8 近期＋8 长期 | 两库合计 B | 无 |
| C | Reservoir＋CBP-inspired | 与 R 相同 | 与 R 同规则同预算 | 局部低效用单元更新 |

所有更新方法采用相同模型、同一个共同 M0、同样 update 数和总 batch=32、相同主损失与 optimizer 设置。Frozen 的训练成本不同，如实计费，不伪装等计算。

### 6.2 Reservoir 的定义

对首次到达的、等长计费的 episode 内片段使用均匀 reservoir sampling。重复训练抽样不增加 `seen_count`。同一片段不因模型切换或checkpoint恢复而再次接纳。

共同 M0 的 A 预训练记录按原采集顺序给 R、D、C 初始化各自记忆，且每段仅接纳一次；不能只复制 M0 权重却让历史缓存从空开始。M0 预训练不执行 CBP，所有方法从完全相同模型与 optimizer 分叉；C 的维护年龄、效用与 credit 在分叉时初始化为零，此后不在 block 边界清空。

R 和 C 使用相同数据顺序、接纳随机数与 buffer 抽样索引，以尽可能隔离局部单元更新的作用。CBP 重置随机数独立，不能改变以后采集或回放的随机序列。

### 6.3 DualMemory-inspired 的定义

默认 `B_short=0.25B`、`B_long=0.75B`。近期 FIFO 对所有新片段接纳；长期 Reservoir 也逐条接纳。某片段可以同时存在两库，**重复副本占用双份字节**；抽样重叠也如实记录。

每 update 总共 16 current、8 short、8 long。两库未满但非空时有放回取样，不使用隐藏标签分组。缓冲为空的唯一 warm-up 情况按预先规定回退到当前包并记录；不在任务边界重置。

这种配置是本项目的简化适配，不是 ARROW 全部实现：没有其 actor–critic、奖励处理、所有 sampling 细节或跨 episode splicing。本项目继续禁止没有 reset mask 的跨 episode 拼接。[R1]

短期＋长期双库机制可以研究不同时间尺度的覆盖；它不是实验室机器人验证，不能把原 Atari/CoinRun 证据写成驾驶结论。

### 6.4 CBP-inspired 的唯一默认变体

本版选择 CBP-inspired，不同时做 ReDo 全矩阵。ReDo 作为相关机制来源和可替换方案留在参考中，不能看 CBP 正式失败后再换算法报最优结果。[R2,R4]

只在速度预测器的单个前馈隐藏层作用：`Linear → ReLU → Linear`。不得重置 GRU state 维度、latent 语义、decoder 输出坐标、共同运动学或规范化统计。

一个可追溯的贡献效用适配为：

\[
u_{i,t}=\eta u_{i,t-1}+(1-\eta)
\operatorname{mean}_{valid,batch}|h_i|
\operatorname{mean}_{outputs}|W^{out}_{:,i}|.
\]

有效激活只来自本次训练 batch 的真实有效时间位置，不包含 padding、正式测试或探针测试。使用年龄对应的 EMA bias correction。默认 `η=0.99`、成熟阈值 `m=500` updates、替换率 `ρ=1e-5`／eligible-unit／update。[R2,R3]

每 update 累积 `credit += ρ × eligible_count`；credit 足够 1 时，选择最低效用的成熟单元，依初始同分布重初始化入边、bias=0、出边置零，年龄与效用归零。未被选中的参数不得被清空。默认不做额外输出 bias 补偿；这是与作者实现可能不同的明确适配，写入 `method_diff.md`。

512 个 eligible 单元下，每步 credit 约 0.00512；10,000 updates 可产生几十次重置，具体取决于成熟度和有效更新。不能每步把小数 floor 成零而使整轮从未干预。真实重置次数、被删效用和重置前后训练侧预测突变需保存。

### 6.5 Optimizer 的重置不能偷换概念

默认所有方法使用同一 AdamW，lr=3e-4、weight_decay=1e-4、clip=10，无按真实机制边界重启 schedule。

使用普通 AdamW 时，局部清零被替换参数的 `exp_avg/exp_avg_sq`，**保留 tensor 级 step**，不得为了几个单元把整层 Adam step 归零、影响未重置参数。这个实现叫“局部 moment 重置”，不声称新单元获得完整 fresh-Adam bias correction。

作者 CBP 代码包含自定义 `AdamGnT` 的逐元素计数处理。[R3] 若选择移植该 optimizer，须在正式前统一全部方法的 optimizer 基线、验证未重置情况与标准更新对应，并记录来源与差异；不能只给 C 换一个全新的 optimizer 后仍把所有效果归因于 CBP。为控制工程，默认使用上述 AdamW 适配版。

## 7. 记忆预算与完整成本

默认 `B=4,000,000` bytes 总 replay 数组载荷。不是每种 buffer 各有 4 MB，也不是整个项目内存只有 4 MB。

### 7.1 等长片段载荷

```text
obs: [51,8] float32                  1,632 bytes
actions: [50,1] float32                200 bytes
valid_obs: [51] bool                    51 bytes
valid_step: [50] bool                   50 bytes
terminated: [50] bool                   50 bytes
truncated: [50] bool                    50 bytes
------------------------------------------------
array_payload_per_slot              2,033 bytes
```

4 MB 可保存 1,967 个这样的槽，元数据和审计附加字节另列。短轨迹 padding 也计费；增加字段或 dtype 变化后重新计算，不沿用旧 E1 的每段字节数。

当前 packet、未闭合 segment staging、模型／优化器、粒子规划 workspace、CBP 数组、归档与评价 cache 分开记录。训练 API 不得通过完整磁盘归档恢复已淘汰历史。

### 7.2 真实约束核验

开发时根据本版每块实际片段数确认：主预算在长期过程中确实触发淘汰／替换，且分化影响后续训练抽样。若 4 MB 在所有 20 块中都装得下全部数据，正式前按真实载荷重新冻结一个有意义的预算；不能假装资源约束存在。

同预算下旧域实际训练读取次数可能不同，这是方法干预的一部分。保存 `buffer_source_counts` 与 `draw_source_counts`，不要仅以 buffer 中占比解释模型收益。

## 8. 普通持续能力评价：历史、当前和驾驶结果

### 8.1 独立固定面板

每个 seed 为 A/B/C/D 各生成独立的 200 个预测 episode 和 60 个闭环初态，全部方法、检查点和两种顺序共享相同面板。测试面板不进入采集策略、buffer、超参数和重置效用。

旧 E1/E2 的正式面板不再用于选择或主验证；新面板使用新 manifest，记录初态／动作前缀／环境 hash，不仅换一个 seed 名称。

### 8.2 检查点安排

每个 block 结束保存模型和训练全状态。在 `k=0..20` 对固定预测面板评价；为控制成本，只在 `k={0,4,8,12,20}` 做完整 A–D 闭环。

采集／更新进程不根据这些正式分数调整下一块。测试关闭梯度，使用独立 RNG，并将所有 learner 状态在评价前后对拍。

### 8.3 主要预测和行为口径

主预测为 `E_gap`：每个 origin 对前后 gap 及有效未来步等权，origin 在 episode 内等权，episode 在机制内等权。两个不同驾驶状态集合的误差不能混为一列；主面板始终固定。

行为为规定时间内完成合流且无已定义违例的比例；碰撞、贴尾、timeout、异常移除和执行干预分别给分母。它是受控模拟指标，不是安全认证。

### 8.4 保持与新知识学习

对已经学习过的机制 d，以其首次学完的检查点 `τ(d)` 为基线：

\[
F^E_{m,k,d}=E_{m,k,d}-E_{m,\tau(d),d}.
\]

`F>0` 是操作性的历史表现下降，不自动识别表示被抹除的机制。固定 M0 不曾学过的 C/D，在 M0 上的误差属于前向泛化，不叫遗忘。

重复访问某机制前后的变化用于再学习。记录各 block 更新前／后当前机制表现；不能以冻结不更新换取旧域保持。

四个机制均已见过后，固定机制等权的历史误差矩阵才可跨年龄比较，不能在前几个 block 中把尚未学习的域加入“平均遗忘”。

### 8.5 候选后果诊断

不额外大规模生成分支。只按冻结规则从独立 episode 中选择一小组起点，在 k=0/20 对关键 R/C 方法作解释性审计。前缀重放、完整候选、同一 H 和同一代价保持一致。

记录计划变化、首命令变化与实际执行变化；例如候选编号变化但首命令相同，不能说已经改变当前驾驶动作。无必要时此分支可仅复用已有设计，不成为必须再增加几万次仿真的门槛。

## 9. 继续学习能力探针：E4 的核心

### 9.1 为什么不能只看第 20 块损失

后期原任务变难、当前机制不同、起点误差不同、学习率衰减或 optimizer 状态变化，都可能导致后期表现较差。直接比较两个不同任务上的 loss 不能证明可塑性下降。

本版让不同年龄模型学习 **同样的新机制、同样的数据、同样的优化规则**。探针仍不能唯一识别所有内因，但比直接比较不同阶段原任务更有辨识力。

### 9.2 两个未见机制，而不是单个偶然探针

默认预留 P1/P2，主 A–D 流永远不包含它们。建议在已审计物理范围内使用不同参数组合，例如：

| 探针 | 让行增益相对 A | trigger 相对 A | headway 相对 A |
|---|---:|---:|---:|
| P1 | 0.60 | 0.80 | 1.00 |
| P2 | 0.90 | 1.00 | 1.15 |

这是新组合，不一定是训练参数范围外的 OOD，更不是全新技能。正式前通过开发近邻机制验证可学性与可行性；P1/P2 正式训练和测试实例不用于选超参数。

独立的 `Pdev` 用于确定探针学习率和预算，不能先看 P1/P2 正式学习曲线再挑最能显示塑性下降的参数。

### 9.3 每个探针的数据角色

每 seed、每 probe 建立：

- `probe_adapt`：默认 10,000 个真实转移，供隔离副本训练；
- `probe_eval`：默认 200 个独立固定 episode，仅供评分；
- 主经验流中不存在这两类记录。

所有年龄、方法与顺序的探针副本在同一 seed/probe 下读取完全相同的 `probe_adapt` 数据顺序、minibatch 索引和 `probe_eval` 面板。不能为年龄 20 的模型额外选择更容易数据。

探针适应可以重复读取其训练数据，故不称单遍在线。主模型从未看到 probe，探针更新及测试结果绝不回流主模型。

### 9.4 标准化主探针 P-standard

对每个方法在 `k=0,4,8,12,20` 的快照执行：

1. 复制网络权重与固定规范化，不复制主 buffer。
2. **创建相同 fresh optimizer，常数 lr，不承接 age-dependent schedule。**
3. 禁用主方法特有的回放、双记忆和 CBP 重置；所有副本仅按相同基础适应规则训练。
4. 所有副本获得相同 probe 数据、batch=32 和默认 500 updates。
5. 在 u=`0,50,100,250,500`，用冻结副本在 probe_eval 评价 E_gap。
6. 训练只使用 prior/prediction 规则，信息接口不因 probe 被改变。
7. 丢弃副本或保存独立 probe checkpoint；主模型、optimizer、buffer 和 RNG hash 完全不变。

这测量的是“不同主学习历程留下的模型，在统一后续学习规则下有多好学”。它不是在 probe 中继续让某方法享有不同记忆或重置算法后的整套系统排名。

共同 M0 的标准探针完全一样，可缓存复用。Frozen 在后续年龄权重也不变，只保留同一参考曲线，不能复制五次当作五次独立证据。

### 9.5 主可塑性指标：有限预算学习负担，而非单一神经元数

定义：

\[
C_{m,k,p}=\frac1U\int_0^U E^{probe}_{m,k,p}(u)\,du
\]

用预定五个 u 点梯形积分，单位仍为米；两个 probe 等权。主年龄差为：

\[
D_m=C_{m,20}-C_{m,0}.
\]

主方法对比为：

\[
\Delta P=D_{Reservoir}-D_{Reservoir+CBP}.
\]

正值表示 CBP 适配版更好地限制了这项**有限预算学习负担**的增长。共同 M0 相同时，差值中的 M0 抵消；仍保留年龄曲线，以区分“改善”与“退化减少”。

同时报告每条曲线的 `E(0)`、`E(U)`、绝对改善 `E(0)−E(U)` 和相对共同目标的进度；不要只报 AULC。

### 9.6 一个必须写进解释中的限制

**AULC 高不自动等于学习速率低。** 例如老模型起点更差，但下降更快，最终更好；这不是简单的“学不动”。初始误差很小的模型也可能没有多少可下降空间。

因此：

- 只显示 `C20>C0`：称“统一预算下新机制适应表现较差”。
- 起点已接近，但整个适应过程和终点持续较差：更支持可塑性受损的解释。
- 起点不同、下降幅度和终点冲突：分别报告零样本迁移与学习收益，不强行合成一个结论。
- 使用开发数据事先确定的共同误差目标时，可补充达到目标的更新数；未达到记为右删失，不能填 U 当达成。
- 没有合理公共目标就不计算恢复时间；不得在正式曲线出现后选择最有利的 loss 水平。

前期口头表述“后期模型在同探针上更差即可证明塑性损失”过强，本设计用上述区分替代。

### 9.7 次要探针：optimizer carry 与 fresh-weight 参考

只对 R/C、k=0/20、P1/P2 增加 `P-carryopt`：复制主 optimizer 的 moment/step，将 lr 置为与标准探针相同常数，仍不用主 replay、不执行 CBP。与 fresh optimizer 的同权重曲线比较，检查 optimizer 状态影响。

这不是完整 native-system adaptation；若要让 CBP 在 probe 中继续运行，是另一干预，本版不默认增加。

同架构随机初始化模型在相同 P 数据和 U 下的曲线可作为有限预算的 fresh-weight 参考，明确其缺少 A 预训练经验，不能作为严格等能力上界。每 seed/probe 只训练一次，跨年龄复用，不制造额外独立 n。

## 10. 配套网络诊断，不代替行为证据

在固定训练侧诊断包上记录：有效激活比例、dead/dormant 单元比例、梯度范数、参数范数、被替换单元效用和 EMA 年龄、KL、prior rollout 误差。

需先定义度量。例如 stable rank 可明确采用 `||Φ||_F²/||Φ||_2²`；若引用某论文的其他秩定义，应照原公式命名，不将不同“rank”混用。诊断包不能来自 probe_eval 或正式测试。

神经元更活跃不等于学习更快；重置后 loss 暂升也不自动意味着长期失败。所有解释回到 probe 学习曲线和旧域表现。

## 11. 统计分析与依赖结构

### 11.1 正式重复与实验单位

默认主 seed `81001–81005`，两个固定顺序；开发 `81101–81102`，preformal `81201`。每 seed 生成一套独立训练／评价／probe 数据，方法和顺序间共享配对资产。

这里的 seed 是训练、采集与评价 bundle，不同于 E3 共享 AV2 面板的 crossed 设计。两个实验不要机械复用同一种 bootstrap 解释。

### 11.2 主推断

主对比是 R 与 C 的标准化探针年龄差 `ΔP`；同时报告它们的历史 E_gap 和闭环保持。DualMemory−Reservoir、Sequential 等为预定次级机制对照，不另设十几个“主赢家”。

冻结 10,000 次 **paired seed-bundle bootstrap**，RNG=`91401`：每次重采完整 seed bundle，保留其全部 order、probe、age、method 和配对面板；order 与 probe 在 seed 内等权，不把 2 probes 或 20 blocks 当独立重复。

该区间反映有限 bundle 间变异，不是严格隔离的参数训练方差。5 个 bundle 下区间精度有限；报告每 bundle 数值和完整曲线，不因为重采样多就宣称充分统计功效。

### 11.3 历史保持的配对结果

对 k=20 的四已见机制等权结果，比较 R/C 与 D/R；再报告相对首次掌握的保持损失、新域学习与平稳控制。

预测误差较低与成功率差不明确，不构成等效、无作用或因果中介证明。预算只有一个主点，不用 E1/E2 三点结果替本骨干声称资源规律普遍成立。

### 11.4 无结果导向停止

20 blocks、500 probe updates 和正式种子数在正式前冻结。没有观察到塑性下降就结束；不追加到 50/100 blocks 直到出现想要的图形。后续另行研究可以新建协议，但不回写原研究为事先设定。

## 12. 工作量矩阵与控制规模

### 12.1 主矩阵

`5 seeds × 2 orders × 4 updating methods = 40 条实际更新链`；Frozen 是共享静态参照，各方法共同 M0 不重复训练。

每链 20 blocks ×500 updates=10,000 updates，主流更新约 400,000 次；另有共同 M0 预训练。它是配置推算，不是耗时承诺。

平稳控制：5 seeds×2方法=10 条 A×20 链，额外 100,000 updates。主流同 seed/order 的数据跨方法复用，不重复采集四次。

### 12.2 探针矩阵

主 P-standard：4 updating methods×2 orders×5 seeds×4 个正年龄（4/8/12/20）×2 probes=320 次隔离适应；再加 5 seeds×2 probes 的共同 M0 参考=10 次，总 330 次，默认每次 500 updates。

P-carryopt：只 R/C、k20、2 orders、5 seeds、2 probes，共 40 次；k0 对应共同 M0，另做 10 次共享参考。fresh-weight 参考为 10 次。全部单列计费，绝不算入主 WM 的部署更新成本。

如果开发成本超出资源授权，可在正式前统一缩减非主 carryopt 或 fresh-weight 诊断，而非取消标准探针、配对或主历史评价。不得在看到某个探针结果后才删掉它。

### 12.3 决策评价成本

初始建议 5 个年龄×4机制×60初态×5方法×2顺序×5seed，为约 60,000 条逻辑闭环记录；Frozen/M0 等有效缓存可减少真实执行，但不会增加独立样本数。

候选粒子 rollout 是 20×8×15 的预测工作量，不等于 2,400 次真实环境交互。记录神经 forward／粒子数、实际 SUMO 步数和墙钟；不把它们混成一个“query”单位。

## 13. 4090 与数值可重复性

只在新环境中启用 GPU，不修改旧 CPU E1/E2 结论。FP32 作为默认可复算路径；如果使用 BF16/FP16，先在开发验证损失、KL、mask、optimizer 与重置操作一致性，并对所有方法统一冻结。

CBP 统计、Gaussian log-scale 和损失聚合可保留 FP32；AMP 跳过 optimizer step 时，CBP 年龄与替换 credit 不应假装经历有效更新。GradScaler、每个随机生成器和维护状态必须进入 checkpoint。

先实测一批 50 步训练序列＋15 步 rollout 的峰值 allocated/reserved；OOM 优先减少 microbatch，用累积保持 effective batch。不要在正式半途改时间长度、模型或粒子数。

缓存不得保存随 encoder 更新而过时的 latent 再当原始经验；replay 保留对象状态。评估缓存 key 必含模型 hash、数据/历史 hash、环境、候选、粒子 RNG 与度量版本。

## 14. 技术资源账本

分四层：

1. **主学习成本：** 新环境采集、模型更新、回放接纳／抽样、CBP 维护。
2. **部署接口成本：** 真实历史编码、8 粒子候选预测、评分和执行。
3. **评价研究成本：** 历史测试、分支真值、standard/carryopt/fresh-weight probe。
4. **失败和归档成本：** 中断、精确重试、检查点和全量原始数据。

电能没有测量就标 unavailable，不能从显卡 TDP 推算实验能耗。显存与系统 RAM 分开；仅数组受限不代表全进程内存受限。

每次重试保留原 run、技术原因、参数和资源。有效训练崩溃／大误差不是自动可丢弃技术故障；按预先策略报告失败和缺失，不能重跑到成功。

## 15. 必须保存的数据结构

建议新目录：

```text
Experiment/extensions/e4_long_wm_v1/
  protocol/{design.md,freeze.json,regime_registry.json,stream_schedule.json,analysis.json}
  data_manifests/{train.jsonl,historical_eval.jsonl,probe_adapt.jsonl,probe_eval.jsonl}
  src/{rssm.py,hybrid_transition.py,replay.py,cbp_adapter.py,probe_runner.py}
  scripts/{generate_stream.py,develop.py,preformal.py,run_main.py,run_probes.py,validate.py,aggregate.py}
  .research/{EXEC_PLAN.md,DECISIONS.jsonl,STATE.json}
  runs/<run_id>/
  results/{RESULTS.md,HANDOFF.md,PACKAGE_VALIDATION.json,tables/,figures/}
```

这是拟实现的接口，不代表当前代码库已有这些入口。

主训练 record：`seed,order,arrival_index,episode_id,step,method,update,regime_audit_only,buffer_hash,draw_sources,valid_targets,loss_terms,resource_scope`。

探针 record：`main_checkpoint_hash,age,probe_id,probe_mode,adapt_data_hash,eval_data_hash,optimizer_origin,update_index,E_gap,start_error,end_error,main_state_hash_before_after`。

CBP record：`layer_id,unit_ids,age,raw_utility,bias_corrected_utility,replacement_credit,incoming/outgoing_hash,moment_reset_scope,rng_state_ref`。

主 checkpoint 除权重和 optimizer，还包括当前流位置、未闭合片段、current packet、回放内容及 seen_count、CBP 效用／年龄／credit、所有 RNG、精度状态、规范化和 config hash。

## 16. 最小正确性测试

| 测试 | 必须证明什么 |
|---|---|
| 数据时间权限 | 还未到达的转移不能训练；未来 block 不可随机访问 |
| episode 与 cutoff | 不跨 reset 建假转移；collector cutoff 不被记为碰撞或任务失败 |
| posterior/prior | 未来真实观测变化不影响 prior rollout 输入；当前历史变化能够影响编码 |
| 神经维护 | ρ=0 时 R/C 在相同 RNG 下同路径；低于成熟期不重置；小数 credit 会积累 |
| 局部 reset | 未选单元参数和 moment 保持；重置 RNG 不消耗采集／抽样 RNG |
| buffer | 两库总载荷≤B；重复副本真实计费；当前包不成为无界历史 |
| 粒子 | 批量／逐候选对拍；K 个粒子不改变主模型；评价不污染训练 RNG |
| probe 隔离 | 主模型及全部 learner state 前后 hash 一致；probe 数据不进入主缓存 |
| optimizer 语义 | standard 的 optimizer 全新且一致；carry 的来源完整可追溯 |
| 统计 | 手算小例可复算 AULC／年龄差／ΔP；paired ID 乱序不变 |
| 恢复 | 中断前后流位置、采样、CBP 维护与 optimizer 状态一致 |
| 写作保护 | 所有后处理只写技术结果目录，受保护论文 hash 不变 |

门槛用于确认机制真实工作，不要求出现 dormant neurons、plasticity loss、CBP 获胜或预测—行为差异。

## 17. 可冻结配置草案

```yaml
experiment: E4_LONG_WM_v1
status: DESIGN_NOT_FROZEN
writing_authorized: false
preserve_charter_v1: true
environment:
  backend: SUMO
  source_snapshot: resolve_from_accepted_project
  lane_change_mode: 256
  dt_seconds: 0.2
  max_episode_steps: 150
  regime_change_scope: surrounding_vehicle_interaction_only
stream:
  pretrain_regime: A
  pretrain_transitions: 20000
  blocks: 20
  transitions_per_block: 20000
  switch_policy: collector_cutoff_then_reset
  learner_receives_regime_or_boundary: false
  updates_trigger: every_1000_arrived_transitions
  updates_per_trigger: 25
  main_observation: finite_object_state_history
model:
  type: RSSM_style_not_full_Dreamer
  deterministic_hidden: 1024
  stochastic_latent: 32
  encoder_width: 256
  predictor_hidden: 512
  sequence_transitions: 50
  history_steps: 10
  rollout_steps: 15
  eval_particles: 8
methods: [Frozen, Sequential, Reservoir, DualMemoryInspired, ReservoirCBPInspired]
learning:
  pretrain_updates: 2000
  effective_batch_segments: 32
  current_segments: 16
  reservoir_segments: 16
  replay_payload_bytes: 4000000
  dual_short_fraction: 0.25
  dual_long_fraction: 0.75
  optimizer: AdamW
  learning_rate: 0.0003
  weight_decay: 0.0001
  reset_optimizer_at_regime_boundary: false
cbp:
  target: speed_predictor_hidden_only
  utility: EMA_abs_activation_times_abs_outgoing_weight
  decay: 0.99
  maturity_updates: 500
  replacement_rate: 0.00001
  accumulator: fractional_credit
  outgoing_initialization: zero
  optimizer_reset: selected_moments_only_keep_tensor_step
probe:
  ages: [0, 4, 8, 12, 20]
  ids: [P1, P2]
  adapt_transitions: 10000
  adapt_updates: 500
  eval_updates: [0, 50, 100, 250, 500]
  main_mode: fresh_optimizer_no_main_replay_no_cbp
  auxiliary_mode: carried_optimizer_R_C_at_0_20
  feeds_back_to_main: false
analysis:
  formal_seeds: [81001, 81002, 81003, 81004, 81005]
  main_quantity: standardized_probe_AULC_age_degradation_difference
  main_comparison: Reservoir_vs_ReservoirCBPInspired
  bootstrap: paired_seed_bundle
  resamples: 10000
  rng: 91401
  equivalence_claims: false
completion:
  terminal_state: WAITING_FOR_USER_OPTIMIZATION
  manuscript_write: false
```

`source_snapshot`、regime 公式、实际序列、面板、完整损失和预算须解析为确定值后才能正式放行；此 YAML 不能直接传给旧 runner。

## 18. 实施顺序与 Codex 自主裁定

### 步骤 1：状态恢复与新分支

确认 E1/E2 已完成且只读、稿件保护继续。读取本文件和 E3 协议，不重开已关闭的旧可行性问题。新机制 C/D 的局部验证属于 E4，不说明旧实验失效。

### 步骤 2：一次开发收束

用 A–D 的少量开发数据确认机制差异、模型 prior 可学习、片段和维护正确、probe 隔离及资源上限。开发流可较短，但至少跨数个更新包并触发真实维护。

共同骨干／优化配置最多默认与一个修正方案；CBP 的替换率允许开发比较 `1e-5` 与 `1e-4`，选择依据是实现有效、可接受的局部扰动与预定 Pdev 表现，不看 P1/P2 正式结果。

### 步骤 3：独立 preformal

完成一条缩小长度的全链：采集→因果接收→训练／回放／CBP→历史预测→闭环→标准探针→carry 诊断→原始行复算→状态恢复。它不进入正式结果。

### 步骤 4：一次正式冻结

冻结新源码、数据与访问角色、流顺序、方法差异、20-block 长度、probe、sample 数和统计。样本不足或预算超限在这里裁定，不在正式中期根据方向决定。

### 步骤 5：按清单完成，不依赖实验输赢

Codex 可在授权范围内自主调度、精确恢复、逐单元验证与技术聚合，不需要每完成一个 block 询问是否继续。不能购买算力、改动已冻结科学规格、读取正式分数调参或重启写作。

探针可以在主链暂停的独立副本执行，也可在主链结束后批量执行；前者必须保存／恢复所有主随机状态，后者更容易核验。默认选后者，避免评估干扰主链。

## 19. 预期交付与结果解释模板

只生成技术结果：

| 输出 | 要能核验的问题 |
|---|---|
| 长期 E_gap／成功矩阵 | 历史能力与当前适应的变化 |
| standard probe 学习曲线 | 同任务、同适应规则下各年龄的学习表现 |
| 起点—终点—AULC 分解 | 差异来自初始迁移、学习收益还是两者 |
| R/C 与 D/R 配对图 | 不同维护目标的收益与代价 |
| 平稳控制 | 后期变化是否也见于同机制长期更新 |
| 成本与维护账本 | buffer、重置、optimizer、probe 的真实成本 |

可接受结果解释：

- CBP 在标准探针上有优势但旧域损失增加：特定适配下的学习／保持权衡。
- 双记忆改变当前适应但 probe 无清楚变化：覆盖与继续学习不是同一干预目标。
- 仅 carry optimizer 差、fresh optimizer 接近：优化器历史可能是原因之一，不直接归因于网络不可塑。
- 后期起点更差但学习更快：零样本迁移与学习增益不同，不称全面学不动。
- 各年龄无清楚差异：本长度、骨干和机制内未发现有限预算学习负担恶化；不证明永远不会丧失可塑性。
- 有更差表现但只有两个人工探针：结论限定为本探针集，不上升到所有新驾驶任务。

不根据结果安排额外正式算法、不同 block 长度或更大扰动。技术验收完设置 `WAITING_FOR_USER_OPTIMIZATION`，写作保持关闭。

## 20. 来源与核验边界

### 项目依据

- [I1] `TIV_Continual_Driving_World_Models_Narrative_Proposal.md`：更新、保持、决策与资源证据的叙述主线。
- [I2] `7TIV_Execution_Report_20260918.md`、`RESULTS(1).md`、`EXPERIMENT_HANDOFF.md`：已完成受控场景与 E1/E2；这里没有重新执行原始代码。
- [I3] `TIV_4090_Continual_WM_Experiment_Expansion_Plan.md` §5：20-block 潜在 WM、机制比较及独立可塑性探针。

### 本轮已核验的一手来源

- [R1] *ARROW: Augmented Replay for RObust World models*，原论文 HTML：<https://arxiv.org/html/2603.11395v3>。只用于双时间尺度记忆的来源与原证据边界，不声称复现全部算法。
- [R2] Dohare et al. *Loss of plasticity in deep continual learning*. Nature, 2024：<https://www.nature.com/articles/s41586-024-07711-7>。用于保持／可塑性区分及 CBP 原始思想。
- [R3] 作者实现与单元维护代码：<https://github.com/shibhansh/loss-of-plasticity>；<https://raw.githubusercontent.com/shibhansh/loss-of-plasticity/main/lop/algos/gnt.py>。核验 utility、年龄、输入／输出权重与 optimizer 状态处理；本版差异需单列。
- [R4] Sokar et al. *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*. ICML 2023：<https://proceedings.mlr.press/v202/sokar23a.html>。ReDo 相关背景，未列入默认实现矩阵。
- [R5] DreamerV3 作者仓库：<https://github.com/danijar/dreamerv3>。用于 RSSM/world-model 框架与 actor–critic 范围区分；不是本实验完整复现承诺。
- [R6] SUMO 官方 TraCI 执行模式说明：<https://sumo.dlr.de/docs/TraCI/Change_Vehicle_State.html>。运行时以本地锁定版本和模式读回为准。

本文件中的 4 机制参数、20-block 序列、512 层维护规则、4 MB、probe 年龄与指标均为本研究提出的设计，不是原论文在驾驶中已证实的设置。本轮没有下载新仿真数据、安装网络或测得 4090 运行耗时。
