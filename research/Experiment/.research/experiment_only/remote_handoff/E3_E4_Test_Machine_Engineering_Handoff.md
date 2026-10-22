# E3/E4 测试机器工程交接文档

版本：REMOTE-HANDOFF-v1.0｜日期：2026-09-20｜交付类型：实验工程与研究设计，不是论文正文。

**目标：在另一台实验机器上，完成 E3 和 E4 的分析、设计收束、代码实现、开发验证、正式冻结、运行、统计复算及技术交付。两项均在目标机器执行，不在来源笔记本启动。**

本文件与下列两份协议共同构成接手材料：

1. `E3_Argoverse2_Continual_Prediction_Protocol.md`，E3-AV2-DESIGN-v1.0。
2. `E4_Long_Horizon_WM_Retention_and_Plasticity_Protocol.md`，E4-LONG-WM-DESIGN-v1.0。
3. 本文件 `E3_E4_Test_Machine_Engineering_Handoff.md`，含机器可解包的参考源码附录。

**接手者首先读正文，再用脚本解包附录；不要让大段 Base64 占满阅读上下文。** 三份文档足以交接设计与原场景源码，但不包含 AV2 数据、Python/SUMO 安装包、E3/E4 成品代码或原始 E1/E2 结果。数据下载、依赖安装和新实现需在目标机完成。

## 1. 研究目的与三类证据

本研究是面向 IEEE Transactions on Intelligent Vehicles 的“自动驾驶世界模型持续学习”问题驱动叙述性综述及其受控实证。研究主线是：

> 驾驶环境与交互规律发生变化后，模型需要学习新经验；在有限更新和回放预算下，它保留了多少仍可能再次出现的旧能力？历史预测保持是否对应固定驾驶接口中的决策保持？经历长期更新后，它是否仍能在同样预算下学习新机制？

模型性能、记忆覆盖、继续学习能力、驾驶使用接口与资源成本共同构成证据。目标不是证明某个回放方法或维护算法必胜，也不是训练最大模型。

| 实验 | 所回答的问题 | 结论边界 |
|---|---|---|
| 已完成 E1/E2 | 一次跨交互更新后的预测/驾驶保持，以及回放容量效应 | 局部受控 SUMO、固定候选规划器 |
| E3 AV2 | 真实轨迹城市顺序变化后的预测适应、保持及旧城回访恢复 | 地图条件场景预测组件；开环，非可干预动作条件 WM |
| E4 长期 WM | 多次更新后历史表现与统一条件下新机制学习能力的变化 | 对象状态 RSSM-style 模型、受控机制、固定规划器和有限探针 |

E3 不提供反事实交通真值或真实闭环驾驶成功率。E4 不训练新 actor，不复现完整 Dreamer、ARROW 或原始 CBP，不做相机生成、CARLA、大模型排行榜或机器人双域验证。跨领域机制在驾驶上的适配与原论文结论分开表述。

E3/E4 与 E1/E2 的模型、数据、预算和统计单位不同，不能跨实验直接排名，也不能将 E3 的真实轨迹和 E4 的模拟闭环拼成真实道路安全证明。综述仍是项目主体；本阶段只交付技术实验材料，不写论文。

## 2. 已知状态、授权与优先级

### 2.1 来源工程状态

来源项目 E1/E2 于 2026-09-19 UTC 完成技术验收：15/15 逻辑单元，包含一次保留原失败记录的同配置技术重试。旧状态为 `WAITING_FOR_USER_OPTIMIZATION`，旧 E3 为 `DEFERRED_LICENSE_UNVERIFIED`。这些是来源机的已记录事实，不表示目标机已经独立复算旧结果。

E1/E2 正式结果已被查看，因此新 E3/E4 是 **post-E1/E2 designed extensions**。不能回写为旧 charter_v1 的预注册内容，不能用已见结果挑选最有利的新场景、方法或停止点。接手不需要重跑 E1/E2，也不需要原稿件才能开始新实验。

来源机核验的环境为 Windows、RTX 3060 Laptop 6 GB；它不是目标机配置。两份协议提及的 4090 24 GB 是规划假设，目标 agent 必须实测。

### 2.2 文件优先级与自主工作范围

目标会话中用户明确要求按这三份文件执行后：用户最新明确指示 > 本交接对部署方式及缺口的补充 > 两份协议的科学设计 > 源码中的旧默认值/注释。代码说明实际行为，不能自动替代协议承诺。系统权限和目标机器管理要求始终适用。

本交接明确：**E3、E4 都是新扩展执行范围；旧 E1/E2 的“完成后停止”仍保护旧分支，不应被误读为禁止目标机实现新扩展。** 不篡改旧 E3 延期历史，新建 `E3_AV2_v1` 状态。论文写作暂停继续有效。

执行授权下，agent 自主完成：新目录与隔离环境、数据盘点、在许可范围内获取数据、编码、必要测试、有限开发收束、独立 preformal、证据充分后的 GO_FORMAL、完整矩阵、技术恢复、统计与交付。不在每个小步骤或普通工程选择后停下询问；不只写一份计划就结束。

以下不在范围内：购买算力/服务、代用户接受需要额外同意的许可、公开上传受限数据、改其他项目进程、覆盖旧成果、投稿、推送公开仓库或恢复论文写作。真实外部阻塞只暂停相关分支，另一分支继续。无法持续后台运行时如实保存状态，不声称会无限值守。

### 2.3 科学设计如何改动

两协议是 DESIGN_NOT_FROZEN，不是可以直接执行的配置。普通实现选择可自行决定；本交接列出的缺口及协议允许的开发选择，在正式前依正确性、可学习性和成本收束并记录。若必须改变主问题、主比较、数据集、方法矩阵或核心评价，应先提出具体替代设计交用户裁定，不能自行变成另一个研究。

正式后不得根据效果、显著性或方法输赢追加种子/块数、换城、改指标、挑检查点或替换算法。科学实现 bug 先保存证据、标注影响范围，暂停受影响分支；不要把修复前后结果混算。

## 3. 仅凭三份文件接手的工程路径

E4 原协议要求读取“冻结环境”，但目标机未必有旧仓库。本文件附录内嵌 **来源工程核验过的参考代码与场景资产 ZIP**，并附 SHA256 和逐文件清单。解包无需网络，只需 Python 标准库；它不是 E3/E4 的成品训练器。

参考包包含 `src/`、`config/sumo/`、一个 E1 冻结配置、旧 analysis spec、requirements 和来源说明。它提供道路几何、A/B 响应、观测、采集策略、终止与规划评分等真实定义。它不包含旧批量运行/论文导出脚本、历史运行数据、凭据或已训练权重。旧 source 内可能仍有 pipeline/论文路径引用，因此只读审查、选择性复制组件，不运行原 pipeline。

解包后：

1. 校验 ZIP 总 hash 和 `REFERENCE_MANIFEST.json` 中每个文件 hash；失败则停止使用该包，不能忽略 hash 重建“相同来源”。
2. 将原始包保留在 `reference/charter_v1/`，业务修改在新扩展目录中完成，避免共享可变 `src` 导致串扰。
3. 接手 E3 不依赖原 SUMO 代码，可立即实现新 AV2 管线；E4 以包内场景为基线扩展 C/D/P。
4. 不复制旧 CPU 训练配置当 E4；旧模型 hidden=64、阶段更新/25 步片段等均属于 E1。E4 新值以其协议和解析后的配置为准。
5. 若上传界面截断了本文件的附录，应先索取完整原文件。E3 可继续；E4 可实现模型和单元测试，但不能用猜测道路替代原场景后宣称继承旧可行性。

建议工作树（名字为待创建接口，不表示已有）：

```text
continual_driving_extensions/
  inputs/                       # 原样存三份上传文件与 sha256
  reference/charter_v1/          # 内嵌源码包，仅作来源
  .research/
    WORKFLOW_CONTROL.json
    STATE.json
    EXEC_PLAN.md
    DECISIONS.jsonl
    machine_inventory.json
  extensions/
    e3_av2_v1/
      protocol/ data_manifests/ src/ scripts/ tests/ runs/ results/ .research/
    e4_long_wm_v1/
      protocol/ data_manifests/ src/ scripts/ tests/ runs/ results/ .research/
  environments/                 # 依赖锁和构建说明，不上传整个虚拟环境
  tools/                        # 新调度/校验/技术输出入口
```

数据根目录、代码根目录、运行根目录独立配置。原始 AV2 和大 checkpoint 可在本地 SSD 的工作区外指定数据盘，但应在 manifest 记录路径映射。避免硬编码来源机路径、网络盘小文件高频训练或每 seed 复制全数据。

## 4. 目标机首次接手检查

开始先检查进程和已有运行目录，禁止重复启动健康任务。记录操作系统、CPU、RAM/可用量、GPU/显存/驱动、Python、框架 CUDA、SUMO/TraCI、磁盘余量、用户可用时段与任务限制。用小张量 GPU 计算验证 CUDA，而不只看 `nvidia-smi`。

默认一次一个训练单元、一张 GPU；E3/E4 共用一张卡时顺序调度。多卡不自动授权提高并发；先证明随机流、端口、输出路径、内存与 CPU 不冲突。E3 数据准备或 E4 代码测试可在资源允许时穿插，不能挤占健康训练。

优先目标机稳定环境，另建 E3/E4 环境；不强制重装系统、不升级别的实验环境。以实际兼容测试锁定 Python/PyTorch/NumPy/AV2/PyArrow/SUMO 等版本。安装到版本或 commit，不使用未固定的移动 main 作为正式来源。原 SUMO 基线版本是 1.27.1；若目标版本不同，记录版本差并做 A/B 局部回归，不假设跨平台逐位相同。

先测开发配置下：峰值 allocated/reserved 显存、进程 RAM、有效 update 秒数、推断吞吐、SUMO 采集与规划墙钟、checkpoint 大小。OOM 优先降低 microbatch、累积保持 effective batch。正式前才允许统一选择协议支持的较小骨干；禁止训练半途改时间窗或模型。

磁盘下限至少保留 15 GB，并按下一单元预计写入量留更大余量。E3 的 100 MB、E4 的 4 MB 只是 replay 数组预算，不是系统存储需求。完整 checkpoint、原档、预处理缓存、评价与失败尝试都另计，不删原始证据腾空间。

## 5. E3 设计与实施合同

详细公式、张量布局和资格规则以 E3 协议为准。必须将自然语言和 YAML 草案转换成唯一 executable resolved config，以下是需要保留的骨架：

| 项目 | 默认设计 |
|---|---|
| 数据 | AV2 Motion Forecasting train/val，test 不使用 |
| 输入/输出 | 50 历史点→60 未来点，10 Hz；t=49 为起点 |
| 主目标 | 合格 focal VEHICLE 的单模态预测；辅以历史选定邻车监督 |
| 模型 | 地图条件多对象编码/交互/自回归解码，约 1–5M 参数目标 |
| 城市 | 按 PIT/MIA/ATX/DTW/PAO/WDC 顺序取四个满足资格的城市 |
| 数据量 | 每城 core/return 各 4,000、正式 eval 1,000；覆盖不足依原协议统一收束 |
| 顺序 | D1→D2→D3→D4→D1_return；D4→D3→D2→D1→D4_return |
| 方法 | Frozen、Sequential、FIFO、Reservoir |
| 预算 | 100,000,000 bytes replay；有效 batch=32，回放方法 16 current+16 buffer |
| 更新 | M0 1,000，后续四阶段各 1,000；允许原协议限定的开发选择 |
| 主评价 | M3，返回首城前；该顺序前三城等权 ADE，FIFO−Reservoir |
| 种子 | development 71101–71102；preformal 71201；formal 71001–71005 |

### 5.1 数据与时间权限

只获取 Motion Forecasting 轨迹及局部地图。确认官方数据条款和现有使用记录；不能用 API 的 MIT 许可代替数据许可判断。若需用户作额外许可同意，只请求该项，继续其他可做工作。公开可下载不等于本项目已合法完成访问核验。

生成清单：source release、official split、role、scenario/city/focal/type、时间覆盖、map/slice/log 信息、文件与地图 hash、provenance group、资格/排除原因。先核实可选 ID 的语义与缺失情况，不能制造 recording ID。重复/关联组不得跨开发、训练和正式评价；未知来源独立性如实披露。

开发/preformal 来自 train 的预留组；正式 val 面板不用于超参或选城市。资格和有效标签审计不等于允许看模型正式分数。每城到达顺序在正式前冻结，方法/seed 共用同一数据池和评价面板；训练随机种子不增加城市样本量。

encoder 显式只接收 history/context，labels 单独传给 loss/evaluator。未来坐标、速度、mask、未来 ego、城市/阶段标签不进模型；邻车选择和地图裁剪只依历史。地图不按真实未来轨迹裁剪。全 60 步自由 rollout，推断不得喂真实未来邻车。

坐标旋转/逆变换、速度积分约定、航向缺失规则、邻车非 vehicle 上下文的解码方式、mask 与场景损失权重必须落成测试和配置。有效 batch 的累积权重按实际场景/有效目标定义实现，不能简单平均长度不同的 microbatch loss。

### 5.2 FIFO 语义：必须在开发收束中记录

方案数组合计 88,064 bytes/slot，因此默认 100 MB 装 1,135 场景。每阶段先接收整城 4,000 场景、再训练，FIFO 在训练前就被当前城市全部替换。该比较是近期覆盖与全历史覆盖的差异，不是两种方法均存旧域数据时的细微选样差。

**默认保留原阶段式设计，并明确报告这一干预。** Sequential 仍与 FIFO 不同：FIFO 额外抽取当前城尾部子集。记录训练前后缓存、淘汰、城市分布与真实 minibatch 来源。规模若收束至小于容量，必须重新核实该事实。不要为了得到更漂亮比较临时扩大缓存。

若用户另要求真正流式 FIFO，应另冻结到达/更新节奏；当前 agent 不静默改为 online。Reservoir 的 seen_count 只随场景首次接收增加，重复采样或恢复不得再次计数。M0 预训练后按相同首城顺序初始化缓存；所有方法共享完整 M0 状态。

### 5.3 指标与统计

主指标为米制 focal ADE，FDE 为预定次指标；资格要求 60 帧可评分，不能用最后可见点替代 6 秒。提供 1/3/6 秒误差、首次学完值、M3 最终值、相对首次掌握的变化、新域学习及固定返回快照曲线/AULC。绝对误差较低不自动意味着遗忘较少。

主配对效果按 old city→order→seed 聚合。跨 seed 共享面板，使用 10,000 次 paired crossed seed×provenance-group bootstrap，RNG=91301；同城市的组抽样索引跨方法/seed/order/checkpoint 共用。城内仍是场景等权，不能把组均值直接等权替代；两个顺序是固定条件，不作为额外独立样本。seed-only 区间另标辅助。

默认共 10 个 M0、30 条后续实际更新链和 Frozen 参照，总约 130,000 optimizer updates。800 个 method/checkpoint/city 逻辑单元不等于 800 个独立重复。由原始 ID 重建，缺配对报错，invalid 不填零、不删除困难样本、不挑选重跑较差种子。

## 6. E4 设计与实施合同

### 6.1 先恢复真实场景定义

从附录源码读取并在新 E4 副本保留：道路/vType、初始化映射、step 顺序、requested/realized 动作、lane-change mode、速度约束、终止原因、采集策略、固定候选和评分函数。不要从文档里猜一套新道路。

关键基线索引：

| 内容 | 参考位置/定义 |
|---|---|
| SUMO 环境 | `src/env/sumo_scenario.py` 与 `config/sumo/` |
| 响应 | `src/env/regimes.py`，A gain=1.2，B=0，headway_gain=0.5 |
| 观测 | `[x_e,v_e,l_e,gap_trail,v_trail,gap_lead,v_lead,intent]` |
| 间隙符号 | gap_trail=x_ego−x_trail；gap_lead=x_lead−x_ego；保持参考点距离 |
| 时间/约束 | dt=0.2，最大 150 步，vmax=25，speed mode=15，lane-change mode=256 |
| 初态支持 | initial_gap U[12,22]、relative_speed U[-3,0]、main_speed U[12,16]；映射按 SUMO reset |
| 采集 | `toy_env.collection_policy` 可用于 SUMO 观测；与被比较 WM 和真实机制标签无关 |
| 候选 | `planner.py` 的 7 恒加速度+9 等待后加速+4 加速后巡航，共 20；H=15、switch=6 |
| 评分 | safety×1 + comfort×0.1 + terminal-gap-centering×0.5；函数是否含起点按参考实现固定 |
| 成功/失败 | SUMO `_termination` 与完整 episode 审计；成功不能覆盖同段碰撞/贴尾/异常移除 |

旧配置中的 `n_candidates=7` 是基础恒加速度数量，实际共有 20 个 profile，不能误裁成 7。gap<0 在候选代理成本中的惩罚不等价于实际碰撞标签。toy 可以用于手算测试，不可充当正式 SUMO 数据。

### 6.2 修订 C/D 与 probe 参数定义

旧响应函数为 follow=`0.5*(headway−(1.6v+4))`；yield zone=`2v+6`，当 intent>0.5 且 g<zone，yield=`−gain*intent*(1−g/zone)`，最后按加减速上界裁剪。intent 在未并线且 g>−10 时开启。

原 E4 将 zone×0.65 命名为“较晚让行”并不可靠：v=15、g=−5 时，yield 项从约 −1.367 变 −1.456，响应更强而非延后。这是设计缺口，不能照字面实现后沿用语义标签。

默认开发修订方向：保持 A/B、可观测 intent 和原 yield 幅度尺度；在 C 的后车响应另加触发门，例如要求 g>−6.5 才开始让行。该门槛是开发候选，不是已验证值。D 的 headway_scale 优先明确为时间项倍率：1.25×1.6v+4，静止距离仍为 4；若采用整体距离倍率需写清不同含义。

P1/P2/Pdev 的 trigger 字段也按同一新语义解析；禁止一处乘 zone、一处改 intent。用开发近邻机制检查可学性，正式 P1/P2 实例不参与选择。对共同初态与动作前缀检验：机制响应确有差别、未被饱和全部抹平、存在合理决策机会、执行误差可解释。只做有限修正，不扩大到必然出现失败/塑性下降。

输出 `regime_registry.json`，包含公式、全部参数、相对来源、修改理由、hash 和开发证据，正式冻结时不留“待定”。这不改旧 E1/E2。

### 6.3 流、模型、方法与预算

| 项目 | 默认设计 |
|---|---|
| M0 | A 的独立 20,000 转移、2,000 updates；每 seed 共享给方法/顺序 |
| 主流 | 两条协议指定 20-block 序列；每块 20,000 新转移，共 400,000/链 |
| 更新节奏 | 每到达 1,000 转移，25 updates；不读取 block 边界 |
| 切片 | episode 内最多 50 转移/51 状态，history 10；不跨 reset 拼接 |
| 模型 | RSSM-style：encoder 256、GRU hidden 1024、Gaussian latent 32、预测器 hidden 512 |
| 预测/规划 | H=15，20 候选，K=8 prior 粒子；粒子平均轨迹用于误差/评分 |
| 方法 | Frozen、Sequential、Reservoir、DualMemory-inspired、Reservoir+CBP-inspired |
| batch/replay | 32；R/C=16 current+16 buffer；D=16 current+8 short+8 long |
| replay 预算 | 总 4,000,000 bytes；Dual short 25%/long 75%，重复副本双份计费 |
| CBP | 仅速度预测器 512 维隐藏层；EMA 0.99、成熟期 500、rate 1e−5 开发起点 |
| 平稳控制 | R/C 各 5 seeds，A×20，同更新/数据预算 |
| seeds | development 81101–81102；preformal 81201；formal 81001–81005 |

两顺序明确为：

```text
O1: B C D A | B D C A | C B D A | C D B A | D B C A
O2: D C B A | C D B A | D B C A | B D C A | C B D A
```

外生采集流在方法间复用，已归档未来不得被训练随机访问。两顺序内不同 block 用新 episode；跨顺序共享的是配对规则/资产依赖，不能把同记录的重复播放称为新采集。推荐为每 seed/order/block 生成独立训练记录，固定评价和 probe 在顺序间共享；在 manifest 明确这一实现选择。

block 最后在固定转移数 cutoff，保留真实 next_obs，记录 `collector_cutoff`，不当碰撞/任务失败；边界 reset 不生成假转移。短段有效监督与 burn-in 需明确：可采用 `min(10,L−1)` 保留至少一个有效转移，作为开发解析决定，所有方法一致。多步 loss 仅在有效未来范围计算，不能 padding 伪造标签。

RSSM 时间对齐须逐步定义：真实历史 posterior、未来 prior、请求动作、解码变量、运动学积分。固定 posterior 重构/KL/prior rollout 目标的归一化与有效权重。未来不能 posterior-condition 真值。历史编码和 20×8 候选粒子批量计算，各分支隔离；随机模型需要独立训练、评价、采集、buffer 和 reset RNG。

### 6.4 CBP 与维护的正确实现

M0 不做 CBP，分叉初始化效用/年龄/credit；其后不在机制边界清空。R/C 共享接纳与抽样 RNG，CBP reset 用独立 RNG。每有效 optimizer update 才更新一次年龄/credit；梯度累积的 microsteps 不能算多次更新，AMP skipped step 也不能算。

效用为有效激活绝对值均值×出边权重绝对值均值的 EMA，再作年龄 bias correction。credit 累积 `rho*eligible_count`，足够 1 时替换成熟的低效用单元。清除选中单元的入边/偏置、出边及相应 AdamW moments；不清整个层、不将 tensor step 归零。普通 AdamW 的局部 moments 重置不是逐元素 fresh-Adam；在 `method_diff.md` 说明。

先测试 rho=0 与 R 同路径，再测试超过成熟期且确实触发替换。只跑几十步不能证明 CBP 工作。未选单元、主采样 RNG 保持，记录替换数量/效用/参数变化。所有方法同 optimizer 基线，不能只给 C 换新 optimizer 后称因果归于维护。

### 6.5 探针与平稳控制补充

主探针 P1/P2 独立于 A–D，每 seed/probe 固定 adapt 10,000 转移与 eval 200 episode。年龄 k=0/4/8/12/20；每副本 500 updates，在 u=0/50/100/250/500 评分。标准探针复制权重和规范化，**fresh optimizer、无主 replay、无 DualMemory/CBP 维护**；相同数据顺序/抽样与评价面板。副本不回写主模型，hash 对拍模型/optimizer/buffer/全部 RNG。

主量 C 为 E_gap—updates 曲线的归一化梯形 AULC；D_m=C_m,20−C_m,0；主对比 ΔP=D_R−D_C，正值有利 C。必须同时交付 E(0)、E(U)、改善幅度和曲线：AULC 高不单独证明学习速率低。M0/Frozen 复用不增加独立 n。

原设计列出平稳主链，但未把其探针明确列入数量表。**推荐纳入 R/C 平稳链 age=20 的相同 P1/P2 标准探针，age=0 复用 M0**，增加 20 次适应/10,000 updates，以使“平稳 vs 非平稳的继续学习”有实测依据。正式前在 DECISIONS 明确纳入并更新 manifest；若受资源限制不做，则平稳控制结论限于普通历史表现，不宣称控制了探针退化。不得看到正式方向后选择是否纳入。

P-carryopt 与 fresh-weight 按原协议单列成本；默认保留，资源不足优先收束非主辅助诊断，保留标准探针与核心配对。探针默认主链结束后批量运行，便于隔离；仍需保存每年龄状态。

### 6.6 评价、统计及总成本

每 seed、每机制固定预测 200 episode、闭环 60 初态；方法/顺序/年龄共用面板。预测 k=0..20；主闭环 k=0/4/8/12/20。未学机制不叫遗忘，保持以首次学完为基线。预测 origin 的抽取、短未来权重和闭环分母在正式前解析；优先沿用参考 stride=15 的可审计规则，具体不足历史/未来如何处理写明，不按方法筛样。

主统计为 10,000 次 paired seed-bundle bootstrap，RNG=91401，整 seed bundle 重采，保留 order/probe/age/method 关系；不是 E3 的 crossed 设计。5 个 seed、两顺序、两探针和20块不能混成大量独立重复。

原默认约 705,000 optimizer updates：主链400k、平稳100k、M0 10k、标准探针165k、carryopt25k、fresh-weight5k；纳入平稳终点标准探针后约715k。主/平稳/M0/probe_adapt 外生采集约620万转移，另有评价与分支成本。约60,000条主闭环逻辑记录；平稳控制评价另外入账。至少约1,000个正年龄完整主/平稳 checkpoint 的空间须预算，不因4MB缓存而忽略。

这些是设计计数，不是硬件耗时承诺。用开发实测分别外推采集、训练、历史评价、闭环、probe 和I/O，在正式前冻结总量。没有发现塑性损失、CBP 无收益或方向相反均可正常完成；不追加到50/100块寻找预期结果。

## 7. 分阶段工作清单及放行条件

| 阶段 | 需要产物 | 到下一阶段的条件 |
|---|---|---|
| 接手 | 三文件hash、源码解包核验、机器盘点、状态/计划/决策文件 | 数据与代码来源清晰，未重复启动 |
| 设计解析 | requirements/design/resolved draft、数据权限、工作量manifest | 所有未定项有选择依据，范围未漂移 |
| 实现 | 数据/模型/回放/训练/评价/统计/恢复入口及相应测试 | 有限关键正确性测试通过 |
| development | 有限配置试验、学习/资源/机制证据、决定记录 | 学习器有效、干预真实、成本可承担 |
| preformal | 独立小规模全流程、原始行复算、恢复对拍 | 同一正式代码路径贯通，未用正式分数调参 |
| 冻结 | source archive/hash、config、split、metrics、analysis、manifest、GO_FORMAL | 没有未解析字段、主测试未用于选择 |
| 正式运行 | 每单元原始行/完整checkpoint/日志/校验/资源 | 矩阵齐全，不按结果追加或剔除 |
| 交付 | 技术报告/表图/索引/独立复算/失败账本/包验收 | 所有必需项通过后停止 |

E3/E4 独立放行，E3 不等待 E4 出方向；E4 不因为 E3 许可缺失停掉开发。默认先推进 E3 数据与主管线，同时准备 E4；一张卡的正式运行按资源计划排队，不并发抢占。

共同模型配置最多默认和一个有明确学习/资源原因的修正方案；E4 CBP 只在协议允许的1e−5/1e−4开发选择内收束。开发成功不是“必须超过所有baseline”，而是有学习、无明显错误、机制真实生效；正式效应不是放行门槛。

## 8. 必要测试与独立复算

测试服务研究有效性，不追求代码行覆盖率。E3/E4 协议已有最小测试表，全部落实并保存结果；重点包括：

- **时间/标签权限**：未来标签扰动不改变输入/选择/推断；未来流不可读；城市/机制ID不进网络。
- **数值/坐标/mask**：手算恒速、坐标往返、padding扰动不影响有效预测；loss/米制误差分离。
- **回放**：真实nbytes、拒绝超预算、首次接收计数、恢复不重复接纳、淘汰后不可从磁盘找回；双库重复占两份。
- **共同起点**：权重/optimizer/规范化一致；Frozen不变；R/C零替换率同路径。
- **E4特有**：C/D响应、posterior/prior隔离、粒子批量对拍、CBP局部moment不伤未选参数、probe完整状态不变。
- **统计**：少量人工原始行可手算；同法对拍差为零；ID乱序不变；缺配对显式报错；AULC/年龄差权重正确。
- **恢复**：短运行中断与不中断在同环境预定容差内一致，包含缓存、RNG、数据位置与维护状态。跨平台误差不能冒称bitwise相同。
- **写作保护**：后处理实际拒绝论文输出路径，不能仅保存一个无人读取的false标志。

最终聚合不能只读取训练器输出的summary。另写简短独立复算入口，从样本级原始ID重建主量/分母/配对/区间/恢复曲线，对照技术报告。复用M0/Frozen/面板缓存既不重复训练也不增加独立n；cache key覆盖模型、数据、指标、环境、候选、粒子RNG等实际依赖。

## 9. 执行器、恢复和结果暴露管理

实际实现有限持久执行器：单实例锁、运行manifest、唯一run_id、PID/创建时间/命令/cwd、日志、heartbeat、原子STATE、阶段边界checkpoint。用户/会话重开时先核对真实进程和产物，不能依旧PID重启。退出码0不是完整验收证明。

建议状态链：`INITIALIZING → DEVELOPMENT → PREFORMAL → FROZEN → FORMAL_RUNNING → VALIDATING → WAITING_FOR_USER_OPTIMIZATION`；真实外部阻塞/技术暂停单列，保留恢复入口。它们是要实现的状态，不是已经存在的系统功能。

新 `WORKFLOW_CONTROL.json` 至少包含：

```json
{
  "mode": "experiments_only",
  "authorized_extensions": ["E3_AV2_v1", "E4_LONG_WM_v1"],
  "writing_authorized": false,
  "manuscript_export_enabled": false,
  "stop_after_experiments": true,
  "max_concurrent_training_units": 1,
  "paid_resources_authorized": false
}
```

入口应实际读取这些字段并fail closed，保护源码参考和任何已存在稿件。不把旧批次/旧collector作为新扩展入口。若目标机没有稿件，记录“目标机无稿件”，不伪造来源机文件已重新核验。

DECISIONS 追加记录：时间、问题、证据、候选、选择、理由、正式暴露状态、影响版本/单元、验证计划；执行后追加结果。STATE 指向证据，不能把计划写成已完成。正式评分可以按预定检查点评估，但输出对调参路径隔离；后续设计不能倒记为解封前。

技术中断保留原尝试，优先完整状态续跑；不能续跑则同配置独立retry，记录继承关系，不覆盖原目录、不增加seed、不混合局部结果。NaN/Inf或模型学坏可能是算法结果，不自动当技术故障重跑至成功。驾驶碰撞/超时保留分母。

单元状态和方法组合应由manifest校验；缺失主数据时结果标PARTIAL/INVALID，不能填零。只有证据明确的工程bug才按影响范围修复；一项阻塞不阻断另一项已可推进的实验。

## 10. 最终交付与停止条件

每个实验独立输出：

```text
results/
  RESULTS.md                    # 技术结果，不是论文章节
  EXPERIMENT_HANDOFF.md          # 已完成、局限、复算方式、用户审查事项
  PACKAGE_VALIDATION.json
  evidence.json
  completion_manifest.json
  run_attempt_index.json
  checkpoint_index.json
  artifact_hashes.json
  resource_accounting.json
  tables/
  figures/
  validation/
```

一并交付实际运行命令、依赖lock、freeze与源码、split/数据获取说明、逐行指标schema、失败和偏差记录、完整checkpoint索引。原始受限数据不因交付而公开上传；提供合法复现路径。报告至少区分训练、部署推断、研究评价、失败重试和存档成本；未测电能写未测。

E3 技术结果包括阶段×城市ADE/FDE、首次掌握/相对遗忘、新域学习、回访曲线、缓存/训练暴露与成本。E4 包括历史预测/成功矩阵、标准探针起终点/曲线/AULC、R/C与D/R对比、平稳控制、carry诊断及维护成本。

全部预定单元及必需检查通过，即使无优势、无遗忘、方向相反或区间宽，也交付并停止。E3/E4各自完成后设置 `WAITING_FOR_USER_OPTIMIZATION`；两项全部完成后总状态同样停止，`writing_authorized=false`。不自动写Discussion、正文、摘要、投稿信、编译或导出稿件，不再添加新算法/任务。

## 11. 建议随三个附件发送给目标 agent 的启动消息

> 请按上传的 E3、E4 协议和《E3/E4 测试机器工程交接文档》在当前机器实施两项实验。先阅读交接正文、校验并解包其中的参考源码，核对机器、已有进程、数据来源和许可；建立独立扩展工程。自主完成设计收束、实现、有限开发、独立 preformal、证据充分后的正式冻结与运行、统计复算及技术交付，不要只给计划或每个小步骤都询问。E3/E4 都在当前实验机器执行，不重跑或覆盖 E1/E2。记录重要决定，保留失败、原始数据和完整恢复状态。不得自行付费、接受需要额外同意的许可或公开上传受限数据。两项验收后停止等待我审查；全过程禁止论文写作、合并、编译和自动稿件导出。

此启动消息是供用户在目标会话使用的明确执行请求；本文件的编制本身没有连接目标机或启动任何实验。

## 12. 来源核验入口

两协议已给出详细一手来源。目标agent实现时核对所使用的具体版本，记录访问日期/commit，不沿用“官网永远不变”的假设：

- AV2 数据/许可：[官方数据页](https://www.argoverse.org/av2.html)、[用户指南](https://argoverse.github.io/user-guide/datasets/motion_forecasting.html)、[安装下载](https://argoverse.github.io/user-guide/getting_started.html)。
- AV2 schema：[官方源码](https://github.com/argoverse/av2-api/blob/main/src/av2/datasets/motion_forecasting/data_schema.py)。
- ARROW：[原论文v3](https://arxiv.org/html/2603.11395v3)。
- CBP：[原论文](https://www.nature.com/articles/s41586-024-07711-7)、[作者实现](https://github.com/shibhansh/loss-of-plasticity)。
- SUMO：[TraCI执行模式](https://sumo.dlr.de/docs/TraCI/Change_Vehicle_State.html)。

本交接不新增外部文献效果主张；修订值属于待验证的新实验设计，不是原文已经证明的驾驶参数。

## 附录 A：参考资产清单与校验

下方由打包器填入原协议hash、参考包hash与清单，并附解包脚本。参考包不含任何E3/E4已完成结果。

### A.1 输入与参考包哈希

- `E3_Argoverse2_Continual_Prediction_Protocol.md`：`fe725ba08e273880b293f691503103e78667a7db7944e0de358c03551db02b33`。
- `E4_Long_Horizon_WM_Retention_and_Plasticity_Protocol.md`：`6abd38272be857d3b283c0504f2024822d78b4fc77f0896b85fccd1d0631213e`。
- ZIP SHA256：`a9dde8e8e5e8b35af5aaaa8658d349cc0965b656ac2ca7d21ae296bc04bea0b8`。
- ZIP 大小：68,787 bytes；包内 34 个文件（含清单）。
- 来源完整 source-set hash：`997fe9ba60200c66ffb3d3af1d447d4ff31cec4c40c2d8094c4f5bd4f85c540f`。这是来源索引，不是当前子包的 ZIP hash。

### A.2 解包方法

把下面 Python 代码保存为 `extract_reference.py`，在三个附件所在目录执行（用目标机真实 Python 可执行文件替换 `python`）：

```bash
python extract_reference.py E3_E4_Test_Machine_Engineering_Handoff.md reference/charter_v1
```

脚本只向全新目标目录写入核验过的文件，不安装依赖、不导入参考包、不启动实验。随后核对两份协议原文件的 SHA256 是否与 A.1 一致；若不同，先比较版本差异而非混用。

```python
from pathlib import Path, PurePosixPath
import base64, hashlib, io, json, re, sys, zipfile

doc = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()
if dest.exists():
    raise SystemExit("Destination already exists: use a new empty path; nothing overwritten")
body = doc.read_text(encoding="utf-8-sig")
pattern = r"<!-- BEGIN_REFERENCE_ZIP_BASE64 -->\s*```text\s*([A-Za-z0-9+/=\s]+?)\s*```\s*<!-- END_REFERENCE_ZIP_BASE64 -->"
matches = re.findall(pattern, body)
if len(matches) != 1:
    raise SystemExit("Missing/duplicated archive block; obtain the complete original document")
payload = base64.b64decode("".join(matches[0].split()), validate=True)
expected = "a9dde8e8e5e8b35af5aaaa8658d349cc0965b656ac2ca7d21ae296bc04bea0b8"
if hashlib.sha256(payload).hexdigest() != expected:
    raise SystemExit("Archive SHA256 mismatch")
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    names = z.namelist()
    if len(names) != len(set(names)):
        raise SystemExit("Duplicate archive paths")
    for name in names:
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
            raise SystemExit("Unsafe archive path")
        if not (dest / name).resolve().is_relative_to(dest):
            raise SystemExit("Path escapes destination")
        if (z.getinfo(name).external_attr >> 16) & 0o170000 == 0o120000:
            raise SystemExit("Symlink not allowed")
    manifest = json.loads(z.read("REFERENCE_MANIFEST.json"))
    if set(names) != set(manifest["files"]) | {"REFERENCE_MANIFEST.json"}:
        raise SystemExit("Manifest membership mismatch")
    for name, expected_file in manifest["files"].items():
        if hashlib.sha256(z.read(name)).hexdigest() != expected_file:
            raise SystemExit("File SHA256 mismatch: " + name)
    dest.mkdir(parents=True, exist_ok=False)
    for name in names:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(z.read(name))
print("PASS: extracted and verified", len(names), "reference files to", dest)
```

### A.3 文件清单

| 文件 | SHA256 |
|---|---|
| `REFERENCE_MANIFEST.json` | `00c56fc6b175502d5fecbf68055b3659e93ac7666025bd3d9538700b26837d95` |
| `REFERENCE_README.md` | `4f236869f6d1df7181187f4545fd35d1a676e09ffaccd3528ffa2a74868294ad` |
| `config/charter_v1/E1_61001.json` | `aaa600b34c10e0ffc600a4e5996d589faa96b04bc833a34b748aaafd3c3510c3` |
| `config/charter_v1/analysis_spec.json` | `bc3c80c24003d0d0bd405d602ff13c41b3682e00646faca0e7f5c02d2d51f0d0` |
| `config/sumo/generate_sumo_network.py` | `be47d7708630e20ad7d0601819ed898b78a683322d68eaf01e310d097a0f7f71` |
| `config/sumo/ramp_merge.con.xml` | `0075a953b7899acc31ec6ab97e113b559f147ba1f5e269b9bab156c2e232543b` |
| `config/sumo/ramp_merge.edg.xml` | `681f2243dcb59b68462867a8d3934b330ea5d7058599091af15e491f0bcfeb86` |
| `config/sumo/ramp_merge.net.xml` | `f8de68b4ba1e760c49b769de5c85a1ff077205126e9041e8094c63211899ec6e` |
| `config/sumo/ramp_merge.nod.xml` | `2a80e1dd889a01f51c13aa73b24a23d18bab0a1e7d64e281392c7672fbf0b934` |
| `config/sumo/ramp_merge.rou.xml` | `5b36e68abbc3c2edf6716f796d98482e670076672813bc89271baaa52a40a6aa` |
| `config/sumo/ramp_merge.sumocfg` | `36c37b159e8a8b2d6f2fd66ba2703e205029c675365cee135b76c867bd48f3f4` |
| `requirements.txt` | `730f78c697dfc8461387e1eec589b6960357ec89a9ff862f1775b9af8e874efe` |
| `src/__init__.py` | `9f18f26285f4e3d09261311cf3f63b5aa7b949a783e214d44175a89ff4c7b73a` |
| `src/config.py` | `daf8cbedba938f53046cee14559c244b4c4a2bd55eaec828c5e7870d18d03210` |
| `src/env/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/env/regimes.py` | `d6d35aa8a4602a5cdab76607e3ff5e4c28306c4f9d253b45e5fcce64e1e35dfe` |
| `src/env/sumo_scenario.py` | `3e550a31a4295116d7bb2575df8ced2167ab53847e88a5175d3a9d0ee4aff149` |
| `src/env/toy_env.py` | `d34446fb328a72aac016d1b24fb550ee76cc039c382129f18a9f3fc589947590` |
| `src/eval/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/eval/audit_matrix.py` | `db1e434f5cd0a19040c622ae4e1b6ced11de1fe3ba653c745c47b5d8021f858f` |
| `src/eval/paired_analysis.py` | `30d425a71e66cd2761d9c0e58fd62e9ce4028034089b6827f710bd701cf3fd11` |
| `src/eval/ranking_diagnostic.py` | `066a6d9fd52e3db34d8821976b476e62c5e145f3a8cf4f96965a4ded4988a0d5` |
| `src/eval/stats.py` | `9101aa455b3febc871ca87f7b0532f4d116b10217fe0f901a92bfe768f21ee27` |
| `src/model/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/model/buffer.py` | `59976e9653954d71b97b96ee414f2f1856cfb6a8187f102100d3e100d4dcedbb` |
| `src/model/planner.py` | `fa3e8bd00047492caf516b7741d9084c4ba85463c156062cc233fdcfcce86cd3` |
| `src/model/world_model.py` | `62fb6753ec5c8171397910fdd04b28d067b35b761661d16e47f7f4288ca4e085` |
| `src/pipeline.py` | `520b528a55a27a2bec2845a9d70d1283db21a6ef24eb9e50e02b804ebc4561d8` |
| `src/resources.py` | `d7243f3dd41c1676ab8c6b7d59a7ed58258b692bbf95403760154a95b01de43e` |
| `src/run_io.py` | `5a13ab9fc11917f2ba95eea1bc74cd9124637d2d14d9c50b610cebe7ea2ef382` |
| `src/training/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/training/data.py` | `6a41d95cca766e74835bfeac58a8f2d1399eff01b66c9cebf390ac2a2e451e1d` |
| `src/training/identifiability.py` | `0eb0482f2cacb6e896ac344be36a5252261849a88e155bc80370d3d15ae09ccb` |
| `src/training/trainer.py` | `1424a815cd159851ed9cf4ed03c60d2cb5be9a0201f880999027443be0679a46` |

## 附录 B：内嵌参考源码（由脚本读取，无需人工阅读）

<!-- BEGIN_REFERENCE_ZIP_BASE64 -->
```text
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
xtTHYUpRYm4BUUYYgo2w0Ud1GABQSwMEFAAAAAgAAAA0XXkyMOcRAQAA7wEAAB4AAABjb25maWcvc3Vtby9yYW1wX21lcmdlLmVk
Zy54bWyzsa/IzVEoSy0qzszPs1Uy1DNQUkjNS85PycxLt1UKDXHTtVCyt+PlsklNSU8tBjIUFGwUdXUVnm1sf9q69HnTzic7up7t
2PF+z6ynvVNf7F32snHykx27n+/ar6CrC1EN0qiQmWKrlJuYmRefmaekkFaUn2ur5KikUJJvq+SlpFBQlJlflFlSCbQeaHteaa5P
Yl5qMZCnpFBckJoK1GpsAHSXPlbbu6G29/dAbH+/pyMHqF3BQOH57C0vFvZAXPN+Tw9Y1FDhadeClw3zYWo7cTgzv7QE5k4viDud
cLvTCKc7n/bMBVsz6+nObUAHK8DMVng+q0UB4iCgewk6qSgxtwDmnCAswWZEINRs9GGxBwBQSwMEFAAAAAgAAAA0XYchVclcBAAA
dA4AAB4AAABjb25maWcvc3Vtby9yYW1wX21lcmdlLm5ldC54bWzNV01u4zYU3g8wd+BwW4sWJcuRjSiDJpkCEySTwSRpuzBgqBLj
cCBTLkUlzgm66Xp2XbQH6AF6oEF7iz6S+rNjdzSbIl4YeuLj+z5+74f24ev1MkP3TBY8FxGmxMWIiSRPuVhE+Ob6OyfEr49evnj5
4vCV46AFE0zGiqUoF8hzvbHjThw6vvb8qRdM6YRQlwa+940bTl0X/fSI3iQZXxUMXd1cXCLBVJILAFOIEu+AUIjavjvJxS1flBAe
qCCgJYrpuuARvlNqNR0OHx4eyINPcrkYeq5Lhz9enF8ld2wZO1wUKhYJwwj8pyJ/Fy9ZsYoTZtfP88TEbCIV5TInaSZJyobrIh3u
4UBgDZuzI/gccrEq1ZE1zAuRp8y55Rkr0H2clSzCJ9PZTQFaztZlLOjsUrBTye/Z7PPvv/7z2x+z93enf//51+dPv8wATnFRxhl6
yGWWoiWEylBRynv2OLt++/38pHaY6wiQjPkP2nF+oR2LeeX5Zr1iki+ZUDoiMJ/po81kvFzNl0wuGAGOBKTEwy5xli6ePXHg+JQ4
+AqW6Nw8d/qJLp8O/cNhXT6VnZdqq5zsG3Ow53suaJWtczUHqV58LIXJULHZKo4qpYhlXoq0SZuSJdtMcLMZBJQwapyUqZhn9Yag
g9vFgTmyr4lh1XGsC3h0J50Ho64OcmLQTg2YhkEZX3J1DZSvVoyl8IoE4P4/D6W5roWtKZRV+/Qwvby9LZiKsEtcdzDS3xhpDY61
yrF8rFbMV+h2vXLJF1tezqjrZ91WMv/4Pob0M8VkhF8Z+SsieoggDtJMz+bgelspGWEuwFnEGe4mNotF6639uUjZGqAxKqzCvoXM
mFiouwiPyGQMa3fxCvLuhWMSjAf+iByMkRdOyMQb+CEZuZ160HyOdnCjX8WN9uM2Dje5uZZOwy3Q1fWE2za7ZczFnAsgKPNlhL/F
SOURPtO6c8iQgtRQdzfVamsftpZgw9ekt2bbUv+SkgYQer0me2bJHvcmC3v7sA0o2KBunCQsY7LqEdqRu1UYVcW6KfcebNpg0y9h
b0EZrWqoPlrpeVnr9GFHUr3dMpkx20MiCp06aRNKA5eM6MChJAhQt1P2FmA99QyqrrpHHSdlcTpnIoWBZasEI+BaDQwuknPgWURY
P6vmuVtUxhVZmcYk7Mi0AXi8E9DquxuyrR+0mc4nPOos+WTcpMyG283lrOZSJ8dw8f+Di00S2ui/moadbageI5tlZNWpa8oQ9MKQ
hFQbQWiMkW+MwBjuSBsjvXIADtrwQ5PgyYE2PGoMGmi1fdp0s5a+Niz9brVJ9nPJCtUpMgnXElyjOot6juf6JNVNou+Wzb7a2k77
b29v7J2Z+LCzKnRtV5noVYfWf+AYrbURegPHJ+6ke3O1vyKrHm3msO7UzUGnAYxKKm8e73nc3hUph4uxAAIK/hZF+KI97xMYOxZ6
YNAWw92LsQ/FXsf9UL6CvL1J+wm0h6/5jQZP/wJQSwMEFAAAAAgAAAA0XZUgEhlkAAAAuwAAAB4AAABjb25maWcvc3Vtby9yYW1w
X21lcmdlLm5vZC54bWyzsa/IzVEoSy0qzszPs1Uy1DNQUkjNS85PycxLt1UKDXHTtVCyt+PlssnLT0ktBjIUFMBMhcwUWyVHJYUK
WyWgjkoQqY8m6wWWNTbAJe8ElrfAKR8Eljc0hcjrmkBU2OjDXAIAUEsDBBQAAAAIAAAANF2qpnwHVgEAAOYCAAAeAAAAY29uZmln
L3N1bW8vcmFtcF9tZXJnZS5yb3UueG1stZLBTsMwDIbvk/YOUe5Lu40hmNrtABoHNi4DidtkEpNGNEmVtGv39qTtpg2EOEEPre36
/53PbbJsdE726LyyJqVjFlOChluhjEzpy/NqdEOXi+EgcbYq0ZPQbfy88SqlWVkW8yiq65rVU2adjCZxPI5eN+stz1DDSBlfguFI
hwNyvIJwbuwTaPQFcOwb15ZD2Y0/WvpKWyZyxwRGjRdRP3v3rnJkIaeL1jDZPx8KJEqkVIMBiYKS/V0O3qe0CHc0Eh0leXiWWUpn
LZmGZlsgBsk0Dvn5XAQ4xzylE3ZNicAuvmKzsAuNToaFHO774m1r45XUkNLWgpRQtVFo1co8QNHv8MKZg1vZPLf1xorW4dFB5T2N
vkO8Af+QgdT8DUd8wRH/M0dH0n2kjgSl3XVZGCskBg4HugiHVmYXyif0s6B781XRlZT5RQQZgvhJdepOjv9NCD8BUEsDBBQAAAAI
AAAANF1JJJi+6wEAAB4DAAAeAAAAY29uZmlnL3N1bW8vcmFtcF9tZXJnZS5zdW1vY2ZnbZJPaxNBGMbvhX6Hce/7pxVEwiZFCoJQ
vbSCtzLdfbMZ2J1ZZmaTeKuHBgtiRazFpAgVab0YI4KHmvplZP/ktF/BycbdboJzm3ee531+M+/YW/3AR13ggjDa1DYMS0NAHeYS
6jW1p3sP9fvaVmt9zXYYbRMv4lgqIVImKhp9QZpaR8qwYZq9Xs/o3TUY98xNy9ownz3e2XU6EGCdUCExdUBbX0PLS/kblD3BAYgQ
O7DQ7zCnyKg6iyhghutzwwWzL9xiv12nMVRVa82724SGkWwtgmwKUm8TH1AX+xE0NY6DcD8A7oGhjgx1B80stZxFEgq1+I9cndbk
tnkbY0sSQNnkADxCS7t12xyoW1bvWbW6kBDqPlBPdiqXsVmlVK3tkDMHhFAzKa13dB2lnybJ24/xm9fp1a/Zh8/ZzWX2e5BPX8Yn
37LxRXI6+XP4Ir0Yx+NhPj3Op6P03Xe0i9sgnz+IXCJRfP4FzRFQPDjKxpP45hTpehngMN8n809hYKcYefkqELAuVIwrZDbH1GXB
Po2CA+BLsAVIcniVT4fx0Y/Z2dfZ8CQ5v0YuhJjLiEM+fRWPrpUICQBX3YODGjWg5OznnHyP4+1HKLscpKP3/xTHNd5FcEnZxr6A
2kMr+epcbHOV1TaXPrmq/AVQSwMEFAAAAAgAAAA0XQ0atCR2AQAAMAIAABAAAAByZXF1aXJlbWVudHMudHh0RVHBihsxDL3PV4jN
QhNKnCaUUgIJlKWQPWwTaHroqeOOlYxYWzKyZ7fz9/U4LeuTbD29p/c8gwdRBIcR2SF3hAkuopB7hE44q3iPDpzSC/F1+Srq3TKI
Qw/4J6JSQM6mmcG5DGQZAfmFVHh6hjkLfP/xdFwAI7oEwn6szBfSlEuliKbhIcRxv1ubzccmi3b9frcxH5o4jjb4/e5TqQv/xAOp
Q7ZKcmOaS8wkbP1iWwAAawOPnLL1/oZem/Xn93BRCdDnHNN2tUpDEOO8Godg2UGwzwhpKAm0U6uF1a1YXgdqK2k5trSF4fTlfID5
We3DI6SeYoJXyn31U+Ucpaz0e5h2Wpg6vDFwEipJnH6eD8dvlcHmCn+XSlziUxlT7IrvEegCLYUoWqJR21ELlIAllw8Z2G3/r4Pm
amBKfwK+Ee/u7t8u2/tJ49fh+PR1VWXuynQlBZjBwJ2E+kM1x6I7ygD0L7vJ0M1ltN2zvZaAMFq1Gf3Y/AVQSwMEFAAAAAgAAAA0
XUJ6xrFPAAAASgAAAA8AAABzcmMvX19pbml0X18ucHkBSgC1/yIiIlRJViDmjIHnu63pqb7pqbbkuJbnlYzmqKHlnovigJTigJTl
jZXkuIDlj5fmjqflrp7pqozku6PnoIHpqqjmnrbjgIIiIiIKUEsDBBQAAAAIAAAANF2eQpLzVggAALETAAANAAAAc3JjL2NvbmZp
Zy5weY1YW28bxxV+568YbF5IlGJlpXJTAioiFTHgokmMNi1QFMVouDtLTrUXZmeXFu0akBNLlhzdgji2ajluHNdugNqU3DSBokv9
Y8JdUk/6Czkzs7tc3iIbsijNucw537mONE07Xd7onLTCO192T07Ojh8YxCe6RThHP0Ph1t7p0hr68+y7v0Ph9mr4/Xc/LH2Uy7Vf
fRGt3ww3Pm8fLLUPPwlbj6IvnkaH22fHu9GLJ+HxVvvgKNq72/3/x+HaRnf/487dr1HZDBy9PG96lF6j8yhc+Ue4/BT99g/vv3d2
vN553AKd3X8/Cfdvhtub7YONcGUj3NoRt2maljM910YYm4EfeBRjxOy66/mIOI7rE5+5Ds/l4rO/cddR/KkjlCcC6VERmYxaRhER
bjDdVwJ14tcsVkmYr8CvuVzu7VQop2B5x2n8xnVMVi3nEPxziE3LiPsemkGa7zaxR+w6tqlXpZpkqDHuu14Tc5/WeRkxxwfOC5OS
VveouB88GCBPS7Lhl5FpuUQcTZam5JlNFjGtM+4adFBG6fRoldkUk9SopnBVy9IqKc1xcYZsUWLgKqn3bn1zqqS0WsShWK8Rp0qx
DXcnt05NXxwF0rvAYmVhqjHDoE5q66+UM26FY8dlnGb9VBfaTGBi9BEUKrxGIAto1cULzKE2JIAOIFRc1wKuD7yAjjLoA48whznV
rE2cUiOxKPbS6913gU68KQ8rxNdrmLNrqdMXfyEJQR1uoRzXqYfrNcJ7oExOKn164HnU8bFH6xYRqQGhztwQu8rph9jqgTM1HcdK
dxsUEgdOqdcgVo8+OcrDucA0qZf17w106fKl91H7YBP9nnLQ4TIPhcsv24f/CbfXoXjDF/e7dz46/epWp3X/7HgV6i7a2QNzqjYY
jbqtx9Hn+2fHa6IMlT5R8ycb0CWUJBR82Pr+9PZW5+7L8Hgp3PoUBKKNVvfZSmf3HjQQUB0ur4ZP9qOdzc6DW91vb0Gb6Oy2oi9v
hyvfhK0HUPzi1vU1Ldr9X7TzWXj7sLO5f3rzfvhqR4vWP4X2k9yukzrRmd/ElSaAnmYSBqzF/1GQXIGsdfoxqbkeu+Y6A4XmYJ04
BpPhTEi/lBSi69TCnEIlWlDIcC47R96gJgksH5tEF9U9YxG7YkDN/WUCKqaIJi7I75Ol6aJIXPENfpKHQP9rQXnkch9fxZyY1G8O
p0VM1l3bhH6ULYQLWXrVFanRIyqPGsy1ZGvEPmFWFRzDdqas4yt6XLJhYR+6gxtk7rooynFUE4R87OuCWBRTit10Wl/8PNyAqNBw
PYN657InMGuzc7NaEWlzs3PiY3Z2VotRBY8pABP3SFWdqu8NdkrZPkdXb8IgKtZsvrZR0GJ8RizRQ4VVHhXoNqBR1wEKcSIAxjbx
qsxJ7CWBwWSHoMRX1qS5ODAtgMdzjUBnFWaJQoDpYbLFtJdzmERaDIFBdcbVWMnm9MXJmJ4ZPK8BVIYbyqcqO7PHDDpQRcSzXz9+
MHKvUUdgAu0vgH4DuInfTGa6Cru4YwmcRmTgZUPImIwoMLLJ6IteP9hsJ0tvxYOsQi1q4KAu/K24gWNg17Ga/RMkG32YUFgP6Lkj
JmsCdRrl3qYwFo6UQ6WCGKxQy5nhOVYyw1PoOQ0Drjww6sZq6GdTSipyhkAQs8NkrIYsk5Kvq4Zb7u+8YxX0cSkNVA66XnsZD13K
ogRZfz6URyfIWHUjuSHxhOq3ZXxt6tdcQ+1l1ERiZcRi28zrFuyTYnlUlfh3uTkW0MSvkabUaConpCTkDNgg5EqQmAbPC+a8kC6U
PLF++XTRz1NHdw2IzYwW+ObEW1qhkGrwKCzBDlINW9ydLxSl2nONbRLbGm0sfLznOhQMEx9jTNdNgZ68MD1jptSFGEewikvpnoBM
CBDpedhHErIlugjdAjT2S6l8bg4fSjm1ngtvxEriN+uiD1Ud16ND/HRRp3UfXZYi73ie643WCaXAaZYtr50+XOo+u4muNOXrp7t3
FG7dUy8h9WASj53Vex3YWjafigeOwitfQKdHO93Wv8KlY60wdFccfmF7SYx9LHIgX//JyMNgRNdvDKlS4UjSwKwmSZC6pPIEKLlM
GojXV55TyxyTsf0RhLeXWuvClaPO0Wew90V37ij3u9snnd2d9sFh8oaDd1vn6EX31Xb38Xr4avn08RGg0t17qkQ7a6vRw+ewyonn
XKI+k/pXPQYbikRA1oYR2HWeV68zaS8kOXW4eP4RrjM2c4lYnBZh/oi6nZmS5AHkoEcLp3sQleMgKajKSCiXXmc7d5xekFagS57A
9gWrjBx/RQRdJxAPSkfqKIHVdl/6QlaLSoB9gvi+pwITC8tICiJMZgfmsqPTvFJXVKb056bKyT8JBpWSpvZHZ8FxrzpCD3NAlBmw
BMq2Fl9RRtfjn25kso8HFUiVKvWHTUp53hB0LIoJ12Coc9SWwUbz57+95xGs9vAg6Dx/1j74b/TN1/CQh6/o0TakR+fhP8PWo87L
o/DRJ+llsgXLyzgYpqAu9d+fB6N71okQLAD4AncF2TDyI9AHHUW0MKK5/AS2MaDSxAycpesLNwYKmseAqluKCDZ16kFMM94Jp/IL
kJyNuINnq1JlZyIk+AWfMhbKBB5FvT9YIMA3an2rcAyPD8PV77onz6ONr+DZFreoJGDi3TqPVACi1e00MOohl9QfINUQbbu/4GPz
GmMqQS1//SFTZ8r+QqI6ZgT9Yhsc0i8O842UW8oKZrFgDZVStlqKkuW8QtHmgImSJJaB3ASTxEF2APtphcq+9XOJXEWxc22oezaG
TITcHHIHzvJyzQSfCoK732RosQVEoV1JxhFuS9khrYnGXJ89PwJQSwMEFAAAAAgAAAA0XQAAAAACAAAAAAAAABMAAABzcmMvZW52
L19faW5pdF9fLnB5AwBQSwMEFAAAAAgAAAA0XRFB1PIHBQAAJAoAABIAAABzcmMvZW52L3JlZ2ltZXMucHmFVVtvGkcUft9fMSIv
uMUYO00qWbVVW4qqPlSq0scoXa3M4iJxExClaVVpfcGAAwY7voKxjUVsbKmQKi6GBRupPyXZ2csTf6FnZnbZ9a3lwd7ZmT3nO985
3zcul0tdSuHjpUEvExfng2Fx0Mvid3ksb6r1Kj54O+iVcOFc3ezgwq5LaXf1y6Z+dYKbHT19Th46LU3uq8sFXL7WSsvsS/10GV+/
dX2WFjnun9OvvY+RJp+olUOIxY2imbFZpPQr2taeVm7jYg6i6NcrWvZMK658lhbwoaxVJf3y0Dj7MIYbWZyqk3iZPdhT5JohlWAJ
2Miy28WrVa3cUI/SJNkoUtp5femKnOmn9cYZmkUsurqVAozqxgFOd03gmZYhHRmShHPb7FuGHfdTRrWLC9t45aMir5mHr97hbF65
ymtXDchLcAMB/SJerRPElAO9mlPaMtBoYqgc4bKMGyV15z3u76jlvpo/Bm5JLpfLxQXi0TDi+cCr5Ku4yPMoGI5F40kkRCLRpJAM
RiMJjp3xC0lhLiQkEmLCOjR8xXHct/aC/kXPaRd/FOJCODHJIfhBuv9tnCb/jYvrJgWFRXXrAwAlOEmAR+hNUAz5+XkhGIEesgB6
v4xT751hcI6UHxbj8yIKRpJiJElmqbg26OWc+V3GzoVR2iM0tT66yNCkC4Z0aObuyVg+ISSxxDMQkSaHUNPIR6aRnobm4rTMIg16
5Vk4Fony1slP2Qw9C2Om5hagM8ZZy4pplzKJAqGokDQzsYljA2dUO7SRNaYNpS3p6QtSRr+iNxcAudIrOUcKUtIov4iC/7Xwxhkd
TSGf9wndDQu/8n5xTgzZW4+9PoRYfnVfwrVTVh2hcSzx8wTEhaxMGkp7VdvKMSjDcMLcjXATXh/d8ouJYFz084mYKPrt7fEnsM9x
z5999/0Pz36CF7+z+ZhxTd4YG7fN0dS4d8Jzo64pKGfEY08FCzH7HyF8Xt+DIaymcX8AML8YgKqCET4kRERWm5uZ0iRKJOMeNC/E
+GSUF+ejZlEeBM88HTmejZy1waF7fhYIiAHasg8jJ1EjaHSaPd2VjymT1SMysPKJo0/U7Mjx0TuQ0KdMBr3wecZfDsWj7jZx8UEJ
aZt/Ma8ZU+vnkI85DRgS2ImZimWy+SDDboFU2qZtMbSWSDK40NQvYLZyerWu1WTTB/brtjizeXW7cyMD8f79LBwyI1YbZOlArLQ3
nXpWd1qQYAap2bxxXMG17aFcQYVEqMjUJFWbZeyLFtH0fwwm05zRF6z9L02NOu8GUlCzwyCbV0hp2eqwmYU6zy0RM6UGoqFQ9DUk
inmdk4m+QO7bQwIs8JagzD03nZeREcs6aHXUNEpKNzVkC6hiJJG7qr3JXkJn4V6xOS+ukQKul/T+OpCnn57gwrrDqJJiPEw9hCk7
GLg7XtPEYeDm8DvmAX2DmLD436KgpbCJeHIoi0eItU1vrbLOAUYGFt6ACwN1ZutgWSvR1hGCnbpG4IHwMTs3jHwD92jMa38B7N4B
D4SPgwk6ZxmN3YudsU1dAQKbDfzSkY7ux0W4UCNMv+5wMOIGm3TTjzwEzNCDwX/Yiu5BcGY/93f6YWfQGhLOb6kLGyBN0s3aBWni
ZYWo+HSD+fetEXRcrCbYce9T4IFmgoK+oiZNwdxl4WEkbAhxpqZu/zm80FmPjd0MlnoAySgVmHHh4wO4bJjSb4GBO8QB5imA+RdQ
SwMEFAAAAAgAAAA0XZdyPOJFMQAAq5gAABgAAABzcmMvZW52L3N1bW9fc2NlbmFyaW8ucHnVfWtzU1e24Heq+A/7iqobCfySA2ma
iVPtgDvhDgQK6HSmKM+xbB0bdWRJI8mOGYYp8zCWwcYm4W3zDA+HDjYJNPiJq+5P6atzJH/KX5j12PucfR6S7e7kTl0lhaVz9nPt
tddrr7V2JBI5/qfDR8QucSKf2H9QWJMT1tJ1a2XSGr+3fu47a/FtZWnNmlmy78z/slKqXH9QXnpuzd2vXH31y8q4NfVX8e/Pfy/K
C0/WHy1ac4+qc49+WRn7j+Hz27dt38bFqs/OVc4vQt1/fx4XzVD8d00f0t/fQ8lfVu5u39YorOkla+6up8fRh+XVG1DLmrhRXX0G
z9f/ent9+AGMs7wwbN97BMWskadchRoarz4/J7p6spneVF9zYaA/29xF44DWJ1/Y1xehGozRnlmySm+h2/LCcvXdPDQNfRTziVQ6
lemDdqz5xeroC3jMw7AvTlrT7yt3L1rfIViqzy9a76/8ffg6/L99m4BPO1Q/nTLTSaw7M2tNzlcfjVfHL1jTb6xLI9boJIy5OveD
Nbq0fuvN+t07v6xMfwpVMtlGVau8ds8ePwe11n94W16YgHFZl2e5ijU1bj98xxVpLtgjwLo6PGI9mahcnxVdebMv1W8WmvoTqYyR
TmRMI9HTY6a7oI/ywlVRzJ42zMyggJZg/tboqn3jFUMLuq3cuFOZXoBXMN3q+0uVsR8qU5f+Y/hc9d2D9R9eNVtzY9bILHeKEy/B
GM6Vl56sD9+Fn/bsI/y5DKN9VJmesx+O4tQEzmDlrn1jBCBnf3vfGl1mcOJKUnvWT+dhocoLVxSewPoQbK3Jm9al1+WlqxL+q99Z
YxPl1YnK6lwzDhMWZm0KQNPMKwMAKy8swUQqy5MKdS/P2jD6ufcAc2vpmcLS0vq9+4xg9q2n1tqt6upsdW3R7R4wsSkunNFZIzPW
0g2Fy3erc6+s1Rs0/2+r8+/sn86LwQKUvr9+Z8Qeew7DgG7LqzMADOvaann5SfXxXytLz+x7D5rtK99Wlu/Bi8rjVwAL+FI002Yu
my82583+7GAiDSBj+Npjw/bMmDV5y776nFejvLoGC7xzJ498507Rk8g39mbT6ew3gKlquJPnYUFhT3ApUciZZlL0Z5MmTLu9GZdj
uDr6xjvXVpE3c+nE6cZitrE7n8j0nIJpEg3oKiQGzePFRNHsooVcu2e9vL1+dxI2DXQD+LR+YdYqXZL4YU88xu16aQSeVi6/BdDD
asDKl1duWyMlnlekvHxVmLlUAYYkqn97B5RgfXTCvv5eIt7z8/bfrjQzBGG5KyvDVukVdGFNjkHRCGINzaz6/jvY7fbN0fLyW5hu
V2MjDDyZ7Re9iXQBRqsgwL0WEAq7RGXuESC0OHq6eCqbEce++IwxH/DHnpwqv58GanHK7PnaAHDks8mBnlQ3UIHi6WgMdw8PkMeE
bfFPWmHx90vfisryd/b9GS98t28rv79X/dtNBc94U3wv0ivYh/lET0qNxBofgeL8yJ55AUtZ/X7EvvUWtpR171Z5eQKoiEj1I6LA
QPqgnNk7kJaDn7tffn/FGr/ZzAiC1S5P2wsj9p1X27cdG8gUgRx05PPZPFGAifV7d9aXgXAOW9P3kRoIoAZquJFIZPu23jxA0TB6
B4oDedMwZL8ikclkARFS2UwB5yWfZguyQjJRTPSkE4WCWVA1nEcNohdJmyyZSxRPpVPdqtRR+CnfFE/nEJPli0OpQrFBHMlhl4l0
gzhu/q8BM9NjNogTA7m0qQ0iM9CfOy0SBZHJ4VNqq0k1I+mheqzon3wbZfw48ulx44v2wx3HG9zfBw4elr/a95/Qfh00vupogH+/
pH8P0b9fnaAn9O9Xh+g7/XvwixMdX5xQFTOp4v5sJpnCGclnJ9oPHvqs/USHcbhBtB89euxI+/7P8fuXh9u/ahCHO4591mEc+HPH
IWht/7Ejfz6gfhzARmM422L+9D5uS06J0UjsQHCa+0SqL5PNm1zi8/YvOwxCxDagkAPw1BzqMXNF0UF/YFgIRQNqQfVcPtHXn9gn
MlnRkx0089wEt94mvshmQhr9I24+fkyPjI5jx+CxQau1fdsO0QgfwcKDtbCwPjop2ZLOpfvMjJkHkmPgLyNjFr/J5r9ughVmxujs
MGxr+7bD7Qe/ADhDLxFiealMRD488qcTztPsQBEeH2s/fBQf5RP9Ofj5b3/6Yv+Jg0eo7r/B747PcA4Rsy8LP04cg6XBnyQLwIND
He0H8HfaTCTh56efGUePdfzx4Ff4rLsvgvM78T+Odhiylf5EJtFnJiMIC4Am8zAxeAIWBYkYEXbcvkzNdAbLNBwmKBv89DPqItHz
dV8+O5ChJncIFleaK1fnrccXnKZxFMdg4s4wYDIG1CqaER4HTl00fiIUVFRxhJgDLVVhh5AgDavR/rkESOIUQMRfB34hzVydA/4t
EGQCKKd9cxEkJ2fINEXECkf0skr3rOdXKkt/s6auMaeHRtQYgLvbr95Yi68r02+A36OAR3KgdW8KhA0YCbHrYTGEMtQC99pMqydA
Yqq+u4dd4Soan7UfBRnwpviwtR8oc+XGU+vJcxynpBXCujdaffRI4Ly+SZyGIcSbPtoZ37NrN3TSurdfykura0LJicgc7dvvq9du
VddWq2vXqG+SH8ex0+rwuOSNtMBK8Cu1NO3BZuPQ7N6mPf2CBS7mJgQD8fexUvxDeIXC5AhIMgtSFpqZFf+3dW8jTEBwayhbMvaQ
METknFDYOHrkOLQf39vS1MJITNNvg8njAxwed1teuFy5Ma6LZQAbRk+Yhi47TCN0Cd0EyZbNSRP+FSCQra9O0aIC8gFGfWW079/f
gZuotekj9+GBDn64u2mPHJC3aIv2VJX9UI2VBTuPWCN1BXfU40HhCRi2R/ohNWMH7IjuVLElGo8J69VlkEPk+pC0iHLi7Z9hPa1X
75vhGwuvND1ZMR5tVRXtmWHAIevyQ67rFGmN7vYVIQVAL/JhdK8qApvAmvwe/rXvXdi+7Xj7H4GwHu3oAFAcOdABUGjpjsMH9xgs
6B4dICjoN/acSmT6TAUWxpTywncgFPCMAWP5YfXCKgrJXVzhENQF8W75Kg+fN1UUW4zHUKkqgaC3DDhFj1pihFo7aNuuAsDulheh
7ZIUb1p/B5JzVzLbU2geKJh5+NJMA2zeT10ZX5qnUj1p0yCZsulUsR8Vk3FcBJgSQKi8ehVa9S1QvIEKiEIR2UJfqge3TouoPDtn
v3wMmmNLnEQqhgTsROvSz5UX50AQgnfxFlF9dqkyfZNf68v3ITbbKoD3ZHPIcFKDhE2oGF3Wy+3BcruFRLo+oEahxX6HxT4SIp/q
OwXCT75Wc7/HcntRwidd4clNkJbl2JlIsFIBw4cNZY28LS/fhCVBjfPJRdimDmD0TwuCD2fOWKwqoeo2+mJ9+DxoU4x15eWn9vKj
6tvX3ElIS0iM1s+tWSMT1sRrGISjqvhagrm1te75iCTQ20DYIz2giqQKJEMMZlNJUCPMiDNv/RPHwfJIeZjcYDOo4SD3K+U2rL89
8da6/cEuLyR6zeLpxr5EDgTb3my+x+w3M8UaA4lvaiAI13N3+Z0zKBc5CTthToWBbtwgYbi5MUZic5+DwJvNp3oSaZE0exMD6aIA
APPsUKjuN5MpwH/hTLzw3wRARCSSLFIm0unTatIFCQhA11yhCVs/YA6a6WwOoSGy3bA3B1mYF8BZQZYTfWa23wRhUiSzIPIVhVko
Jrqhn1NiIAOonC/AsFKZXjNRkFqRyPZi99S4VDOIDBlMVQwkQyJVEOZQLp3qSaEGkRTpbB8IRQL2m1ICof6h/canB08Y7V8eOXjA
2H/k0KGDx1kqi4uPPxZ7SW4BSDgFj3UAVQSZHPjYcVXq90IKWjAkKogkUwpB4e0z+fTy5VmUWZjzIgat3y5ZwyuAcszy77rMVzH+
Zsno0QhTfv98/cLq+swwcO2nojr/lFtiPLLHQIm7Bgovd8hEFMb23/OJgUJBsmBdPBDRwZ3FxMCu/lTmMxgKCAJA8neCxOCICzFA
d0TaG2sCZAcqwKLCOMo28d391AlMnhgJM/34bsVIrdIT++ZLQXTbvj1vTT2rrk2jJe3lU7ZWsGqLdEdxNWtu0XpHEllz4X+2EuIS
1zZOHEEe3dKkeJIj4VkLF9jUxzwaNpPOhdHkVJ33WJBYqy4vXMdNs/oTGoKmSvbfzlVe3ALOSF2C4P1px+cHvzgAvLF9/8EvUDpG
4YZWn8U9a+qqT9RUAiBUJrlVqxtvVZU1MVWJnSTGjoW1hP/9wVFxt2+jP+I47br2AdiRUisDnTrUnsRmJBQyHl9kLoorMjGHYAFh
cnyM7Qn29UVr8jYr6KSeY5s52GdGHvXhQrEAKh5saQC/Rtl2sH3uW+vOrOQmPz4inaLUBlzUzInqqwtoK5BPx7hZc8jsASE+aSQK
BnaRMZPexnd4zFyirU3oZjBc5plZRhIQR51me7L9oAwlCwYoecjCU/52oVllKLNnfnStgt+fs8Ze2KWbjKT8vJmlo2YHKYG7rt+Z
YpT19Zc3/2L2FP2T8PZHFjlHWrLe/YyI9/I2TKTyckybgiK5YdCmJplPMkSlqixtewUjmzekfc9Tf4dTBNiCtXIeNOLK8+X1O0/0
VkjChuqFVHKA6sNAsAEyqUQlozB6Ez3AO0634csYNW3PT8JWFgkD3kBF8ffSt/ADkAYRFxv+Qy6Pck/xNP+ElgSq+flU0jRQzooW
zHRvDDW/3nQ2odBZorSzSOXlK2iHm79efn8FKGRcNArA3ercI0ALRhN+p6MvfvJmcSCfAYmxBWpgT00h2Adg6U8MReMNXMKD9rE6
8+g3oWCiu2B4gVd3Rn5TroNgSAEXX4NKCIgCEpk9d8VLBP0zS/US/6QR+xfPLaXBgAYTjWQSmUgsACB+mck14ZzwL0yL/hQS+Xzi
dDSsmxh86kEnMbQl4PxWE4KV3dp8tm/D4SuUZ5ORkUzlozRsNCS6NLdjCGadQmmnWbMtCV5D1LPeX9QXTg4O24gaRm8KVBQj1gQj
yKYHzWisKZfIQ1OFk62dgJMRbjGCX7HVCA9OcgB4cCzRnzts5vtMdzxEwipjpeAhGgzDvvoUuBvqMF3SPtnkNNGRGexyVOsSSG4w
hzcopVbnXwLT8NubsTvHhEyEs1nalW/hIRdblHVz8nh59ZJjQ7YvT4utmYzl9FTXRgpIPIrisDzQDoh5QOrUS1w9A0qkioYRdRED
l7zB/Zkxi7QA+1DfE/+H1kR7TXamegVwRXp6+wJF4A8aLaXtUm+RrD5ctE1E2iO+xozuVCaRP+0UoCXXywBDNdJmpg/wj9EbSh04
oZUoglDShxbNfreAZvl1C+LWxOYcNhHf06L3ZGrMTAeZ0d1ndINqnXFet/pfk5XOaVZ7i1KPAdKuOzRlJNIL+QR71ZAmaMvSsSDl
cCzEfnKRSBVMD75FvQXw0xsBibr67JwHl8cmqhdWHaz17jnA8jOO8fksbvKwRvGQlzEZdsZDFNqxyi8r08AHKo/mqnNPQBYQXblU
ThBKp9Ns+u4SIJBU595XVueohvH5kcMdsBl8ncS86N2kkBpARjRG/faXc7FblXSf+MvqiK5K689iCH9PIdDGcD1oG5hpgL1nbJLI
IVVDK7HRj9BUvUT8A6VNA93yl5ChyW0DRbRfvnJJkmSII2i7yD9Rd/s4pd1H/sLOFoKygKNR53cAfGjN4TL4NbBi7p6SpbQnoYVp
h+ll6YG/qNpuzlTUg0BBvy7NLfsfO5weP56N0BQkxrtg6/u6MdKJbjONo9FW3TizQUtnjTOpJIsMZ/2ogZw54xwR+V4mUDWCl5qi
FA2sDBoHoQyIBf/bzGcLUXUcJ5J4ptUGzwl0H+2OBdovMsPxDghtIQ5SBN725LPfJGu/JoAkjSTzDu2ESwNhDy2FUTCLtYoA8fgL
iuKsQ+DZ5kmaQydUONkZmAasSqFo1N9kXAbZKZTwHC4GIMpFv85kv8nsE8lUT/Ek8LIG7RuPBQdz5qw+GFCVyO+msvIdaEVANEEk
gkmCMIHn+Gy1rM4vW5M3HV3J7fSQoY5u0DgQAKx8DfSt1ns6rAp9R6g61FLvZTz8peqzZu0hXvFaL82+bI2KBF5jkC3csMgAKAQu
AhW+BtekO1EwDUdJDEM9KgFycWqQSJUjSP2BRM1+s3gqm3RFKzzgNqR0XIj2pAsNIaKN2Lnz628S+b4CycwRzzaPeDUicifyuE+J
8sIVUIdAGET+SNIre2DY9y+uDz/0a0I45jBpPaATwFijSR/fAa7UNNSfhhH73wBH5DdBvk6dhvMvBYw2/qMBQkGVT6f/uY/Yodqq
XEcLmnVt1p55AEOqrt0HKZ8dUH797kiyBrKZLxJNbnAlRVpmpMQ+/X1q3ro8y4aV6tp0ZfYKnvQsL1X+ekXtahpwLX8b5V7EfjXW
yOv1Wy/ZLyhEI+7pR0w46V0uv5zgW81IYw8sGeBtNCDrxAJFG5F4N7LwALV6I2ekdHHWjyRYFsYsm3Z4f0iT7E4EBSPkUQRfvJ8d
nlnDCoD0hB4zaEF+NIe+ZcN4vk/+VR7aKNt3TEpNzBWwJzISqa6UScmauspWIT7JJOeB+eocWojQk4z6Arm1cv0ndlFThsVgl5ms
BFS2LzAd75yGp6yF5+wch/2NTlqvriEGjC6FtZscyNNZAjbclEwVEt1pnESkmB8w9QXo9GgGmqygyaU+FYFk7qbCN6liz6moJq/E
QpCJ2moCRpaMAsadjO/r9JViaqOpZY7rjK872kjQRoOgztrCOw7znfGPf5MqDqgg9usb2qYEqJ/x75CzfAhxxkSlRldTNGVfepjh
Zr78EDasONp+4nNAw1AdqLxwXSfibPZk/LJGStW1KTTybsYzR+55nwpEDEmYOrxrLCZh3qtL7OHJhMcqjVqlV2QOvk+mxZJ9fd4e
P2c9uSv1vsW3MLwQqUNKn9xZn4lSUcakLeZDII109qSzBc3g6UNEvxorsnnpBwWIG4K0G+PZpseoV4JhbLBbVNNNPJ86uOqrmKMj
jFA46lI8wqo+qGRV1b1u90maacPginX8y8Lh5Wt2S7P6TZg7nQax2c7rWO0x3OkuMb/2IBCoJIxLjq+Jeg0ClYJ9ju/kSY9y0CkX
lZYPVKlMkiyvYfKBffOVOqZFkrN2HQ2A2e4CTHkvmiHRBYuskNbUuAJAbYv4FsxAIUYfr1lHNyyneuXkqRfQNqIk6EY+jcRCe/oy
kR5w+pE1rbWR9UfL9u158UH7B2jiER98+gF6El1H/xdxhov9S97bMate9AdIQn0VrL4u919BbZWaqq+NLeqp+OcfMAloCizqqIP7
xJnIUGQfqmGw0oP87azohWUYJBRAg6QgB7gGsmfGzgZ1bCUwm8k2lARxaE0sDgZgneg5ZRrKRSLKJ2yV1WuV5RlgmZJjkfQM0po1
8Ro4qP3gaXX+MfItMi8CQyVDcQjDSiSTjtaoT1yyy1T/QJrEq+NQXXZdnfuBfdxEBEASETJe49myhQJ4iYXR4+iv1NZCJn50pbRf
fg8iQ8gAYP1peVKJtEFOToVo0LDiqr7SAkejk+NGHnY0W2DMB9DHTrZ0huq76RQGpPiXWKqBUntHexgQGS//QNhJSsfoSOSLPMFP
ukSsQXRns2k2bHR6KRofRrKDAxAobgRmwwe/7KrhnPl5j/ck4YvCoKBpPDxAT5hszE/nNiGsBuRessUC1iLp4vqpwiEQYc1kNJx6
eeikV39voqN9iWzMG2IRz0rSAbCzhBKQYdvRe9Yq7Ya6WSgeI7sPS2wEQgdyfLgOz9lPtnJ9trx0lXWTiO4/oEEOvZQT6dQg0hD0
2YEdHMCvgwfQaqajzaDRbcKON2vjJG0BQkgyhrvduNZvjbKchIKdJ4GadHrnil6eAZ9Y9thhvwN/bA3Hg9mXLzsIxb4MwEp0X1t9
XZDWO/MAhO5Jp3JRWq4G0ejxnG0QHu/amAcgQNH6zGKgIQdSu1RXO5UBvoFpKAYcxDy4Irm2A7MwkYxxJeBw4bMzI7B9tXcIDqRD
92snXIuPVXRsYlQC7dZ1+BXKJbmkO+u6/iDNjoetdBUJaKxeLClILDkMbTPX8PndxjZTm2sq+Me8+PNhTLB/Ice1kYYVEoAouSjC
o0YQHxqV7BslgAe7Kr17VC29cLAuwFdyufRp5OC9vakePE3PARM3o/7BNe2JCT3CUTnz3EVnHs0jWHOJouNAEYc+0UHUXT92NZp4
7LgMc8EWJ6qNu+QPe55p7nd4Nn3/iv1w0Z6YcxzsoFfVxhhwPSLhV62pZ9al12hjIcc1+/p7UgVLHErqBKzqZ9QaWIpFsz9XNLSD
FD9MdseEfXWW/eHKCy/Ky2uVmQfANzbizd5W9jCJnL6vYzQ59wMlrMzd8vmZoN9e6Ql6shPSS588N3bQ61Wjb/pELx+0b44IbkRf
mTYqiqHTKOlJ1Caiqs9Gp1xMNCuKEspPfC4dTYCcZiYZlYxINd3IHCpAiGoRIXiF/iPM1holbYuJT0TcbPwoRDkOI1qaVxrRLVq7
UFc0b3sgy6jetdGrATiOkf/kKLbo++YOLkByfT2HuVsF2fxHMWmFhOWt4awmmLUHthn2YuROnS6kegr+rfE72BoU6YmBlMsl++Vj
Rn23DDq6tIVIhJ5Oij5Gg1KZUwvwsz+Vod2JklvMW6xpIJdEJzeWgZSkA/Ky5LnyOa9sm1ri8CMH4TTC2N3mx+eGgP9EW+gRb43m
+xI5PNchET2baYuks5m+VBHgC7q9kZNit5FM9faaeYyQjAREb12NU1uPd1pACCchFyF0MoKibqSTf3lkcdAX6IxWHTbg931CF8M9
1oii47NS4zSivHy1snwHhSqKGsZA98lrRM/3Mj0vL10BammVLtnX5/1JBVQ79utZkClUpC23hM6ck1Bj3L7xxj732HoyQa2ySR6t
F2t31kfH6aALLe8nsl0CpDYkNxw4Ru7dwr52CeX/Lppnl9tjZeVm5eG5yt2LMijdkYCra9fKKysc3Qy8b/3ZzfXhMeBJHKGLMfoY
bm0UswaHW3fxbKAfaMndZzB6JPkjTyUdool7ONp/ppnl/4N24yCaT6lR8UaseNszL+y1YfsNxmZ51Z0COxE4voXYVKgTgWe3bGyp
QWtBMbDJfkVzDWqx0cJJDC/uFJ+0oZusj4KCTGFfLGFMwpWn9sMFa+0C2wCs6YdMsB3ewVQaQNYVPHQSfOLUxbsBQ4eWl6zFn63R
YXkoeGmCkdKDdTsEp19gtK9c/0nw5pEBuk5Lso3JF+znX70wbt+Zp5g0lFg9TUrcPeM325wVH/PpeU1xxY9Hcgmxjjrp9VmhQmwb
sB17TIOkjKIxJKUShP9XHZ0YZqFbQBqE+/pLeN0ggPiiZNwWtmoxHWxQXYKOuR9QNnsF9IG7GEHehmSeqE4UOvp76dsh/gXYPo5R
5fQe6RG8xj9UQncKg19Gn+tPFT56vTgHS7TJio16xRNB8w3DiFQAApJcJdmMBypQe8PquLoNsutdeteHEKRaY4c6vUB00EjlaZHh
HhT1O4y5HIhcyyQL8JrRzSHTiJ4c3+blK+XFKxjbQa3bK+dh2+i9WvMr0IhwfcI4MFR2gY2vvOCNh/RfDRGEeI5useYvsYhPHOk8
Dg5Wo5FqNxKTgXLlpW/9KgsaNFMorudJT/F7pvmRfzCVJE+uM050+llZ0jiTOus7oIM9h+VTyvDm81+pIT0GFhLacLAAkCgYnrNT
RFOwxPFYCI5sZCMk0NPybMAcnRe+FpUvWS3b4q97LhSeTQUFZpBCnkxUrr6yh5//VmdBXplCyma5PAiOQ/u07Bn8GuRG4GKui0hd
T6D6OVtCk7Vg+GppWZO2fNJaoxwZ2hmuPnBap3Azam5p0iqh8wGFu2R7GXWYT+HxDBtjlSm4vDRujVyoLF/kap4t1OiZMfTHYwd1
niOieODrN9Zog4756krbLwITy777GZAQzZkqIw1F281Xpt+gIHJzFVSzCG5xlRkmYp2766Mz/j48Mpx71KIEKTMPu41hFeU/QXlF
nQJ6jmPC+J5OVhK482V/JwkRojqgYp1hjJXM8Ilw073nlDg0j44XJZ3jSYWb6mSyQaAulTMTbnBbKyEpMlgvZvKG03eXQLdgNCtu
Kl0Pn/tpAonbOkZfc5Is9jc4d7e8gJFZEXaBxDYYk2QpbRdEEEnnr1ffX2A+zwmm2KKzPjwFaBMiAumOQ07WoK0lO1L+WJyboauQ
6utPtLXge/vWQ5VsiB2WoGuPyXDLWIjsQ30LdSv3KJ1eJQFLK1/YjbWAUFwSrLms37tf+WGJoY5nbaWbjucK2+4UZZG6geoHx6b8
cF29VTnj6tvEcLkvRiy1Nkj/bomgsXoC6Jb2JH6G/IesYZu1FmcO7E23VaXzuyyxqSebOx2N+UoTWFRh1JxIbxoqxDw7vpddV/5S
ONkSOA+mZTLQ6R7tEY40KoO9tJgvbKZRFGMxml9RmiShTfTbChIYkq2xajrNbiBQv0HV6AROUMym29Dq50oVSIcGzXyq97TBwfBk
Yym4vit4ShgkJ3E3rwUoVusvxlHJ0uy4bLb1ZNxo9iQkGYctDk1Un3+/Pnp5I18I1I6DOvMmdkXIzLakJWtLvpFan+7pV0qvXwvD
3CGc2kOdn3gk/5r1PEcuIct9xguAiN9SFtmHo/J7bfYnYBJmwXFswExO+xh1aA5t4ZEVAe9PqN+dKhag7pngboo4aUjgPbX7ySdo
2fpXSs8SYsKLaAlGtCqt9aoQPhmYa0SrsbteDUo7YlDaEa3KR3WrmNBNT9HIFk+Z+YIBaiytk1Z9r1NdoMTa0tLcEm+OtzTH42Fj
5gQYWvV4LbCc9UOc5ytXthBYWPe1tLLgb7W0gGX/itpF7ToU8YoHEJ4qrRtVobRGniq761XhFcj2Gt8kTntq7dVrnf1tNA8LZO/J
a9X3I9blH1DGfTFenT8XCU2kyYkyI+q87Lf0TqMTR2mZLtR2VPNmxnP4nHTvIA6iQlRqmMjpk/HGTu5uqSE0SoGNc42RnZgldym4
T87zEZsk9yTXoeZOR7jK6IDHkZpUR5LbfW4gxC3kL36+vgFPDzFibUVa0GQWCRO/kIIfQzmzGErQ25IEIZV44abdkK4OMptqSYcf
Q0YefuIpLmMmPw6c0OMHGGUy3MMVP92gyX+9ddmlH4/TTXT7gW9R+BYt+uWP2qKHJrwo6efkPtliJ8oyUhhxH8bkUeSHv5G5gVOt
onzCtt+FCxiW2ixjtjDqhNSP32Z7e/3WajkEyzgilY8XfdLRaePCrBPN0MXeakezhS5hj4/iATjtTMdaxz+lQ8jMrOgKcVjrwuMf
aHujYyFQ6uT2ZwMFqk70U5jJPnSPAYViffqt6NJc6LoilHwLgWxPfosTmHyBKY3J66Dy44+oy+FMtDN5a/qh/fKJPF1afoDt6y22
RVoiXcJx1/O556EEeXcSwz7wrAjmejRvDqayAwUeza4u5XTS5ZklDkyDFEI2UFdg0sIuJX/BEP56hb0Vq8/PccJs1FbnbzD7qGup
GHTMx9Ko51Vs2HWFFsfjoJTmGNkt1UGzua5IkMOS6n+XX6UCupkmWUu25LEyUh1jyGnOSZEYC5AYN/klZ51k4hWecVKTldHCGNK+
GmdItC8eOwyxSkVja6wBHYXxXNt/roDeOjL3+V378mXOwC1zWQ0J+/ZD69VFtM5RGX0aFOCD9AIjSWB7+Zxdw8I7ccS5rHZAj+F2
8MAAUmoMRWlCviGymRhP3g4eaOAkDg1yBzD6wy8aso7DuioBkmohGEUm/Xxl3tUG4eQ+bVCDbGAE8gtu6vhCZlhVNTENaoNaCQfJ
ApX58CK0LiNAg0T1WHj40xbN+jkvetQxsQcs/FD1E8ypGWY0QJAqhhmteWhQY545DTyxTcyMg+H9ck6dIXBa2dARUAqvepKgCOT5
0g4htFEHjnBhPJKj7AtER8vgaG8N76FJMNSXPNJDUJ8ws5Dj4xeEQm0HSZ1BspuEl0GWgqyFD1wxn/r7ReZczHSZf23gEQl8PSRI
jSYhB89zaVNT4u7byBVd/ULDAI4lZJWc6bRhDCbTOgBHLKbqOhPxVQ4N+tOW7CSMsdNlLrlkaAXvitFsoZ43WCnEI76OgBPGfO+G
M192mJaJpbzM12XrKCKXF66wrzr6/c0/laI13Xfg1y8cFFPo5IdLU6po9hcCHhd1/GCpuS36wXomyy24C7E5J9ralVQCbfYXRU/R
lUlkVm46AgDWj4/s4efWpeXK8neg4Oq5adC2/uwcyFPQSnlhmVtxbjhhv1VPBmCZoXnMI9XtkIlRI5XpN8BK15/dhC45q6N0fR2b
YB/myPrwQ7s0BXIjDxX0HMe27xGpAoAIGtQaahit/JTIG83D6d01lPaFsNRBZ39mh8rMAzy8Uvev8ElZsxIexpw8jvyEJQ084M6Y
xZ5sZtDMFwXHDjuHHh705dHruSJ0P1acNhkaKbgbWYRM+H7WaIkEvQw8OSU20Q6wk1oNyeQT9RvBjPL+BkgaKpxK5EwnxFNVPI5P
PfUC9nMnsQV37DaG6mZIVI2b7CJQoTHuq+HkvthgdB7Q+Dv0JtBQUrnecI2Ruok1dJj+ZSBDJhBPCJHKzC/jiDQ0ptR10pIE24bM
SDVT+nFUFIf2BJPEl9hH3f55TeyCn9MsGoOwbJUurY9OAm3mqvblG9bqT6gevZsFflpdu19Zfmnfelh99zqYmpMQQM90VztOCp6F
zQ8NnJuZILpvmKfqunL7CP6QI7AzFHEAYRxSi4iBIp0nI0MRZKtD3rJylkOBedduxDPTwd9wpoMbecPj1Dc390Ga+2Do3Ac3O/dB
39xRN5FeYy4lDhoqJc8jCyNrZ4yyeigG8Bg3yoLjMvCmBG/kxrj16i5mBaQAj9oYG9187JX6YFLnQPFj2UTy4AE62sFDF0VONlkb
WeDBTNIcchpo8e4RTlGVyhTNjIp+HsJLS6ShWPoiOb/Tzrua2Uy1q73cNM8EsvLCZYY5JQK/Xn13z730gf3OtHtbBKW9BQ45Y12Y
dCLCDXY1lwOuDX3MhQqoHoXxio/pF4In6rpWobsfvHH7k7EaLU3eFIuOl5ODWqFh3tCcRhBoMxLAG2s7DPrLkxJdr0baX4NicWtW
GNSGNOgOyWN18hfgMXhsTP4i1Klmo6FeJLi5oL4hdaiqKrx2TrseDIRJENIRptXw91TS0tY9PaWbJ+7he6N4BcrMWOXGOPAnH3vV
kqax5fskjWsQ/0nzCE3CoSJpwA20OIRTZKtokFOse8BCnzru0zoR1L0MPNhZIyytrkB60w3RVSF0NW954w0WGmHn7FwgmnwMAW8p
qRmesYTszBpbZBN7YuNN8F8Lqd1ahLxZaZR1kErHEKWsMeq79NJ3r88nLaL6aLbyZMlJq88xw25X8gIe7K43n6WhKqwtqq60K3iu
qmt3nPt+VEMJx1hdI7Iyqnn+N2hTVNuiITAW2kU+I6fqngMzScJ8Yl8YsR5fUEGa417e4JltwmscV7G7LU0fovVKDfxYx2cHD3cc
P6kNuLMpaRZSeTPJ+j5F5QVsliGfRu81O+xx740s1mfn8Eelr9e4ZnDzcbkY2KvaQm0eL9JopktZygtX9K6txdf28rX14ZXq2jU2
E7vR5pO3nMt33D5UXPaYul1GXjWwMMF+21DxU1FefFD7dsoxX8iDc46kBQah7ebCKkhm9svvrYUFq/Sq+v59ZblUOb+IgZsy8GKc
3XL4wgUW5vBKv5lZTiBRXnjpD4Xgu8e2IO/WMeVIO/c/FNQs6/pjyYsURs47KjyO3OvuRzen/TqzYcP7PzQZruqfS5rmQqtZcyo6
8woJHq7DufS46k1GVIPAWTOOOuBDrd9b4lIWZG8R3ZCFl4/Q7bgReRHU8oi1+t2Gt5no95esX1jVoYw3nOg3i+Ctk+qGE8+9Unyv
JVNoZrmYLAFzJKD/rBzdd9bKMB2vcQMKXtN6j+TvL+t/6qmPb97y8Vzl5Zj1fsTnwu2/GwvzDLC5EJryGAnH8drMq2PqKh+kR2i0
rTxbtm98L0PVJ+fVfVrj5UVM98IXLSBIZ2b1ATtrg5ebrI0ChNC8+CQMSLh69I6Oe70mwC5RJpd14JkwNb4DSoXo0+WqCxM8AphV
3QNbGfotcyRtdi/6c5lBK3XVvX9x1T0nTVod5Q6Kxzfo8T9HBkPFyxFmUMvSsRsmEnXEZd/L8CsQ0FasISemQSHUFOGbwS7dtMfP
VZZfcimJ4rXMxC7msH0YaFW8BUgWRctIYzbd2+YYBsbt0pR1+QFgK4foYfmCl7B5wrXrkDRykUX/+o3CwlWKyjBrrxOHaGSy37i5
p3R+q4Kp7sojE9gfkw/Zosc3HJNmTtcVUcny0hXMYVi6BTIlS16V5xPltUfW5Dv0f1t8uz6NPhrWyIo1t1gZK2F4/7s5GLEH0Bkc
mjc+M5iNThUihyD83qA5ubo5ITixH0wUSaq8+K7wxUB/t5mPeljklpLzhSUTTBccW25I93Rvjd92EzIHdIfCtv7hoYWvLff0iQ5S
LU5YK1svwYyaRkiKAlYCzUFUZTBYqNBMOcoLgNeFnnyq2xTFU3gzWaEoXOBQPqkGIoY9A/xwEApmi5ibwj+jRHcmm+9PpL3IWntB
ijmP27N3SY5j0jFAiBNy2zgIsWmgU/P+AGIGVOiVQwizYs6X1VvbqbjH3v1cefBU7q63JevJT2zuomtN5yNB8VbP7juQFxvF6Gra
Iwc4hx6eN2JbHizpC8sI6wc3fmSSbANvytMH44V9O5cKGdYmwB7eja8NB1W4BM22Ua8WXhyK4u7Ta4dap32YKM21ejVvLcpQIruA
HVg/I0hN5FFNhI0o4P9AS6gxFl9EZx3Owme5wKM4g7HDWJpVBvTKm3nKb4x8xXqwxHcA46E6PbQmX1SWH8AXJ5jQujSCnnuP76+P
TgadcsNzjAaSskf/iY1c77OrJoXoyCTDmt08gagxk7o8TavjJpyvNUK5j7ZOukJ78Rqv9bQtbNvPdhf05CJhoTs7KF8MHvqHmFzh
FYe0h9ld0bAqCxzqDDO8egRR3Z7qNCbtqaqux5wK04PWPcYzJAuqqkbEKY4g+zXCo+kj0EVRzf64jSziH6Ndbw8/85HxqRJKenMo
31H4G0p5rOM5ieakBrkLbzbE7JT6HZO7pM82tENXy47z4aZ+8bzw5L2SaerojEJmOOBTCpzYJ5Kua5ezOC9Zxa5VQs3ez3k9KTUC
j3aJOIkSOCa2bvpyZLx5w6Ye4GfVN08ZLnTFnwRKefWS50AH1LTq2jUXDPuPHfnzgTAwUDKPUDjgXZIf0wqDmuCfa0BU8uQECT6T
E+TegjOU6Y7OyCS2GDmjWzHdG3LhDQktmJNdjsZ5FKRWEc5FoleC9rIDRe0JzC8iD9Vwdb3ZVR3xTlsrAJKOVAgr51I5PflJKMHw
Jkdh1xa9FKcrksPuDBShTF1B6MKQtAX2ZxajJh1ouY1qzfZlDSnObEax9q7byYjDtSWrpT4o1sBpmLZGgPEHWpKviKLWbMeFdq22
QoVy0n0DaO5s6I+RXO3xGw14WC76BZdEdVZ0SIJ79VnoQkgMDFsHPVmVmroPI9ApNTAm56G2yu4zp0N4pAAZPOrSU2P9urEdbu4j
znyhQrtKMtcO545xvLB+/SEQN/YlxpGH7c7ROtFt55c8a+LQtxqJ9FUZnx5JzuRe2+yQc0qseRyhaXaPiqLWnL0aCQ19ohdZPygd
iu7QpNOFQJK8Ol7tQzVbV85coYclcrnwCuEff8Q8FZPnQXzFTOM7d1ITBw/s3KlCdeNNrb/jcxGVUYmc+ZlJ2wsj69Nv2erHASLs
eMpvaxmLuCE2FGF/5HociP/9R7KhbuABSrW9S0roUuugoF5i1U00E0BaN0ON18WoFv6GIawDMPeQ1Dk3DMeMUODDzy0Dn+r8w8Cn
2v888LfaTKj7E4koQ464MBSTGds3aves1+knBPBecqRlBNe89n2u2pcvB2NipIRMV+uhP7seHRNI8g00bIiTknncVmvchOtxV/WD
ciiMmoEIESBm1OcnbUFyWL9XSfAC3f5ThJWUDryR/fwihx9a40vWgwcoWb/6CaRna2ph/c5Fx7sST5hGH5YXr/JJK56AXXpdeXkT
qz+5WF66ar98oloY80PZ6zi6ORCHAjPAtwMgokIauvmIfwim+f3IemELoUqgsNyBsnTpxQy5Ua/Prr9EcJiehcMe5A4hSWynx1fZ
oYF/QLEh1eO/Hi40i4ubGIrmpN1L6POQ4+xOdN6NR9ieHE0bJ2SSh3s3uZ5/SwGehV2J6AAWhbKi2Y/StRx1wMoFMp28oTKKRRtE
tIiEoIEswjEWWtHChi/JpbA1xBYG4/DmJcbSJ+OdAUNheHLd0OohuS2gnHubtZEE6T/q8p6wm3EAT9QFtfLmGW4T6dnMsPVqEpNB
fo/5b/gUsvr9CF4NwQm2b73ldDg+7ya6m6lJuqHIy6C9cfhcDt+2+e4V9V40KK/Vi7QrV/HQGym14MW2+F5EYW+YZltjKz50I0Db
4rvxAd3OoXYGJwVGn0qOjad7XrTA+FweLVYRLEaO6PsiZD1qoh/AddCSBI9gP+WzA7BMhLKtaol8oWvxFl2t8d39IIdBAfOcnFMV
5DH0RoptZ7BE8SwqS21nSKv4AL5+0LmvqbX3LLXVdgb/PSvOiDNf72PF4+tOGsfXdInJB6zAfNDwgaO3wHelruBX1lI+iJ0V/itx
QpRpLWheQopssggSHCr9iDnL3qTd4rR9WwqvcMok+k3DwO0TMZjAGpE6dzlBnbBktBLlZUfevaSgF3aFeTA17f8DUEsDBBQAAAAI
AAAANF2Tixm1nQ0AANwgAAASAAAAc3JjL2Vudi90b3lfZW52LnB5rVltUxtHEv6uXzElf5EOIcAvSYoLrhCb87kK7JTD2a6iuM0G
LUQXoVVpZWLf1VWBbYF4lWwDDm+2ccBgEpCJHRvzpqr8FEezu/rkv3DdM7O7sxLYlarTB2k129Pd0/10T/dMMBi0lrfo1rw5uGbN
36XFt/b2sjX22hwcohNLlaEH9O1ra7dkTRXp0zvv93Pmwyfk6390XCblwyX7t9n3+xPlwwW6P0jz9xro5AzN3jF/G7eLMw00X7QP
1+3iMDC2i2Pm7Ob7/dE/Bm8HAr+vfRo9ReziZvnt6Pv9eZrfMKff0vyPwfLOnv2maB88Qy1GNvCBCTfv5unCIWr3YJLuTttrd+nh
eBCUaW25FdcSMdJAvmxJ6gr7I6TUE74Ia3rbXF82xx/TuXUzXwBlYZ68SqCHRcCyrIUdc3G3obz/xLyL1HRug/70gvPigml+lg6/
LO9OceXKB5PWwdYfIGNhBzmWCnRsvbwzxZW2lyfKO7t8emvDl6RcWrJm5pC0MGGNPrcKwzDTfvO48vxFA90apdl1XFduDkbLuyuV
wXn4C5rj3709OrZsLWyZT0be7y8Aq53J8v68OZMFw5j3H9GRPa4Qs669dhs8UBkZsabXidanE64dXSqw6TlzcdSamWCrnv+mT00p
mbQaT5AWclPRyLvcffhlI98ALWdbeTpMsznCRuPJPgKOsHZ/o4V79psl69keWC9wtpHYy+vWyq5w2+I6HZ1knhhiMhKaGmMi2AOX
oqEE/I88uQw+u5a/y5449JKE2wG7NGc+eVMZKtHspLW3BKvlrqnM54mWiht6TCPo4JkJ+vRRZaYEchvfDd+nI0+suUNr+yWwocV9
e+QV3XxWfvuEPhon1zoIPbhf3hmkE7N0ZbuSnYSl0JV5c3OVpPVEQr+RAQQX6ZstAL458xOqEQwGA71pvZ8oSu+NzI20pigk3p/S
0xmiJpN6Rs3E9aQR4DQxNaP2JFTD0AyHyB2KkF5EMifM3ErhggXN5RQyUROBgBhI3uhP3SKqQZIpwTnq0Ka1vni/BgJPEA4KunOH
bg/C6gGk5JqeTsQ6wDQJYh8+oNlVa+8V3X0GSwZDcMNeVK53EmvqBRp780figgU8Aq/aiTOITsGoWhoBxHN8cdBVRvLCRZe//Fq5
1NrR9jWgoCsIzg9GSHCA/yT4j8uev3IfHQl82Hnq19J9mhJPZrRkJtjN+J+/2AHcE1oy5EoLB1rPdYoXTYEAaN0WIReVq+y7nX1f
72Qj7Pt6O3tm3xcvdbZd6oR5aTXZp4WEgHAgcB4HG6MnA52tF9svtHa2Kcj9VLQx0PrVV1cut577Oxtoaow2EvcDLmDYBkijyQgt
TJmzbwFQdmkRs+fauLX1MCinu2DgakfrdWB08gyw7mi7cqFNOX+trb0dhRHiY116ZO1t0pW7kJp4KmEyII4ArubMC3N0kuZWIMfT
Qg5E0K0JM1cInLty+dp5l+Xpo1gG7Vev6IvDIGfDeYCLaW4E8GKXRuzSPfT7yrb9ahUcHQgEvnBBHGDf5GIynjmnJ2NxxG1zALlD
nFjjv1g/j6M9DodpbgmXL5JxDneH0w2/r30WPU3MO1nYdWhumG7fhg3ChRNGGnKKA/O4mlBgtc2kN6GrGTT8Z57hTzjZjHApPC+A
FOED6+ci6o2kaS0BATqgKUZK02Ieu/qTgt0JAngl9URAk03qV+PJ6glNpyXHnyDuplYZfAzxxaYZbAKAF5EEVuOmuqL2pzoQ1m3J
AW6pmNYLyQRXqSghQ0v0RkgGRPepGU3p9yR6QIyARjcVI6OlDId/05nGMOfGJSd6ox4PeO/98RO5jIDGffaT8AQD74OtwSoJbGG+
IQPyH9ImU9F/a2nd8CLKR6YYaq/mCnYs/zGEIwolbFcWB+1nQyT2g5ZIOP71JPSk9R9ifhHVgK9lzIOyvDOOEexuhU4MAPQ5m3r4
iGwLU2u331EkYLRfoEHiPf1a5js95nlb/9YIQXoUzo0g5tznhPQMuJZo3Gd3qewD+61E5D3ztCn+hkn9WfRKMqam0+otDytpDTax
JL5iL0JdoBdTiGkSYQVDPSrCNMD/CfafESUcKd1VOkmfGOxtWgvwZ3p8cjrssyIvOc2pVZr/ibhmQyOlNUPLiHjgGGwmRiYdYfmg
2d0ju3y5pxt8fUlPascu1w9p/uC+RM4wyn70tD+rhcIfBX8Vqj8MSPftTbc2Q7lRKdtJJKK0qqYgdeRk1Q7Ech5sBYUpLLJYhVV5
+ArxfLLRC/4Bv1Avw0kUsswjCTSeNEKgQcTlWMcn+BNtWFqKxjbWY/IGN5UIDwFDxl5YyZUTEUaJCEUZWXWWuZGKYc7jEJUcKDDv
SY726KlbIYFMBB+6SWBP7WGbmhRGmRuphNbloStCvtV10CgW78l0e1CD/YvPhXWJmpe5g4494bsE5I7+BuOfJ/l2Z5em6cIjEoLF
AyvAMCK9Vw9LOyFbmWMlprg7rDK7Mh1DXKq3XNie9qZE+8JLxPykuT8tF9FV/jG6sIjq/qtwMv69in8T7t/2tu4jEMyTBZvdyWY7
LxiHzu5aROOMOj6jnc0Q42xCe7cUmuhD8YJXbd0BaYXcwFXgBBf1JOKp0AATgib6CznfKRCFhVc1Lrk2A4JQ5u9u8NgwsX4OCO2t
59AAQqFsrw05hTgPlYSa1BS1p0fz7Uys+NUV3DBavMTq1hncj47JjuEXkjJYROLoZOLjE3Ht5zuw9Q/qLeQATUUy0yLc4qr1Z5ix
QG8RLg8fkWk8bziZwlnsB7ziIcuZNCBNkj3kNo1vlu3cBut/Vnhp6XY7tcnN04kN1IESp4BzyDH+lbYLF6HD6JKM3h2NaUY8rcV4
amO1Ik4O82Ucb7Ej1+fvmesczfyL+2iKFDv1/zFFij2ujnVUziDuLccBt/YAgFUJUgD3Iur/E+RWDDYTH5CDPdBvxw3IW/Dmb2rC
wDGnanWHaozLO8SYPAfYQd8ujYBm8A++/ytZFF2n6N+zvegTMLeDqs9bWPjDT1P0jDcuA02uQfGoJVegY4/5UQuvL3lJSqC2rK5l
sdAcnfQVl+9GV93qHE8fYN+G1w6Y5be+GhcqDdA9hB4521Jd8IeJmoyxl9wTx1G4VmDkIsWeBYuc+WC9XjNUR5pIvJcrpYHRsd3x
7MWrbbmFBEuZi6NyH2w+fA1ptDJTMhcfc6MF7ddjUHh7hiofDINlaPY1+dw1CSvhx1fNiRW64yV/VmmhdbA0Ak+ikT4/xkYfWrS/
YqsdE8vm4qrXjfaothP4QW7xmQvc0OabKijaFG1s9gG9hgbB2egjwejqcoIBCTrTN7zY0xKuNrL+oI50PNB8BEPXzg5Lj+AEQat7
BwQT5uIGPXiK0cDgDkVnZX7OrwJmjrNSfgCbHyXVSwU1YrGFOwA0OQGCqBr+FXSgK74E76w342Lfa5mPWqdIGq7lXBosxFgR7LMv
NAe1qrqDktW8MUfCR4tQufjzCtKqRI2zWC2KzY7U3RxdHDrlEbRZ4CviHYuUd6bpi3n0HMtp5N3wfSKHJT9DqSrvbjrngwuCX4sX
pPIJL0DZOyuradAdPItajmMa/RYy5EjgUVovSsqwj2dYBF20USrctYzCWIvqnT03E7lY9zWTGfeE5ghz4hnWwitc5dYh3Zp3T6/K
hwsEz65OEaiky7vjdOsRzQ2b00W6tWxvLUN6g4KbFiag8LAgn8HbqWGa/7VB3LiM7NL8Pf8Zl98svDBRDd6Rs6FIbR/tNC2++ce1
tm7PmvlIASA35/zGxz7M0rHnsKjKxoRdHAoeeU3CL0KC4mjv1MfPQKC9T+lJQ1Ni8d5eLW2EjujxfQ34Byor3vAYzaIzE+cf7Kc7
QpL+o7LT3NPYsvk8zf0ln1OaswfQq5V3oJmeoPmiOboGqxR3H2Pr5YNFvBfbm8XVH6zbpbfmj0VaeMYu2h7xWVUehjD5F4Zol5cF
eiFDqKCZuwbfKrXkAJDLR4aSvwVBlB+UOIUUWs5Pc7NKpCNWQbH83FuYKNxcY2PFSUcKMEFprDNWwzWEN42omkppyViIU/Hovoox
i3jiKYT3vdxa7s0TtyU3GMtAvK3iMOPDcvZwPpAqYr5olT/fpjX1e98bZntHRfe066YR9vXJ3NdMIbzavHPAr4y8C6Z8AQo4a++B
ufSY6WoWp+3DOzT7C81u45v9QZddP/ZtGnb/8BTCG4tMmBk+g4Zn+tQcSSAqUTs8VkElocpnhF2N3V3NgmE35GA+2CQNhsNQxDRp
9acghAMYYLg1aQxUSkpPxHtu4clCVSZM9rEBAEFM749e0JJaWs3oaRYgLHyqzvKxmJVvz6D8qoyMVBaGrc1Za2YVK+Bnw9bCrLU5
Sg+zDdb+A3BkA1bL2VWRGj7liY/mN/jdMj14AHarwy18ag9tvjZULi2bQ0V2z4nSQW2e/UkL+cBVJvDHG0Tf1eQEr0JoNmu/fgnM
HU3YbZVYGfvlnY0nyUXEnxQ4Km4sxGEFZ+gcVwjUyiVnswQ+kUgLB7A3ezsqXdmwS4t8Z2YHR3zThd0Xcg3NzXEbc4NLR9biZCLX
CjrBH9hzqgoyUITXxfUnWaPjXS/4I0oAk58sAWCiPd/p8R4t1NWE7Sw0Sd3hGhTXErPeF3prhKlYrqx44COTz6AkV5xgwA0R+B9Q
SwMEFAAAAAgAAAA0XQAAAAACAAAAAAAAABQAAABzcmMvZXZhbC9fX2luaXRfXy5weQMAUEsDBBQAAAAIAAAANF1MHbJrHgwAAOkl
AAAYAAAAc3JjL2V2YWwvYXVkaXRfbWF0cml4LnB5rVpbb9zGFX434P8w4ItImaJlG0mBbbdomihIEaAPld8WiwGXnF0x4i286BJh
/3u/c2aGHHK5slJ0H0xx5syZc7/Rnuf9eKeS+7rKyu5jow5ZoUTcp1knHrPuTqg6a6tUXanf+zgXN/IQ1yIuU9GopCrbrumTLtvl
SjTVYxt5nvf+3b6pCiHlvu/6RkkpsqKumg6HyqqLuwynDExS5blKeMUCpbhGhXjs4z7v0izpDGwad3GSx22rRli7FIq41aBmp+yL
+hmLoqyHta5qkrvhBUxqvFGkyoeoq54lnhbzv8qs+7EqIQPQFoqfvr63wAVEkUePVZOnkv+2RxILHueyzPNQ7BulZAMOpWqaqplh
2PX7vWrEQJss4vZepXIXd8ndANs1cVZm5SEiVsebWGoSm2XLV0IAh6bqa7kDF1pdoXC2JfC36lCosmsH3E1fyqwa5d5kD7i/VSqF
+LODaiHO9+/+MQj5/Tt+iB/INP6jWqhn9f6dwK9qcHol8oyO0MLNCoKPyjRumvjZLEmSx+n67cKSfMiqnA1laZNUV/Xd6VZpeW9X
AqZs74W9TmHfv4N1CVKSrEp5p/IU6HxWSyggJkjzDqxUzbNsO1W3gWEz2wsYMEOYFfo1ClZein1exZ3vlXHpBUYqO7LLpAsFqVas
50r2CZGBZUdjA43KSh6aOPWDc3fMDM0Srk/H0LUq26rx+fq0e67VWm/x6S+fg3DEO/nNETDpiwjEDtTIrFxPxHQO70OcZylzvqZ/
gijrVOEHgVVEEd8rWcelylsfLhiKZH8gPZAdUoxp0vW/qxIGXcaFaus4UWtPAalnJaTPQsAvR72wrxph4lhWCt/7wQuF909vItHy
gAOwCjhJWhWRiTcS677rCr6mY7gaiOpGUayBArzQXBMEI2bH7XDDgq9qJvXBUFyHREsoKAgV8dOiKI1Zy1EAe+9leDl+fCEijx9H
wj6+aPRHb4ZpdJE1pByRGKNSjgeHbVmrRhoapyiMSvw8LnZpLLoYsT+k4L8yW75ZevEodFAEVN7KFRsMrO0gu8tLnDoGATmWPiqg
RyVI28H/RVVJXrXYzauqXtQVYmtHWtpM4r1Pyxm8C5FjrX0Od0V9mcGwCv/T51B8/hwEhJCi1IOSbY2rF0CvvkDBwVmPG34FovxZ
JHTfp+/pPmJwjcjG23iqg2paHxb0+fLyyydxJT4FLnfDj/xBkitAggflO5onTSzpPNg6QkpZRIsm5wh4sLmPL9nR4zuz8c5cabG2
wQS1VfxqSjUdVhmUSUcIyR9Z7YMOvdAGq1Mmje15AzNFDPlpQ3uxqzJLYYqM2dPUeiuxaOXOb2rGDsfWjj0iCnu6BmE2g6OjBx2f
NvqeLcWpgUqcmidu3wkVgUFOcPyk95TfIIwJwR7SAgJ3J+/i9g4AOoP7L56DDsuTmmGK+xgc32lJcrLRVNsgbb33gUqax9YmHcsH
B22rFtSAP2dPKkVdkB0yLk5U2WelEruqL1NsmLwBZ61EXbXdVaeaIkNCQzhpDqozdeRgCjXZwJDcR8kix+nQ0KJGufc3qt5cbyOs
bsUHsemiUj11koAIS6eRbB3NxImN08DB1YG/wTG9vJ2csqkQgDYPjngIUDM7Wjzckoxe1QELR3ucEwQ1POJ9k6VqbtHgBzXZGoHh
iRAZ3FcaETLFtD6ZZQvU5jiZlf5wvzn/YTjv0LGIggpWIJmVsFbrkOiGKVwNiD9tQyvNydb2m7FvoomNPrUCD1t9z7jAt8wIfc5Q
vc39GyL1tSWMy+RJg8RVDSj9tkye9wviIPoQgBLCc1ILCZDLG4oqJKGN94t3hmXP6sweGJTK8gIuLlVHTHhBEFPAt4gu0+6OOEyl
mDTYcXxXVblP9lw++0uaCsVftuLv4jr6DjllETV1HZz9+P6BoOky9OPlKk5P4Sar56TB2Y6hmqJVMu6fRgS0wvgLCiNnAGShUGuf
Q0+VJnQYt6jSELWtIcCMPMo6ZE5XVgN/O6tgXY94+z7P55WUvYg4QIDkkkHflVflIevQJFGBjujGGzLNqN9TZaIoY/Q6Y3iFQuTz
jjbKDmRSq80M+hRtQ3Gvnm2IGDMFHNRpk31qvwKnAK4eORjhvBNcxtMb7Gxcx9luo7iuIRm6c4MbrbNNug8YFtO1sX88BHzdA102
Yo9g5fAfP9jq+s6hmmU6bZc0925qtcnQRJw6j8tSNVwmj7UzCX3Wq6FIwkM6fYOVG1yBnYTjFP/F8oOX+4iyCJXTboY8JQhfARi7
POAh42lUq1CaObQF05utePEeJVX97NtiLSv3Fbcvup3RvMrHOM/X19H1X5kj+zbotxtTzaR3cFMJOLXJrdXpzfK+kM6Igbu4Vv4V
QsSnYEDC8QOFJ/XdEUrEvUyQxmG3/ghzRxmH5xqwcLInIyrfuXpUwMnVrBM3Ce0UwSUoDYh+I5GInk4OgurXd86hpCqKmJOfti57
LMFihiJOtRvCux3JdkX9YYnBK8P8nxKGrTrAKPetRr2kJdKQb+h0JWwU/DYa4E6OkZ9UDsMOij+T6yi7gCBKOkSWN0hEJ0wtbduh
wQVZ8JT46PlaBvd03p5mS80eEFpBYHGUiUfi4JpzXx2ntdjES6yUJtXeBMLinDrT6JR2f9JvkEpmItshT9zbUEdjLfLFy0siEOSy
U5EMde700PPVFKZozefFQFyiwu3ijuoOik9eSm3BT19P0uuFjSDsJVl5kOBQshXSC5kAEjoNeNqLlWuc4QUQZ01VFpzzrb2MwMPS
/Eqv7ZNEta0tDIirCNT6yD0otVMv4GEuDbacPRpbZC0ltEBQIzdsdCgBDjCc+Xq8K9GrImk1qqh4OBMEx2Fshp7EkQ7PlqfTGBb7
xmvjveqepQagTsm0VOQ6vDjNSPrYkD6qou47pU/7yTDSbkM9oAzFYjJxpk265THTpsnoiYr3nieSMomBepJZhvmT+QOC+fZMy3DC
2Cg4zC7gIuVkrWU90d06i9qB16/AQMW+w7TBfxOayWtoJvfo5CnwoqLx/V9DQbGXZqNxGczHBF9sp34bimEgGwozfjWI/lBN1RpM
5zHQ+j2EMJDHTVXZwwRhSxOyHavQCQWhHM7WUbBiWxiBgzkoCcx3xzt6tE0dcZ7txnVaUNTfmJ0Iee/zd9/7s46Oxh3gl6ehRDAe
iHAOATzJRI0z7940/qivKcT6hMakRX8+nplC6quiFLEkufODKKl7/MvfMvDsqt1zRyXVnG9u+Q03QHannkzzP+Pnt9CZio7SH+ej
cz7YgAe7tgOMKQxbpkS1SNWUnTkwWYg4I3lvGrjQDGOfHcZRCg0VJhNXqacfm8UWz5kVMMWbccyyXWii7ChHozQn6IU6D36Vs5mK
gZmsbo/BBHOjeiClye8gGNDDL1OGzdcEDb86oe4thYb9lTmHn832VKSviGRhiMYX8wcQSd8rlj8gQfDhmXHstZl1DJ+tWvW7RGBa
Gkoaum0yf/VzzPLYYwErdTsUCwHnnxlZnchBz65OpToOJ005deEEZKSeqm+QWC/Cl4sxIlys7kMGM3PUi5Uxdvdsll6sBusILxzr
pmqA5DDN7a/UhMD7pBJkPaD82vTqeMqGTpKv2sd80jr1BfvGs8Lt0uyVfuwUT1w6eaM84DT3VDONEhn9X5xOZb85K/ImYqRi08rx
eMaax3IYpNmPFrAHaL17Whuqh08Xk/GurvxCqgUB+/r3iuXbjeyHkvZ/anDfNkBbUsmS10wa5CUXYoluBrlSFeaTo/I3HvpX8zQ7
uQBhY6CDa3rmZgPb+G2rG1SeJRCWGWKuWgbAswMSMzw7OUylzxtOzwZNwUmoXuy16LeLW/UnjP68Ms+bdjjZ0wmDMdIfC3Z/fvrj
/qzFO2HSzOu1yRNjg82fSywhKX4WNtzIygp9OwHDh06atw1EvOoAbxv9zr6ZU0Oa52fZsvHQmvJb4uLoGN9gdyEITCS+9K1q4QMT
q4ZvnLNxe+JWm2YztIH6qwbXs4bg+Ux9qPVP8XAH2Sy2iM1Sf9icbQ6/SYVpM16nwQC9hs+0is5/WuFBqc8tIaToNEiLfc5563vD
Z1TTdA0TThAJujvq9dMG+r/xb6y5GDpvxBXi4vWWeqtSPcZPGcLTansOwa1/O0Nwe3oYKG8JwX8BUEsDBBQAAAAIAAAANF2e2IpP
7QYAAJYRAAAbAAAAc3JjL2V2YWwvcGFpcmVkX2FuYWx5c2lzLnB5jVhZj+M2En7vX6H0C6Udtts9wCAZNRggRy92gFxAgn0xBIGW
KJtpidKStMeO4f++VSR12e5kDCRNkcU6vzo49/f3n3584LXcKFFGHZca/khVCS1UIZ5hWYpOwP+UjXZK2ohFRgDJeqfKWtBIib3Q
EVdRq+VGqsX9/f1dpdsmKtq6FoWVrTKRbLpW26gUFd/VtpSFvQtbf5pW9Wu1a7pjxE2kurs7oI1exVGUsW4/GxpVUtSlSdK7CH7t
zrLT2S2rVkcatIyQzJ/iD64yu+tqEetVlTmqCqkCm4FOOil4AjzTSHNpRPRfXu/Ei9atjitSAhdZcCuidm2E3nM0KY1OcO1MRkZw
fQVbGdNuSwu7046pN8U7NuZ0TRthtSyo9xf7N6+NCGZ55diKiE6athS5LEn2Ll4RT5sbKzqSoc5+IxJwN1plXgvgzbzHOA1mUv+9
plOz4bpqbcSBScQXQGHi5Cu2DqsbPiCNNEaqTY+OTz8axEXRNuBf8AtXvD4aCUFSLYZ6Z52PgnM6odkk8HEtjU2eo1KaotUlOxGe
t6o+5mZXFMIYki4pWd/Yau32eqPist5pARsjGkI8DUAKfZGMoDjQI+MuSnTt/kxhEFzKVQn/HePDYiNs/AqeOYaVZ46sY/KffA8p
UxJKtmBOq4/Dd8PNa64FN+iAiWwHiivPBo/iJQMuqSDtyAycGCnVLaSpJCSfiKu65TY+rDyIsiTBKN4mOo5Et4KqWuXJEaQQSzER
DDFD/6yWWbbgHab/leCHKyFTtf0mY2SI2MwRijeCzUOKtwbuLgoDaw/zS5zML3iS9TXJJZcZbGZKBUSuULnsHXua5vGJNIIrknqj
wdf4Ga/6xd6DY4/gAN8t9uhnSCbwCo2IykM+gxtqoWKgSCjsesSFTZ5c5vUvrRKUBK04FGOSho+bHh4vnX3Jkcpiuapjr03Aov9g
oDk3XGt+DMe0tMdOMGfgrE6gcj2HGzASTWeP05YQYFRIhrr0nCZcvmXvRzRotUFdNAS8bRahTuSwG39cvn/6OIKq1PyzYZ7FCs4X
aN5GaBMv6YQ5jZ+W8JtuJUnmo8QP0rCnkSWoCKL/t+PKSmgUTgJdLZbvP9DFx68/ZMnCtlit4uRtKHgZnj8Em/zw6eOHHL2Re2/k
EOxCOAEkLSSGfdJRp5QBB70dBC66Y5IGGb0yIbyu6v4l4o7bbYgtbkPpKWOEMEbLa7zCJrsAdUsTG49U48oYXn10xO/IAolqKFkL
5JBbcbAxTABtCYWfkZ2tHr4hycJAL7S1VA7cvrxD/aJF3RpRMieb4A4UerkXA8IT6o88XV63bTfmRDLoXoi69u0eDYcOWQpNuW7o
K9zfyEZM6mlvm55PAIg1aPnEeS6jGnsncPFLYOUXxVYUr10LEPLfAlycexEkSxiL35LvbYZquW4NCx3mdFNeMuqFDjlDyxNQ3gsL
/T17LrZcbQQuh7Y1isQ7XsRobluXzB1CTR42nQSnmO9K30H/+Z5cNJ2xay3pE31/ceoomHO8i+TEcFLJqiWj7c/6DTotcC5qpZ4Q
XwmB2hJmoIrCnZd8wztC/9C7W7Smp3UCPWr+USR9i/jCDjqUzGvJIUR90zv5uKaOW4hsGrhOMJS+0hmEUv8XbtTlsAdrqOaitjx/
yRuSdmLlK0nWb/+edx1JoX79qzPjWZ9OrcqnjQSvT76BMCTXjMhcEgXT80lbyQdn5nuTO2e5i9POk52vfYXAguSYzFqnQ8gxd3bo
se87dUgRxlyvwAZ/GJKFeWyfb4DTRWUGh0v8zRKUvkmyHOP/t+DD3z/hb87vb4i+CHT4CwXhS4CHHk6R+RdB8CX3rHN8lOU/LxF6
E+T9npcainF/2ANwwF+Ie6dlw/WRTcttyBWM7lj2QiH63pWi76AYuUhflFzGnvrtWeVlDBmNOZP5Uhf64/UrYv4ADDqmPf1qKMvD
EKuHyQZH/NNE7bGJmPNX8CgZLTj7M9cxA+dhvrs5EU1eRr6cz+Yis2ucJ09NOgxowxwJKjcTXXpDTJZN2nZItnCYhKPGe34sMLOq
kpznI4yBJ9oOCgT54deff/vp5Y8XILdcw0MH9v7EKEUWLFPQ/B9Lbvljx5WoXY968IJhkNSSryXMA8fnyGy5e8cIu21L8+jsNo9j
zA28yjobHpAg67OQm61FBcKIEH2Wdoug8rUqevi2XxpcQzgeIRi4RB3gqSlgbqsjbiPBiy2Ml3tREyyWDgOQON7N1CEgd/oEVOWj
VnmAMGSEX1ACORBSEcY1v6Cklo0Mb9oUuslePLga1sfPQBkUMMCYQssO5x4HbngIa1EAOJ7xWQzqSiDFf1PBF5uRGyUrWWBxfSg1
3AHTD1Yog0LOd/8HUEsDBBQAAAAIAAAANF11mxh2HAwAALofAAAeAAAAc3JjL2V2YWwvcmFua2luZ19kaWFnbm9zdGljLnB5rVnr
b9vWFf+uv+KO+RAypWU73YpVqIoBXYsUSLPCC7YBgsDS4pXFWSJZkkrjFgWcpkvsNLbbLnHaPJu2ibMWtbO+4sR2A2z/ySZS0qf8
CzvnPviS5eTDBMQRL8/rnsfvnHulKEq0+PlwcTm6cK+3dz1e/TR6tNZ7fCO+eGawdSFe/+7J7tK/Nn5bfv7J7sXe483o65X+8tKT
3eX/Ln5QKs0Y82pLI1XSMKhzSm3p5N87xrxG/rP0KenYjtFNX3S1UonzD+6e6X/wEMT2tleHZ+/1974fbHwYLX0abV6M/nYv2no4
3PsYFDzZvVqaIP1r29HHF/vXb0WbN6PVc9Ha97De21mNzv3Q/24d5ETLK/2rH3KCwcYH8U8fTfKdcOr+7nr/izOkheZKaaAovvwj
3zVIi5c3BrcvEq9tOg71yw3TsWzLDKlhNkLbdYyAvh2oGgEtR45wVnKMxN/dEWoerUVLV44cQfdsr0TnVqK1b6K19eHd9d72N9GF
L4aLt6JHd7Pq4ys/R7duTfZ2vurtPAD9/dWt6Muz0dK5+NKWsIXJB4ncMf1vt8BVwgeMbHD/bP/SPZDV214ENaTS7DqNylvJFtwg
NJq+2zHmTC94K6t88NMD5nzmw6Ub0cZH8Y3bvZ2fh+dX4ku/RKu3xK7Aq7uL0dJ90BetLct4rYBWEtDQCEJw0GTHPUVPumTw+JPe
7m78ybne3orIjGSvXy3Gt+5wjf1L/+R2x+sPwTGDvb3e9k68dWnwy9kM2ZLw4rVH0eZV0mjRxrzn2k4Y1Cam64n0eHkxvr7MnQHp
B1EfbF3u/bIRbd4ebN7msQBNvUer8bUf4/X78b3b0U3IjGs3YZfD8+fjLx5MDr9aHX7+j+FnS9Hi7iTPBiCLbzxGFYqilNCDxDCa
3bDrU8Mgdsdz/ZCAj13YPqRGUOI0DbfdpixZAklk0be7lL+FXDIbbTMIaPpWLnGKcMGznTn58rgdhDr5g4fyzLZO/oiinAbVycmu
16alkqBzuh1vgZgBcTxhRxki7zTtRNIr7Em+g0Ish+4CFqQkmDE73hvUn6OvOqd08rpjh8Bi2agZHo2/nGR/j+Pf10+cfPUEPKd7
NTy3bTcWpPiOa9F2WaSgVPAmf0S2bErmed5x/bZlsO+S78+49AaulEql36XuYn/J72nDDsCCNzExKiUCH5/O2R1aIUHos2cb9lLJ
74itez5t2qdFaQcV5uxas+2aYR3eHiJQFoR6dgCqCa8VLAIJNoAB2aqHbI3WtnjpQGoyBe4sSHW8smOZvm8ukPznEEmBa+/vUGUc
siSn0QJz9mc/RNRjz03rxLI7WkYIA7mMENjYU4QIEaQohG8M3G3RJjEs16GGT83AdVTbaboV4GqEGpl4GV3Mfd50fTIPniaqglnB
QqLoRAlNuz0H+IDfzVnH9TtmG2QBWphtXOtgxln4TbwDK23xLoQout1Q0bgKFsomQQvKczRU5zPrPOxQmw6ZL2UelJbr2++CKWIv
ImMNS2SNwfFEhTqoFCogk0WQss25iighHUCPWhWwI9Rz+osfhyNjwEgBmI5O6aRjnjZESiXrv56aYr5k6ZdL5zrfIOAPIjxDQcCr
4bVzGKvLd4aLuwC3mDh7d3t7j1EcBYmDjbvR2ieAe/HK5cHqgyS0mKEff5skKYd18hyRrRThFKGOuQ8gqIpp40MHdDtl8J3ZbYcG
rKu4fWB78cUXNUZ7DChBtQo+YriCKef6C7B76gWchHu5st8WgblWT1LIwBQCnXNUzboqnwFt6qhcokZerqZ+zkVjFhJ2PuWC4gdN
OQxQcdGGlAMUqrKyV2F75a5jgyUddfqoTo4e1bSDgwxp0gb8P0WNwAO/7CNn4nmdTD1VTMeEEWmcCDRl+oWnysDAVDESyIvJMEf9
QIWsmzampqbwn6ZpiQiAGPAIBsyn0MZVnu86c1WOimEIkLI2hmEB/1ePQQZMp2QSakbIRiWVTc+jjqXCc/qSQ3EegpPEwE8hOdBs
TBCeY/nIQ4aA7JpsU3XyMpkq/6Yy4ju3xVOc4aIKkBWq0kYNgBEaMa3Ca2bN80e1EX5zlF+6YT9+dHPL9Kg6Acg9PSqOZ7T0Tq5I
crHRCVPFPQaKwGZo9d6Cit9huDZb2qjwfDUw63FSL/ZvdICOxZ+XwFaxC+gQA54z6HjVzJNxk+QOCi+la8a8PjA7RFTRgtEwplsT
mC9GxIrEhbrA/llInUbLwOljP7y3vEp+mNBJOvRnW+hoFTbcDuQn9FkW61y3YMjOZrWaeMlSHJpKPUX3Z5m/Ac9hFOZnguyhRU4f
F9NDADtMROf34sv3YQDub17hxwW+ngF52ZuNjghqulDi2wrCYExN8nFAvsXtjAVy1hegpZfNLgAvNH+PmmFgeNQ3kvNVpoRTRLKg
/YjEh695XKKm314Ala+Z7YDmUMJEzUBfmO5yQTOeJZ3HZpzUfdLv0qdUGshg1HkhzLEy0zncKzDWKIXCFT6WhIrYUUh9OE+D0yxF
K4h1QtvJ2ASNzQh9868YGq6G7xV4azjR17UUYNvUtA4iPp4l5pYBZTpfjYQgLZ5aBTpgfUwEcJzLBoGrNguukDvJO624mzxPsqMD
mI4XmcYGPdnyyDj8NLQ9RF6zT1NrQrgKYNI9DWc1LIYKEcFsIwBS/xQ/SpJZCpBCiTkbuP4sHgc5kpUzMk8CWoJRODcE4HBw0AQX
DCUDQKgTOJiSZrfdhjIP5ieCbqNBg0C8TQW907LblE1U0sUaeYk9p/HTsNdXDoyHfMaD+VOikCzkaXM1kT8hJtL1VJouQZehrTxq
6hlMywS2UEj8Ucv2DJ4agPEdajpMfQDjlmQUDQRBrIuyE9gKVHZSrWTOqLq8PKqkB97RbjN2kNunC2XPHmP50psq17dQubwzqMkr
gxpO24jSJ1jdAZZQH9er+MzaFJ7qkp4UXb8XrVzGeyt5fuhtX3iye5VfQ0Hj6e1+hoeHrYfx1hqSZXvSmavZGyp+EQONZ/D4UnTt
Jpkhve3V3vbX0Z0rIz1JnPnx6MeeIfH9sIqPZWgYTejeXRhsfZVHDycwfm8AO4H/DXH2wNYhJwrWPJLBjLF1jRZ2YsBTi40DOAjL
+zL8n0eVMbLRp1VtafLGAJ3E6wLg1gr2M22CGf0M5mPQ2JViRv+YK0fRkFnKI3nNqx2tM7D1EGwltwEY0ISKDjhWs1wAajYxFlJE
Q6wrrBHAFMQNTAlCobNyTt7HERQSi+VJAlI7cSEOuwA4BUKdjU6mqLcMeMrhIR2IcF+1ejo/JEL4bsDeJGvR0hM5oEYuG7l4AeQq
JbGyZtf1nA2wAFoLoyFGXk+1Mybpe/7QFBMy+ig3umSdwQ8Gick1JXmvMIHeQhVHiBSnsoaBiAxn9o2S9uGsR2rKPF1Q6uRXGUYD
llTcS4KPaHnh2sS0Ic5/Amijr/q+66vKKzIpcKIIBHyAOxotCiZSniIdM2y0xMg/mQLiJCRg6MLBQswmM7CPpO+KGLDyq5MJkRjQ
/9KXWg6W31NmFEBOnSiMR2FXJir7DnmlpAWssAHdDLjL0/XCkTkTgUoaLZCU828lF4i8hMMZCGBOhe4sseBwZRQf9MMitxKasYBR
UCT4fNoNqHW4kst8WaPvi84EpPNoiGWbcw5syW78vxtT4cJs36ucwjVZYnEwpsXwdiDaR+ZalYifkno7d6K1C8MvP8QfckRDYf1l
pGvMjDumpJkgCNJjXIYqyYSDiMYhVwpfGWKWopIsf80F8YdQBdXMYcl2LHoaQQfhizrdDvWhltSCzzN163bxpmXsPJKp9xTNmgdM
DykYJFNBGr0aM6+eA5tgtFOwGCcaZpJpC2ytQRlnRr00KDmaTDVniJPY5GgzSLo/fOao8+iZMvAo5Ug5zmRoRLgk0XvzFaSbr2du
vA/EhBEA0AuVrb2fImXSNGaCMTiYg7z0QR8HbXn4OwjmUozlbtEPi60zyMIvBWE4KhtoVzI8I5jj/DyjMXSGmetd6rt5Gk5AXqqS
aTrxgqYlEPYsPWvcb2hmgP5PScplv+sYtpv8xmbP0SDMepSvqO8peK0A9nEJqrxnAPP51QN6KbmG2K9+xKmc0+XvHEAIjI/8Dc6R
+7KntYsBPXgIBIH8R73UYPQNJND/AFBLAwQUAAAACAAAADRdz6+sGFgDAAD8BQAAEQAAAHNyYy9ldmFsL3N0YXRzLnB5nVTPb9xE
FL7vX/HwyabOZjeiElp1e2k5cOECgkNVWRN73B3VnpnOeFEShLSklCY0iRaEQCVp+uOStmq3IFVtSRMi8a90vT9O+Rd443GCt0Iq
whd73vfNvPe+z28cxxm/vjsZ3B++2hrdeznaeTLZ+3aycf34YO2vvQ/rZ48P1o8Pfh3vbeZP+9Mbm/mzP970vsnXvst/X52f3Hyc
f/9ofDgYHt3PN/anvzxHbHi4NX3ww3D/1vD1C7jw8ZvequM4tViJFIIg7mZdRYMAWCqFyoBwLjKSMcF1rVbGeDeVy0A0cFmr1SIa
gyRM0ShIKeFBxOLYJS0E6zwiSpFlHxarSw/mzkPEwqxVA3wwuS07fznAnvL+hu1lHr/ynf3R7WdFhxuTo5/y7d38zs28d4BUOAPT
Xt9ScVl2YQ6MoG2yEV1kcwnmq64XvYLF4llSXXeIpPBee5ZbhoWCCOtnqSE0beHmUYRpCp+TpEs/Ukoo1/m0K2WyDCnJwg6NQHA6
h9so1yghSUBSNacpAjSOaZhpH1BfkEIkJiaZFhHVji1RUfSCw1eO0dVpQZwIkrlYnlm7kef54OB5gTkP4cg/LavQdVGITGeKyCBk
CAfVNe7+uvRuNr40axxvAeMZCrrQaDR8IInskLIQDDbqjbOFm1lXJvRSEfYterl1ovJSXbMVCudgoSKb7cz0wgn3wb7LrvkVa6Ai
PBJpHWsk3SQLMO42LMX0r0uXC58uIVgPO4KF1F3ywSRs27w+5pIJCWn7M9WlnpXOgxgNxX+co4H8CnW5d3lGcvdUatQ3pDxjCXWL
rD40Gw143yoB87CALszI/s6dbhP/x8p2zyuNWGRcpIwkxoarhe4n+v8P4XEYvmCJFhzs3ONkTXureX/NTv/4wW+jH3fnJ0d3hn/e
KuZre7SzPr3dn26/sNjw1ebk+uFo6+Ho56fjnbv5YDcfrOc3HlYGzYwQtLGa/2ZsccNoc5nojIX65Ib5RKiUJBcxWLBWsL1/Qq5X
Z/zLIIzit2QruBK5V3HJ7dxT1A8jTbwaVlDolVPE+EAVQq6sYO4CfnDPw89ia0HtkCRGouFg7fqaynBPaZo0VF494QND+5dTZn+j
lCy56Jh/UsdckcWMb4kz7jYr+JkS92p/A1BLAwQUAAAACAAAADRdAAAAAAIAAAAAAAAAFQAAAHNyYy9tb2RlbC9fX2luaXRfXy5w
eQMAUEsDBBQAAAAIAAAANF3lJ9n35AsAADcmAAATAAAAc3JjL21vZGVsL2J1ZmZlci5wea1aW3PTSBZ+96/oMS9ycJywtcvWpEbU
DjXMpWp3mYKteUmlVIrdtgWypJFkwEtRlWFygyWEGcgECAyBhYRihnAZllsCqdq/QiQnT/yFPd2tS7fUNrC7fkjs7nPpPn3Od85p
qVgsdtfnd+6dC5Z+Di+97m5cDKYfv924+vlXnx9EW8/Po0PYw+4x23Dfbsz+e/WPlb1vN868mThdKARTvwYvfgsnVrsvV8LrN2B6
a3MtuD0H88BfGER5ESiYerT18peBgeDCua3nE8H9xe2zp3duTXbXFgcGiIDnc+HlB8jDjRa2fLS9djNceEjlnQvWXuzMzDNV3Ws3
grWfu5duhAuzZCmDiC0+XH4WXvsVqSi48Mv209+C2zeC89PB/OPu1clg6WWwdnVnYTN4ubL96u725ovumZlw7V9vN5Z2ZuaC+WX2
E1ZLLHD/MqgOpu7Al+D0XaYifDC/9fwes093/Ul49nawdi5ceBKs3QTi7ScroBr27fku1lto69Vc99Xam4nvgksPYKdD4fyPII8p
gT3BRLj6CogIBbUCGXl2OXz0cChc2gznbg2F//ixu34dhgsIBS+e7LyeDGang+ffEw6qcuv1anj9Tvjyws7lpyA1nZ2eAmOhpu41
YeU8Sbg8073/Opi/t725xGSEi3eCzUUwL1ieDN5f2XqxHFy5G87+xPa4vQpqrxALFIvFQt21W0jT6m2/7WJNQ0bLsV0f6ZZl+7pv
2JZXKERjRL1pjDOWmu7rVVP3POzFPMlQGdUNbNYYod9xDKsR03xmVP0y+rPhwd+DDpGvm4kCq91yOkj3kOUUCoU/JfIK9C86zHxo
BKyHkD3ujQBdxarprqt3yNAupPxt954ymdJqRqtE6fSqL6Mrk4mU6phuGrWRZEWjKcMY+N5fbQtTMuwYnl3DGqEFr4ApsCBdjWs0
DEvzfOyMIAP8XEXDBTpTw3Uwr2N7vmZYhq9piofNeoltgnyMOiIjFboEZHhUWzpNPty8SvYCBJ5iYouKqsBGSmVUAztjFSbHbdvU
SoVevLpHt6Wk4715haVVvKbuYPSRijKqS7B7lAyB8UuESKBBu9EecUuubngYfaObbXzAdW1XKX5lsVXGSEHVFYXFgEvyC9KtjkKV
k23Bd/hXM+p1hSfxyNYUOJFSCe1Dw6V3reIvuncUtdqej8Yx0kGjhVuO32EOghwX140TqG6bpn0c19B4Bzl6rQb+DQtNjtsa7/hw
QPSc0eA+4g+pWhdDoFlkLLFXhTEQKyXDYDXZMNtVNJFqrNqWDzbTjuJOqhYcNFXbhNOP4pcc5O/+sFdJTdustB0INqxQ/yDCjEbb
bvOeQo614ttsZ6UPYiUO0JeV25mELDJYs9LEJ2pGA3s+rFyCDvvb9Tp2P23XjMjagG4M2kU4nyVg+WAdsgQAZDB/GvIDw8ghHh5Z
RixG4c0yAIligwBEGuJksm0Z37axFvmtB19whsKwIFn6uJbQiNPjdOWaZ9o9Zhy9Y9p6TaO2kVL4ANamBrYxWmBRGWFVd/Sq4Xdk
c/gYoDKBenHYxY6pV7FkxXqtZXge4dBcfARXYW8iQd1wAfBiuZruc9gKdAKoMlpOWX/yyIaa3iDbIJkkJqFJR4F40Numr9XB72y3
o5pAUcpyAvLDmRrjbXacJCuNwkAZ9RVVA7JIlN12q1hzIKT+Z1l05x2t5urHtUhu1W5Tm3+wrMgdYjwgEc9lqgQvfFsjPClWkF85
jDopYGUxEwTFEYbFmeGyyCQLjphTNpdhz0VOzJubyDDyMRXz8GNyciHQMmzCnJxdFoUZKTKSjDAxUmN+cTTDkgRwTJ0MZAj5kI5p
+bEMuSTOYy7JVIY5hwExa25CyigCgsgrzmXYeYBInJQb600uRLKEVZjPiumFCImcXgSyI5LBgXBeMgK5U/JYkHFGfiplPgXZlaVU
bT+sleXVEa6Y5erYsiyvcEWWxHUBikg5Iw5m6tU0T1J8jwp/AoCjYyIlwR0xC4yOIclnV9TshbMXgh8uQ/fIurdsZs8KJ4cVy08y
EvCMCZp2IWn7xnoz1gPznRjUFhk9FsU+kj1la+c2ETx7HNye7F6YTsrkcGIdms+MPCKNFIMeOW+SleGvkrFxEoBekrXTOR4TpNMs
4iVTH5L5s1zvXQOkjDQKWEz1TJonT/GtGDQmcRPWqzhPepfYD7lSW8wD/eV47ZYSV/fQqdShVYFm2UI9ZfMB+d8U8nINYs+Tlt0V
vm0oVbBVhd5WKUIZbxjFd1bgyaJd3IDwwG4ECKB1JG7Vy4geDXeSJHbym6KNZiO11D4ZcLyrdTtEcRFKoFoDfL5KbzBQ0zZrCNwm
iRfDqppt0rGhFrR6xWxQRJG4W0V7khkwDw2hhmiwXjEHqbGmwJecAWEsNZuntxwTRzYb1/1qU/OMv2MKoGXkWg16a+HqVs1uVb7A
FnZ1qPWo6QRM5IxYOwHLBE4ojnzcwK6nDJclvgxHBIrUVGcpafRjGoRNMC6HtSTMCD6NCmSjxhh1OYO4HKgfExwxHhXPzWlSW6bo
CkIEAlgL0Bge7fbzdyGpwXOhP+o0xxLhudkKeIXiNMtomF5HZA+H7jA9Hp30kXGKa7suOXWZL0eoRM8l14GSD6k4iOFa+glyHIKX
DSKHoYKTxCzJRGM8s9aE05aDGm9snUigLZFgrfF29ShNALR8Yb8UvSTQxEpG2TQRHg9Rm7HhnN2Ybd9vdeRALTGnfuiZp+qiY04H
ep1shNSpvwnInQtP7vgU8fpNrBFU/gzFmkvW0ahJBKYQURLZcs2MKonazLmmrcz7EgvbV6NfUkpZkxIzgIXz+tAA0r4+cEg7fOAL
7eA3Bw59eeDTz0TJIpSr72xpkuJEzRQrIhlfp6j50kUklrQsCY+sg8mVMmqPEkfGJtYyAme/7oVvVNR8t9KrGVHjiM2Q9+o51DR6
JAaVNRdqcmEgwVa5w/HVTGQAocDhuMiNXs6DIHD3/p5UvV93/KZtoeDBi+1HN8EBg6nvoeYN59agpo8e8mw8hPqblNrrU1EtvvGw
uxY9BmG3fJnrPdBIyxceGBss/4oFCgEw0y6jJk1oCkHxYUiiyp4y2sO+0G/s6zD7Hv1gv7TktxaNDAx8XBIfAZg2+oTiLvnXNDK1
DgOoevGkaZ8aPNk0ThUL3Hhx3x78cTHp2sgzOoZlCtfAlZJLUfbcjH9Qt735Q3jtRvfeYjD/z7cbV8P1m2Ciree3wmsT4eLqm4nT
wXfz5JHaq4vBmbnw2stg9ml0OZrmS6h53rf+43OmCPZxNCYFZSOS0KM/rOiOgy2iuZEtxwCt09kUr3NkNBvFlBldx5uGiWVwtw8a
NajM5HnlfapXcReO7SjDpTwB3UTvSbb0nvNpfydUs5HD9YAy+QOoVGieQRVqmsQLkwfEfV3xwjnBDy9Ohg+fhI+Wd2ZmwuVn4Ird
+2fCldPd8zNbm9e7C1d2FjbBUbdXprtLP0Gwbz+7u7W+Hpy9GVyfCc5NpHf2H3BZQRyWu73m7y7aDqy7VElk9L2y0KDwZk/Yopo9
vqSFcYWokHQa7MJf2uX+nwMrOfBIa5/njHERktzW8J2ZhDyWqEove4aG5PzZju8jVab9XS3ffiAajBo+N3kjwcXftg34ieC/bg6S
FidOnF6u4esLNlbWu7nlS2Dhk8zR9gl5GXCli+LAy+oT+nLUIr2bqPpIdOeWOKrQIVqlUhYcjvTfSm47o0dY49XogRqwH0Zi9SJg
reCRpLDvQSfcS+VgLVp971qrN7qlKqR82ZXnbcyvMboco+tjVUZLP0qqDIqERw2LvT7wXnhEYjl3DwubJFKQqpLb8rpdzF09cUWA
DLZ4AUng5KVkQTxTsdOlqim48VLJk/O8QG4nkLRIbXcYghSMbOgmgkqte+kue+8nejx7djmYuhMuLocLs1DxddcnWd2TBQKitRSZ
2rc1erVBYit7gUyt6bcdE3NveJS510PGkpdLGJZ7vl49qox65Pk3f7vW8MbKSD9heOpw8ppJhoOM9OOILAKC6bso6erJvRT0gr03
kayxHKkVtiyVXhaWxl5mEBdXKvwHUEsDBBQAAAAIAAAANF1Ni12R6wgAAIEUAAAUAAAAc3JjL21vZGVsL3BsYW5uZXIucHnFWFtv
21YSftevONC+kDatyk7SLYRqsUBfukC2XaABuoBgsIxEWcRKpErS0LpPch35EttSkvpuJ74kcZyLJTsXx5KtGNif0uqQ1FP+ws45
h6Qoyc62TysYuvDMmfPNzDdzZhwOh/FmA1c3nGd38OwDvH7w8XwDl17h0jEurreLc07zwLmoOzVYnaars/959ufIFx/P534r/hwK
DSEm1t6c/q04aa2e4O1t+NI6e9w6ew9f2o/L7fXn7d06fLcb+9ZDsoo3H7WLxXbxzPlwH5cO2lMH9uYpvrdANILCygtr+6lT28OH
+636Dn40bx3swjsaRATYeRFvHeHND4AE1+rO8a5998QqTgKgj+cLrdNFPPneOZqyt7Zx9RFstOa3ATbTzFDZS8ftvTvWu3m20anu
2tVVd29l36keIl0uSHoKZWQpxTYyANZSHVfW0K/TD5DvLTDdmn+OKzVnqsnWQZNzsW4dPrbWas7+JJzTnqnYG3es5VncWALUvQ4P
/zq3g+8etJpbuFHBs6sUx5rr4IB/nf1pe3MlbB/O4Q+lz+zzX5zdBQoG109w6WkYzoAYWdV3eG6l/XAPTsorclIuKIaM8rqWVrKy
FzX7bLt1WgSJ1kUVP1mkvtuAs2LpcTUZ+yGfldQfkFV+iiurzJG4PI0rr+3zFXtnEmXARKtWaZ2+YNhaZ2UIHihEGYTnatbWKzzT
wJX7oN+aq4P1SNeyWW3cRATfUq3VeAA2Wse71vYvvpnu0UnNMMW0ruXEMSlvAIi12sCA3ajhmaa1fDQwQLxLHWe/rIF+FkjGUVDV
Oi27eOlBuLpLoksl7XIN7035koQiSwchhBhysCVA8QVGFKd22KrP4eoCcBRknJm3BGo4HA4RgEgU0+PmuC6LIlJyeU03kaSqmimZ
iqYaISZjTuQVdcxbv6kYpoC+zRMJKSug7+Qfx2U1KQvo1ng+K4dCrpw6nstPIMlAat57ZGp6MuMqjUSSmppWfLX/gHCpsv4VfeiK
FDQ9mxJzWkrOemLfk0d/J08E9Dfxn7fo+81QKJSS06jb7xy8iaYuKdmYDzKRzmqSOSogspaF1OhfAnf2vZJaLg2nxxCVEVAyPRbr
RiwgEw4ak0xZzLliKI6uRaI8GvoL+x2jmsHzwcrkZrPHDWAwZLbdeIfv3W+vvm1vrLNgk7JB5T0oiGW8tTMD1PQKFSQFOQIIRKpR
87WfnaRu9VEKMAB7GHUYS0j+EAVDyJDSsjkBFgBrWD20tor4yTPfSuRcPMSVRcJeChNywTl5A5wchJUmPiKVDXz8ZTwKz6yp53bT
Uz2mSVn4EkfW1ktgNYkEwsel1umhK+BZGHdNdmZeOI2XblW4u9MubuPGPjPZ8yj9JIriwLaIZEi6Lk104i+gFHBYjsMajcTn13m6
gxCgfwt5etUO3y/0KQfLOenf7oeSG89x0Ug0SAVir5TnebZbSZNfEUP5SYY0SwWUKCpH5dCXcQQqYj4J3QMH4+hGJMrMJP7zAEi3
DY5jX2F/Ymh4FPjmrhE76BMefYZGgIkMhC5DvquIAw5HaMIURPeQAfe0rgwYRAFBLzQDXpCuFqUwByhaHtIzmZUMw0sZZh7JWFFU
VMUURc6Qs+k/llcBH8HeCGyFBXjvfhwIRTygyhf6E2KXgHe5gBQnDQtIGhE8G3nSTMwtIqOgmMkMsg6fQtogaZiU2Po8vlemP0dI
+nUdLboqjRitmQlaHhNuBQl+jI7CqWzL7XEFKp63keMDOHHpHFfr9D57DIjI9QaptgRtCNyZ9ts9fL5sre3gI0j5ozBcX4ATEr69
XrJWmpA25GKl93M47tva3l8hUl5OgU19RiSBp0oKfOZZwRAD4EQ+ER1F4CCUR4raY/Ioq0R/hd95WXcpRQLOnEjDTSujopqdQLrU
JCkFIYAlzgttJKPpyk+aCoyKRq4Dk69Qr3Z898kjsrLKdSN2VVJS9kTB1/S/wtg5JuNFNIC949iCt8q84S+QE38fWxKjAWZwwzyy
Jh9AO+aHknQtry+AmG7xXn4LxRMqsb+LxE3y40ZQSsmknBUNOeAsH1NEyudlNcVxEmQG/EHVkbyi5mIY4dFVTR1pckuzrWYZsNkH
b1rNCqQOnl500c7OgAwpjH34hglAbiga+UJA8H5dILWR78ZHBUeo4DCpvcORGwKtdt1i5NW5WGjdlMBtAyQYg8ygEfKTy5Dbr0Br
ZqZPQ48zeupElz+u8a71zBHvd53ZF8wRQbOZI6ylE+t1HVwDIbzCCVeYFbCe3jzRyI3/q+FuelHxTkL5RUSUkqRtBJb92JtWcAuq
KXoJB9IIrvZgj05agq7hoKcuB4syACTuri4A99HXiNa5znjCOnavcyCvK5OSYO3OOBYW5gKxv/Z1+x+2sxZDzuXNCa6vogFj+d5u
49oI36sjETMKEF6S+9Jw36JRiHmLI72Lftjge1+gyHonTuROcW9i2nTHutpt7TbUpk6YehrlTMyfCRK0z4/cklVD0wmobzRVppFm
RQ0KsoCuije70hAH/War+YbFnd1uAow5d9xBkk5MrAfk/b7XhdE/7AERyIWSUVIpWeXpoLhJMCFn98B+0mhvnuDZh/jZPF5YIePk
WQkKZ6tRtlZ3XC1wdy4u2z/Xndpda+XQHfe8I3vHQ/q/AIYTzgnyF+ZAe/6V/XIe3ZYIZaFM0jntqslzIThkBo8MEhdSymAMM0wp
+S+u+9ruyjggGrSpRhyGEv8FpeorAX1NaOirhEiLDCHVawKruUCTDMuXMDZBPAqTFXfJ3Uq0d9TndTlFIFOORVy/cf6hAjUJwhWN
ZwJA+yAPDlNOiikl19FNuk/XHQxsomcopIcnlNFEjA2QgLjn0c3LZ8DLX92GEiUjoNFLcqG3CeU/oZmUFYWUE11Sx+TL3MiP9iUw
aZKorWNkhqDW87zA3NCd2MwHGai1mj7xySynQjQK9NsnIP/epAaKX/YvGEjoMptRyRxJR1b2Tx2vy+0t0hmfNTCxw6dvTj/qbjar
WqF70Ots6CcyzEz9dRICQctjruMmUAosBZKG/gtQSwMEFAAAAAgAAAA0XaS3Fn/bEgAAezMAABgAAABzcmMvbW9kZWwvd29ybGRf
bW9kZWwucHmtO2tzE0e23/UruuSqmxHI8mOXTa4rTl2S9QZqDUmBk0uVyzsM0thSIY2U0cjg3aTKjo1tQH6QGAzGDjgx2DHBCgkB
27Jx1e73m/9w0cxIn/gLe053z0yPRhZkKy7KnpnuPn3er27C4bB5baOyv2ytrFbKz6yHX9qzU5XtW/bNorWxan5z/dXe0odnPiFH
yanej1/tFWvfTli/XK9sw79R+9oza3TMnJ40t8df7U3/c/3t2B9f7V19OfplKGSX78GM6v4P9nrZmn1gzn0HMyoHW+baDEBkUKql
iUr5eWV7tja+Ye//VNk/sBc2zPkiLDQfLLI5AA/mh1qJOXMTvpOujGoku84buqLlU0Yqq50n1YMF8+43L0eLDAxb93IU96lObVb3
H9ZG75m7D9sq+zP2/labvfuLOX+jtvi0tnTHXnhi//TCXt2y726bpZ3qwTwww3z8sPpw0r57C8gNEWLObVrLVyvlWy4koKS69X11
tdhmPl+tTm+aX8+YuwuAKZBC0oqmtqU0Q9UMYq08AAwYH5ErrcR+WLZ3D6yZe+bak5ejY9X1CXP6K6Jn0+lswcAPU5uAk1VeAjxe
Ut5aCyVza7W6tWpe2QACqz+Ou0xqwAxAubI9Y07OmI9vm8sbgH64+u0jRk71xdfm1K659rRSnqHwHojYhIm9NIGynOMCXL5nbn1j
zsKHn4ICZIizrSrb35p749X1L4HtbL4rNI6gqsWzCVVOpvJGVh85T4ACBp4tamMaaF6dsfdG7b1b9v0x88WmPVtiCkaSjHccGGfW
eUKxWiTJ9ld7dxk+1uIzqzRX2d40R+/URkFms1ybKFZcXa+WrOUfkBFzN4BbjMOVXaTFerJq3fuabVbdemyXx9sYh0BREU22SZs1
+5W5O2deeYJkgN7MFxn82s0DUA6Q2oWCrrWmNILqoKt51SB05R3KV6s4Zd2fsq5Pws4iRw1ViSdVvXUwq8fVBGHmWFvdASCiUqCE
9kbNG/vm/IzH5sGCFu86H89qCaoGSlrW0mlQhiVQauC09fg7UOrKzn0QcW1pzlrereyuAc3m3O3a1BxgMSyDDqXSpI0My2lVSQBk
mHrkCCxE49j73lp4ceQIaBNDi3yoFPL5lKKR0729sNycf0Q62jqZ7VcP7li3S6SOHjBf6/EDlyoQGainOT9dgwVTm2C/5v5X5tZS
ZQeM6DpgDQYF21X3N6oHO9WxBZjJ1lb29uyJZ6jm+5MostslkTvVUsl8vsXVhTFlUFdVGXVGVnU9qyNTXL0QddzTiNIOcyTMbs2x
JXKCAO7iPjDNuvaA+xXmStoAXcZVjrSLSjgcDg3q2QyR5cGCUdBVWSapTC6rG0TRtKyhoMjyITbHGMmltCFn/KMcE2eUnFU/K4AZ
qVHSV8il1VCIz9AKmdwIUfJEyzmfwMbiSd9LTNPoFC0UaiHcULfHzSejqICgpKo2HDOyIzL+/ej9s/Lp46d6zhL031NPuZK1EELa
yWVZlWpTRXvjeoR0gK6opJMAY8kfyJCS4zr0R+Jo0zH6FfWJ/IkrFnmbZFR9SJWZhwydlM/1RMlJ+VP6u5f+PtdHv9Df53rpM/19
8nRfz+k+0k3A3Q2p0jsRSo3fZdtlQHgadBZ0yRpdB8xBZsy9QAirbF8DokCW3LHAF+bWachg4rRmN0AVmB+t3lmyvpmwr/9gP7pe
e3TbulUyS5M0AFwN/fXk6Z5Tx/tOfiD/+eSps11MLP1AVpTEYrEBQFPyE3eOE0TRfhOj5D62/B0ESbs857G4zWUrxKbKi5XqL7dI
AwsO9fYcP3O658/NEGRc/pQhZc5c45y7P2UeLDJeonjbCBMX0wVgDLCzsr1b2S4zzjGfhtkBC+Tbj63iVVcIzPlVdtfthXuUrDEi
K7lcekQeTCtDecT0L73HP2yGJlMMpgAM1Z1nGLkm5sy7L8zpNdio+nwFnLWn0BjOyPGPPz7z0fEPTsinfNrM0gJYQSjT0ODM+Vnr
1g55V1xSXQcXswvBX9wNLRrVDp2cubxr3SnBRmHz+U/2vQfW7Lo5/Yw5qrDLDpYEYdTeGneZgmpW2nP5WqyNHZhXZqzF+/bdG/bK
d/b+Dbu8zCP23Ezt4bQ5/aMYFBENAdVu0tEeaw+FQvG0ks+T/83q6cQpiLlpSdNi8FBIq5Eu8FCEJNRBcEQpLWXIspRX04NRkr2Q
lxOpTBehXFfihvCWTCUSqkZfcJP/7oySTEqT80aiiwymswp+hZ2PRSlw3w+CzagKLNZyMS2h6LoyQj4np7OaCovwD9s6H1fSapNJ
QcjqUFa+mNLUDLjOeBe5kM2mYXKfXgCICUNEDNAdziiXvU+dx2LtnBP4ky/kVF2KxFyORLwh4E2MswYW8if/MOcVDPMn/zBjHoyy
B/8gZyOM8if/sI9GmOR7909NIGEJw/8RyYbP+CfkjqQGXamQVJ6yt8vHXne0G+Xxd1XP5iVOObJ2JKd2w3fKzD90RgJLqSjZWgD9
xks5WsjJ97rJO10BiTto9Xe9gx6hv6MddC5KOjpjx6IgZfrLfUcRC2MDDaFRTA8H1/km8CifdXUI0lpVly8UBgdBl8IOruEoD75K
XgYjz2d1CehX8lTFJWdWA9ZEIm+wA8X/9VvQaY33qFM3mqLrKDstxpINI6VQ99ELWqfoniyZMkeiOPOM2vuJVI/wkF5gcKBw/EBN
pyW2wl1Zp71q4519YvPQ4DZ11LE4D5/6BQy3wGcfHJAuOeIonzCXs6eFtMIPgdwUq4jiLfba4jlSLatnPC/axcXRR2URIa3v+T54
eq2rkAdqBHlKWj1PgwoRgWjrfqDiC3nbAcbehsy3/rYdqW0fqdsAmOlDwU87TdwxyZ+9Z65fx8x3edOpj6/W8QOS/UuKnuAIJv3Y
NWARjTZ1NHg4Q+Ls7L6EofDKA4YDwgE8WN1PpORboIrqZYPiTiXC39PZIXCrEag1KNlYcDiCtL/fhbQdgigm585+6LlEY6BkxJiM
YUtBzZMybuBMB32XwMiS3jjUp84gV2+J0RhXDKmfraa0D4BtpjLdrR0CcOYWGPIYeApGLJ4saBelTneyO9edxcGnlUxOYh9poEab
h1dJjDjCVlwrHITEnX1K4GbZ5pXp2mYRU2yhvwMJkJvXQMpDC9t6zeAZnxvB8kLukdPV4Xq9oLLUlUt134O5gPsT1KTDrQGkjsX7
4a2f1zWOXPVjKR5kj5huUqVAzF1zYXrGCmNR1YYp0TytwMf+LlYpDIAMIXQKecjlxlPPNZhKK4RDpvc1np4+ZHpvcLrC0hyc0D4g
UKLWqR+nDTy042kSBg/QbmYSEdazwqXbFTlnRd8A1T9WhbM6A3nsZuxuL85tvwkwaXUUANk7QBrCxNl+kLSvJ4JkFu3AC/AGhl0J
YtYlq8Ghc3TossMdZJzLnwaz+3C2INGjRMIlrQ7HIk1X9zqr08JqyhUEoDZazJ0BwAjVmy0t1P4ji21uhE0KTdGpWCsPrN15sVvG
Oo9gw80qJqFcctrSzt6t2LaQOiPYIKBmzXoEzFwr29dpG5fwjuHyBusAmZNXcN+5UvXbR7w5dGO/Ul6zFnagaCf/P/kVqRys2Dfv
uH0G3msZ3cPNPVfFqkcGonpwo7K3h606WmSaW0VrGkmlbRKSuAT5EyBffXYF6GJocISf3DT3RrFnW94FSNXiuHn3qbhNK+el9DZS
GSxQKb72whNmBkIDh3axQRhQw9NCmtXvdZUr6427BJUe087dLIh6pO3sJ6c+ouW3XMglFMNp9oB0ZbH5w0tyEWfRRb7G4tLU7/i9
Vm8Dn+iaRC81v3Qjy2SNBdprkBDuu6QDqkTyX0Rq9dmj2B2IRGJGlkf1QFHTyJS8Lv3vlx6xKMySJLHZQNuwPDvisT2h5tLZETUh
e6kSsNWJ9jTJidQFKTEtkMWUhHoOJ9dLUsQpqv4cBuE7k53MlYHy5kHlF6x2/fVfAFQgk6DbexQ1R0R0aL6FTbMikVe+zEhsIbOj
C7FG+B/efs3KQ7qS4FqJyuA/ERE8a179jLVg4OH1CcxvPUTxVJ9t1UWkE0c73A4Qpsp8bxxxe0ERT59AaaUOt+Y6zHaZTIehiouI
W7qJwuH1KpIfrFa9HCRuNAfC0W8KhLUbYhrt3HSTzkALhDmWfmyPDJCmPy2UG5SHyKf6rgZg427TEWxrMGowp2LdMHA0jffk20RJ
h38LNZ1XXwe2CQUuWEfOLqj3GQti+aSSU/uFdC/psp81h96Piq0udDPDqbjajWvZowcTHAYxICjx/j3yhoHvGIj4iQCXIsO/xp4G
3THWTTwVNQaChusvYNeWMHbTcAlxlblJf4FyqJnys0bPPtvFPiXFAc9ufB8D4kjCIucgp1805wHe4aR27kHwWTmvL/w0WAslqzhm
Xd0x1ybs+UlI7qziFERnc3oFao7a0nx1ca5x3sNIcHs5EWJN3yIoRL8HYESJHsCd6PcKIZFIHOaOgU33HAWApS3d6uqGvbZbu/uM
oQqVuAjEV1KtTEHexM7SIH/x+ykPG/Hrb/dGfu/T3qxPyYzK72mQTc3W5D8rqOrfeZ7iOQJf9GNTmrog31idcb/eYmGTZHvjbm9z
Y/boCLoZXJlsxwyIUe/Pg2Lq5ZyiJRBea0ckFs9qRmqokC3kpUgwPwPhNfLp2HARmd9wki/UQx6YQL71w9KBJl5HbuZ3KDqC7xGy
Nm+UAql3Pi4KMUgxVKCeTo7FcwWgmh7Tio1Slt2C0uQNJX5RogsB8OVUvrsjQj1zvXY3SC5BzIIOUTH5c07uv2Q8Wm6QbOAXRo37
VO/OmvmmSnm2QfqTxDP0yRk8w9//GtMRVkSNLXG7dpwYZq0rq3jQ+oJf32jjF13WsLAL9kyS/vacS0+QEr92adlLAVPnCwKm29/a
MVDPaNaE55GAA3R5BR6uvTsZCeGhZOvv9wOBqYWwY9XfHTAqRt1VESmDZ4Vdwrlh1EsRAxVJg88N+3J4DwZqPefwsJ3mSKBdzl0G
POXFGCieUzeGBL47lZAzSv5itxswg4kxNhRoaQva5b9+Asrkv7JSFG+21N9gYfbjpchgiX2HZsk4GAyJLulgAM4LbSHMbfLcnJrM
y9ExvGawtWpvLbJrWOwAm5uKcK3IPb52dmCsBHhvcsWH7cBv67itTrv81Lpd8lq3eOvAu/ZQd+HB2dexSKSbn3sCI9ywE637ws2p
QaShKtcgb6SLxdzRyBpKum69FGm6hOqLu4QeRVJBRRyTZwN4cHwYHHSsnto58ZP52Pow5M17c/gUz7SqDRlJDFoURCxfyEg8xUel
cSnIpLRUBsZ4mC2k03I6dVGV+Pqoo2JAn/ONtBIMvdiRlWG51M6DT07V5Tx8TKtBkTTBNJ4taEb+Ny1BDcWOC3haCZ/Z17p43CeE
4ECror7yxn4Q1ZpgVIbNhcLAe434wgdD/hI4BpUJjU7iVVfURSBZ1z/Q3I3ZYVAAQW++oehDqhFYIaII6XqHgBf4+ftT5tQk/AYL
ZFaHlkrvLxwjRwie50idv45GYGEncuLXcWznXm79v73I3zrbfh3/m5ByprRheVjRXVohE5Na8YyTcRARQFkI+2fyqAmSg7g7AxSI
Ee+tIUeO0PNSvokLAiKIhy3CO0oabAlf+WkUDsJjLiWeHMezkAM5lsCEhx04A68EoHoLiZ6owsLLUZ98GcAoIhdDQsCw6CmEB8fV
af5wlCNBJ4D5a1mDSHzsPdIeiSkQKQV91ZUU0Pqpki6oPXi3UAr3DKv6CD2i0PA8Ia8OZbDRmSnkDZJUhlWicNfEuB1muDinwQIp
bRynCEMd84tAkUoPXP23Gw+L42+Q6DUOvLo6KLuB8HWTG0d3qf4CnHe779PeCA3liVTccEN4k9uZ2FMO3MVkFy3dyp7dVfaFSwqZ
96/oVuQfb+mgpm9B/JyfgChIzpw620Osmz/a5YkooWPUtHHCzs9QidIJMHICvuA11ps/flEfD5m1C1Xmf5x6Jl3f8YaJbo4ZDlvz
mkTVk1ZLXe+Pq+KgH2FBARrg3AzUCXaziZY2QnoAAN23CAYpx9pOkHfBhwRuLPwjjOIId3n3kSDAsXjSAKEoCbvSC/NbX1JYgxcc
OgGf2r+gO4C5oPMA3Po7uk5QlwzIAHLea4OfFtoT8XOM+U+s5D7TDWxFUosF+OjDvOA3QJ0nL/GcYNxC6u5Qkh55SMkdoszFf67/
KdbJrjBCXmnOz/L/xeCYBVNWu7yCB9rcLIr4Hyf2Z+wnPzsa20Lw0ntpBm/D/Wvx8z459TkmzHj2c5SeEFa219Ao/rVIrOWr1s1p
jiDew4Cti3Z52nr8bW1sy97/HqyQ6gybyEyDAERiTv4MWaWzJR4uZRTkE5OIwyVUtAt5h1n9no8YGHCuQdWrAf5pKGUHJo5EHGmD
tMJ8c3jjT37vFaaUy96sZijScyBArQ4Esu3NIfQihC9C/wZQSwMEFAAAAAgAAAA0XRNXbo05BgAAlwwAAA8AAABzcmMvcGlwZWxp
bmUucHnVVltvE0cUfvevmG4Vabd1FhtEhdK6EoVW5SFtVZCqKoqWsXfWnmZvzIxzK0iBNgFCQlIIiEIESoGCaJPAQ1UgCUj9KZD1
5Sl/oWdmdh1sBdTXWpa9O3Pmm3P5zsUwjGTtdvvRXHPzeuPylZ3Nm/88KBbtA6ixer/96B4qvpq6emBn80JjeSp5vAByrfWz6NXM
FZQsrLdePGytzzSmHuiFzalk4ZdkZqO5cXVn8+LrqXO53PbTjcb6UuvFT9tPLwN68nwhWVtpwffBWXSSVxiNBd/H6qHj1X3fIeMx
YTQgobDjiZNwabL4RzL9JFmca//2c2tttbkhcSTm3anGnfvNc89a67ON66vpbYZh5DwWBcgBOFFnxHEQDeKICYTDMBJY0CjkOS0T
Y1HzaTkT+AZec7n0JawH8QTCHIVxtiQiVqmlR+1KFHq0mh09ot7SLRKO2iKacOA/2/8WB/EgYVXyeTiaR8dCKuCES6UyefT1Z8ed
o8cG8+jwkRPyIYUJIpf49ljEfNdRzxnYd3JpUK7kUSWDwb4T+n7X0dgHkwnrmKdfUxHBMA1pWNUPu1KVyPdJRThxDXPSK0tdiAv1
KC5Tn4qJ7IwMXs9WlyLluuft3iAiJ8B8hLhOGQvp0JxLPMQFiYtOQENnFPvUVXEywYMDPb6reNWB1N0W6v8UubQiBnIIPhD6LtoW
gcfN5TvA7GT24fbWcnJ1Pnm+9HrqbOPhSnL7EnA3Wf0dXoFXjb8uyQT4dTrZeiLFlDzQSbJJQjPCY8elnodKXerYcgP4RNQmYdw0
Dhs98TWtPDILdiGPivZBy9J4YRWQwthmOHSjwAYH4LovHFg3C1qEkyoHma5wSH/kkbriUAEAQVw5RDEuwOMOiSkHjzvSmVzjYM4J
OF3CwdH2+fPtWzPbT+eTC4/lmsyznc05nUuwcMrxSYhkol573Jhfa59f0A7Q/Cu9QT2zl7V5VKMukKAkFdJx1wtaj3KdAUlCwIAY
m5nSNcohqya0wtqWDtkybfpR0copDMkTP+LcAa/yepkTYenQy09UBgBcEXkk2QX39PAsO9E5wAjUh7A3g8xAJ5ZKdhtzR5CQR8xU
8K6YiElJb3l+hMWB/Va+A/iWTy+S0nFPpMxJpfQ/j1QuKDNK8seyqSCBmbpDuqIAhnZcAjEeGjg0rE2MYqGcIG+AZxrYh10cmGlp
wAwHREjGwrU+K3V53mcawosYgvIZIqBplZgHC2+4m7rjAM9kUQgFqUokYCTES6kBoJxOklLxI+u/B2hIGUCH1b1U3guXDO8CSDtV
SvyPArZrfSzsScIip8qwa1ofK2vsMq6MjGGmFqSEzAPT6kS3uGd01XZW3EtZXVc5la6CNzD1q1gQJyipdtR5TclRVswhuoQRIeuW
3gGXF/MQ9VJ2g8LMnCzPdeT2v1sOfYDMvUtc0bLDiAXYN+Gqgl3U8jav4ZhYWYnU2fmj0VtijYHdcgwVDRjglAkwhsCGyoh0EXtA
73St2B1zwyeYhTzbRJ90DkKogVhOpSYJz50xKmpOzIgLotIx6L2SMvxM2rRk44tpTHzooOYbnQmdRl9FIQHnyD/IBUJcQAhlRhZ6
2hYck6SGX2C9Pp4yQM4P3f3GlEVe1crSO8q+7h+SO29rqqrSZnEkSq09enhHUhug5d/vmfFuNmZn2xs3Wmv32tPzza211uJW89YN
OSyu3k02F1ovF1src8nL6fbKRnMJRsX7+mDzIkyTf0Lrkb1oZr4xdxF6cGv9Gmw1bi83lp7BPKedMC5DrXgO45kJYx31YaizJG8j
f5SYlixmoDcfKg6nGh6luBpGXNAKHCeVujQbBXUOUx0ZhZxhZIxBIUWiRmStASKimEUigmZr68InhxdwF4GySbK5JXuH5ILfSQis
TqW6dF+m5j5kgCe5AQ8m0KyKKxMdhjgG+rCDAhkwZmZAdl1ULEh+5skV0+j7vi/oc0/0fdk32He8zzPSnICr7GAErjFTk0snWB30
IePQRp1opPQF9jmxMlrZHiNkkphSQ9DLBdv9KJYt39HTq/0Dj0IjJUwn4RRpgPCQNcjooYTKA1jpyScYrGX6GZ1Rv7X+t448eveA
j/r7JcthWj7N60GEhvr7dUCGjTO5fwFQSwMEFAAAAAgAAAA0XchESIBOAwAA5gcAABAAAABzcmMvcmVzb3VyY2VzLnB5jVRNb9s4
EL37VxC+kNwIQtG9OdBhkbTdAknqjVPkEBQELY0d1hQpkFR2tUX/e4fUh2M7xq4AAeJw+J7mvRnO5/NbkL51UJHG2RK8J6VtTQDn
iTQVgX8arUoVdEc8NNLJEDNlp62siCxTrjJbwowljW+D0jyfz+czVTfWBVKGrgGfEYuv7/wYNm3ddER6YpoxFKwrn2ezCjYkgPHW
iXUXwDO7/s4XM4KP2hDllfFBmhJiPOsP5Q8pny+Ig9A6Q3ArRwbQjP8Wv0FDDSYIr/4Fxs9hVaoMewzf1uzgP1442VhHXojqCV6k
bjHMz+IxrXzIQtto4P8ft4cbkt/1emAYyrDXA6UEMMWdNTBIg4ovu/BsDZ70qsJih0MEfFA1mpYRY8Nk8f1qdUn8s4y294mj7bjG
CpKFETgReQiMxxLjCuskkZmA9pAikwBVMisWEsOLfRUjUi6rig1p/JIgcufzLYRojN2wqfxTNQdzzEURBTwQZJdFaH5xEHzpg0na
XTaZpgLUk2egT3lemYYIgZ/hfA1/6FwCfZZehuASIhUi/rwQtMc6xJGu7/Ae77X3pvd+cEzUUFvXscFvdLnVofhBG1XRhU0i4ifj
GXWYnMDpItqU0REBfwywF0A0IHfiOC3Bjg/9tPwqWg+VwAJFcFIZnHG6+CjR8yztJhCptS3jjXDICAbcthPfbavH4M/RV/xXI2so
CmoCXUysG2fr4bIgw4XwtzJpPeWUWmLrLm+vWJ+Yr4JrSxRrnILxERsFuvKieGK0XNNsRMqvH7/cX/OM0aXcwkeJEl7Fpj/J+Hbx
hG01sJTp3hBhaKboNgJg+Y/W7VCWFYQVJtCMngT+am2QMTXyVUtr9VePX9PO21HMR8ne3nxrIwY2SsO0Hgj3Mf5t0qcpooD8ssnL
dTFUOIxfw6esHTgDetx/VOb65obRPvr7e5phbwh0IwhwzrriwbXAL/vt/BOEq9Y5vIOWfefl2K0RqJhU/vOPu+ubDxObbNQxVeMx
+DbP62ORbGC5TQPy2WxsLt02oRVPR4yjpcsvn+8ePtwzlIIfeb9XCpv1HAM7VyoO4ECx7hxESbMo9FF/9tObt02Fs8OmSSya/LCD
sv8YXTxw2ocHl0jPNPsFUEsDBBQAAAAIAAAANF337JKXggYAAAgRAAANAAAAc3JjL3J1bl9pby5weaVX23LbNhB911egnOkMqTJ0
7TRpqhk9pI3TJk2TNE7TNq6HA5OghJgEWAC0pGj0793FhRIl2XmoHmwSWOwFe/bsMoqiF03TGXpdM6I6QUquWGGk4kynRBvFC0Ne
Xrx5nZJWyVsmqCgYoaIkrOValnBIwknaldxkURSNKiUbkudVZzrF8pzwppXKwAkhDTVcCj0a+bU51fOaX4fXT1qK8NzW1FRSNeFd
r7TTXFJDi5pqzXSvWpfgZEq4zvvdXpgZ3rAgGd5Tgn8/S8GcXEsNOhLE3sJr76TomnYFNohoR6NRySpS1IyK+JbWHUsmIwI/Xg2M
D/bwpxhchvAHnbteJtme50IbvFy3kxKUOtSxhpTEN8kkeJEQuCZyk5JbwgWxRzNuWKPjZHO37th0bQ3/a65NcmjkcqB8q/nqbo2i
zURJlaKru+J2vhmJNuP7AgdVMyYYIO9+VRjmvYqqWlKTWLAC+FAv1xUXcO6uDL1GSNypD3FxeAYT4tSNdlbtigdMCRAagsILIeIz
t7sLqpQwobF6qC44nz6ntQbrtK7lIof6Cwsa4JnfsJWevldo3RvjM6bNMWu+3DI9p2ePHse7XmVMFFDLcdSZ6sGTKEmyOVt6Tb1i
yMgtK3PNWBnjn5SM0frQCBcm9gcv8RkFEy95lVxOnlyl5PRxQr4m8dl4/PCUPCCnwYKWnSpY3lDBK1SgpAwVUPEaCn5qYwbzrQVm
S6E+AZtxpFURpSTSheKt0fhYSFHx2YnuGhklfcp2flaBPY1myInVlmRqVsvrOBofPwSwQBDl6E7skNVmuqsqvnSOZO0KrWfLprb/
0X5RzaJkAI51mykGDAf3mRvp4syozlup+TKG4t5LFYrTMr9eGQZ1PUjONg57RRu4SstB5F0nLoDGmbs/vN48R+znOeSkrlKCVlOk
/JyXqWXxlLhbS0nDkPj1DtghcqwhJ07AJhZD7F6TTFAg2a+mO9tUrOLCHgHXInpdgAezOf90UzdCtv8qbbrbxXL1+emPPz07f/7z
Ly9e/vrqt9dv3v7+7uL9Hx/+/Ovvj9+enj387tHj75/8kD+IbJgF6vImJ4P0KMo1Ix8Qy+dKSRVH3pOm04ZcQ38iGvgcG1Xdzilw
OtLLyXzVzpk46QRgWxdwWQQD2Uk93lRm8TH1AWOqhtvYPBCZvegJQes6ggfnxaF81txAn40BckwYV79Q9EtgxlzeuPred8LnyZuB
SKaD3A2lXR5zhBHIeay4xT29eTtfaV7QOkctWGLrzZ4E3Fd5fGuhkEsjGAyMLCSoYFrWwBEZEhvgfx2h0mji0eWLEt49zo6V2FYb
eg+y+wGBHg9P2PRPm52oLIk4rhjSSZ+hrbDv8Z95i9XTLy84pNQvZh95+xzLfZtsSLDXrQVt9VyaDISx3pcR1lDTwkVoGHWmvY4X
b3OA+aun78+fJThMUFXMofqHKEaMB16ATM8p4t3HE5r65ODO4GoMoAgCjncxGBQlA+44OA11vUc2Xt+QZaC2YfvQOP5c8QHf4FDl
y+/Cek0KwM6MldABFRez3Qky3NwRnvV349CF3XV7J8G3u2DotW/xV0Dw0DDyzhSAljD/ZUIu4jACZrCXAKlLnDcpBHscllTNbhGN
K53hIyS7XZk5mHFrt8AgkHFYZktWuHnab20X7gC8n3VBPDxm4QG86cFmCR51OkQcV+Zlfe34/PkTCZRJ3w3cpblWgKyXkv2ZyECc
zARq88hH0T2JzNHY/ZzmRpS9g9aH3LClif/fKMSBwYWZnll5mGQAbNMwy2xDhg8bqUofs0sIMNNid6STC4jXObD2PSRQUGDbLxPU
0SqxTSH3fNizOExGYzC6w19QkO5jbDoFLLlvLN2TWDQswUDeW5IHr9kMkG1Jd3EZ3mDqirD7h2X7fLUZFt9Mya7FviIXMIGbOMIv
GucyHIeW1rKCV5yVe0Ur6zKgZK+dWDVhaXgI4sRzXNshAQdvO07hGpCNdeWQbg76fBWd+89QSAh8WUAJElooCQMQOm8bj56QNajd
AHrXVu9mz/9jnl+G1yvivRkOHHiJ/Qk7V1k0oHRYPkypH4cGbXVyxBW/dWlPXfXM7kuwitZ2Y2Npro6STLZMxLb5HKL/Ps2eOV3Z
YSWQb0j0j/jSqaru9Dw+KCymfGmNx5anl0c+X2vaXJd0p/hCLbjS9OvrXsO2PnpjRS21I64d9dg6nZcHF5xZJjlonW43c9qS0X9Q
SwMEFAAAAAgAAAA0XQAAAAACAAAAAAAAABgAAABzcmMvdHJhaW5pbmcvX19pbml0X18ucHkDAFBLAwQUAAAACAAAADRdXUpYYeQJ
AABtGwAAFAAAAHNyYy90cmFpbmluZy9kYXRhLnB5nVlbb9zGFX4XoP8woF+4NUVLTpOHRVgUSIuiaNGHRm+CQFDL2TURLsmQs7aV
1IDcyJaMSLZrWHHje9MYdW1YNuDG9UWufkxErvTkv9Bz5kIOyZXqhoZ3uTNnzpzLdy4zMgzj10mQxT4lxeq98b0H45urxdazYnN7
f/tZ/nZr7+XlfH1tfGnt3c763u52/v3mu52bey8384ub+/9+SFKaUUaKr3eKyw9+XDm/93Z3fP3h+Pa9fPsuiehZ5sZL2budSz+u
/Hl6anpqhhysrR3culjceLG3e2e89S2hYm838MkJkjGaiDdYBZ9ejwVxBC+KE7wymg6DyGMUyVg6inr4zvnPkPzKo/z2w/zqxt7L
FcWa5BcvFHdXD1buF7cvFVvr40c38it/f7dza3xru7i/JiQunl4p7vxNaCykB/nyJ38FY5Sbyz1A9/0Xzw+2dqsNrm3kz/5z8NVD
oVP+6gVwJKe9EFQZetlnBLYB1rBlfmG92LhULVy/lq9fBHvkV9ff7WyASbn0q2IE5EbLc3H53oZhTE/103hIXLc/YqOUui4Jhkmc
MuJFUcw8NFeGhuZUvse8XuhlGc0UWTlkES/zgx6TpGw5CaKBovoVTFjk90EGn5/Sz0c06lGLzI+SkCJzSRWNhskysCFRUm5p20NQ
LLSXRv0+TRW/T+lgSCOGVNNTvyxlmJ7iX2Q+9aIsQNm701MEngoUXRJEjPwJkJGKKQkRPi5GwDNdEMGOfC9NvWUxKJDTJf0w9iSd
cmObuIJUlyzFcUj4cwyBk2+/Klb+MX6zXjz5DgJgSNMB9U/04jAMMtjgBPOCcAArAeKSl0Kkzgp4AeIPbvyrWH9UfPMEGLFgSOMR
AzBdP7hzt7XRpcNM9Ul8mqbegP6RomGluSKXlRbMNMtErjTk5EF3lHlLIRUmlmLurz3Pn/0lv/oYAmjv5SNSMSYYCnJpixM92wtH
PvVLXsfI+J+vS5zvf/e4uHzt4Nvv1cIzQeTHZ+pi6V4oJZrsCRRFkwzSVWWI0vwa68TzQbjarsQhs2qaR6puQzeIJhDjP5/2CXqf
9pi+wKTRaQty4QDc2kWwWhyoYjVMRAOOOljgx0P7NzQCJ7I4tYQEk56hd1aZ161YgSBzH84esayKHFjlAUKU+EesCaKAuZk3hOhO
nT/EEYS6YhN5Q5olXk8oBXwMA9XsxakvKA/n2gAfxDAuABb41SEzv+D5ZaGK/UWJZshykCPzW6/z7ZuiWoyffDPeelBcfwHvmt8z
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
IgA0CQAAaQMBAAAA
```
<!-- END_REFERENCE_ZIP_BASE64 -->

文档结束。本文件仅交接源码和设计；目标机应按正文先验证再开发，不把参考资产视为 E3/E4 的完成证明。
