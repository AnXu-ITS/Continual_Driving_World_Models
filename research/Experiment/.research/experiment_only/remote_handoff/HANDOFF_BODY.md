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
