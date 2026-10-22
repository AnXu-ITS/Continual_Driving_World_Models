# E3｜Argoverse 2 真实驾驶预测组件的持续适应与知识保持

**英文工作名：** Continual Adaptation and Retention of a Driving Prediction Component on Argoverse 2  
**版本：** E3-AV2-DESIGN-v1.0  
**编制日期／公开资料核验：** 2026-09-20  
**性质：** 详细实施设计；不是已完成实验、不是已冻结正式配置，也不构成预注册。  
**项目：** 面向 T-IV 的自动驾驶世界模型持续学习 narrative survey。  
**设备依据：** 用户可使用 RTX 4090、24 GB 显存；实验室主机 RAM、磁盘、操作系统和可用时段待本地核验。  
**写作权限：** 关闭。允许实施、实验、技术分析和交付；不得自动写入或改写论文。

---

## 0. 先读：本文件决定了什么

E3 固定使用 **Argoverse 2 Motion Forecasting**，不再等待 INTERACTION，不下载 AV2 的相机／激光雷达大型数据包。本实验以一个共享骨干，比较少量持续更新和回放机制，研究真实驾驶记录中的新域学习、历史预测保持和复现后的恢复。它不是不同大型 WM 架构的排行榜。

本文件的新决定相对于上一版扩展方案是：

| 项目 | 本版决定 | 原因 |
|---|---|---|
| 数据 | AV2 Motion Forecasting | 用户明确选择；替代 E3 先前的 INTERACTION 分支 |
| 输入／未来 | 50 个历史采样点、60 个未来点，10 Hz；以数据清单核验 | 采用 AV2 风格的固定预测窗口，而非沿用其他数据的 1 s→3 s |
| 主对象 | 场景中 focal vehicle 的预测，辅以邻车联合预测 | 建立明确、易复算的主终点，同时保留交互建模接口 |
| 主骨干 | 一个小型地图条件对象交互预测组件 | 避免把算法、模型架构与数据来源同时改变 |
| 方法 | Frozen、Sequential、FIFO、Reservoir | 与 E1/E2 的机制解释连续；本轮不加第五种方法 |
| 域 | 四个按数据可用性规则选定的城市 | 不依赖未来轨迹或正式结果识别“有利场景” |
| 学习序列 | 两个预定顺序，各经历四城及首城新记录回访 | 区分新域适应、历史保持和再学习 |
| 实验输出 | 开环预测、保持、恢复和成本 | 不生成虚假的闭环驾驶成功率或反事实真值 |

**E1/E2 只读保留。** 已完成的 `charter_v1` 不变；其中 E3 的 `DEFERRED_LICENSE_UNVERIFIED` 是旧分支历史状态。本版创建新的 `E3_AV2_v1`，不将旧 INTERACTION 实验回写为“已经完成”。已有结果支持的事实以项目交接文件为准。[I1–I3]

文中“默认值”是本次提出的开发起点。允许 Codex 在正式数据未解封前，依据显存、样本覆盖和开发学习曲线作一次有记录的收束；不能在正式结果出现后改变默认值来获取预期方向。

## 1. 在整篇 survey 中承担的证据任务

### 1.1 唯一主要问题

> 在真实驾驶场景的顺序分布变化中，持续更新怎样影响已学城市的预测能力；同一有限记忆预算下，近期回放与长期覆盖分别保留了什么？

E1/E2 已提供受控模拟器中的交互与决策证据；E3 增加真实记录中的预测组件证据。两者不构成“真实轨迹证明了模拟器反事实正确”的验证链。

### 1.2 研究问题

- **E3-RQ1：** 新城市学习后，旧城市的预测表现相对首次学完时如何变化？
- **E3-RQ2：** 相同回放载荷下，Reservoir 对比 FIFO 的旧域表现和新域适应有何差别？
- **E3-RQ3：** 返回旧城市的新训练记录后，模型恢复曲线如何；恢复快与原先保留好是否相同？

### 1.3 可证伪而非预设的判断

本实验允许出现：Reservoir 改善旧域但降低当前域收益；两种回放接近；某一顺序方向相反；Sequential 已足够；模型性能随后续训练改善而非遗忘。

**没有观察到遗忘，不是实验失败。** “旧域保持”必须与首次掌握质量和新域学习一起报告，不能让不学习的 Frozen 因退化小而自动成为最佳持续学习方法。

### 1.4 名称与外推边界

主系统称 **map-conditioned multi-agent prediction component** 或“世界模型的场景预测组件”。模型没有接受可干预的未来自车动作，也不验证替代动作的交通后果，故不称“完整动作条件驾驶世界模型”。

城市顺序是研究者构造的复合域变化；不是车辆实际按此顺序运营的时间线，也不是仅改变驾驶风格的单因素实验。不同城市的地图、道路、目标类型和采样构成可能同时不同。[R1–R3]

## 2. 数据来源、当前公开状态与许可

### 2.1 本轮核验的官方事实

AV2 Motion Forecasting 提供约 25 万个 11 s 场景，含多参与者轨迹和局部地图；官方说明场景以 10 Hz 采样，并来自六个城市。官方 API 提供 `scenario_id`、`focal_track_id`、`city_name`、轨迹状态和有效观测标志。[R1–R3]

**重要更新：** 截至本次核验，官网已说明测试标注向社区开放，并列出 Single-Agent Test Annotations 与 Multi-World Test Annotations。不能继续写“AV2 test 一定没有未来标签”。但本实验默认不使用官方 test；公开可得不等于本协议允许训练或调参。[R1]

官网列出的 Motion Forecasting 压缩包合计约 58 GB。这不是解压、预处理、重复试验及检查点的总磁盘需求；先做实际盘点。[R1]

数据／文档采用 CC BY-NC-SA 4.0；API 代码采用 MIT。下载与使用需遵循官网条款，不能把代码许可等同于数据许可。不要替用户进行需额外同意的许可接受、镜像上传或商用用途判断。[R1,R6]

### 2.2 下载范围和入口

只需要 `motion-forecasting/train` 与 `motion-forecasting/val` 及对应局部地图。优先官网直接下载；工具方式见官方 Getting Started。[R4]

以下是官方路径形式的下载示意，不是本次已经执行的命令。先列目录确认路径、版本和预计大小，再下载：

```bash
# 已安装 s5cmd，且用户已确认按数据条款使用之后执行。
s5cmd --no-sign-request ls 's3://argoverse/datasets/av2/motion-forecasting/'
s5cmd --no-sign-request cp 's3://argoverse/datasets/av2/motion-forecasting/train/*' '/YOUR_DATA_ROOT/av2_motion/train/'
s5cmd --no-sign-request cp 's3://argoverse/datasets/av2/motion-forecasting/val/*' '/YOUR_DATA_ROOT/av2_motion/val/'
```

Windows 使用本机适用的路径和 shell 引号。安装版本不照搬旧教程：在独立环境中确认 `av2`、PyTorch、NumPy、Parquet 读写的兼容性，锁定实际版本。不要升级或覆盖 E1/E2 的已冻结运行环境。

### 2.3 数据清单先于训练

生成 `inventory.json` 和 `scenario_inventory.parquet`，至少包括：

```text
source_release, official_split, scenario_id, city_name,
focal_track_id, focal_object_type, n_timestamps, dt_statistics,
observed_timestep_range, available_future_range,
n_tracks, n_valid_history_tracks, map_present,
map_id, slice_id, source_log_id_if_available,
raw_path, raw_sha256, map_sha256, provenance_group_id,
eligibility_status, exclusion_reason
```

`map_id` 和 `slice_id` 在官方 schema 中是可选的内部记录字段，不保证每个实际数据包都有可用值，更不能凭空制造 recording ID。[R3] 文件缺失、坏轨迹、重复和可疑时间重叠应作为数据质量清单，不能悄悄跳过。

## 3. 数据权限、切分与泄漏防护

### 3.1 官方 split 与研究角色是两个字段

| 原始来源 | 本项目角色 | 允许用途 |
|---|---|---|
| 官方 train 的预先保留组 | `development_train`、`development_eval` | 调试、学习率和预算开发选择 |
| 官方 train 的另一小组 | `preformal_dev` | 冻结前端到端验收，不参与最后估计 |
| 官方 train 的剩余合格组 | `formal_training` | 按顺序提供新城市经验与旧城回访经验 |
| 官方 val 的封存组 | `formal_evaluation` | 协议冻结后，每个检查点在固定面板评价 |
| 官方 test 与其公开标注 | `unused` | 本版不下载、不访问、不参与任何指标 |

官方 val 被用作本研究的最终评价集时，应明确称“本项目 held-out evaluation on the official validation split”，而不是称官方 test 榜单成绩。

若项目已经用某些 val 场景调过模型，它们不能再充当未接触的正式面板。冻结前登记暴露历史、剔除已用于开发的组并另设可用面板；若没有足够未暴露数据，再单独改版采用公开 test 标注，不在正式测试后临时切换。

### 3.2 按关联组切分，不只按窗口

最小单位为 `scenario_id`，同一场景的所有目标、邻车、窗口和增广始终在同一角色。

如存在可靠的来源 slice/log ID，先按该组聚类。核验其非空覆盖、取值语义和重复分布；不要把 `None`、常数占位符或所有同地图场景误当成一个 recording。存在同一原始时段或明确轨迹重叠时，关联场景必须同组。

没有可靠来源 ID 时：保留官方 split；在 train 内使用固定 hash 的 scenario 组切分；补做时间戳、轨迹片段指纹与地图空间位置的重复审计。相同地图不自动等于同一轨迹，但相同场景重复不能被忽略。披露未能完全核实跨场景原始 recording 独立性，不虚称 recording-disjoint。

跨 split 发现可确认的重复关联组时，正式冻结前统一保留评价侧，将对应训练／开发成员移出，记录前后数量。不要根据任何方法的预测好坏决定移除。

### 3.3 历史窗口和未来权限

默认每个场景仅有一个主预测起点：第 50 个历史点，索引 `t=49`；未来为 `50..109`，60 个点。名义上是“5 s 历史、6 s 未来”；50 个 10 Hz 采样点的首末时间差为 4.9 s，不混淆采样数与时间间隔。

启动时检查实际时间戳和 `observed` 标志与该窗口一致；不依据文件顺序猜测。有异常格式时进入数据核验而非静默补帧。本文的 50/60 划分是实验选择，运行清单必须验证其与采用数据版本相容。

**以下信息不进入预测输入：** 未来坐标、未来速度、未来 actor 存活／有效 mask、未来自车轨迹、城市代码、scenario/track UUID、split 名称、阶段号、当前累计训练进度。

数据中的历史轨迹是离线标注，不是在线感知实测误差序列；本实验不声称已模拟真实感知噪声。

## 4. 域与场景采样：可执行的默认规则

### 4.1 四城选择

预设候选城市顺序：`PIT, MIA, ATX, DTW, PAO, WDC`。这是选择顺序，不是性能排名；Detroit 的官方代码为 **DTW**，不是 DET。[R5]

只依据 metadata、数据质量和可分组数量，从前往后取四个满足以下最低条件的城市：至少能提供两组各 1,000 个训练场景、独立开发／preformal 场景和至少 300 个正式评价场景。不得用模型效果选城市。

默认四城为前四个；若实际覆盖不足，可依同一规则顺延替换，并在任何正式训练／评分之前冻结 `city_selection.json`。不足四城时停在数据范围裁定，不静默将四城结论改为两城。

### 4.2 每城数据量

开发目标：每城 1,000 个 development_train、250 个 development_eval；另留至少 64 个 preformal_dev。正式每城建立两个不重叠训练池：`core` 与 `return`。

默认 `N_core=N_return=4,000`。若最小可用城市不足，统一下调为所有城市都支持的相同数量，最低 1,000；数量只由数据覆盖和开发资源决定。正式评价默认每城 1,000 场景，最低 300，统一数量，不补复制场景凑数。

按 provenance group 分配后，如不能精确凑齐场景数，保存全部选中组并用实际场景数计分，不拆组。所有方法与 seed 使用相同正式训练池和评价面板；seed 改变初始化、训练抽样和回放随机性，不改变城市组成。

### 4.3 目标资格与上下文

主评价为 `focal_track_id` 指定的 **VEHICLE**。这是一项预先声明的 vehicle-focal 子集实验，不与全类别官方榜单直接比较。资格条件：focal 在起点可见、历史至少 10 个有效点且最后一点有效、未来 60 点可评分。缺失标签的数量单独记录；该资格过滤仅用于固定数据定义，不依方法输出。

若某城市 vehicle-focal 数量不足，先按 4.1 的规则更换／缩小统一规模，不能临时混入别的目标类型却继续沿用同一标签。

上下文最多 24 个 actor 槽，含 focal。其他槽按起点已观测距离排序，距离上限默认 100 m；只依据历史选择，可包含其他对象类型。不足时 padding。距离并列用固定规则，UUID 不作为神经输入。

主输入中保留其他可见交通参与者有助于表达交互，但本实验不从其存在直接推断模型已经掌握因果交通反应。

### 4.4 训练目标与辅助目标

focal 是必选预测对象；可对选择到且起点可见的 vehicle 邻车增加联合预测监督。目标集合由起点信息决定，未来有效 mask 只裁定监督可用性，不作为 encoder 或未来 decoder 的输入。

主损失：focal 轨迹损失＋`0.5 ×` 场景内其他 vehicle 的平均损失。没有合格辅助目标时该项为零，不因 actor 数少而改变 focal 权重。辅助目标不会增加独立样本数。

主 ADE/FDE 仍只对固定 focal 计算；辅助场景误差另表。`SCORED_TRACK` 和 `FOCAL_TRACK` 的官方语义来自 schema，不能把所有 track 当作同等官方评分对象。[R2,R3]

## 5. 输入表示与一个固定的预测骨干

### 5.1 坐标和物理单位

以 focal 起点位置为原点、起点航向为 x 轴建立固定局部坐标，历史、未来监督和地图使用同一变换。速度作旋转而不平移。归一化使用预定物理尺度或仅共同 M0 训练数据，不能用所有未来城市估计均值／方差。

输入 actor 状态默认为 `[x,y,vx,vy,sin(heading),cos(heading)]`，外加历史可见 mask 和 object_type。缺失值填零但始终提供 mask，零坐标不等于对象缺失。航向缺失的替代规则仅依起点之前的位移；规则在预处理时冻结。

### 5.2 地图表示

局部地图来自官方随场景地图。默认固定选择 64 条近邻 lane/crosswalk 折线，每条重采样 20 点；几何选择以预测起点为中心，不能使用真实未来轨迹裁剪地图。

点特征为局部 `(x,y)` 与单位切向 `(tx,ty)`；折线属性另存离散类型、车道类型和路口标志。缺少地图先标为数据问题，不自动给某个方法无地图版本。仅静态地图被允许全局读取；不提供未来交通灯状态。

### 5.3 默认网络

| 模块 | 初始配置 | 说明 |
|---|---|---|
| Actor 编码 | 共享 MLP＋两层 GRU，hidden=128 | 只读取有效历史；padding 不更新隐藏状态 |
| 地图编码 | 点 MLP＋mask pooling，width=128 | 对每条折线编码 |
| 交互层 | 2 层 actor–actor / actor–map attention，4 heads | 所有方法完全相同 |
| 解码器 | actor 级 GRU，hidden=128，逐步产生速度增量并积分位置 | 不读取真实未来邻车位置 |
| 输出 | 单一确定性 60 步轨迹 | 不用 best-of-K 或伪 minADE |

主模型预测时，邻车后续状态由模型自身更新；不能在 focal rollout 中逐步灌入真实未来邻车。地图保持静态。模型可在约 1–5M 参数内实现，实际参数数由代码报告；不为用满 24 GB 而硬补参数。

若部署解码的速度积分采用 `v[t+1]` 或 `v[t]`，训练和评价必须使用相同约定。位置、速度一致性与误差分项要分别测试。

### 5.4 损失与训练方式

默认训练全 60 步自由滚动，历史真实、未来不 teacher-force；对归一化位置采用 Smooth L1，另加小权重速度一致性损失。位置／速度的尺度和权重仅在 development 中确定、全方法相同。

辅助速度监督仅使用有效标签；不把地图距离罚项当作真实驾驶安全指标。主指标始终用米制坐标复算，不使用训练归一化损失替代。

如 60 步梯度展开在开发硬件上确实无法运行，可在正式前冻结共同的 5 Hz 解码并插值回 10 Hz，或共同调整梯度累积；必须另记时间离散和输出插值规则。不能只缩短某方法时域。默认优先降低 microbatch，不改变科学窗口。

### 5.5 最低模型核验

用恒速模型作为无训练参考，检查坐标、时间、ADE/FDE、mask 和 inverse transform；用小开发样本验证可学习性、正常梯度和有效外推。

门槛不是“必须击败所有 baseline”，而是预测组件确实在学习且不受明显实现错误支配。地图／交互打乱仅作为开发依赖诊断，不加入新的正式方法矩阵。

## 6. 学习序列、共同起点与方法矩阵

将所选四城按选择结果记为 `D1..D4`。

```text
O1: D1_core → D2_core → D3_core → D4_core → D1_return
O2: D4_core → D3_core → D2_core → D1_core → D4_return
```

两个顺序是固定的敏感性检查，不是四城所有顺序的完全平衡设计。每城的 core/return 池在两顺序间复用；分析保留这种依赖。

每个 `(seed, order)` 在首城预训练一次 M0，保存模型、优化器、随机状态与规范化，然后给四方法分叉。回放方法使用相同首城场景顺序初始化各自缓存；只复制权重而不初始化历史缓存不合格。

| 方法 | 后续更新数据 | 历史状态 |
|---|---|---|
| Frozen | 不更新 | 仅保存共同 M0，作为静态参考 |
| Sequential | 当前已到达城市池 | 不携带旧训练数据 |
| FIFO | 当前池＋固定容量近期场景缓存 | 最旧完整场景先淘汰 |
| Reservoir | 当前池＋同容量场景蓄水池 | 对已到达场景均匀抽样保留 |

**采样单位为完整场景，不是 agent 或随意长短窗口。** 相同场景在不同训练更新中重复抽取，不因此成为新到达数据；Reservoir 的计数只在首次正式接收该场景时增加。

默认阶段式协议：先接收当前城市完整训练池，再进行固定 U 次更新。真实城市标签不进入网络，但调度器知道阶段边界；不得称为 task-free 单遍在线学习。

### 6.1 更新预算

默认共同 M0 预训练 `U0=1,000` updates，后续每阶段 `U=1,000`；总 batch=32 场景。Sequential 用 32 current；回放方法用 16 current＋16 buffer。buffer 可含当前城市，因此 1:1 指 current-to-buffer，不是 old-to-new。

优化器默认 AdamW，lr=3e-4、weight_decay=1e-4、clip_grad_norm=10；固定学习率，不在每个城市重新开一条隐含额外优势的调度。允许开发选择 1,000 或 2,000 updates，以全方法共有的可学习性／成本为准，正式前唯一冻结。

正常 GPU 显存不足使用 microbatch＋梯度累积保留 effective_batch=32。累计损失按实际有效场景权重处理，不能简单平均不同长度的 microbatch 平均值。

### 6.2 检查点

`M0`：首城学完；`M1/M2/M3`：第二／第三／第四城学完；`M4`：首城新记录回访学完。

**主要保持评价在 M3，尚未重学首城时。** 每个检查点评全部四城：尚未学习的域标为前向泛化，不叫遗忘。

返回阶段还保存更新数 `0, 250, 500, 750, 1000` 的完整快照；0 就是 M3。U 若改为 2,000，按相同比例冻结相应五点。不要选择最优恢复点代替阶段末模型。

## 7. 100 MB 回放预算及数据访问审计

默认 `B=100,000,000` bytes（十进制 100 MB），作为新的 E3 预算，不与 E1/E2 的 1 MB 作公平性能比较。最终预算在开发数据实际载荷盘点后确认必须形成有意义的容量约束，而非从未淘汰的空比较。

### 7.1 固定槽位载荷

每个槽保存经过确定性预处理的完整预测样本，不保存可无限回查历史原文件的“免费路径”。默认张量：

```text
actor_states: [24,110,6] float32
actor_valid: [24,110] bool
actor_type: [24] uint8
aux_target: [24] bool
map_points: [64,20,4] float32
map_point_valid: [64,20] bool
map_attrs: [64,3] uint8
map_polyline_valid: [64] bool
```

上述张量合计 88,064 bytes/slot，100 MB 可装 1,135 槽；这个计算只针对列出的数组，代码增加任何字段后需重新计算。UUID、固定头部和 Python 容器开销在账本另列。slot 数不以 Python 对象估计替代真实 `nbytes`。

固定 padding 会占内存，照常计费。若后续改为可变长压缩，必须重新设计采样语义；不能保持“场景均匀蓄水池”的称呼却按长短选择性淘汰。

### 7.2 历史读取权限

正式训练 API 仅暴露当前城市池和回放数组。已过期城市的原始存档可以保留供复现，但训练进程不得再通过 scenario_id 从磁盘恢复被淘汰内容。

地图也在每个 replay slot 内计费，避免无限公共地图库成为未计费历史存储。原数据归档、当前池、batch、模型、优化器和评估缓存都单列，故论文只能称 bounded replay payload，不能称整个系统总内存有界。

### 7.3 核验真实干预

保存每阶段训练前／后的缓存 hash、旧城数量、evictions/replacements、实际 minibatch 来源和有效监督目标数。

预算在后续阶段必须真实起作用；内容差异还必须发生在训练抽样前。两个方法偶尔保存相同样本是合法随机结果，不能为了强制分化重选 seed。

## 8. 指标、主要对比与保持解释

### 8.1 样本级主误差

对 focal vehicle：

\[
ADE_e=\frac1{60}\sum_{h=1}^{60}\|\hat p_{e,h}-p_{e,h}\|_2,
\qquad FDE_e=\|\hat p_{e,60}-p_{e,60}\|_2.
\]

主终点为 ADE，FDE 为预定次终点；二者单位米。主面板资格要求末端标签存在，因此不能拿“最后一个可见时刻”代替 6 s FDE。

额外报告 1/3/6 s 位移误差、辅助对象误差和预测覆盖；single-mode 输出不使用 `minADE@6`。默认不设置缺乏依据的 miss rate 或碰撞阈值，以免用自定阈值包装安全能力。

### 8.2 主要效果量

记 `E[s,o,m,k,d]` 为某 seed、顺序、方法、检查点、城市的 focal ADE；城内场景等权。M3 的旧域集合为该顺序前 3 城，最后刚学的第 4 城不放入主要旧域集合：

\[
\Delta E_{s,o}=\frac13\sum_{d\in Old(o)}
 [E_{s,o,FIFO,3,d}-E_{s,o,Reservoir,3,d}].
\]

先在 seed 内对 O1/O2 等权，再跨 5 个 seed 等权。正值有利于 Reservoir。ADE 是主终点，FDE 按同公式作辅助分析，不根据谁显著改换主终点。

### 8.3 相对首次掌握的遗忘量不可省略

令 `τ_o(d)` 为该城首次学完的检查点：

\[
F_{s,o,m,d}=E_{s,o,m,3,d}-E_{s,o,m,\tau_o(d),d}.
\]

对 first city，两个回放方法的起点 M0 完全相同；对后续城市，首次学完的能力可能已经不同。因此 **M3 绝对误差更低，不必然表示相对自身历史的退化更小**。同时报告 `F_FIFO−F_Reservoir` 和两方法的首次掌握／最终绝对值。

不把“未曾学会”描述为“后来忘了”；也不以历史最低误差挑一个有利 baseline。

### 8.4 新域适应和恢复

第一次接触某域时，报告学习前后差 `E(k−1,d)−E(k,d)`，与 Frozen 同期表现对照。返回旧城时，画固定旧城面板上的误差—更新数曲线，并给梯形 AULC；横轴不是车辆运行时间。

不预设“恢复到 M0±0.25 m”这类阈值。没有开发期的任务尺度依据，就不报告单一恢复时间和等效结论。

## 9. 统计与样本独立性

默认正式训练种子 `71001–71005`，开发 `71101–71102`，preformal `71201`；这些编号仅为命名，数据独立性由 manifest 保证。正式前可依据资源和开发方差一次性冻结规模，不能根据正式区间加样本。

本实验的 AV2 训练池与测试面板跨种子共享，seed 主要改变初始化、抽样和回放；不要沿用 E1/E2 的“每个 seed 还生成独立驾驶面板”的解释。

### 9.1 主报告

给出每 seed、每 order 的配对差、总体均值与 95% percentile 区间。5 个种子不能因为重采样 10,000 次就变成大量独立证据。

采用 **10,000 次配对 crossed bootstrap**，分析 RNG 默认 `91301`：

1. 有放回抽训练 seed。
2. 每个城市对固定评价 provenance group 有放回抽样；保留整个组。
3. 同一城市的组抽样索引复用于全部 seed、order、方法与检查点。
4. 组内场景都保留；按抽中组的场景总和／数量计算城内场景等权估计。
5. 按固定 old-city→order→seed 权重重建效果量。

该区间针对训练随机性与所定义场景组的有限抽样变异；不能推广成“所有城市”的随机抽样推断。两个顺序是固定条件，不再把它们独立重采为大量任务。

另提供 seed-only 区间作为固定评价面板条件下的辅助结果，但主区间类型在正式前冻结，不选较窄者。

### 9.2 解释约束

不做等效性、因果中介、真实驾驶安全或城市风格因果归因。多项城市／顺序／分项属于解释性结果，不能逐项挑选区间不跨零者宣布普遍胜出。

模型若输出 NaN/Inf，应视为训练／数值结果：保留原记录并报告 invalid。不得将该样本从 ADE 分母中删除或凭空插值。由明确技术故障导致的无效运行按冻结重试规则处理，不能只重跑较差 seed。

## 10. 新旧实验、开发选择与结果暴露

E1/E2 已经被查看，因此本版是 **post-E1/E2 designed extension**。不能把它描述为原始 charter_v1 的预注册部分。

允许参考旧结果提出问题，不允许复用旧正式测试来调新模型，然后声称新独立验证。AV2 正式评价标签由独立评价模块隔离；开发可见标签只来自 development。

开发预算最多两个完整模型配置比较：默认配置与一个明确针对学习／显存问题的共同调整。选择依据是开发预测可学习性、稳定性与成本，不是 Reservoir−FIFO 最大化。所有最终方法均用同一骨干与主训练超参数。

## 11. 运行矩阵和工作量口径

默认：`5 seeds × 2 orders × 4 methods = 40 条方法轨迹`。每个 seed/order 的 M0 只预训练一次，共 10 次；Frozen 评价可按相同模型／输入缓存复用，不增加独立样本。

默认五个主检查点、每个检查点四城，产生 800 个 method/checkpoint/city 逻辑单元，另有返回中间快照。逻辑单元不等于独立训练重复。

若 U0=U=1,000：共同预训练 10,000 optimizer updates，3 个更新方法×4 个后续阶段×10 组=120,000 updates；合计 130,000。这里只是按设计计数，不是运行耗时估计。梯度累积的 microstep 另记，不能当额外独立 update。

一次只占用一张 4090。开发目标训练峰值 allocated/reserved 均留余量，不保证一定低于某个数。先实测完整 batch＋60 步反传，再冻结。数据读写、CPU 预处理和磁盘可能主导吞吐，不把 24 GB 显存当作主存大小。

## 12. 技术目录、记录和复现接口

建议在已有项目中创建一个新实验分支，不覆盖旧脚本。以下是**待实现的接口名称**，不是声称仓库里已有这些文件：

```text
Experiment/extensions/e3_av2_v1/
  protocol/{design.md,freeze.json,metrics.json,analysis.json}
  data/{inventory.parquet,split_manifest.parquet,domains.json}
  src/{dataset.py,model.py,replay.py,train.py,evaluate.py,statistics.py}
  scripts/{inventory.py,build_splits.py,run_development.py,run_preformal.py,run_formal.py,validate.py,aggregate.py}
  .research/{EXEC_PLAN.md,DECISIONS.jsonl,STATE.json}
  runs/<run_id>/
  results/{RESULTS.md,EXPERIMENT_HANDOFF.md,PACKAGE_VALIDATION.json,tables/,figures/}
```

场景指标行必须能唯一定位：

```text
protocol_hash, source_hash, split_hash, seed, order, method, checkpoint,
eval_city, scenario_id, provenance_group_id, target_track_id,
ADE_m, FDE_m, error_1s_m, error_3s_m, valid_future_count,
focal_type, aux_count, invalid_reason
```

保存完整 checkpoint：模型、优化器、调度器（若使用）、AMP scaler、CPU/CUDA/NumPy/Python RNG、buffer 内容和 RNG、采样器位置、数据 manifest hash。无保存条件的 CUDA 不确定性如实报告，不假称跨平台 bitwise 完全相同。

## 13. 最小验收测试

| 测试 | 验收要求 |
|---|---|
| 时间权限 | 改写未来标签不改变模型输入、邻车选择、地图裁剪与预测起点隐状态 |
| 坐标 | 刚体变换与逆变换可对拍；恒速样例 ADE/FDE 可手算 |
| padding | 改动被 mask 的 padding 不改变编码与有效损失 |
| 未来邻车 | inference 不读未来 neighbor/state/mask；只在指标端读取标签 |
| split | 同场景／已知关联组不跨角色；UUID/城市标签不进模型 |
| 主目标 | focal 资格固定；60 步 FDE 不被短末端替代 |
| 缓存 | 真实 nbytes、装不下拒绝、首次接收计数与覆盖权限正确 |
| 共同起点 | 4 方法 M0 权重／优化器／规范化一致；Frozen 不变 |
| 聚合 | 少量人工场景可重建 city/order/seed 均值和 paired effect |
| 统计 | 同一方法对拍差为零；乱序 ID 不改变结果；缺配对显式报错 |
| 恢复 | 完整 checkpoint 恢复与不中断运行在固定环境容差内一致 |
| 写作保护 | 实验程序不修改受保护稿件；后处理无论文输出出口 |

不为每行代码增加泛化 gate。上述均服务研究有效性；通过后不得再以“结果尚不显著”为由延长开发。

## 14. 供冻结的配置草案

下面 YAML 是设计规格，不直接传给旧 `run_full_experiment.py`。本地 inventory 和开发后生成具有相同语义的唯一可执行配置。

```yaml
experiment: E3_AV2_v1
status: DESIGN_NOT_FROZEN
writing_authorized: false
preserve_e1_e2: true
dataset:
  name: argoverse2_motion_forecasting
  train_source: official_train
  formal_eval_source: official_val
  official_test_use: false
  target_type: focal_vehicle
  history_steps: 50
  future_steps: 60
  sampling_hz: 10
  city_preference: [PIT, MIA, ATX, DTW, PAO, WDC]
  n_cities: 4
  core_per_city_target: 4000
  return_per_city_target: 4000
  eval_per_city_target: 1000
model:
  actor_slots: 24
  history_hidden: 128
  attention_layers: 2
  attention_heads: 4
  map_polylines: 64
  points_per_polyline: 20
  output_modes: 1
  future_teacher_forcing: false
methods: [Frozen, Sequential, FIFO, Reservoir]
learning:
  mode: stagewise
  orders: [forward_then_first_city_return, reverse_then_first_city_return]
  pretrain_updates: 1000
  updates_per_stage: 1000
  effective_batch_scenes: 32
  replay_current_scenes: 16
  replay_buffer_scenes: 16
  replay_payload_bytes: 100000000
  optimizer: AdamW
  learning_rate: 0.0003
  weight_decay: 0.0001
  gradient_clip_norm: 10
  formal_seeds: [71001, 71002, 71003, 71004, 71005]
analysis:
  primary_metric: focal_ADE_m
  primary_checkpoint: M3_before_return
  primary_contrast: FIFO_minus_Reservoir_old_three_cities
  forgetting_baseline: first_learned_checkpoint
  bootstrap: paired_crossed_seed_and_provenance_group
  resamples: 10000
  rng: 91301
  equivalence_claims: false
completion:
  terminal_state: WAITING_FOR_USER_OPTIMIZATION
  manuscript_write: false
```

## 15. Codex 的执行顺序与自主权限

先恢复现有项目状态和用户的暂停写作约束，再执行：数据许可／路径核验→inventory 与 split→开发模型与预算→独立 preformal→新协议冻结→正式矩阵→原始记录复算→技术交接。

Codex 可自主处理等价工程选择、microbatch 和局部实现错误；涉及城市、主目标、模型骨干、预算、规模或指标的变化必须在正式前记录决定，保持本文件的研究目的。不要每一个小步骤都等待用户确认，也不要仅写一份新计划就停止实施。

但本文件本身不表示本会话已启动实验；用户将其交给 Codex 执行时，沿用已授权的项目权限。不得自行接受额外数据许可、购买算力、上传受限原数据或恢复论文写作。

技术中断按同配置恢复，retry 不增加 seed；驾驶数据中困难样本、误差大、方法无收益不是技术故障。重大科学 bug 暂停受影响分支并记录版本影响，不偷偷混合修复前后结果。

## 16. 完成包与退出条件

完成预定方法／顺序／种子和所有检查点；数据资格与排除可追溯；预测矩阵、相对首次掌握、新域适应、恢复曲线、实际回放暴露及成本可复算；记录所有不确定或负结果。

技术交付图只安排三组：阶段×城市 ADE/FDE 矩阵；旧域保持与新域适应的配对效果；返回曲线与回放来源。图表服务审查，不生成论文正文或 Discussion。

未取得预期方向仍可完成；模型完全没有学习能力、数据泄漏或缺失主评价不能伪装成科学负结果。完成后设置：

```text
current_phase = WAITING_FOR_USER_OPTIMIZATION
writing_authorized = false
next_action = await_user_review
```

E3 不需要等待 E4 得出结果；更不能根据 E4 哪种算法最好，临时往 E3 加方法。

## 17. 来源与核验层级

**项目来源**

- [I1] `TIV_Continual_Driving_World_Models_Narrative_Proposal.md`：驾驶主体、组件证据与闭环证据的边界。
- [I2] `TIV_4090_Continual_WM_Experiment_Expansion_Plan.md`，§4、§9：真实数据、有限方法、独立扩展与暂停写作。
- [I3] `RESULTS(1).md`、`EXPERIMENT_HANDOFF.md`、`PACKAGE_VALIDATION.json`：E1/E2 完成状态；本方案未重跑旧代码。

**本轮已查看的官方资料**

- [R1] AV2 官方数据页、下载与测试标注公开说明：<https://www.argoverse.org/av2.html>
- [R2] 官方 Motion Forecasting 用户指南，scenario/track/observed 字段：<https://argoverse.github.io/user-guide/datasets/motion_forecasting.html>
- [R3] 官方 API schema，含可选 map_id/slice_id：<https://raw.githubusercontent.com/argoverse/av2-api/main/src/av2/datasets/motion_forecasting/data_schema.py>
- [R4] 官方安装与 S3 下载说明：<https://argoverse.github.io/user-guide/getting_started.html>
- [R5] 官方城市代码：<https://raw.githubusercontent.com/argoverse/av2-api/main/src/av2/geometry/utm.py>
- [R6] 官方使用条款：<https://www.argoverse.org/about.html#terms-of-use>
- [R7] AV2 原始论文元数据与摘要：<https://arxiv.org/abs/2301.00493>

公开事实与本文件的设计数值分开：四城规则、样本数、网络、更新数、100 MB、主比较及 bootstrap 均为本研究方案，不是数据集官方规定。本轮没有下载实际轨迹或核验实验室环境。
