# 双 Speedgoat + RTX 5070 Laptop：持续驾驶世界模型的 HIL 实验设计

**工作题名**：*Update-Aware Validation of Continually Learning Driving World Models in a Real-Time Hardware Loop*  
**用途**：EAAI narrative survey 的工程验证案例；不构成车规认证、实际道路试验或新安全算法。  
**状态**：`DESIGN / NOT EXECUTED / NOT FROZEN`；需实验室授权后实施。  
**依据**：用户提供的两台 Speedgoat 照片、`SPEEDGOAT_RESEARCH_PROPOSAL.md`（2026-10-14）、既有 E1–E5 研究背景及本次核对的 MathWorks/Speedgoat 官方文档。  
**硬件**：Speedgoat Performance（左侧）、Speedgoat Baseline（右侧）、Intel Core Ultra 9 笔记本 + RTX 5070 Laptop 8 GB VRAM、约 32 GB RAM（型号与可用内存再次实测）。  
**本地已有记录**：MATLAB/Simulink Real-Time R2024b、Speedgoat I/O Blockset 9.11；两个目标此前**逐台**连接成功，但二者均曾是 `192.168.7.5`，双机地址问题尚未解决；不能推断已可同时联网。  
**权限边界**：`writing_authorized=false`。旧 E1–E5 的正式代码、配置与结果只读。新工作独立建 HIL v1 分支。未经实验室批准，不改变目标机地址、当前启动应用、固件或现有连线；整个实验与真实车辆/执行器物理隔离。

---

## 1. 核心研究问题与最小贡献

**总问题**：当驾驶世界模型经历新交互情境训练并产生候选更新版本时，如何在**真实墙钟时间约束**下判断该版本是否可接入固定驾驶控制环，并控制旧域预测退化、决策性能、超期命令与回滚成本？

- **H-RQ1 / Decision usability**：软件中更好的多步预测是否在时序严格的外部控制闭环中形成可测驾驶收益？
- **H-RQ2 / Update admission**：在相同的模型更新候选序列下，“验收后部署”对比“直接部署”，是否能改善新旧场景的整体效用？它是否只是拒绝了所有更新？
- **H-RQ3 / Timing and fallback**：通信延迟、丢包、推理超时及版本变更时，独立实时监督模块是否按规定丢弃过期控制并及时切换到后备控制？代价是多少？

不把 HIL 的主要贡献称为更强的 WM 算法；这里的原创实证价值是**更新候选—独立验收—实际时间约束—执行结果**的联合证据。HIL 不是机器人算法迁移的又一组 benchmark，也不重跑 E1–E5 全因子矩阵。

研究上区分：

1. WM 的学习/保持能力（既有 E1–E5）；
2. 版本选择/发布决策（本 HIL H2）；
3. 运行时实时监督与失效回退（本 HIL H3）。

---

## 2. 三台机器职责、数据流和最重要的隔离要求

```text
             ┌──────────────────────────────────────────────┐
             │ Speedgoat Performance（实时 Plant）          │
             │ 车辆运动学/动力学 + N/S/N_return 周车响应     │
             │ 观测/执行器延迟 + 任务状态 + 实时场景日志      │
             └──────────────┬─────────────────┬─────────────┘
                            │                 │
                    观测 obs_packet     观测 sensor_packet
                            │                 │
                            ▼                 ▼
              ┌──────────────────┐    ┌─────────────────────┐
              │ Laptop, Windows  │    │ Speedgoat Baseline  │
              │ Python / PyTorch │    │ 实时安全/版本监督   │
              │ 固定 WM + MPC    │    │ packet age / seq    │
              │ shadow 候选      │    │ independent fallback│
              │ 更新数据/验收     │    └─────────▲───────────┘
              └────────┬─────────┘              │
                       │ proposed_cmd           │ approved/valid cmd
                       └───────────────────────▶│
                                                ▼
                              Speedgoat Performance 执行端
```

**三点硬规则**：

- Laptop 从不把控制请求直接送到 Performance 的**最终执行端**。Baseline 负责将请求授权、限幅、失效覆盖后再送 Performance。调试时的直接 UDP 旁路必须物理或逻辑禁止进入正式流程。
- Laptop 的影子/候选模型不会直接控制车辆模型；仅 active、approved 的版本可出具候选控制。候选训练也不能改变 active 模型进程内参数。
- Baseline 后备控制只依赖最新有效的可观测状态及其独立固定规则，不依赖 WM 的网络推理或在线梯度。其安全范围只针对本试验定义的有限模拟约束，不称道路 fail-safe 认证。

### 模型配置建议

- Performance 起步用：自车 `x,y,ψ,v` 的离散车辆模型＋简单横向/纵向执行器，主路 lead/trail 基于可交互跟驰/让行响应动态更新。初期可用 kinematic bicycle（前提是当前任务确实需要横向变量）；车道变换不必在第一次迭代即升级到高保真轮胎模型。
- 模型输入尽量沿用 E1/E4 的**对象状态＋历史动作**和 `requested action` 条件，保持 gap 观测的物理定义与已冻结研究兼容。若简化/迁移到 Simulink 动力学，与旧 SUMO 应报告相同与不同之处，不称原场景一比一复现。
- Laptop 上先使用已完成、可加载的紧凑 GRU/latent WM 检查点，固定一套 20 候选或经过验证的动作候选。**先证明模型预测会改变计划、首个命令和可测执行结果，再开始研究更新门控。**
- Baseline：实时接收状态、依据 `approved_version_id` 和 `obs_seq` 接收 laptop 控制、输出最终控制，超时切换到固定的纵向后备控制/保持车道。严禁直接连接真实电机、制动器或底盘。

---

## 3. 实时率和硬件计算预算（开发提议，不是硬件保证）

| 环节 | 建议起点 | 执行设备 | 如何验收 |
|---|---|---|---|
| 车辆与执行器 plant | `T_plant=10 ms`，不足时开发期改为 `20 ms` | Performance | TET/overrun 和实际墙钟验证 |
| 监督器/后备控制 | `T_guard=10 ms` 或与 plant 一致 | Baseline | 最坏任务时间、命令覆盖日志 |
| WM 观测及滚动规划 | `T_WM=200 ms` | Laptop | P50/P95/P99、最大延迟、超期率 |
| 周期内实际控制 | Baseline 对有效控制做 zero-order hold 并限幅 | Baseline→Performance | 不接受过期/不匹配观测命令 |
| 候选模型更新 | 第一版在 episode 之间或后台独立进程 | Laptop | GPU/CPU/RAM 成本分开；不阻塞 active WM |
| 检查点切换 | 优先在 episode 边界；更复杂的中途切换作为可选诊断 | Laptop + Baseline | `version_id` 一致、重建 hidden state，切换无混帧 |

**首先实测**。200 ms 是研究协议候选决策周期，并不是车端硬实时保证。Windows/PyTorch 服务不是硬实时进程，推理可能偶发超期；这正是 Baseline 必须独立监测的原因。允许 MATLAB 负责构建/监控，但不把 MATLAB 桌面交互 UI 放进 200 ms 控制关键路径。

一版看门狗设计候选：连续缺少两次有效的 200 ms WM 更新，或收到未授权/过期/乱序命令时，转入 fallback；若两个周期才触发违反业务需求，必须在 dev 修改并冻结，不根据 formal 性能改阈值。

**跨机时间戳不能直接相减**：未建立 PTP 等时钟同步以前，分别在单台主机的单调时钟内测时长；网络往返用同一端的 echo/ACK 测 RTT。Performance/Baseline 分别记录各自周期与样本编号；要报告 one-way latency，必须先完成可复核的时钟同步及偏移审计。

### 8 GB Laptop GPU 的使用边界

- 小型 GRU 或紧凑潜在预测模型优先，不跑大型 V-JEPA 视频生成/高清多视角模型；不依赖 8 GB 承担完整 Simulink 仿真。
- 分开 `wm_server`（推理+固定规划器）与 `candidate_trainer`（后台更新）。先在只有推理进程时测 worst case、P99 和 deadline；再做训练争用的独立压力条件。
- 若候选更新造成 deadline misses，第一版可以仅在 episode 结束后训练/验证并部署。不能由此说已经实现边开车边训练。

---

## 4. 网络组网：先解决双 IP 冲突

Agent 记录两台 Speedgoat 曾分别以 `192.168.7.5` 连接，说明不能直接将它们接入同一以太网广播域。需要获实验室批准后逐台确认并改为唯一地址。

**仅作示意的网络地址**（实际由实验室分配，绝不直接写入当前目标系统）：

```text
Performance   192.168.7.5/24
Baseline      192.168.7.6/24
Laptop NIC    192.168.7.10/24

Network: 3 x Ethernet links into an isolated switch
```

推荐：笔记本有线网卡（不足可用 USB 3.x 千兆以太网适配器）＋**隔离的有线交换机**，避免 Wi-Fi 参与 HIL 实时通信。第一版可验证共享 Host Link UDP，但 Speedgoat 官方建议条件允许时使用**专用 Ethernet 实时 UDP 链路**，因为管理通信负载会干扰共享链路。只有在确认真实端口/驱动支持后才迁移，不凭面板接口外观假定功能。[O1–O3]

具体顺序：

1. 让管理员确认两台目标机当前型号/序列号、I/O、IP、当前运行应用和配置备份。
2. 仅连接一台到主机，在 R2024b 的 Simulink Real-Time Explorer **只读**确认名称、IP 和当前状态。
3. 由获授权人员按 R2024b 的本机文档处理地址冲突；**不要照抄网上 R2026a 后修改过语法的 `addTarget` / `setipaddr`。**
4. 双机 IP 唯一后，在隔离交换机上逐台连接并记录 MAC/IP，检查双目标可达性，不加载/覆盖现有实时应用。
5. 双机与笔记本做回环 UDP + 连续序列号实验；确认发送/接收、超时检测、掉包、重连。
6. 最后再载入专属于本项目的 real-time applications，不影响实验室原有工作。

官方文档支持 Simulink Real-Time 的 UDP Send/Receive、Byte Packing/Unpacking，以及共享/专用网口；真实兼容性以本地 R2024b 安装及 Speedgoat 板卡为准。[O1–O5]

---

## 5. Interface Control Document：最低可审计通讯格式

不要用裸浮点 UDP 没有序号/时间戳。所有消息采用**明确字节序、版本、字段大小的固定格式**，在 Python 与 Simulink 双端用同一组 golden vectors 对拍，必要时包含 CRC/长度校验。

| 报文 | 基本字段 | 生产者→消费者 |
|---|---|---|
| `OBS` | schema_version、run_id、`obs_seq`、`plant_tick`、plant_time_ticks、固定观测数组、valid_mask、CRC | Performance→Laptop/Baseline |
| `PROPOSED_CMD` | obs_seq、control_seq、`model_version_id`、planner_id、cmd、validity_cycles、CRC | Laptop→Baseline |
| `APPROVED_CMD` | obs_seq、control_seq、selected_mode、limited_cmd、fallback_reason、CRC | Baseline→Performance |
| `ACK/STATUS` | last_obs_seq、accepted_control_seq、actual_applied_cmd、fallback_active、target_tick、CRC | Baseline/Performance→Laptop/记录 |
| `VERSION_STATUS` | active version hash、candidate hash、validation decision、switch_ack、rollback_reason | Laptop↔Baseline |

不允许 `OBS` 网络报文携带真实 `regime_id`、未来状态、用于 blind evaluation 的结果字段；环境的真实情境标签由 Performance 独立送评价日志即可，不能给 WM 模型或在线验收门造成泄漏。

在 Baseline 建立小型命令状态机：

```text
INIT/FALLBACK
  ├─ [state fresh + command fresh + seq matches + approved version] → ACTIVE
  ├─ [timeout / replay / invalid version / CRC / no obs]           → FALLBACK
ACTIVE
  ├─ [all checks pass]  → clamp/rate-limit/hold valid command
  ├─ [any check fails] → FALLBACK, log reason and transition tick
FALLBACK
  └─ 只在规定的人工/预定复位条件后恢复 ACTIVE，禁止突然跳回未验证控制
```

这里的 fallback 是有限模拟场景下的保守控制。若缺少最新有效状态，不能继续计算需要该状态的复杂避障动作，只能执行预先明确、符合模型执行器限制的保底行为。实施前验证 Rate Transition、Data Store、UDP blocks 的执行顺序与任务优先级。

---

## 6. 驾驶情境与更新版本如何生成

### 6.1 一个受控场景族，不扩大成完整 CARLA

优先沿用已验证的匝道合流/跟驰交互研究问题；HIL 环境实现为实时 Simulink 车辆/周车模型。

- `N`: normal yield/normal response；
- `S`: shifted reaction/late yield；
- `N_return`: 同 N 机制，但新的独立初态、场景与扰动随机性。

几何、动力学/安全层及采集策略全部固定；**仅将声明的行为机制作为主 shift**。如果不得不改变 initial-state distribution，则记录为复合 shift，不能宣传单因素机制分离。不要将学不到的全部归因于遗忘，也不要通过放松统一安全规则使模型成功。

### 6.2 只使用一套固定候选更新流

训练/更新端产生如 `M0 → M1 → M2 ...` 的 candidate WM snapshots。起点来自已完成的、许可可用的 E1/E4 checkpoint 或在 HIL dev 环境上重新训练的**同一骨干**。如果 E1 的 SUMO 转移与新 Simulink 环境不一致，先在 dev 做小规模对齐/迁移并独立保存；不能未经校准直接冒称旧 checkpoint 已适配新 plant。

第一轮正式比较，**固定同一个 candidate sequence**，先比较“部署策略”，不要把不同更新算法与部署策略完全交叉：

| 组别 | 新版本生成 | 什么时候使用它 | 是否需验收 |
|---|---|---|---|
| F / Frozen | 产生候选但不发布 | 始终 M0 | 无 |
| A / Always-publish | 同一候选 stream | 到规定版本边界直接发布 | 不额外验收 |
| G / Gated-publish | 同一候选 stream | 通过冻结门控后才发布，否则沿用上一版本 | 必须 |

三组的候选模型、训练数据、更新频率、版本序列完全相同。它们只差**哪些候选版本被允许控制**。因不同发布策略会导致不同闭环轨迹，统计时配对固定初态，而不假称后续观测相同。

**一项必要对照**： `G-no-retention`（取消历史能力门，仅留新域/实时门），作为明确标注的机制消融。如果时间有限，放在小样本独立诊断，而不是默认第四条完整方法矩阵。

### 6.3 提前冻结版本验收门（阈值由开发数据确定）

候选 `M_next` 的验收输入必须独立于正式盲测试：

1. **新情境效用**：固定 `D_val,new` 的预测/决策至少有预设改善；不允许一直拒绝所有更新而虚报持续能力。
2. **旧情境保持**：固定 `D_val,old` 的预测误差增长不超过事先冻结的可容忍量；场景仍有效才应保留。
3. **决策效用**：在固定审计候选集和真实参考轨迹下检查候选排序或代理 regret，不能靠低 latent loss 冒充实际驾驶益处。
4. **时序可部署性**：shadow 路径的 inference+planning 的预定截止期限与超时率满足门槛，且设备内存允许运行。
5. **完整性**：模型和配置 hash/shape/checkpoint/版本匹配，热切换时隐藏状态以允许的最近 K 帧历史重新编码；不跨参数版本直接复用旧 recurrent hidden state。

**冻结在开发阶段的逻辑示例**：

```text
accept(M_next) = valid_checkpoint
                 AND improvement_on_new >= delta_new
                 AND old_regression <= delta_old
                 AND decision_degradation <= delta_decision
                 AND runtime_deadline_pass
```

这里的 `delta_*` 不能凭空作为道路安全阈值。必须根据开发集实际误差、闭环成本尺度与资源要求定稿；门控验证集不参与训练，正式测试集绝不用于发布决策。报告 accepted / rejected、有益更新误拒、退化更新漏收、time-to-adapt；**负结果和拒绝全部更新都应保留**。

### 6.4 版本切换时的状态一致性

- 先在 shadow 进程完整加载与自检候选版本，不覆盖 active checkpoint。
- 如果两个模型是 stateful RNN/RSSM，不复用旧版本内部隐藏状态；用相同近期观测/动作历史在候选上重新 encode/reconstruct。
- 在预定义 episode 边界或允许的控制切换点，通过 atomic active-model pointer swap/双实例 A-B 切换。
- Baseline 必须收到 approved_version/有效期确认，再接收新版本的控制；遇到 `version mismatch` 拒绝该命令。
- 至少保留最近一版完整、已验证且可恢复的 WM、配置与隐藏状态重建流程；回滚量测包括**决定回退到下一条有效执行命令生效的时间**，不是仅仅磁盘文件加载耗时。

---

## 7. 三项最有价值的正式实验

### H0｜实时通信与闭环正确性（工程 gate，不是科学结果）

1. 单 Performance 使用普通规则控制器，先验证 10/20 ms 实时时间步和观察输出。
2. 增加 Laptop UDP 回环，不加载 WM；测 RTT、丢包、连续序号、重排、重复、观测年龄和每帧时效。
3. 增加 Baseline 监督器，断开 Laptop 的控制通信时必须由 Baseline 覆盖，并被 Performance 的实际执行日志核对。
4. 比较 Performance 的同配置重复轨迹（以本台架记录为准，不称是 SUMO 逐位一致）。
5. 再加载 WM 和固定 planner，证明确实改变预测、候选代价与至少一些首段实际执行命令。

**必须满足**：两个目标可同时运行；角色清楚；命令只经 Baseline；TET/overrun 有原始记录；时钟与序号不混淆；无随机数据泄漏；fallback 审计可回算。

### H1｜更新前/后的实时决策可用性

对每一候选 M，在同一 N、S、N_return 初态和相同通信条件下，对比其完整驾驶结果及预测误差；比较在**真正控制周期内**运行与离线评估的差异。模型即使预测改善，如果首动作、实际执行不变，不能称行为收益。

**主要输出**：`E_gap`、候选 regret（仅针对共同有限候选与声明代价）、完整计划/首动作/实际动作改变、合流/超时/约束、车辆轨迹、推理/规划/完整周期延迟。

### H2｜持续学习候选的发布门控（核心科学比较）

三组 F/A/G，使用**相同候选更新序列**、同一外生 N→S→N_return 流、同一初态配对列表。对全体新/旧场景综合报告：

- 闭环有效任务完成率和预定义违例/超时（失败留分母）；
- 新域改善与旧域退化，退化相对该方法部署前 active version 基线；
- 被验收模型版本比例、误拒/漏收、额外验证耗时和适应等待时间；
- 对不同候选版本，检验门控是否真正筛掉有害更新，而非只是默认都不部署。

**主效应建议**：同更新序列、同 seed bundle、同场景配对下 `G − A` 的 HIL 闭环效用差，并同时报告 S 与 N_return 的分项。**Frozen 是必保留的参照**，不得只以 G 优于 A 而忽略 G 根本不适应新情境的情况。

### H3｜时间压力与回退机制（工程 robustness）

在固定 WM/更新流上对 G/A 做有限压力矩阵，预先固定注入点；不要把通信压力和交通机制 shift 混成一种原因。推荐从以下三项选两项主实验：

| 事件 | 预设开发候选 | 主要观察 |
|---|---|---|
| 推理/通信延迟 | 0 / 100 / 250 ms 注入（按 200 ms 周期重新校验） | 命令是否过期、执行超期、fallback |
| 连续丢失 WM 控制帧 | 固定丢 2–3 个周期，明确场景相位 | 多久触发备用控制、恢复是否突变 |
| version mismatch / 错误格式 | 一次无效版本/CRC 包 | 是否被阻断，不能真的绕过控制监督器 |

默认所有故障仅在网络/台架模拟中注入；不得接真实底盘的执行器。测试应记录故障前后实际车辆状态、约束介入、备用控制率和任务损失；**通过 fallback 可能牺牲效率**，所以不能只报零碰撞/零超期。

---

## 8. 样本规模、独立性、预算

正式矩阵不现在锁死 n。开发先测每种模型/台架状态的单 episode 实际墙钟与 bootstrap 变异，再冻结主比较和 sample sizes。

**合理的规模起点，仅用于容量估计**：

- 5 个独立 WM 训练 bundle（若只有同一 checkpoint 重放 5 次，不能称 5 个独立模型）；
- 每个 bundle，N/S/N_return 各 12 个已冻结独立初态，三种发布策略；
- H2 先在正常网络下跑；H3 只做一个延迟压力和一个多帧丢失压力，不把所有轴完全相乘。

这样 H2 约 `5 × 3阶段 × 12初态 × 3策略 = 540` 个逻辑 episode。若每次按 30 s 真实时间运行、没有提前终止，则模拟时间下限约 4.5 小时；实际包括验证、重启、场景加载和同步会更长。**n=5 只是开工预算，不能保证有足够统计精度。**

如果评价仅用了同一组 E1/E4 原 checkpoint，则 bundle 的数目按真实**独立训练历史**而不是文件数量计算；H3 多次故障测试不能当成新的模型重复。

E3 的真实轨迹评价是外部预测证据，不与 HIL 的 `E_gap/merge` 合并为总分。

### 统计方案

- 主推断以独立模型训练 bundle 为第一层；同模型内部场景配对，按 episode root 聚类。
- 方法/发布策略共用 candidate versions、来源训练数据和 HIL 测试初态；Bootstrap 时按同一组 ID 对齐，不能把几千个 UDP 包当独立 n。
- 效果量＋置信区间＋完整每 bundle 表；没有明确等效性界限，不用“区间跨零”等同“无差别”。
- 实验前确定观察时间、失败类别和按设备测量的时钟域；不以拿到显著结果作为提前停止或追加样本的理由。

---

## 9. 关键指标与日志字段

| 层级 | 必需记录 |
|---|---|
| WM | 新/旧域多步 E_gap、速度误差、自由滚动误差、输入/模型/动作条件 hash |
| 决策 | 20候选及代价、选中完整计划、首条命令、Basline 允许/拒绝/覆盖的真实命令、执行反馈 |
| Real-time | Performance/Baseline TET、CPU overruns、`obs_seq`、`control_seq`、host RTT、host 推理/规划周期、deadline misses、age、out-of-order |
| Update | M0/M1...版本 hash、训练样本/更新数、验收分项、接受/拒绝、shadow 成本、部署延迟、回滚耗时 |
| 安全合同 | 同车道合理间隙/TTC、碰撞/接触、车道及执行器限幅、超时、后备控制触发与解除 |
| 资源 | Laptop GPU allocated/reserved、CPU/RAM、网络吞吐，两个目标独立 CPU TET、记录开销与审计磁盘 |

特别注意：**真实仿真状态可用于 HIL 的 plant ground truth 和评价，但模型及 Baseline 只能使用设计允许的“可观测状态”。** 若 Baseline 为方便使用全部 ground truth，则应公开标为 privileged supervision，不能称为实际车载传感器可用安全监督。

---

## 10. 实施顺序和有限验收门

| 阶段 | 操作 | 可以进入下一阶段的证据 |
|---|---|---|
| P0：只读硬件盘点 | 两台型号/序列号、MAC、IP、已加载程序、R2024b许可证、IO板卡、网络 | 管理员授权和配置快照；未改变实验室运行应用 |
| P1：双网通信 | 解决重复 IP；隔离 switch，UDP packet golden vectors，ping与loss | 双机同时可达、连续序号、实际输入与执行日志 |
| P2：单 Performance 闭环 | 简单车辆模型＋外部笔记本规则控制，固定实时时步 | 无明显 TET overload，实际墙钟同步、后备接口就绪 |
| P3：双 Speedgoat 控制监督 | Baseline 插入命令路径，注入延迟与丢包 | 超时回退实际发生、无 laptop 旁路、日志可复算 |
| P4：WM 接口 | Laptop 加载共同 WM + 固定 planner，隔离更新/正式数据 | 预测影响候选/命令，延迟可测；合流非退化 |
| P5：持续更新验收开发 | 固定 candidate stream、shadow、历史验证/实时门控、rollback | gate 不访问最终盲测；版本/hidden 不混用；验收统计可复算 |
| P6：独立 preformal | 缩小但完整 F/A/G、故障条件、日志、复算 | 结果不依方向；code/config/version identity 符合 freeze |
| P7：formal & handoff | 按冻结矩阵执行 H1/H2/H3、独立复算、技术交付 | 全部记录、区间、失败、负结果、原始溯源；停止写作 |

P0/P1/P2 不必要求已经有科学正结果，P4 仅要求任务有可用的闭环，P5 仅要求模型更新真实发生。**不可把“模型必须更好”当作有效性 gate。**

### 第一周只做什么

1. 只读盘点两机与许可证，**不要**加载测试程序到未知运行中的目标；确认 P0。
2. 让实验室管理员解决 IP 冲突；搭一个独立有线交换机/笔记本网口（P1）。
3. Performance 上部署最小 10/20 ms 测试 app，进行 UDP loopback 与 TET（P2）。
4. Baseline 暂先加载独立命令监督 app，验证故障后 fallback；不开 WM（P3）。
5. 最后接入小型 WM 的旧 M0 checkpoint；确认 Laptop inference+planning 周期，正式方法比较暂不启动。

**如果本周只有 P0–P2 通过，这已经是可用的工程进展；不要同时开始迁移 E1/E4 全训练栈。**

---

## 11. 可交付给代码 Agent 的执行授权文本

> 研究目标：基于 Speedgoat Performance（实时 plant）＋Speedgoat Baseline（独立命令监督）＋本机 RTX 5070 Laptop（PyTorch action-conditioned WM 与固定规划器），在严格测试数据隔离下，构建“更新候选→版本验收→实时执行→回滚”的 HIL 台架。
>
> 当前先做 P0–P3，不要一开始跑正式实验。第一步只读盘点硬件型号、两台 IP、MATLAB R2024b/IO Blockset/许可证、正在运行的应用；双机都曾用 192.168.7.5，未经设备管理员批准不修改任何 IP/启动应用。
>
> 将工程建到独立目录，所有 WM 和正式 E1–E5 源码只读。设计固定二进制 UDP protocol、seq/版本/validity、各时钟域时延日志、Baseline deadline/fallback 状态机，逐层小步验证。为 Performance 建一个最小实时 plant；先用简单规则控制，后再接 Python 小型 WM＋固定 planner。
>
> 固定候选 WM 检查点流；比较 Frozen、Always-publish 和 Gated-publish，同样的更新预算与测试初态配对。验收门包含新情境效用、旧域保持、决策效用、实时约束和模型版本一致性，独立 validation panel 不得读取 final test。故障压力注入要与交通 shift 分开。
>
> 以实测 TET、host inference P99、UDP RTT、fallback 响应和完整版本历史为验收证据。任何 scientific execution dependency 在 formal 中改变都需记录与判定；未经独立 preformal、配置冻结和用户授权不启动 formal。
>
> 不把 HIL 当道路试验，不把只读缓存当作独立重复，不通过放松安全规则获得收益。不改 E1–E5，不自动开始写作。遇权限/设备配置障碍，停止受影响硬件操作并保存下一步；仅在已授权区域自主推进软件与测试。

---

## 12. 官方资料与关联研究（截至 2026-10-14）

- [O1] MathWorks, *Real-Time UDP (IP) Protocol Blocks*: https://www.mathworks.com/help/slrealtime/real-time-udp-ip-protocol-blocks.html
- [O2] Speedgoat, *Real-Time UDP*: https://www.speedgoat.com/products-services/i-o-connectivity/protocols/real-time-udp
- [O3] MathWorks, *UDP Send / UDP Receive*: https://www.mathworks.com/help/slrealtime/io_ref/udpsend.html ; https://www.mathworks.com/help/slrealtime/io_ref/udpreceive.html
- [O4] MathWorks, *UDP Communication Setup*: https://www.mathworks.com/help/slrealtime/io_ref/udp-communication-setup.html
- [O5] MathWorks, *Configure Target Computer Settings*: https://www.mathworks.com/help/slrealtime/gs/target-computer-settings.html (近期在线文档可能有 R2026a 更新；本机以 R2024b 为准)
- [O6] MathWorks, *Simulink Real-Time TET Monitor*: https://www.mathworks.com/help/slrealtime/ref/simulinkrealtimetetmonitor-app.html
- [O7] Waymo, *Safe to Deploy*（2025-06-16），公开软件更新后的部署验收原则，但不是本文算法的复现：https://waymo.com/blog/2025/06/safe-to-deploy/
- [O8] Yang et al., *Human-guided continual learning for multifaceted improvement of self-driving vehicles*, Nature Communications (2026-09-05), 研究的是驾驶策略的持续学习而非严格相同的 WM 更新；用于避免夸大“没有任何已部署持续学习研究”：https://www.nature.com/articles/s41467-026-77370-x
- [P] 用户上传的 `SPEEDGOAT_RESEARCH_PROPOSAL.md`：已记录 R2024b、IO Blockset 9.11、两机同 IP 和台架建议；本文件的实验结构是针对两机+笔记本条件的新设计，不表示任何新的硬件操作已执行。

**范围纪律**：如要升级为独立 Original Research Article，需另外证明版本门控、主动测试选择或适应预算分配中的具体新方法贡献；当前 HIL 是 survey 的工程案例，不预设世界模型/发布算法新颖性。
