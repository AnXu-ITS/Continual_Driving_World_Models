# E3/E4 项目适配与部署评估

日期：2026-09-20。性质：技术评估及建议，未冻结、未实施新实验。

本轮依据用户“研究适配、E4 能否本机开始、E3 怎样调整后部署”的请求开展。两份 Downloads 文档中的自主执行段落是待审方案，不作为本轮启动、下载、接受许可或远程部署的指令。E1/E2、STATE、工作流控制与论文保持不变。机器及哈希证据见同目录 `evidence.json`。

## 1. 结论与项目定位

**两项在研究问题上适配；E3 优先级更高，E4 工程量明显更大。E4 本机具备开始开发的基础，但目前不能直接启动文档中的完整正式实验。E3 应作为独立 AV2 扩展在实验机器上完成开发、冻结和运行。**

| 实验 | 补足的证据 | 保留的边界 | 建议 |
|---|---|---|---|
| 已完成 E1/E2 | 受控交互变化下预测、驾驶结果、回放预算 | 局部 SUMO、固定候选规划器 | 15/15 已验收，只读保留 |
| E3 | 真实记录中的多域预测适应、保持、回访恢复 | 开环预测组件；城市是复合域；没有反事实动作真值 | 优先部署到实验机器 |
| E4 | 长更新历程后的历史表现与统一条件下继续学习能力 | 人工驾驶机制、固定规划器、有限探针；非完整 Dreamer/ARROW/CBP 复现 | 本机先做开发验证，正式执行地点由实测成本决定 |

项目提案 §4.1、§8、§10 明确允许区分预测组件与动作条件模型，并要求跨领域机制说明驾驶迁移边界。E3/E4 与此吻合。但原提案及章程仍以 narrative survey 为主体：E4 增加模型、流式学习器、维护算法与大量评价，是实质性研究扩展，不能称为给旧 runner 加两个配置。两项结果分别解释，不能拼成“真实道路闭环安全已验证”，也不跨骨干和数据集直接比较误差大小或 1/4/100 MB 的性能优劣。

E1/E2 已暴露正式结果。E3/E4 均须标注为此后设计的新扩展，不回写为原 charter_v1 的预注册部分；评价面板不用于最大化 Reservoir 或 CBP 优势。

## 2. 当前本机和代码事实

| 项目 | 本轮核验 |
|---|---|
| GPU | RTX 3060 Laptop，6,144 MiB；查询时占用 0 MiB |
| CPU | Ryzen 7 5800H，8 核/16 线程 |
| 系统内存 | 约 31.4 GiB 物理内存（标称 32 GB）；首次盘点可用约 15.4 GiB，随其他进程变化 |
| 存储 | 首次盘点 C 约 199 GiB、D 约 467 GiB 空闲；以 evidence.json 的后续快照为准 |
| 软件 | Windows 11；已有实验环境 Python 3.12.14、PyTorch 2.6.0+cu124，CUDA available=True；SUMO 1.27.1 |
| TraCI | SUMO tools 下可成功导入；独立 pip distribution 的 metadata 未找到不代表不能运行 |
| 运行占用 | 本项目无实验进程；另一个项目有 3 个 SUMO 进程，不终止、不改动 |
| 已有实现 | A/B SUMO、八维观测、普通 GRU、FIFO/Reservoir、固定规划与审计 |
| 未有实现 | 尚无 Experiment/extensions；AV2 管线、RSSM、CBP、双库、隔离探针均未落地 |
| 保护核验 | 11 个受保护文件哈希全匹配；54 个冻结源码/配置文件哈希全匹配；禁止生成的稿件路径仍不存在 |

软件检查仅证明基础环境与 CUDA 可用；没有执行 E4 模型显存、速度或稳定性 benchmark。当前环境能跑旧实验，不等于旧 runner 已支持新模型的 GPU 执行：`trainer.py` 的数据张量默认建在 CPU，旧 `world_model.py` 也是不同的普通 GRU 结构。

## 3. E4 开始前应修订的内容

### 3.1 C 的“更晚让行”不能直接由现有公式推出

现有 `src/env/regimes.py`：A 的 yield_gain=1.2，B=0；期望 headway=`1.6v+4`，yield zone=`2v+6`。`sumo_scenario.py` 的带符号间隙为 `g=x_ego-x_trail`；自车尚未并线且 `g>-10` 时 intent 才开启。

让行项为 `-gain*intent*(1-g/zone)`，条件为 `g<zone`。在 v=15、g=-5 的合法历史状态，zone 从 36 改为 23.4（×0.65），让行项从约 -1.367 变成 -1.456 m/s²，反而更强；两者已同时满足触发条件。此处只作公式核算，不声称已运行新 SUMO 机制。

因此需要在扩展代码中明确“触发起点”和“响应幅度”是不同参数。建议保留可观测 intent 及 A/B 原公式，在 C 内另设后车响应延迟门槛，例如起始带符号间隙从 -10 调到 -6.5 m（开发候选），保持原响应尺度，再用共同初态/动作前缀检验。P1/P2/Pdev 中的 trigger 也须按同一新定义解析。不能通过改变观测 intent 泄露机制标签。

D 的 headway ×1.25 也须明确是时间项 `2.0v+4`，还是整个距离 `1.25(1.6v+4)`。建议先采用时间项解释，保持静止距离不变，作为开发选择记录。这些只是新 E4 的修订，不更改旧 A/B 源码或结果。

### 3.2 必须补齐新的学习与规划接口

- 独立实现 RSSM posterior/prior、KL 和有效起点多步损失；冻结时间索引、latent sample 与 decoder 均值/方差的使用。评价端只能读取真实历史，未来走 prior。
- 将模型、batch、隐藏状态、随机数都纳入明确 device 管理。规划将 20 候选×8 粒子批量计算，复用历史编码；不在每个时刻逐粒子做 CPU/GPU 往返。
- 明确短段不足 10 步时的 burn-in 回退与有效监督权重，避免短 episode 全部零损失或被静默丢弃。任何没有有效监督的 update 不应被计入真实 optimizer/CBP 年龄。
- microbatch 累积时按协议目标权重归一化，完成一个 effective batch 后才 clip、optimizer.step 和 CBP 维护一次；效用统计汇总全部有效 microbatch。
- CBP 的零替换率应与 Reservoir 同路径；默认替换率需在开发中跑过成熟期并触发至少一次真实替换，不能用只有几十个 updates 的冒烟宣布已验证。
- 保存流位置、未闭合片段、双库/Reservoir、CBP credit/age/utility、optimizer 与独立 RNG，才能实现等价恢复。

### 3.3 统计和控制设计还需闭合

保留文档对 AULC 的谨慎解释：它衡量固定预算适应误差，同时受起点迁移影响，不单独证明学习速率下降。报告 E(0)、E(U)、改善量与整条曲线。

文档包含 A×20 平稳训练控制，但探针工作量表没有明确列出这些链的探针。若要用平稳控制解释可塑性，应至少为 R/C 的平稳链补列 age=20 的相同 P1/P2 标准探针，age=0 复用 M0：新增 20 次适应、10,000 updates。若不做，必须把平稳控制的解释限于普通历史表现，不能声称已控制探针退化。此建议须在新协议冻结前决定。

### 3.4 本机启动档位

建议未来实施时分两份配置，开发结果不进入正式估计：

1. **功能开发**：独立 E4 环境/目录，单进程，CPU 线程先限 2–4；development seed，微批 2–4、累积至 effective batch=32。保留 50 转移片段、15 步预测与正式接口；先用较少开发数据贯通全链。OOM 先调 microbatch，不能直接缩短科学时域。
2. **模型收束**：默认 hidden=1024 先实测；若资源确实不足，在方案允许的第二个共同配置中评估 hidden=512。若选 512 作正式骨干，所有方法一致，不能称完成原 1024 版本。
3. **preformal**：验证 A–D、真实 CBP 干预、隔离探针、闭环和断点恢复。记录单 update 秒数、候选规划延迟、采集吞吐、显存峰值、完整 checkpoint 大小。
4. **正式地点判定**：据下面成本外推，符合可用时间和磁盘预算才留本机，否则将同一冻结扩展迁到实验机器。不能按正式结果方向缩短 20 块或删种子。

不建议现在同时启动另一批重 SUMO 采集。D 盘可作为未来运行数据位置候选，以降低 OneDrive 大量小文件同步负担，但本轮没有移动文件或创建训练目录。

### 3.5 E4 全量成本比主训练表更大

按文档默认参数推算，尚非实测：

| 部分 | optimizer updates |
|---|---:|
| 40 条主更新链 | 400,000 |
| 10 条平稳更新链 | 100,000 |
| 5 个共享 M0 | 10,000 |
| 330 次标准探针 | 165,000 |
| 50 次 carryopt 探针 | 25,000 |
| 10 次 fresh-weight 参考 | 5,000 |
| 合计（原设计） | **705,000** |
| 建议的平稳终点探针 | 额外 10,000 |

外生采集流跨方法复用，主流约 400 万、平稳流 200 万，加 M0 与 probe_adapt 共约 **620 万真实转移**，还不含历史评价、闭环和分支诊断。主闭环设计约 60,000 条逻辑记录，缓存只减少实际执行，不增加独立样本。

原设计至少有约 1,000 个正年龄完整主/平稳 checkpoint，另有 M0 与探针存档。磁盘预算应按实测 checkpoint 大小×数量加总，不能只看 4 MB replay。

仅作敏感性计算：若所有 705,000 个 update 平均耗时为 0.1/0.5/1 秒，纯更新约 19.6/97.9/195.8 小时；实际主训练与探针应分别计时。此处不预测本机速度，且未计采集、评价、I/O。因此本机开发可行与完整实验值得在本机跑，是两个不同判断。

## 4. E3 面向实验机器的具体调整

### 4.1 保留研究主问题与新旧状态隔离

采用新的 `E3_AV2_v1`；旧 charter_v1 的 E3 继续记录为 DEFERRED_LICENSE_UNVERIFIED。新的 AV2 分支只有实际完成数据许可/来源核验才进入就绪状态。保留 Frozen/Sequential/FIFO/Reservoir、四城双顺序、M3 返回前评价、ADE 主终点和相对首次掌握的变化；不把 E4 方法添加进来。

E3 不使用 E1 的成功率、gap 误差或旧训练器来冒充 AV2 指标。采用单模态 focal vehicle ADE/FDE，明确不是官方全类别、多模态 leaderboard 比较。

### 4.2 必须解释 FIFO 的默认行为

列出的数组载荷复核为 88,064 bytes/场景，100,000,000 bytes 容纳 1,135 个槽（元数据另计）。默认一城 core 有 4,000 场景，又规定“先接收整城，再进行全部 updates”，所以 FIFO 在第二城及以后开始训练时，旧城样本已经全部淘汰。

这是有效的“近期覆盖与全历史覆盖”干预，不是实现错误；但 FIFO 在这些阶段不再提供旧域 replay。它与 Sequential 也不完全相同：FIFO 使当前城尾部子集获得额外采样权重。必须冻结每城到达顺序，报告真实 draw source 和旧域暴露，避免把差异表述为“两种缓存都回放旧数据，只是选样质量不同”。当统一样本数下调到 1,000 等规模时，上述淘汰结论还会改变，应由实际清单复核。

**建议默认保留阶段式设计并修正方法解释。** 若真正要研究在线到达中的 FIFO 旧域保持，则应在新协议正式前另定分批接收/更新节奏，重新核算数据曝光和公平性；不能部署时悄悄改成流式。

### 4.3 数据与加载器改造

官方资料确认 AV2 Motion Forecasting 约 25 万个 11 秒、10 Hz 场景，并提供轨迹与局部地图；官网已公布 test annotations。本协议仍可只使用 train/val。官网 58 GB 是 Motion Forecasting 全部压缩归档口径，不能当 train+val 精确大小或总空间预算。[R1–R3]

- 只下载 Motion Forecasting train/val 及地图；不需要相机、LiDAR、SUMO 或 CARLA。
- `official_split` 与本研究 `role` 分开；开发和 preformal 来自 train，正式评价来自封存 val。数据质量/资格盘点可以读必要元数据和标签有效性，不评价模型表现来选城市/样本。
- 按关联组完成 train/dev/preformal/core/return 切分；map_id、slice_id 为可选字段，真实数据缺失时按场景组并报告 recording 独立性局限。[R4]
- history 和 labels 分开传参，防止 `[24,110,6]` 的后 60 帧、未来 mask 误入 encoder；邻车选择、地图裁剪只依 t≤49。
- 预处理一次生成定长数组/memmap 或分片数据，保留原 Parquet+JSON 只读归档。训练仅读当前池和真实回放数组，不能以 scenario_id 偷读已淘汰历史。
- 保留完整 replay 张量字段的 nbytes 审计。地图也计入 replay；当前池与评估缓存单列。若 36,000 个正式 core/return/eval 场景全按该规格缓存，纯数组约 3.17 GB，加开发等数据、原档、索引和 checkpoint 另计；不需要每 seed/method 复制整套数据。
- 主网络仍为地图条件对象交互预测，60 步自由滚动；积分约定、mask、非车类上下文如何演化、auxiliary supervision 规则均须冻结。先通过恒速手算与小样本可学习性测试。

### 4.4 服务器建议与可移植交付

实验机器尚未实际连接或盘点；以下为单张 RTX 4090 24 GB 的部署建议，不是就绪声明：

| 项目 | 建议 |
|---|---|
| 系统 | 优先已有稳定 Linux x86_64 环境；Windows 也可做独立适配，不要求为了本实验重装 |
| GPU | 一次一张卡、一个正式训练单元；先验证 60 步完整反传，再定 microbatch |
| RAM | 32 GB 可作为小 worker 数起点，64 GB 更宽裕；实际由预处理/loader 峰值验证 |
| SSD | 建议先预留 150–200 GB 作为工程预算，下载前按对象清单和解压/存档实际大小复核；不是硬性数据集需求 |
| 环境 | 独立环境；Python 3.10/3.11 可作兼容性候选，按 AV2、PyTorch、NumPy、PyArrow 的实际安装测试锁版本 |
| Loader | 单进程验证后再尝试 2–4 workers，避免每个 worker 复制全缓存；不要让数据预处理抢满 GPU 主训练所需 CPU/RAM |
| 路径 | `code_root / data_root / run_root` 独立配置，禁止硬编码本机中文 OneDrive 路径 |
| 可恢复性 | 完整 checkpoint、atomic save、唯一 run_id、单实例锁、日志、磁盘阈值、失败与 retry 索引 |
| 写作保护 | 新后处理只输出扩展技术目录；显式读取 writing_authorized=false，不调用旧 collector 的论文出口 |

沿用成熟 wheel/包版本优先，别直接安装移动的 GitHub main 或无记录升级。AV2 官方安装说明还涉及 conda/Rust 等依赖；应在目标机测试后生成精确 lockfile，而非现在猜一套“必然可用”的版本组合。[R3,R7]

拟交付目录为 `Experiment/extensions/e3_av2_v1/`，其 data/model/replay/train/evaluate/statistics 与部署入口都需要实现。旧代码可复用的主要是 ID 配对、字节账本、来源记录、checkpoint 思路和输出保护；八维 SUMO 模型及 seed-bundle 统计不能直接移植为 AV2 模型和 crossed bootstrap。当前尚无这些可执行入口，本文不提供会误导为已存在的启动命令。

### 4.5 实际部署顺序与验收

1. 目标机记录 GPU/驱动、RAM、磁盘、OS、使用时段；核验已有数据来源/条款记录，不代用户接受额外许可。[R1]
2. 建独立环境与目录，锁依赖；完成 CUDA、AV2 数据读取、Parquet/地图及精度烟测。
3. inventory→城市资格→关联组去重→固定角色/split→字段载荷盘点。封存正式评分接口。
4. 开发至少核验坐标往返、padding、未来标签置乱不改变输入/推断、恒速 ADE/FDE、共同 M0、真实淘汰、无历史磁盘偷读、断点恢复。
5. 在 development 跑完整 60 步反传与固定更新配额，记录显存和每 update/评价成本；最多默认与一个共同修正配置。不能按 FIFO–Reservoir 最大差选择。
6. 独立 preformal 穿透训练—四城评价—返回快照—原始行统计；冻结 source/config/split/analysis 与数据暴露记录。
7. 执行 5 seeds×2 orders，共 10 个 M0、30 条后续更新链和静态参照；默认总 130,000 updates。全矩阵技术验收后停止，等待用户审查。

若每 update 0.1/0.5/1 秒，130,000 updates 对应纯更新约 3.6/18.1/36.1 小时，均为条件推算，尚不包含评价和 I/O。不能用 GPU 型号直接承诺耗时。

统计保持 E3 的 paired crossed seed×provenance-group bootstrap，城内场景等权、order/seed 按预定层级等权；同城市重采组索引跨所有方法、seed、order、checkpoint 复用。E4 的 paired seed-bundle 语义不同；两者不共用一个未经适配的统计脚本。

## 5. 本轮已完成与未执行

完成：两方案审阅、当前项目状态及代码衔接核对、本机硬件/软件盘点、论文和冻结源码哈希核验、官方来源复核、技术评估存档。

未执行：新环境安装、AV2 下载/许可接受、服务器登录、E3/E4 实现或训练、旧结果重跑、论文改动。没有把附件中的“执行顺序”转成自动运行授权，也没有将旧 E3 标成已解封。后续实施应按用户明确指定的扩展范围推进；论文写作仍关闭。

## 来源与定位

本地证据：两份 Downloads 方案（原文 hash 见 evidence.json）；项目提案；最新 STATE/DECISIONS/EXEC_PLAN；charter_v1/EXPERIMENT_HANDOFF.md 与 PACKAGE_VALIDATION.json；src/env/regimes.py、src/env/sumo_scenario.py、src/model/world_model.py、src/training/trainer.py；readiness.json 源码哈希表。

- [R1 AV2 官方数据、下载与许可说明](https://www.argoverse.org/av2.html)
- [R2 AV2 Motion Forecasting 用户指南](https://argoverse.github.io/user-guide/datasets/motion_forecasting.html)
- [R3 AV2 安装与下载指南](https://argoverse.github.io/user-guide/getting_started.html)
- [R4 AV2 官方 schema](https://raw.githubusercontent.com/argoverse/av2-api/main/src/av2/datasets/motion_forecasting/data_schema.py)
- [R5 ARROW 原论文 v3](https://arxiv.org/html/2603.11395v3)：原算法包含双库、片段拼接与 actor–critic；本项目只迁移部分机制。
- [R6 CBP 作者维护实现](https://raw.githubusercontent.com/shibhansh/loss-of-plasticity/main/lop/algos/gnt.py)：效用、成熟度、fractional accumulation 与 optimizer 维护需逐项对照，不能称精确复现。
- [R7 PyTorch 官方本地安装说明](https://docs.pytorch.org/get-started/locally/)
- [R8 Loss of plasticity in deep continual learning](https://www.nature.com/articles/s41586-024-07711-7)：支持问题与机制背景，不证明本驾驶实验必然出现塑性损失。

以上外部来源用于事实与机制核验。样本数、城市次序、参数、机器资源预算和修订建议属于本项目设计或本轮推算，不是官方推荐值或测得结果。
