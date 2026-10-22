# 恢复点：E3/E4 正式矩阵（长时运行）

> ## ✅ 2026-10-12 03:59 — E4 正式矩阵**已交付并通过全部核验**
>
> | 项 | 值 |
> |---|---|
> | 探针矩阵 | **5 seed × 600 行 / 60 cell = 300 cell**（81001 = 400 行备份恢复 + 200 行新评分） |
> | 报告 | `protocol_scale=true`、`writing_authorized=false`、**`freeze.source_tree_match=true`**、`probe_cells=300`、`D_m` 50 条 |
> | `delta_P` | 五 seed 逐 seed 值齐全；`seed_bundle_mean = -0.021553991068294164` |
> | 独立复算 | **PASS**（reported == recomputed，1e-9） |
> | 验收 | **PASS**，无问题；完成包 112 个产物 / 15 单元；6 图 6 表 |
> | 交付核验 | `.probe/_verify_delivery.py` → **PASS** |
>
> **交付过程中修掉的两个真实缺陷（都记账了）**：
> 1. **冻结驱动的笔误**（`run_formal.py:1150/1159` 在字典推导式 `if` 里引用作用域外的 `r`）——
>    按你 2026-10-10 的授权，用**内存内替换** `summarise_primary` 跑冻结驱动的 `main()` 产出报告；
>    磁盘文件未改，`source_tree_match` 保持 true。记账 `E4_USER_AUTHORISED_OPTION_A_IN_MEMORY_REPORT_FIX`。
> 2. **我的合并 bug**：暂存行合并写在 `if todo:` 内，而"全部已暂存"时 `todo` 为空 → 四个探针文件
>    仍为空、报告却声称 300 cell，而**复算与验收都照样 PASS**（它们只比对"存在的行"，发现不了
>    "缺失的行"）。是交付核验脚本逐文件数行数才抓到的。已修：无条件合并 + **完整性断言**
>    （每 seed 文件 cell 数必须等于单元记录承诺数，否则 rc=7 拒绝重写报告）。
>    记账 `E4_DELIVERED_AFTER_CATCHING_A_MERGE_BUG_THAT_LEFT_FOUR_MATRICES_EMPTY`。
>
> **包内已记录的注意事项**：报告由冻结代码路径 + 一个内存内替换的函数产出；2026-10-08 的
> 00:14–11:00 与 22:00–次日 期间有另一项目的 CARLA 测试共享 GPU，那些区间的**计时/成本数据不可
> 与串行单元比较**（10 h 快照逐条标注）；四个 seed 的探针矩阵是在多次续跑抹除后由冻结的
> `run_probe_matrix` 从既有检查点重建的（行是重算而非编造，81001 的 O2/A20 来自字节校验过的备份）。
>
> 下面的历史内容保留，供追溯事故与决策链。


**这份文件是给"几天后回到这台机器的人"（也包括下一次会话的 agent）看的。**
它只说怎么判断状态、怎么继续，不重复任何科学结论。

`writing_authorized = false`。停止时停在这里：`WAITING_FOR_USER_OPTIMIZATION`。

---

## 0. 一句话进度

> **2026-09-28 08:37 更新（本节以下为 09-26 快照，仍可读但已过时）**
> E4 训练 **3/15**（seed 81001 的 O1/O2/A20 全部训练完成；该 seed 的 history/behaviour
> 各 60 行已落盘；探针矩阵 **37/40 cell** 在跑）。实测 **≈18.1 h/单元、≈67.8 h/seed**，
> 其中**探针矩阵 ≈13.5 h/seed 此前未计入任何投影**，因此 **E4 预计约 2026-10-09 结束**
> （09-26 那次估的是 10-05~10-07）。进程健康：worker pid 43256 满核在算，
> `.research/pipeline_runner.log` 显示 runner 正在接管等待。
> **一个待你决定的问题**：seed 81001 的探针矩阵只有 40 cell（缺 20 个 O1 cell），
> 原因是 09-26 恢复补丁跳过了已评 cell 的 `probe_cells.append`；恢复约 4.5 h（不重训）。
> 证据与完整时间账见 `.research/progress_reports/2026-09-28T0837_narrative.md`。
> 每 10 h 自动快照已建立：`.research/progress_reports/`（由会话托管的后台 job 运行，
> 日志 `.research/progress_reporter_loop.log`）。
> 记账条目：`continual_driving_extensions/.research/DECISIONS.jsonl` 的
> `E4_PROGRESS_2026_09_28_AND_PROBE_COST_MEASURED` 与
> `E4_SEED_81001_PROBE_MATRIX_MISSING_O1_CELLS`。
>
> **2026-09-28 08:50 决定：用户回复"补跑，接受"** —— 补跑 seed 81001 缺失的 20 个 O1 probe
> cell，并接受约 2026-10-09 的时间线（不缩面板/探针）。已执行：
>
> * 补跑脚本 `.probe/_recover_probe_o1_81001.py`（幂等；只读已有检查点，走冻结驱动的
>   `run_probe_matrix`；同时修 `probe_seed_81001.json` / `probe_stats_seed_81001.json` /
>   `reports/formal_report.json` 的 `probe_statistics`+`probe_cells` / `reports/probe_statistics.json`，
>   并用驱动的 `write_completion_package` 重建完成包）。
> * 顺序：**必须在 E4 收尾之前**（`recompute_formal.py` 用 1e-9 比对 delta_P：一边来自
>   `probe_seed_*.json`，一边来自 `reports/formal_report.json`）。已接在
>   `.probe/_pipeline_runner.py` 里成为 `e4:probe-recovery` 一步。
> * 编排进程：**旧 runner（32412/57716）已停止**；补丁后的 runner 现在是本会话托管的
>   **后台 job**（08:53:38 接管 E4，adopting pids [43256, 52992]），日志
>   `.research/pipeline_runner.log`。重启前的 state 留存为
>   `.research/pipeline_runner_state.pre_probe_recovery.json`。
> * **重要（如实记录）**：`.probe/_spawn_detached.py`（cmd /c start）本次验证"启动后 30 s 活着"
>   但 3 分钟内**全部被回收**（runner 68020/59872、报告循环 54156 均已消失，日志无错误）；
>   `.probe/_spawn_persistent.py`（WMI）在本环境被拒（PermissionDenied 0x80041003，
>   见 `.research/spawn_wmi_durability_test.json`）。因此**只有会话托管的后台 job 是可靠的**，
>   会话被显式关闭时它们也会消失。**恢复方式**：
>   `python -u .probe/_pipeline_runner.py --poll-minutes 10`（会接管在跑的 worker；
>   worker 不在就自己起；随后依次做 补跑 → 收尾）与
>   `python -X utf8 .probe/_progress_reporter_loop.py --interval-hours 10 --first-delay-hours 10 --max-cycles 40`。
>   10 h 快照现在会显式打印 runner 是否在跑，缺人会"响"而不是静默。
> * 记账：`E4_PROBE_RECOVERY_AUTHORISED_AND_WIRED_BEFORE_CLOSEOUT`、
>   `E4_CLOSEOUT_AND_REPORTING_RUN_AS_SESSION_JOBS_DETACH_FAILED`。
>
> **因此：现在不要再手工跑 E4 收尾**——等 worker 结束后由 runner 依次做
> 补跑 → 复算 → 出图 → 验收；若在补跑前手工跑过收尾，补跑自己会把这三步重做。
>
> **2026-10-03 19:10 会话重启事故与续跑修复（最重要的一条）**：DSH 重启把**所有会话托管 job**
> 一起带走（E4 worker 43256、收尾 runner 35744/51464、10 h 记录循环、待发的汇报 job）——
> 正是上面那条限制。E4 停在 **19:00:38**，位置 **O1_81004 闭环面板 11/20 cell**。
>
> * **丢的是算力不是数据**：那 11 个 cell + 2 次 history 打分只存在于 worker 内存
>   （驱动在 seed 三个单元结束后才 flush `history_eval.json`/`behavior_eval.json`），
>   续跑会用同一冻结代码路径**重算**（≈**6.2 h**）。
> * **保住的**：O1_81004 训练（11 188.0 s）与四个检查点（单元记录在）、9 个已完成单元、
>   180+180 评估行、三个探针产物。
> * **修复**：`.probe/_pipeline_runner.py` 原先在"输出目录非空且无 E4 进程"时**拒绝启动**
>   （rc=2）——恰好就是重启后的处境。现在它把"有 `run.log` 且无 `formal_report.json`"
>   判为**中断运行并原地续跑**（state 记 `e4_resumed_interrupted_run=true`），其他非空情形仍拒绝。
>   实测：runner 日志 `resuming the interrupted E4 run in place` → `E4 started pid=41344 (resume)`；
>   驱动日志 `[freeze] source_tree match=True`、`[resume] loaded 180 history rows and 180 behaviour
>   rows`、`[unit A20_81001] record present; skipping training and finishing its evaluations`、
>   `[probe] seed 81001: 0 cells x 2 probes`。
> * **日志解码**：驱动日志现有**三段编码**（UTF-8 → 09-26 的 UTF-16BE → 本次续跑的 UTF-8），
>   `.probe/_progress_snapshot.py` 已按"首个 NUL 前 UTF-8、末个 NUL 前 UTF-16BE、之后 UTF-8"解码。
> * **恢复只需一条命令**：`python -u .probe/_pipeline_runner.py --poll-minutes 10`
>   （自动判断：接管在跑的 worker / 原地续跑中断的运行 / 全新启动；随后 补跑 → 收尾），
>   另加 `python -X utf8 .probe/_progress_reporter_loop.py --interval-hours 10 --first-delay-hours 10 --max-cycles 40`。
> * **时间影响**：交付从 10-09 夜推后到 **≈10-10 凌晨**，仍在已接受时间线内。
> * 记账：`E4_SESSION_RESTART_KILLED_JOBS_RUN_RESUMED_IN_PLACE`。
>
> **2026-10-06 04:09 GPU 崩溃与自动重试（第二条重要变更）**：worker **自己崩了**（不是会话重启，
> 报告循环当时还活着）：`RuntimeError: CUDA error: unknown error`，位置在
> `run_formal.py:955 → run_probe_matrix → probe_runner._score → evaluate_prediction_panel` 的
> ReLU 前向里，阶段是 **seed 81004 探针矩阵**（`O2 DualMemoryInspired age 12` 之后）。
> 崩溃后 `nvidia-smi` 显示卡健康（42 °C、无计算进程），最小 CUDA 测试（matmul+relu、conv+relu）
> 0.25 s 通过 → 属**瞬时**错误；该卡是 **WDDM + 接显示器**，桌面程序（ChatGPT/Edge）也在用 GPU。
>
> * **代价**：探针行只在矩阵结束时落盘 → seed 81004 已打分的 ~35 个 cell 丢失，**整块 60-cell 矩阵重跑**（≈12 h，其中 ≈5 h 是重做）。
> * **修复**：`.probe/_pipeline_runner.py` 现在把 worker 生命周期包在**有界重试**里
>   （`--max-e4-restarts`，默认 3）：worker 消失且无 `formal_report.json` → 记录本次尝试
>   （存活秒数、时间、驱动日志最后一条错误行，用 `last_driver_error()` 读混合编码日志）→ 60 s 后
>   **原地续跑**；启动 3 分钟内即死则只再试一次，避免配置错误空转数天。
>   实测：`resuming the interrupted E4 run in place` → `E4 started pid=61356 (resume)`；
>   驱动 `[resume] loaded 240 history rows and 240 behaviour rows`。
> * **时间影响**：交付 **≈2026-10-09 傍晚**（仍在已接受时间线内）。
> * **机器层面的可选动作（需你决定，我不擅自动你的机器）**：若该 CUDA 错误再犯，可在运行期间
>   关掉占 GPU 的桌面程序，或在 seed 81005 开始前重启一次。
> * 记账：`E4_WORKER_DIED_ON_CUDA_ERROR_RUNNER_NOW_RETRIES_AUTOMATICALLY`。
>
> **2026-10-06 07:20 发现：第二次续跑把四个探针文件全抹空了（最重要的一条）**
> `probe_seed_81001/81002/81003/81004.json` 现在都是 **110 字节 / 0 行**。
> **根因在冻结驱动里**：`probe_cells` 只记录本次尝试打分的 cell（`run_formal.py:936` 的 append
> 在被跳过时执行不到），而探针阶段**无条件覆盖写**文件（`:959`）；被跳过的 cell 就消失了。
>
> * **抢救到的**：seed 81001 的 **400 行真实 O2/A20 数据**（预演时留的前一份副本），
>   已另存 `.research/probe_backups/probe_seed_81001_20260928_real_400rows.json`
>   （sha256 `732a4b4d…`，400 行 / 40 cell 已核）。**夹具里那份 600 行的是合成数据，绝不可当数据用。**
> * **必须重算**：81001 的 20 个 O1 cell + 81002/81003/81004 各 60 = **200 个 cell（≈33–40 h）**。
> * **已建好并预演通过**：`.probe/_recover_probe_matrices.py`（逐 seed 算缺失 cell → 用驱动自己的
>   `run_probe_matrix` 补 → 合并不动原有行 → 重算 per-seed/pooled 统计 → 重写报告与探针统计 →
>   重建完成包；幂等）。预演：四个 seed 都到 600 行/60 cell、`originals_preserved=true`、
>   报告 `probe_cells=240`、`D_m` 含 O1+O2、完成包一致 → **PASS**。
> * **接线**：runner 的 `e4:probe-recovery` 步骤现在调用它（仍在收尾之前）；
>   `.probe/_recover_probe_o1_81001.py` 改成**转发薄壳**，这样**在跑的 runner 无需重启**也会执行正确补跑。
> * **我的操作失误（如实记录）**：为加载新路径我停了 runner —— 它是会话 job，**整棵进程树被回收，
>   连带杀掉它启动的 E4 驱动**（O1_81005 训练到 block 16/20，约 2.7 h 作废重训）；
>   第一次停止尝试的匹配模式还匹配到了自己的命令行，把自己也杀了（所以当时没有输出）。
>   教训已记账：**不要为换脚本而重启拥有驱动的 job，改用转发**；匹配进程必须排除自身。
> * **恢复**：runner 于 07:26:40 重启（job `pwsh-236`），驱动 pid 57048 续跑，O1_81005 重训中。
> * **交付**：**≈2026-10-10 下午**（由 200 个 cell 的补跑主导）。
> * **待你决定**：全部 200 个 cell 都补（默认，协议矩阵与其他 seed 一致）／授权对这四个 seed
>   **跳过 A20 探针 cell**（省 ≈15 h，但记录的矩阵会与 seed 81005 不同）。
> * 记账：`E4_RESUME_WIPED_FOUR_PROBE_FILES_RECOVERY_PLAN`、
>   `E4_GENERALISED_PROBE_RECOVERY_BUILT_REHEARSED_AND_WIRED`。
>
> **2026-10-10 用户授权方案 A（报告生成方式）**：E4 跑到终点时撞上**冻结代码的笔误**
> （`run_formal.py:1150/1159` 在字典推导式的 `if` 里引用作用域外的 `r`；同函数第 1132 行是正确写法）。
> 用户授权：**内存内**用修正副本替换 `summarise_primary`，跑冻结驱动的 `main()` 产出报告——
> **磁盘上的 `run_formal.py` 一字不改**，`source_tree_match` 保持 true。修复行为中性已被验证
> （全部 300 条 behaviour 行的机制键恰为 A/B/C/D，过滤器两种写法结果相同），且收尾的
> `recompute_formal.py` 会按 1e-9 独立复算。记账：`E4_USER_AUTHORISED_OPTION_A_IN_MEMORY_REPORT_FIX`。
>
> **当前自动链路（无需人工介入）**：
> 1. `.probe/_recover_probe_matrices.py --score-only` 正在把 **260 个 cell** 评分写入
>    `.research/probe_recovery_staging/`（每 4 个 cell 落盘一次，可续跑）；
> 2. `.probe/_handoff_after_scoring.py`（job `pwsh-360`）等评分进程退出后**自动启动收尾 runner**；
> 3. runner：矩阵完整但缺报告 → **finish 步骤**（`.probe/_finish_e4_report.py`，≈30–40 min）→
>    **泛化补跑**（合并暂存行、重算统计、修复报告与完成包）→ **收尾**（recompute → figures → validate）。
>
> **若会话再次中断**，恢复只需两条命令（顺序无关，runner 会自己判断）：
> `python -X utf8 .probe/_recover_probe_matrices.py --score-only`（若评分未完成）与
> `python -u .probe/_pipeline_runner.py --poll-minutes 10 --max-e4-restarts 3`（它会依次完成
> finish → 补跑 → 收尾），另加
> `python -X utf8 .probe/_progress_reporter_loop.py --interval-hours 10 --first-delay-hours 0 --max-cycles 40`
> 恢复 10 h 磁盘记录。
>
> **2026-10-07 用户决定**：① 补跑**全部 200 个 cell**、**串行**执行（方案 B，seed 81005 独占
> GPU，跑完再补）；② **不关 ChatGPT、不重启机器**（机器层面缓解被婉拒，崩溃风险自担）。
> 补跑脚本已加"**逐批落盘 + 可续跑**"（`--batch-cells` 默认 4，暂存 `.research/probe_recovery_staging/`），
> 预演两场景均 PASS（完整运行 / 中断后续跑只补剩余 59 个 cell）。runner 另修一处真实缺口：
> **E4 报告已存在时重启 runner 会直接进入 补跑 → 收尾**，不再落进"目录非空"的拒绝分支。
> 记账：`E4_USER_CHOSE_SERIAL_RECOVERY_ALL_200_CELLS_AND_STAGING_ADDED`、
> `E4_MACHINE_LEFT_AS_IS_DESKTOP_GPU_APPS_STAY_RISK_ACCEPTED`。
>
> **2026-09-28 09:10 补跑已预演通过**（`.probe/_rehearse_probe_recovery.py`，夹具
> `.research/fixtures/probe_recovery/`）：合并后 600 行、原有行逐字节未改、
> `reports/formal_report.json` 的 `probe_cells` 补到 20、`D_m` 同时给出 O1 与 O2、
> 完成包 `probe_cells=20`；崩溃窗口的自愈分支也预演过：复算 rc=0 **PASS** 且
> reported == recomputed（`delta_P = 0.043967338908052905`），出图 rc=0，
> 验收 rc=2 仅因夹具缺少正式产物（如实记录，非真问题）。保护已实测：worker 在跑时
> rc=3 拒绝且真产物不动（`.research/probe_recovery_81001.json` 仍未生成）。
> 重跑预演：`python -X utf8 .probe/_rehearse_probe_recovery.py --max-minutes 15 [--with-prior-closeout]`。

### 09-26 快照（原文：2026-09-26 17:20 实测）

E3 已全部完成（10/10 + 复算 + 验收 + 交接）。
**E4 正式矩阵：2/15 单元训练完成**（seed 81001 的 O1、O2），当前在补做 `O2_81001` 的评估
（pid 43256）。按实测成本外推，E4 **还要约 200–250 h**（8–10 天），
**预计 2026-10-05 ~ 10-07 结束**。

实测成本（每单元）：

| 阶段 | 实测 | 说明 |
|---|---|---|
| 采集 phase A | 595 s | 400 packets / 400,000 transitions |
| 训练 phase B | 10,958 s（3.04 h） | 20 blocks × 25 updates |
| history 评估 | 5 方法 × 5 检查点 | O1 的 20 个 cell 与闭环一起测 |
| **闭环行为面板** | **2,460 s/cell × 20 cell = 13.7 h** | 5 方法 × 4 个 age(4/8/12/20) |
| 探针矩阵 | 每 seed 一次 | 尚未跑到 |

**原冻结成本投影 105.8 h 偏低**：它把闭环面板按总量 46.4 h 摊算，而实测是**每单元 13.7 h**。
这条差异如实记在 `.research/DECISIONS.jsonl`（`E4_COST_ESTIMATE_CORRECTED_UPWARD`），
**没有**为了赶时间改协议、改面板或减少 age。

### 一个需要用户决定的取舍（我没有自行决定）

E4 的墙钟时间比预估长一倍以上，唯一的成本大头是闭环行为面板（每单元 13.7 h）。
**可以缩短它，但那是改协议**（减少 age、减少每个机制的初态数、或减少粒子数），
三者都会去掉协议要求的覆盖；冻结记录明确写了这些量不可因运行时间而改。
所以现在的默认选择是**按原样跑完**，把这个取舍交给你判断：
接受 10 月上旬完成，还是授权缩小行为面板（会改动科学覆盖面，需要你明确同意）。

### 一个技术观察（记录，不是缺陷）

训练只在**块边界**落检查点（`train_chain` 里 `age = block_idx + 1`），所以 **age 0 从来不存在**；
实际被测的 age 集合是 **4, 8, 12, 20**。驱动的 `probe_statistics` 用
`base_age, final_age = min(age_values), max(age_values)`，即主量 `D_m` 实际是
`C_{m,20} − C_{m,4}`；开发链的探针矩阵同样是 5/10/15/20，与冻结记录里的字面 age 列表
（含 0）不同。这条差异**不改变任何常数**，但审查者应当知道"age 0 基线"不存在。

E3 的最终数字与技术边界写在 `extensions/e3_av2_v1/results/RESULTS_FORMAL.md`（技术记录，
不是论文正文）。

### 2026-09-25 16:54 事故：E4 队列被杀，且暴露"恢复后不评估"缺陷（已修复）

队列在 `O2_81001` 的闭环行为面板跑到一半时被杀（与 09-24 09:19 同类：会话扰动整棵树被杀）。
两个单元的训练记录都已落盘，但驱动原来的写法是：

```python
if unit_path.exists() and not args.smoke:
    print(f"[unit {tag}] present; skipping"); continue
```

`continue` 跳过的不只是训练，还有**紧接着的 history 评估与闭环行为面板**，而且
`history_eval.json` / `behavior_eval.json` 是每个种子写一次、内容取自"本进程评过的单元"。
后果：重启后 O1/O2 两单元的行为数据会**永久缺失**（约 27 h 的测量），而它正是 E4 主对比
（`primary_pooled` A/C/D）的输入。

修复（只动驱动的记账，不动任何科学路径）：

1. 启动时读回已存在的 `history_eval.json` / `behavior_eval.json`，按
   `(seed, order, method, age)` 建索引——已评过的 cell 直接复用，不重算；
2. 单元循环遇到已存在的记录时改为**继续进入评估阶段**，而不是 `continue` 跳过。

实测验证：重启后日志打印
`[resume] loaded 20 history rows and 20 behaviour rows already scored`、
`[unit O1_81001] record present; skipping training and finishing its evaluations`，
O1 的 5 个方法直接复用（未重算），O2 的行为面板正在补做。
E4 扩展套件 **162 passed**。

**另一个发现（记录而非掩盖）**：E4 冻结记录的源文件清单里**没有** `scripts/run_formal.py`
（只有 12 个 `src/` 模块 + `scripts/run_dev_chain.py`），所以冻结自己的
`source_tree_match` 检查**看不见**正式驱动的改动；而冻结工具按设计**拒绝**在已有正式产物后
重新冻结 E4。因此驱动的摘要在 `results/formal_matrix/driver_identity.json` 里单独记录
（`driver_in_scope: false`），连同改动内容、未改动清单与验证方式。这条不属于科学改动，
但属于"用户应当知道的账目问题"。

### 2026-09-24 的第二个事故：断点续跑聚合缺陷（已修复、已记录）

10 个单元全部训练完成后，驱动在**跨单元聚合**处失败：
`PairingError: missing cell for seed=71001 ... checkpoint=M3`。
原因：单元循环的"已完成则跳过"分支**没有把该单元已落盘的行读回聚合列表**，所以重启后的
进程只聚合了它自己训练的 2 个单元。修复只动这一处（新增 `_resume_unit_rows`，读回该单元
自己的 CSV 与记录），并加了 3 项回归测试（`tests/test_formal_resume.py`，套件 191 passed）。

这件事**记为 revision 5**：`protocol_hash` 未变，10 个单元行文件里的
`protocol_hash/source_hash/split_hash` 逐行相同（无跨版本混用）；
旧记录归档为 `protocol/PROTOCOL_FREEZE.revision4.json`，
`previous_record_sha256 = 3d69ce5bfee10ef62c4556a2c09ca3bf88e070cecf46c1970e23a1a5b5556a4c`。
源树哈希因此由 `96d44a15…` 变为 `08b92ac4…`；**10 个单元的训练/评测本身没有重跑**，
聚合由独立复算逐项对齐（主终点 delta 0.0、每 seed max_abs_delta 0.0、FDE delta 1.9e−16、verdict PASS）。

### 谁在跑（一个进程，不是一个进程树）

`.probe/_pipeline_runner.py`（后台 job）按顺序做完整条链：

1. 校验源树哈希 == 冻结记录绑定的修订（**从冻结记录读取**，不写死常数；不一致就拒绝启动）；
2. 等 E3 跑完，期间每 10 min 往 `.research/e3_progress.jsonl` 写一条进度样本；
3. 若报告不存在则**先聚合**（10 个单元记录齐全才做，否则拒绝）；
4. 跑 E3 收尾三步（复算 → 出图 → 验收）；
5. 检查闸门：**10/10 单元 + `source_identity.json` = PASS + `PACKAGE_VALIDATION_FORMAL.json`
   + `independent_recomputation.json` = PASS 且逐项对齐**，缺一不启动 E4；
6. 写 E3 交接摘要 → 启动 E4（E4 输出目录非空或已有 E4 进程则拒绝启动）；
7. 等 E4 → 跑 E4 收尾 → 停止。

每一步都幂等、都记 return code 到 `.research/pipeline_runner_state.json`，
所以进程被杀后重启是**续跑**而不是重做。它不写任何正文、不改任何协议常数、不改写冻结记录。

### 2026-09-24 09:19 事件（必须知道）

E3 正式队列**在跑到 `forward…seed71005` 时整棵树被杀**（会话扰动；同一时刻两个 watcher job 也被杀）。
已完成的 8 个单元产物完好，重启是幂等的：训练日志**追加**写入（原记录保留），
已完成单元按 `unit_path.exists()` 跳过，只有被打断的那个单元重做。
实测记录：8 个单元用了 08-22 11:09 → 09-23 19:48；09:19 死亡时第 9 单元已训练约 1.8 h，
那部分算力**没有产出**，记录在案而不是被当成进度。

**教训（已写进工具）**：后台 job 里启动的"看门狗"会随 job 一起被杀——两次都是这样。
所以长活的工作必须放在**做那份工作的同一个进程里**，而不是另起一个监督进程；
`_run_progress_monitor.py` 另加了一条：空进程表要连续出现若干次才算"运行结束"，
否则一个早启动一秒的监视器会写下"0 个进程"然后自己退出（09:19 就是这么丢掉遥测的）。

---

## 1. 现在在跑什么

两个正式矩阵**串行**运行，同一时刻只占一张卡（`max_concurrent_training_units = 1`）：

| 顺序 | 实验 | 实际耗时 |
|---|---|---|
| 1 | **E3** 正式矩阵：5 seeds × 2 orders | 完成：训练 37.3 h + 评测/落盘 2.5 h，加两次中断重做与聚合，共约 43 h |
| 2 | **E4** 正式矩阵：5 seeds × {O1, O2, A20}（15 单元） | 进行中：实测约 16–19 h/单元 → **预计 200–250 h** |

E4 由 `.probe/_pipeline_runner.py` 负责收尾（E3 完成后由它启动 E4；**E4 已在跑时它改为
"接管并等待"，不再拒绝退出**——旧行为会让跑完的 E4 没人收尾）。
`.probe/_e34_series_supervisor.py` 保留为纯启动器，当前不使用。

---

## 2. 怎么判断当前状态（三步，都不写入任何结果）

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"

# (a) 还有没有正式进程在跑（这个探针已排除"匹配到自己"和包装进程）
& $py -X utf8 C:\Users\Sti\Desktop\E34\.probe\formal_processes.py

# (b) 进度（资源 + 已完成工作量）
Get-Content C:\Users\Sti\Desktop\E34\.research\e3_progress.jsonl -Tail 3

# (c) 交付物就绪度（每个实验各一份）
& $py -X utf8 continual_driving_extensions\extensions\e3_av2_v1\scripts\delivery_status.py
& $py -X utf8 continual_driving_extensions\extensions\e4_long_wm_v1\scripts\delivery_status.py
```

> (a) 请用这个脚本，**不要**手写一行 `psutil` 过滤：那种写法会把探测命令自己
> （命令行里同样含 `run_formal.py` 与 `--device`）算成第三个"正式进程"。
> 一个会把被检查对象数错的状态检查，在几天的运行里比没有更糟。

> **一个正式运行显示成两个 pid 是正常的。** 实测：E3 由
> `venv 里的 launcher`（几乎不耗 CPU、不读盘）+ `真正干活的 worker`（读盘、占满一个核）
> 组成，二者命令行相同，因此任何按命令行过滤的探针都会同时看到它们。
> 判断"是否在跑"应看 **worker 的 `read_bytes` / `cpu_user_s` 是否增长**，
> 而不是 pid 个数——两个 pid 不等于两个并行训练单元（护栏是 1）。

> **不要用 `--help` 之类的方式去"检查"这些脚本。**
> `.probe/_e34_series_supervisor.py` 与 `_run_progress_monitor.py` **没有参数解析器**：
> 传入任何参数都会直接开始执行主循环。本轮就是这样意外起了第二个监督器
> （120 s 超时后被回收，未造成并发启动）。要检查语法用 `python -m py_compile <脚本>`；
> 要检查行为，就正式启动它并看日志。

补充证据：

| 文件 | 内容 |
|---|---|
| `extensions/e3_av2_v1/results/formal_matrix/run.log` | E3 驱动日志（**UTF-16LE**，用 `Get-Content` 读，别用只认 UTF-8 的解析器） |
| `extensions/e3_av2_v1/results/formal_matrix/throughput_accounting.json` | 实测吞吐、每次更新的成本拆分、两处已更正的估算 |
| `extensions/e3_av2_v1/results/formal_matrix/audit_in_flight.json` | 运行中机制审计（面板只加载一次、四城预热、进度为真） |
| `.research/series_supervisor.log` | 串行监督器的轮询记录 |
| `.research/PIPELINE_STATUS.json` | 当时的操作快照（**会过时**，以 (a)(b)(c) 为准） |

**判断"卡住"还是"在算"**：看 `e3_progress.jsonl` 里 `read_bytes` 和 `cpu_user_s` 是否还在增长。
E3 是 CPU/预处理主导（每次更新 2.08 s = 磁盘 0.37 + 预处理 0.93 + GPU 约 0.78），
所以"日志很久没新行"是正常的——驱动只在阶段边界打印。

---

## 3. 如果会话结束、进程全死了，怎么接着跑

**重要事实（实测）**：E3 训练进程、串行监督器、进度监视器**同时挂在本次会话的进程树上**
（`powershell ← node ← python`）。会话一结束，三个一起消失，**不会自己续跑**。
但已完成的产物都在磁盘上，重启是幂等且安全的：

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"
$e3 = "C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e3_av2_v1"

# (1) 先看已经完成了几个单元（每个单元一个 json + 一个 csv）
Get-ChildItem "$e3\results\formal_matrix\units" -File -ErrorAction SilentlyContinue |
    Select-Object Name

# (2) 重启 E3：脚本会跳过已完成单元，重新做当前未完成的那个
& $py -u "$e3\scripts\run_formal.py" --device cuda --out "$e3\results\formal_matrix" *> "$e3\results\formal_matrix\run.log"

# (3) 重启进度监视器（追加写，不破坏已有样本）
& $py -u C:\Users\Sti\Desktop\E34\.probe\_run_progress_monitor.py --marker e3_av2_v1 `
     --interval 900 --out C:\Users\Sti\Desktop\E34\.research\e3_progress.jsonl `
     --out-dir "$e3\results\formal_matrix" *> C:\Users\Sti\Desktop\E34\.research\e3_progress.log

# (4) 重启 E3→E4 串行监督器（E3 报告存在、无 E3 进程、**且 E3 收尾验收文件已写出**时才启动 E4）
& $py -u C:\Users\Sti\Desktop\E34\.probe\_e34_series_supervisor.py *> C:\Users\Sti\Desktop\E34\.research\series_supervisor.log
```

> 监督器的启动闸门是 **三个条件同时成立**：`reports/formal_report.json` 存在、
> 没有活着的 E3 正式进程、`PACKAGE_VALIDATION_FORMAL.json` 存在（收尾序列最后写的就是它）。
> 缺第三个时它在日志里打印 `closeout=False` 并继续等——这是**故意的**：
> 只看"报告存在"会让 E4 在 E3 复算/验收还没做完时就开跑，正是要求里禁止的顺序。
> 如果收尾是手工做的，那就必须留下 `PACKAGE_VALIDATION_FORMAL.json` 才能放行。

**(2) 的唯一代价窗口**：如果一个单元在"训练完成、单元 json 尚未写入"之间被打断，
重启会**重做该单元的训练**（最多约 8.7 h）。单元 json 一旦写入，该单元永久跳过。
这是已知取舍：正式记录无法从半截状态可靠恢复，而用真实产物续跑比重建状态更安全。
检查点用 `os.replace` 原子写入，重启覆盖同名文件不会留下半个文件。

**恢复安全性已核验**：单元跳过守卫（`unit_path.exists()`）、报告覆盖守卫
（`reports/` 非空即拒绝）、检查点原子替换、单元间内存清理（`del methods, report`）都在。

---

## 4. 实验跑完后怎么收尾（一条命令）

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"
& $py -X utf8 C:\Users\Sti\Desktop\E34\.probe\_run_post_experiment.py
```

它按 E3 → E4 顺序执行，每个实验三步：**独立复算 → 出表出图 → 交付验收**，
每步的退出码都记进 `.research/post_experiment_state.json`，**某一步失败不会中断其余步骤**
（失败必须看得见，不能致命）。这条流程已在完整规模的合成夹具上预演过，三步 rc=0。

若只想做一个实验：`--only e3` 或 `--only e4`。

---

## 5. 交付物在哪

| 实验 | 结果 | 交接 | 验收 |
|---|---|---|---|
| E3 | `extensions/e3_av2_v1/results/RESULTS_FORMAL.md` | `.../EXPERIMENT_HANDOFF_FORMAL.md` | `.../formal_matrix/PACKAGE_VALIDATION_FORMAL.json` |
| E4 | `extensions/e4_long_wm_v1/results/RESULTS_FORMAL.md` | `.../EXPERIMENT_HANDOFF_FORMAL.md` | `.../formal_matrix/PACKAGE_VALIDATION_FORMAL.json` |

`RESULTS_FORMAL.md` 里标着"留待填"的小节就是收尾脚本跑完后要补的数字位置。
两份 `*_FORMAL.md` 都是技术记录，**不是论文正文**；不存在 Discussion 或摘要。

---

## 6. 若要重跑（正常情况下不要）

**不要**在已有输出的目录上重跑：驱动会拒绝覆盖（`reports/` 已存在即退出），
单元文件存在也会跳过。重跑必须换 `--out` 目录，并记录为独立 attempt——
协议禁止用重跑替换较差的结果。

冻结记录**永不改写**；`publish`/写作开关保持关闭。

---

## 7. 已知的、需要人判断的事项

1. **E3 源树哈希曾与冻结记录不一致**（`a89944df…` vs `03969903…`）——**已关闭**：
   差异文件 `scripts/run_preformal.py` 经 AST 依赖图判定**在正式路径上**（旧判定的
   A 类结论是错的，它只解析了 `ImportFrom.module` 而丢掉了被导入的名字），
   因此整条链在**统一源码版本**下重做：新的 canonical 源树
   `96d44a15…`（20 个文件）、重新 preformal（PASS）、重新冻结、重新启动正式矩阵。
   先前那次尝试的 3 个单元被移入
   `formal_matrix_invalidated_by_source_revision/` **只读归档，永不参与任何科学估计**。
   细节见 `protocol/CANONICAL_SOURCE_SNAPSHOT.json`、`protocol/source_delta_classification.json`、
   `.research/DECISIONS.jsonl`。
2. **E4 冻结修订 4**：机制 B 的分析角色（不进入主 pooled 指标）、
   探针 CUDA 生成器缺陷修复、闭环评估规模（实测规划器代价所限）。
   全部记录在 `protocol/PROTOCOL_FREEZE.json` 的 `revision` 块与
   `results/EXPERIMENT_HANDOFF_FORMAL.md`。
3. **闭环行为是小样本读数**（每机制 10 个初态，协议写的是 60）。
4. 运行中我**没有**修改环境、模型、训练流、`rho`、buffer、probe、block 数，
   也没有为缩短时间重构训练实现。成本与取舍逐条记在
   `throughput_accounting.json` 与 `runs/formal_cost_projection.json`。
