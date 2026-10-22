# E3/E4 接手核验报告：文档、本机环境与数据来源

**核验日期：** 2026-09-20（本机时间 10:25–11:10 +08:00）
**核验性质：** 只读侦察与连通性检查。**未安装任何依赖、未下载任何数据、未启动任何实验流程。**
**核验对象：** `E3_Argoverse2_Continual_Prediction_Protocol.md`、`E4_Long_Horizon_WM_Retention_and_Plasticity_Protocol.md`、`E3_E4_Test_Machine_Engineering_Handoff.md`
**对应交接条款：** §4（目标机首次接手检查）、§3（仅凭三份文件接手的工程路径）、§7（接手阶段放行条件）

---

## 0. 结论摘要

| 核验项 | 结果 |
|---|---|
| 三份文档完整性 | ✅ 两份协议 SHA256 与交接附录 A.1 **逐位一致** |
| 内嵌参考源码包 | ✅ ZIP SHA256 一致，34 个成员，**33/33 文件哈希全部通过** |
| 交接引用的基线常量 | ✅ 与源码实际取值一致（见 §5） |
| 数据来源链接 | ✅ 16 个 URL 全部 HTTP 200 且内容标题正确 |
| AV2 数据可获取性 | ✅ S3 匿名访问确认可用，**已实测精确载荷** |
| 本机硬件 | ✅ 满足协议假设：RTX 4090 24 GB / 32 GB RAM |
| 本机软件 | ❌ **未就绪**：PyTorch、AV2 API、SUMO 全部缺失 |
| 磁盘容量 | ⚠️ 仅 C: 可用（1.35 TB）；**D: 55.5 GB 不足以承载 AV2** |
| 机器是否可立即开工 | ❌ **否** — 必须先建环境、装 SUMO、选数据盘 |

**一句话：设计与资料交接是干净的、可验证的；本机算力达标；但软件栈尚为空，且当前 D: 盘容量不足以承载 E3 数据。**

---

## 1. 文档与参考资产核验（交接附录 A）

### 1.1 两份协议哈希

| 文件 | 附录 A.1 声明 | 实测 | 结果 |
|---|---|---|---|
| `E3_Argoverse2_Continual_Prediction_Protocol.md` | `fe725ba0…02b33` | `fe725ba0…02b33` | ✅ 一致 |
| `E4_Long_Horizon_WM_Retention_and_Plasticity_Protocol.md` | `6abd3827…1213e` | `6abd3827…1213e` | ✅ 一致 |

两份协议与交接方编写时所依据的版本完全相同，不存在传输截断或版本混用。

### 1.2 内嵌参考源码 ZIP（附录 B）

按交接 A.2 的契约重新实现校验（**只读校验，不落盘**）：

```
archive blocks found : 1            （必须恰好 1 个，通过）
decoded archive bytes: 68,787       （声明 68,787，通过）
ZIP SHA256 match     : PASS
  expected a9dde8e8e5e8b35af5aaaa8658d349cc0965b656ac2ca7d21ae296bc04bea0b8
  actual   a9dde8e8e5e8b35af5aaaa8658d349cc0965b656ac2ca7d21ae296bc04bea0b8
archive members      : 34
duplicate paths      : none (PASS)
unsafe paths         : none (PASS)
manifest membership  : PASS
per-file SHA256      : 33/33 files verified -> ALL PASS
contents: config 9 | src 22 | requirements.txt 1 | REFERENCE_README.md 1 | manifest 1
```

**附录未被上传界面截断**，E4 可以基于包内真实场景定义扩展 C/D/P，不需要用猜测道路替代。

### 1.3 编码注意（影响 E4 源码阅读）

`src/env/regimes.py`、`src/model/planner.py`、`src/env/sumo_scenario.py` 均为 **UTF-8**（`gbk`/`cp1252` 解码失败），其中含中文注释。
在 Windows 控制台直接打印会出现乱码——这是**控制台代码页问题，不是文件损坏**。Python 正常读取无碍；如需在终端查看中文注释，先设 `PYTHONIOENCODING=utf-8`。

---

## 2. 本机硬件环境

| 项目 | 实测值 | 与协议假设对照 |
|---|---|---|
| 主机名 | `DESKTOP-DVQ7EEU` | — |
| 操作系统 | Windows NT 10.0.26200.0（64 位） | 与来源机同为 Windows |
| CPU | AMD Ryzen 7 9800X3D 8-Core，16 逻辑处理器，4.69 GHz | 远端来源机为 RTX 3060 Laptop，本机明显更强 |
| 内存 | 提交上限 67.8 GB，已提交 57.4 GB，**可用约 25.3 GB** | 满足 |
| **GPU** | **NVIDIA GeForce RTX 4090** | ✅ **与协议"RTX 4090、24 GB"一致** |
| 显存 | 总计 24,564 MiB，空闲 22,423 MiB，占用 1,716 MiB | 空闲充足 |
| 计算能力 | 8.9（sm_89, Ada） | — |
| 驱动 | 591.86，驱动支持至 CUDA 13.1 | — |
| 本机 CUDA 工具包 | v11.8、v12.9 | 非 PyTorch 运行必需 |
| GPU 占用进程 | 仅桌面程序（explorer、Edge、MATLAB 等），**无训练进程** | 无重复启动风险 |
| 系统运行时长 | 44.0 小时 | — |

**注意（交接 §4 明确要求）：** 目前**只验证了 `nvidia-smi` 可应答，尚未完成真实 CUDA 张量计算验证**，因为本机没有任何框架可调用。协议与交接均禁止把 `nvidia-smi` 单独当作 CUDA 检查通过。该项**待装 PyTorch 后补做**。

---

## 3. 磁盘容量

| 卷 | 空闲 | 已用（目录遍历实测） |
|---|---|---|
| **C:** | **1,352.3 GB** | 616.4 GB |
| **D:** | **55.5 GB** | 1,790.3 GB |

**裁定：**

- 交接 §4 要求"磁盘下限至少保留 15 GB，并按下一单元预计写入量留更大余量"。C: 充裕，D: 处于临界。
- **D: 仅 55.5 GB，小于 E3 的 train+val 载荷本身（56.8 GB）**，无法作为唯一数据盘。
- **结论：E3 数据根目录应落在 C:**（或另接数据盘）。D: 可用于代码、配置与轻量产物。
- 再次强调（交接 §4）：E3 的 100 MB 与 E4 的 4 MB 只是 **replay 数组预算**，不是系统存储需求。完整 checkpoint、预处理缓存、评价缓存与失败尝试另计，不得删原始证据腾空间。

> 说明：本机 WMI/CIM 通道（`Get-Volume`、`Get-PhysicalDisk`、`Win32_LogicalDisk`、`fsutil`）在当前会话被策略拒绝，故空闲空间改用 `dir` 的 bytes-free 读取，已用空间用目录遍历估算。**未能读取物理盘型号与介质类型（SSD/HDD）**，若对吞吐重要需另行确认。

---

## 4. 本机软件环境

### 4.1 已具备

| 组件 | 版本 / 路径 |
|---|---|
| Python（默认） | **3.12.7**，Anaconda base：`C:\ProgramData\Anaconda3\python.exe` |
| Python（另一处） | `C:\Python314\python.exe`（`py -V:3.14`，只有 pip） |
| conda / pip | conda 24.9.2 / pip 25.3 |
| NumPy | 1.26.4 |
| pandas | 2.2.2 |
| **pyarrow** | **16.1.0**（E3 读 Parquet 必需，已具备） |
| SciPy | 1.13.1 |
| matplotlib | 3.9.2 |
| scikit-learn | 1.5.1 |
| numba | 0.60.0 |
| PyYAML | 6.0.1 |
| tqdm / psutil | 4.65.2 / 5.9.0 |
| git | `C:\Program Files\Git\cmd\git.exe` |
| nvcc | CUDA v11.8 |
| tar | `C:\WINDOWS\system32\tar.exe` |

conda 虚拟环境列表为**空**（只有 base）。

### 4.2 缺失且属于阻塞项

| 组件 | 状态 | 影响 |
|---|---|---|
| **torch / torchvision** | ❌ **未安装** | **E3 与 E4 均无法开始** |
| **av2**（AV2 API） | ❌ 未安装 | E3 场景与地图读取 |
| **SUMO**（含 sumo 可执行文件） | ❌ **未安装**，未找到任何安装目录 | **E4 无法运行**；基线为 SUMO 1.27.1 |
| **traci / sumolib** | ❌ 未安装 | E4 与 SUMO 的接口 |
| s5cmd / aws / rclone | ❌ 未安装 | AV2 批量下载（可用 Python 替代，见 §5.4） |
| tensorboard | ❌ 未安装 | 训练曲线（可选） |
| cmake | ❌ 未安装 | 源码构建（按需） |

### 4.3 可安装性已确认

在**只读 dry-run、未安装任何东西**的前提下，已确认 PyTorch 可解析：

```
index: https://download.pytorch.org/whl/cu124
resolved: torch-2.6.0+cu124-cp312-cp312-win_amd64.whl
```

即 **torch 2.6.0 + CUDA 12.4 + Python 3.12 的组合在本机可用**。

**另一个必须记录的事实：** base 环境的 site-packages **不可写**，pip 会回落到用户目录安装（`Defaulting to user installation because normal site-packages is not writeable`）。交接 §4 要求"优先目标机稳定环境，另建 E3/E4 环境"，因此**必须新建独立 venv/conda 环境**，不得污染 Anaconda base。

### 4.4 环境与沙箱约束（已随策略变更解除）

侦察期间发现过一个**曾影响开工的约束，现已解除**，如实记录以备复核：

| 能力 | workspace-write 策略下 | danger-full-access 策略下 | 对项目的影响 |
|---|---|---|---|
| `mp.Queue`（命名管道） | ❌ PermissionError WinError 5 | ✅ `exitcode=0` | 曾会**打断 `DataLoader(num_workers>0)`** |
| `mp.Pool` | ❌ PermissionError | ✅ `map=[1,4,9,16]` | 曾会打断多进程数据加载 |
| `pip install` | ❌ 崩溃于临时目录写入 | ✅ 正常 | 曾**完全无法装依赖** |
| `subprocess.PIPE` | ✅ | ✅ | — |
| `multiprocessing.shared_memory` | ✅ | ✅ | — |
| 回环 TCP `127.0.0.1` | ✅ | ✅ | **SUMO TraCI 走 TCP，不受影响** |
| WMI / CIM 查询 | ❌ | ❌（未复测） | 仅影响部分盘点命令 |

**判定：这些是沙箱策略产物，不是本机缺陷。** 当前策略下多进程与安装均已恢复正常，E3/E4 可按常规 PyTorch 方式实现。**但若日后会话回落到受限策略，`DataLoader(num_workers>0)` 与依赖安装会再次失败**——排查时应优先怀疑策略而非环境。

---

## 5. 数据来源链接连通性核验

### 5.1 核验方法

不只做 DNS/TCP 探测，而是对每个 URL 发起**真实 HTTPS 请求**，并校验响应体中的预期关键词与页面标题，避免把"200 OK"误当"文档确实是该文档"。

### 5.2 全部通过（16/16）

**E3 / Argoverse（8 项）**

| 引用 | URL | 状态 | 内容校验 |
|---|---|---|---|
| E3 [R1] AV2 官方数据页 | `argoverse.org/av2.html` | 200 | 标题 `Argoverse 2` ✅ |
| E3 [R2] MF 用户指南 | `argoverse.github.io/.../motion_forecasting.html` | 200 | 含 forecasting ✅ |
| E3 [R3] API schema 源码 | `raw.githubusercontent.com/.../data_schema.py` | 200 | 含 `focal_track_id` ✅ |
| E3 [R4] 安装与 S3 下载 | `argoverse.github.io/.../getting_started.html` | 200 | 含 s5cmd ✅ |
| E3 [R5] 城市代码 | `raw.githubusercontent.com/.../utm.py` | 200 | 含 `DTW` ✅ |
| E3 [R6] 使用条款 | `argoverse.org/about.html` | 200 | 含 terms ✅ |
| E3 [R7] AV2 论文 | `arxiv.org/abs/2301.00493` | 200 | 标题正确 ✅ |
| av2-api 仓库 | `github.com/argoverse/av2-api` | 200 | — ✅ |

**E4 / 文献与代码（7 项）**

| 引用 | URL | 状态 | 内容校验 |
|---|---|---|---|
| E4 [R1] ARROW v3 | `arxiv.org/html/2603.11395v3` | 200 | 标题 **`ARROW: Augmented Replay for RObust World models`** ✅ |
| E4 [R2] Nature LoP | `nature.com/articles/s41586-024-07711-7` | 200 | 标题 **`Loss of plasticity in deep continual learning`** ✅ |
| E4 [R3] 作者实现 | `github.com/shibhansh/loss-of-plasticity` | 200 | ✅ |
| E4 [R3] `gnt.py` | `raw.githubusercontent.com/.../lop/algos/gnt.py` | 200 | 含 `class` ✅ |
| E4 [R4] ReDo | `proceedings.mlr.press/v202/sokar23a.html` | 200 | 标题 **`The Dormant Neuron Phenomenon in Deep RL`** ✅ |
| E4 [R5] DreamerV3 | `github.com/danijar/dreamerv3` | 200 | ✅ |
| E4 [R6] SUMO TraCI | `sumo.dlr.de/docs/TraCI/Change_Vehicle_State.html` | 200 | 含 change lane ✅ |

**关于 ARROW 的 arXiv 编号：** `2603.11395v3` 形如未来日期，起初可疑，已实际抓取页面确认标题确为 ARROW 论文，**引用有效**。但其编号体系异常，若要在论文中正式引用，建议核对其最终发表出处。

### 5.3 协议关键事实交叉核验

已就协议中几处**容易出错或曾被修正**的论断做独立复核：

| 协议论断 | 核验结果 |
|---|---|
| AV2 MF 约 25 万场景、11 s、10 Hz、6 城 | ✅ 官网确认 250,000 场景、11 s、763 小时、2,110 km、6 城 |
| 城市代码含 **DTW** 而非 DET | ✅ `utm.py` 中 `DTW = Detroit`，六城齐全（ATX/DTW/MIA/PAO/PIT/WDC） |
| schema 含 `scenario_id`/`focal_track_id`/`city_name` | ✅ 全部存在 |
| **`map_id`/`slice_id` 为可选内部字段，不可凭空制造** | ✅ 源码确为 `Optional[int]` / `Optional[str]`，注释即 "used for internal bookkeeping" |
| **测试标注已向社区开放** | ✅ 官网原文确认，且两个标注文件实际存在（见 §5.4） |
| `SCORED_TRACK` / `FOCAL_TRACK` 官方语义 | ✅ 源码枚举与语义一致 |
| 官网列出的 MF 压缩包合计约 **58 GB** | ✅ 官网原文 "total 58 GB"；实测三个 tar 合计 61.69 GB |
| AV2 数据 CC BY-NC-SA 4.0 / API MIT | ✅ 官网确认，两者许可不同 |

> **一处需要写清楚的细节：** 协议 §2.1 称"官网列出的 Motion Forecasting 压缩包合计约 58 GB"。该数字指的正是**三个 tar 归档**（train.tar + val.tar + test.tar = 61.69 GB，官网取其整为 58 GB）。若按 **train+val 的逐场景 Parquet 文件**下载，实测为 **56.78 GB**。E3 只需要 train 与 val，协议范围正确。

### 5.4 AV2 数据获取：实测载荷与替代路径

**S3 匿名访问已确认可用**（无需凭据，等价于 `--no-sign-request`）：

```
s3://argoverse/  ->  assets/  datasets/  tasks/
datasets/av2/motion-forecasting/  ->  train/  val/  test/
```

**实测精确载荷（完整分页扫描，无截断）：**

| 路径 | 对象数 | 字节数 |
|---|---|---|
| `motion-forecasting/train/` | 399,816 | **50.46 GB** |
| `motion-forecasting/val/` | 49,976 | **6.31 GB** |
| `motion-forecasting/test/` | 49,968 | 4.40 GB |
| **train + val（E3 实际范围）** | **449,792** | **56.78 GB** |
| 三者合计 | 499,760 | 61.17 GB |

**发现一条协议中未提及、但明显更省事的下载路径：** 官方另提供**整包 tar**，且逐场景 Parquet 之外还有归档形式：

| 对象 | 大小 | HTTP |
|---|---|---|
| `tars/motion-forecasting/train.tar` | **50.874 GB** | 200 |
| `tars/motion-forecasting/val.tar` | **6.365 GB** | 200 |
| `tars/motion-forecasting/test.tar` | 4.447 GB | 200 |
| `motion-forecasting/av2_mf_focal_test_annotations.parquet` | 26 MB | 200 |
| `motion-forecasting/av2_mf_multi_test_annotations.parquet` | 96 MB | 200 |

**建议：** 下载 **train.tar + val.tar（57.24 GB）** 后本地解包，而非拉取 449,792 个小文件。理由是 44 万个小文件的 HTTPS 往返开销与失败重试成本远高于两个大文件，且官方 Getting Started 亦推荐按归档下载。
两个 test 标注 Parquet 文件**确实存在**，与协议"公开可得但不使用"的立场一致——**E3 默认仍不下载 test**。

**吞吐实测：** S3 范围请求测得 **2.6 MB/s 与 6.5 MB/s**（两次差异较大，按可变处理）。据此外推 57.24 GB 约需 **2.4–6.2 小时**。开工前应按此预留窗口。

**许可提醒（协议 §2.2、交接 §5.1）：** 数据为 CC BY-NC-SA 4.0，API 代码为 MIT，**两者不可混用**。核验过程仅做匿名读取，**未接受任何额外许可、未商用判断、未镜像上传**。若下载前需用户作额外许可同意，应单独提出该项。

---

## 6. 交接引用的 E4 基线常量：与源码一致性

交接 §6.1/§6.2 列出的基线值，已在**校验通过的**参考源码中逐条确认：

| 交接声明 | 源码证据 | 结果 |
|---|---|---|
| A 机制 `gain=1.2`、B `=0`、`headway_gain=0.5` | `regimes.py`: `"A": RegimeParams(yield_gain=1.2, headway_gain=0.5)`、`"B": (yield_gain=0.0, ...)` | ✅ |
| follow 式 `0.5*(headway−(1.6v+4))` | `follow = p.headway_gain * (headway_to_front - _desired_headway(speed))`；`_desired_headway → 1.6*speed + 4.0` | ✅ |
| yield zone `2v+6` | `_yield_zone_m → 2.0*speed + 6.0` | ✅ |
| yield 式 `−gain*intent*(1−g/zone)` | `yield_term = -p.yield_gain * ego_merge_intent * (1.0 - gap_to_ego / _yield_zone_m(speed))` | ✅ |
| 触发条件 `intent>0.5 且 g<zone` | 源码一致 | ✅ |
| `lane_change_mode = 256` | `src/config.py:22`、`E1_61001.json:11`、`LC_BIT_AVOID_COLLISION = 1<<8` | ✅ |
| `dt = 0.2` | `src/config.py:17`、sumocfg `step-length=0.2` | ✅ |
| `max_episode_steps = 150` | `E1_61001.json:7` | ✅ |
| gap 符号 `gap_trail=x_ego−x_trail`、`gap_lead=x_lead−x_ego` | `collection_policy` 注释与实现一致 | ✅ |
| 采集策略可用 | `toy_env.collection_policy` 已确认存在且只依赖当前+过去可见信息 | ✅ |
| 候选计划共 **20** 个（非 7） | `planner._build_profiles` 遍历 `cfg.accel_set` 并对 `(0.0, 0.5)` 二段组合——**是二段剖面结构**，与"7 恒加速度+9 等待+4 巡航"的叙述形式不同 | ⚠️ 见下 |
| `vmax = 25` | `toy_env.py:31 VMAX = 25.0`；`world_model.py` 默认 `vmax=25.0`。**但** SUMO `vType maxSpeed="30.0"` | ⚠️ 见下 |

**两处需在开发收束时澄清（不等于错误）：**

1. **候选计划**：`planner.py` 是按 `(a1, a2, comfort)` 构造的**分段（二段）剖面**，通过 `accel_set × (0.0, 0.5)` 组合生成，`n_candidates=7` 只是基础加速度数量。交接已正确警告"不能误裁成 7"；按源码，**候选总数需由实际 `accel_set` 长度计算确认**，建议在 `regime_registry.json`/`DECISIONS` 中记录实测值，而不是照抄 20。
2. **`vmax=25` vs SUMO `maxSpeed=30`**：25 m/s 是**世界模型/自车运动学**约束，SUMO 车辆类型上限是 30 m/s。两者是两个层面，不冲突，但 E4 §5.6 要求审计"请求/实际执行偏差"，此处正是需要写清的地方。

此外已确认：`collision.action = "remove"`，`random=false, seed=0`（确定性）。

---

## 7. 缺口清单与开工前必须完成的事项

| # | 事项 | 依据 | 阻塞级别 |
|---|---|---|---|
| 1 | **新建 E3/E4 独立 Python 环境**（base site-packages 不可写，禁止污染 base） | 交接 §4 | 阻塞 |
| 2 | **安装 PyTorch**（已确认 `torch 2.6.0+cu124` 可用） | 交接 §4 | 阻塞 |
| 3 | **补做真实 CUDA 张量计算验证**（不能用 `nvidia-smi` 代替） | 交接 §4 | 阻塞 |
| 4 | 安装 **av2** API，并锁定 pyarrow/numpy 兼容版本 | E3 §2.2 | 阻塞（E3） |
| 5 | 安装 **SUMO**；与基线 1.27.1 比对版本差并做 A/B 局部回归 | 交接 §4、E4 [R6] | 阻塞（E4） |
| 6 | 安装 **traci / sumolib** | E4 §2.1 | 阻塞（E4） |
| 7 | **确定数据根目录到 C:**（D: 55.5 GB 装不下 56.8 GB 载荷） | 交接 §4 | 阻塞（E3） |
| 8 | 解包参考包到 `reference/charter_v1/` 并二次校验哈希 | 交接 §3 | 高 |
| 9 | 确认物理盘介质类型（SSD/HDD）与预期吞吐 | 交接 §4 | 中 |
| 10 | 澄清候选计划实际数量、`vmax` 双层面语义并记录 DECISIONS | 交接 §6.1 | 中 |
| 11 | 预留 2.4–6.2 小时 AV2 下载窗口；决定 tar 解包方案 | 本报告 §5.4 | 中 |
| 12 | 建立 `.research/{WORKFLOW_CONTROL.json,STATE.json,EXEC_PLAN.md,DECISIONS.jsonl}` | 交接 §3、§9 | 中 |

**本报告未做的事（明确边界）：** 未安装依赖、未下载数据、未解包参考资产、未创建实验工程目录、未启动任何实验、未接受任何数据许可。以上均待用户明确启动执行后进行。

---

## 8. 证据文件

| 文件 | 内容 |
|---|---|
| `.research/machine_inventory.json` | 机器盘点主记录（交接 §4 要求产物） |
| `.probe/_tmp_envcheck.json` | Python 与包版本原始结果 |
| `.probe/_tmp_links.json` | 16 个 URL 的 HTTP 状态、标题、内容校验 |
| `.probe/_tmp_links_deep.json` | 文档标题深度核验 + S3 前缀扫描 |
| `.probe/_tmp_s3_inventory.json` | AV2 完整载荷扫描（对象数、字节数） |
| `.probe/_tmp_s3_bulk.json` | tar 归档与标注文件 HEAD 结果、吞吐实测 |
| `.probe/_tmp_sandbox_probe.json` | 沙箱能力探测（多进程/共享内存/TCP/临时目录） |
| `.probe/_tmp_mp_probe.json` | 多进程复测（策略变更后） |
| `.probe/_tmp_refzip.py` | 参考包只读校验脚本（可复跑） |
| `.probe/_tmp_refconsts.py` | 基线常量与源码一致性核验脚本 |
