# E3/E4 工程契约（共享基础设施）

**版本：** E34-CONTRACT-v1.0｜**日期：** 2026-09-20
**性质：** 工程接口约定，不是研究设计。研究设计以两份协议为准。

本文件固定 E3 与 E4 共用的路径、解释器、种子、状态与产物约定，避免两个扩展各自硬编码。
来源优先级（交接 §2.2）：用户最新指示 > 交接文档 > 两份协议 > 源码旧默认值。

---

## 1. 解释器与环境

| 项目 | 值 |
|---|---|
| **唯一解释器** | `C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe` |
| Python | 3.12.7（venv，非 base Anaconda） |
| 依赖锁 | `environments/requirements.lock.txt`（78 项） |
| 直接依赖 | `environments/requirements.in` |
| 关键版本 | torch 2.6.0+cu124、av2 0.3.6、eclipse-sumo 1.27.1、traci/sumolib 1.27.1、numpy 1.26.4、pyarrow 16.1.0 |

**禁止：** 使用或修改 `C:\ProgramData\Anaconda3` 的 base 环境；无记录的 `pip install` 升级。
**硬件：** RTX 4090 24 GB、Ryzen 7 9800X3D（16 逻辑核）、可用 RAM 约 25 GB。**同时只跑一个训练单元。**

---

## 2. 目录布局

```text
C:\Users\Sti\Desktop\E34\                     # 工作区（文档 + 工程）
  E3_*.md  E4_*.md  E3_E4_*Handoff.md         # 只读输入
  .research/                                   # 机器盘点、阻塞记录
  environments/                                # venv、依赖锁、验证脚本与结果
  continual_driving_extensions/
    .research/WORKFLOW_CONTROL.json            # 权限闸门（fail closed）
    reference/charter_v1/                      # 只读参考源码（已校验 33/33）
    tools/                                     # 解包、下载、校验入口
    extensions/
      e3_av2_v1/                               # E3
      e4_long_wm_v1/                           # E4
```

**数据与产物根目录分离：**

| 用途 | 路径 | 说明 |
|---|---|---|
| AV2 原始归档 | `C:\E34_data\archives\` | train.tar / val.tar |
| AV2 解包数据 | `C:\E34_data\av2_motion\{train,val}\` | 逐场景 Parquet |
| 清单 | `C:\E34_data\inventory\` | inventory / split manifest |
| 运行产物 | `<extension>/runs/<run_id>/` | checkpoint、日志、原始行 |
| 结果 | `<extension>/results/` | 表、图、技术报告 |

**不要**把大数据写入工作区；`D:` 只有 55.5 GB 空闲，**不得**作为 AV2 数据盘。

---

## 3. 种子与角色（协议已冻结的命名，不由工程改动）

| 用途 | E3 | E4 |
|---|---|---|
| development | 71101–71102 | 81101–81102 |
| preformal | 71201 | 81201 |
| formal | 71001–71005 | 81001–81005 |
| 统计 RNG | 91301 | 91401 |

正式前可依据资源与开发方差**一次性**冻结规模；**不得**在看到正式方向后追加种子/块数。

---

## 4. 状态机与权限

状态链（交接 §9）：
`INITIALIZING → DEVELOPMENT → PREFORMAL → FROZEN → FORMAL_RUNNING → VALIDATING → WAITING_FOR_USER_OPTIMIZATION`

- 每个扩展维护自己的 `.research/STATE.json`；**计划不得写成已完成**。
- 所有入口必须先读 `WORKFLOW_CONTROL.json` 并 **fail closed**：
  - `writing_authorized=false` ⇒ 拒绝任何稿件/摘要/Discussion 输出路径
  - `manuscript_export_enabled=false` ⇒ 拒绝导出
  - `max_concurrent_training_units=1` ⇒ 拒绝并发训练
  - `paid_resources_authorized=false` ⇒ 不发起付费资源
- `WORKFLOW_CONTROL.json` **缺失或不可解析时一律拒绝执行**，不得回退到宽松默认。

**当前状态：DEVELOPMENT 之前**（环境已就绪，尚未开始任何训练）。

---

## 5. 两实验共享但必须分别实现的语义

| 主题 | E3 | E4 |
|---|---|---|
| 数据来源 | 真实 AV2 轨迹 | SUMO 受控仿真 |
| 回放预算 | 100,000,000 B（十进制 100 MB） | 4,000,000 B |
| 主指标 | focal ADE（米） | E_gap |
| 主检查点 | M3（返回首城前） | 年龄差 C20−C0 |
| 主对比 | FIFO − Reservoir（前三旧城） | ΔP = D_R − D_C |
| bootstrap | 10,000 次 paired **crossed** seed×provenance-group | 10,000 次 paired **seed-bundle** |
| seed 含义 | 共享面板，seed 改初始化/抽样 | seed 是完整训练+采集+评价 bundle |

**禁止**把两者的统计单位解释混用（协议各自明确）。

---

## 6. 共同工程红线

1. **时间权限**：未来标签、未来邻车状态、城市/机制 ID、阶段号、训练进度**一律不进模型**。用扰动测试证明。
2. **回放字节数必须由真实 `nbytes` 计算**，不得硬编码槽位数；任何新增字段都要重算容量。
3. **共同起点**：同一 seed/order 的 M0 只训练一次；四/五种方法必须共享完全相同的权重、优化器、规范化与缓存初始化。
4. **恢复**：checkpoint 必须含模型、优化器、调度器、AMP scaler、全部 RNG、缓存内容与 seen_count、流位置、维护状态。中断续跑与不中断需在预定容差内一致。
5. **失败不掩盖**：NaN/Inf、大误差、无收益都按结果报告；**不得**重跑到成功、不得删困难样本、不得只重跑较差 seed。
6. **不覆盖旧成果**：E1/E2 与 `reference/charter_v1/` 只读。
7. **写作关闭**：所有后处理只写技术结果目录。

---

## 7. 验证脚本（可复跑）

| 脚本 | 作用 | 结果文件 |
|---|---|---|
| `environments/_verify_env.py` | 包导入检查 | — |
| `environments/_verify_cuda.py` | **真实 CUDA 计算**（17 项） | `environments/cuda_verification.json` |
| `environments/_verify_sumo.py` | SUMO/TraCI 基线行为（7 项） | `environments/sumo_verification.json` |
| `environments/_verify_av2.py` | av2 API 与 schema（5 项） | `environments/av2_verification.json` |
| `environments/_final_check.py` | 汇总 | — |
| `tools/extract_reference.py` | 参考包解包+哈希校验 | `reference/REFERENCE_EXTRACTION_PROVENANCE.json` |
| `tools/download_av2.py` | AV2 并行分块下载（可续传） | `C:\E34_data\archives\.*.state.json` |

---

## 8. AV2 数据布局契约（E3 依赖）

下载走官方 tar 归档（`--chunks 16 --workers 12` 并行分块，实测 10.75 MB/s，
比单连接快 2–4×；已用 SHA256 对拍证明分块重组按位正确）。

```text
C:\E34_data\archives\train.tar     50.874 GB
C:\E34_data\archives\val.tar        6.365 GB
```

解包后每个 split 下为逐场景 Parquet（约 40 万个 train、5.0 万个 val 对象），
外加若干 `.json`（地图/元数据）。**解包前不要假设目录层级**，先列目录确认后再写 inventory 代码；
`inventory.py` 必须容忍实际层级差异并把发现的层级写入清单。

**官方事实（已核验）：** 25 万场景、11 s、10 Hz、6 城；`focal_track_id`/`city_name`/
`scenario_id` 必有；`map_id`/`slice_id` 为**可选**内部字段，**不得凭空制造**。

---

## 9. 交付与停止

每个扩展独立交付（交接 §10）：`results/RESULTS.md`、`EXPERIMENT_HANDOFF.md`、
`PACKAGE_VALIDATION.json`、`evidence.json`、`completion_manifest.json`、
`checkpoint_index.json`、`artifact_hashes.json`、`resource_accounting.json`、`tables/`、`figures/`。

即使无优势、无遗忘、方向相反或区间很宽，**也交付并停止**；完成后置
`WAITING_FOR_USER_OPTIMIZATION`，`writing_authorized=false`，不自动写正文或导出稿件。
