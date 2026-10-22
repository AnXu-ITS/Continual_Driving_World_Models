# E3_AV2_v1 技术交接文档

**版本：** 1.0｜**日期：** 2026-09-20｜**阶段：** DEVELOPMENT（**未冻结**）
**性质：** 技术交接，**不是**实验结果、**不是**论文章节。`writing_authorized = false`。

---

## 0. 当前状态一句话

E3 **全部代码已实现**（178 项测试通过），并已在**真实 AV2 数据**上端到端验证：
数据下载完成、管线跑通、模型确实在学习（6.70 m → 4.06 m，击败 constant-velocity 4.395 m）。
**尚未做**：正式数据清单、城市选择冻结、preformal、协议冻结、正式矩阵。

**没有任何 E3 科学结果。** 现有数字全部是开发期证据。

---

## 1. 环境与运行方式

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"

# 测试（178 项）
cd C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e3_av2_v1
& $py -m pytest -q
```

| 项 | 值 |
|---|---|
| 解释器 | `environments/e34-py312/Scripts/python.exe`（Python 3.12.7，venv） |
| 关键依赖 | torch 2.6.0+cu124、av2 0.3.6、numpy 1.26.4、pyarrow 16.1.0 |
| 依赖锁 | `environments/requirements.lock.txt` |
| 数据根 | `C:\E34_data\av2_motion\{train,val}\<scenario_id>\` |
| 硬件 | RTX 4090 24 GB（开发期运行均在 CPU） |
| base Anaconda | **未改动** |

---

## 2. 数据现状（已核验）

| 项 | 实测 | 对照 |
|---|---|---|
| train 对象数 | **399,816**（199,908 场景 + 199,908 地图） | 与权威 S3 扫描一致 |
| val 对象数 | **49,976**（24,988 + 24,988） | 与权威 S3 扫描一致 |
| 布局 | `<split>/<scenario_id>/scenario_*.parquet` + `log_map_archive_*.json` | 地图与场景同目录 |
| 时间轴 | 110 步，dt = 0.1 s（10 Hz） | 400/400 |
| focal 观测分段 | 0..49 观测、50..109 未观测 | **400/400**，确认 t=49 起点 |
| `map_id`/`slice_id` | **均未填充**（schema 中不存在） | 地图只能经 scenario_id 伴随文件解析 |
| 地图唯一性 | 300/300 互不相同 | 无共享 |
| focal vehicle 合格率 | **89.3%**（3000 场景） | 排除原因仅 `focal_not_vehicle` |
| 全 110 步的 track 占比 | **18.5%** | 其余为碎片 |

---

## 3. 已在真实数据上验证的性质

| 性质 | 证据 | 结果 |
|---|---|---|
| 城市身份 | `protocol/real_data_checks.json` | 6 城全部映射（**DTW 而非 DET**） |
| 时间权限 | `protocol/real_leakage_test.json` | 未来扰动不改变输出 **40/40** |
| padding 不变性 | `protocol/padding_real_check.json` | masked 值惰性 **25/25**，含单点历史 |
| 碎片鲁棒性 | `protocol/fragment_stress.json` | 46.6% 碎片，mask/zero-fill 一致 263/263 |
| 指标量级 | `protocol/baseline_scale_real.json` | ADE 4.395 m、FDE 11.819 m（constant-velocity） |
| **端到端可学习性** | `results/dev_real/` | M0 6.698 → 最佳 **4.061 m** |

⚠️ **已知限制（不得粉饰为已解决）：** 由于历史被压实，编码器**无法区分"origin 刚观测"与"很久前观测"**（6 维状态向量的固有歧义，交接文档已记录）。

---

## 4. 开发期运行结果（**不是 E3 结果**）

`--real` 运行：seed 71101、4 城 `[PIT,MIA,ATX,DTW]`、每阶段 30 次更新、CPU、75.7 s。

| 方法 | M0 | M3 | 最佳 |
|---|---|---|---|
| Frozen | 6.698 | 6.698 | 6.698（逐位不变 ✅）|
| Reservoir | 6.698 | 5.175 | 4.193 |
| FIFO | 6.698 | 5.628 | 4.203 |
| Sequential | 6.698 | — | **4.061** |

```
constant-velocity 参考 : 4.395 m
最佳配置                : 4.061 m  → 模型在真实数据上确实在学习
```

**量级告诫：** 约 30 次 CPU 更新下只是**刚好**超过参考。这确立**可学习性**，**不是模型质量**。

---

## 5. 分数与已修正缺陷

**已修正（全部含回归测试）：**
1. **城市身份不匹配**（高危）—— 真实 parquet 存全名（`pittsburgh`）而配置用代码（`PIT`），导致 `select_cities` **静默返回 `selected=[]`**，看起来像"数据不足"。已加 `src/cities.py` 并在 loader 边界归一化；无命中时**抛 `CitySelectionError`**。
2. **协议 §9.1.3 违背** —— bootstrap 组抽样放在 order 循环内，O1/O2 用了不同抽样。已修正。
3. **provenance 组跨角色** —— 按场景切 eval 会让同一组横跨两角色；改为**整组切分**（泄漏防护实际拦下并强制修正）。

**测试：** **178 passed**（`tests/`）。
**已知未测：** 协议规模（可学习性斜率、单步耗时、100 MB 预算是否真的淘汰 —— 开发池仅 45–60 场景，远低于 1,135 槽容量）。

---

## 6. 待办（按顺序）

1. **完成正式 inventory** —— `scripts/build_inventory.py --split train,val --out data/inventory_full`
   （`--no-hash` 可先做结构扫描；`raw_sha256` 是重复审计所必需，正式前必须补齐）
2. **冻结 `city_selection.json`** —— 用 `scripts/build_splits.py`（**不要**加 `--eval-from-train`）
3. **preformal** 缩小全流程
4. **协议冻结**（GO_FORMAL 未授予）
5. 正式矩阵 `5 seeds × 2 orders × 4 methods`

**开发专用开关（不得用于正式）：** `--eval-from-train` 从 train 按 provenance 组切出评价面板。
其产物**不是**协议的 held-out 面板，清单与报告均已标注。

---

## 7. 边界

- E1/E2 与 `reference/charter_v1/` **只读**，未改动、未运行旧 pipeline。
- **未接受**任何额外数据许可；下载为匿名只读，未上传任何受限数据。
- **未启动**正式矩阵，**未冻结**协议，**未写**任何稿件文字。
- 完成正式交付后应置 `WAITING_FOR_USER_OPTIMIZATION`，`writing_authorized=false`。
