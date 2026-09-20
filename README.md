<p align="center">
  <img src="docs/cover.png" alt="Continual World Models for Autonomous Driving" width="100%">
</p>

<p align="center">
  <a href="#项目简介"><b>中文</b></a> · <a href="README.en.md"><b>English</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Target-IEEE%20T--IV-3b82f6" alt="Target: IEEE T-IV">
  <img src="https://img.shields.io/badge/Type-Narrative%20Survey-38bdf8" alt="Type: Narrative Survey">
  <img src="https://img.shields.io/badge/Status-Proposal%20%2B%20Evidence%20%2B%20Experiment-f59e0b" alt="Status">
  <img src="https://img.shields.io/badge/Repo-Private-ef4444" alt="Private repo">
</p>

# 面向 T-IV 的自动驾驶世界模型持续学习综述（研究项目）

> **2026-09-18 状态核对**：当前目标为 survey + 受控实验。正式实验尚未完成；以下历史演示说明不能作为正式结果。请先阅读[项目目录导航](PROJECT_MAP.md)和[最新项目审查](project_audit/2026-09-18/PROJECT_REVIEW.md)。当前账本类别为 A=10、B=31、C=82、D=11；选文表位于 `Survey_paper/Selected_Papers_Survey_v2.xlsx`。

> **Continual Learning for World Models in Autonomous Driving: A Narrative Survey**
> 目标期刊：**IEEE Transactions on Intelligent Vehicles (T-IV)** · 论文类型：**单篇叙述性综述（narrative survey）**

本项目围绕一个核心问题组织：**当驾驶环境与系统行为持续变化时，自动驾驶世界模型（world model）应如何更新预测知识、保留仍然有效的知识，并提供更新后决策可用性的证据？**

它不是“综述所有领域的持续世界模型”，也不以实现某个新算法为交付条件；而是以自动驾驶为主体、以“持续学习”为贯穿全文的分析视角，有选择地引入其他领域中可迁移的世界模型设计。

---

## 项目简介

自动驾驶世界模型为场景预测、规划、策略训练与仿真提供了统一的预测接口。但它们一旦上线，就需要面对**新环境、新策略、车辆动力学漂移与交互行为变化**带来的失配。本项目研究这些变化应如何被定位、世界模型的哪个部分应当更新、哪些既有能力应当保留，以及更新如何影响驾驶决策与仿真可信度。

论文沿一条驾驶问题链展开：

> **新环境/新策略带来哪些失配 → 应更新世界模型的哪个部分 → 哪些既有能力仍应保留 → 更新如何影响驾驶决策与仿真可信度 → 如何在资源约束下验证这种改变。**

### 研究问题（RQ1–RQ4）

| 编号 | 问题 | 回答内容 |
|---|---|---|
| RQ1 | 驾驶中的什么变化需要模型学习？ | 区分观测变化、车辆动力学变化、交互行为变化、目标变化，以及策略更新造成的数据分布变化 |
| RQ2 | 应更新和保留哪些预测知识？ | 参数、表征、动态模块、记忆、时间抽象与模型—策略接口 |
| RQ3 | 哪些跨领域机制值得迁移？ | 可移植模块、驾驶接入方式、假设冲突与验证条件 |
| RQ4 | 什么证据说明更新真的有用？ | 新域适应、旧情境保持、驾驶闭环表现、独立验证与累计资源成本 |

### 预期贡献（C1–C3）

- **C1 驾驶问题导向的概念综合** —— 区分推断、单次适应、持续学习与策略学习。
- **C2 有迁移条件的设计综合** —— 不只罗列跨领域方法，而是说明其可移植预测单元、驾驶接口、失效假设与证据缺口。
- **C3 带时间维度的证据与评价综合** —— 把新域适应、有效历史知识、驾驶闭环结果、模拟器版本与累计资源成本联系起来。

---

## 仓库结构

```
.
├── README.md                                     # 本文件（中文）
├── README.en.md                                  # 英文版 README
├── docs/
│   └── cover.png                                 # 项目封面图
├── TIV_Continual_Driving_World_Models_Narrative_Proposal.md   # 主提案（v2.0，研究定位与写作路线）
├── TIV_Evidence_Synthesis_and_Driving_Experiment_Plan.md      # 证据综合、文章主线与单一实验设计
├── PROJECT_MAP.md                               # 当前目录、版本与状态入口
│
├── evidence/                                     # 文献证据库（134 个研究单元）
│   ├── _INDEX.md                                 #   汇总索引
│   ├── _SCHEMA.md                                #   记录规范与分级 rubric
│   ├── _LEDGER_CORRECTIONS.md                    #   编码修订记录
│   ├── evidence_ledger.csv                       #   可筛选证据账本
│   ├── independent_evaluation_recoding.csv       #   独立评价字段重编码
│   ├── _worklist_ab.json / _worklist_cd.json     #   工作清单
│   ├── _md/                                      #   逐篇源文表示（PDF 抽取文本，可追溯底稿）
│   └── A01.md … D08.md                           #   逐篇精读证据笔记
│
├── Experiment/                                   # 受控实证案例（toy + SUMO）
│   ├── README.md                                 #   实验说明与快速开始
│   ├── 1EXPERIMENT_PLAN.md                       #   初始实验设计文档
│   ├── requirements.txt                          #   Python 依赖
│   ├── config/                                   #   参数（default.yaml / frozen.json / sumo 场景文件）
│   ├── src/                                      #   环境 / 世界模型 / 训练 / 评估 / 编排
│   ├── scripts/                                  #   运行与绘图脚本
│   ├── tests/                                    #   冒烟测试
│   ├── results/                                  #   结果 JSON 与论文用图
│   ├── development_v0/ · development_v1/         #   早期开发快照（归档）
│   └── *.md                                      #   审计/修复/就绪报告
│
├── process/                                      # 证据库构建与文献覆盖审计脚本
│   ├── *.py                                      #   build_*_index / prep_* / fix_* / merge_* 等
│   ├── TIV_WM_Literature_Coverage_Audit.md/.xlsx #   文献覆盖审计
│   ├── Selected_Papers_Survey.xlsx               #   早期选文表
│   ├── To_Download_List.md                       #   待下载清单
│   └── _*.json                                   #   中间产物（索引/扫描/合并报告）
│
├── Survey_paper/                                 # 论文稿件目录（正文尚未形成）
│   └── Selected_Papers_Survey_v2.xlsx              #   136 条初选条目
└── project_audit/                                # 项目审查、来源映射与验证记录
```

---

## 核心文档

| 文档 | 内容 |
|---|---|
| [`TIV_Continual_Driving_World_Models_Narrative_Proposal.md`](TIV_Continual_Driving_World_Models_Narrative_Proposal.md) | 主提案：研究定位、范围边界、叙述主线、文献方法、八章结构与已核验种子来源 |
| [`TIV_Evidence_Synthesis_and_Driving_Experiment_Plan.md`](TIV_Evidence_Synthesis_and_Driving_Experiment_Plan.md) | 证据综合结论、编码修订、文章主线与单一实验设计 |
| [`Experiment/1EXPERIMENT_PLAN.md`](Experiment/1EXPERIMENT_PLAN.md) | 受控案例的初始实验设计；主指标和执行状态需结合最新审查 |
| [`Experiment/README.md`](Experiment/README.md) | 实验快速开始、目录与状态 |

---

## 证据库（evidence/）

证据库把 134 个研究单元按“主体类别”分成四组，用统一的字段模板逐篇记录精读证据，并以 `evidence_ledger.csv` 提供可筛选账本。

| 类别 | 含义 | 典型用途 |
|---|---|---|
| **A** | 直接驾驶证据：驾驶 WM 的适应/遗忘/知识保持/连续更新/相关失效 | 建立主要事实与争议 |
| **B** | 驾驶技术底座：未验证持续学习，但其表示/物理分解/动作接口/评价机制影响持续适应 | 解释更新对象与可迁移接口 |
| **C** | 跨领域可迁移设计：有明确预测建模机制、可回答具体驾驶问题 | 对照潜在解决机制与迁移障碍 |
| **D** | 必要背景与相邻证据：持续学习基础、驾驶持续感知、近邻综述、评测协议 | 定义、范围对照与评价借鉴 |

每篇笔记记录 `knowledge_changed`（更新对象）与 `persistence_or_reset`（跨阶段保留 or 每回合重置），以严格区分**推断、单次适应、持续学习与策略学习**。规范详见 [`evidence/_SCHEMA.md`](evidence/_SCHEMA.md)。

---

## 受控实验（Experiment/）

实验是综述的**可选轻量实证案例**（对应 §12.2 的 G2 检验），不是独立方法论文。它回答一个具体问题：

> 同一动作条件驾驶世界模型连续更新后，旧情境预测损失更低，是否也对应更正确地选择并线动作？

- **场景**：反应式匝道并线（SUMO + TraCI 生产实现，`toy_env` 无依赖开发实现）。
- **变化机制**：只改变主路车辆对自车并线意图的让行/不让行响应（A/B 情境），主顺序 `A→B→A`。
- **四臂对照**：`Frozen` / `Sequential` / `Recent-FIFO` / `Reservoir-Replay`。
- **世界模型**：轻量动作条件 GRU+MLP 概率动力学模型，带运动学先验。
- **评价**：版本×情境审计矩阵（预测 `E` 与决策 `S` 分开测），候选排序诊断。

```bash
cd Experiment
pip install -r requirements.txt            # numpy / torch / pyyaml（SUMO 场景另装 SUMO 1.18+）
python scripts/check_reproducibility.py    # 可复现性 gate
python scripts/run_identifiability.py      # 可辨识性前置 gate
python scripts/run_pipeline.py             # 完整管线
python scripts/run_full_experiment.py --env toy --seeds 3 --orders ABA,BAB   # 开发规模；输出路径问题见审查
python scripts/make_figures.py --env toy   # 由 results/ 生成论文用图
python -m pytest tests/ -q                 # 冒烟测试
```

---

## 当前状态

- ✅ **研究提案**（v2.0）—— 范围、主线、方法、结构与种子来源已核验。
- ✅ **证据库** —— 134 个研究单元的精读笔记、账本与索引就绪（仍在编码修订中）。
- **受控实验** —— 当前局部测试通过；toy 开发结果为 2 seeds × ABA。SUMO 可行性、正式指标贯通与正式运行仍未完成，见最新项目审查。
- **论文稿件** —— 尚未形成正文（`Survey_paper/` 当前存有选文表及 README）。

> 本项目是**研究提案与工作底稿**，不是已经完成的综述。文中的“尚未验证”“可研究”“有待验证”等标注均需在正式写作前通过全文复核落实；正式检索截止日期需在提交前更新。

## 学术诚信约定

- 单次适应 ≠ 长期保持；策略更新 ≠ 世界模型更新；非驾驶成功 ≠ 驾驶验证；缩比/模型车辆 ≠ 道路汽车；预测精度 ≠ 系统安全。
- 证据等级 S/A/B/C/D 仅作工作流优先级，不作为论文中的能力排行榜。

---

*Repository for a private research project. 本仓库为私有研究仓库。*
