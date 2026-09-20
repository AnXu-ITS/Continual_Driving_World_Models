> 后续更新（2026-09-18 用户导入）：本批涉及的 7 篇缺失正文已全部补齐。下文保留原下载过程；当前状态见 [用户导入报告](../../user_import/2026-09-18/README.md) 与 [当前缺口](../../user_import/2026-09-18/DOWNLOAD_FAILURES_CURRENT.md)。

# 2026-09-18 文献补充与修复

本轮范围：上轮发现的 4 条伪 PDF + 定向引文追踪的 9 条补充候选，共 13 篇；不是对 6,831 条旧库记录的全面重下。

- **8 篇正文核验成功**：2 篇修复、6 篇新增全文；均验证 `%PDF`、非零页数、题名、可抽取正文和 SHA-256。
- **5 篇正文未取得**，另有 **2 项明确的补充材料缺口**，见[逐项失败清单](DOWNLOAD_FAILURES.md)。
- Iso-Dream 官方 SI ZIP 已通过 CRC 校验，含 5 页补充 PDF、代码及演示资源；已另提取补充说明 PDF。
- 题录数据库从 6,831 到 **6,842** 条：新增 11 条、修复 2 条既有记录。新增题录不等于新增全文，也不等于已纳入综述。
- 核心证据账本仍为 **134 个研究单元**；其中有效本地 PDF 由 130 到 **132**。S01–S09 保留为补充候选，未自动塞入核心集或重编号。

## 成功取得的正文

| ID | 文献/方法 | 页数 | 版本说明 |
|---|---|---:|---|
| A12 | DEITP：Toward zero-forget continual learning… | 12 | SciOpen 正式版，替换 HTML 伪 PDF |
| C78 | Iso-Dream | 14 | NeurIPS 2022 官方版；SI 5 页及原 ZIP |
| S01 | Complementary Learning System… / Dual-LS | 19 | arXiv 2508.19597v2；独立 SI 未取得 |
| S04 | Continual Interactive Behavior Learning… / D-GSM | 18 | 作者发布的正式版；online first 2023，卷期 2024；含附录 |
| S05 | Lifelong Vehicle Trajectory Prediction Framework Based on Generative Replay | 12 | 下载为 2021 arXiv v1；关联 2023 T-ITS 论文，不冒充最终版 |
| S06 | Continual Multi-Agent Interaction Behavior Prediction With Conditional Generative Memory | 8 | 作者发布的 RA-L 2021 正式版 |
| S07 | Continual driver behaviour learning… Framework, survey and challenges | 12 | 作者发布的 2023 正式版；修复原库错误 arXiv ID |
| S08 | Escaping Stability-Plasticity Dilemma… / SyReM | 15 | 2025 arXiv v1；作者主页称 2026 TNNLS 接收，最终版尚未合并 |

PDF 均已放入总库 `library/library/pdf/`；精确路径、来源和哈希见 [manifest.csv](manifest.csv)。SI 在总库 `library/library/supplementary/C78/`。`downloads/` 保留获取日志与中间结果；`extracted_text/` 是逐页抽取缓存，不代表全部已精读。

## 已落实的修复

1. A12 与 C78 的正文替换、来源文本更新、关键章节复核、证据笔记重写及账本同步。
2. A12 区分已知任务身份零遗忘与 FAE 非零遗忘；补上 INTERACTION、存储、延迟及 Table 2 数值，标记结论段与表格口径差异。
3. C78 统一为 B/T1 驾驶底座，删除“没有 CARLA 实验”的旧判断；纠正“所有他车完全不可控”的过度简化；保留其没有持续学习保持实验的边界。
4. C84 补齐 2022 年、真实作者、期刊和摘要机制，仍不作为全文证据；D07 补齐 13 位作者和 2025 预印本版本。
5. 四份旧伪 PDF 均在 `quarantine/` 留存；尚未修复的两份在原目录改名 `.invalid.html`，清除 worklist 的错误 PDF 指向。
6. `library/scripts/download_papers.py` 的两个 `already_present` 分支现均重新校验文件内容，避免把 HTML 持续当作已有 PDF；修复 library 相对路径解析。回归检查见 [VALIDATION.md](VALIDATION.md)。

没有修改实验设计/结果，也没有把候选或作者代码发布标为独立实验证据。两份 Excel 选文表保留为历史筛选快照，本轮以当前证据账本和增补表为准。

## 补充筛选建议

| 候选 | 建议用途 | 下一步证据提取重点 |
|---|---|---|
| S01 Dual-LS；S08 SyReM | 在线任务无关轨迹预测、稳定性与可塑性 | 单遍数据流、缓存公平性、旧域/新域指标；与 H2C 的研究族关联和实验复用 |
| S04 D-GSM | 场景差异度、记忆动态分配、GEM | 任务边界、存储预算、历史回测；不能把在线首次发表年与卷期年混用 |
| S05 生成回放；S06 条件生成记忆 | 较早直接驾驶预测组件持续学习 | 生成器是否也遗忘、回放预算、任务流、预测与规划边界；S05 版本差异 |
| S07 驾驶行为持续学习综述 | 近邻综述范围/新颖性对照 | 与本文 WM 范围、证据轴和实验贡献的差异 |
| S02 ITSC 2023 | 在线任务无关评测协议 | 取得全文后核验协议，不从标题推断结果 |
| S03 DESN | 动态扩展/拼接专家 | 全文、任务身份假设、存储增长与旧知识保持 |
| S09 C2INet | 跨域轨迹预测持续因果机制 | 先取得正确版本，再判断驾驶/行人边界；不合并未经确认的匿名 OpenReview 稿 |

## 文件入口

- [失败清单](DOWNLOAD_FAILURES.md) / [可筛选 CSV](download_failures.csv)
- [全部 13 篇获取清单](manifest.csv) / [JSON](manifest.json)
- [9 篇补充候选](supplement_candidates.csv)
- [数据库变更](database_changes.csv)、[PDF/ZIP 校验](verification.json)、[HTTP 尝试](http_attempts.jsonl)
- `backup/`：数据库、来源文本、笔记、worklist、账本的修改前副本。

检索/获取路径使用 nature-academic-search 与 nature-downloader；未配置其学术 MCP 和出版社 API 凭据，因此使用公开主来源、HTTP 和侧栏浏览器。没有通过未授权镜像或导出登录会话获取文件。
