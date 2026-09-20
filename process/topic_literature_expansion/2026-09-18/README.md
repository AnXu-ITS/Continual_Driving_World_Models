> 后续更新（2026-09-18 用户导入）：本批涉及的 7 篇缺失正文已全部补齐。下文保留原下载过程；当前状态见 [用户导入报告](../../user_import/2026-09-18/README.md) 与 [当前缺口](../../user_import/2026-09-18/DOWNLOAD_FAILURES_CURRENT.md)。

# 选题驱动的清单外文献补查

2026-09-18。先分析研究问题，再定向检索；不是按关键词扩大论文数量。

**优先阅读：[选题分析、15项文献用途与实验修订建议](TOPIC_ANALYSIS.md)。**

## 本轮结果

- 15 项重点候选：原总库已有但未入选的 5 项；总库新增 10 项。
- 对照旧版选文表、现134项研究、前轮9项候选，均无同题重复；另核对 DOI/arXiv 和高相似度题名。X01 与更早的 Rethinking Trajectory Forecasting Evaluation 按重叠研究族处理，没有重复计数。
- 13 篇正文 PDF 可用：11 篇本轮下载、2 篇复用已有有效全文。
- 3 份独立补充/实施说明 PDF：X03 implementation、X04 SI、X05 SI。X07/X08 和 X14 的相应附录在正文文件中。
- 2 篇正文 PDF 尚未取得，部分 SI 尚待解决，见 [下载与缺口清单](DOWNLOAD_STATUS.md)。
- 总库从 6842 条增至 6852 条；新增10条、更新5条候选备注/可用文件，其他6837条原始记录的对象内容未变。正式134项证据账本没有扩容。

## 文件

| 文件 | 用途 |
|---|---|
| `TOPIC_ANALYSIS.md` | 定位判断、近邻研究、具体写作与实验建议 |
| `candidates.csv` / `candidates.json` | 书目、优先级、用途、来源、版本、总库匹配和文件验证 |
| `DOWNLOAD_STATUS.md` | 正文及 SI 缺口；区分未发现可靠下载链接、传输失败和版本未核对 |
| `text/` | 带 PDF 页序的提取文本；可下载不等于已完整编码 |
| `metadata/` | Crossref、官方项目/仓库线索；X15 `.bin` 为不完整传输，不可当全文 |
| `verification.json` / `VALIDATION.md` | 本轮统计与一致性检查 |
| `search_log.json` | 本轮34条实际检索式与来源限制 |
| `database_changes.csv` / `backup/` | 总库更新索引与更新前备份 |
| `dedup_near_matches.json` | 与补充前总库的高相似度题名匹配 |
| `downloads.json`、各 `*_downloads.json` | 后续来源与补充文件验证记录 |

PDF 存在统一总库 `library/library/pdf/`，独立补充材料在 `library/library/supplementary/topic_expansion_2026-09-18/`。绝对路径与 SHA-256 均在清单中。脚本为本轮审计记录；`finalize.py` 带重复集成保护，不应重复执行整个流程覆盖本轮记录。

## 使用边界

所有15项仍是正式纳入前的候选或概念/评测支撑。X10 的两阶段先验迁移不自动等于长期保持；X11 只完成元数据核验；X13 为作者发布稿，不因期刊页眉推断已接收；X14 下载的是含在线附录的44页作者稿，正式出版年仍为2014。

这轮进行了定向段落复核，未声称精读全部正文/SI、重现论文结果或完成系统综述。实验代码和已有结果未修改。
