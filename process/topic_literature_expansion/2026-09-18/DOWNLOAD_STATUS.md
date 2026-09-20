> 后续更新（2026-09-18 用户导入）：本批涉及的 7 篇缺失正文已全部补齐。下文保留原下载过程；当前状态见 [用户导入报告](../../user_import/2026-09-18/README.md) 与 [当前缺口](../../user_import/2026-09-18/DOWNLOAD_FAILURES_CURRENT.md)。

# 本轮正文与补充材料状态

日期：2026-09-18。范围：本轮 X01–X15，沿用用户“正文及可获得补充材料”的选择。

## 已取得

正文13篇：X01–X10、X12、X13、X14。其中 X06/X10 复用总库，其余11篇本轮下载。文件均通过 `%PDF`、完整页树解析、可提取文本、SHA-256 检查，并核对题名。

独立补充PDF 3份：

- X03：作者仓库 `Framework/Benchmark-Implementation.pdf`，封面标明 Supplementary Materials – Implementation Details；并未据此认定所有结果表 SI 已齐全。
- X04：PMLR 官方 `farid23a-supp.pdf`，4页。
- X05：NeurIPS 官方 `3bb585ea00014b0e3ebe4c6dd165a358-Supplemental.pdf`，16页。

## 尚未取得的正文 PDF

| 编号 | 文献 | 已核验/尝试 | 准确状态与下一步 |
|---|---|---|---|
| X11 | A trajectory prediction method based on continual learning with dynamic adjustment of feature weights；DOI 10.1016/j.cacaie.2026.100057 | Crossref核对书目；精确题名检索；ScienceDirect 正文入口403 | **尚未找到可验证的公开 PDF 下载链接**，不是已证实付费。可从正常访问的出版社/图书馆入口取得，或查作者公开稿。尚未用全文验证其持续学习协议。 |
| X15 | Loss of plasticity in deep continual learning；DOI 10.1038/s41586-024-07711-7 | Nature公开HTML可读；PDF urllib传输超时；curl限时重试只收到1,230,909 / 9,163,939字节；PMC网页出现浏览器检查，OA接口404 | **公开 PDF 传输未完成**，不是没有OA，也不是权限不足。可在稳定网络续取出版社PDF。保存的 `.bin` 仅为残缺传输，不登记为可用PDF。 |

上一轮另外5篇正文未取得（C84、D07、S02、S03、S09）继续见 [上一轮失败清单](../../literature_repair/2026-09-18/DOWNLOAD_FAILURES.md)。本轮没有重新解决或删除这些状态。

## SI 缺口与版本问题

| 编号 | 状态 | 已查来源/边界 |
|---|---|---|
| X03 | 实施说明已取得，其他结果 SI 尚未定位 | 正文引用的额外结果不能用实施说明替代；已查作者仓库文件树 |
| X10 | 正文提到 supplemental，独立文件未取得 | 已查 arXiv 与作者代码仓库；代码/配置不自动等于论文 SI |
| X14 | 作者稿 PDF pp.36–44 已含 Online Appendix；出版社单独ZIP未取得、版本未比对 | 不列为“完全缺少附录”；正式发表版 SI 与作者稿附录是否一致仍待核对 |
| X11 | 随正文待解决 | 无正文，无法完成附件检查 |
| X15 | Nature列有同行评审文件，本轮未下载 | 同行评审文件不当作实验 SI；正文PDF仍不完整 |
| 其余 | X07/X08有内附录；X01/X02/X06/X09/X12/X13在已查落地页未发现独立SI | “未发现”仅限列出的来源，不声称不存在任何补充材料 |

X13 通过 SSRN 线索找到作者项目页，并取得18页稿；SSRN条目显示17页，按同研究的不同来源版本记录。X14 最初作者站点证书域名不匹配，改用 Bournemouth 大学仓储成功，没有关闭证书验证。
