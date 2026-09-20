> 后续更新（2026-09-18 用户导入）：本批涉及的 7 篇缺失正文已全部补齐。下文保留原下载过程；当前状态见 [用户导入报告](../../user_import/2026-09-18/README.md) 与 [当前缺口](../../user_import/2026-09-18/DOWNLOAD_FAILURES_CURRENT.md)。

# 本轮下载失败及未完成项

统计对象为本轮 13 篇目标：**5 篇正文未取得；另有 2 项补充材料缺口**。不是整库失败总表。已取得摘要/元数据不等于正文成功；未发现 SI 链接也不等于已证实不存在 SI。

| ID | 文献与入口 | 已尝试及实际阻塞 | 下一步 |
|---|---|---|---|
| C84 | [Continual learning-based trajectory prediction with memory augmented networks](https://doi.org/10.1016/j.knosys.2022.110022) | DOI/OA 查询、精确题名检索、ScienceDirect 侧栏；OpenAlex 标为 closed，未发现合法公开 PDF；侧栏安全验证，未配置机构会话/API。已取得摘要。 | 通过有权限的机构获取正文或合法作者稿。 |
| D07 | [Progressive Robustness-Aware World Models in Autonomous Driving: A Review and Outlook](https://doi.org/10.36227/techrxiv.176523308.84756413/v1) | 官方 DOI/PDF、作者仓库、官方 CDN；Node/urllib/curl 出现 TLS 握手失败，官方 PDF 403；侧栏文章页可读、PDF 路由无可验证文件。 | 换可正常访问 TechRxiv 的网络手工下载。**未证实是付费墙。** |
| S02 | [Rethinking Trajectory Prediction in Real-World Applications: An Online Task-Free Continual Learning Perspective](https://ieeexplore.ieee.org/document/10421951) | DOI/OA、OpenAlex、精确检索、作者主页、IEEE 侧栏；点击 PDF 明确要求机构/会员登录。 | 用机构 IEEE Xplore 权限下载 DOI 10.1109/ITSC57777.2023.10421951。 |
| S03 | [DESN: A Continual Interactive Behavior Learning Network for Vehicle Trajectory Prediction](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6178780) | 官方 Delivery 两个入口直连 403；侧栏文章页最终可读，Download/Open PDF 操作未生成可验证的本地正文。 | 手工下载 SSRN 6178780，核验标题及 12 页。**文章页可访问，不等于文件已下载。** |
| S09 | [C2INet: Continual Causal Intervention with memorizable priors for incremental trajectory forecasting](https://doi.org/10.1016/j.patcog.2026.113829) | DOI/OA、OpenAlex、出版/作者页面；未发现合法公开期刊全文；相关 OpenReview 5IvTw0qMKj PDF 返回验证/错误页，版本关系未确定。 | 获取期刊正文或经身份/版本核实的作者稿；匿名稿不得自动替代。 |

补充材料单独记录，不将已成功的正文算作失败：

| ID | 已取得正文 | 未取得材料 | 阻塞 |
|---|---|---|---|
| A12 | 是，12 页 | [ETSD.2026.9190004 复现包](https://ets-data.sciopen.com/ETSD.2026.9190004)，8.09 MB | 点击 Download ZIP 后明确要求登录 ETS-Data。 |
| S01 | 是，19 页 | 正文引用的独立 Supplementary Material | arXiv 落地页和作者 Dual-LS 仓库未发现对应 SI 文档；官方 arXiv src 下载尝试失败。外链数据/结果包不自动视为该 SI。 |

其余状态：C78 官方 SI 已下载且通过 CRC 校验；S04 附录已包含在正文 PDF；S05/S06/S07/S08 的已检查来源未发现独立 SI，不断言其绝对不存在。未取得正文的五篇，其 SI 也未完成核验。

详细结构化清单：[download_failures.csv](download_failures.csv)。HTTP 记录：[http_attempts.jsonl](http_attempts.jsonl)；官方下载脚本各次结果在 `downloads/<ID>/.../manifest.json`。脚本的 `si:not_found` 仅表示直接 PDF 路由无法发现附件，最终 SI 状态以本清单和总 manifest 为准。


付费墙
Continual learning-based trajectory prediction with memory augmented networks](https://doi.org/10.1016/j.knosys.2022.110022)
Rethinking Trajectory Prediction in Real-World Applications: An Online Task-Free Continual Learning Perspective](https://ieeexplore.ieee.org/document/10421951)
C2INet: Continual Causal Intervention with memorizable priors for incremental trajectory forecasting(https://doi.org/10.1016/j.patcog.2026.113829)