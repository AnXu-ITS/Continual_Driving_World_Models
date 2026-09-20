# 本轮验证记录

日期：2026-09-18。

## 检查范围

- 对 papers.csv、三个选文/覆盖工作簿、134 行证据账本、134 份笔记/源文文件及工作清单做结构核对。
- 定向回读 A07/A10/A11 的源文表格和协议段落，并检查 A01/A03/A09/C17/C68/C78/C84 等既有修订记录；这不是对全部论文的独立全文复审。
- 核查当前实验训练、数据切片、WM、规划、评价、统计、绘图、配置与运行入口；读取现有原始开发结果。
- 核验 T-IV 官方投稿页面与 SUMO 官方换道模式说明，并对少量重点文献做公开来源核验。
- 未运行正式实验，未解封正式测试集，未重跑 SUMO 场景，未改动科研代码/原始结果/原始选文表。

## 实际执行的代码检查

工作区 `.venv` 不含 pytest 和 torch；bundled Python 也不含 torch。继续定位到已有 `C:\Users\xuan1\.venvs\rlvenv\Scripts\python.exe`，其中 torch 版本为 `2.6.0+cu124`。

在 Experiment 目录用该解释器执行：

```python
import torch, runpy
torch.set_num_threads(1)
runpy.run_path('tests/test_protocol.py', run_name='__main__')
runpy.run_path('tests/test_smoke.py', run_name='__main__')
```

输出：

```text
torch 2.6.0+cu124
PASS test_batch_rollout_branch_isolation
PASS test_buffer_eviction_and_divergence
PASS test_flag_dims_deterministic_in_rollout
PASS test_forgetting_signs
PASS test_history_enters_model
PASS test_nll_half_factor
PASS test_no_cross_reset_windows_and_real_next_obs
PASS test_overridden_heads_do_not_change_conditional_nll
PASS test_prefix_replay_and_permutation_invariance
PASS test_short_episodes_excluded_and_counted
PASS test_verdict_does_not_default_pass
11 protocol tests passed
smoke tests passed
```

结论：11 个协议测试及 3 个冒烟函数通过。没有使用 pytest 执行，因为现有已检查环境均未装 pytest。通过这些检查仅证明其覆盖的局部性质，不能证明 formal 配置一致性、新指标贯通或 SUMO 任务可行性。

## 资产检查

`audit_inventory.py` 用 bundled Python/openpyxl 只读现有工作簿并生成本目录清单。原始工作簿未改写。PDF 仅检查文件存在与文件头；130 个有 PDF 文件头，A12/C78/C84/D07 对应文件实际为 HTML。文件头通过不等于内容、版本、页数或图表已全部核验。

`inventory_summary.json` 包含扫描结果；`study_manifest.csv` 将研究 ID、选文表行、原始 PDF 路径、PDF 文件头、当前分类、源文哈希与证据笔记连接起来；`evidence_structure_checks.csv` 仅检查模板字段名，字段名缺失不等于相应信息在自然语言中完全缺失。
