# HIL v1：更新验收与实时监督的预实验

**PREFORMAL_INCOMPLETE。正式实验未启动。** 本目录独立于E4 v2设计，也不改写E1–E5的历史结果。

| 层级 | 已有依据 | 尚不能声称 |
|---|---|---|
| 主机模拟 | [候选预实验摘要](evidence/candidate_preformal_800601/summary.json)、[软件范围](evidence/software_preformal_800201/scope.json) | 主机模拟通过等于硬件实时验证 |
| 单目标硬件开发 | [单目标WM记录](evidence/hardware_single_wm_batch_01/wm_normal_01/analysis.json)明确hardware_participation=true，dual_hardware_independence=false | 单目标合置监督等于双独立目标架构 |
| 双目标集成 | [会话结束记录](evidence/live_session_01/session_final.json)保留连接错误，formal_started=false | 双目标预实验或正式矩阵已通过 |

[原始STATE](STATE.json)是历史状态快照；连接字段不能当作当前设备在线探测。原始设计见 [双Speedgoat协议](../EAAI_Dual_Speedgoat_Continual_WM_HIL_Protocol_v1.md)，其未执行标记属于设计时快照；后续有限开发范围按上表解释。

代码入口为 `src/`、`matlab/`、`scripts/`；`tests/`提供软件检查。在仓库根运行 `python -m pytest hil_v1/tests/test_guard.py -q` 不访问设备。`test_versions.py`另需PyTorch，使用保留的小型开发检查点；`test_native.py`需本机编译产物，因此没有作为默认跨平台CI承诺。

仓库整理不操作目标机、不启动训练。下一阶段需要解决双目标集成、独立监督和可追溯时序，完成预实验后再冻结正式矩阵。原始时序JSONL、工具链和安装软件保留本地，见[数据范围](../docs/DATA_AVAILABILITY.md)。
