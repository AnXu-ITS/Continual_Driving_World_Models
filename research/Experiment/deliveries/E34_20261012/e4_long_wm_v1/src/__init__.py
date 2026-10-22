"""E4-LONG-WM-v1 扩展源码包。

本包是 `reference/charter_v1`（只读参考基线）的 E4 扩展实现，不修改也不运行旧 pipeline。
所有模块的导入路径约定：把本扩展根目录（`extensions/e4_long_wm_v1/`）加入 `sys.path`，
然后 `import src.<module>`（与参考树一致）。
"""

__all__ = [
    "regimes",
    "sumo_env",
    "stream",
    "rssm",
    "hybrid_transition",
    "replay",
    "cbp_adapter",
    "planner",
    "train",
    "evaluate",
    "probe_runner",
    "statistics",
]

E4_VERSION = "E4-LONG-WM-v1.0-dev"
WRITING_AUTHORIZED = False
