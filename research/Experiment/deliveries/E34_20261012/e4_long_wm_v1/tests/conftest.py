"""pytest 配置：把 E4 扩展根目录与只读参考树加入 sys.path。

- `src.*` → `extensions/e4_long_wm_v1/src`（E4 实现）
- `charter_v1.src.*` → `reference/charter_v1/src`（只读参考基线，用于 parity 对照）
两者顶层包名不同，不会互相遮蔽。参考树**只读**：测试只 import，不写入。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
EXT_ROOT = TESTS_DIR.parent                      # extensions/e4_long_wm_v1
EXTENSIONS_DIR = EXT_ROOT.parent                 # extensions/
PROJECT_ROOT = EXTENSIONS_DIR.parent             # continual_driving_extensions/
REF_PARENT = PROJECT_ROOT / "reference"          # 内含 charter_v1/

for _p in (str(EXT_ROOT), str(REF_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# --------------------------------------------------------------------------- #
# 沙箱环境适配（不改变任何断言与研究产物）
# --------------------------------------------------------------------------- #
def _workspace_tmp_root() -> Path:
    """把临时根目录放到工作区内。

    会话级 `tmp_path_factory` 在 configure 阶段就已构建，无法在
    `pytest_configure` 里改；因此在这里（扩展根被导入时）完成重定向。否则所有使用
    `tmp_path` 的 fixture 会在 **setup** 阶段因沙箱私有临时目录不可扫描/删除而报
    `PermissionError [WinError 5]`。这是环境适配，不是测试语义的一部分。
    """
    root = Path(os.environ.get("E34_PYTEST_TMPROOT", str(EXT_ROOT / ".tmp")))
    root.mkdir(parents=True, exist_ok=True)
    return root


_TMP_ROOT = _workspace_tmp_root()
os.environ["TEMP"] = str(_TMP_ROOT)
os.environ["TMP"] = str(_TMP_ROOT)
os.environ["TMPDIR"] = str(_TMP_ROOT)
tempfile.tempdir = str(_TMP_ROOT)


def pytest_configure(config) -> None:
    # 每次运行用唯一目录，pytest 就不需要删除上一次的目录（删除正是被沙箱拒绝的操作）。
    if not config.option.basetemp:
        config.option.basetemp = str(_TMP_ROOT / f"run-{int(time.time())}")


_TMP_SEQ = {"n": 0}


def _mk_workspace_temp(prefix: str) -> Path:
    """在工作区临时根下创建唯一目录。

    两个环境事实要求这里手写而不用标准工具：

    * 不能用 pytest 自带的 `tmp_path`/`tmp_path_factory`：清理上一次运行目录时要遍历
      一个由沙箱创建的目录，沙箱返回 `PermissionError [WinError 5]`，而该异常发生在
      fixture **setup** 阶段，看起来像所有 `tmp_path` 测试都坏了。
    * 也不能用 `tempfile.mkdtemp`：本沙箱拒绝在 `mkdtemp` 目录**内部**执行
      `listdir`/`mkdir`，因此无法在其中搭建合成数据布局。

    普通 `os.makedirs` + 进程内唯一后缀可用，且不需要清理步骤。
    """
    import os as _os

    _TMP_ROOT.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(prefix))
    for _ in range(10000):
        _TMP_SEQ["n"] += 1
        candidate = _TMP_ROOT / f"{safe}{_os.getpid()}-{_TMP_SEQ['n']}"
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
    raise RuntimeError("无法分配唯一临时目录")


@pytest.fixture(scope="session")
def tmp_path_factory():  # noqa: F811 - 有意替换
    """只暴露这些测试用到的 `mktemp`。"""

    class _Factory:
        def mktemp(self, name: str, numbered: bool = True) -> Path:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name))
            return _mk_workspace_temp(f"{safe}-")

        def getbasetemp(self) -> Path:
            return _TMP_ROOT

    return _Factory()


@pytest.fixture
def tmp_path():  # noqa: F811 - 有意替换
    return _mk_workspace_temp("test-")
