"""Shared fixtures for the E3_AV2_v1 test suite.

Every test runs against synthetic AV2-shaped fixtures written into a temporary
directory; the real Argoverse archives are never required and never touched.
The interpreter pinned for this project is
``environments/e34-py312/Scripts/python.exe``.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))


def _workspace_tmp_root() -> Path:
    """A temp root the sandbox can actually create and scan.

    The session-scoped ``tmp_path_factory`` fixture is built at configure time
    and cannot be redirected from ``pytest_configure``, so this is done while
    the extension root is imported.  Without it, every fixture that uses
    ``tmp_path`` fails at *setup* with ``PermissionError [WinError 5]`` on the
    sandbox-private temp directory.  This is an environment workaround only: no
    assertion, fixture payload or research artifact depends on it.
    """
    root = Path(os.environ.get("E34_PYTEST_TMPROOT", str(EXT_ROOT / ".tmp")))
    root.mkdir(parents=True, exist_ok=True)
    return root


_TMP_ROOT = _workspace_tmp_root()
os.environ["TEMP"] = str(_TMP_ROOT)
os.environ["TMP"] = str(_TMP_ROOT)
os.environ["TMPDIR"] = str(_TMP_ROOT)
tempfile.tempdir = str(_TMP_ROOT)


@pytest.fixture(scope="session")
def anyio_backend():  # pragma: no cover - placeholder for pytest-asyncio absence
    return "asyncio"


_TMP_SEQ = {"n": 0}


def _mk_workspace_temp(prefix: str) -> Path:
    """Create a unique directory under the workspace temp root.

    Two environment facts force this hand-rolled helper:

    * pytest's own ``tmp_path``/``tmp_path_factory`` cannot be used here --
      while tearing down the previous run's directory they scan a sandbox
      directory and the sandbox answers ``PermissionError [WinError 5]``, during
      fixture *setup*, so every ``tmp_path`` test looks broken.
    * ``tempfile.mkdtemp`` cannot be used either: this sandbox denies
      ``listdir``/``mkdir`` *inside* a ``mkdtemp`` directory, so building the
      synthetic AV2 layout under it fails.

    A plain ``os.makedirs`` with a process-unique suffix works and needs no
    cleanup step, which is what makes it usable here.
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
    raise RuntimeError("could not allocate a unique temp directory")


@pytest.fixture(scope="session")
def tmp_path_factory():  # noqa: F811 - deliberate replacement
    """Minimal stand-in exposing only what these suites use: `mktemp`."""

    class _Factory:
        def mktemp(self, name: str, numbered: bool = True) -> Path:
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name))
            return _mk_workspace_temp(f"{safe}-")

        def getbasetemp(self) -> Path:
            return _TMP_ROOT

    return _Factory()


@pytest.fixture
def tmp_path():  # noqa: F811 - deliberate replacement
    return _mk_workspace_temp("test-")


def pytest_configure(config) -> None:
    # pytest's TempPathFactory keeps its own basetemp under the temp root; give
    # each run a unique directory so pytest never has to delete a previous one.
    if not config.option.basetemp:
        config.option.basetemp = str(_TMP_ROOT / f"run-{int(time.time())}")

from src.config import ExperimentConfig, micro_scale_config  # noqa: E402
from src.dataset import E3ScenarioDataset  # noqa: E402
from src.synthetic import build_synthetic_dataset  # noqa: E402

CITIES = ("PIT", "MIA", "ATX", "DTW")


@pytest.fixture(scope="session")
def ext_root() -> Path:
    return EXT_ROOT


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    """A small four-city synthetic dataset in the published archive layout."""
    root = tmp_path_factory.mktemp("e3_synthetic")
    build_synthetic_dataset(root, cities=CITIES, n_per_city=8, split="train", seed=11)
    build_synthetic_dataset(root, cities=CITIES, n_per_city=4, split="val", seed=29)
    return root


@pytest.fixture(scope="session")
def dataset_rows(synthetic_root: Path):
    """Inventory-like rows for the train split of the synthetic dataset."""
    from src.inventory import build_inventory
    import dataclasses

    cfg = ExperimentConfig()
    dataset_cfg = dataclasses.replace(cfg.dataset, root=str(synthetic_root))
    return cfg, build_inventory(
        dataset_cfg,
        splits=(("train", "train"), ("val", "val")),
        release="synthetic_fixture",
        hash_files=False,
    )


@pytest.fixture(scope="session")
def base_config() -> ExperimentConfig:
    return ExperimentConfig()


@pytest.fixture(scope="session")
def micro_config() -> ExperimentConfig:
    return micro_scale_config(effective_batch_scenes=4, microbatch_size=4)


@pytest.fixture()
def sample_dataset(dataset_rows, micro_config):
    cfg, rows = dataset_rows
    train_rows = [r for r in rows if r["official_split"] == "train"]
    return cfg, E3ScenarioDataset(train_rows, cfg.dataset, cfg.tensor_spec)


@pytest.fixture()
def one_sample(sample_dataset):
    _, dataset = sample_dataset
    return dataset[0]
