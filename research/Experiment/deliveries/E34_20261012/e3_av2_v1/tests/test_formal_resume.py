"""The resumed-matrix defect: a run that skips a trained unit must still aggregate it.

The failure this covers was not loud. The 2026-09-24 E3 run trained all ten units, then
died in cross-unit aggregation with

    PairingError: missing cell for seed=71001 order=forward_then_first_city_return
    city=PIT checkpoint=M3: paired inputs must be complete

because eight units had been trained by an earlier process, so the resume path skipped
them and never added their rows to ``all_metric_rows``. Ten complete units were on disk
and the report could not be built from them.

The test drives the helper directly rather than the driver: the driver needs a frozen
freeze record, a sealed panel and a GPU, and none of those are what this defect is about.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.run_formal import SCENARIO_METRIC_COLUMNS, _resume_unit_rows

TAG = "forward_then_first_city_return_seed71001"


def _row(scenario_id: str, checkpoint: str, method: str, ade: float) -> dict:
    row = {key: "" for key in SCENARIO_METRIC_COLUMNS}
    row.update({
        "protocol_hash": "p" * 64,
        "source_hash": "s" * 16,
        "split_hash": "f" * 64,
        "seed": "71001",
        "order": "forward_then_first_city_return",
        "method": method,
        "checkpoint": checkpoint,
        "eval_city": "PIT",
        "scenario_id": scenario_id,
        "provenance_group_id": f"bucket:val:PIT:{scenario_id[-4:]}",
        "target_track_id": "73671",
        "ADE_m": str(ade),
        "FDE_m": str(ade * 2.0),
        "error_1s_m": "0.5",
        "error_3s_m": "1.0",
        "valid_future_count": "60",
        "focal_type": "vehicle",
        "aux_count": "4",
        "aux_ADE_m": "1.0",
        "invalid_reason": "",
    })
    return row


def _write_unit(units_dir: Path, rows: list, payload: dict | None = None) -> None:
    units_dir.mkdir(parents=True, exist_ok=True)
    keys = list(SCENARIO_METRIC_COLUMNS)
    extra = sorted({k for row in rows for k in row} - set(keys))
    with (units_dir / f"{TAG}.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys + extra)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    (units_dir / f"{TAG}.json").write_text(
        json.dumps(payload if payload is not None else {"unit": TAG, "n_metric_rows": len(rows)}),
        encoding="utf-8")


def test_resume_reads_the_units_rows_and_record(tmp_path: Path) -> None:
    rows = [
        _row("a" * 8 + "0001", "M3", "FIFO", 1.25),
        _row("a" * 8 + "0002", "M3", "Reservoir", 1.00),
        _row("a" * 8 + "0003", "M0", "Sequential", 2.50),
    ]
    _write_unit(tmp_path, rows, {"unit": TAG, "n_metric_rows": 3, "train_seconds": 12345.6})

    back, payload = _resume_unit_rows(tmp_path, TAG, ("PIT", "MIA", "ATX", "DTW"))

    assert len(back) == 3, "every saved row of the skipped unit must come back"
    assert payload["train_seconds"] == 12345.6, "the unit record must be the one on disk"
    assert {r["method"] for r in back} == {"FIFO", "Reservoir", "Sequential"}
    # the aggregate reads numeric columns, so they must come back as numbers
    ade = {r["scenario_id"]: r["ADE_m"] for r in back}
    assert ade["a" * 8 + "0001"] == pytest.approx(1.25)
    assert all(isinstance(r["seed"], int) and r["seed"] == 71001 for r in back)
    assert all(r["invalid_reason"] == "" for r in back)


def test_resume_refuses_two_rows_that_cannot_be_told_apart(tmp_path: Path) -> None:
    """A repeated identity would be averaged into one cell; that must stop the run."""
    rows = [
        _row("b" * 8 + "0001", "M3", "FIFO", 1.0),
        _row("b" * 8 + "0001", "M3", "FIFO", 9.0),
    ]
    _write_unit(tmp_path, rows)

    with pytest.raises(SystemExit) as excinfo:
        _resume_unit_rows(tmp_path, TAG, ("PIT",))
    assert "repeats a scenario identity" in str(excinfo.value)


def test_resume_refuses_a_record_without_its_rows(tmp_path: Path) -> None:
    """Skipping a unit whose rows are gone would silently shrink the matrix."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / f"{TAG}.json").write_text(json.dumps({"unit": TAG}), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        _resume_unit_rows(tmp_path, TAG, ("PIT",))
    assert "no row file" in str(excinfo.value)
