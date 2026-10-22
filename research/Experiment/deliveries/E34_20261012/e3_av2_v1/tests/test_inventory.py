"""Inventory contract: every file is recorded, nothing is silently skipped."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from src.config import ExperimentConfig
from src.inventory import INVENTORY_COLUMNS, build_inventory, discover_scenarios, write_inventory
from src.synthetic import ScenarioSpec, build_synthetic_dataset, make_map, make_scenario, write_scenario


def test_discover_finds_both_published_layouts(tmp_path):
    archive = tmp_path / "archive"
    write_scenario(make_scenario("a-1", "PIT", seed=1), archive, map_json=make_map(1), layout="archive")
    flat = tmp_path / "flat"
    write_scenario(make_scenario("b-1", "MIA", seed=2), flat, map_json=make_map(2), layout="flat")
    assert [p.name for p in discover_scenarios(archive)] == ["scenario_a-1.parquet"]
    assert [p.name for p in discover_scenarios(flat)] == ["b-1.parquet"]


def test_inventory_row_schema_is_complete(dataset_rows):
    cfg, rows = dataset_rows
    assert rows, "inventory must not be empty"
    assert set(INVENTORY_COLUMNS) <= set(rows[0])
    for row in rows:
        assert row["eligibility_status"] in ("eligible", "excluded")
        if row["eligibility_status"] == "excluded":
            assert row["exclusion_reason"]
        assert row["scenario_id"]
        assert row["city_name"]
        assert row["raw_path"]


def test_ineligible_files_stay_visible_with_a_reason(tmp_path):
    root = tmp_path / "ds"
    cfg = ExperimentConfig()
    write_scenario(
        make_scenario("good-1", "PIT", seed=3),
        root / "train",
        map_json=make_map(3, origin=(587000.0, 4474000.0)),
        layout="archive",
    )
    write_scenario(
        make_scenario("bad-1", "PIT", seed=4, spec=ScenarioSpec(missing_future_tail=4)),
        root / "train",
        map_json=make_map(4, origin=(587000.0, 4474000.0)),
        layout="archive",
    )
    write_scenario(
        make_scenario("nomap-1", "PIT", seed=5),
        root / "train",
        map_json=None,
        layout="archive",
    )
    dataset_cfg = dataclasses.replace(cfg.dataset, root=str(root))
    rows = build_inventory(dataset_cfg, splits=(("train", "train"),), hash_files=True)
    by_id = {r["scenario_id"]: r for r in rows}
    assert set(by_id) == {"good-1", "bad-1", "nomap-1"}
    assert by_id["good-1"]["eligibility_status"] == "eligible"
    assert by_id["bad-1"]["exclusion_reason"] == "insufficient_future_labels"
    assert by_id["nomap-1"]["exclusion_reason"] == "map_missing"
    assert by_id["good-1"]["raw_sha256"] and by_id["good-1"]["map_sha256"]
    assert by_id["nomap-1"]["map_present"] is False


def test_discovery_of_an_empty_root_is_not_an_error(tmp_path):
    cfg = ExperimentConfig()
    dataset_cfg = dataclasses.replace(cfg.dataset, root=str(tmp_path))
    (tmp_path / "train").mkdir()
    rows = build_inventory(dataset_cfg, splits=(("train", "train"),), hash_files=False)
    assert rows == []


def test_write_inventory_summarises_exclusions(tmp_path):
    rows = [
        {
            **{name: None for name in INVENTORY_COLUMNS},
            "scenario_id": "a",
            "city_name": "PIT",
            "eligibility_status": "eligible",
            "exclusion_reason": None,
        },
        {
            **{name: None for name in INVENTORY_COLUMNS},
            "scenario_id": "b",
            "city_name": "PIT",
            "eligibility_status": "excluded",
            "exclusion_reason": "map_missing",
        },
    ]
    paths = write_inventory(rows, tmp_path / "inv", extra_metadata={"source": "unit"})
    summary = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert summary["n_files"] == 2
    assert summary["n_eligible"] == 1
    assert summary["exclusion_counts"] == {"map_missing": 1}
    assert summary["source"] == "unit"
    assert Path(paths["parquet"]).exists()
