"""Regression tests for AV2 city identity (code vs published parquet name).

Real-data defect this guards
----------------------------
The published motion-forecasting parquet stores the city as a full lowercase name
("pittsburgh", "dearborn", ...), while `DatasetConfig.city_preference`, the AV2 API and
the E3 protocol use three-letter codes ("PIT", "DTW", ...). City selection looked the
configured codes up in a dict keyed by the parquet values, so with real data EVERY lookup
missed and `select_cities` returned `selected=[]`, `sufficient=False`.

That failure mode is dangerous because it is indistinguishable from a genuine
data-availability finding ("no city has enough scenarios"). Hence both the mapping and a
fail-loud guard are tested here.
"""
from __future__ import annotations

import pytest

from src import splits
from src.cities import (
    ALL_CODES,
    CODE_TO_PARQUET,
    PARQUET_TO_CODE,
    UnknownCityError,
    codes_in_preference_order,
    normalize_city,
    parquet_name,
    try_normalize_city,
    unknown_cities,
)
from src.config import DatasetConfig


# --------------------------------------------------------------------------- mapping
def test_all_six_codes_map_to_verified_parquet_names():
    """Values confirmed against the real archive on 2026-09-20."""
    assert CODE_TO_PARQUET == {
        "ATX": "austin",
        "DTW": "dearborn",
        "MIA": "miami",
        "PAO": "palo-alto",
        "PIT": "pittsburgh",
        "WDC": "washington-dc",
    }
    assert set(PARQUET_TO_CODE) == set(CODE_TO_PARQUET.values())


def test_detroit_is_dtw_never_det():
    """The protocol calls this out explicitly; Detroit is DTW."""
    assert normalize_city("dearborn") == "DTW"
    assert normalize_city("detroit") == "DTW"
    assert "DET" not in CODE_TO_PARQUET
    with pytest.raises(UnknownCityError):
        normalize_city("DET")


@pytest.mark.parametrize("value,expected", [
    ("pittsburgh", "PIT"), ("PIT", "PIT"), ("pit", "PIT"), ("Pittsburgh", "PIT"),
    ("miami", "MIA"), ("austin", "ATX"), ("dearborn", "DTW"),
    ("palo-alto", "PAO"), ("palo alto", "PAO"), ("washington-dc", "WDC"),
    ("washington dc", "WDC"), ("washington_dc", "WDC"),
])
def test_normalisation_accepts_both_spellings(value, expected):
    assert normalize_city(value) == expected


def test_normalisation_is_idempotent():
    for code in ALL_CODES:
        assert normalize_city(code) == code
        assert normalize_city(normalize_city(code)) == code
        assert normalize_city(parquet_name(code)) == code


def test_unknown_city_raises_rather_than_returning_a_sentinel():
    for bad in ("gotham", "", "   "):
        with pytest.raises(UnknownCityError):
            normalize_city(bad)
    assert try_normalize_city("gotham") is None
    assert try_normalize_city("PIT") == "PIT"


def test_parquet_name_rejects_unknown_code():
    with pytest.raises(UnknownCityError):
        parquet_name("ZZZ")


def test_preference_order_validation():
    cfg = DatasetConfig()
    mapping = codes_in_preference_order(cfg.city_preference)
    assert list(mapping) == ["PIT", "MIA", "ATX", "DTW", "PAO", "WDC"]
    assert mapping["PIT"] == "pittsburgh"
    with pytest.raises(UnknownCityError):
        codes_in_preference_order(["PIT", "NOPE"])


def test_unknown_cities_report_counts():
    got = unknown_cities(["pittsburgh", "gotham", "gotham", "austin"])
    assert got == {"gotham": 2}


# --------------------------------------------------------------------------- selection
def _rows(city_values, *, split="train", eligible=True):
    return [{
        "scenario_id": f"s{i:05d}",
        "city_name": v,
        "official_split": split,
        "eligibility_status": "eligible" if eligible else "excluded",
        "provenance_group_id": f"g{i:05d}",
    } for i, v in enumerate(city_values)]


def test_selection_works_when_rows_carry_codes():
    vals = ["PIT"] * 200 + ["MIA"] * 200 + ["ATX"] * 200 + ["DTW"] * 200
    rows = _rows(vals, split="train") + _rows(["PIT"] * 50, split="val")
    rep = splits.select_cities(rows, DatasetConfig(), dev_train_target=10,
                               dev_eval_target=5, preformal_target=2, core_target=20,
                               return_target=20, eval_target=10,
                               min_eval_per_city=5).report
    assert "PIT" in rep["selected"]


def test_selection_works_when_rows_carry_parquet_names():
    """The normaliser must bridge the two spellings, not just the code spelling."""
    vals = ["pittsburgh"] * 200 + ["miami"] * 200 + ["austin"] * 200 + ["dearborn"] * 200
    rows = _rows(vals, split="train") + _rows(["pittsburgh"] * 50, split="val")
    rep = splits.select_cities(rows, DatasetConfig(), dev_train_target=10,
                               dev_eval_target=5, preformal_target=2, core_target=20,
                               return_target=20, eval_target=10,
                               min_eval_per_city=5).report
    assert "PIT" in rep["selected"]
    assert rep["counts"]["PIT"]["train"] == 200


def test_selection_fails_loudly_when_no_configured_code_matches():
    """The exact signature of the real-data bug: data exists but no code matches."""
    rows = _rows(["gotham"] * 100, split="train")
    with pytest.raises(splits.CitySelectionError, match="do not appear as keys"):
        splits.select_cities(rows, DatasetConfig(), dev_train_target=1, dev_eval_target=1,
                             preformal_target=1, core_target=1, return_target=1,
                             eval_target=1, min_eval_per_city=1)


def test_selection_reports_zero_val_rather_than_claiming_a_code_mismatch():
    """A genuinely empty val split must give sufficient=False, NOT raise."""
    rows = _rows(["PIT"] * 500 + ["MIA"] * 500, split="train")
    rep = splits.select_cities(rows, DatasetConfig(), dev_train_target=10,
                               dev_eval_target=5, preformal_target=2, core_target=20,
                               return_target=20, eval_target=10,
                               min_eval_per_city=5).report
    assert rep["sufficient"] is False
    assert rep["selected"] == []
    # the two cities that DO have train data must show it, so the failure is clearly
    # attributable to the missing val split rather than to a code mismatch
    by_city = {d["city"]: d for d in rep["decisions"]}
    assert by_city["PIT"]["train_eligible"] == 500
    assert by_city["MIA"]["train_eligible"] == 500
    assert all(d["val_eligible"] == 0 for d in rep["decisions"])


def test_selected_cities_are_codes_not_parquet_names():
    vals = ["pittsburgh"] * 200 + ["miami"] * 200 + ["austin"] * 200 + ["dearborn"] * 200
    rows = _rows(vals, split="train") + _rows(["pittsburgh"] * 50, split="val")
    rep = splits.select_cities(rows, DatasetConfig(), dev_train_target=10,
                               dev_eval_target=5, preformal_target=2, core_target=20,
                               return_target=20, eval_target=10,
                               min_eval_per_city=5).report
    for city in rep["selected"]:
        assert city in CODE_TO_PARQUET, f"{city} is not a canonical code"
    for d in rep["decisions"]:
        assert d["parquet_name"] == CODE_TO_PARQUET[d["city"]]
