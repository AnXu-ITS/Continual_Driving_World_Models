"""Split contract: roles, provenance grouping, leak guards, duplicate audit."""

from __future__ import annotations

import pytest

from src.config import ORDER_FORWARD, ORDER_REVERSE
from src.splits import (
    SplitLeakError,
    assert_no_role_leakage,
    assign_provenance_groups,
    audit_cross_role_duplicates,
    build_splits,
    content_fingerprint,
    select_cities,
    split_hash,
    stage_sequence,
)

CITIES = ["PIT", "MIA", "ATX", "DTW"]


def _row(scenario_id, city, split="train", eligible=True, map_sha=None, slice_id=None, ts=0):
    return {
        "scenario_id": scenario_id,
        "city_name": city,
        "official_split": split,
        "eligibility_status": "eligible" if eligible else "excluded",
        "exclusion_reason": None if eligible else "insufficient_future_labels",
        "map_sha256": map_sha,
        "slice_id": slice_id,
        "raw_path": f"/data/{scenario_id}.parquet",
        "focal_track_id": "focal",
        "start_timestamp": ts,
        "end_timestamp": ts + 1_000_000_000,
    }


def _inventory(n_train=12, n_val=6, per_city=CITIES):
    rows = []
    for city in per_city:
        for i in range(n_train):
            rows.append(_row(f"{city}-tr-{i:03d}", city, "train", ts=100 + i))
        for i in range(n_val):
            rows.append(_row(f"{city}-va-{i:03d}", city, "val", ts=500 + i))
    return rows


SCALE = {
    "dev_train_per_city_target": 2,
    "dev_eval_per_city_target": 1,
    "preformal_per_city_target": 1,
    "core_per_city_target": 2,
    "return_per_city_target": 2,
    "eval_per_city_target": 2,
    "min_eval_per_city": 1,
    "min_train_pool_per_city": 1,
}


def test_stage_sequences_follow_the_protocol():
    forward = [(s["city"], s["pool"]) for s in stage_sequence(CITIES, ORDER_FORWARD)]
    reverse = [(s["city"], s["pool"]) for s in stage_sequence(CITIES, ORDER_REVERSE)]
    assert forward == [
        ("PIT", "core"), ("MIA", "core"), ("ATX", "core"), ("DTW", "core"), ("PIT", "return")
    ]
    assert reverse == [
        ("DTW", "core"), ("ATX", "core"), ("MIA", "core"), ("PIT", "core"), ("DTW", "return")
    ]
    assert [s["checkpoint_after"] for s in stage_sequence(CITIES, ORDER_FORWARD)] == [
        "M0", "M1", "M2", "M3", "M4"
    ]


def test_stage_sequence_rejects_a_wrong_city_count():
    with pytest.raises(ValueError):
        stage_sequence(["PIT", "MIA"], ORDER_FORWARD)


def test_city_selection_uses_counts_only(base_config):
    rows = _inventory()
    for row in rows:
        row["ADE_m"] = 999.0  # a model-output column must not influence selection
    selection = select_cities(
        rows, base_config.dataset, dev_train_target=2, dev_eval_target=1,
        preformal_target=1, eval_target=2, min_eval_per_city=1,
        core_target=2, return_target=2,
    )
    assert selection.cities == ["PIT", "MIA", "ATX", "DTW"]
    assert selection.sufficient


def test_city_selection_skips_a_city_below_the_rule(base_config):
    rows = [r for r in _inventory() if r["city_name"] != "MIA"]
    selection = select_cities(
        rows, base_config.dataset, dev_train_target=2, dev_eval_target=1,
        preformal_target=1, eval_target=2, min_eval_per_city=1,
        core_target=2, return_target=2,
    )
    assert "MIA" not in selection.cities
    assert not selection.sufficient  # only three cities qualify
    assert "blocking_condition" in selection.report


def test_hash_bucket_grouping_is_used_when_map_content_is_per_scenario(base_config):
    rows = [dict(r, map_sha256=f"sha-{r['scenario_id']}") for r in _inventory()]
    grouped, source, report = assign_provenance_groups(rows, base_config.dataset)
    assert source == "hash_bucket"
    assert "map_sha" in report
    groups = {r["provenance_group_id"] for r in grouped}
    assert len(groups) > 1
    # A scenario's group never depends on its role.
    for row in grouped:
        assert row["city_name"] in row["provenance_group_id"]


def test_slice_id_grouping_is_used_when_available(base_config):
    rows = [
        dict(r, slice_id=f"slice-{(i // 3)}")
        for i, r in enumerate(_inventory())
    ]
    grouped, source, _ = assign_provenance_groups(rows, base_config.dataset)
    assert source == "slice_id"
    assert all(r["provenance_group_id"].startswith("slice:") for r in grouped)


def test_roles_are_disjoint_and_groups_do_not_cross(base_config):
    rows = _inventory(n_train=20, n_val=8)
    result = build_splits(rows, base_config.dataset, scale=SCALE)
    assert len(result.cities) == 4
    assert_no_role_leakage(result.rows)

    seen = {}
    for row in result.rows:
        key = f"{row['role']}:{row['pool']}" if row.get("pool") else row["role"]
        seen.setdefault(row["scenario_id"], set()).add(key)
    assert all(len(v) == 1 for v in seen.values())

    group_roles = {}
    for row in result.rows:
        if row["role"] == "unused":
            continue
        key = f"{row['role']}:{row['pool']}" if row.get("pool") else row["role"]
        group_roles.setdefault(row["provenance_group_id"], set()).add(key)
    assert all(len(v) == 1 for v in group_roles.values())


def test_leak_guard_raises_on_a_deliberate_cross_role_group():
    rows = [
        {"scenario_id": "a", "role": "formal_training", "pool": "core", "provenance_group_id": "g1"},
        {"scenario_id": "b", "role": "formal_evaluation", "pool": None, "provenance_group_id": "g1"},
    ]
    with pytest.raises(SplitLeakError):
        assert_no_role_leakage(rows)
    rows = [
        {"scenario_id": "a", "role": "formal_training", "pool": "core", "provenance_group_id": "g1"},
        {"scenario_id": "a", "role": "formal_evaluation", "pool": None, "provenance_group_id": "g2"},
    ]
    with pytest.raises(SplitLeakError):
        assert_no_role_leakage(rows)


def test_cross_role_duplicate_keeps_the_evaluation_side():
    train = _row("dup-1", "PIT", "train", ts=42)
    val = _row("dup-2", "PIT", "val", ts=42)
    train["role"], train["pool"] = "formal_training", "core"
    val["role"], val["pool"] = "formal_evaluation", None
    for row in (train, val):
        row["raw_sha256"] = "identical-bytes"
        row["content_fingerprint"] = content_fingerprint(row)
    assert train["content_fingerprint"] == val["content_fingerprint"]

    rows, report = audit_cross_role_duplicates([train, val])
    by_id = {r["scenario_id"]: r for r in rows}
    assert by_id["dup-2"]["role"] == "formal_evaluation"
    assert by_id["dup-1"]["role"] == "unused"
    assert by_id["dup-1"]["exclusion_reason"] == "cross_role_duplicate"
    assert report["rows_moved_to_unused"] == 1
    assert report["mode"] == "raw_sha256"


def test_duplicate_audit_is_skipped_without_content_hashes_and_says_so():
    train = _row("nodup-1", "PIT", "train")
    val = _row("nodup-2", "PIT", "val")
    train["role"], train["pool"] = "formal_training", "core"
    val["role"], val["pool"] = "formal_evaluation", None
    for row in (train, val):
        row["content_fingerprint"] = content_fingerprint(row)
    assert train["content_fingerprint"] is None
    rows, report = audit_cross_role_duplicates([train, val])
    assert report["mode"] == "skipped_missing_raw_sha256"
    assert report["rows_moved_to_unused"] == 0
    assert {r["role"] for r in rows} == {"formal_training", "formal_evaluation"}


def test_split_hash_is_order_independent_but_content_sensitive(base_config):
    rows = _inventory(n_train=14, n_val=6)
    result = build_splits(rows, base_config.dataset, scale=SCALE)
    assert split_hash(result.rows) == result.split_hash
    shuffled = list(reversed(result.rows))
    assert split_hash(shuffled) == result.split_hash

    # Mutate a row that actually carries an assigned role. rows[0] happens to be an
    # `unused` row, so setting its role to "unused" was a no-op and the assertion could
    # not fail meaningfully.
    target = next(i for i, r in enumerate(result.rows) if r.get("role") != "unused")
    changed = [dict(r) for r in result.rows]
    changed[target]["role"] = "unused"
    assert split_hash(changed) != result.split_hash

    # The pool must matter too, not just the role.
    assigned = next(i for i, r in enumerate(result.rows)
                    if r.get("role") != "unused" and r.get("pool") is not None)
    changed2 = [dict(r) for r in result.rows]
    changed2[assigned]["pool"] = "some_other_pool"
    assert split_hash(changed2) != result.split_hash


def test_ineligible_rows_are_kept_visible(base_config):
    rows = _inventory(n_train=14, n_val=6)
    rows.append(_row("bad-1", "PIT", "train", eligible=False))
    result = build_splits(rows, base_config.dataset, scale=SCALE)
    bad = [r for r in result.rows if r["scenario_id"] == "bad-1"]
    assert bad and bad[0]["eligibility_status"] == "excluded"
    assert bad[0]["exclusion_reason"] == "insufficient_future_labels"


def test_provenance_disclosure_is_recorded(base_config):
    rows = [dict(r, map_sha256=f"sha-{r['scenario_id']}") for r in _inventory(n_train=14, n_val=6)]
    result = build_splits(rows, base_config.dataset, scale=SCALE)
    assert result.report["provenance_group_source"] in ("hash_bucket", "slice_id", "map_sha")
    assert "disclosure" in result.report
    if result.report["provenance_group_source"] == "hash_bucket":
        assert result.report["recording_disjointness_verified"] is False
