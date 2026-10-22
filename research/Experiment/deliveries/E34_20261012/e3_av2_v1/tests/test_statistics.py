"""Aggregation and paired effect on hand-built rows.

The rows are generated from a closed-form error model, so every reported number
below can be reproduced with a pen: the FIFO/Reservoir contrast is exactly the
constant offset used to build the two arms.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import statistics as st
from src.config import ORDER_FORWARD, ORDER_REVERSE

CITIES = ["PIT", "MIA", "ATX", "DTW"]
SEEDS = [1, 2]
ORDERS = [ORDER_FORWARD, ORDER_REVERSE]
CHECKPOINTS = ["M0", "M1", "M2", "M3"]
CKPT_INDEX = {name: i for i, name in enumerate(CHECKPOINTS)}
CITY_INDEX = {name: i for i, name in enumerate(CITIES)}
GROUPS_PER_CITY = 3
SCENARIOS_PER_GROUP = 2
RESERVOIR_ADVANTAGE = 0.5  # Reservoir is lower by exactly this much


def _value(method: str, checkpoint: str, city: str, seed: int) -> float:
    base = 10.0 - 0.5 * CKPT_INDEX[checkpoint] + 0.1 * CITY_INDEX[city] + 0.01 * seed
    if method == "Reservoir":
        return base - RESERVOIR_ADVANTAGE
    return base


def build_rows(methods=("FIFO", "Reservoir")) -> list:
    rows = []
    for method in methods:
        for seed in SEEDS:
            for order in ORDERS:
                for checkpoint in CHECKPOINTS:
                    for city in CITIES:
                        value = _value(method, checkpoint, city, seed)
                        for g in range(GROUPS_PER_CITY):
                            for k in range(SCENARIOS_PER_GROUP):
                                rows.append(
                                    {
                                        "seed": seed,
                                        "order": order,
                                        "method": method,
                                        "checkpoint": checkpoint,
                                        "eval_city": city,
                                        # scenario ids are method independent: the
                                        # paired design compares the same panel.
                                        "scenario_id": f"{seed}-{checkpoint}-{city}-g{g}-{k}",
                                        "provenance_group_id": f"{city}-g{g}",
                                        "ADE_m": value,
                                        "FDE_m": value * 2.0,
                                        "invalid_reason": None,
                                    }
                                )
    return rows


def test_city_order_seed_means_are_reproducible_by_hand():
    rows = build_rows()
    means = st.city_order_seed_means(rows)
    key = ("FIFO", "M3", 1, ORDER_FORWARD, "PIT")
    assert means[key] == pytest.approx(_value("FIFO", "M3", "PIT", 1))
    # methods x seeds x orders x checkpoints x cities
    assert len(means) == 2 * 2 * 2 * 4 * 4


def test_city_means_are_scenario_equal_weighted():
    rows = [
        {
            "seed": 1,
            "order": ORDER_FORWARD,
            "method": "FIFO",
            "checkpoint": "M3",
            "eval_city": "PIT",
            "scenario_id": "big-1",
            "provenance_group_id": "big",
            "ADE_m": 10.0,
            "invalid_reason": None,
        },
        {
            "seed": 1,
            "order": ORDER_FORWARD,
            "method": "FIFO",
            "checkpoint": "M3",
            "eval_city": "PIT",
            "scenario_id": "big-2",
            "provenance_group_id": "big",
            "ADE_m": 10.0,
            "invalid_reason": None,
        },
        {
            "seed": 1,
            "order": ORDER_FORWARD,
            "method": "FIFO",
            "checkpoint": "M3",
            "eval_city": "PIT",
            "scenario_id": "small-1",
            "provenance_group_id": "small",
            "ADE_m": 0.0,
            "invalid_reason": None,
        },
    ]
    means = st.city_order_seed_means(rows)
    assert means[("FIFO", "M3", 1, ORDER_FORWARD, "PIT")] == pytest.approx(20.0 / 3.0)


def test_paired_effect_reproduces_the_hand_value():
    rows = build_rows()
    value = st.paired_effect_from_rows(
        rows, "FIFO", "Reservoir", CITIES, SEEDS, ORDERS, checkpoint="M3"
    )
    assert value == pytest.approx(RESERVOIR_ADVANTAGE)


def test_same_method_contrast_is_exactly_zero():
    rows = build_rows()
    assert (
        st.paired_effect_from_rows(
            rows, "FIFO", "FIFO", CITIES, SEEDS, ORDERS, checkpoint="M3"
        )
        == 0.0
    )


def test_row_order_does_not_change_the_result():
    rows = build_rows()
    shuffled = list(rows)
    np.random.default_rng(0).shuffle(shuffled)
    a = st.paired_effect_from_rows(rows, "FIFO", "Reservoir", CITIES, SEEDS, ORDERS, "M3")
    b = st.paired_effect_from_rows(shuffled, "FIFO", "Reservoir", CITIES, SEEDS, ORDERS, "M3")
    assert a == b


def test_missing_pair_raises_instead_of_being_dropped():
    rows = build_rows()
    broken = [
        r
        for r in rows
        if not (
            r["method"] == "Reservoir"
            and r["eval_city"] == "ATX"
            and r["seed"] == 2
            and r["checkpoint"] == "M3"
        )
    ]
    with pytest.raises(st.PairingError):
        st.paired_effect_from_rows(
            broken, "FIFO", "Reservoir", CITIES, SEEDS, ORDERS, checkpoint="M3"
        )


def test_forgetting_is_relative_to_first_mastery():
    rows = build_rows()
    table = st.forgetting_table(rows, CITIES, "FIFO", SEEDS, ORDERS, checkpoint="M3")
    # O1 learns PIT at M0, MIA at M1, ATX at M2, DTW at M3.
    assert table[(1, ORDER_FORWARD, "PIT")] == pytest.approx(
        _value("FIFO", "M3", "PIT", 1) - _value("FIFO", "M0", "PIT", 1)
    )
    assert table[(1, ORDER_FORWARD, "PIT")] == pytest.approx(-1.5)
    assert table[(1, ORDER_FORWARD, "DTW")] == pytest.approx(0.0)
    # O2 learns DTW at M0 and PIT at M3.
    assert table[(1, ORDER_REVERSE, "DTW")] == pytest.approx(-1.5)
    assert table[(1, ORDER_REVERSE, "PIT")] == pytest.approx(0.0)


def test_old_city_sets_follow_the_order():
    assert st.old_cities_for_order(CITIES, ORDER_FORWARD) == ["PIT", "MIA", "ATX"]
    assert st.old_cities_for_order(CITIES, ORDER_REVERSE) == ["DTW", "ATX", "MIA"]


def test_bootstrap_point_matches_the_hand_value_and_interval_is_degenerate_when_constant():
    rows = build_rows()
    result = st.bootstrap_from_rows(
        rows,
        "FIFO",
        "Reservoir",
        CITIES,
        SEEDS,
        ORDERS,
        checkpoint="M3",
        resamples=200,
        rng_seed=91301,
    )
    assert result["point"] == pytest.approx(RESERVOIR_ADVANTAGE)
    # Every scenario inside a cell has the same value, so resampling cannot move
    # the estimate: the interval must collapse onto the point.
    assert result["ci_low"] == pytest.approx(RESERVOIR_ADVANTAGE)
    assert result["ci_high"] == pytest.approx(RESERVOIR_ADVANTAGE)
    assert result["resamples"] == 200
    assert result["group_draw_shared_across_orders"] is True


def test_bootstrap_reflects_group_level_variation():
    rng = np.random.default_rng(4)
    group_effect = {}
    for seed in SEEDS:
        for order in ORDERS:
            for city in CITIES:
                for g in range(GROUPS_PER_CITY):
                    group_effect[(seed, order, city, g)] = rng.normal(0.0, 1.0)
    rows = []
    for method in ("FIFO", "Reservoir"):
        for seed in SEEDS:
            for order in ORDERS:
                for city in CITIES:
                    for g in range(GROUPS_PER_CITY):
                        base = 10.0 + group_effect[(seed, order, city, g)] + 0.01 * seed
                        for k in range(SCENARIOS_PER_GROUP):
                            value = base - (
                                RESERVOIR_ADVANTAGE if method == "Reservoir" else 0.0
                            )
                            rows.append(
                                {
                                    "seed": seed,
                                    "order": order,
                                    "method": method,
                                    "checkpoint": "M3",
                                    "eval_city": city,
                                    "scenario_id": f"{seed}-{city}-g{g}-{k}",
                                    "provenance_group_id": f"{city}-g{g}",
                                    "ADE_m": value,
                                    "invalid_reason": None,
                                }
                            )
    result = st.bootstrap_from_rows(
        rows, "FIFO", "Reservoir", CITIES, SEEDS, ORDERS, checkpoint="M3", resamples=500
    )
    assert result["point"] == pytest.approx(RESERVOIR_ADVANTAGE, abs=1e-9)
    assert result["ci_low"] <= result["point"] <= result["ci_high"]
    assert result["ci_high"] - result["ci_low"] > 0.0


def test_invalid_rows_are_counted_not_silently_dropped():
    rows = build_rows()
    rows.append(
        {
            "seed": 1,
            "order": ORDER_FORWARD,
            "method": "FIFO",
            "checkpoint": "M3",
            "eval_city": "PIT",
            "scenario_id": "invalid-1",
            "provenance_group_id": "PIT-g0",
            "ADE_m": float("nan"),
            "invalid_reason": "nonfinite_prediction",
        }
    )
    records, invalid = st.rows_to_scenario_errors(rows)
    assert invalid == {"nonfinite_prediction": 1}
    assert all(r.scenario_id != "invalid-1" for r in records)
    assert len(records) == len(rows) - 1


def test_aulc_trapezoid_is_hand_computable():
    updates = [0, 250, 500, 750, 1000]
    values = [4.0, 3.0, 2.0, 1.0, 0.0]
    assert st.aulc(updates, values, normalise=False) == pytest.approx(2000.0)
    assert st.aulc(updates, values, normalise=True) == pytest.approx(2.0)
    assert st.aulc(updates, [4.0] * 5, normalise=True) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        st.aulc([0, 0], [1.0, 2.0])


def test_return_snapshot_schedule_matches_the_protocol_and_scales():
    from src.train import return_snapshot_schedule

    assert return_snapshot_schedule(1000) == (0, 250, 500, 750, 1000)
    assert return_snapshot_schedule(2000) == (0, 500, 1000, 1500, 2000)
    assert return_snapshot_schedule(1) == (0, 1)
    assert return_snapshot_schedule(4) == (0, 1, 2, 3, 4)


def test_module_self_check_passes():
    st._selftest()
