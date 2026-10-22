"""Metric primitives: hand-computable ADE/FDE and the constant-velocity check."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import FUTURE_STEPS
from src.metrics import (
    HORIZON_INDEX,
    ade,
    constant_velocity_baseline,
    displacement_error_at,
    fde,
    masked_mean,
    scenario_error_row,
)


def test_hand_computed_constant_offset():
    gt = np.zeros((60, 2))
    pred = np.tile(np.array([3.0, 4.0]), (60, 1))
    mask = np.ones(60, dtype=bool)
    assert ade(pred, gt, mask) == pytest.approx(5.0)
    assert fde(pred, gt, mask) == pytest.approx(5.0)
    assert displacement_error_at(pred, gt, HORIZON_INDEX["1s"], mask) == pytest.approx(5.0)


def test_hand_computed_endpoint_only_offset():
    gt = np.zeros((60, 2))
    pred = np.zeros((60, 2))
    pred[-1] = [3.0, 4.0]
    mask = np.ones(60, dtype=bool)
    assert ade(pred, gt, mask) == pytest.approx(5.0 / 60.0)
    assert fde(pred, gt, mask) == pytest.approx(5.0)


def test_masked_mean_ignores_invalid_steps_and_never_returns_a_fake_zero():
    values = np.array([1.0, 1.0, 100.0, 100.0])
    mask = np.array([True, True, False, False])
    assert masked_mean(values, mask) == pytest.approx(1.0)
    empty = np.array([False, False, False, False])
    assert np.isnan(masked_mean(values, empty))


def test_fde_refuses_to_substitute_the_last_visible_step():
    gt = np.zeros((60, 2))
    pred = np.ones((60, 2))
    mask = np.ones(60, dtype=bool)
    mask[-1] = False
    with pytest.raises(ValueError):
        fde(pred, gt, mask)


def test_scenario_row_reports_invalid_instead_of_dropping():
    gt = np.zeros((60, 2))
    pred = np.zeros((60, 2))
    pred[3, 0] = np.nan
    row = scenario_error_row(pred, gt, np.ones(60, dtype=bool))
    assert row["invalid_reason"] == "nonfinite_prediction"
    assert np.isnan(row["ADE_m"]) and np.isnan(row["FDE_m"])
    assert row["valid_future_count"] == 60

    short = scenario_error_row(np.zeros((60, 2)), gt, np.concatenate([[True] * 59, [False]]))
    assert short["invalid_reason"] == "missing_endpoint_label"
    assert short["valid_future_count"] == 59


def test_scenario_row_matches_the_protocol_formula():
    gt = np.zeros((60, 2))
    pred = np.zeros((60, 2))
    pred[9] = [1.0, 0.0]  # 1 s
    pred[29] = [0.0, 3.0]  # 3 s
    pred[59] = [4.0, 0.0]  # 6 s
    row = scenario_error_row(pred, gt, np.ones(60, dtype=bool))
    assert row["ADE_m"] == pytest.approx((1.0 + 3.0 + 4.0) / 60.0)
    assert row["FDE_m"] == pytest.approx(4.0)
    assert row["error_1s_m"] == pytest.approx(1.0)
    assert row["error_3s_m"] == pytest.approx(3.0)
    assert row["invalid_reason"] is None


def test_constant_velocity_baseline_reproduces_constant_velocity_truth():
    history = np.stack([np.arange(50) * 1.0, np.zeros(50)], axis=1)  # +10 m/s in x
    valid = np.ones(50, dtype=bool)
    pred = constant_velocity_baseline(history, valid, n_future=60, dt=0.1)
    expected = np.stack(
        [49.0 + 1.0 * np.arange(1, 61), np.zeros(60)], axis=1
    )
    assert np.allclose(pred, expected)
    assert ade(pred, expected, np.ones(60, dtype=bool)) == pytest.approx(0.0)


def test_constant_velocity_baseline_handles_a_single_valid_point():
    history = np.array([[5.0, 5.0]] + [[np.nan, np.nan]] * 4)
    valid = np.array([True, False, False, False, False])
    pred = constant_velocity_baseline(history, valid, n_future=60, dt=0.1)
    assert np.allclose(pred, [5.0, 5.0])


def test_constant_velocity_baseline_prefers_a_supplied_state_velocity():
    history = np.stack([np.arange(10) * 1.0, np.zeros(10)], axis=1)
    valid = np.ones(10, dtype=bool)
    pred = constant_velocity_baseline(
        history, valid, n_future=2, dt=0.1, use_state_velocity=np.array([2.0, 0.0])
    )
    assert pred[0, 0] == pytest.approx(9.0 + 0.2)
    assert pred[1, 0] == pytest.approx(9.0 + 0.4)


def test_horizon_indices_are_the_1_3_6_second_points():
    assert HORIZON_INDEX == {"1s": 9, "3s": 29, "6s": 59}
    assert HORIZON_INDEX["6s"] == FUTURE_STEPS - 1
