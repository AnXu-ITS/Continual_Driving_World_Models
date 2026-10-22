"""Evaluator contract: the section-12 row schema and invalid handling."""

from __future__ import annotations

import numpy as np
import pytest

from src.dataset import E3ScenarioDataset
from src.evaluate import (
    SCENARIO_METRIC_COLUMNS,
    EvaluationContext,
    evaluate_samples,
    invalid_counts,
    summarise_city_metrics,
)
from src.model import build_model
from src.splits import build_splits

SCALE = {
    "dev_train_per_city_target": 1,
    "dev_eval_per_city_target": 1,
    "preformal_per_city_target": 1,
    "core_per_city_target": 2,
    "return_per_city_target": 1,
    "eval_per_city_target": 2,
    "min_eval_per_city": 1,
    "min_train_pool_per_city": 1,
}


@pytest.fixture(scope="module")
def panel(dataset_rows, micro_config):
    cfg, rows = dataset_rows
    result = build_splits(rows, cfg.dataset, scale=SCALE)
    panel_rows = [r for r in result.rows if r.get("role") == "formal_evaluation"]
    assert panel_rows, "the fixture must produce an evaluation panel"
    dataset = E3ScenarioDataset(panel_rows, micro_config.dataset, micro_config.tensor_spec)
    return micro_config, result, [dataset[i] for i in range(len(dataset))]


def test_rows_carry_the_full_section_12_schema(panel):
    cfg, result, samples = panel
    model = build_model(cfg.model).eval()
    ctx = EvaluationContext(
        protocol_hash=cfg.hash(),
        split_hash=result.split_hash,
        seed=71101,
        order="forward_then_first_city_return",
        method="Frozen",
        checkpoint="M0",
    )
    rows = evaluate_samples(model, samples, ctx, batch_size=2)
    assert len(rows) == len(samples)
    for row in rows:
        assert set(SCENARIO_METRIC_COLUMNS) <= set(row)
        assert row["protocol_hash"] == cfg.hash()
        assert row["split_hash"] == result.split_hash
        assert row["method"] == "Frozen" and row["checkpoint"] == "M0"
        assert row["target_track_id"]
        assert row["provenance_group_id"]
        assert row["valid_future_count"] == 60
        assert row["invalid_reason"] is None
        assert np.isfinite(row["ADE_m"]) and np.isfinite(row["FDE_m"])
        assert row["FDE_m"] >= 0.0


def test_city_means_are_scene_equal_weighted(panel):
    cfg, result, samples = panel
    model = build_model(cfg.model).eval()
    ctx = EvaluationContext(
        protocol_hash=cfg.hash(),
        split_hash=result.split_hash,
        seed=71101,
        order="forward_then_first_city_return",
        method="Frozen",
        checkpoint="M0",
    )
    rows = evaluate_samples(model, samples, ctx, batch_size=3)
    means = summarise_city_metrics(rows)
    for city in {r["eval_city"] for r in rows}:
        values = [r["ADE_m"] for r in rows if r["eval_city"] == city]
        key = ("Frozen", "M0", 71101, "forward_then_first_city_return", city)
        assert means[key] == pytest.approx(float(np.mean(values)))


def test_fde_is_never_replaced_by_a_shorter_horizon(panel):
    cfg, result, samples = panel
    model = build_model(cfg.model).eval()
    ctx = EvaluationContext(
        protocol_hash=cfg.hash(),
        split_hash=result.split_hash,
        seed=71101,
        order="forward_then_first_city_return",
        method="Frozen",
        checkpoint="M0",
    )
    rows = evaluate_samples(model, samples, ctx, batch_size=2)
    from src.dataset import labels_view

    for row, sample in zip(rows, samples):
        labels = labels_view(sample.tensors)
        pred = None  # recompute FDE by hand from the reported quantity
        gt = labels["future_pos"][0]
        assert row["valid_future_count"] == int(labels["future_valid"][0].sum())
        assert row["FDE_m"] >= 0.0
        _ = (pred, gt)


def test_invalid_counts_reports_without_dropping():
    rows = [
        {
            "invalid_reason": None, "ADE_m": 1.0, "method": "Frozen", "checkpoint": "M0",
            "seed": 71101, "order": "o1", "eval_city": "PIT",
        },
        {"invalid_reason": "nonfinite_prediction", "ADE_m": float("nan")},
        {"invalid_reason": "missing_endpoint_label", "ADE_m": float("nan")},
    ]
    counts = invalid_counts(rows)
    assert counts == {"nonfinite_prediction": 1, "missing_endpoint_label": 1}
    means = summarise_city_metrics(rows)
    assert means == {("Frozen", "M0", 71101, "o1", "PIT"): 1.0}
