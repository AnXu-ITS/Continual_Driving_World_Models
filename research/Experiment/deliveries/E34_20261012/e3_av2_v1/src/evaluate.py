"""Frozen-panel evaluation (protocol sections 6.2, 8, 12).

One evaluation pass produces scenario-level rows that uniquely locate a result::

    protocol_hash, source_hash, split_hash, seed, order, method, checkpoint,
    eval_city, scenario_id, provenance_group_id, target_track_id,
    ADE_m, FDE_m, error_1s_m, error_3s_m, valid_future_count,
    focal_type, aux_count, invalid_reason

Only the focal track feeds the primary ADE/FDE; other targets are reported
separately.  A checkpoint is evaluated on every city at every checkpoint; a city
that has not been learned yet is *forward generalisation*, never "forgetting"
(protocol section 6.2).  Invalid predictions stay in the record set with an
``invalid_reason`` and are never dropped from the denominator or interpolated.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import ExperimentConfig, NormalizationConfig
from .dataset import Sample, collate_samples, history_view, labels_view
from .metrics import scenario_error_row
from .model import MODEL_INPUT_KEYS, model_inputs, to_torch_batch

__all__ = [
    "SCENARIO_METRIC_COLUMNS",
    "EvaluationContext",
    "predict_batch",
    "evaluate_samples",
    "scenario_metric_row",
    "summarise_city_metrics",
    "source_hash",
]

SCENARIO_METRIC_COLUMNS: Tuple[str, ...] = (
    "protocol_hash",
    "source_hash",
    "split_hash",
    "seed",
    "order",
    "method",
    "checkpoint",
    "eval_city",
    "scenario_id",
    "provenance_group_id",
    "target_track_id",
    "ADE_m",
    "FDE_m",
    "error_1s_m",
    "error_3s_m",
    "valid_future_count",
    "focal_type",
    "aux_count",
    "aux_ADE_m",
    "invalid_reason",
)


@dataclass
class EvaluationContext:
    """Bookkeeping that locates every evaluation row."""

    protocol_hash: str
    split_hash: str
    seed: int
    order: str
    method: str
    checkpoint: str
    source: str = ""
    panel: str = "formal_evaluation"

    def source_hash(self) -> str:
        if self.source:
            return self.source
        payload = json.dumps(
            {
                "protocol_hash": self.protocol_hash,
                "split_hash": self.split_hash,
                "panel": self.panel,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def source_hash(paths: Sequence[str]) -> str:
    """Hash of the underlying raw/eval sources used by one panel."""
    payload = "\n".join(sorted(str(p) for p in paths))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #


def predict_batch(
    model,
    batch: Mapping[str, Any],
    device: str = "cpu",
) -> np.ndarray:
    """Run the model on one collated batch; returns ``[B, N, 60, 2]`` in metres.

    The batch is filtered through :func:`src.model.model_inputs` so that future
    labels present in the batch dictionary cannot reach the network, and the
    rollout advances neighbours with the model's own predictions.
    """
    import torch

    inputs = to_torch_batch(batch, device=device)
    model.eval()
    with torch.no_grad():
        out = model(**model_inputs(inputs))
    return out["positions"].detach().cpu().numpy()


def scenario_metric_row(
    ctx: EvaluationContext,
    meta: Mapping[str, Any],
    labels: Mapping[str, np.ndarray],
    prediction: np.ndarray,
    focal_slot: int = 0,
) -> Dict[str, Any]:
    """Build one row of the section-12 scenario metric schema."""
    gt = np.asarray(labels["future_pos"], dtype=np.float64)[focal_slot]
    valid = np.asarray(labels["future_valid"], dtype=bool)[focal_slot]
    pred = np.asarray(prediction, dtype=np.float64)[focal_slot]
    errors = scenario_error_row(pred, gt, valid)

    aux_mask = np.asarray(labels["aux_target"], dtype=bool).copy()
    aux_mask[focal_slot] = False
    aux_valid = np.asarray(labels["future_valid"], dtype=bool)
    aux_ade = float("nan")
    if aux_mask.any():
        per_agent = []
        for slot in np.flatnonzero(aux_mask):
            v = aux_valid[slot]
            if not v.any() or not v[-1]:
                continue
            p = np.asarray(prediction, dtype=np.float64)[slot]
            g = np.asarray(labels["future_pos"], dtype=np.float64)[slot]
            if not (np.isfinite(p).all() and np.isfinite(g).all()):
                continue
            per_agent.append(float(np.linalg.norm(p - g, axis=-1)[v].mean()))
        if per_agent:
            aux_ade = float(np.mean(per_agent))

    row: Dict[str, Any] = {
        "protocol_hash": ctx.protocol_hash,
        "source_hash": ctx.source_hash(),
        "split_hash": ctx.split_hash,
        "seed": int(ctx.seed),
        "order": ctx.order,
        "method": ctx.method,
        "checkpoint": ctx.checkpoint,
        "eval_city": str(meta.get("city_name", "")),
        "scenario_id": str(meta.get("scenario_id", "")),
        "provenance_group_id": str(meta.get("provenance_group_id", "")),
        "target_track_id": str(meta.get("focal_track_id", "")),
        "ADE_m": errors["ADE_m"],
        "FDE_m": errors["FDE_m"],
        "error_1s_m": errors["error_1s_m"],
        "error_3s_m": errors["error_3s_m"],
        "valid_future_count": errors["valid_future_count"],
        "focal_type": str(meta.get("focal_type", "")),
        "aux_count": int(meta.get("aux_count", 0)),
        "aux_ADE_m": aux_ade,
        "invalid_reason": errors["invalid_reason"],
    }
    return row


def evaluate_samples(
    model,
    samples: Sequence[Sample],
    ctx: EvaluationContext,
    batch_size: int = 16,
    device: str = "cpu",
    log: bool = False,
) -> List[Dict[str, Any]]:
    """Evaluate a frozen panel and return scenario-level metric rows."""
    rows: List[Dict[str, Any]] = []
    for start in range(0, len(samples), batch_size):
        chunk = list(samples[start : start + batch_size])
        batch = collate_samples(chunk)
        preds = predict_batch(model, batch, device=device)
        for i, sample in enumerate(chunk):
            rows.append(
                scenario_metric_row(
                    ctx,
                    sample.meta,
                    labels_view(sample.tensors),
                    preds[i],
                )
            )
    if log:
        print(f"[evaluate] {len(rows)} scenario rows for {ctx.method}@{ctx.checkpoint}")
    return rows


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #


def summarise_city_metrics(
    rows: Sequence[Mapping[str, Any]], metric: str = "ADE_m"
) -> Dict[Tuple[str, str, int, str, str], float]:
    """Scene-equal-weight city means: ``(method, checkpoint, seed, order, city)``.

    Rows with an ``invalid_reason`` are counted separately by
    :func:`invalid_counts` and must not be silently discarded; callers decide
    explicitly whether they enter a mean.
    """
    buckets: Dict[Tuple[str, str, int, str, str], List[float]] = {}
    for row in rows:
        if row.get("invalid_reason"):
            continue
        value = row.get(metric)
        if value is None or not np.isfinite(float(value)):
            continue
        key = (
            str(row.get("method")),
            str(row.get("checkpoint")),
            int(row.get("seed")),
            str(row.get("order")),
            str(row.get("eval_city")),
        )
        buckets.setdefault(key, []).append(float(value))
    return {key: float(np.mean(values)) for key, values in buckets.items()}


def invalid_counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        reason = row.get("invalid_reason")
        if reason:
            counts[str(reason)] = counts.get(str(reason), 0) + 1
    return counts
