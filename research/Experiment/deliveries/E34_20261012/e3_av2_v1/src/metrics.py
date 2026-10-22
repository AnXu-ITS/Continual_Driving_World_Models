"""Metric primitives in metres (protocol section 8.1).

All primary metrics are recomputed in metre coordinates; the normalised training
loss is never used as a substitute.  Index conventions follow the protocol:

* ``h = 1..60`` are the 60 future samples at 10 Hz;
* array index ``i = h - 1``;
* ``ADE`` averages the 60 per-step distances, ``FDE`` is the distance at
  ``h = 60`` (index 59) and is **never** replaced by the last visible label;
* 1 s / 3 s errors are the distances at ``h = 10`` and ``h = 30``.

A non-finite prediction is an invalid record: it is reported as such and is
never dropped from the denominator nor interpolated (protocol section 9.2).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import FUTURE_STEPS, HISTORY_STEPS

__all__ = [
    "HORIZON_INDEX",
    "masked_mean",
    "ade",
    "fde",
    "displacement_error_at",
    "horizon_errors",
    "constant_velocity_baseline",
    "scenario_error_row",
    "check_finite",
    "INVALID_REASONS",
]

#: 1-based horizon (in samples of 0.1 s) -> 0-based index into the future array.
HORIZON_INDEX: Dict[str, int] = {"1s": 9, "3s": 29, "6s": 59}

INVALID_REASONS: Tuple[str, ...] = (
    "nonfinite_prediction",
    "nonfinite_label",
    "missing_endpoint_label",
    "no_valid_future",
    "shape_mismatch",
)


def masked_mean(values: np.ndarray, mask: np.ndarray, axis=-1) -> np.ndarray:
    """Mean over ``mask`` with zero weight where the mask is False.

    Returns ``nan`` when a reduction has no valid element, so a silent zero can
    never masquerade as a perfect prediction.
    """
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    m = np.broadcast_to(m, v.shape)
    counts = m.sum(axis=axis)
    total = np.where(m, v, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / counts
    return np.where(counts > 0, out, np.nan)


def _distances(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: prediction {p.shape} vs label {g.shape}")
    if p.shape[-1] != 2:
        raise ValueError("positions must have a final axis of size 2")
    return np.linalg.norm(p - g, axis=-1)


def ade(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Average displacement error over valid future samples, in metres."""
    d = _distances(pred, gt)
    if mask is None:
        return d.mean(axis=-1)
    return masked_mean(d, np.asarray(mask, dtype=bool), axis=-1)


def fde(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
    endpoint_index: int = FUTURE_STEPS - 1,
) -> np.ndarray:
    """Final displacement error at ``h = 60``.

    Raises if the endpoint label is unavailable and a mask is supplied: protocol
    section 8.1 forbids substituting the last visible step for the 6 s FDE.
    """
    d = _distances(pred, gt)
    if mask is None:
        return d[..., endpoint_index]
    m = np.asarray(mask, dtype=bool)
    if not np.all(m[..., endpoint_index]):
        raise ValueError(
            "endpoint label is missing; the 6 s FDE must not be replaced by the "
            "last visible step"
        )
    return d[..., endpoint_index]


def displacement_error_at(
    pred: np.ndarray, gt: np.ndarray, index: int, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    d = _distances(pred, gt)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.all(m[..., index]):
            raise ValueError(f"label missing at future index {index}")
    return d[..., index]


def horizon_errors(
    pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None
) -> Dict[str, np.ndarray]:
    return {
        name: displacement_error_at(pred, gt, index, mask)
        for name, index in HORIZON_INDEX.items()
    }


def constant_velocity_baseline(
    history_xy: np.ndarray,
    history_valid: np.ndarray,
    n_future: int = FUTURE_STEPS,
    dt: float = 0.1,
    use_state_velocity: Optional[np.ndarray] = None,
) -> np.ndarray:
    """No-training reference predictor (protocol section 5.5).

    The velocity is the finite difference of the last two valid history
    positions, or the provided last state velocity.  Fewer than two valid
    history points means zero velocity, which is reported by the caller rather
    than hidden.
    """
    xy = np.asarray(history_xy, dtype=np.float64)
    valid = np.asarray(history_valid, dtype=bool)
    idx = np.flatnonzero(valid & np.isfinite(xy).all(axis=1))
    if idx.size == 0:
        raise ValueError("no valid history position for the baseline")
    last = xy[idx[-1]]
    if use_state_velocity is not None:
        velocity = np.asarray(use_state_velocity, dtype=np.float64)[:2]
    elif idx.size >= 2:
        velocity = (xy[idx[-1]] - xy[idx[-2]]) / dt
    else:
        velocity = np.zeros(2, dtype=np.float64)
    steps = np.arange(1, int(n_future) + 1, dtype=np.float64)[:, None]
    return last[None, :] + velocity[None, :] * dt * steps


def check_finite(*arrays: np.ndarray) -> Optional[str]:
    """Return an invalid reason when any array holds NaN/Inf, else ``None``."""
    for arr in arrays:
        a = np.asarray(arr)
        if a.dtype.kind not in "fc":
            continue
        if not np.isfinite(a).all():
            return "nonfinite_prediction" if a.shape[-1] == 2 else "nonfinite_label"
    return None


def scenario_error_row(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    horizon_steps: Sequence[int] = (10, 30, 60),
) -> Dict[str, Any]:
    """Per-scenario error record for the focal target.

    ``pred`` and ``gt`` are ``(60, 2)`` in metres in the local frame, ``valid``
    is ``(60,)``.  The returned dict always carries ``invalid_reason``; a
    non-finite prediction yields ``invalid_reason='nonfinite_prediction'`` and
    ``NaN`` metrics rather than being removed.
    """
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    v = np.asarray(valid, dtype=bool)
    row: Dict[str, Any] = {
        "ADE_m": float("nan"),
        "FDE_m": float("nan"),
        "error_1s_m": float("nan"),
        "error_3s_m": float("nan"),
        "valid_future_count": int(np.count_nonzero(v)),
        "invalid_reason": None,
    }
    if p.shape != g.shape or p.shape[-2:] != (FUTURE_STEPS, 2):
        row["invalid_reason"] = "shape_mismatch"
        return row
    if not np.isfinite(p).all():
        row["invalid_reason"] = "nonfinite_prediction"
        return row
    if not np.isfinite(g).all():
        row["invalid_reason"] = "nonfinite_label"
        return row
    if row["valid_future_count"] == 0:
        row["invalid_reason"] = "no_valid_future"
        return row
    if not v[-1]:
        row["invalid_reason"] = "missing_endpoint_label"
        return row
    row["ADE_m"] = float(ade(p, g, v))
    row["FDE_m"] = float(fde(p, g, v))
    row["error_1s_m"] = float(displacement_error_at(p, g, HORIZON_INDEX["1s"], v))
    row["error_3s_m"] = float(displacement_error_at(p, g, HORIZON_INDEX["3s"], v))
    return row
