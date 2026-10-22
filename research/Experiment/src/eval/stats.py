"""统计与样本规范（§8.5）：种子配对、分层/自助置信区间、低频事件 CI。"""
from __future__ import annotations

import numpy as np


def paired_mean_diff(a: np.ndarray, b: np.ndarray) -> dict:
    """配对差（同种子/同场景），返回均值差 + 逐种子差。"""
    d = np.asarray(a) - np.asarray(b)
    if np.asarray(a).shape != np.asarray(b).shape or d.ndim != 1:
        raise ValueError("Supply matched one-dimensional per-seed effects, not pooled episodes")
    return {"mean": float(np.mean(d)), "per_seed": d,
            "bootstrap_ci": _bootstrap_ci(d)}


def _bootstrap_ci(x: np.ndarray, n: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    if x.size < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(0)
    means = np.array([rng.choice(x, size=x.size, replace=True).mean() for _ in range(n)])
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def binomial_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson 区间（适合低频碰撞/违例）；有限零碰撞不能推断真实安全。"""
    if n == 0:
        return (np.nan, np.nan)
    from statistics import NormalDist
    z = NormalDist().inv_cdf(1 - alpha / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))
