"""Rigid focal-frame transforms (protocol section 5.1).

Origin = focal position at the prediction origin (history index ``t = 49``),
x-axis = focal heading at the origin.  The *same* transform is applied to the
history, to the future supervision and to the map.  Velocities are rotated but
never translated.

Conventions
-----------
``world_to_local``:  ``p_local = R @ (p_world - origin)``
``local_to_world``:  ``p_world = R.T @ p_local + origin``
with ``R = [[cos h, sin h], [-sin h, cos h]]`` (rotation by ``-h``).

Heading is stored as ``(sin, cos)`` of the heading *relative to the focal start
heading*; a missing heading is a data problem handled by
:func:`resolve_heading_series` and never silently invented per-frame.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

__all__ = [
    "wrap_angle",
    "focal_rotation",
    "world_to_local",
    "local_to_world",
    "focal_frame_from_history",
    "resolve_start_heading",
]


def wrap_angle(angle):
    """Wrap angle(s) to ``(-pi, pi]``."""
    arr = np.asarray(angle, dtype=np.float64)
    wrapped = (arr + np.pi) % (2.0 * np.pi) - np.pi
    # map -pi onto +pi so that the range is half-open (-pi, pi]
    wrapped = np.where(wrapped <= -np.pi, np.pi, wrapped)
    if np.isscalar(angle) or wrapped.ndim == 0:
        return float(wrapped)
    return wrapped


def focal_rotation(heading_rad: float) -> np.ndarray:
    """Return the 2x2 world->local rotation matrix ``R`` for a focal heading."""
    h = float(heading_rad)
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, s], [-s, c]], dtype=np.float64)


def world_to_local(
    points_xy: np.ndarray,
    origin_xy: Tuple[float, float] | np.ndarray,
    heading_rad: float,
    rotate_only: bool = False,
) -> np.ndarray:
    """Transform ``(..., 2)`` world coordinates into the focal local frame.

    Parameters
    ----------
    points_xy:
        Array with last axis of size 2.
    origin_xy:
        Focal start position in the world frame.
    heading_rad:
        Focal start heading in the world frame.
    rotate_only:
        When ``True`` the translation is skipped (used for velocity vectors and
        for unit tangents).
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.shape[-1] != 2:
        raise ValueError(f"expected last axis of size 2, got shape {pts.shape}")
    rot = focal_rotation(heading_rad)
    if rotate_only:
        return pts @ rot.T
    origin = np.asarray(origin_xy, dtype=np.float64).reshape(2)
    return (pts - origin) @ rot.T


def local_to_world(
    points_xy: np.ndarray,
    origin_xy: Tuple[float, float] | np.ndarray,
    heading_rad: float,
    rotate_only: bool = False,
) -> np.ndarray:
    """Exact inverse of :func:`world_to_local`."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.shape[-1] != 2:
        raise ValueError(f"expected last axis of size 2, got shape {pts.shape}")
    rot = focal_rotation(heading_rad)
    if rotate_only:
        # R is orthonormal, so the inverse rotation is the transpose.
        return pts @ rot
    origin = np.asarray(origin_xy, dtype=np.float64).reshape(2)
    return pts @ rot + origin


def focal_frame_from_history(
    history_xy: np.ndarray, history_valid: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Origin position and heading of the focal frame.

    ``history_xy`` is ``(T, 2)`` and ``history_valid`` is ``(T,)``; the origin is
    the last valid history position (protocol section 3.3 fixes that to index
    49 for eligible scenarios).
    """
    xy = np.asarray(history_xy, dtype=np.float64)
    valid = np.asarray(history_valid, dtype=bool)
    if xy.shape[0] != valid.shape[0]:
        raise ValueError("history_xy and history_valid disagree on length")
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        raise ValueError("focal has no valid history point; scenario is ineligible")
    origin = xy[idx[-1]].copy()
    heading = resolve_start_heading(xy, valid)
    return origin, heading


def resolve_start_heading(history_xy: np.ndarray, history_valid: np.ndarray) -> float:
    """Frozen fallback rule for a missing start heading (protocol section 5.1).

    The rule only uses displacement before the origin, in this fixed order:

    1. if the heading at the last valid history index is finite and present in
       the caller-supplied heading series, the caller uses it directly (this
       function is only reached when it is not);
    2. otherwise the bearing of the last two valid history positions;
    3. otherwise ``0.0`` when fewer than two valid history positions exist.

    The rule is deterministic and depends on the history only.  It is frozen at
    preprocessing time and recorded in the sample provenance.
    """
    xy = np.asarray(history_xy, dtype=np.float64)
    valid = np.asarray(history_valid, dtype=bool)
    idx = np.flatnonzero(valid & np.isfinite(xy).all(axis=1))
    if idx.size >= 2:
        delta = xy[idx[-1]] - xy[idx[-2]]
        if float(np.hypot(delta[0], delta[1])) > 1e-6:
            return float(math.atan2(delta[1], delta[0]))
        # Degenerate (stationary) focal: walk back to the last moving pair.
        for k in range(idx.size - 2, 0, -1):
            delta = xy[idx[k + 1]] - xy[idx[k - 1]]
            if float(np.hypot(delta[0], delta[1])) > 1e-6:
                return float(math.atan2(delta[1], delta[0]))
    return 0.0
