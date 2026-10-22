"""Scenario preprocessing into the fixed E3 tensors (protocol sections 4.3, 5.1, 5.2, 7.1).

This module owns three responsibilities:

1. reading the official AV2 Motion Forecasting scenario parquet/map files into
   plain numpy structures (:class:`RawScenario`, :class:`MapData`);
2. the frozen eligibility filter and the deterministic preprocessing that turns
   one scenario into the eight replay-slot arrays plus derived supervision;
3. the :class:`torch.utils.data.Dataset` used by development training.

Time authority (protocol section 3.3)
-------------------------------------
One prediction origin per scenario: history ``t = 0..49``, origin ``t = 49``,
future ``50..109``.  The *tensor* keeps all 110 steps because the replay slot is
a complete preprocessed prediction sample (section 7.1) and the future part is
supervision.  The model never receives that tensor: it is handed only
:func:`history_view`, which slices ``:50``.  See ``tests/test_time_authority.py``.

Nothing in this module reads the future to make a decision: actor selection,
map selection, eligibility (except the label-availability rule that the
protocol itself declares) and the coordinate frame all use history only.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .cities import try_normalize_city
from .config import (
    FUTURE_END_INDEX,
    FUTURE_START_INDEX,
    HISTORY_STEPS,
    LANE_TYPE_CODES,
    MAP_ATTR_DIM,
    N_OBJECT_TYPES,
    OBJECT_TYPE_CODES,
    ORIGIN_INDEX,
    POLYLINE_KIND_CODES,
    TOTAL_STEPS,
    DatasetConfig,
    TensorSpec,
)
from .geometry import focal_rotation, resolve_start_heading, world_to_local

__all__ = [
    "RawTrack",
    "RawScenario",
    "MapData",
    "MapStore",
    "Sample",
    "read_scenario_parquet",
    "load_map_json",
    "evaluate_eligibility",
    "select_actor_slots",
    "resample_polyline",
    "select_map_polylines",
    "preprocess_scenario",
    "history_view",
    "labels_view",
    "slot_arrays",
    "collate_samples",
    "slot_nbytes_of",
    "E3ScenarioDataset",
    "EXCLUSION_REASONS",
]

PARQUET_COLUMNS: Tuple[str, ...] = (
    "observed",
    "track_id",
    "object_type",
    "object_category",
    "timestep",
    "position_x",
    "position_y",
    "heading",
    "velocity_x",
    "velocity_y",
    "scenario_id",
    "start_timestamp",
    "end_timestamp",
    "num_timestamps",
    "focal_track_id",
    "city",
)

#: Controlled vocabulary of exclusion reasons (never a silent skip).
EXCLUSION_REASONS: Tuple[str, ...] = (
    "missing_focal_track",
    "focal_not_vehicle",
    "focal_not_visible_at_origin",
    "insufficient_history",
    "insufficient_future_labels",
    "map_missing",
    "timestamp_dt_anomaly",
    "observed_segment_anomaly",
    "nonfinite_state",
    "raw_read_error",
)

FOCAL_TYPE_REQUIRED = "vehicle"


# --------------------------------------------------------------------------- #
# Raw containers
# --------------------------------------------------------------------------- #


@dataclass
class RawTrack:
    track_id: str
    object_type: str
    category: str
    present: np.ndarray  # (110,) bool - a valid state row exists at this timestep
    observed: np.ndarray  # (110,) bool - official "observed segment" flag
    position: np.ndarray  # (110, 2) float64, NaN where absent
    heading: np.ndarray  # (110,) float64, NaN where absent
    velocity: np.ndarray  # (110, 2) float64, NaN where absent

    def n_valid_history(self) -> int:
        return int(np.count_nonzero(self.present[:HISTORY_STEPS]))

    def n_valid_future(self) -> int:
        return int(np.count_nonzero(self.present[FUTURE_START_INDEX:FUTURE_END_INDEX]))


@dataclass
class RawScenario:
    scenario_id: str
    city_name: str
    """Canonical protocol city CODE (PIT/MIA/ATX/DTW/PAO/WDC).

    The published parquet stores a full lowercase name ("pittsburgh", "dearborn"), so the
    loader normalises it here. Keeping the code at this boundary means no downstream
    consumer can accidentally compare a parquet name against a configured code.
    """
    focal_track_id: str
    timestamps_ns: np.ndarray
    tracks: List[RawTrack]
    map_id: Optional[int] = None
    slice_id: Optional[str] = None
    raw_path: Optional[str] = None
    start_timestamp: Optional[int] = None
    end_timestamp: Optional[int] = None
    num_timestamps: Optional[int] = None
    city_name_raw: Optional[str] = None
    """The exact value found in the parquet, retained for traceability and audit."""
    columns_present: Tuple[str, ...] = ()
    has_map_id_column: bool = False
    has_slice_id_column: bool = False

    def track(self, track_id: str) -> Optional[RawTrack]:
        for t in self.tracks:
            if t.track_id == track_id:
                return t
        return None

    @property
    def dt_seconds(self) -> Optional[float]:
        if self.start_timestamp is None or self.end_timestamp is None:
            return None
        n = self.num_timestamps or len(self.timestamps_ns)
        if n is None or n < 2:
            return None
        return float(self.end_timestamp - self.start_timestamp) / 1e9 / (n - 1)


@dataclass
class MapData:
    """Vector polylines extracted from one AV2 static map JSON."""

    source_path: Optional[str]
    polylines: List[np.ndarray]  # each (N_i, 2) float64
    kinds: List[str]  # "lane" | "crosswalk"
    lane_types: List[str]  # "VEHICLE" | "BIKE" | "BUS" | "n/a"
    is_intersection: List[bool]
    sha256: Optional[str] = None
    n_lane_segments: int = 0
    n_pedestrian_crossings: int = 0

    @property
    def is_empty(self) -> bool:
        return len(self.polylines) == 0


# --------------------------------------------------------------------------- #
# Reading official files
# --------------------------------------------------------------------------- #


class RawReadError(RuntimeError):
    """Raised when a raw scenario file cannot be parsed into the expected schema."""


def read_scenario_parquet(path: str | Path) -> RawScenario:
    """Read one official AV2 motion-forecasting scenario parquet file.

    The official on-disk format is the long/tabular layout written by
    ``av2.datasets.motion_forecasting.scenario_serialization``: one row per
    (track, timestep) with the scenario-level metadata repeated on every row.
    """
    import pandas as pd

    p = Path(path)
    try:
        df = pd.read_parquet(p)
    except Exception as exc:  # pragma: no cover - depends on corrupt input
        raise RawReadError(f"cannot read {p}: {exc}") from exc
    required = {
        "observed",
        "track_id",
        "object_type",
        "object_category",
        "timestep",
        "position_x",
        "position_y",
        "heading",
        "velocity_x",
        "velocity_y",
        "scenario_id",
        "focal_track_id",
        "city",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise RawReadError(f"{p.name}: missing columns {missing}")

    scenario_id = str(df["scenario_id"].iloc[0])
    focal_track_id = str(df["focal_track_id"].iloc[0])
    # Normalise the published full city name to the protocol code at the loader boundary.
    # Real parquet data carries "pittsburgh"/"dearborn"/etc., while the protocol, the AV2
    # API and DatasetConfig use PIT/DTW/... . An unmappable value keeps its raw spelling
    # and is flagged, so it can be reported instead of silently matching nothing later.
    city_name_raw = str(df["city"].iloc[0])
    _code = try_normalize_city(city_name_raw)
    city_name = _code if _code is not None else city_name_raw
    start_ts = int(df["start_timestamp"].iloc[0]) if "start_timestamp" in df else None
    end_ts = int(df["end_timestamp"].iloc[0]) if "end_timestamp" in df else None
    num_ts = int(df["num_timestamps"].iloc[0]) if "num_timestamps" in df else None
    map_id = None
    if "map_id" in df.columns:
        value = df["map_id"].iloc[0]
        map_id = None if value is None or (isinstance(value, float) and math.isnan(value)) else int(value)
    slice_id = None
    if "slice_id" in df.columns:
        value = df["slice_id"].iloc[0]
        slice_id = None if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)

    n_steps = TOTAL_STEPS
    tracks: List[RawTrack] = []
    for track_id, sub in df.groupby("track_id", sort=False):
        present = np.zeros(n_steps, dtype=bool)
        observed = np.zeros(n_steps, dtype=bool)
        position = np.full((n_steps, 2), np.nan, dtype=np.float64)
        heading = np.full(n_steps, np.nan, dtype=np.float64)
        velocity = np.full((n_steps, 2), np.nan, dtype=np.float64)
        steps = sub["timestep"].to_numpy(dtype=np.int64)
        ok = (steps >= 0) & (steps < n_steps)
        steps = steps[ok]
        px = sub["position_x"].to_numpy(dtype=np.float64)[ok]
        py = sub["position_y"].to_numpy(dtype=np.float64)[ok]
        hd = sub["heading"].to_numpy(dtype=np.float64)[ok]
        vx = sub["velocity_x"].to_numpy(dtype=np.float64)[ok]
        vy = sub["velocity_y"].to_numpy(dtype=np.float64)[ok]
        ob = sub["observed"].to_numpy(dtype=bool)[ok]
        finite = np.isfinite(px) & np.isfinite(py)
        present[steps[finite]] = True
        observed[steps[finite]] = ob[finite]
        position[steps[finite], 0] = px[finite]
        position[steps[finite], 1] = py[finite]
        heading[steps[finite]] = hd[finite]
        velocity[steps[finite], 0] = vx[finite]
        velocity[steps[finite], 1] = vy[finite]
        tracks.append(
            RawTrack(
                track_id=str(track_id),
                object_type=str(sub["object_type"].iloc[0]),
                category=str(sub["object_category"].iloc[0]),
                present=present,
                observed=observed,
                position=position,
                heading=heading,
                velocity=velocity,
            )
        )

    if start_ts is not None and end_ts is not None and num_ts:
        timestamps_ns = np.linspace(start_ts, end_ts, num=num_ts).astype(np.int64)
    else:
        timestamps_ns = np.arange(n_steps, dtype=np.int64) * 100_000_000

    return RawScenario(
        scenario_id=scenario_id,
        city_name=city_name,
        city_name_raw=city_name_raw,
        focal_track_id=focal_track_id,
        timestamps_ns=timestamps_ns,
        tracks=tracks,
        map_id=map_id,
        slice_id=slice_id,
        raw_path=str(p),
        start_timestamp=start_ts,
        end_timestamp=end_ts,
        num_timestamps=num_ts,
        columns_present=tuple(df.columns),
        has_map_id_column="map_id" in df.columns,
        has_slice_id_column="slice_id" in df.columns,
    )


def _polyline_from_json(entries: Sequence[Mapping[str, float]]) -> np.ndarray:
    pts = np.array([[float(e["x"]), float(e["y"])] for e in entries], dtype=np.float64)
    return pts


def load_map_json(path: str | Path, with_hash: bool = False) -> MapData:
    """Parse an official ``log_map_archive_*.json`` static map file.

    Lane segments contribute their **centerline** (right and left boundaries
    resampled to a common arclength grid and averaged); pedestrian crossings
    contribute their ``edge1`` polyline.  Both are the polylines the protocol
    section 5.2 representation calls for.
    """
    p = Path(path)
    with open(p, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    polylines: List[np.ndarray] = []
    kinds: List[str] = []
    lane_types: List[str] = []
    is_intersection: List[bool] = []

    lane_segments = data.get("lane_segments") or {}
    n_lane = 0
    for key in sorted(lane_segments, key=lambda k: str(k)):
        seg = lane_segments[key]
        try:
            right = _polyline_from_json(seg["right_lane_boundary"])
            left = _polyline_from_json(seg["left_lane_boundary"])
        except (KeyError, TypeError, ValueError):
            continue
        centerline = _lane_centerline(right, left)
        if centerline.shape[0] < 1:
            continue
        polylines.append(centerline)
        kinds.append("lane")
        lane_types.append(str(seg.get("lane_type", "n/a")))
        is_intersection.append(bool(seg.get("is_intersection", False)))
        n_lane += 1

    crossings = data.get("pedestrian_crossings") or {}
    n_cross = 0
    for key in sorted(crossings, key=lambda k: str(k)):
        cross = crossings[key]
        try:
            edge1 = _polyline_from_json(cross["edge1"])
        except (KeyError, TypeError, ValueError):
            continue
        if edge1.shape[0] < 1:
            continue
        polylines.append(edge1)
        kinds.append("crosswalk")
        lane_types.append("n/a")
        is_intersection.append(False)
        n_cross += 1

    sha = None
    if with_hash:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()

    return MapData(
        source_path=str(p),
        polylines=polylines,
        kinds=kinds,
        lane_types=lane_types,
        is_intersection=is_intersection,
        sha256=sha,
        n_lane_segments=n_lane,
        n_pedestrian_crossings=n_cross,
    )


def _lane_centerline(right: np.ndarray, left: np.ndarray, n: int = 20) -> np.ndarray:
    """Average of the two arclength-resampled lane boundaries."""
    r = _dedupe(right)
    l = _dedupe(left)
    if r.shape[0] == 0 and l.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if r.shape[0] == 0:
        return l
    if l.shape[0] == 0:
        return r
    rr, rv = resample_polyline(r, n)
    ll, lv = resample_polyline(l, n)
    both = rv & lv
    out = np.where(both[:, None], 0.5 * (rr + ll), np.where(rv[:, None], rr, ll))
    valid = rv | lv
    return out[valid]


# --------------------------------------------------------------------------- #
# Map resolution
# --------------------------------------------------------------------------- #


class MapStore:
    """Resolve and cache the static map that belongs to a scenario.

    The published AV2 archive layout is

    ``<root>/<split>/<scenario_id>/scenario_<scenario_id>.parquet`` next to
    ``<root>/<split>/<scenario_id>/log_map_archive_<scenario_id>.json``
    (verified against the public bucket listing ``datasets/av2/archive/``), so
    the companion-file fast path resolves almost everything without a scan.
    A configurable set of search roots is scanned lazily for flat layouts.

    A missing map is **not** silently replaced: :meth:`MapStore.get` returns
    ``None`` and the caller records ``map_missing`` as a data problem
    (protocol section 5.2).
    """

    def __init__(
        self,
        search_roots: Sequence[str | Path] = (),
        fallback_map_path: Optional[str | Path] = None,
        cache_size: int = 64,
    ) -> None:
        self.search_roots = [Path(r) for r in search_roots]
        self.fallback_map_path = Path(fallback_map_path) if fallback_map_path else None
        self.cache_size = max(1, int(cache_size))
        self._cache: "OrderedDict[str, MapData]" = OrderedDict()
        self._index: Optional[Dict[str, Path]] = None

    # -- index ------------------------------------------------------------- #
    def _build_index(self) -> Dict[str, Path]:
        index: Dict[str, Path] = {}
        for root in self.search_roots:
            if not root.exists():
                continue
            for path in root.rglob("log_map_archive_*.json"):
                key = path.stem.split("log_map_archive_", 1)[1]
                index.setdefault(key, path)
            for path in root.rglob("*.json"):
                if path.stem.startswith("log_map_archive_"):
                    continue
                index.setdefault(path.stem, path)
        return index

    @property
    def index(self) -> Dict[str, Path]:
        if self._index is None:
            self._index = self._build_index()
        return self._index

    def candidates(self, scenario: RawScenario, parquet_path: Optional[Path] = None) -> List[Path]:
        keys: List[str] = []
        if scenario.map_id is not None:
            keys.append(str(scenario.map_id))
        if scenario.slice_id:
            keys.append(str(scenario.slice_id))
        keys.append(scenario.scenario_id)
        dirs: List[Path] = []
        if parquet_path is not None:
            dirs.extend([parquet_path.parent, parquet_path.parent.parent])
        if scenario.raw_path:
            rp = Path(scenario.raw_path)
            dirs.extend([rp.parent, rp.parent.parent])
        out: List[Path] = []
        for d in dirs:
            for key in keys:
                out.append(d / f"log_map_archive_{key}.json")
                out.append(d / f"{key}.json")
        for key in keys:
            idx = self.index.get(key)
            if idx is not None:
                out.append(idx)
        return out

    def get(
        self, scenario: RawScenario, parquet_path: Optional[str | Path] = None
    ) -> Tuple[Optional[MapData], str]:
        """Return ``(map_data, source)`` where ``source`` records how it was found."""
        pq = Path(parquet_path) if parquet_path is not None else None
        for cand in self.candidates(scenario, pq):
            key = str(cand)
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key], "cache"
            if cand.exists():
                data = load_map_json(cand)
                self._remember(key, data)
                return data, f"file:{cand.name}"
        if self.fallback_map_path is not None and self.fallback_map_path.exists():
            key = str(self.fallback_map_path)
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key], "shared_fallback"
            data = load_map_json(self.fallback_map_path)
            self._remember(key, data)
            return data, "shared_fallback"
        return None, "missing"

    def _remember(self, key: str, data: MapData) -> None:
        self._cache[key] = data
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)


# --------------------------------------------------------------------------- #
# Eligibility (protocol section 4.3)
# --------------------------------------------------------------------------- #


@dataclass
class EligibilityResult:
    eligible: bool
    reason: str
    stats: Dict[str, Any] = field(default_factory=dict)


def evaluate_eligibility(
    scenario: RawScenario,
    cfg: DatasetConfig,
    map_present: bool,
    anomaly: Optional[str] = None,
) -> EligibilityResult:
    """Fixed, method-independent eligibility filter for the focal vehicle."""
    focal = scenario.track(scenario.focal_track_id)
    stats: Dict[str, Any] = {
        "n_tracks": len(scenario.tracks),
        "dt_seconds": scenario.dt_seconds,
        "map_present": bool(map_present),
    }
    if focal is None:
        return EligibilityResult(False, "missing_focal_track", stats)

    hist_present = focal.present[:HISTORY_STEPS]
    fut_present = focal.present[FUTURE_START_INDEX:FUTURE_END_INDEX]
    n_hist = int(np.count_nonzero(hist_present))
    n_fut = int(np.count_nonzero(fut_present))
    stats.update(
        {
            "focal_object_type": focal.object_type,
            "focal_category": focal.category,
            "n_valid_history": n_hist,
            "n_valid_future": n_fut,
            "valid_at_origin": bool(focal.present[ORIGIN_INDEX]),
            "observed_at_origin": bool(focal.observed[ORIGIN_INDEX]),
            "last_history_valid": bool(focal.present[ORIGIN_INDEX]),
            "n_valid_history_tracks": int(
                sum(
                    1
                    for t in scenario.tracks
                    if np.count_nonzero(t.present[:HISTORY_STEPS]) > 0
                )
            ),
        }
    )

    if anomaly is not None:
        return EligibilityResult(False, anomaly, stats)
    if focal.object_type != FOCAL_TYPE_REQUIRED:
        return EligibilityResult(False, "focal_not_vehicle", stats)
    if not focal.present[ORIGIN_INDEX]:
        return EligibilityResult(False, "focal_not_visible_at_origin", stats)
    if n_hist < cfg.min_history_valid_points or not focal.present[ORIGIN_INDEX]:
        return EligibilityResult(False, "insufficient_history", stats)
    if cfg.require_full_future and n_fut != (FUTURE_END_INDEX - FUTURE_START_INDEX):
        return EligibilityResult(False, "insufficient_future_labels", stats)

    xy = focal.position[:HISTORY_STEPS][hist_present]
    if not np.isfinite(xy).all():
        return EligibilityResult(False, "nonfinite_state", stats)
    future_xy = focal.position[FUTURE_START_INDEX:FUTURE_END_INDEX]
    if cfg.require_full_future and not np.isfinite(future_xy).all():
        return EligibilityResult(False, "nonfinite_state", stats)
    if not map_present:
        return EligibilityResult(False, "map_missing", stats)
    return EligibilityResult(True, "", stats)


def window_anomaly(scenario: RawScenario, cfg: DatasetConfig) -> Optional[str]:
    """Detect a scenario whose timestamps or ``observed`` flags contradict the window.

    Protocol section 3.3: the 50/60 split must be verified against the actual
    timestamps and ``observed`` flags; anomalous formats go to data
    verification instead of being silently patched.  This function only uses
    scenario-level metadata plus the focal track's ``observed`` flags.
    """
    expected_dt = 1.0 / float(cfg.sampling_hz)
    dt = scenario.dt_seconds
    if dt is None or abs(dt - expected_dt) > cfg.timestamp_tolerance_s:
        return "timestamp_dt_anomaly"
    if not cfg.strict_observed_segment:
        return None
    focal = scenario.track(scenario.focal_track_id)
    if focal is None:
        return None
    if bool(np.any(focal.observed[FUTURE_START_INDEX:FUTURE_END_INDEX])):
        # A state in the "future" window is flagged as part of the observed
        # segment: the 50/60 boundary does not match this file.
        return "observed_segment_anomaly"
    n_obs_hist = int(np.count_nonzero(focal.observed[:HISTORY_STEPS]))
    if n_obs_hist == 0:
        return "observed_segment_anomaly"
    return None


# --------------------------------------------------------------------------- #
# Actor slots (protocol section 4.3)
# --------------------------------------------------------------------------- #


def select_actor_slots(
    scenario: RawScenario, focal: RawTrack, cfg: DatasetConfig, n_slots: int
) -> Tuple[List[str], np.ndarray]:
    """Choose up to ``n_slots`` actors, focal first, using history at ``t = 49`` only.

    Returns ``(track_ids, distances_m)``; missing slots are not padded here (the
    caller pads).  Ties are broken by track id so the selection is deterministic
    without ever feeding an identifier to the network.
    """
    origin = focal.position[ORIGIN_INDEX]
    scored: List[Tuple[float, str]] = []
    for track in scenario.tracks:
        if track.track_id == focal.track_id:
            continue
        if not track.present[ORIGIN_INDEX]:
            continue
        delta = track.position[ORIGIN_INDEX] - origin
        dist = float(np.hypot(delta[0], delta[1]))
        if not np.isfinite(dist):
            continue
        if dist > cfg.max_neighbour_distance_m:
            continue
        scored.append((dist, track.track_id))
    scored.sort(key=lambda item: (item[0], item[1]))
    ids = [focal.track_id] + [tid for _, tid in scored[: n_slots - 1]]
    distances = np.zeros(len(ids), dtype=np.float64)
    for i, tid in enumerate(ids[1:], start=1):
        track = scenario.track(tid)
        delta = track.position[ORIGIN_INDEX] - origin
        distances[i] = float(np.hypot(delta[0], delta[1]))
    return ids, distances


# --------------------------------------------------------------------------- #
# Map polylines (protocol section 5.2)
# --------------------------------------------------------------------------- #


def _dedupe(points: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] <= 1:
        return pts
    keep = [0]
    for i in range(1, pts.shape[0]):
        if np.hypot(*(pts[i] - pts[keep[-1]])) > eps:
            keep.append(i)
    return pts[keep]


def resample_polyline(points: np.ndarray, n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a polyline to exactly ``n_points`` by arclength.

    Returns ``(points_20, valid_20)``.  A polyline with a single (or all
    duplicated) point keeps that point in slot 0 and marks the rest invalid, so
    padded points are always accompanied by a mask.
    """
    pts = _dedupe(points)
    out = np.zeros((n_points, 2), dtype=np.float64)
    valid = np.zeros(n_points, dtype=bool)
    if pts.shape[0] == 0:
        return out, valid
    if pts.shape[0] == 1:
        out[0] = pts[0]
        valid[0] = True
        return out, valid
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-9:
        out[0] = pts[0]
        valid[0] = True
        return out, valid
    samples = np.linspace(0.0, total, n_points)
    out[:, 0] = np.interp(samples, cum, pts[:, 0])
    out[:, 1] = np.interp(samples, cum, pts[:, 1])
    valid[:] = True
    return out, valid


def _unit_tangents(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Unit tangents of a resampled polyline; ``(0, 0)`` where undefined."""
    n = points.shape[0]
    tangent = np.zeros((n, 2), dtype=np.float64)
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return tangent
    if idx.size == 1:
        return tangent
    sub = points[idx]
    diffs = np.gradient(sub, axis=0)
    norm = np.hypot(diffs[:, 0], diffs[:, 1])
    ok = norm > 1e-12
    diffs[ok] /= norm[ok, None]
    diffs[~ok] = 0.0
    tangent[idx] = diffs
    return tangent


def _point_segment_distance(origin: np.ndarray, points: np.ndarray) -> float:
    """Minimum distance from a point to a polyline's segments."""
    if points.shape[0] == 0:
        return float("inf")
    if points.shape[0] == 1:
        return float(np.hypot(*(points[0] - origin)))
    a = points[:-1]
    b = points[1:]
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    denom = np.where(denom <= 1e-18, 1e-18, denom)
    t = np.einsum("ij,ij->i", origin - a, ab) / denom
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return float(np.min(np.hypot(proj[:, 0] - origin[0], proj[:, 1] - origin[1])))


def select_map_polylines(
    map_data: MapData,
    origin_xy: np.ndarray,
    n_polylines: int,
    points_per_polyline: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest polylines around the prediction origin, in the world frame.

    Returns ``(points, point_valid, attrs, polyline_valid)`` with shapes
    ``(64, 20, 2)``, ``(64, 20)``, ``(64, 3)``, ``(64,)``.  Selection is centred
    on the prediction origin and never uses the true future trajectory.
    """
    n = len(map_data.polylines)
    points = np.zeros((n_polylines, points_per_polyline, 2), dtype=np.float64)
    point_valid = np.zeros((n_polylines, points_per_polyline), dtype=bool)
    attrs = np.zeros((n_polylines, MAP_ATTR_DIM), dtype=np.uint8)
    polyline_valid = np.zeros(n_polylines, dtype=bool)
    if n == 0:
        return points, point_valid, attrs, polyline_valid

    scored: List[Tuple[float, int]] = []
    for i, poly in enumerate(map_data.polylines):
        d = _point_segment_distance(np.asarray(origin_xy, dtype=np.float64), poly)
        if np.isfinite(d):
            scored.append((d, i))
    # Deterministic tie-break: original index inside the (sorted) map file.
    scored.sort(key=lambda item: (item[0], item[1]))

    for slot, (_, idx) in enumerate(scored[:n_polylines]):
        resampled, valid = resample_polyline(map_data.polylines[idx], points_per_polyline)
        points[slot, :, :] = resampled
        point_valid[slot] = valid
        polyline_valid[slot] = bool(np.any(valid))
        attrs[slot, 0] = POLYLINE_KIND_CODES.get(map_data.kinds[idx], 0)
        attrs[slot, 1] = LANE_TYPE_CODES.get(map_data.lane_types[idx], 0)
        attrs[slot, 2] = 1 if map_data.is_intersection[idx] else 0
    return points, point_valid, attrs, polyline_valid


# --------------------------------------------------------------------------- #
# Sample assembly
# --------------------------------------------------------------------------- #


@dataclass
class Sample:
    """One deterministic preprocessed prediction sample."""

    tensors: Dict[str, np.ndarray]
    meta: Dict[str, Any]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.tensors[key]

    @property
    def scenario_id(self) -> str:
        return str(self.meta["scenario_id"])

    def nbytes(self) -> int:
        return slot_nbytes_of(self.tensors)


def slot_nbytes_of(tensors: Mapping[str, np.ndarray]) -> int:
    """Real billed size of a slot, summed from the arrays' own ``nbytes``."""
    return int(sum(int(np.asarray(v).nbytes) for v in tensors.values()))


def _empty_slot(spec: TensorSpec) -> Dict[str, np.ndarray]:
    return spec.empty_slot()


def _fill_actor_arrays(
    scenario: RawScenario,
    track_ids: Sequence[str],
    origin_xy: np.ndarray,
    heading: float,
    spec: TensorSpec,
    cfg: DatasetConfig,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    rot = focal_rotation(heading)
    states = np.zeros(spec.shapes["actor_states"], dtype=np.float32)
    valid = np.zeros(spec.shapes["actor_valid"], dtype=bool)
    types = np.zeros(spec.shapes["actor_type"], dtype=np.uint8)
    aux = np.zeros(spec.shapes["aux_target"], dtype=bool)
    aux_count = 0
    n_present = 0
    for slot, track_id in enumerate(track_ids):
        track = scenario.track(track_id)
        if track is None:  # pragma: no cover - defensive
            continue
        present = track.present
        n_present += int(np.count_nonzero(present))
        valid[slot] = present
        types[slot] = OBJECT_TYPE_CODES.get(track.object_type, OBJECT_TYPE_CODES["unknown"])
        pos = track.position[present]
        if pos.size:
            local = (pos - origin_xy) @ rot.T
            states[slot, present, 0] = local[:, 0]
            states[slot, present, 1] = local[:, 1]
        vel = track.velocity[present]
        if vel.size:
            local_v = vel @ rot.T
            states[slot, present, 2] = np.nan_to_num(local_v[:, 0])
            states[slot, present, 3] = np.nan_to_num(local_v[:, 1])
        hd = track.heading[present]
        if hd.size:
            missing = ~np.isfinite(hd)
            rel = np.where(missing, 0.0, hd - heading)
            states[slot, present, 4] = np.sin(rel)
            states[slot, present, 5] = np.cos(rel)
            if slot == 0 and np.any(missing):
                # Frozen fallback rule, history only (protocol section 5.1).
                fallback = resolve_start_heading(
                    track.position[:HISTORY_STEPS],
                    track.present[:HISTORY_STEPS],
                )
                states[slot, present, 4] = np.where(
                    missing, np.sin(fallback - heading), states[slot, present, 4]
                )
                states[slot, present, 5] = np.where(
                    missing, np.cos(fallback - heading), states[slot, present, 5]
                )
        # Auxiliary target set is decided at the origin from history only.
        if slot > 0 and track.object_type == "vehicle" and track.present[ORIGIN_INDEX]:
            aux[slot] = True
            aux_count += 1
    # Zero-fill must never carry the value of a non-finite raw state.
    states[~valid] = 0.0
    states = np.nan_to_num(states, nan=0.0, posinf=0.0, neginf=0.0)
    tensors = {
        "actor_states": states.astype(np.float32, copy=False),
        "actor_valid": valid,
        "actor_type": types,
        "aux_target": aux,
    }
    return tensors, {"aux_count": aux_count, "n_present_states": n_present}


def _fill_map_arrays(
    map_data: MapData,
    origin_xy: np.ndarray,
    heading: float,
    spec: TensorSpec,
) -> Dict[str, np.ndarray]:
    raw_points, point_valid, attrs, polyline_valid = select_map_polylines(
        map_data, origin_xy, spec.map_polylines, spec.points_per_polyline
    )
    n_poly = spec.map_polylines
    n_pts = spec.points_per_polyline
    local_points = np.zeros((n_poly, n_pts, spec.map_point_dim), dtype=np.float32)
    rot = focal_rotation(heading)
    for i in range(n_poly):
        if not polyline_valid[i]:
            continue
        pts = raw_points[i]
        valid = point_valid[i]
        local = (pts - origin_xy) @ rot.T
        tangents = _unit_tangents(pts, valid)
        tangents_local = tangents @ rot.T
        local_points[i, :, 0] = np.where(valid, local[:, 0], 0.0)
        local_points[i, :, 1] = np.where(valid, local[:, 1], 0.0)
        local_points[i, :, 2] = np.where(valid, tangents_local[:, 0], 0.0)
        local_points[i, :, 3] = np.where(valid, tangents_local[:, 1], 0.0)
    return {
        "map_points": local_points.astype(np.float32, copy=False),
        "map_point_valid": point_valid.astype(bool, copy=False),
        "map_attrs": attrs.astype(np.uint8, copy=False),
        "map_polyline_valid": polyline_valid.astype(bool, copy=False),
    }


def preprocess_scenario(
    scenario: RawScenario,
    map_data: Optional[MapData],
    spec: TensorSpec,
    cfg: DatasetConfig,
    provenance_group_id: str = "",
    map_source: str = "unknown",
) -> Tuple[Optional[Sample], str, Dict[str, Any]]:
    """Deterministic preprocessing of one scenario into a fixed-tensor sample.

    Returns ``(sample_or_None, exclusion_reason, stats)``.  A ``None`` sample is
    always accompanied by a non-empty reason from :data:`EXCLUSION_REASONS`.
    """
    anomaly = window_anomaly(scenario, cfg)
    map_present = map_data is not None and not map_data.is_empty
    elig = evaluate_eligibility(scenario, cfg, map_present, anomaly)
    if not elig.eligible:
        return None, elig.reason or "raw_read_error", elig.stats

    focal = scenario.track(scenario.focal_track_id)
    origin_xy = focal.position[ORIGIN_INDEX].copy()
    heading_value = focal.heading[ORIGIN_INDEX]
    if not np.isfinite(heading_value):
        heading = resolve_start_heading(
            focal.position[:HISTORY_STEPS], focal.present[:HISTORY_STEPS]
        )
        heading_source = "displacement_fallback"
    else:
        heading = float(heading_value)
        heading_source = "state_heading"

    track_ids, distances = select_actor_slots(
        scenario, focal, cfg, spec.actor_slots
    )
    tensors, actor_stats = _fill_actor_arrays(
        scenario, track_ids, origin_xy, heading, spec, cfg
    )
    tensors.update(_fill_map_arrays(map_data, origin_xy, heading, spec))

    shapes = spec.shapes
    for name in shapes:
        if name not in tensors:  # pragma: no cover - defensive
            raise RuntimeError(f"sample is missing required tensor {name!r}")
        if tupleshape(tensors[name]) != shapes[name]:
            raise RuntimeError(
                f"tensor {name} has shape {tensors[name].shape}, "
                f"expected {shapes[name]}"
            )
        if str(tensors[name].dtype) != spec.dtypes[name]:
            raise RuntimeError(
                f"tensor {name} has dtype {tensors[name].dtype}, "
                f"expected {spec.dtypes[name]}"
            )
    _ = distances

    stats = dict(elig.stats)
    stats.update(actor_stats)
    stats["n_actor_slots_used"] = len(track_ids)
    stats["heading_source"] = heading_source
    stats["origin_x"] = float(origin_xy[0])
    stats["origin_y"] = float(origin_xy[1])
    stats["origin_heading_rad"] = float(heading)
    stats["map_source"] = map_source
    stats["n_map_polylines_total"] = len(map_data.polylines) if map_data else 0

    meta = {
        "scenario_id": scenario.scenario_id,
        "city_name": scenario.city_name,
        "provenance_group_id": provenance_group_id,
        "focal_track_id": scenario.focal_track_id,
        "focal_type": focal.object_type,
        "aux_count": int(actor_stats["aux_count"]),
        "map_id": scenario.map_id,
        "slice_id": scenario.slice_id,
        "raw_path": scenario.raw_path,
        "map_source": map_source,
        "map_sha256": map_data.sha256 if map_data else None,
        "slot_nbytes": slot_nbytes_of(tensors),
        "stats": stats,
    }
    return Sample(tensors=tensors, meta=meta), "", stats


def tupleshape(arr: np.ndarray) -> Tuple[int, ...]:
    return tuple(int(x) for x in np.asarray(arr).shape)


# --------------------------------------------------------------------------- #
# Model-visible views (the time-authority boundary)
# --------------------------------------------------------------------------- #


def history_view(tensors: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The *only* actor arrays the model is allowed to consume.

    Slices the history window and drops the future part of the slot.  Because
    the returned arrays are copies, perturbing future labels cannot change them.
    """
    states = np.asarray(tensors["actor_states"])[:, :HISTORY_STEPS, :]
    valid = np.asarray(tensors["actor_valid"])[:, :HISTORY_STEPS]
    return {
        "actor_states": np.array(states, dtype=np.float32, copy=True),
        "actor_valid": np.array(valid, dtype=bool, copy=True),
        "actor_type": np.array(tensors["actor_type"], dtype=np.uint8, copy=True),
        "map_points": np.array(tensors["map_points"], dtype=np.float32, copy=True),
        "map_point_valid": np.array(tensors["map_point_valid"], dtype=bool, copy=True),
        "map_attrs": np.array(tensors["map_attrs"], dtype=np.uint8, copy=True),
        "map_polyline_valid": np.array(
            tensors["map_polyline_valid"], dtype=bool, copy=True
        ),
    }


def labels_view(tensors: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Supervision derived from the same slot; read only by loss/metrics code."""
    states = np.asarray(tensors["actor_states"])
    valid = np.asarray(tensors["actor_valid"])
    return {
        "future_pos": np.array(states[:, FUTURE_START_INDEX:FUTURE_END_INDEX, :2], copy=True),
        "future_vel": np.array(states[:, FUTURE_START_INDEX:FUTURE_END_INDEX, 2:4], copy=True),
        "future_valid": np.array(valid[:, FUTURE_START_INDEX:FUTURE_END_INDEX], copy=True),
        "aux_target": np.array(tensors["aux_target"], dtype=bool, copy=True),
    }


def slot_arrays(tensors: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The eight billed arrays of protocol section 7.1, in a fixed order."""
    return {name: np.asarray(tensors[name]) for name in TensorSpec().dtypes}


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #


def collate_samples(samples: Sequence[Sample]) -> Dict[str, Any]:
    """Collate samples into a batched dict of torch-free numpy arrays."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    hist = [history_view(s.tensors) for s in samples]
    lab = [labels_view(s.tensors) for s in samples]
    out: Dict[str, Any] = {}
    for key in (
        "actor_states",
        "actor_valid",
        "actor_type",
        "map_points",
        "map_point_valid",
        "map_attrs",
        "map_polyline_valid",
    ):
        out[key] = np.stack([h[key] for h in hist], axis=0)
    for key in ("future_pos", "future_vel", "future_valid", "aux_target"):
        out[key] = np.stack([l[key] for l in lab], axis=0)
    out["meta"] = [dict(s.meta) for s in samples]
    out["scenario_ids"] = [s.scenario_id for s in samples]
    return out


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class E3ScenarioDataset:
    """Map a list of inventory rows to preprocessed samples.

    ``__getitem__`` returns a :class:`Sample`.  It is intentionally a plain
    sequence (not a ``torch.utils.data.Dataset``) so that unit tests can drive
    it without touching torch; :func:`as_torch_dataset` wraps it when torch is
    available.  ``num_workers`` must stay 0 in this environment: the file
    sandbox breaks ``DataLoader`` worker processes (see the machine report).
    """

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        cfg: DatasetConfig,
        spec: TensorSpec,
        map_store: Optional[MapStore] = None,
        strict: bool = True,
    ) -> None:
        self.rows = [dict(r) for r in rows]
        self.cfg = cfg
        self.spec = spec
        self.strict = strict
        roots = list(cfg.map_search_roots)
        if not roots:
            root = Path(cfg.root)
            roots = [root / "maps", root / "map"]
        if map_store is None:
            fallback = cfg.shared_fallback_map_path if cfg.allow_shared_fallback_map else None
            map_store = MapStore(
                search_roots=roots,
                fallback_map_path=fallback,
                cache_size=max(8, cfg.cache_size // 4),
            )
        self.map_store = map_store
        self._cache: "OrderedDict[str, Sample]" = OrderedDict()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Sample:
        row = self.rows[index]
        scenario_id = str(row["scenario_id"])
        cached = self._cache.get(scenario_id)
        if cached is not None:
            self._cache.move_to_end(scenario_id)
            return cached
        sample = self._build(row)
        self._cache[scenario_id] = sample
        self._cache.move_to_end(scenario_id)
        while len(self._cache) > max(1, self.cfg.cache_size):
            self._cache.popitem(last=False)
        return sample

    def _build(self, row: Mapping[str, Any]) -> Sample:
        raw_path = Path(str(row["raw_path"]))
        scenario = read_scenario_parquet(raw_path)
        map_data, map_source = self.map_store.get(scenario, raw_path)
        if map_data is not None and not self.cfg.allow_shared_fallback_map:
            if map_source == "shared_fallback":
                map_data = None
                map_source = "missing"
        sample, reason, stats = preprocess_scenario(
            scenario,
            map_data,
            self.spec,
            self.cfg,
            provenance_group_id=str(row.get("provenance_group_id", "")),
            map_source=map_source,
        )
        if sample is None:
            if self.strict:
                raise IneligibleScenario(
                    f"{scenario.scenario_id}: {reason} ({stats})"
                )
            raise IneligibleScenario(reason)
        sample.meta["raw_sha256"] = row.get("raw_sha256")
        sample.meta["role"] = row.get("role")
        sample.meta["pool"] = row.get("pool")
        return sample

    def iter_samples(self, indices: Optional[Iterable[int]] = None) -> Iterable[Sample]:
        idxs = range(len(self)) if indices is None else indices
        for i in idxs:
            yield self[i]


class IneligibleScenario(RuntimeError):
    """Raised when a split row cannot be preprocessed.

    Split manifests are frozen *after* eligibility, so hitting this in a real
    run means the manifest and the raw data disagree; it must be loud rather
    than a silent skip.
    """


def as_torch_dataset(dataset: E3ScenarioDataset):
    """Wrap the sequence in a ``torch.utils.data.Dataset`` (imported lazily)."""
    import torch.utils.data as tud

    class _TorchDataset(tud.Dataset):
        def __len__(self) -> int:
            return len(dataset)

        def __getitem__(self, index: int) -> Sample:
            return dataset[index]

    return _TorchDataset()
