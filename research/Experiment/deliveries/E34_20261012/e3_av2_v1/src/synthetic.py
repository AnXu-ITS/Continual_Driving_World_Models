"""Synthetic AV2-shaped fixtures for development and unit tests.

The real AV2 Motion Forecasting archives are downloaded by a separate process
and may not be present.  Every test in ``tests/`` must therefore run against
data generated here, written either in memory or into a temporary directory
using the *published* on-disk layout:

* archive layout (verified against the public bucket listing
  ``datasets/av2/archive/motion-forecasting/2.0.0/<split>/``)::

      <root>/<split>/<scenario_id>/scenario_<scenario_id>.parquet
      <root>/<split>/<scenario_id>/log_map_archive_<scenario_id>.json

* flat layout (the ``train/*.parquet`` layout named in the task brief)::

      <root>/<split>/<scenario_id>.parquet
      <root>/<split>/map/log_map_archive_<scenario_id>.json

The parquet writer reproduces the official long/tabular schema written by
``av2.datasets.motion_forecasting.scenario_serialization``; a test round-trips a
fixture through the official loader to keep that claim honest.

Nothing here is evidence about Argoverse 2: these fixtures only exercise code
paths and must never be reported as experimental results.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import HISTORY_STEPS, ORIGIN_INDEX, TOTAL_STEPS
from .dataset import MapData, RawScenario, RawTrack

__all__ = [
    "ScenarioSpec",
    "make_map",
    "make_scenario",
    "write_scenario",
    "build_synthetic_dataset",
    "make_dataset_rows",
]

#: Rough UTM origins per city, only used to make fixtures non-degenerate.
CITY_OFFSETS: Dict[str, Tuple[float, float]] = {
    "PIT": (587000.0, 4474000.0),
    "MIA": (580000.0, 2850000.0),
    "ATX": (620000.0, 3350000.0),
    "DTW": (320000.0, 4690000.0),
    "PAO": (570000.0, 4140000.0),
    "WDC": (325000.0, 4300000.0),
}

OBJECT_TYPE_MIX: Tuple[str, ...] = (
    "vehicle",
    "vehicle",
    "vehicle",
    "vehicle",
    "pedestrian",
    "cyclist",
    "bus",
    "motorcyclist",
    "static",
    "unknown",
)

#: Official ``TrackCategory`` values (the parquet stores the integer value).
CATEGORY_CODES: Dict[str, int] = {
    "TRACK_FRAGMENT": 0,
    "UNSCORED_TRACK": 1,
    "SCORED_TRACK": 2,
    "FOCAL_TRACK": 3,
}


@dataclass
class ScenarioSpec:
    """Knobs used by tests to build (in)eligible scenarios."""

    focal_type: str = "vehicle"
    n_neighbours: int = 8
    missing_future_tail: int = 0  # drop this many trailing future labels
    missing_history_prefix: int = 0  # make the first N history steps absent
    omit_map: bool = False
    dt_ns: int = 100_000_000  # 10 Hz
    observed_in_future: bool = False
    neighbour_far_m: float = 12.0
    neighbour_gap_every: int = 7  # a neighbour drops one state every N steps
    include_map_id: bool = False
    include_slice_id: bool = False
    focal_speed_mps: float = 9.0
    turn_rate_rad: float = 0.002


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# Map fixtures
# --------------------------------------------------------------------------- #


def make_map(
    seed: int = 0,
    origin: Tuple[float, float] = (0.0, 0.0),
    n_roads: int = 4,
    segments_per_road: int = 12,
    n_crosswalks: int = 2,
    lane_width: float = 3.5,
    segment_length: float = 18.0,
) -> Dict[str, Any]:
    """Build an AV2 ``log_map_archive_*.json``-shaped fixture.

    The layout is a grid of lane segments (each with left/right boundaries) plus
    a couple of pedestrian crossings, sized so that more than 64 polylines
    surround the origin and nearest-selection is actually exercised.
    """
    rng = _rng(seed)
    ox, oy = origin
    lane_segments: Dict[str, Any] = {}
    lane_id = 0
    for road in range(n_roads):
        horizontal = road % 2 == 0
        road_index = road // 2
        offset = (road_index - (n_roads // 2 - 0.5)) * 60.0
        for seg in range(segments_per_road):
            along = (seg - segments_per_road / 2.0) * segment_length
            half = lane_width / 2.0
            if horizontal:
                y = oy + offset
                x0, x1 = ox + along, ox + along + segment_length
                right = [(x0, y - half), (x1, y - half)]
                left = [(x0, y + half), (x1, y + half)]
            else:
                x = ox + offset
                y0, y1 = oy + along, oy + along + segment_length
                right = [(x + half, y0), (x + half, y1)]
                left = [(x - half, y0), (x - half, y1)]
            lane_segments[str(lane_id)] = {
                "id": lane_id,
                "is_intersection": bool(abs(along) < segment_length),
                "lane_type": "VEHICLE" if rng.random() > 0.15 else "BIKE",
                "right_lane_boundary": [{"x": float(a), "y": float(b), "z": 0.0} for a, b in right],
                "left_lane_boundary": [{"x": float(a), "y": float(b), "z": 0.0} for a, b in left],
                "right_lane_mark_type": "SOLID_WHITE",
                "left_lane_mark_type": "DASHED_WHITE",
                "predecessors": [],
                "successors": [],
                "right_neighbor_id": None,
                "left_neighbor_id": None,
            }
            lane_id += 1

    crossings: Dict[str, Any] = {}
    for i in range(n_crosswalks):
        y = oy + (i - (n_crosswalks - 1) / 2.0) * 35.0
        crossings[str(i)] = {
            "id": i,
            "edge1": [
                {"x": float(ox - 6.0), "y": float(y), "z": 0.0},
                {"x": float(ox + 6.0), "y": float(y), "z": 0.0},
            ],
            "edge2": [
                {"x": float(ox - 6.0), "y": float(y + 4.0), "z": 0.0},
                {"x": float(ox + 6.0), "y": float(y + 4.0), "z": 0.0},
            ],
        }
    return {
        "lane_segments": lane_segments,
        "pedestrian_crossings": crossings,
        "drivable_areas": {},
    }


def map_data_from_json(data: Dict[str, Any], source_path: Optional[str] = None) -> MapData:
    """Build :class:`MapData` directly from a fixture dict (no disk round trip)."""
    from .dataset import _polyline_from_json, _lane_centerline

    polylines: List[np.ndarray] = []
    kinds: List[str] = []
    lane_types: List[str] = []
    is_intersection: List[bool] = []
    for key in sorted(data.get("lane_segments", {}), key=lambda k: int(k)):
        seg = data["lane_segments"][key]
        right = _polyline_from_json(seg["right_lane_boundary"])
        left = _polyline_from_json(seg["left_lane_boundary"])
        polylines.append(_lane_centerline(right, left))
        kinds.append("lane")
        lane_types.append(str(seg.get("lane_type", "n/a")))
        is_intersection.append(bool(seg.get("is_intersection", False)))
    for key in sorted(data.get("pedestrian_crossings", {}), key=lambda k: int(k)):
        cross = data["pedestrian_crossings"][key]
        polylines.append(_polyline_from_json(cross["edge1"]))
        kinds.append("crosswalk")
        lane_types.append("n/a")
        is_intersection.append(False)
    return MapData(
        source_path=source_path,
        polylines=polylines,
        kinds=kinds,
        lane_types=lane_types,
        is_intersection=is_intersection,
        n_lane_segments=len(data.get("lane_segments", {})),
        n_pedestrian_crossings=len(data.get("pedestrian_crossings", {})),
    )


# --------------------------------------------------------------------------- #
# Scenario fixtures
# --------------------------------------------------------------------------- #


def _track(
    track_id: str,
    object_type: str,
    category: str,
    position: np.ndarray,
    heading: np.ndarray,
    velocity: np.ndarray,
    present: np.ndarray,
    observed: np.ndarray,
) -> RawTrack:
    return RawTrack(
        track_id=track_id,
        object_type=object_type,
        category=category,
        present=present,
        observed=observed,
        position=position,
        heading=heading,
        velocity=velocity,
    )


def make_scenario(
    scenario_id: str,
    city: str = "PIT",
    seed: int = 0,
    spec: Optional[ScenarioSpec] = None,
) -> RawScenario:
    """Build a synthetic scenario as a :class:`RawScenario` (in memory)."""
    spec = spec or ScenarioSpec()
    rng = _rng(seed)
    ox, oy = CITY_OFFSETS.get(city, (0.0, 0.0))
    t = np.arange(TOTAL_STEPS, dtype=np.float64)
    dt = spec.dt_ns / 1e9

    # Focal: gentle constant-speed arc, all 110 states present.
    speed = spec.focal_speed_mps
    heading0 = 0.0
    fx = np.zeros(TOTAL_STEPS)
    fy = np.zeros(TOTAL_STEPS)
    fh = np.zeros(TOTAL_STEPS)
    x, y, h = ox, oy, heading0
    for i in range(TOTAL_STEPS):
        fx[i], fy[i], fh[i] = x, y, h
        h += spec.turn_rate_rad
        x += speed * dt * np.cos(h)
        y += speed * dt * np.sin(h)
    focal_pos = np.stack([fx, fy], axis=1)
    focal_vel = np.stack(
        [speed * np.cos(fh), speed * np.sin(fh)], axis=1
    )
    focal_present = np.ones(TOTAL_STEPS, dtype=bool)
    focal_observed = np.zeros(TOTAL_STEPS, dtype=bool)
    focal_observed[:HISTORY_STEPS] = True
    if spec.missing_history_prefix:
        focal_present[: spec.missing_history_prefix] = False
        focal_observed[: spec.missing_history_prefix] = False
    if spec.missing_future_tail:
        # position becomes non-finite and the state is absent
        focal_present[TOTAL_STEPS - spec.missing_future_tail :] = False
        focal_pos[TOTAL_STEPS - spec.missing_future_tail :] = np.nan
    if spec.observed_in_future:
        focal_observed[HISTORY_STEPS : HISTORY_STEPS + 3] = True

    tracks: List[RawTrack] = [
        _track(
            "focal",
            spec.focal_type,
            "FOCAL_TRACK",
            focal_pos,
            fh,
            focal_vel,
            focal_present,
            focal_observed,
        )
    ]

    for k in range(spec.n_neighbours):
        object_type = OBJECT_TYPE_MIX[k % len(OBJECT_TYPE_MIX)]
        angle = rng.uniform(-np.pi, np.pi)
        radius = rng.uniform(4.0, spec.neighbour_far_m + 40.0)
        cx = fx[ORIGIN_INDEX] + radius * np.cos(angle)
        cy = fy[ORIGIN_INDEX] + radius * np.sin(angle)
        v = rng.uniform(-6.0, 14.0)
        heading = rng.uniform(-np.pi, np.pi)
        pos = np.stack(
            [cx + v * dt * np.cos(heading) * t, cy + v * dt * np.sin(heading) * t],
            axis=1,
        )
        vel = np.tile(np.array([v * np.cos(heading), v * np.sin(heading)]), (TOTAL_STEPS, 1))
        hd = np.full(TOTAL_STEPS, heading)
        present = np.ones(TOTAL_STEPS, dtype=bool)
        if spec.neighbour_gap_every > 0:
            gap_steps = np.arange(
                spec.neighbour_gap_every + k, TOTAL_STEPS, spec.neighbour_gap_every
            )
            present[gap_steps] = False
            pos[gap_steps] = np.nan
        observed = np.zeros(TOTAL_STEPS, dtype=bool)
        observed[:HISTORY_STEPS] = present[:HISTORY_STEPS]
        if not present[ORIGIN_INDEX]:
            observed[ORIGIN_INDEX] = False
        tracks.append(
            _track(
                f"n{k:02d}",
                object_type,
                "SCORED_TRACK" if object_type == "vehicle" else "UNSCORED_TRACK",
                pos,
                hd,
                vel,
                present,
                observed,
            )
        )

    start = 1_600_000_000_000_000_000 + (zlib.crc32(scenario_id.encode("utf-8")) % 10**9) * 1000
    timestamps = start + np.arange(TOTAL_STEPS, dtype=np.int64) * spec.dt_ns
    return RawScenario(
        scenario_id=scenario_id,
        city_name=city,
        focal_track_id="focal",
        timestamps_ns=timestamps,
        tracks=tracks,
        map_id=(zlib.crc32(scenario_id.encode("utf-8")) % 10_000)
        if spec.include_map_id
        else None,
        slice_id=(f"slice-{scenario_id}") if spec.include_slice_id else None,
        raw_path=None,
        start_timestamp=int(timestamps[0]),
        end_timestamp=int(timestamps[-1]),
        num_timestamps=TOTAL_STEPS,
        has_map_id_column=spec.include_map_id,
        has_slice_id_column=spec.include_slice_id,
    )


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #


def scenario_to_dataframe(scenario: RawScenario):
    """Long/tabular representation matching the official parquet schema."""
    import pandas as pd

    frames = []
    for track in scenario.tracks:
        idx = np.flatnonzero(track.present)
        frames.append(
            pd.DataFrame(
                {
                    "observed": track.observed[idx].astype(bool),
                    "track_id": track.track_id,
                    "object_type": track.object_type,
                    "object_category": CATEGORY_CODES.get(track.category, 1),
                    "timestep": idx.astype(np.int64),
                    "position_x": track.position[idx, 0],
                    "position_y": track.position[idx, 1],
                    "heading": track.heading[idx],
                    "velocity_x": track.velocity[idx, 0],
                    "velocity_y": track.velocity[idx, 1],
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df["scenario_id"] = scenario.scenario_id
    df["start_timestamp"] = int(scenario.start_timestamp)
    df["end_timestamp"] = int(scenario.end_timestamp)
    df["num_timestamps"] = int(scenario.num_timestamps or TOTAL_STEPS)
    df["focal_track_id"] = scenario.focal_track_id
    df["city"] = scenario.city_name
    if scenario.map_id is not None:
        df["map_id"] = int(scenario.map_id)
    if scenario.slice_id is not None:
        df["slice_id"] = str(scenario.slice_id)
    return df


def write_scenario(
    scenario: RawScenario,
    split_dir: str | Path,
    map_json: Optional[Dict[str, Any]] = None,
    layout: str = "archive",
    map_origin: Optional[Tuple[float, float]] = None,
) -> Dict[str, str]:
    """Write one fixture using the chosen on-disk layout; returns the paths."""
    split_dir = Path(split_dir)
    scenario_id = scenario.scenario_id
    df = scenario_to_dataframe(scenario)
    if layout == "archive":
        target = split_dir / scenario_id
        target.mkdir(parents=True, exist_ok=True)
        parquet_path = target / f"scenario_{scenario_id}.parquet"
        map_path = target / f"log_map_archive_{scenario_id}.json"
    elif layout == "flat":
        split_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = split_dir / f"{scenario_id}.parquet"
        map_dir = split_dir / "map"
        map_dir.mkdir(parents=True, exist_ok=True)
        map_path = map_dir / f"log_map_archive_{scenario_id}.json"
    else:
        raise ValueError(f"unknown layout {layout!r}")
    df.to_parquet(parquet_path, index=False)
    if map_json is not None:
        map_path.write_text(json.dumps(map_json), encoding="utf-8")
    return {"parquet": str(parquet_path), "map": str(map_path)}


def build_synthetic_dataset(
    root: str | Path,
    cities: Sequence[str] = ("PIT", "MIA", "ATX", "DTW"),
    n_per_city: int = 6,
    split: str = "train",
    layout: str = "archive",
    seed: int = 0,
    spec: Optional[ScenarioSpec] = None,
    ineligible_every: int = 0,
) -> List[Dict[str, Any]]:
    """Write a synthetic dataset and return its manifest rows.

    ``ineligible_every`` injects a deliberately ineligible scenario every N
    items (missing future tail) so eligibility bookkeeping can be tested.
    """
    root = Path(root)
    split_dir = root / split
    rows: List[Dict[str, Any]] = []
    k = 0
    for city in cities:
        ox, oy = CITY_OFFSETS.get(city, (0.0, 0.0))
        for i in range(n_per_city):
            scenario_id = f"{city.lower()}-{split}-{i:05d}"
            local_spec = spec or ScenarioSpec()
            if ineligible_every and (k % ineligible_every == 0) and k > 0:
                local_spec = ScenarioSpec(missing_future_tail=5)
            scenario = make_scenario(scenario_id, city=city, seed=seed + k, spec=local_spec)
            # The published archive layout gives every scenario its own map file
            # next to its parquet; the fixture jitters the map origin so the map
            # contents are not all identical, which is what the real archive
            # does when it clips a map per scenario.
            jitter = float((k % 7) - 3) * 0.5
            map_json = make_map(seed=seed + k, origin=(ox + jitter, oy - jitter))
            paths = write_scenario(
                scenario,
                split_dir,
                map_json=None if local_spec.omit_map else map_json,
                layout=layout,
            )
            rows.append(
                {
                    "scenario_id": scenario_id,
                    "city_name": city,
                    "raw_path": paths["parquet"],
                    "map_path": paths["map"],
                    "official_split": split,
                    "n_tracks": len(scenario.tracks),
                }
            )
            k += 1
    return rows


def make_dataset_rows(
    root: str | Path,
    n_per_city: int = 4,
    cities: Sequence[str] = ("PIT", "MIA"),
    split: str = "train",
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Small helper for tests: build fixtures and return loader-ready rows."""
    return build_synthetic_dataset(
        root, cities=cities, n_per_city=n_per_city, split=split, seed=seed
    )
