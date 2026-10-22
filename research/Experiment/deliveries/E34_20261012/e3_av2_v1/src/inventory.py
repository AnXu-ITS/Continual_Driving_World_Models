"""Scenario inventory and eligibility bookkeeping (protocol sections 2.3, 4.3, 13).

The inventory is the only place where raw files are enumerated.  It records
*every* file it sees, including files that fail eligibility, together with an
``exclusion_reason`` from the controlled vocabulary in :mod:`src.dataset`.
Protocol section 2.3 forbids silently skipping missing files, broken tracks,
duplicates or suspicious time overlap, so all of those are counters here.

Row schema (superset of protocol section 2.3):

    source_release, official_split, scenario_id, city_name, focal_track_id,
    focal_object_type, n_timestamps, dt_statistics, observed_timestep_range,
    available_future_range, n_tracks, n_valid_history_tracks, map_present,
    map_id, slice_id, source_log_id_if_available, raw_path, raw_sha256,
    map_sha256, provenance_group_id, eligibility_status, exclusion_reason
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .cities import try_normalize_city
from .config import FUTURE_START_INDEX, ORIGIN_INDEX, DatasetConfig, sha256_file
from .dataset import (
    EXCLUSION_REASONS,
    MapStore,
    RawScenario,
    evaluate_eligibility,
    read_scenario_parquet,
    window_anomaly,
)

__all__ = [
    "INVENTORY_COLUMNS",
    "discover_scenarios",
    "inventory_row",
    "build_inventory",
    "write_inventory",
    "read_inventory",
    "InventoryError",
]

INVENTORY_COLUMNS: Tuple[str, ...] = (
    "source_release",
    "official_split",
    "scenario_id",
    "city_name",
    # Raw parquet city value and a flag for values that do not map to a protocol code.
    # The canonical code lives in `city_name` so downstream selection lines up with the
    # protocol, while the raw value stays for traceability.
    "city_name_raw",
    "city_unmapped",
    "focal_track_id",
    "focal_object_type",
    "focal_category",
    "n_timestamps",
    "dt_statistics",
    "observed_timestep_range",
    "available_future_range",
    "n_tracks",
    "n_valid_history_tracks",
    "map_present",
    "map_id",
    "slice_id",
    "source_log_id_if_available",
    "raw_path",
    "raw_sha256",
    "map_sha256",
    "map_source",
    "provenance_group_id",
    "eligibility_status",
    "exclusion_reason",
    "n_valid_history",
    "n_valid_future",
    "valid_at_origin",
    "observed_at_origin",
    "read_error",
)

#: Default source release string; overridden by ``--release`` on the CLI.
DEFAULT_RELEASE = "av2_motion_forecasting_2.0.0"


class InventoryError(RuntimeError):
    """Raised when the dataset root does not look like an AV2 MF tree."""


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #


def discover_scenarios(
    split_dir: str | Path, pattern: str = "**/*.parquet", limit: Optional[int] = None
) -> List[Path]:
    """Find scenario parquet files below ``split_dir`` (both published layouts).

    Archive layout: ``<split>/<scenario_id>/scenario_<scenario_id>.parquet``.
    Flat layout: ``<split>/<scenario_id>.parquet``.
    Map JSONs never match the pattern, so the result is scenario files only.
    """
    root = Path(split_dir)
    if not root.exists():
        raise InventoryError(f"split directory does not exist: {root}")
    found = sorted(p for p in root.glob(pattern) if p.is_file())
    if limit is not None:
        found = found[: int(limit)]
    return found


# --------------------------------------------------------------------------- #
# Row construction
# --------------------------------------------------------------------------- #


def _range_str(mask: np.ndarray) -> Optional[str]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return None
    return f"[{int(idx[0])},{int(idx[-1])}]"


def _to_python(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def inventory_row(
    raw_path: str | Path,
    official_split: str,
    cfg: DatasetConfig,
    map_store: MapStore,
    release: str = DEFAULT_RELEASE,
    hash_files: bool = True,
    scenario: Optional[RawScenario] = None,
) -> Dict[str, Any]:
    """Build one inventory row; never raises for a bad file, records the reason."""
    path = Path(raw_path)
    row: Dict[str, Any] = {name: None for name in INVENTORY_COLUMNS}
    row.update(
        {
            "source_release": release,
            "official_split": official_split,
            "scenario_id": path.stem,
            "raw_path": str(path),
            "eligibility_status": "unknown",
            "exclusion_reason": None,
            "read_error": None,
        }
    )
    try:
        scen = scenario if scenario is not None else read_scenario_parquet(path)
    except Exception as exc:  # noqa: BLE001 - data quality, recorded not raised
        row.update(
            {
                "eligibility_status": "excluded",
                "exclusion_reason": "raw_read_error",
                "read_error": f"{type(exc).__name__}: {exc}",
            }
        )
        return row

    map_data, map_source = map_store.get(scen, path)
    map_present = map_data is not None and not map_data.is_empty
    anomaly = window_anomaly(scen, cfg)
    elig = evaluate_eligibility(scen, cfg, map_present, anomaly)
    stats = elig.stats
    focal = scen.track(scen.focal_track_id)

    # Normalise the city to the protocol code. Real parquet data carries full lowercase
    # names ("pittsburgh", "dearborn") while the protocol and the AV2 API use codes; a
    # mismatch here is silent, so unmappable values are flagged explicitly.
    city_code = try_normalize_city(scen.city_name)
    city_unmapped = city_code is None
    if city_unmapped:
        city_code = str(scen.city_name)

    row.update(
        {
            "scenario_id": scen.scenario_id,
            # Canonical protocol code (PIT/MIA/ATX/DTW/PAO/WDC). The published parquet
            # stores a full lowercase name, so the raw value is kept separately for
            # traceability. An unmappable city is recorded, never silently dropped.
            "city_name": city_code,
            "city_name_raw": scen.city_name,
            "city_unmapped": city_unmapped,
            "focal_track_id": scen.focal_track_id,
            "focal_object_type": stats.get("focal_object_type"),
            "focal_category": stats.get("focal_category"),
            "n_timestamps": int(scen.num_timestamps or len(scen.timestamps_ns)),
            "dt_statistics": scen.dt_seconds,
            "n_tracks": len(scen.tracks),
            "n_valid_history_tracks": stats.get("n_valid_history_tracks"),
            "map_present": bool(map_present),
            "map_id": scen.map_id,
            "slice_id": scen.slice_id,
            "source_log_id_if_available": None,
            "map_source": map_source,
            "n_valid_history": stats.get("n_valid_history"),
            "n_valid_future": stats.get("n_valid_future"),
            "valid_at_origin": stats.get("valid_at_origin"),
            "observed_at_origin": stats.get("observed_at_origin"),
            "eligibility_status": "eligible" if elig.eligible else "excluded",
            "exclusion_reason": None if elig.eligible else elig.reason,
        }
    )
    if focal is not None:
        row["observed_timestep_range"] = _range_str(focal.observed)
        row["available_future_range"] = _range_str(focal.present[FUTURE_START_INDEX:])
    if map_data is not None:
        row["map_sha256"] = map_data.sha256
    if hash_files:
        row["raw_sha256"] = sha256_file(path)
        if row["map_sha256"] is None and map_data is not None and map_data.source_path:
            row["map_sha256"] = sha256_file(map_data.source_path)
    return {key: _to_python(value) for key, value in row.items()}


def build_inventory(
    cfg: DatasetConfig,
    splits: Sequence[Tuple[str, str]] = (("train", "train"), ("val", "val")),
    limit_per_split: Optional[int] = None,
    release: str = DEFAULT_RELEASE,
    hash_files: bool = True,
    progress_every: int = 0,
    on_progress=None,
) -> List[Dict[str, Any]]:
    """Scan the configured dataset root and inventory every scenario file.

    ``splits`` maps ``(directory_name, official_split_name)``.  The result
    always contains one row per discovered file; nothing is dropped here.
    """
    root = Path(cfg.root)
    roots = list(cfg.map_search_roots)
    if not roots:
        roots = [root / "maps", root / "map"]
    map_store = MapStore(
        search_roots=roots,
        fallback_map_path=(
            cfg.shared_fallback_map_path if cfg.allow_shared_fallback_map else None
        ),
        cache_size=256,
    )
    rows: List[Dict[str, Any]] = []
    seen = 0
    for dir_name, official_split in splits:
        split_dir = root / dir_name
        files = discover_scenarios(split_dir, limit=limit_per_split)
        for path in files:
            rows.append(
                inventory_row(
                    path,
                    official_split,
                    cfg,
                    map_store,
                    release=release,
                    hash_files=hash_files,
                )
            )
            seen += 1
            if progress_every and on_progress and seen % progress_every == 0:
                on_progress(seen, len(rows))
    return rows


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def write_inventory(
    rows: Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Persist ``scenario_inventory.parquet`` and ``inventory.json``."""
    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows), columns=list(INVENTORY_COLUMNS))
    parquet_path = out / "scenario_inventory.parquet"
    df.to_parquet(parquet_path, index=False)

    summary: Dict[str, Any] = {
        "n_files": int(len(df)),
        "n_eligible": int((df["eligibility_status"] == "eligible").sum())
        if len(df)
        else 0,
        "exclusion_counts": (
            df.loc[df["eligibility_status"] == "excluded", "exclusion_reason"]
            .value_counts(dropna=False)
            .to_dict()
            if len(df)
            else {}
        ),
        "city_counts": df["city_name"].value_counts().to_dict() if len(df) else {},
        "eligible_by_city": (
            df.loc[df["eligibility_status"] == "eligible", "city_name"]
            .value_counts()
            .to_dict()
            if len(df)
            else {}
        ),
        "known_exclusion_reasons": list(EXCLUSION_REASONS),
        "columns": list(INVENTORY_COLUMNS),
    }
    if extra_metadata:
        summary.update(dict(extra_metadata))
    json_path = out / "inventory.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return {"parquet": str(parquet_path), "json": str(json_path)}


def read_inventory(path: str | Path) -> List[Dict[str, Any]]:
    import pandas as pd

    p = Path(path)
    if p.is_dir():
        p = p / "scenario_inventory.parquet"
    df = pd.read_parquet(p)
    missing = sorted(set(INVENTORY_COLUMNS) - set(df.columns))
    if missing:
        raise InventoryError(f"inventory {p} is missing columns: {missing}")
    return df.to_dict(orient="records")
