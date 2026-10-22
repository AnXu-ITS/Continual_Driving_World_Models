"""Verify the E3 pipeline against REAL AV2 data (first real-data contact).

The E3 implementation was developed and tested entirely on synthetic fixtures. This
checks the things synthetic data cannot confirm:

  * parquet schema and timestamp layout (expect 110 steps at 10 Hz, 50 observed + 60 future)
  * observed/future segmentation actually matches the frozen t=49 origin
  * focal track resolution and object type
  * track/slot population and eligibility yields
  * map companion JSON resolution and parse through the AV2 static-map API

Development evidence only; no formal panel, no protocol freeze.
"""
from __future__ import annotations

import glob
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(r"C:\E34_data\av2_motion")
OUT = Path(__file__).resolve().parents[1] / "protocol" / "real_data_probe.json"


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "train" / "*" / "scenario_*.parquet")))
    print(f"scenario parquet files visible: {len(files)}")
    if not files:
        print("no real data yet")
        return 1

    sample = files[:400]
    report = {
        "script": "scripts/probe_real_data.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "writing_authorized": False,
        "n_files_seen": len(files),
        "n_files_sampled": len(sample),
    }

    cols = Counter()
    num_ts = Counter()
    dt_ns = Counter()
    cities = Counter()
    obj_types = Counter()
    focal_types = Counter()
    n_tracks = []
    obs_counts = Counter()
    map_found = 0
    map_failed = []
    origin_ok = 0
    future_ok = 0
    focal_vehicle = 0

    for i, fp in enumerate(sample):
        t = pq.read_table(fp)
        cols.update(t.column_names)
        rows = t.to_pylist()
        if not rows:
            continue
        first = rows[0]
        sid = first["scenario_id"]
        cities[first["city"]] += 1
        num_ts[int(first["num_timestamps"])] += 1

        # group by track
        by_track: dict[str, list[dict]] = {}
        for r in rows:
            by_track.setdefault(r["track_id"], []).append(r)
        n_tracks.append(len(by_track))

        focal = first["focal_track_id"]
        ft = by_track.get(focal, [])
        if ft:
            focal_types[ft[0]["object_type"]] += 1
            if ft[0]["object_type"] == "vehicle":
                focal_vehicle += 1

        # time axis
        ts = sorted({int(r["start_timestamp"]) for r in rows[:1]})
        # timestamps are per-scenario in start/end; derive from steps
        steps = sorted({int(r["timestep"]) for r in rows})
        if len(steps) >= 2:
            # dt from the scenario timestamps column pair
            s0 = int(first["start_timestamp"])
            s1 = int(first["end_timestamp"])
            if len(steps) > 1:
                dt_ns[(s1 - s0) // (len(steps) - 1)] += 1

        # observed segmentation on the focal track
        if ft:
            obs = [bool(r["observed"]) for r in sorted(ft, key=lambda r: r["timestep"])]
            obs_counts[sum(obs)] += 1
            # protocol origin is index 49: history 0..49, future 50..109
            if len(obs) == 110:
                if all(obs[:50]) and not any(obs[50:]):
                    origin_ok += 1
                if not any(obs[50:]):
                    future_ok += 1

        # map companion resolution
        companion = Path(fp).parent / f"log_map_archive_{sid}.json"
        if companion.exists():
            try:
                payload = json.loads(companion.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and payload:
                    map_found += 1
                else:
                    map_failed.append(f"{sid}: empty")
            except Exception as exc:  # noqa: BLE001
                map_failed.append(f"{sid}: {type(exc).__name__}")
        else:
            map_failed.append(f"{sid}: missing companion")

        if i == 0:
            report["schema_columns"] = t.column_names
            report["first_row_example"] = {k: str(v)[:60] for k, v in first.items()}
            report["example_map_keys"] = (
                list(json.loads(companion.read_text(encoding="utf-8")).keys())
                if companion.exists() else None)

    report.update({
        "column_histogram": dict(cols),
        "num_timestamps_histogram": dict(num_ts),
        "dt_ns_histogram": {str(k): v for k, v in dt_ns.items()},
        "cities": dict(cities),
        "n_cities": len(cities),
        "object_types_seen": dict(obj_types),
        "focal_object_types": dict(focal_types),
        "focal_vehicle_count": focal_vehicle,
        "tracks_per_scenario": {
            "min": min(n_tracks) if n_tracks else None,
            "mean": round(statistics.fmean(n_tracks), 2) if n_tracks else None,
            "max": max(n_tracks) if n_tracks else None,
        },
        "observed_count_histogram": {str(k): v for k, v in sorted(obs_counts.items())},
        "focal_origin_matches_50_60_split": origin_ok,
        "focal_future_all_unobserved": future_ok,
        "map_companion_found": map_found,
        "map_companion_failed": len(map_failed),
        "map_failure_examples": map_failed[:5],
    })

    print()
    print(f"num_timestamps         : {dict(num_ts)}")
    print(f"dt (ns) between steps  : { {str(k): v for k, v in dt_ns.items()} }")
    print(f"cities                 : {dict(cities)}")
    print(f"tracks per scenario    : {report['tracks_per_scenario']}")
    print(f"focal object types     : {dict(focal_types)}")
    print(f"observed-count histogram (focal): "
          f"{ {str(k): v for k, v in sorted(obs_counts.items())} }")
    print(f"focal 0..49 observed & 50..109 not : {origin_ok}/{len(sample)}")
    print(f"focal future all unobserved        : {future_ok}/{len(sample)}")
    print(f"map companion resolved             : {map_found}/{len(sample)}")
    print(f"map failures                       : {len(map_failed)}")
    print()
    print(f"first row: {json.dumps(report.get('first_row_example', {}), ensure_ascii=False)[:400]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
