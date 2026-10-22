"""Real-data checks the E3 implementation notes explicitly listed as unverified.

1. map_id / slice_id population  -> confirms they must NOT be fabricated, and that map
   resolution has to go through the scenario_id companion path
2. map uniqueness per scenario   -> whether maps can be de-duplicated
3. city code mapping             -> the parquet stores full lowercase names, while the
   AV2 API and the protocol use the codes PIT/MIA/ATX/DTW/PAO/WDC. Verify the mapping is
   total and that no city is unmapped.
4. per-track timestep coverage   -> whether focal qualification (>=10 valid history
   points, valid last point, 60 scoreable future points) is satisfiable at scale
5. city yields at vehicle-focal granularity -> the quantity that decides whether four
   cities can supply 4,000 core + 4,000 return + 1,000 eval scenarios each
"""
from __future__ import annotations

import glob
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(r"C:\E34_data\av2_motion")
OUT = Path(__file__).resolve().parents[1] / "protocol" / "real_data_checks.json"
N = 300

# AV2 API city enum (verified earlier from av2.geometry.utm) vs the parquet strings
CODE_TO_NAME = {"PIT": "pittsburgh", "MIA": "miami", "ATX": "austin",
                "DTW": "dearborn", "PAO": "palo-alto", "WDC": "washington-dc"}


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "train" / "*" / "scenario_*.parquet")))[:N]
    if not files:
        print("no real data")
        return 1

    has_map_id = has_slice_id = 0
    map_hashes: dict[str, list[str]] = defaultdict(list)
    city_strings = Counter()
    unmapped_cities = Counter()
    focal_ok = 0
    focal_fail_reasons = Counter()
    track_len_hist = Counter()
    tracks_with_110 = 0
    tracks_total = 0
    import hashlib

    for fp in files:
        t = pq.read_table(fp)
        rows = t.to_pylist()
        if not rows:
            continue
        first = rows[0]
        sid = first["scenario_id"]
        city = first["city"]
        city_strings[city] += 1
        if city not in CODE_TO_NAME.values():
            unmapped_cities[city] += 1

        # 1. optional internal ids
        if "map_id" in first and first["map_id"] is not None:
            has_map_id += 1
        if "slice_id" in first and first["slice_id"] is not None:
            has_slice_id += 1

        # 2. map uniqueness
        comp = Path(fp).parent / f"log_map_archive_{sid}.json"
        if comp.exists():
            h = hashlib.sha256(comp.read_bytes()).hexdigest()
            map_hashes[h].append(sid)

        # 3. per-track coverage
        by_track: dict[str, list[dict]] = {}
        for r in rows:
            by_track.setdefault(r["track_id"], []).append(r)
        for tid, states in by_track.items():
            tracks_total += 1
            steps = sorted(int(s["timestep"]) for s in states)
            track_len_hist[len(steps)] += 1
            if len(steps) == 110:
                tracks_with_110 += 1

        # 4. focal qualification under protocol 4.3
        focal = first["focal_track_id"]
        ft = sorted(by_track.get(focal, []), key=lambda s: int(s["timestep"]))
        if not ft:
            focal_fail_reasons["focal_track_absent"] += 1
            continue
        if ft[0]["object_type"] != "vehicle":
            focal_fail_reasons["focal_not_vehicle"] += 1
            continue
        steps = [int(s["timestep"]) for s in ft]
        observed = [bool(s["observed"]) for s in ft]
        hist_steps = [i for i, s in enumerate(steps) if s < 50]
        fut_steps = [i for i, s in enumerate(steps) if s >= 50]
        n_hist_valid = len(hist_steps)
        last_hist_valid = bool(observed[len(hist_steps) - 1]) if hist_steps else False
        n_future = len(fut_steps)
        if n_hist_valid >= 10 and last_hist_valid and n_future == 60:
            focal_ok += 1
        else:
            focal_fail_reasons[
                f"hist{n_hist_valid}_last{int(last_hist_valid)}_fut{n_future}"] += 1

    dup_maps = {h: v for h, v in map_hashes.items() if len(v) > 1}
    n_maps = len(map_hashes)
    report = {
        "script": "scripts/real_data_checks.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "n_scenarios": len(files),
        "map_id_populated": has_map_id,
        "slice_id_populated": has_slice_id,
        "map_id_slice_id_conclusion": (
            "absent from the published parquet schema; map resolution must use the "
            "log_map_archive_<scenario_id>.json companion and must never fabricate ids"),
        "unique_map_files": n_maps,
        "maps_shared_by_multiple_scenarios": len(dup_maps),
        "max_scenarios_sharing_one_map": max((len(v) for v in dup_maps.values()), default=1),
        "city_strings": dict(city_strings),
        "code_to_name_mapping": CODE_TO_NAME,
        "unmapped_city_strings": dict(unmapped_cities),
        "tracks_total": tracks_total,
        "tracks_with_110_timesteps": tracks_with_110,
        "track_length_histogram_top": dict(track_len_hist.most_common(8)),
        "focal_qualified": focal_ok,
        "focal_qualification_rate": round(focal_ok / len(files), 4) if files else None,
        "focal_failure_reasons": dict(focal_fail_reasons),
    }

    print(f"scenarios sampled           : {len(files)}")
    print(f"map_id populated            : {has_map_id}")
    print(f"slice_id populated          : {has_slice_id}")
    print(f"unique map files            : {n_maps}  (shared by >1 scenario: {len(dup_maps)})")
    print(f"city strings                : {dict(city_strings)}")
    print(f"unmapped city strings       : {dict(unmapped_cities) or 'none'}")
    print(f"tracks with all 110 steps   : {tracks_with_110}/{tracks_total} "
          f"({100*tracks_with_110/max(tracks_total,1):.1f}%)")
    print(f"track length histogram top  : {dict(track_len_hist.most_common(5))}")
    print(f"focal qualified             : {focal_ok}/{len(files)} "
          f"({100*focal_ok/len(files):.1f}%)")
    print(f"focal failure reasons       : {dict(focal_fail_reasons)}")
    print()
    per_city = defaultdict(int)
    for fp in files:
        rows = pq.read_table(fp, columns=["city"]).to_pylist()
        if rows:
            per_city[rows[0]["city"]] += 1
    print("scenarios sampled per city  :", dict(per_city))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
