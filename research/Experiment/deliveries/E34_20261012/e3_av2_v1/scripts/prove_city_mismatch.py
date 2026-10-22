"""Prove the city-name mismatch between the AV2 parquet and the E3 city_preference.

The published parquet stores full lowercase city names ("pittsburgh", "dearborn", ...)
while `DatasetConfig.city_preference` and the protocol use the AV2 API codes
("PIT", "DTW", ...). `splits.select_cities` looks up `cfg.city_preference` entries in a
dict keyed by the real parquet values, so with real data every city misses and selection
fails.

This script demonstrates the failure on real data so the fix is grounded in evidence
rather than in reading the code.
"""
from __future__ import annotations

import glob
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import splits  # noqa: E402
from src.config import DatasetConfig  # noqa: E402

ROOT = Path(r"C:\E34_data\av2_motion")


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "train" / "*" / "scenario_*.parquet")))[:500]
    if not files:
        print("no real data")
        return 1

    real_cities = Counter()
    for fp in files:
        rows = pq.read_table(fp, columns=["city"]).to_pylist()
        if rows:
            real_cities[rows[0]["city"]] += 1

    cfg = DatasetConfig()
    print(f"config.city_preference : {cfg.city_preference}")
    print(f"cities present in data : {sorted(real_cities)}")
    print()

    # Reproduce select_cities' lookup step exactly: it builds `counts` keyed by the
    # parquet city value, then iterates cfg.city_preference and does counts.get(city).
    counts = {c: {"train": n, "val": 0, "other": 0} for c, n in real_cities.items()}
    misses = []
    for city in cfg.city_preference:
        entry = counts.get(city)
        if entry is None:
            misses.append(city)

    print(f"city_preference entries that MISS the data keys: {misses}")
    print()

    # Now call the real function to show the observable outcome.
    rows = []
    for i, fp in enumerate(files):
        r = pq.read_table(fp, columns=["city"]).to_pylist()
        if not r:
            continue
        rows.append({
            "scenario_id": f"s{i:06d}",
            "city_name": r[0]["city"],
            "official_split": "train",
            "eligibility_status": "eligible",
            "provenance_group_id": f"g{i:06d}",
        })

    try:
        result = splits.select_cities(rows, cfg)
        report = getattr(result, "report", result)
        selected = report.get("selected") if isinstance(report, dict) else None
        print(f"select_cities -> selected: {selected}")
        print(f"select_cities -> sufficient: {report.get('sufficient') if isinstance(report, dict) else '?'}")
    except Exception as exc:  # noqa: BLE001
        print(f"select_cities raised {type(exc).__name__}: {exc}")

    print()
    print("EXPECTED AFTER FIX: 'PIT' must resolve to the data value 'pittsburgh'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
