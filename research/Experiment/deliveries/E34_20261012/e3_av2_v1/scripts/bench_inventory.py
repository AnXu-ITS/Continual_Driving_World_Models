"""Find the inventory throughput bottleneck before committing to a long scan.

The first full-corpus attempt managed about 2 files/s, which would take roughly 4 hours for
224,896 scenarios. This times each stage of processing one scenario so the cost can be
attributed rather than guessed, then extrapolates.

Stages timed:
  parquet_read   read_scenario_parquet
  map_json       load_map_json on the companion file (and whether it is cached)
  eligibility    evaluate_eligibility + window_anomaly
  total          the same function the inventory uses, end to end
"""
from __future__ import annotations

import glob
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DatasetConfig  # noqa: E402
from src.dataset import (  # noqa: E402
    evaluate_eligibility,
    load_map_json,
    read_scenario_parquet,
    window_anomaly,
)

ROOT = Path(r"C:\E34_data\av2_motion")
N = 60


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "train" / "*" / "scenario_*.parquet")))[:N]
    if not files:
        print("no data")
        return 1
    cfg = DatasetConfig()

    t_parquet, t_map, t_elig, t_total = [], [], [], []
    map_cached_hits = 0
    for fp in files:
        p = Path(fp)
        t0 = time.perf_counter()
        scen = read_scenario_parquet(p)
        t1 = time.perf_counter()
        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        before = time.perf_counter()
        md = load_map_json(comp) if comp.exists() else None
        after = time.perf_counter()
        t2 = time.perf_counter()
        anomaly = window_anomaly(scen, cfg)
        evaluate_eligibility(scen, cfg, md is not None and not md.is_empty, anomaly)
        t3 = time.perf_counter()

        t_parquet.append(t1 - t0)
        t_map.append(after - before)
        t_elig.append(t3 - t2)
        t_total.append(t3 - t0)

    def s(xs):
        return (f"mean={statistics.fmean(xs)*1000:8.2f} ms  "
                f"median={statistics.median(xs)*1000:8.2f} ms  "
                f"max={max(xs)*1000:8.2f} ms")

    print(f"scenarios timed: {len(files)}")
    print(f"  parquet_read : {s(t_parquet)}")
    print(f"  map_json     : {s(t_map)}")
    print(f"  eligibility  : {s(t_elig)}")
    print(f"  TOTAL        : {s(t_total)}")
    print()
    mean_total = statistics.fmean(t_total)
    print(f"mean per scenario : {mean_total*1000:.2f} ms")
    if mean_total > 0:
        print(f"projected 224,896 scenarios: {224896*mean_total/60:.1f} min "
              f"({224896*mean_total/3600:.2f} h)")
    share = {k: statistics.fmean(v)/mean_total for k, v in
             (("parquet", t_parquet), ("map_json", t_map), ("eligibility", t_elig))}
    print()
    print("time share:", {k: f"{v*100:.1f}%" for k, v in share.items()})
    print()
    print("NOTE: this excludes raw_sha256 and map_sha256 hashing. If the formal inventory")
    print("needs content hashes, add the file-read cost for both the parquet and the map JSON.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
