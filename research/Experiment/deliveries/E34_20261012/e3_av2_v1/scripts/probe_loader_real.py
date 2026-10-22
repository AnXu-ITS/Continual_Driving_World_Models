"""Drive E3's own inventory loader against REAL parquet files.

This is the tightest real-data test available without the full download: it exercises the
actual production code path (parquet -> Scenario -> eligibility -> inventory row) rather
than a reimplementation, so a wrong focal-track lookup cannot hide.

It reports, for each scenario:
  * focal track resolution and object type
  * history / future valid counts at the frozen origin (t=49)
  * eligibility status and exclusion reason
  * map resolution
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DatasetConfig  # noqa: E402
from src import dataset as ds  # noqa: E402

ROOT = Path(r"C:\E34_data\av2_motion")
OUT = Path(__file__).resolve().parents[1] / "protocol" / "loader_real_probe.json"
N = 500


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "train" / "*" / "scenario_*.parquet")))[:N]
    if not files:
        print("no real data")
        return 1

    cfg = DatasetConfig()
    loader = ds.read_scenario_parquet
    print("using src.dataset.read_scenario_parquet")

    statuses = Counter()
    reasons = Counter()
    focal_types = Counter()
    cities = Counter()
    n_valid_hist = Counter()
    n_valid_fut = Counter()
    errors = []
    ok_examples = []

    for i, fp in enumerate(files):
        try:
            scen = loader(Path(fp))
        except Exception as exc:  # noqa: BLE001
            if len(errors) < 5:
                errors.append(f"{Path(fp).name}: {type(exc).__name__}: {exc}")
            continue
        cities[str(getattr(scen, "city_name", "?"))] += 1
        focal_id = getattr(scen, "focal_track_id", None)
        tr = None
        if hasattr(scen, "track"):
            tr = scen.track(focal_id)
        elif hasattr(scen, "tracks"):
            tr = next((t for t in scen.tracks if getattr(t, "track_id", None) == focal_id), None)
        if tr is None:
            reasons["focal_track_absent"] += 1
            continue
        ftype = getattr(tr, "object_type", None)
        ftype = getattr(ftype, "value", ftype)
        focal_types[str(ftype)] += 1

        comp = Path(fp).parent / f"log_map_archive_{getattr(scen, 'scenario_id', '')}.json"
        map_present = comp.exists()

        if hasattr(ds, "evaluate_eligibility"):
            try:
                verdict = ds.evaluate_eligibility(scen, cfg, map_present)
                st = getattr(verdict, "eligible", None)
                statuses["eligible" if st else "excluded"] += 1
                stt = getattr(verdict, "stats", {}) or {}
                if "n_valid_history" in stt:
                    n_valid_hist[int(stt["n_valid_history"])] += 1
                if "n_valid_future" in stt:
                    n_valid_fut[int(stt["n_valid_future"])] += 1
                if not st:
                    reasons[str(getattr(verdict, "reason", "unknown"))] += 1
                    if len(ok_examples) < 3:
                        ok_examples.append({
                            "file": Path(fp).name,
                            "focal": str(focal_id),
                            "focal_type": str(ftype),
                            "map_present": map_present,
                            "reason": str(getattr(verdict, "reason", "?")),
                            "stats": {k: v for k, v in stt.items()
                                      if isinstance(v, (int, float, str, bool))},
                        })
            except Exception as exc:  # noqa: BLE001
                statuses["error"] += 1
                if len(errors) < 5:
                    errors.append(f"eligibility {Path(fp).name}: {type(exc).__name__}: {exc}")

    report = {
        "script": "scripts/probe_loader_real.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "n_files": len(files),
        "cities": dict(cities),
        "focal_object_types": dict(focal_types),
        "eligibility": dict(statuses),
        "exclusion_reasons": dict(reasons),
        "history_valid_histogram_top": dict(n_valid_hist.most_common(5)),
        "future_valid_histogram_top": dict(n_valid_fut.most_common(5)),
        "errors": errors,
        "excluded_examples": ok_examples,
    }

    print()
    print(f"files parsed        : {sum(cities.values())}/{len(files)}")
    print(f"cities              : {dict(cities)}")
    print(f"focal object types  : {dict(focal_types)}")
    print(f"eligibility         : {dict(statuses)}")
    print(f"exclusion reasons   : {dict(reasons)}")
    print(f"history-valid hist  : {dict(n_valid_hist.most_common(5))}")
    print(f"future-valid hist   : {dict(n_valid_fut.most_common(5))}")
    if errors:
        print("errors:")
        for e in errors:
            print("   ", e)
    if ok_examples:
        print("excluded examples:")
        for e in ok_examples:
            print("   ", json.dumps(e, ensure_ascii=False)[:220])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
