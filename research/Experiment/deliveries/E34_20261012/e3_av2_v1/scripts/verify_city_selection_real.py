"""End-to-end city selection against REAL AV2 data through the production loader.

Verifies the city-identity fix: read real parquet -> normalise to protocol codes ->
inventory rows -> select_cities. Before the fix this returned selected=[] and
sufficient=False, which reads as "no city has enough data" rather than as a bug.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import splits  # noqa: E402
from src.config import DatasetConfig  # noqa: E402
from src.dataset import evaluate_eligibility, read_scenario_parquet  # noqa: E402

ROOT = Path(r"C:\E34_data\av2_motion")
OUT = Path(__file__).resolve().parents[1] / "protocol" / "city_selection_real.json"
N = 3000


def main() -> int:
    files = sorted(glob.glob(str(ROOT / "train" / "*" / "scenario_*.parquet")))[:N]
    if not files:
        print("no real data")
        return 1
    cfg = DatasetConfig()

    rows = []
    codes = Counter()
    for i, fp in enumerate(files):
        p = Path(fp)
        try:
            scen = read_scenario_parquet(p)
        except Exception:  # noqa: BLE001
            continue
        codes[scen.city_name] += 1
        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        verdict = evaluate_eligibility(scen, cfg, comp.exists())
        rows.append({
            "scenario_id": scen.scenario_id,
            "city_name": scen.city_name,
            "official_split": "train",
            "eligibility_status": "eligible" if verdict.eligible else "excluded",
            "provenance_group_id": f"g{i:06d}",
        })

    print(f"real scenarios read : {len(rows)}")
    print(f"city codes          : {dict(codes)}")
    eligible = sum(1 for r in rows if r["eligibility_status"] == "eligible")
    print(f"eligible            : {eligible} ({100*eligible/max(len(rows),1):.1f}%)")
    print()

    # Development-scale thresholds so a partial split can still be interrogated.
    result = splits.select_cities(
        rows, cfg,
        dev_train_target=20, dev_eval_target=5, preformal_target=2,
        core_target=40, return_target=40, eval_target=10, min_eval_per_city=5,
    )
    rep = getattr(result, "report", result)
    print(f"selected   : {rep.get('selected')}")
    print(f"sufficient : {rep.get('sufficient')}")
    print()
    print("per-city decision (eligible counts vs development-scale need):")
    for d in rep.get("decisions", []):
        print(f"  {d['city']} ({d['parquet_name']:>13s}) train={d['train_eligible']:5d} "
              f"val={d['val_eligible']:5d} need_train={d['train_need']:4d} "
              f"need_val={d['val_need']:3d} -> {'SELECTED' if d['selected'] else 'no'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "script": "scripts/verify_city_selection_real.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "n_read": len(rows),
        "city_codes": dict(codes),
        "eligible": eligible,
        "selected": rep.get("selected"),
        "sufficient": rep.get("sufficient"),
        "decisions": rep.get("decisions"),
        "note": ("Development-scale thresholds and a PARTIAL train split (download in "
                 "progress). This is not the formal city_selection.json."),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
