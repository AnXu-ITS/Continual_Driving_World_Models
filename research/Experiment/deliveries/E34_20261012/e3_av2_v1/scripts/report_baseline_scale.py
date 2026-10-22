"""Report the constant-velocity baseline ADE/FDE on real AV2 data.

This is the first metric number produced from real data and serves as a scale anchor:
a learned model must beat it, and an out-of-band value would indicate a coordinate or unit
error rather than a modelling result.
"""
from __future__ import annotations

import glob
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FUTURE_STEPS, HISTORY_STEPS, DatasetConfig, TensorSpec  # noqa: E402
from src.dataset import (  # noqa: E402
    labels_view,
    load_map_json,
    preprocess_scenario,
    read_scenario_parquet,
)
from src.metrics import constant_velocity_baseline  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "baseline_scale_real.json"
ARCHIVE = Path(r"C:\E34_data\av2_motion\train")
N = 200


def main() -> int:
    files = sorted(glob.glob(str(ARCHIVE / "*" / "scenario_*.parquet")))[:N]
    if not files:
        print("no real data")
        return 1
    cfg, spec = DatasetConfig(), TensorSpec()

    ades, fdes, e1, e3, e6 = [], [], [], [], []
    per_city = Counter()
    skipped = Counter()

    for fp in files:
        p = Path(fp)
        scen = read_scenario_parquet(p)
        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        sample, reason, _ = preprocess_scenario(
            scen, load_map_json(comp) if comp.exists() else None, spec, cfg, "b")
        if sample is None:
            skipped[reason or "unknown"] += 1
            continue
        t = sample.tensors
        hist = np.asarray(t["actor_states"])[:, :HISTORY_STEPS, :]
        valid_h = np.asarray(t["actor_valid"])[:, :HISTORY_STEPS]
        lab = labels_view(t)
        fut = np.asarray(lab["future_pos"])
        fv = np.asarray(lab["future_valid"])

        if not fv[0].any() or int(valid_h[0].sum()) < 2:
            skipped["focal_not_scoreable"] += 1
            continue

        pred = constant_velocity_baseline(hist[0][:, :2], valid_h[0], n_future=FUTURE_STEPS)
        err = np.linalg.norm(pred - fut[0], axis=-1)
        m = fv[0]
        if not m.any():
            skipped["no_valid_future"] += 1
            continue
        ades.append(float(err[m].mean()))
        fdes.append(float(np.linalg.norm(pred[-1] - fut[0][-1])))
        # 1 s = 10 steps, 3 s = 30, 6 s = 60
        e1.append(float(err[:10][m[:10]].mean()) if m[:10].any() else float("nan"))
        e3.append(float(err[:30][m[:30]].mean()) if m[:30].any() else float("nan"))
        e6.append(float(err[:60][m[:60]].mean()) if m[:60].any() else float("nan"))
        per_city[scen.city_name] += 1

    def stat(xs):
        xs = [x for x in xs if np.isfinite(x)]
        if not xs:
            return None
        return {"mean": round(statistics.fmean(xs), 4),
                "median": round(statistics.median(xs), 4),
                "p10": round(float(np.percentile(xs, 10)), 4),
                "p90": round(float(np.percentile(xs, 90)), 4),
                "n": len(xs)}

    report = {
        "script": "scripts/report_baseline_scale.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "model": "constant_velocity (no training)",
        "units": "metres, metric recomputed in metric coordinates",
        "n_scored": len(ades),
        "skipped": dict(skipped),
        "per_city_scored": dict(per_city),
        "ADE_6s": stat(ades),
        "FDE_6s": stat(fdes),
        "error_1s": stat(e1),
        "error_3s": stat(e3),
        "error_6s": stat(e6),
        "interpretation": (
            "Reference scale only. A learned E3 model must beat these numbers; this file "
            "says nothing about model quality and is not an E3 result."),
    }

    print(f"scored focal trajectories : {len(ades)}")
    print(f"skipped                   : {dict(skipped)}")
    print(f"per city                  : {dict(per_city)}")
    print()
    for k in ("error_1s", "error_3s", "error_6s", "ADE_6s", "FDE_6s"):
        s = report[k]
        if s:
            print(f"{k:9s}: mean={s['mean']:8.4f} m  median={s['median']:8.4f}  "
                  f"p10={s['p10']:7.4f}  p90={s['p90']:8.4f}  (n={s['n']})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
