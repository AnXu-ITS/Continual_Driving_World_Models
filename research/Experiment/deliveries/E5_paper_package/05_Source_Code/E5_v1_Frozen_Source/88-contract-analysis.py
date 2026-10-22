#!/usr/bin/env python3
"""
E5 : re-analyse the EXISTING variance-pilot data under the safety contract.

No re-run is needed. The pilot already recorded, for every deployment episode of
every method/block/bundle, the full per-step geometry row
(gap, rel_speed, ego_speed, ego_accel) that the contract consumes. So the contract
outcome can be derived from frozen raw data - which is the point of having saved it.

This matters because the pilot's headline finding was that the task was DEGENERATE
(completion 1.000, collisions 0.000 for every method). The safety contract supplies
the decision-relevant failable metric that was missing, and this script checks
whether, with the contract, the task is actually non-degenerate.

Also reports per-bundle discipline: section 13 requires the seed bundle to be the
independent unit, so the contract metric is computed per bundle and the paired
bundle effects are formed the same way as the primary metrics.
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import (GAP_MIN_M, TTC_MIN_S, evaluate_step)

PILOT = "/opt/e5/runs/pilot"
OUT = "/opt/e5/runs/pilot/contract_report.json"


def episode_contract(geo_rows):
    """Recompute the contract from recorded rows, using min gap and min TTC."""
    n_viol = 0
    n = 0
    min_gap = float("inf")
    min_ttc = float("inf")
    for row in geo_rows:
        gap, rel, v = float(row[0]), float(row[1]) if len(row) > 1 else 0.0, \
            float(row[2]) if len(row) > 2 else 0.0
        r = evaluate_step(gap, rel, v)
        n += 1
        min_gap = min(min_gap, r["gap"])
        min_ttc = min(min_ttc, r["ttc"])
        if r["violate"]:
            n_viol += 1
    return {"n": n, "n_viol": n_viol,
            "viol_rate": n_viol / n if n else 0.0,
            "failed": n_viol > 0,
            "min_gap": min_gap if min_gap != float("inf") else None,
            "min_ttc": None if min_ttc == float("inf") else min_ttc}


def main():
    files = sorted(glob.glob(os.path.join(PILOT, "pilot_*_bundle*.json")))
    if not files:
        print("no pilot records"); return 2

    print("=" * 78)
    print("E5  CONTRACT RE-ANALYSIS OF THE FROZEN PILOT DATA")
    print("=" * 78)
    print(f"thresholds: GAP_MIN={GAP_MIN_M} m  TTC_MIN={TTC_MIN_S} s")
    print(f"records: {len(files)}\n")

    # ---- discover which geometry keys the pilot actually stored -------------
    d0 = json.load(open(files[0]))
    # NB: keys starting with "ep_" include the scalar "ep_seed0" alongside the
    # ep_N / ep_S / ep_N_return episode lists, so require a list of dicts.
    keys = [k for k in d0
            if k.startswith("ep_") and isinstance(d0[k], list)
            and d0[k] and isinstance(d0[k][0], dict)]
    print(f"per-episode keys present: {keys}")
    has_geo = any(bool(e.get("geometry")) for k in keys for e in d0[k])
    print(f"per-step geometry available in pilot records: {has_geo}\n")
    if not has_geo:
        print("The pilot did NOT persist per-step geometry, so the contract cannot be")
        print("recomputed from it. The contract must therefore be measured in a short")
        print("re-run. Report this as the finding.")
        with open(OUT, "w") as f:
            json.dump({"geometry_persisted": False,
                       "note": "pilot stored only aggregate metrics; contract needs a "
                               "dedicated run"}, f, indent=2)
        return 0

    # ---- recompute contract per method/bundle/block -------------------------
    recs = {}
    for f in files:
        d = json.load(open(f))
        recs[(d["method"], d["bundle"])] = d

    bundles = sorted({b for (_, b) in recs})
    methods = sorted({m for (m, _) in recs})
    print(f"bundles {bundles}  methods {methods}\n")

    table = {}
    for meth in methods:
        for blk in ("N", "S", "N_return"):
            per_bundle = []
            for b in bundles:
                d = recs[(meth, b)]
                rows = d.get("ep_%s" % blk, [])
                eps = [episode_contract(e.get("geometry", [])) for e in rows
                       if e.get("geometry")]
                if not eps:
                    continue
                per_bundle.append({
                    "bundle": b,
                    "failure_rate": float(np.mean([e["failed"] for e in eps])),
                    "mean_viol_rate": float(np.mean([e["viol_rate"] for e in eps])),
                    "median_min_gap": float(np.median(
                        [e["min_gap"] for e in eps if e["min_gap"] is not None])),
                    "n_ep": len(eps),
                })
            if per_bundle:
                fr = np.array([p["failure_rate"] for p in per_bundle])
                table[f"{meth}:{blk}"] = {
                    "per_bundle": per_bundle,
                    "failure_rate_mean": float(fr.mean()),
                    "failure_rate_sd": float(fr.std(ddof=1)) if len(fr) > 1 else None,
                    "failure_rate_range": [float(fr.min()), float(fr.max())],
                }
                print(f"  {meth:<2} {blk:<9} failure_rate mean={fr.mean():.3f} "
                      f"sd={fr.std(ddof=1) if len(fr) > 1 else float('nan'):.3f} "
                      f"range=[{fr.min():.3f},{fr.max():.3f}]  "
                      f"per-bundle={[round(float(x),3) for x in fr]}")

    # ---- is the contract metric non-degenerate? ----------------------------
    print("\n--- degeneracy check with the contract in place ---")
    fr_all = {k: v["failure_rate_mean"] for k, v in table.items()}
    distinct = len({round(v, 6) for v in fr_all.values()})
    print(f"  distinct mean failure rates across method/block: {distinct}")
    if distinct <= 1:
        print("  STILL DEGENERATE under the contract.")
    else:
        print("  NON-DEGENERATE: the contract separates at least some method/block")
        print("  cells, which the completion/collision metrics could not.")

    # ---- paired bundle effects on the contract ------------------------------
    print("\n--- section 13 paired bundle effects on contract failure rate ---")
    def pb(meth, blk):
        return np.array([p["failure_rate"] for p in table[f"{meth}:{blk}"]["per_bundle"]])
    effects = {}
    try:
        for label, (a, b) in (("E-F on S", ("E", "S")), ("P-E on S", ("P", "S")),
                              ("P-F on S", ("P", "S"))):
            if label == "P-F on S":
                d = pb("P", "S") - pb("F", "S")
            else:
                x = "E" if label.startswith("E") else "P"
                y = "F" if label.endswith("F on S") else "E"
                d = pb(x, "S") - pb(y, "S")
            if len(d) > 1:
                sd = float(d.std(ddof=1))
                tcrit = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776}.get(len(d) - 1, 2.571)
                effects[label] = {"values": [float(v) for v in d],
                                  "mean": float(d.mean()), "sd": sd,
                                  "ci95": tcrit * sd / math.sqrt(len(d)),
                                  "sign_flips": bool((d > 0).any() and (d < 0).any())}
                print(f"  {label:<12} values={[round(float(v),3) for v in d]} "
                      f"mean={d.mean():+.3f} sd={sd:.3f} "
                      f"95%CI=+/-{effects[label]['ci95']:.3f}"
                      f"{'  SIGN FLIPS' if effects[label]['sign_flips'] else ''}")
    except KeyError as e:
        print(f"  (missing cell {e})")

    out = {"geometry_persisted": True, "thresholds": {"gap_min_m": GAP_MIN_M,
                                                      "ttc_min_s": TTC_MIN_S},
           "table": table, "paired_effects": effects,
           "distinct_mean_failure_rates": distinct,
           "degenerate_under_contract": distinct <= 1}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nsaved: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
