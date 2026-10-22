#!/usr/bin/env python3
"""
E5 : investigate every cell where the safety-contract guard rail triggered.

The formal protocol says the contract is a GUARD RAIL, not an endpoint, and that a
non-zero failure rate in any cell "is reported and investigated, not converted into an
effect size". The independent recomputation found a non-zero rate in 2 of 207 cells, so
this identifies them, quantifies them, and checks whether they indicate a method
difference or are isolated.

Reporting them is mandatory. Silently omitting them would misrepresent the run.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import (GAP_MIN_M, TTC_MIN_S, contract_summary,
                                evaluate_episode)

IN = "/opt/e5/runs/formal1"
OUT = "/opt/e5/runs/formal1/analysis"


def main():
    recs = {}
    for f in sorted(glob.glob(os.path.join(IN, "formal1_*_bundle*.json"))):
        d = json.load(open(f))
        recs[(d["method"], d["bundle"])] = d
    print("=" * 78)
    print("E5  SAFETY-CONTRACT GUARD RAIL INVESTIGATION")
    print("=" * 78)
    print(f"thresholds: GAP_MIN={GAP_MIN_M} m  TTC_MIN={TTC_MIN_S} s")
    print(f"cells: {len(recs)}\n")

    flagged = []
    for (m, b), d in sorted(recs.items()):
        for blk in ("N", "S", "N_return"):
            eps = [evaluate_episode(e["geometry"])
                   for e in d.get("ep_%s" % blk, []) if e.get("geometry")]
            if not eps:
                continue
            s = contract_summary(eps)
            if s["failure_rate"] > 0:
                flagged.append({"method": m, "bundle": b, "block": blk,
                                "n_episodes": s["n_episodes"],
                                "n_failed": int(round(s["failure_rate"] * s["n_episodes"])),
                                "failure_rate": s["failure_rate"],
                                "mean_min_gap_m": s["mean_min_gap_m"],
                                "mean_min_ttc_s": s["mean_min_ttc_s"]})

    if not flagged:
        print("  no cell triggered the guard rail.")
    else:
        print(f"  {len(flagged)} cell(s) triggered:\n")
        for x in flagged:
            print(f"  {x['method']} bundle{x['bundle']} {x['block']}: "
                  f"{x['n_failed']}/{x['n_episodes']} episodes "
                  f"(rate {x['failure_rate']:.3f})  "
                  f"mean min gap={x['mean_min_gap_m']:.2f} m  "
                  f"mean min ttc={x['mean_min_ttc_s']}")
        # which clause, and how far below threshold
        print("\n  --- per-episode detail ---")
        for x in flagged:
            d = recs[(x["method"], x["bundle"])]
            for e in d.get("ep_%s" % x["block"], []):
                if not e.get("geometry"):
                    continue
                r = evaluate_episode(e["geometry"])
                if r["episode_failed"]:
                    print(f"    {x['method']} b{x['bundle']} {x['block']} "
                          f"ep{e['episode']} (seed {e['episode_seed']}): "
                          f"min_gap={r['min_gap_m']:.2f} m "
                          f"(threshold {GAP_MIN_M}) "
                          f"min_ttc={r['min_ttc_s']} "
                          f"first_violation_step={r['first_violation_step']} "
                          f"n_viol={r['n_violations']}/{r['n_steps']}")

        # is this a method effect or isolated?
        by_method = {}
        for x in flagged:
            by_method.setdefault(x["method"], []).append(x)
        print(f"\n  by method: " +
              ", ".join(f"{k}={len(v)}" for k, v in sorted(by_method.items())))
        print(f"  total flagged: {len(flagged)} of {len(recs)*3} cells "
              f"({100*len(flagged)/(len(recs)*3):.2f}%)")
        print("\n  INTERPRETATION RULE (from the formal protocol): the contract is a")
        print("  guard rail. A non-zero rate is REPORTED and INVESTIGATED, never")
        print("  converted into an effect size, and never used as a primary endpoint.")

    out = {"thresholds": {"gap_min_m": GAP_MIN_M, "ttc_min_s": TTC_MIN_S},
           "flagged_cells": flagged,
           "n_flagged": len(flagged),
           "n_cells": len(recs) * 3,
           "interpretation": ("guard rail, not an endpoint; reported and investigated, "
                              "never converted into an effect size")}
    with open(os.path.join(OUT, "contract_guardrail_investigation.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/contract_guardrail_investigation.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
