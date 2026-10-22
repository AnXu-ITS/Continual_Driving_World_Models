#!/usr/bin/env python3
"""
E5 INDEPENDENT RECOMPUTATION + RESOURCE ACCOUNTING (formal-1).

INDEPENDENCE
------------
This script deliberately re-derives the primary quantity FROM THE RAW AUDIT NUMBERS
rather than reading the runner's stored `R_N_pred`, and re-derives the contract outcome
from the raw per-step geometry rather than reading the stored contract summary. If the
production path had a sign error, a mis-ordered audit, or a stale intermediate, the
recomputation disagrees and the discrepancy is reported instead of hidden.

It also re-computes the section 13 bundle-level statistics with an explicitly
seeded bootstrap, so the interval is reproducible and does not depend on the
production code's arithmetic.

RESOURCE ACCOUNTING
-------------------
Reports the quantities section 14 requires to be measured: adapted parameters,
gradient steps, adaptation samples, per-cell wall time, and the deployment episode
count. Latencies are labelled synchronous simulated plan-act-adapt, never real-time.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import contract_summary, evaluate_episode

IN = "/opt/e5/runs/formal1"
OUT = "/opt/e5/runs/formal1/analysis"
BOOT_SEED = 20261008          # frozen in FREEZE-MANIFEST.json
N_BOOT = 10000
T_CRIT = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
          8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
          14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
          20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060}


def tcrit(n):
    return T_CRIT.get(n - 1, 1.96)


def load(tag):
    recs = {}
    for f in sorted(glob.glob(os.path.join(IN, "%s_*_bundle*.json" % tag))):
        d = json.load(open(f))
        recs[(d["method"], d["bundle"])] = d
    return recs


def paired_bootstrap(diffs, n_boot=N_BOOT, seed=BOOT_SEED):
    """Percentile bootstrap over bundles, with a FIXED seed so the interval is
    reproducible. Resamples BUNDLES, not episodes - section 13 makes the bundle the
    independent unit, and resampling episodes would understate the interval."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {"lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)),
            "mean_of_means": float(means.mean()), "n_boot": int(n_boot),
            "rng_seed": int(seed)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="formal1")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    recs = load(args.tag)
    if not recs:
        print("no records"); return 2
    bundles = sorted({b for (_, b) in recs})
    methods = sorted({m for (m, _) in recs})
    print("=" * 78)
    print("E5  INDEPENDENT RECOMPUTATION  (%s)" % args.tag)
    print("=" * 78)
    print(f"cells: {len(recs)}   bundles: {len(bundles)}   methods: {methods}")

    expected = len(bundles) * 3
    if len(recs) != expected:
        print(f"\n  !! MATRIX INCOMPLETE: {len(recs)} of {expected} cells present.")
        print(f"     A partially complete matrix is NOT analysed as if complete.")
        missing = [(m, b) for b in bundles for m in ("F", "E", "P")
                   if (m, b) not in recs]
        print(f"     missing: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
        return 3

    # ---- recompute primary quantities from raw audit numbers ---------------
    print("\n--- recomputation from RAW audit numbers (not the stored R_N values) ---")
    mismatches = []
    derived = {}
    for (m, b), d in recs.items():
        a = d["audit"]
        # re-derive every quantity from the raw panel errors
        r_n_pred = a["N_after_S"] - a["N_before"]
        r_n_geo = a["geo_N_after_S"] - a["geo_N_before"]
        transfer = a["S_after_S"] - a["S_before"]
        ret = a["N_after_R"] - a["N_after_S"]
        derived[(m, b)] = {"R_N_pred": r_n_pred, "R_N_geo": r_n_geo,
                           "transfer_S_pred": transfer, "return_N_pred": ret}
        for key, val in (("R_N_pred", r_n_pred), ("R_N_geo", r_n_geo),
                         ("transfer_S_pred", transfer), ("return_N_pred", ret)):
            if key in d and abs(float(d[key]) - val) > 1e-12:
                mismatches.append((m, b, key, float(d[key]), val))
    if mismatches:
        print(f"  !! {len(mismatches)} DISCREPANCIES between stored and recomputed:")
        for mm in mismatches[:10]:
            print(f"     {mm[0]} b{mm[1]} {mm[2]}: stored={mm[3]} recomputed={mm[4]}")
    else:
        print(f"  all {len(recs)} cells: stored == recomputed to 1e-12  OK")

    # ---- recompute contract from raw geometry ------------------------------
    print("\n--- contract recomputed from raw per-step geometry ---")
    ctr = {}
    for (m, b), d in recs.items():
        for blk in ("N", "S", "N_return"):
            eps = [evaluate_episode(e["geometry"]) for e in d.get("ep_%s" % blk, [])
                   if e.get("geometry")]
            if eps:
                ctr[(m, b, blk)] = contract_summary(eps)
    fr = [v["failure_rate"] for v in ctr.values()]
    print(f"  cells with contract data: {len(ctr)}")
    print(f"  failure rate: mean={np.mean(fr):.6f} max={np.max(fr):.6f} "
          f"non-zero cells={sum(1 for x in fr if x > 0)}")
    print(f"  => the guard rail {'TRIGGERED somewhere (investigate)' if max(fr) > 0 else 'never triggered'}")

    # ---- construction checks ----------------------------------------------
    print("\n--- construction checks (must hold EXACTLY) ---")
    ok = True
    for meth in ("F", "E"):
        vals = [derived[(meth, b)]["R_N_pred"] for b in bundles if (meth, b) in derived]
        mx = max(abs(v) for v in vals)
        print(f"  {meth}: max |R_N(pred)| = {mx:.3e}  "
              f"{'OK' if mx == 0.0 else 'NONZERO - reset is leaking'}")
        ok = ok and mx == 0.0
    ep_ok = True
    for meth in ("F", "E", "P"):
        ac = {b: recs[(meth, b)]["adapt_calls"] for b in bundles if (meth, b) in recs}
        uniq = set(ac.values())
        print(f"  {meth}: adapt_calls set = {sorted(uniq)}")
        if meth == "F" and uniq != {0}:
            ep_ok = False
        if meth in ("E", "P") and (0 in uniq or not uniq):
            ep_ok = False
    print(f"  F takes 0 adaptation steps, E and P take >0: {ep_ok}")

    # ---- primary effects, bundle-paired ------------------------------------
    print("\n--- section 13 primary effects (bundle-paired, 23 bundles) ---")
    report = {"tag": args.tag, "n_bundles": len(bundles), "bundles": bundles,
              "recomputation_clean": not mismatches,
              "construction_ok": bool(ok and ep_ok),
              "contract_max_failure_rate": float(np.max(fr)),
              "effects": {}}
    for metric in ("R_N_pred", "transfer_S_pred", "return_N_pred", "R_N_geo"):
        report["effects"][metric] = {}
        print(f"\n  metric: {metric}")
        for a_, b_, label in (("E", "F", "E-F"), ("P", "E", "P-E")):
            va = np.array([derived[(a_, b)][metric] for b in bundles])
            vb = np.array([derived[(b_, b)][metric] for b in bundles])
            d = va - vb
            n = len(d)
            sd = float(d.std(ddof=1)) if n > 1 else float("nan")
            ci = tcrit(n) * sd / math.sqrt(n) if n > 1 else float("nan")
            bs = paired_bootstrap(d) if n > 1 else None
            entry = {"values": [float(x) for x in d], "mean": float(d.mean()),
                     "sd": sd, "ci95_t": float(ci), "bootstrap": bs,
                     "sign_flips": bool((d > 0).any() and (d < 0).any()),
                     "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum())}
            report["effects"][metric][label] = entry
            print(f"    {label:<5} mean={d.mean():+.6f}  sd={sd:.6f}  "
                  f"95%CI(t)=+/-{ci:.6f}")
            if bs:
                print(f"          bootstrap 95%CI = [{bs['lo']:+.6f}, {bs['hi']:+.6f}]"
                      f"  (seed {bs['rng_seed']})")
            print(f"          +{entry['n_positive']} / -{entry['n_negative']}"
                  f"{'   SIGN FLIPS' if entry['sign_flips'] else ''}")

    # ---- resource accounting (section 14) ----------------------------------
    print("\n--- resource accounting (section 14) ---")
    walls = [recs[k]["wall_s"] for k in recs]
    eps_total = sum(
        len(recs[k].get("ep_%s" % blk, []))
        for k in recs for blk in ("N", "S", "N_return"))
    adapt_total = sum(recs[k]["adapt_calls"] for k in recs)
    report["resources"] = {
        "cells": len(recs),
        "deployment_episodes_total": int(eps_total),
        "adaptation_gradient_steps_total": int(adapt_total),
        "per_cell_wall_s": {"min": float(np.min(walls)), "mean": float(np.mean(walls)),
                            "max": float(np.max(walls))},
        "sum_cell_wall_s": float(np.sum(walls)),
        "adaptable_params": 52240,
        "adaptable_fraction_of_predictor": 52240 / 224576,
        "latency_label": "synchronous simulated plan-act-adapt (section 14) - "
                         "NOT a real-time vehicle claim",
    }
    print(f"  cells                        : {len(recs)}")
    print(f"  deployment episodes          : {eps_total}")
    print(f"  adaptation gradient steps    : {adapt_total}")
    print(f"  per-cell wall (min/mean/max) : {np.min(walls):.0f} / "
          f"{np.mean(walls):.0f} / {np.max(walls):.0f} s")
    print(f"  sum of cell wall time        : {np.sum(walls)/3600:.2f} h")
    print(f"  adaptable params             : 52,240 of 224,576 predictor "
          f"({100*52240/224576:.2f}%)")
    print(f"  latency label                : synchronous simulated plan-act-adapt")

    with open(os.path.join(args.out, "independent_recomputation.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nsaved: {args.out}/independent_recomputation.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
