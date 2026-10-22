#!/usr/bin/env python3
"""
E5 : variance decomposition on the CORRECTED harness (pilot v2).

Section 13 fixes the independent statistical unit as the SEED BUNDLE, not the
episode. So the primary effects are paired bundle effects, and the bundle-level
standard deviation of those differences is what governs power.

This replaces the v1 analysis entirely. The v1 numbers were void because:
  * the seed-collapse defect made every episode share one initial-state grid, so
    "12 episodes per block" was pseudo-replication of a single condition and the
    variance came out OPTIMISTIC;
  * the planner was not in the loop, so F/E/P were bit-identical by construction and
    the effects were exactly zero for a reason that had nothing to do with adaptation.

Reports, per section 13: paired bundle effects, the FULL bundle table (never only a
summary), and the number of bundles needed for a target interval width. No p-value is
reported as a headline - with this many bundles a significance claim would be
meaningless, and section 12.2 forbids running until significance.
"""
import glob
import json
import math
import os
import sys

import numpy as np

PILOT = "/opt/e5/runs/pilot2"
OUT = os.path.join(PILOT, "variance_report_v2.json")
T_CRIT = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def tcrit(n):
    return T_CRIT.get(n - 1, 1.96)


def load():
    recs = {}
    for f in sorted(glob.glob(os.path.join(PILOT, "pilot2_*_bundle*.json"))):
        d = json.load(open(f))
        recs[(d["method"], d["bundle"])] = d
    return recs


def describe(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return {"values": [float(v) for v in x], "mean": float(x.mean()),
                "sd": None, "se": None, "ci95": None, "sign_flips": False}
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    return {"values": [float(v) for v in x], "n": n, "mean": float(x.mean()),
            "sd": sd, "se": se, "ci95": tcrit(n) * se,
            "sign_flips": bool((x > 0).any() and (x < 0).any()),
            "abs_mean_over_sd": abs(float(x.mean())) / sd if sd > 0 else None}


def required_n(sd, target_hw):
    """Bundles so the 95% half-width <= target_hw. Iterates because the t critical
    value depends on n."""
    for n in range(2, 5000):
        if tcrit(n) * sd / math.sqrt(n) <= target_hw:
            return n
    return None


def main():
    recs = load()
    if not recs:
        print("no pilot2 records found"); return 2
    bundles = sorted({b for (_, b) in recs})
    methods = sorted({m for (m, _) in recs})
    print("=" * 78)
    print("E5  VARIANCE DECOMPOSITION v2  (corrected harness)")
    print("=" * 78)
    print(f"records: {len(recs)}   bundles: {bundles}   methods: {methods}")
    missing = [(m, b) for b in bundles for m in ("F", "E", "P")
               if (m, b) not in recs]
    if missing:
        print(f"INCOMPLETE: missing {missing}")

    # ---- construction checks: these MUST hold ------------------------------
    print("\n--- construction checks (must hold exactly) ---")
    ok = True
    for meth in ("F", "E"):
        vals = [recs[(meth, b)]["R_N_pred"] for b in bundles if (meth, b) in recs]
        mx = max(abs(v) for v in vals)
        print(f"  {meth}: max |R_N(pred)| = {mx:.3e}  "
              f"{'OK (exactly 0)' if mx == 0.0 else 'NONZERO - CHECK'}")
        ok = ok and mx == 0.0
    print(f"  E reproducing F exactly after a full N->S->N_return is the evidence")
    print(f"  that the episodic reset is implemented correctly.")

    # ---- degeneracy: are the methods distinguishable at all? ---------------
    print("\n--- do the methods differ at all? ---")
    for b in bundles:
        row = []
        for m in methods:
            if (m, b) in recs:
                row.append(f"{m}={recs[(m,b)]['R_N_pred']:+.6f}")
        print(f"  bundle {b}: " + "  ".join(row))

    # ---- primary effects ---------------------------------------------------
    print("\n--- section 13 primary effects, paired at the bundle level ---")
    report = {"bundles": bundles, "effects": {}, "construction_ok": ok}
    specs = {
        "R_N_pred": lambda d: d["R_N_pred"],
        "transfer_S_pred": lambda d: d["transfer_S_pred"],
        "return_N_pred": lambda d: d["return_N_pred"],
    }
    for mname, fn in specs.items():
        report["effects"][mname] = {}
        print(f"\n  metric: {mname}")
        for a, bb, label in (("E", "F", "E-F"), ("P", "E", "P-E"), ("P", "F", "P-F")):
            va = [fn(recs[(a, b)]) for b in bundles if (a, b) in recs]
            vb = [fn(recs[(bb, b)]) for b in bundles if (bb, b) in recs]
            if len(va) != len(vb) or not va:
                continue
            d = describe(np.array(va) - np.array(vb))
            report["effects"][mname][label] = d
            flip = "   <-- SIGN FLIPS ACROSS BUNDLES" if d["sign_flips"] else ""
            if d["sd"] is None:
                print(f"    {label:<6} {d['values']}  (single bundle){flip}")
                continue
            print(f"    {label:<6} values={[round(v,6) for v in d['values']]}")
            print(f"           mean={d['mean']:+.6f}  sd={d['sd']:.6f}  "
                  f"se={d['se']:.6f}  95%CI +/-{d['ci95']:.6f}{flip}")
            if d["abs_mean_over_sd"] is not None:
                print(f"           |mean|/sd = {d['abs_mean_over_sd']:.3f}")

    # ---- sample size -------------------------------------------------------
    print("\n--- bundles needed for a target 95% half-width ---")
    report["required_bundles"] = {}
    for mname in ("R_N_pred", "transfer_S_pred", "return_N_pred"):
        for label in ("P-E", "E-F"):
            d = report["effects"][mname].get(label)
            if not d or not d.get("sd"):
                continue
            sd = d["sd"]
            mean_abs = abs(d["mean"])
            report["required_bundles"][f"{mname}:{label}"] = {}
            print(f"\n  {mname} {label}: bundle-level sd = {sd:.6f}  "
                  f"|mean| = {mean_abs:.6f}")
            for frac, nm in ((1.0, "within 100% of |mean|"),
                             (0.5, "within 50% of |mean|"),
                             (0.25, "within 25% of |mean|")):
                tgt = mean_abs * frac
                if tgt <= 0:
                    print(f"    {nm}: mean is 0 -> undefined")
                    continue
                n = required_n(sd, tgt)
                report["required_bundles"][f"{mname}:{label}"][nm] = n
                print(f"    {nm} (half-width <= {tgt:.6f}): n = {n}")

    # ---- the safety contract on the corrected scenario ---------------------
    print("\n--- safety contract (corrected lane scope, platoon) ---")
    report["contract"] = {}
    for b in bundles:
        for m in methods:
            k = (m, b)
            if k not in recs:
                continue
            for blk in ("N", "S", "N_return"):
                c = recs[k].get("contract_%s" % blk)
                if c:
                    report["contract"].setdefault(f"{m}:{blk}", []).append(
                        c["failure_rate"])
    for k, v in sorted(report["contract"].items()):
        print(f"  {k:<14} failure_rate mean={np.mean(v):.3f}  "
              f"per-bundle={[round(x,3) for x in v]}")
    allfr = [x for v in report["contract"].values() for x in v]
    print(f"\n  overall: {sum(1 for x in allfr if x > 0)}/{len(allfr)} "
          f"method-block-bundle cells have any contract violation")
    report["contract_any_violation"] = bool(any(x > 0 for x in allfr))

    with open(OUT, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nsaved: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
