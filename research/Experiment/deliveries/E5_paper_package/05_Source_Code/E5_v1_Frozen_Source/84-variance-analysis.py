#!/usr/bin/env python3
"""
E5 : variance decomposition and scale recommendation for the section 12.2 freeze.

WHAT THIS ANSWERS
-----------------
Design section 12.2 proposes "5 independent driving M0 / run seed bundles" and
section 13 warns that "with five bundles the interval precision is limited".
This script replaces that warning with a number: given the measured variance,
what do 5 bundles actually buy, and what would be needed instead?

METHOD
------
Section 13 fixes the independent statistical unit as the SEED BUNDLE, not the
episode. So the primary effects are paired bundle effects:

    d_E_minus_F[b] = effect_E[b] - effect_F[b]
    d_P_minus_E[b] = effect_P[b] - effect_E[b]

with the three section-13 primary effects:
    1. (E - F) on S
    2. (P - E) on S
    3. (P - E) on the post-S N retention audit

The bundle-level standard deviation of these paired differences is what governs
power. With n bundles the standard error is sd/sqrt(n), and the 95% interval
half-width is roughly 1.96*sd/sqrt(n) (the design uses a 10,000-sample paired
bootstrap, which will agree closely at this n).

Two things this script deliberately does NOT do:
  * It does not report a p-value or a significance claim. With 3 bundles any
    such number would be meaningless, and section 13 forbids running until
    significance.
  * It does not hide the sign flips. If a paired difference changes sign across
    bundles, that is reported as the headline finding, because it means the
    direction of the effect is not established.

It also compares the two candidate primary metrics (audit prediction MSE vs
audit geometric readout MSE) on the same data, since the metric with the better
signal-to-noise should be the one frozen as primary.
"""
import glob
import json
import math
import os
import sys

import numpy as np

PILOT = "/opt/e5/runs/pilot"
OUT = "/opt/e5/runs/pilot/variance_report.json"


def load(tag="pilot"):
    recs = {}
    for f in sorted(glob.glob(os.path.join(PILOT, "%s_*_bundle*.json" % tag))):
        d = json.load(open(f))
        recs[(d["method"], d["bundle"])] = d
    return recs


def paired_effects(recs, bundles, methods):
    """Return dict metric -> dict comparison -> array over bundles."""
    out = {}
    # ---- candidate metrics on the audit panels -----------------------------
    # N-panel prediction MSE, and the same for the S panel
    spec = {
        "auditN_pred": lambda d: d["audit"]["N_after_S"]["pred"],
        "auditS_pred": lambda d: d["audit"]["S_after_S"]["pred"],
        "auditN_geo": lambda d: d["audit"]["N_after_S"]["geo"],
        "auditS_geo": lambda d: d["audit"]["S_after_S"]["geo"],
        "R_N_pred": lambda d: d["R_N_pred"],
        "R_N_geo": lambda d: d["R_N_geo"],
    }
    for mname, fn in spec.items():
        out[mname] = {}
        vals = {meth: np.array([fn(recs[(meth, b)]) for b in bundles])
                for meth in methods}
        for a, bb, label in (("E", "F", "E-F"), ("P", "E", "P-E"), ("P", "F", "P-F")):
            if a in vals and bb in vals:
                out[mname][label] = vals[a] - vals[bb]
    return out


def describe(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    # 95% interval half-width by the t distribution for small n
    t_crit = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
              6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}.get(n - 1, 1.96)
    hw = t_crit * se if n > 1 else float("nan")
    return {
        "n_bundles": n,
        "values": [float(v) for v in x],
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_halfwidth": hw,
        "sign_flips": bool(np.any(x > 0) and np.any(x < 0)),
        "abs_mean_over_sd": abs(mean) / sd if sd and sd > 0 else float("nan"),
        "n_for_ci_within_half_mean": (
            float((t_crit * sd / (abs(mean) / 2.0)) ** 2)
            if sd and sd > 0 and mean != 0 else float("nan")),
    }


def required_n(sd, target_hw, t_crit=2.776):
    """Bundles needed so the 95% half-width <= target_hw. Iterated because the
    t critical value depends on n."""
    n = 2
    while n < 5000:
        tc = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
              7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}.get(n - 1, 1.96)
        if tc * sd / math.sqrt(n) <= target_hw:
            return n
        n += 1
    return None


def episode_level(recs, bundles, methods, block):
    """Episode-level spread, to show why pairing matters and what the per-bundle
    noise floor is."""
    rows = {}
    for meth in methods:
        v = []
        for b in bundles:
            eps = recs[(meth, b)].get("ep_%s" % block, [])
            v.extend([e["distance"] for e in eps])
        v = np.asarray(v, dtype=float)
        rows[meth] = {"n_episodes": int(len(v)), "mean": float(v.mean()),
                      "sd": float(v.std(ddof=1))}
        # per-bundle means and their spread
        bm = np.array([np.mean([e["distance"] for e in recs[(meth, b)]["ep_%s" % block]])
                       for b in bundles])
        rows[meth]["bundle_means"] = [float(x) for x in bm]
        rows[meth]["sd_of_bundle_means"] = float(bm.std(ddof=1)) if len(bm) > 1 else float("nan")
    return rows


def main():
    methods = ("F", "E", "P")
    recs = load()
    if not recs:
        print("no pilot records found"); return 2
    bundles = sorted({b for (_, b) in recs})
    print("=" * 78)
    print("E5  VARIANCE DECOMPOSITION  (section 12.2 scale freeze)")
    print("=" * 78)
    print(f"pilot records: {len(recs)}   bundles: {bundles}   methods: {methods}")

    # ---- sanity: F and E must be exactly zero by construction --------------
    print("\n--- construction checks ---")
    for meth in ("F", "E"):
        vals = [recs[(meth, b)]["R_N_pred"] for b in bundles]
        mx = max(abs(v) for v in vals)
        print(f"  {meth}: max |R_N(pred)| over bundles = {mx:.3e}  "
              f"{'OK (exactly 0)' if mx == 0.0 else 'NONZERO - CHECK'}")

    pe = paired_effects(recs, bundles, methods)

    # ---- primary effects ---------------------------------------------------
    print("\n--- section 13 primary effects, paired at the bundle level ---")
    report = {"bundles": bundles, "effects": {}}
    for metric in ("R_N_pred", "R_N_geo"):
        print(f"\n  metric: {metric}")
        report["effects"][metric] = {}
        for label in ("E-F", "P-E", "P-F"):
            if label not in pe[metric]:
                continue
            d = describe(pe[metric][label])
            report["effects"][metric][label] = d
            flip = "  <-- SIGN FLIPS ACROSS BUNDLES" if d["sign_flips"] else ""
            print(f"    {label:<6} values={[round(v,6) for v in d['values']]}")
            print(f"           mean={d['mean']:+.6f}  sd={d['sd']:.6f}  "
                  f"se={d['se']:.6f}  95%CI +/-{d['ci95_halfwidth']:.6f}{flip}")
            if d["sd"] and d["sd"] > 0:
                print(f"           |mean|/sd = {d['abs_mean_over_sd']:.3f}   "
                      f"bundles for CI within half the mean: "
                      f"{d['n_for_ci_within_half_mean']:.0f}")

    # ---- how many bundles for a given precision ----------------------------
    print("\n--- bundles needed for a target 95% half-width (bundle-level sd) ---")
    report["required_bundles"] = {}
    for metric in ("R_N_pred", "R_N_geo"):
        sd = report["effects"][metric].get("P-E", {}).get("sd")
        if not sd:
            continue
        # express targets as fractions of the observed mean magnitude
        mean_abs = abs(report["effects"][metric]["P-E"]["mean"])
        print(f"\n  metric {metric}: bundle-level sd(P-E) = {sd:.6f}")
        report["required_bundles"][metric] = {}
        for frac, name in ((1.0, "within 100% of |mean|"),
                           (0.5, "within 50% of |mean|"),
                           (0.25, "within 25% of |mean|")):
            tgt = mean_abs * frac
            if tgt <= 0:
                print(f"    {name}: mean is 0, undefined")
                continue
            n = required_n(sd, tgt)
            report["required_bundles"][metric][name] = n
            print(f"    {name} (half-width <= {tgt:.6f}): n = {n}")

    # ---- episode-level noise, to justify pairing ---------------------------
    print("\n--- episode-level spread (why effects must be paired) ---")
    report["episode_level"] = {}
    for block in ("N", "S"):
        el = episode_level(recs, bundles, methods, block)
        report["episode_level"][block] = el
        print(f"  block {block}:")
        for meth in methods:
            print(f"    {meth}: {el[meth]['n_episodes']} episodes, "
                  f"distance sd={el[meth]['sd']:.2f}  "
                  f"sd of bundle means={el[meth]['sd_of_bundle_means']:.2f}")

    # ---- aggregate success-rate check (is anything even happening?) --------
    print("\n--- is there anything to measure? (success / collision rates) ---")
    report["outcomes"] = {}
    for meth in methods:
        comp = []
        coll = []
        for b in bundles:
            for block in ("N", "S", "N_return"):
                eps = recs[(meth, b)].get("ep_%s" % block, [])
                comp.extend([e["completed"] for e in eps])
                coll.extend([e["collisions"] for e in eps])
        comp = np.asarray(comp, float)
        coll = np.asarray(coll, float)
        report["outcomes"][meth] = {
            "completion_rate": float(comp.mean()),
            "collision_rate": float((coll > 0).mean()),
            "n": int(len(comp)),
        }
        print(f"  {meth}: completion {comp.mean():.3f}  "
              f"collision rate {(coll > 0).mean():.3f}  (n={len(comp)})")
    allsame = len({round(v["completion_rate"], 6) for v in report["outcomes"].values()}) == 1 \
        and len({round(v["collision_rate"], 6) for v in report["outcomes"].values()}) == 1
    if allsame:
        print("\n  WARNING: completion and collision rates are IDENTICAL across methods.")
        print("           The deployment task is too easy to separate the methods: the")
        print("           ego never collides and always finishes. Any primary metric")
        print("           must therefore come from the audit panels or the decision")
        print("           chain, not from task success.")
    report["outcomes_degenerate"] = bool(allsame)

    with open(OUT, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nsaved: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
