#!/usr/bin/env python3
"""
E5 CHECK 1 (formal scope) : the immediate benefit of episodic adaptation during S.

Reports, across all 23 formal bundles and the F/E arms, the three quantities the user's
pre-GO_FORMAL condition 1 requires:

  PREDICTION : online one-step latent MSE, method vs FROZEN reference, paired on the
               SAME observed transition within each rollout
  UPDATE     : gradient steps actually taken
  CONTROL    : executed acceleration and its consequences

WHY THE WITHIN-ROLLOUT PAIRING IS THE RIGHT COMPARISON
The frozen reference is evaluated on the transitions the METHOD's own policy produced.
So `online_pred_err_method - online_pred_err_ref` is a paired difference on identical
samples, and isolates the effect of adaptation from the distribution shift that a
different policy would introduce.

The CROSS-ARM difference (E's number vs F's number) is NOT a controlled comparison:
the two policies diverge on the first action and thereafter observe different states.
It is reported for completeness and labelled as uncontrolled. Any claim that
adaptation improved prediction must rest on the within-rollout delta, not on the
cross-arm gap.

The block-boundary E - F = 0 is deliberately NOT used here. E resets at every episode
boundary, so that number is a reset-integrity check and cannot show what adaptation
bought.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

IN = "/opt/e5/runs/formal1_probe"
OUT = "/opt/e5/runs/formal1_probe/analysis"

# same frozen bootstrap seed as the main analysis; recorded in FREEZE-MANIFEST.json
BOOT_SEED = 20261008
N_BOOT = 10000
T_CRIT = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
          8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
          14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
          20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069}


def tcrit(n):
    return T_CRIT.get(n - 1, 1.96)


def boot(diffs):
    d = np.asarray(diffs, float)
    n = len(d)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    m = d[idx].mean(axis=1)
    return {"lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "n_boot": N_BOOT, "rng_seed": BOOT_SEED}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="probe")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    recs = {}
    for f in sorted(glob.glob(os.path.join(IN, "%s_*_bundle*.json" % args.tag))):
        d = json.load(open(f))
        recs[(d["method"], d["bundle"])] = d
    if not recs:
        print("no probe records yet"); return 2
    bundles = sorted({b for (_, b) in recs})
    print("=" * 78)
    print("E5  CHECK 1 (formal) : episodic adaptation benefit during S")
    print("=" * 78)
    print(f"probe cells: {len(recs)}   bundles: {len(bundles)}")

    expected = len(bundles) * 2
    if len(recs) != expected:
        print(f"  NOTE: {len(recs)} of {expected} expected F/E probe cells present.")
        print(f"  Analysis proceeds over the bundles that are complete in BOTH arms;")
        print(f"  the count is reported so a partial overlay cannot pass as complete.")
    both = [b for b in bundles
            if ("F", b) in recs and ("E", b) in recs]
    print(f"  bundles with BOTH arms: {len(both)}")

    # ---- per-bundle PREDICTION --------------------------------------------
    print("\n--- PREDICTION: online one-step latent MSE ---")
    print("    (within-rollout paired vs frozen reference; negative delta = improved)")
    rows = []
    for b in both:
        Fm = recs[("F", b)]
        Em = recs[("E", b)]
        f_err = Fm["ep_S"][0].get("online_pred_err_method")
        e_err = Em["ep_S"][0].get("online_pred_err_method")
        e_del = Em["ep_S"][0].get("online_pred_err_delta")
        f_del = Fm["ep_S"][0].get("online_pred_err_delta")
        if None in (e_err, e_del, f_del):
            continue
        rows.append({"bundle": b,
                     "F_online_err": f_err, "F_delta_vs_ref": f_del,
                     "E_online_err": e_err, "E_delta_vs_ref": e_del})
    if not rows:
        print("  no usable probe rows"); return 2
    Fd = np.array([r["F_delta_vs_ref"] for r in rows])
    Ed = np.array([r["E_delta_vs_ref"] for r in rows])
    print(f"\n  F delta vs frozen ref: mean={Fd.mean():+.8f}  max|.|={np.abs(Fd).max():.3e}")
    print(f"    (F never adapts, so this MUST be 0 - it is the probe's own sanity check)")
    print(f"\n  E delta vs frozen ref: mean={Ed.mean():+.8f}  "
          f"sd={Ed.std(ddof=1):.8f}")
    n = len(Ed)
    ci = tcrit(n) * Ed.std(ddof=1) / math.sqrt(n)
    bs = boot(Ed)
    print(f"    95%CI(t) = +/-{ci:.8f}   bootstrap 95%CI = [{bs['lo']:+.8f}, {bs['hi']:+.8f}]")
    print(f"    negative in {int((Ed < 0).sum())}/{n} bundles")
    print(f"    E improved prediction in {100*float((Ed < 0).mean()):.1f}% of bundles")

    print("\n  per-bundle:")
    for r in rows:
        print(f"    b{r['bundle']:02d}  F_ref_delta={r['F_delta_vs_ref']:+.3e}  "
              f"E_method={r['E_online_err']:.6f}  E_delta={r['E_delta_vs_ref']:+.6f}")

    # ---- cross-arm, explicitly labelled uncontrolled -----------------------
    Fm_err = np.array([r["F_online_err"] for r in rows])
    Em_err = np.array([r["E_online_err"] for r in rows])
    print(f"\n  UNCROSSED-ARM (NOT a controlled comparison - policies diverge):")
    print(f"    F mean online err = {Fm_err.mean():.6f}")
    print(f"    E mean online err = {Em_err.mean():.6f}")
    print(f"    E's adapted predictor must be compared to its OWN frozen reference,")
    print(f"    which is the delta reported above.")

    # ---- UPDATE ------------------------------------------------------------
    print("\n--- UPDATE ---")
    print(f"  F adapt_calls set: {sorted({recs[('F',b)]['adapt_calls'] for b in both})}")
    print(f"  E adapt_calls set: {sorted({recs[('E',b)]['adapt_calls'] for b in both})}")
    steps = sum(recs[("E", b)]["adapt_calls"] for b in both)
    print(f"  total E gradient steps over {len(both)} bundles: {steps}")

    # ---- CONTROL -----------------------------------------------------------
    print("\n--- CONTROL: executed action, identical episode seeds ---")
    div = []
    for b in both:
        aF = [np.asarray(e["final_act"], float) for e in recs[("F", b)]["ep_S"]]
        aE = [np.asarray(e["final_act"], float) for e in recs[("E", b)]["ep_S"]]
        for x, y in zip(aF, aE):
            L = min(len(x), len(y))
            if L:
                div.append(float(np.abs(x[:L] - y[:L]).mean()))
    div = np.array(div)
    print(f"  per-episode mean |a_E - a_F|: mean={div.mean():.4f} m/s^2  "
          f"median={np.median(div):.4f}  min={div.min():.4f}  max={div.max():.4f}")
    print(f"  episodes with identical actions: {int((div < 1e-12).sum())}/{len(div)}")
    print(f"  => control {'DIFFERS' if div.mean() > 1e-9 else 'is IDENTICAL'} between E and F")

    det = {b: recs[("E", b)]["adapt_calls"] for b in both}
    rec = {"tag": args.tag, "bundles_with_both_arms": both,
           "F_delta_vs_ref_mean": float(Fd.mean()),
           "F_delta_vs_ref_max_abs": float(np.abs(Fd).max()),
           "E_delta_vs_ref_mean": float(Ed.mean()),
           "E_delta_vs_ref_sd": float(Ed.std(ddof=1)),
           "E_delta_ci95_t": float(ci), "E_delta_bootstrap": bs,
           "E_negative_bundles": int((Ed < 0).sum()), "n_bundles": n,
           "cross_arm_F_mean": float(Fm_err.mean()),
           "cross_arm_E_mean": float(Em_err.mean()),
           "cross_arm_controlled": False,
           "control_mean_abs_action_diff": float(div.mean()),
           "control_episodes_identical": int((div < 1e-12).sum()),
           "control_n_episodes": int(len(div)),
           "per_bundle": rows,
           "prediction_measured": True}
    with open(os.path.join(OUT, "check1_formal.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/check1_formal.json")

    ok = (abs(Fd.max()) < 1e-12 and abs(Fd.min()) < 1e-12) and div.mean() > 1e-9
    print(f"\n  CHECK 1 (formal) {'PASS' if ok else 'NEEDS REVIEW'}:")
    print(f"    prediction measured during S : True")
    print(f"    F matches its frozen ref     : {abs(Fd).max() < 1e-12}")
    print(f"    control differs (E vs F)     : {div.mean() > 1e-9}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
