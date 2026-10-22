#!/usr/bin/env python3
"""
Offline recomputation of the E5 v1 primary results, from the package's own data.

WHAT THIS DOES
Recomputes, on a plain Windows machine with only numpy + pandas:
  1. the paired bundle-level effects for all four quantities;
  2. the bootstrap confidence intervals, using the RECORDED configuration
     (n_boot = 10000, rng_seed = 20261008);
  3. the main results table;
  4. SHA256 verification of the four key artefacts against the recorded values.

IT DOES NOT RETRAIN ANYTHING. It does not run SUMO, does not need a GPU, and does not
re-derive the per-episode metrics - those were produced by the original pipeline and are
carried here as recorded data. Re-running the SIMULATION is a different task and is NOT
possible from this package (see Recompute_Instructions.md).

Run:  python recompute_main_results.py
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(PKG, "02_E5_v1_Formal_Results")
RECOMP = os.path.join(DATA, "Independent_Recomputation", "independent_recomputation.json")
CHECK1 = os.path.join(DATA, "Statistical_Analysis", "check1_formal.json")
GUARD = os.path.join(DATA, "Statistical_Analysis",
                     "contract_guardrail_investigation.json")
LATENCY = os.path.join(DATA, "Resource_Profiling", "latency_breakdown.json")

# Recorded SHA256 prefixes from the archive manifest. These four files must be byte-identical
# to the ones the formal analysis produced; the check FAILS loudly if they are not.
RECORDED_PREFIXES = {
    "independent_recomputation.json": "0f9fcbcb42338fc5",
    "check1_formal.json": "9f5e7a208d6c8216",
    "contract_guardrail_investigation.json": "2881e6757d63f37f",
    "latency_breakdown.json": "4b3d026ebf3ef2fb",
}
N_BOOT = 10000
RNG_SEED = 20261008


def sha256_prefix(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


def bootstrap_ci(values, n_boot=N_BOOT, seed=RNG_SEED):
    """Percentile bootstrap of the MEAN, reproducing the recorded implementation exactly.

    Two details matter and both were got wrong on the first attempt, which produced an
    interval that differed in the 4th decimal - visible as [−0.000425, +0.008417] instead of
    the recorded [−0.000433, +0.008394]:

      * the generator is `np.random.default_rng` (the PCG64 Generator API), NOT
        `np.random.RandomState`. The two produce different streams for the same seed;
      * the indices are drawn in ONE vectorised call, `rng.integers(0, n, size=(n_boot, n))`,
        not one draw per replicate. Drawing one at a time consumes the stream differently.

    Matching the original (drive/105-independent-recompute.py) makes the interval reproduce
    exactly rather than approximately, which is what the integrity claim requires.

    Resampling is over BUNDLES: section 13 makes the bundle the independent unit, and
    resampling episodes would understate the interval.
    """
    v = np.asarray(values, float)
    n = len(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = v[idx].mean(axis=1)
    return {"lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)),
            "mean_of_means": float(means.mean()),
            "n_boot": n_boot, "rng_seed": seed}


def main():
    print("=" * 78)
    print("E5 v1 offline recomputation (no SUMO, no GPU, no training)")
    print("=" * 78)

    # ---------- integrity ----------
    print("\n[1] artifact integrity vs the recorded hashes")
    ok_all = True
    for name, expect in RECORDED_PREFIXES.items():
        p = {"independent_recomputation.json": RECOMP,
             "check1_formal.json": CHECK1,
             "contract_guardrail_investigation.json": GUARD,
             "latency_breakdown.json": LATENCY}[name]
        got = sha256_prefix(p)
        ok = got == expect
        ok_all &= ok
        print(f"  [{'OK ' if ok else 'BAD'}] {name:<44} {got} "
              f"{'' if ok else '(expected ' + expect + ')'}")
    print(f"  integrity verdict: {'ALL FOUR MATCH' if ok_all else 'MISMATCH - STOP'}")

    # ---------- paired bundle effects ----------
    print("\n[2] paired bundle-level effects (23 bundles; bundle is the independent unit)")
    with open(RECOMP, encoding="utf-8") as f:
        R = json.load(f)
    print(f"  n_bundles recorded = {R['n_bundles']}")
    rows = []
    recomputed = {}
    for q, block in R["effects"].items():
        for arm, e in block.items():
            v = np.asarray(e["values"], float)
            rec_mean = float(v.mean())
            rec_sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            ci = bootstrap_ci(v)
            recomputed[f"{q}|{arm}"] = {"mean": rec_mean, "sd": rec_sd,
                                        "bootstrap": ci}
            agree_mean = abs(rec_mean - float(e["mean"])) < 1e-12
            agree_lo = abs(ci["lo"] - e["bootstrap"]["lo"]) < 1e-12
            agree_hi = abs(ci["hi"] - e["bootstrap"]["hi"]) < 1e-12
            spans = ci["lo"] <= 0.0 <= ci["hi"]
            rows.append({
                "quantity": q, "contrast": arm, "n_bundles": len(v),
                "mean": rec_mean, "sd": rec_sd,
                "boot_lo": ci["lo"], "boot_hi": ci["hi"],
                "n_positive": int((v > 0).sum()), "n_negative": int((v < 0).sum()),
                "spans_zero": spans,
                "mean_matches_recorded": agree_mean,
                "ci_matches_recorded": agree_lo and agree_hi,
            })
    for r in rows:
        flag = "spans 0" if r["spans_zero"] else "excludes 0"
        m = "=" if r["mean_matches_recorded"] else "!"
        c = "=" if r["ci_matches_recorded"] else "!"
        print(f"  {r['quantity']:<16} {r['contrast']:<5} mean={r['mean']:+.6f} "
              f"[{r['boot_lo']:+.6f}, {r['boot_hi']:+.6f}] {flag:<10} "
              f"+{r['n_positive']}/-{r['n_negative']}  mean{m} ci{c}")

    # ---------- the scientific reading ----------
    print("\n[3] reading of the PRIMARY endpoint (must not be overstated)")
    prim = [r for r in rows if r["quantity"] == "R_N_pred" and r["contrast"] == "P-E"][0]
    print(f"  R_N_pred P-E = {prim['mean']:+.6f}, bootstrap 95% "
          f"[{prim['boot_lo']:+.6f}, {prim['boot_hi']:+.6f}]")
    print(f"  interval spans zero: {prim['spans_zero']}")
    print(f"  per-bundle signs: +{prim['n_positive']} / -{prim['n_negative']}")
    if prim["spans_zero"]:
        print("  => DIRECTION UNDETERMINED. This may NOT be written as no effect,")
        print("     as equivalent, as a persistent improvement, or as persistent harm.")
    print(f"  F-vs-reference arm mean = "
          f"{[r['mean'] for r in rows if r['quantity'] == 'R_N_pred' and r['contrast'] == 'E-F'][0]:+.1f}"
          f"  (exactly zero: F never adapts, a procedural control)")

    # ---------- Condition 1 ----------
    print("\n[4] Condition 1 online paired probe")
    c1 = json.load(open(CHECK1, encoding="utf-8"))
    ed = c1["E_delta_vs_ref_mean"]
    lo, hi = c1["E_delta_bootstrap"]["lo"], c1["E_delta_bootstrap"]["hi"]
    print(f"  E delta vs frozen reference = {ed:+.6f}  bootstrap [{lo:+.6f}, {hi:+.6f}]")
    print(f"  negative in {c1['E_negative_bundles']}/{c1['n_bundles']} bundles")
    print(f"  F delta vs reference        = {c1['F_delta_vs_ref_mean']:+.6f}")
    print(f"  cross-arm means (UNCONTROLLED, flag controlled={c1['cross_arm_controlled']}):")
    print(f"    F={c1['cross_arm_F_mean']:.6f}  E={c1['cross_arm_E_mean']:.6f}")
    print(f"  control: mean|a_E - a_F| = {c1['control_mean_abs_action_diff']:.4f} m/s^2, "
          f"identical-action episodes {c1['control_episodes_identical']}/"
          f"{c1['control_n_episodes']}")
    print("  ALLOWED: a gain at the LATENT PREDICTION layer, on the old implementation.")
    print("  NOT ALLOWED: any driving-benefit or safety claim from this number.")

    # ---------- guard rail ----------
    print("\n[5] contract guard rail (a guard rail, NOT an endpoint)")
    g = json.load(open(GUARD, encoding="utf-8"))
    print(f"  thresholds: gap_min={g['thresholds']['gap_min_m']} m, "
          f"ttc_min={g['thresholds']['ttc_min_s']} s")
    print(f"  flagged cells {g['n_flagged']} / {g['n_cells']}")
    for c in g["flagged_cells"]:
        print(f"    method={c['method']} bundle={c['bundle']} block={c['block']} "
              f"failed {c['n_failed']}/{c['n_episodes']}")
    print("  NOT evidence of a safety effect in either direction.")

    # ---------- resources ----------
    print("\n[6] post-formal resource profiling (supplemental)")
    L = json.load(open(LATENCY, encoding="utf-8"))
    print(f"  device={L['device']}  cuda_synchronised={L['cuda_synchronised']}  "
          f"processes={L['n_parallel_processes']}")
    print(f"  latency label: {L['latency_label']}")
    print(f"  peak VRAM allocated {L['memory']['peak_vram_allocated_MB']:.1f} MB, "
          f"peak RSS {L['memory']['peak_rss_MB']:.1f} MB")
    for m, s in L["summary_by_method"].items():
        cp = s["cycle_per_step"]
        print(f"    {m}: cycle/step mean {cp.get('mean', float('nan')):.6f} s, "
              f"ratio to the 0.5 s control period {s['cycle_vs_dt_ratio']:.4f}")

    # ---------- write the table ----------
    outdir = os.path.join(PKG, "07_Reproducibility")
    os.makedirs(outdir, exist_ok=True)
    csv = os.path.join(outdir, "recomputed_main_results.csv")
    cols = ["quantity", "contrast", "n_bundles", "mean", "sd", "boot_lo", "boot_hi",
            "n_positive", "n_negative", "spans_zero", "mean_matches_recorded",
            "ci_matches_recorded"]
    with open(csv, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    print(f"\n[7] wrote {csv}")

    ok = ok_all and all(r["mean_matches_recorded"] and r["ci_matches_recorded"]
                        for r in rows)
    print(f"\nRECOMPUTATION VERDICT: "
          f"{'PASS - every recomputed value matches the recorded one' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
