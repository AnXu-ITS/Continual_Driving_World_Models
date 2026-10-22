#!/usr/bin/env python3
"""
E5 : is the "stopped ego" / discontinuous-gap signature widespread, or confined to the
two flagged cells?

The independent trajectory check found that in BOTH flagged episodes the recorded
geometry makes a kinematically impossible jump: the gap falls 52-57 m in a single
0.5 s control step while the recorded relative speed is 0.000, and the ego is reported
at 0.00 m/s for 41-44 of 60 steps.

Two readings are possible and they have very different consequences:

  (A) ISOLATED. Only these two episodes are affected, so the guard-rail events are
      local artefacts and the rest of the formal matrix is unaffected.
  (B) SYSTEMIC. The stopped-ego / gap-discontinuity signature appears across the
      matrix, which would mean the recorded geometry is unreliable in general and
      would qualify the geometry-based results (the guard rail AND the R_N_geo
      secondary metric), though not the latent-space primary metric.

This settles it from the EXISTING formal records. It runs no simulator and no training,
so all original records and the formal denominator are preserved.

The detector is deliberately crude and data-only, using fields that are already stored:
  * ego_speed == 0 for a large fraction of steps  -> "stalled ego"
  * a one-step gap DROP larger than any plausible closing rate -> "discontinuity"
Both are computed per block-cell, so the rate over the whole matrix is explicit.
"""
import glob
import json
import os
import sys

import numpy as np

IN = "/opt/e5/runs/formal1"
OUT = "/opt/e5/runs/formal1/analysis/guardrail_trajectory_check"

DT = 0.5
MAX_PLAUSIBLE_CLOSING = 35.0      # m/s; well above the 30 m/s speed limit
# A gap drop in one step implies a closing speed of -dgap/DT. Anything above the
# plausible bound is not a car-following manoeuvre.
STALL_FRAC = 0.5                  # "stalled" if the ego is at ~0 for over half the steps


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(IN, "formal1_*_bundle*.json")))
    print("=" * 78)
    print("E5  SYSTEMIC-vs-ISOLATED CHECK of the stopped-ego / gap-discontinuity signature")
    print("=" * 78)
    print(f"formal cells scanned: {len(files)}")
    print(f"discontinuity bound : implied closing speed > {MAX_PLAUSIBLE_CLOSING} m/s")
    print(f"stall criterion     : ego speed < 0.5 m/s for > {100*STALL_FRAC:.0f}% of steps\n")

    rows = []
    for f in files:
        d = json.load(open(f))
        for blk in ("N", "S", "N_return"):
            for e in d.get("ep_%s" % blk, []):
                g = e.get("geometry")
                if not g:
                    continue
                a = np.asarray(g, float)
                gaps, rel, v = a[:, 0], a[:, 1], a[:, 2]
                dg = np.diff(gaps)
                implied = -dg / DT            # positive = closing speed
                disc = int((implied > MAX_PLAUSIBLE_CLOSING).sum())
                stall = float((v < 0.5).mean())
                rows.append({
                    "method": d["method"], "bundle": d["bundle"], "block": blk,
                    "episode": e["episode"], "seed": e["episode_seed"],
                    "n_steps": len(gaps), "stall_frac": stall,
                    "n_discontinuities": disc,
                    "max_implied_closing": float(implied.max()) if len(implied) else 0.0,
                    "min_gap": float(gaps.min()),
                    "min_speed": float(v.min()),
                })

    n = len(rows)
    stalled = [r for r in rows if r["stall_frac"] > STALL_FRAC]
    disc_eps = [r for r in rows if r["n_discontinuities"] > 0]
    print(f"block-cell episodes scanned: {n}")
    print(f"  stalled episodes (ego at ~0 for >50% of steps): {len(stalled)} "
          f"({100*len(stalled)/n:.1f}%)")
    print(f"  episodes with >=1 gap discontinuity          : {len(disc_eps)} "
          f"({100*len(disc_eps)/n:.1f}%)")

    print("\n--- by method: stalled episodes ---")
    for m in ("F", "E", "P"):
        sub = [r for r in rows if r["method"] == m]
        st = [r for r in sub if r["stall_frac"] > STALL_FRAC]
        di = [r for r in sub if r["n_discontinuities"] > 0]
        print(f"  {m}: stalled {len(st)}/{len(sub)} ({100*len(st)/len(sub):.1f}%)   "
              f"discontinuous {len(di)}/{len(sub)} ({100*len(di)/len(sub):.1f}%)")

    print("\n--- by block: stalled episodes ---")
    for blk in ("N", "S", "N_return"):
        sub = [r for r in rows if r["block"] == blk]
        st = [r for r in sub if r["stall_frac"] > STALL_FRAC]
        di = [r for r in sub if r["n_discontinuities"] > 0]
        print(f"  {blk:<9}: stalled {len(st)}/{len(sub)} ({100*len(st)/len(sub):.1f}%)   "
              f"discontinuous {len(di)}/{len(sub)} ({100*len(di)/len(sub):.1f}%)")

    print("\n--- the two flagged episodes, in context ---")
    for r in rows:
        if (r["method"] == "P" and r["bundle"] == 9 and r["block"] == "N"
                and r["episode"] == 9) or \
           (r["method"] == "P" and r["bundle"] == 20 and r["block"] == "S"
                and r["episode"] == 11):
            print(f"  P b{r['bundle']} {r['block']} ep{r['episode']}: "
                  f"stall_frac={r['stall_frac']:.2f} "
                  f"n_disc={r['n_discontinuities']} "
                  f"max_implied_closing={r['max_implied_closing']:.1f} m/s "
                  f"min_gap={r['min_gap']:.2f}")

    print("\n--- worst implied closing speeds across the whole matrix ---")
    worst = sorted(rows, key=lambda r: -r["max_implied_closing"])[:8]
    for r in worst:
        print(f"  {r['method']} b{r['bundle']:02d} {r['block']:<9} ep{r['episode']:2d}: "
              f"{r['max_implied_closing']:7.1f} m/s  stall={r['stall_frac']:.2f}  "
              f"min_gap={r['min_gap']:.2f}")

    # ---- verdict -----------------------------------------------------------
    frac_stalled = len(stalled) / n
    frac_disc = len(disc_eps) / n
    systemic = frac_stalled > 0.10 or frac_disc > 0.10
    verdict = ("SYSTEMIC - the geometry channel is unreliable beyond the two flagged "
               "episodes; geometry-based results must be qualified"
               if systemic else
               "ISOLATED - confined to a small number of episodes; the flagged events "
               "are local artefacts")
    print("\n" + "=" * 78)
    print(f"VERDICT: {verdict}")
    print("=" * 78)
    print(f"  stalled {100*frac_stalled:.1f}%   discontinuous {100*frac_disc:.1f}%")

    rec = {"n_episodes_scanned": n,
           "stall_criterion": f"ego speed < 0.5 m/s for > {100*STALL_FRAC:.0f}% of steps",
           "discontinuity_bound_ms": MAX_PLAUSIBLE_CLOSING,
           "n_stalled": len(stalled), "frac_stalled": frac_stalled,
           "n_discontinuous": len(disc_eps), "frac_discontinuous": frac_disc,
           "systemic": bool(systemic), "verdict": verdict,
           "by_method": {m: {"n": len([r for r in rows if r['method'] == m]),
                             "stalled": len([r for r in rows if r['method'] == m
                                             and r['stall_frac'] > STALL_FRAC]),
                             "discontinuous": len([r for r in rows if r['method'] == m
                                                   and r['n_discontinuities'] > 0])}
                         for m in ("F", "E", "P")},
           "by_block": {b: {"n": len([r for r in rows if r['block'] == b]),
                            "stalled": len([r for r in rows if r['block'] == b
                                            and r['stall_frac'] > STALL_FRAC]),
                            "discontinuous": len([r for r in rows if r['block'] == b
                                                  and r['n_discontinuities'] > 0])}
                        for b in ("N", "S", "N_return")},
           "constraint": ("computed from EXISTING formal records only; no simulator, no "
                          "training, no new E5 experiment; formal denominator preserved")}
    p = os.path.join(OUT, "systemic_check.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
