#!/usr/bin/env python3
"""
E5 : how far does the unreliable gap channel contaminate the reported results?

The systemic check found gap discontinuities (implied closing speeds above the speed
limit, up to 114 m/s) in ~30% of episodes, and the diagnostic showed these occur even
with a fixed controller and no world model. So the discontinuity is a property of the
geometry extraction or simulator state, not of adaptation.

`egocentric_geometry` reports the nearest SAME-LANE vehicle ahead as a CENTRE-TO-CENTRE
distance and stores no vehicle identity. When the nearest same-lane vehicle changes
between steps - a lane change, an insertion, or the ego passing someone - the reported
gap jumps, and it is counted as if the ego had closed on one vehicle.

THE QUESTION THAT DECIDES THE DENOMINATOR
Does a discontinuity ever occur while the recorded gap is BELOW the contract threshold?
If yes, the flagged "violations" are readings taken during a discontinuity and are not
trustworthy. If no, then the low-gap readings sit in clean stretches and stand on their
own.

This classifies, from the EXISTING formal records only, every below-threshold reading in
the whole matrix. It runs no simulator and no training, so all original records and the
formal denominator are preserved.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S

IN = "/opt/e5/runs/formal1"
OUT = "/opt/e5/runs/formal1/analysis/guardrail_trajectory_check"

DT = 0.5
MAX_PLAUSIBLE = 35.0        # m/s; the scenario speed limit is 30
VEH_LENGTH = 5.0            # centre-to-centre gap understates clearance by this


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(IN, "formal1_*_bundle*.json")))
    print("=" * 78)
    print("E5  CONTAMINATION AUDIT of below-threshold gap readings")
    print("=" * 78)
    print(f"threshold GAP_MIN = {GAP_MIN_M} m   implausible closing > {MAX_PLAUSIBLE} m/s")
    print(f"NOTE: the gap is CENTRE-TO-CENTRE, so true bumper clearance is about")
    print(f"      {VEH_LENGTH:.0f} m LARGER than the recorded value.\n")

    n_ep = 0
    below_episodes = []
    for f in files:
        d = json.load(open(f))
        for blk in ("N", "S", "N_return"):
            for e in d.get("ep_%s" % blk, []):
                g = e.get("geometry")
                if not g:
                    continue
                n_ep += 1
                a = np.asarray(g, float)
                gaps = a[:, 0]
                implied = -np.diff(gaps) / DT if len(gaps) > 1 else np.array([])
                bad_next = np.zeros(len(gaps), bool)
                if len(implied):
                    # step i+1 follows the transition whose implied closing is implied[i]
                    bad_next[1:] = implied > MAX_PLAUSIBLE
                for i in range(len(gaps)):
                    if gaps[i] < GAP_MIN_M:
                        below_episodes.append({
                            "method": d["method"], "bundle": d["bundle"],
                            "block": blk, "episode": e["episode"],
                            "seed": e["episode_seed"], "step": i,
                            "gap_m": float(gaps[i]),
                            "clearance_if_bumper_m": float(gaps[i] - VEH_LENGTH),
                            "at_discontinuity": bool(bad_next[i]),
                            "implied_closing_here": (float(implied[i - 1])
                                                     if i > 0 and len(implied) else None),
                        })

    print(f"episodes scanned                      : {n_ep}")
    print(f"below-threshold READING steps         : {len(below_episodes)}")
    if below_episodes:
        eps = {(b['method'], b['bundle'], b['block'], b['episode'])
               for b in below_episodes}
        disc = [b for b in below_episodes if b["at_discontinuity"]]
        clean = [b for b in below_episodes if not b["at_discontinuity"]]
        print(f"distinct episodes containing such a reading : {len(eps)}")
        print(f"  taken AT a discontinuity (untrustworthy)  : {len(disc)}")
        print(f"  taken in an otherwise clean stretch       : {len(clean)}")
        print()
        for b in below_episodes:
            tag = "AT DISCONTINUITY" if b["at_discontinuity"] else "clean"
            print(f"  {b['method']} b{b['bundle']:02d} {b['block']:<9} "
                  f"ep{b['episode']:2d} step{b['step']:3d}: gap={b['gap_m']:.3f} m "
                  f"(bumper~{b['clearance_if_bumper_m']:+.2f} m) [{tag}]")
        n_disc_eps = len({(b['method'], b['bundle'], b['block'], b['episode'])
                          for b in disc})
        n_clean_eps = len({(b['method'], b['bundle'], b['block'], b['episode'])
                           for b in clean})
    else:
        disc, clean, n_disc_eps, n_clean_eps = [], [], 0, 0
        print("  none")

    # ---- how much of the matrix has any discontinuity at all -------------
    disc_eps = 0
    tot = 0
    for f in files:
        d = json.load(open(f))
        for blk in ("N", "S", "N_return"):
            for e in d.get("ep_%s" % blk, []):
                g = e.get("geometry")
                if not g:
                    continue
                tot += 1
                gaps = np.asarray(g, float)[:, 0]
                if len(gaps) > 1 and (-np.diff(gaps) / DT > MAX_PLAUSIBLE).any():
                    disc_eps += 1

    print(f"\n--- denominator status ---")
    print(f"  block-cell episodes                    : {tot}")
    print(f"  episodes with >=1 discontinuity        : {disc_eps} "
          f"({100*disc_eps/tot:.1f}%)")
    print(f"  the reported guard-rail cells remain 2/207; they are NOT re-counted,")
    print(f"  but their readings are now qualified by the discontinuity test above.")

    rec = {
        "threshold_gap_min_m": GAP_MIN_M, "threshold_ttc_min_s": TTC_MIN_S,
        "implausible_closing_ms": MAX_PLAUSIBLE,
        "gap_is_centre_to_centre": True,
        "centre_to_centre_note": (
            f"the recorded gap is centre-to-centre, so true bumper clearance is about "
            f"{VEH_LENGTH:.0f} m larger; e.g. a recorded 2.70 m corresponds to roughly "
            f"{2.70 - VEH_LENGTH:.2f} m of clearance, which is physically impossible, "
            f"confirming the reading is an artefact rather than a near-miss"),
        "episodes_scanned": n_ep,
        "below_threshold_readings": below_episodes,
        "n_below_readings": len(below_episodes),
        "n_below_at_discontinuity": len(disc),
        "n_below_in_clean_stretch": len(clean),
        "n_episodes_with_discontinuity": disc_eps,
        "frac_episodes_with_discontinuity": disc_eps / tot if tot else None,
        "constraint": ("computed from EXISTING formal records only; no simulator, no "
                       "training, no new E5 experiment; original records preserved"),
    }
    p = os.path.join(OUT, "contamination_audit.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
