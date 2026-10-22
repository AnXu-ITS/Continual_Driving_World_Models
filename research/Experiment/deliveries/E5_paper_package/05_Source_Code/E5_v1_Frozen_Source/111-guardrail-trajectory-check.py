#!/usr/bin/env python3
"""
E5 : ITEM 3 - independent trajectory check of the two P guard-rail events, using ONLY
the already-recorded raw data. No new E5 training or formal experiment is run.

WHAT IS BEING CHECKED
The guard-rail investigation reported two non-zero contract cells, both in P:
    P bundle9  N  episode 9  : min gap 7.93 m (threshold 8.0)
    P bundle20 S  episode 11 : min gap 2.70 m (threshold 8.0)
The user asked for an independent trajectory review of these two, specifically:
  * what the 2.70 m MEANS,
  * the threshold in force,
  * and whether it is a REAL violation.

THE SUSPICION THIS TESTS
`egocentric_geometry` reports the nearest SAME-LANE vehicle ahead, and records no
vehicle identity. If the nearest same-lane vehicle CHANGES between steps - e.g. the ego
passes one vehicle and a different, slower one becomes the nearest - then the reported
"gap" can drop abruptly without the ego having closed on anything. The signature is a
large one-step gap DROP combined with a NON-NEGATIVE relative speed (leader not
slower / actually pulling away), which is kinematically impossible for genuine
car-following: a gap cannot shrink fast while the leader is faster.

This is a data-only test. It uses the recorded (gap, rel_speed, ego_speed, ego_accel,
lat_gap, lat_speed) series and the ego's own speed, and it does NOT need vehicle
identity to detect the inconsistency. It runs NO simulator and NO training, so all
original records and the formal denominator (69 cells / 207 block-cells) are preserved.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S, evaluate_episode, evaluate_step

IN = "/opt/e5/runs/formal1"
OUT = "/opt/e5/runs/formal1/analysis/guardrail_trajectory_check"

DT = 0.5                     # environment control period, seconds
# An identity switch is inferred when the gap jumps by more than this in one step in a
# direction that the recorded kinematics cannot produce.
JUMP_TOL = 1.0               # m


def trace(d, block, ep_idx):
    e = [x for x in d["ep_%s" % block] if x["episode"] == ep_idx][0]
    g = np.asarray(e["geometry"], float)
    return e, g


def analyse(name, d, block, ep_idx, out):
    e, g = trace(d, block, ep_idx)
    gaps, rel, v, acc, latg, lats = (g[:, 0], g[:, 1], g[:, 2],
                                     g[:, 3], g[:, 4], g[:, 5])
    print("=" * 78)
    print(f"{name}")
    print("=" * 78)
    print(f"  method {d['method']}  bundle {d['bundle']}  block {block}  "
          f"episode {ep_idx}  seed {e['episode_seed']}")
    m = e["metrics"]
    print(f"  metrics: steps={m['steps']:.0f} collisions={m['collisions']:.0f} "
          f"completed={m['completed']:.0f} distance={m['distance']:.2f} m "
          f"mean_speed={m['mean_speed']:.3f} min_speed={m['min_speed']:.3f} "
          f"max|accel|={m['max_abs_accel']:.2f}")
    print(f"\n  threshold in force: GAP_MIN={GAP_MIN_M} m, TTC_MIN={TTC_MIN_S} s")
    print(f"  recorded min gap = {gaps.min():.3f} m  "
          f"-> {'BELOW' if gaps.min() < GAP_MIN_M else 'above'} threshold "
          f"by {abs(gaps.min() - GAP_MIN_M):.3f} m")

    # ---- the kinematic consistency test --------------------------------
    print(f"\n  --- one-step gap changes vs recorded closing speed ---")
    print(f"  step |    gap   d_gap |  rel_v   ego_v |  implied vs recorded")
    switches = []
    for i in range(1, len(gaps)):
        dgap = gaps[i] - gaps[i - 1]
        # over DT the gap should change by approximately rel_v * DT, where
        # rel_v = leader - ego, so a POSITIVE rel_v means the gap should GROW
        implied = rel[i - 1] * DT
        resid = dgap - implied
        flag = ""
        if dgap < -JUMP_TOL and rel[i - 1] >= 0:
            flag = "  <== INCONSISTENT (gap fell while leader was not slower)"
            switches.append(i)
        if flag or abs(resid) > 3.0:
            print(f"  {i:4d} | {gaps[i]:7.3f} {dgap:+7.3f} | {rel[i-1]:+6.3f} "
                  f"{v[i-1]:6.2f} | implied {implied:+7.3f} resid {resid:+7.3f}{flag}")

    print(f"\n  inconsistent (identity-switch-suspect) steps: {switches}")

    # ---- where do the contract violations actually occur? --------------
    print(f"\n  --- per-step contract evaluation ---")
    viol_steps = []
    for i in range(len(gaps)):
        r = evaluate_step(gaps[i], rel[i], v[i])
        if r["violate"]:
            viol_steps.append((i, gaps[i], rel[i], v[i],
                               r["violate_gap"], r["violate_ttc"], r["ttc"]))
    for (i, gp, rl, vv, vg, vt, tt) in viol_steps:
        print(f"    step {i}: gap={gp:.3f} rel_v={rl:+.3f} ego_v={vv:.2f} "
              f"gap_clause={vg} ttc_clause={vt} ttc={tt}")
    print(f"    total violating steps: {len(viol_steps)} of {len(gaps)}")

    # ---- is the violation step one of the suspected switches? ----------
    viol_idx = {i for (i, *_ ) in viol_steps}
    overlap = viol_idx & set(switches)
    print(f"\n  violating steps that coincide with a suspected identity switch: "
          f"{sorted(overlap)}")

    # ---- did the ego actually stop? ------------------------------------
    print(f"\n  --- ego speed profile ---")
    print(f"    min={v.min():.2f} max={v.max():.2f} mean={v.mean():.2f} m/s")
    stopped = int((v < 0.5).sum())
    print(f"    steps with ego speed < 0.5 m/s: {stopped}/{len(v)}")
    print(f"    steps with NO same-lane leader within 60 m: "
          f"{int((gaps > 59.99).sum())}/{len(gaps)}")

    # ---- does the lat channel explain it? ------------------------------
    print(f"\n  --- adjacent-lane channel (for context) ---")
    print(f"    lat_gap min={latg.min():.2f} mean={latg.mean():.2f} m")

    r = evaluate_episode(g)
    verdict = {
        "name": name, "method": d["method"], "bundle": d["bundle"],
        "block": block, "episode": ep_idx, "episode_seed": e["episode_seed"],
        "min_gap_m": float(gaps.min()), "threshold_m": GAP_MIN_M,
        "below_by_m": float(GAP_MIN_M - gaps.min()),
        "n_violating_steps": len(viol_steps),
        "violating_steps": [int(i) for (i, *_) in viol_steps],
        "suspected_identity_switch_steps": [int(i) for i in switches],
        "violations_coinciding_with_switch": sorted(int(i) for i in overlap),
        "ego_min_speed_ms": float(v.min()), "ego_mean_speed_ms": float(v.mean()),
        "steps_ego_stopped": stopped, "n_steps": len(gaps),
        "ttc_clause_ever_triggered": bool(any(x[5] for x in viol_steps)),
        "metrics": m,
    }
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cases = [("P bundle9 N episode9", "formal1_P_bundle09.json", "N", 9),
             ("P bundle20 S episode11", "formal1_P_bundle20.json", "S", 11)]
    verdicts = []
    for name, fn, block, idx in cases:
        d = json.load(open(os.path.join(IN, fn)))
        verdicts.append(analyse(name, d, block, idx, args.out))

    print("\n" + "=" * 78)
    print("SUMMARY OF THE INDEPENDENT TRAJECTORY CHECK")
    print("=" * 78)
    for v in verdicts:
        print(f"\n  {v['name']}")
        print(f"    min gap {v['min_gap_m']:.3f} m vs threshold {v['threshold_m']} m "
              f"(below by {v['below_by_m']:.3f} m)")
        print(f"    violating steps: {v['n_violating_steps']} "
              f"at {v['violating_steps']} of {v['n_steps']}")
        print(f"    TTC clause ever triggered: {v['ttc_clause_ever_triggered']}")
        print(f"    ego min speed {v['ego_min_speed_ms']:.2f} m/s, "
              f"stopped for {v['steps_ego_stopped']}/{v['n_steps']} steps")
        print(f"    suspected identity-switch steps: "
              f"{v['suspected_identity_switch_steps']}")
        print(f"    violations coinciding with a switch: "
              f"{v['violations_coinciding_with_switch']}")

    rec = {
        "check": "independent trajectory check of the two P guard-rail events",
        "constraint": ("uses ONLY already-recorded raw data; no simulator, no training, "
                       "no E5 formal experiment was run; original records and the "
                       "formal denominator (69 cells / 207 block-cells) are preserved"),
        "thresholds": {"gap_min_m": GAP_MIN_M, "ttc_min_s": TTC_MIN_S},
        "dt_s": DT, "jump_tol_m": JUMP_TOL,
        "cases": verdicts,
        "identity_switch_test": (
            "An identity switch is inferred when the gap drops by more than JUMP_TOL in "
            "one step while the recorded relative speed is >= 0, i.e. the leader was not "
            "slower. A genuine car-following gap cannot shrink fast while the leader is "
            "faster, so such a step indicates the REPORTED nearest same-lane vehicle "
            "changed rather than the ego closing on one vehicle."),
    }
    p = os.path.join(args.out, "trajectory_check.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
