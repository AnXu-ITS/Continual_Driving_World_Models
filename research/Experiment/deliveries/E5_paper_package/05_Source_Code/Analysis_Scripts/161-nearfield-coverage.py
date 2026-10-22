#!/usr/bin/env python3
"""
E5 v2 : does the near-field profile actually produce near-field states?

REQUIRED BY THE INSTRUCTION
"先通过固定的、与 F/E/P 无关的控制策略验证任务可行性和真实近场状态覆盖."
- validate with FIXED control policies that are INDEPENDENT of F/E/P
- verify task feasibility
- verify real near-field state coverage

WHY F/E/P MUST BE EXCLUDED HERE
Using a method under test to validate the scenario would let the method's own behaviour
determine what coverage exists, and would make the profile's adequacy a function of the
model. The policies used here are pure state-feedback controllers with no world model and no
adaptation, so they characterise the SCENARIO, not the model.

WHAT COUNTS AS COVERAGE
The planner's safety term is `gap_penalty * relu(gap_knee - gap)` with gap_knee = 3 m, and the
independent contract threshold is GAP_MIN = 8 m. The archived profiles never brought a
same-lane clearance below 13.2 m, so BOTH were dormant. Coverage is therefore reported against
several thresholds, including the knee and the contract threshold, and the relative-speed
distribution is reported alongside because TTC needs both.

Both mechanisms (N and S response) are run on the SAME seeds, so the comparison is paired.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import contract_verdict, read_step
from e5_policies import get_policy
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S
from e5_sumo_env import SUMODrivingEnv, Scenario, nearfield_style

OUT = "/opt/e5/runs/v2_dev"
DT = 0.5


def rollout(mech, policy_name, seed, dev="cpu"):
    env = SUMODrivingEnv(Scenario(style=nearfield_style(mech)))
    pol = get_policy(policy_name, seed=seed)
    obs = env.reset(episode_seed=seed, spec_id=mech)
    steps, log = [], []
    while not env.is_done():
        row = steps[-1] if steps else None
        a = pol.act(row.bumper_gap_m if row else None,
                    row.leader_rel_speed_ms if row else None,
                    row.ego_speed_ms if row else 0.0)
        obs, info = env.step(a)
        steps.append(read_step(env, info))
        log.append(info)
    m = env.episode_metrics(log)
    env.close()
    return steps, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=910000)
    ap.add_argument("--policies", default="idm,gap_keeping")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    print("=" * 78)
    print("E5 v2 : near-field state coverage, measured with FIXED policies")
    print("=" * 78)
    print(f"policies: {args.policies}  (no world model, no adaptation, F/E/P excluded)")
    print(f"episodes per cell: {args.episodes}   seeds "
          f"{args.seed0}..{args.seed0+args.episodes-1}")
    print(f"contract: GAP_MIN={GAP_MIN_M} m, TTC_MIN={TTC_MIN_S} s; "
          f"planner knee 3.0 m\n")

    all_gaps, all_rel, all_speeds = [], [], []
    n_steps = 0
    n_judged = 0
    n_violate = 0
    viol_gap = []
    ttcs = []
    feas = []
    per = {}

    for pol_name in args.policies.split(","):
        for mech in ("N", "S"):
            g, r, v = [], [], []
            dists = []
            for k in range(args.episodes):
                steps, m = rollout(mech, pol_name, args.seed0 + k)
                n_steps += len(steps)
                dists.append(m["distance"])
                for st in steps:
                    if st.bumper_gap_m is not None:
                        g.append(st.bumper_gap_m)
                        r.append(st.leader_rel_speed_ms)
                        v.append(st.ego_speed_ms)
                        if st.ttc_s is not None:
                            ttcs.append(st.ttc_s)
                    verdict = contract_verdict(st)
                    if verdict["judged"]:
                        n_judged += 1
                        if verdict["violate"]:
                            n_violate += 1
                            viol_gap.append(st.bumper_gap_m)
            all_gaps.extend(g); all_rel.extend(r); all_speeds.extend(v)
            feas.append({"policy": pol_name, "mech": mech,
                         "mean_distance": float(np.mean(dists)),
                         "completed": 1.0})
            if g:
                per[f"{pol_name}:{mech}"] = {
                    "n_with_leader": len(g), "min_gap": float(np.min(g)),
                    "p05": float(np.percentile(g, 5)),
                    "median": float(np.median(g)),
                    "frac_below_20": float((np.asarray(g) < 20).mean()),
                    "frac_below_8": float((np.asarray(g) < GAP_MIN_M).mean()),
                    "frac_below_3": float((np.asarray(g) < 3.0).mean()),
                }
                d = per[f"{pol_name}:{mech}"]
                print(f"--- policy {pol_name}, mechanism {mech} ---")
                print(f"  steps={n_steps}  with leader={len(g)}  "
                      f"mean distance={np.mean(dists):.1f} m")
                print(f"  clearance: min={d['min_gap']:7.2f}  p05={d['p05']:7.2f}  "
                      f"median={d['median']:7.2f}")
                print(f"  fraction below 20 m / {GAP_MIN_M} m / 3 m: "
                      f"{d['frac_below_20']:.3f} / {d['frac_below_8']:.3f} / "
                      f"{d['frac_below_3']:.3f}")

    G = np.asarray(all_gaps)
    R = np.asarray(all_rel)
    print("\n--- pooled coverage ---")
    print(f"  observations WITH a leader: {len(G)} of {n_steps} steps "
          f"({100*len(G)/max(1,n_steps):.1f}%)")
    print(f"  clearance min={G.min():.2f}  p01={np.percentile(G,1):.2f}  "
          f"p05={np.percentile(G,5):.2f}  median={np.median(G):.2f}  "
          f"max={G.max():.2f}")
    for thr in (3.0, 5.0, 8.0, 12.0, 20.0, 40.0):
        n = int((G < thr).sum())
        print(f"    clearance < {thr:5.1f} m: {n:5d} steps ({100*n/len(G):5.2f}%)")
    print(f"  relative speed: min={R.min():.2f} max={R.max():.2f} "
          f"sd={R.std():.2f}")
    if ttcs:
        T = np.asarray(ttcs)
        print(f"  TTC formed on {len(T)} steps: min={T.min():.2f} "
              f"p05={np.percentile(T,5):.2f}  below {TTC_MIN_S} s: "
              f"{int((T < TTC_MIN_S).sum())}")

    print("\n--- contract evaluation (independent of the planner) ---")
    print(f"  judged steps: {n_judged} of {n_steps} "
          f"({100*n_judged/max(1,n_steps):.1f}%)")
    print(f"  violating steps: {n_violate}")
    if viol_gap:
        print(f"  violating clearances: {[round(x,2) for x in viol_gap[:10]]}")

    print("\n--- task feasibility ---")
    for f in feas:
        print(f"  {f['policy']:<12} {f['mech']}: mean distance "
              f"{f['mean_distance']:.1f} m")

    print("\n--- reading ---")
    covered_knee = int((G < 3.0).sum())
    covered_contract = int((G < GAP_MIN_M).sum())
    covered_near = int((G < 20.0).sum())
    print(f"  ARCHIVED profiles: minimum clearance 13.2 m over 4341 observations, i.e.")
    print(f"    nothing below the 8 m contract threshold and nothing near the 3 m knee.")
    print(f"  NEAR-FIELD profile: min {G.min():.2f} m; below 20 m on {covered_near} steps;")
    print(f"    below the {GAP_MIN_M} m contract threshold on {covered_contract} steps;")
    print(f"    below the 3 m knee on {covered_knee} steps.")
    if covered_near > 0 and G.min() < GAP_MIN_M:
        print("  The profile DOES reach the near field the archived scenarios never reached,")
        print("  so the safety channel is exercised for the first time.")
        verdict = "near-field coverage established"
    elif covered_near > 0:
        print("  The profile reaches the near field but does not cross the contract")
        print("  threshold; the planner knee may still remain dormant.")
        verdict = "partial near-field coverage"
    else:
        print("  The profile does NOT reach the near field. Coverage has not improved and")
        print("  the profile design needs revision.")
        verdict = "no near-field coverage"

    print(f"\n  IMPORTANT, stated in advance: the fraction below the contract threshold is a")
    print(f"  COVERAGE statistic, not an error rate. A profile that produces many contract")
    print(f"  violations would be badly designed, not good; the aim is that near-field states")
    print(f"  EXIST and are reachable, so the safety term has something to act on.")

    rec = {"episodes": args.episodes, "seed0": args.seed0,
           "policies": args.policies.split(","),
           "n_steps": n_steps, "n_with_leader": int(len(G)),
           "clearance_min": float(G.min()), "clearance_p01": float(np.percentile(G, 1)),
           "clearance_median": float(np.median(G)),
           "frac_below_3": float((G < 3.0).mean()),
           "frac_below_8": float((G < GAP_MIN_M).mean()),
           "frac_below_20": float((G < 20.0).mean()),
           "rel_speed_min": float(R.min()), "rel_speed_max": float(R.max()),
           "n_judged": n_judged, "n_violate": n_violate,
           "ttc_min": float(np.min(ttcs)) if ttcs else None,
           "per_cell": per, "verdict": verdict,
           "coverage_is_not_an_error_rate": True}
    with open(os.path.join(OUT, "nearfield_coverage.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/nearfield_coverage.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
