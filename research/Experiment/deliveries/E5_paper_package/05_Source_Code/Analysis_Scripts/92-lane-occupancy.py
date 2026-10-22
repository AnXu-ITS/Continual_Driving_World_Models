#!/usr/bin/env python3
"""
E5 : does the ego actually encounter a same-lane leader?

After correcting the lane scope of the safety contract, the IDM trace showed the
same-lane gap sitting at BEV_RANGE_M (no leader) for the whole episode. That is
consistent with the initial state - the ego started in lane 1 with no vehicle ahead
in lane 1 - but it raises a different question that must be answered before any
experiment: if the ego rarely has a same-lane leader, the safety contract is
vacuously satisfied and again cannot discriminate.

So this measures lane occupancy directly: for each episode, how many steps had a
same-lane leader inside BEV_RANGE_M, and what was the minimum same-lane gap.

A useful task needs the ego to spend a substantial fraction of steps WITH a
same-lane leader, otherwise there is nothing to follow and nothing to violate.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_policies import get_policy
from e5_sumo_env import BEV_RANGE_M, Scenario, SUMODrivingEnv, base_style, shift_style
from train_base_wm import egocentric_geometry


def measure(style_name, n_ep, seed0, policy_name):
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    pol = get_policy(policy_name, seed=seed0)
    fracs, mins, lane_counts = [], [], []
    for k in range(n_ep):
        env.reset(episode_seed=seed0 + k, spec_id=style_name)
        geo = []
        while not env.is_done():
            row = geo[-1] if geo else None
            a = pol.act(float(row[0]) if row is not None else None,
                        float(row[1]) if row is not None else None,
                        float(row[2]) if row is not None else 0.0)
            _, info = env.step(a)
            geo.append(egocentric_geometry(env, info))
            lane_counts.append(info["ego_after"]["lane"])
        gaps = np.array([g[0] for g in geo])
        has = gaps < BEV_RANGE_M - 1e-6
        fracs.append(float(has.mean()))
        mins.append(float(gaps.min()))
    env.close()
    return {
        "mean_frac_steps_with_same_lane_leader": float(np.mean(fracs)),
        "mean_min_same_lane_gap_m": float(np.mean(mins)),
        "min_same_lane_gap_m": float(np.min(mins)),
        "ego_lane_histogram": {int(l): int(lane_counts.count(l))
                               for l in sorted(set(lane_counts))},
    }


def main():
    print("=" * 78)
    print("E5  LANE OCCUPANCY / IS THERE ANYTHING TO FOLLOW?")
    print("=" * 78)
    print(f"BEV_RANGE_M = {BEV_RANGE_M} m\n")
    for style in ("N", "S"):
        for pol in ("idm", "random_exogenous"):
            r = measure(style, 14, 70000, pol)
            print(f"--- {style} / {pol} ---")
            print(f"  steps with a same-lane leader : "
                  f"{100*r['mean_frac_steps_with_same_lane_leader']:.1f}%")
            print(f"  mean min same-lane gap        : "
                  f"{r['mean_min_same_lane_gap_m']:.2f} m")
            print(f"  overall min same-lane gap     : {r['min_same_lane_gap_m']:.2f} m")
            print(f"  ego lane histogram            : {r['ego_lane_histogram']}")
            print()
    print("Reading: if the ego has a same-lane leader for only a small fraction of")
    print("steps, the safety contract is close to vacuous and the scenario needs a")
    print("same-lane leader that persists. If the fraction is substantial and the")
    print("minimum gap responds to the policy, the task can discriminate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
