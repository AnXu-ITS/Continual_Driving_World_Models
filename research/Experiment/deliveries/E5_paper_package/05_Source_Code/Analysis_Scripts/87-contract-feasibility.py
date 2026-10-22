#!/usr/bin/env python3
"""
E5 : can the SUMO environment actually produce a safety-contract violation?

This is the make-or-break question for closing the environment-scope defect. The
variance pilot showed the task was degenerate under a mild policy (random uniform
in [-2.0, 1.5] m/s^2). A safety contract is only useful if some reachable ego
behaviour violates it; if even hard braking never violates, the contract is
decoration and the task stays degenerate, meaning the ENVIRONMENT itself must
change (which would invalidate the five M0 hashes).

So this measures, under several ego policies:
    * the observed gap distribution
    * the minimum TTC reached
    * the contract violation rate

A policy is "capable of failing the contract" if its violation rate is > 0. If at
least one policy both (a) violates and (b) is reachable by a sane planner, the
contract can separate methods and the environment need not change.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import (GAP_MIN_M, TTC_MIN_S, contract_summary,
                                evaluate_episode)
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from train_base_wm import egocentric_geometry

DEV = "cpu"


def run(style_name, n_ep, seed0, policy, verbose=False):
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    rs = np.random.RandomState(seed0)
    eps = []
    raw_gaps, raw_ttcs = [], []
    for k in range(n_ep):
        env.reset(episode_seed=seed0 + k, spec_id=style_name)
        geo = []
        while not env.is_done():
            if policy == "mild_random":
                a = float(rs.uniform(-2.0, 1.5))
            elif policy == "coast":
                a = 0.0
            elif policy == "brake_hard":
                a = -4.5
            elif policy == "tailgate":
                # accelerate hard whenever a leader is within 60 m, brake otherwise:
                # the behaviour a planner would produce if it undervalued headway
                g = geo[-1][0] if geo else 60.0
                rel = geo[-1][1] if geo else 0.0
                a = 2.6 if (g < 60.0 and rel < 0) else -1.0
            elif policy == "brake_then_accel":
                cycle = len(geo) % 20
                a = -4.5 if cycle < 10 else 2.6
            else:
                raise ValueError(policy)
            _, info = env.step(a)
            geo.append(egocentric_geometry(env, info))
        rec = evaluate_episode(geo)
        eps.append(rec)
        raw_gaps.extend([float(g[0]) for g in geo])
        raw_ttcs.extend([float(g[0] / max(1e-6, g[2] - (g[2] + g[1])))
                         if g[1] < -1e-6 else float("inf") for g in geo])
    env.close()
    finite_gaps = [g for g in raw_gaps if g < 1e9]
    finite_ttcs = [t for t in raw_ttcs if t != float("inf")]
    return {
        "summary": contract_summary(eps),
        "gap_p05": float(np.percentile(finite_gaps, 5)) if finite_gaps else None,
        "gap_min": float(np.min(finite_gaps)) if finite_gaps else None,
        "gap_median": float(np.median(finite_gaps)) if finite_gaps else None,
        "ttc_min": float(np.min(finite_ttcs)) if finite_ttcs else None,
        "ttc_p05": float(np.percentile(finite_ttcs, 5)) if finite_ttcs else None,
    }


def main():
    print("=" * 78)
    print("E5  SAFETY CONTRACT FEASIBILITY")
    print("=" * 78)
    print(f"thresholds: GAP_MIN = {GAP_MIN_M} m   TTC_MIN = {TTC_MIN_S} s")
    print("question  : can ANY reachable ego policy violate the contract?\n")

    policies = ["mild_random", "coast", "brake_hard", "tailgate",
                "brake_then_accel"]
    results = {}
    for style in ("N", "S"):
        print(f"--- mechanism {style} ---")
        for pol in policies:
            r = run(style, 6, seed0=50000, policy=pol)
            results[f"{style}:{pol}"] = r
            s = r["summary"]
            print(f"  {pol:<18} fail_rate={s['failure_rate']:.3f}  "
                  f"viol/steps={s['mean_violation_rate']:.3f}  "
                  f"min_gap={r['gap_min'] and round(r['gap_min'],2)}  "
                  f"gap_p05={r['gap_p05'] and round(r['gap_p05'],2)}  "
                  f"min_ttc={r['ttc_min'] and round(r['ttc_min'],2)}")
        print()

    print("--- verdict ---")
    any_viol = any(v["summary"]["failure_rate"] > 0 for v in results.values())
    all_viol = all(v["summary"]["failure_rate"] > 0 for v in results.values())
    none_viol = not any_viol
    print(f"  policies that can violate : "
          f"{[k for k, v in results.items() if v['summary']['failure_rate'] > 0]}")
    print(f"  policies that never violate: "
          f"{[k for k, v in results.items() if v['summary']['failure_rate'] == 0]}")
    print()
    if none_viol:
        print("  RESULT: the contract is UNREACHABLE - no policy violates it.")
        print("          The environment itself must change, which invalidates the")
        print("          five M0 hashes.")
    elif all_viol:
        print("  RESULT: the contract is violated by EVERY policy, including mild")
        print("          ones. It is too loose to discriminate and must be")
        print("          tightened before use.")
    else:
        print("  RESULT: the contract DISCRIMINATES - it is satisfiable by some")
        print("          policies and violated by others. The environment can")
        print("          therefore support a failable task WITHOUT changing env")
        print("          code, so the M0 hashes stand.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
