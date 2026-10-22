#!/usr/bin/env python3
"""
E5 : STRUCTURAL AUDIT — find remaining flaws BEFORE paying for a retrain.

Four defects have now been found in sequence, each of the same species: the handler
looked right, ran, and measured the wrong thing.

  1. section 6.1 safety contract never implemented     -> task had no failure mode
  2. world model never reached the actuators           -> F/E/P bit-identical
  3. base model trained on an exogenous RANDOM policy  -> planner worse than random
  4. no vehicle ever placed in the ego's lane          -> contract vacuous

Every one of them was invisible to "it ran and produced numbers". Fixing them one at
a time and re-running is the expensive path: defect 4 changed the geometry vector and
the scenario, which invalidates the variance measurement, and a retrain on top of an
unstable scenario would waste the effort. So this audits the remaining structural
requirements as a SET, and reports which hold and which do not.

It audits the design document's own requirements, not my assumptions:
  * section 8  S changes ONLY neighbour interaction response
  * section 8  S is a real shift the ego must respond to
  * section 9  the retention audit is measurable at all
  * section 10.2 audit panels are frozen, independent, and not degenerate
  * section 6.3 the representation is action-conditioned
  * section 12.2 "common paired initial-state list at block entry"
  * the safety contract has a non-vacuous activation rate
"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_policies import get_policy
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S, evaluate_episode
from e5_sumo_env import (BEV_RANGE_M, Scenario, SUMODrivingEnv, base_style,
                         shift_style)
from train_base_wm import egocentric_geometry

RESULTS = {}


def hdr(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def audit_scenario_structure():
    """section 8: N and S must differ ONLY in neighbour interaction response."""
    hdr("AUDIT 1  section 8: what does S actually change?")
    n, s = base_style(), shift_style()
    fields = ["tau", "speed_factor", "speed_dev", "yield_delay_steps", "late_yield"]
    diffs = {}
    for f in fields:
        a, b = getattr(n, f, None), getattr(s, f, None)
        diffs[f] = (a, b, a != b)
        mark = "DIFFERS" if a != b else "same"
        print(f"  {f:<20} N={a!r:<12} S={b!r:<12} {mark}")
    # The scenario geometry/vType/observation interface must be identical.
    sn, ss = Scenario(style=n), Scenario(style=s)
    geo_fields = ["n_lanes", "road_length", "speed_limit", "ego_lane",
                  "n_neighbours", "min_neighbours"]
    geo_same = True
    for f in geo_fields:
        a, b = getattr(sn, f), getattr(ss, f)
        if a != b:
            geo_same = False
            print(f"  !! GEOMETRY DIFFERS in {f}: N={a} S={b}")
    print(f"\n  geometry / capacity identical across N and S: {geo_same}")
    only_style = all(v[2] for v in diffs.values()) and geo_same
    print(f"  section 8 satisfied (S changes ONLY neighbour response): {only_style}")
    RESULTS["audit1_S_changes_only_style"] = bool(only_style)
    RESULTS["audit1_style_diffs"] = {k: [v[0], v[1]] for k, v in diffs.items()}


def audit_following_task(n_ep=14, seed0=70000):
    """The contract needs a same-lane leader often enough to matter."""
    hdr("AUDIT 2  is there a sustained car-following task?")
    out = {}
    for style in ("N", "S"):
        for polname in ("idm", "random_exogenous"):
            style_obj = base_style() if style == "N" else shift_style()
            env = SUMODrivingEnv(Scenario(style=style_obj))
            pol = get_policy(polname, seed=seed0)
            fracs, mins, neps = [], [], []
            for k in range(n_ep):
                env.reset(episode_seed=seed0 + k, spec_id=style)
                geo = []
                while not env.is_done():
                    row = geo[-1] if geo else None
                    a = pol.act(float(row[0]) if row is not None else None,
                                float(row[1]) if row is not None else None,
                                float(row[2]) if row is not None else 0.0)
                    _, info = env.step(a)
                    geo.append(egocentric_geometry(env, info))
                gaps = np.array([g[0] for g in geo])
                fracs.append(float((gaps < BEV_RANGE_M - 1e-6).mean()))
                mins.append(float(gaps.min()))
                # how many distinct same-lane-leader "contacts" per episode
                active = gaps < BEV_RANGE_M - 1e-6
                neps.append(int(np.sum(np.diff(active.astype(int)) == 1)
                                   + (1 if active[0] else 0)))
            env.close()
            key = f"{style}:{polname}"
            out[key] = {
                "mean_active_fraction": float(np.mean(fracs)),
                "mean_min_gap": float(np.mean(mins)),
                "min_gap": float(np.min(mins)),
                "mean_leader_contacts_per_episode": float(np.mean(neps)),
            }
            print(f"  {key:<22} active={100*np.mean(fracs):5.1f}%  "
                  f"min_gap_mean={np.mean(mins):6.2f} m  "
                  f"contacts/ep={np.mean(neps):.1f}")
    RESULTS["audit2_following"] = out
    # criterion: a car-following task needs the constraint active for a real
    # fraction of steps, and the minimum gap must be able to fall below GAP_MIN
    worst_active = min(v["mean_active_fraction"] for v in out.values())
    can_violate = any(v["min_gap"] < GAP_MIN_M for v in out.values())
    print(f"\n  lowest active fraction: {100*worst_active:.1f}%")
    print(f"  some policy reaches gap < GAP_MIN ({GAP_MIN_M} m): {can_violate}")
    ok = worst_active >= 0.25 and can_violate
    print(f"  AUDIT 2 verdict: {'PASS' if ok else 'FAIL - contract is near-vacuous'}")
    RESULTS["audit2_pass"] = bool(ok)


def audit_S_shift_response(n_ep=14, seed0=70000):
    """section 8: S must be a shift the ego actually has to respond to."""
    hdr("AUDIT 3  does S produce a measurable behavioural response?")
    pol = get_policy("idm", seed=seed0)
    stat = {}
    for style in ("N", "S"):
        style_obj = base_style() if style == "N" else shift_style()
        env = SUMODrivingEnv(Scenario(style=style_obj))
        gaps0, decels, speeds = [], [], []
        for k in range(n_ep):
            env.reset(episode_seed=seed0 + k, spec_id=style)
            geo = []
            while not env.is_done():
                row = geo[-1] if geo else None
                a = pol.act(float(row[0]) if row is not None else None,
                            float(row[1]) if row is not None else None,
                            float(row[2]) if row is not None else 0.0)
                _, info = env.step(a)
                geo.append(egocentric_geometry(env, info))
                speeds.append(info["ego_after"]["speed"])
            g = np.array([r[0] for r in geo])
            gaps0.append(float(g[g < BEV_RANGE_M - 1e-6].min())
                         if (g < BEV_RANGE_M - 1e-6).any() else float("nan"))
            decels.append(float(np.min([r[3] for r in geo])))
        env.close()
        valid = [x for x in gaps0 if not np.isnan(x)]
        stat[style] = {
            "min_gap_mean": float(np.mean(valid)) if valid else None,
            "n_episodes_with_contact": len(valid),
            "hardest_decel": float(np.min(decels)),
            "mean_speed": float(np.mean(speeds)),
        }
        print(f"  {style}: min same-lane gap (mean over episodes with contact) = "
              f"{stat[style]['min_gap_mean']}, episodes with contact = "
              f"{stat[style]['n_episodes_with_contact']}/{n_ep}, "
              f"hardest decel = {stat[style]['hardest_decel']:.2f}, "
              f"mean speed = {stat[style]['mean_speed']:.2f}")
    a, b = stat["N"]["min_gap_mean"], stat["S"]["min_gap_mean"]
    if a is not None and b is not None:
        diff = a - b
        print(f"\n  N gap - S gap = {diff:+.2f} m  (S should be tighter)")
        ok = diff > 0 and stat["S"]["n_episodes_with_contact"] >= n_ep * 0.6
        print(f"  AUDIT 3 verdict: {'PASS' if ok else 'FAIL - S is not a usable shift'}")
        RESULTS["audit3_pass"] = bool(ok)
        RESULTS["audit3_gap_difference_m"] = float(diff)
    else:
        print("  AUDIT 3 verdict: FAIL - could not measure a gap in one condition")
        RESULTS["audit3_pass"] = False


def audit_audit_panels():
    """section 10.2: frozen, independent audit that is not degenerate."""
    hdr("AUDIT 4  section 10.2: are the audit panels usable?")
    from train_base_wm import collect
    ok = True
    for style in ("N", "S"):
        eps = collect(style, 4, seed0=90000 if style == "N" else 91000, policy="idm")
        g = np.concatenate([e["geometry"][:, 0] for e in eps])
        a = np.concatenate([e["action"] for e in eps])
        active = float((g < BEV_RANGE_M - 1e-6).mean())
        print(f"  panel {style}: {len(eps)} episodes  "
              f"gap range [{g.min():.2f}, {g.max():.2f}]  "
              f"active(before-edit fraction) {100*active:.1f}%  "
              f"action std {a.std():.4f}")
        if a.std() < 1e-6:
            print(f"    !! actions are constant -> panel cannot test action conditioning")
            ok = False
    print(f"\n  AUDIT 4 verdict: {'PASS' if ok else 'FAIL'}")
    RESULTS["audit4_pass"] = bool(ok)


def audit_paired_initial_states():
    """section 12.2: common paired initial-state list at block entry."""
    hdr("AUDIT 5  section 12.2: is the initial-state list paired across methods?")
    style = base_style()
    env = SUMODrivingEnv(Scenario(style=style))
    base = env.initial_state_spec(20000, "N")
    same = env.initial_state_spec(20000, "N")
    other = env.initial_state_spec(20001, "N")
    env.close()
    def key(sp):
        return [(v["id"], v["lane"], round(v["pos"], 6), round(v["speed"], 6))
                for v in sp["vehicles"]]
    a, b, c = key(base), key(same), key(other)
    reproducible = a == b
    distinct = a != c
    print(f"  same (spec_id, episode_seed) reproduces the same grid : {reproducible}")
    print(f"  a different episode_seed gives a different grid       : {distinct}")
    print(f"  grid size: {len(a)} vehicles (ego + {len(a)-1} neighbours)")
    print("\n  NOTE: because the grid is a pure function of (spec_id, episode_seed),")
    print("  every method that is given the same episode_seed receives the SAME")
    print("  initial states. That is what makes the section 13 paired bundle effects")
    print("  valid, and it is why the methods must be driven from one shared seed list.")
    ok = reproducible and distinct
    print(f"\n  AUDIT 5 verdict: {'PASS' if ok else 'FAIL'}")
    RESULTS["audit5_pass"] = bool(ok)


def main():
    print("=" * 78)
    print("E5  STRUCTURAL AUDIT  (pre-retrain)")
    print("=" * 78)
    print(f"contract: gap >= {GAP_MIN_M} m, ttc >= {TTC_MIN_S} s")
    audit_scenario_structure()
    audit_paired_initial_states()
    audit_following_task()
    audit_S_shift_response()
    audit_audit_panels()

    hdr("SUMMARY")
    for k, v in RESULTS.items():
        if k.endswith("_pass") or k.startswith("audit1_S"):
            print(f"  {k:<34} {v}")
    import json
    with open("/opt/e5/runs/structural_audit.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)
    print("\nsaved: /opt/e5/runs/structural_audit.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
