#!/usr/bin/env python3
"""
E5 : why does a competent controller still violate the safety contract?

The acceptance test showed IDM reaching a minimum gap of 2.76 m against a
GAP_MIN of 8.0 m. That contradicts IDM's design, which targets a steady-state gap
of s0 + v*T ~= 6 + 27*1.6 ~= 49 m. So something in the scenario, the geometry
extraction, or the action plumbing is not what it appears. This dumps one episode
step by step so the cause is read off the data.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_policies import IDMPolicy
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style
from train_base_wm import egocentric_geometry

dev = "cpu"
style = base_style()
env = SUMODrivingEnv(Scenario(style=style))
pol = IDMPolicy()

print("=" * 78)
print("E5  IDM TRACE")
print("=" * 78)
print(f"contract: gap >= {GAP_MIN_M} m, ttc >= {TTC_MIN_S} s")
print(f"IDM: v0={pol.v0} T={pol.T} s0={pol.s0} a_max={pol.a_max} b={pol.b}")

spec = env.initial_state_spec(70000, "N")
print("\nconfigured vehicles (ego + neighbours):")
for v in spec["vehicles"]:
    print(f"  {v['id']:<6} lane={v['lane']} pos={v['pos']:.1f} speed={v['speed']:.2f}")
ego_pos = [v for v in spec["vehicles"] if v["id"] == "ego"][0]["pos"]
print(f"\ninitial leader gaps relative to ego at pos {ego_pos:.1f}:")
for v in spec["vehicles"]:
    if v["id"] == "ego":
        continue
    d = v["pos"] - ego_pos
    if d > 0:
        print(f"  {v['id']}: +{d:.1f} m  speed {v['speed']:.2f} "
              f"(ego {[x for x in spec['vehicles'] if x['id']=='ego'][0]['speed']:.2f})")

obs = env.reset(episode_seed=70000, spec_id="N")
print("\n step | ego_x   ego_v  accel | gap    rel_v  | action | ttc   | violate")
print("-" * 78)
geo = []
for i in range(30):
    row = geo[-1] if geo else None
    gap = float(row[0]) if row is not None else None
    rel = float(row[1]) if row is not None else None
    v = float(row[2]) if row is not None else 0.0
    a = pol.act(gap, rel, v)
    obs, info = env.step(a)
    g = egocentric_geometry(env, info)
    geo.append(g)
    from e5_safety_contract import evaluate_step
    r = evaluate_step(g[0], g[1], g[2])
    eb = info["ego_after"]
    print(f" {i:4d} | {eb['x']:7.1f} {eb['speed']:6.2f} {eb['accel']:6.2f} | "
          f"{g[0]:6.2f} {g[1]:+6.2f} | {a:+6.2f} | "
          f"{(r['ttc'] if r['ttc'] != float('inf') else -1):5.2f} | "
          f"{'YES' if r['violate'] else 'no'}"
          f"{'  gap<min' if r['violate_gap'] else ''}"
          f"{'  ttc<min' if r['violate_ttc'] else ''}")
env.close()

print("\n=== interpretation inputs ===")
gaps = [g[0] for g in geo]
print(f"  min gap over 30 steps : {min(gaps):.2f} m")
print(f"  final gap             : {gaps[-1]:.2f} m")
print(f"  number of None/1e9 gaps: {sum(1 for g in gaps if g > 1e8)}")
print("  NOTE: a gap that collapses early and then stays small suggests the ego is")
print("        following a vehicle that itself is slowing, or that the initial gap")
print("        is far smaller than the configured departPos implies (SUMO truncates")
print("        departPos to fit the route / avoid insertion conflicts).")
