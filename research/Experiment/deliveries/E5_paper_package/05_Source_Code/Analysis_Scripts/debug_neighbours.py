#!/usr/bin/env python3
"""E5-B debug: why are no neighbours visible in the BEV?"""
import sys
import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, BEV_RANGE_M

sc = Scenario(style=base_style())
env = SUMODrivingEnv(sc)
obs = env.reset(episode_seed=1, spec_id="N")

print("=== configured vehicles ===")
for v in env.episode_spec["vehicles"]:
    print(f"  {v['id']:<6} lane={v['lane']} pos={v['pos']:.1f} speed={v['speed']:.2f}")

t = env._traci
print("\n=== actually present in SUMO ===")
ids = t.vehicle.getIDList()
print("  ids:", ids)

ego = env._ego_state()
print(f"\n=== ego ===\n  {ego}")

print("\n=== all vehicles, world coords ===")
for vid in ids:
    x, y = t.vehicle.getPosition(vid)
    li = t.vehicle.getLaneIndex(vid)
    v = t.vehicle.getSpeed(vid)
    dx, dy = x - ego["x"], y - ego["y"]
    print(f"  {vid:<6} x={x:8.2f} y={y:6.2f} lane={li} v={v:5.2f} "
          f"dx={dx:8.2f} dy={dy:6.2f} in_range={abs(dx)<=BEV_RANGE_M and abs(dy)<=2*3.2}")

nbs = env._neighbours(ego)
print(f"\n=== _neighbours() returned {len(nbs)} ===")
for n in nbs:
    print("  ", n)

print("\n=== channels actually drawn ===")
for i in range(obs.shape[0]):
    print(f"  ch{i}: nonzero={int((obs[i]>0).sum())}")

print("\n=== relative geometry (why they may be filtered) ===")
for vid in ids:
    if vid == "ego":
        continue
    x, y = t.vehicle.getPosition(vid)
    dx, dy = x - ego["x"], y - ego["y"]
    li = t.vehicle.getLaneIndex(vid)
    print(f"  {vid}: |dx|={abs(dx):7.2f} (limit {BEV_RANGE_M})  "
          f"|dy|={abs(dy):5.2f} (limit {2*3.2:.1f})  "
          f"lane_diff={abs(li-ego['lane'])} (limit 1)")
env.close()
