#!/usr/bin/env python3
"""
E5 : why is the initial-state grid invariant to episode_seed?

Ground truth: seeds 20000, 20001, ..., 20100 all produce a BIT-IDENTICAL vehicle
grid (ego at 2683.14, nb0 at 2712.742, ...). That breaks the documented property
that each (spec_id, episode_seed) yields its own draw, and it silently made part of
the earlier pilot pseudo-replication.

The derivation at e5_sumo_env.py:333-335 looks correct:

    key  = "{}|{}".format(spec_id, int(episode_seed))
    seed = int.from_bytes(key.encode(), "little") % (2 ** 31)
    rs   = np.random.RandomState(seed)

so this tests each step of it in isolation to find where the invariance enters.
"""
import numpy as np

print("=" * 78)
print("E5  SEED DERIVATION TRACE")
print("=" * 78)

print("\n--- step 1: does the derived seed change with episode_seed? ---")
for es in (20000, 20001, 20002, 20100):
    key = "{}|{}".format("N", int(es))
    seed = int.from_bytes(key.encode(), "little") % (2 ** 31)
    print(f"  episode_seed={es:6d}  key={key!r:<12} derived seed={seed}")

print("\n--- step 2: do the RandomState draws change with the derived seed? ---")
for es in (20000, 20001, 20002, 20100):
    key = "{}|{}".format("N", int(es))
    seed = int.from_bytes(key.encode(), "little") % (2 ** 31)
    rs = np.random.RandomState(seed)
    u = [round(float(rs.uniform(0, 1)), 6) for _ in range(4)]
    print(f"  episode_seed={es:6d} seed={seed:<12} uniform draws={u}")

print("\n--- step 3: is the derived seed perhaps COLLIDING mod 2**31? ---")
seeds = {}
for es in range(20000, 20030):
    key = "{}|{}".format("N", int(es))
    s = int.from_bytes(key.encode(), "little") % (2 ** 31)
    seeds.setdefault(s, []).append(es)
collisions = {k: v for k, v in seeds.items() if len(v) > 1}
print(f"  distinct derived seeds over 30 consecutive episode seeds: {len(seeds)}")
print(f"  collisions: {collisions if collisions else 'none'}")

print("\n--- step 4: inspect what initial_state_spec actually does ---")
import os
import sys
sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style

env = SUMODrivingEnv(Scenario(style=base_style()))
sp1 = env.initial_state_spec(20000, "N")
sp2 = env.initial_state_spec(20001, "N")
print(f"  spec 20000 rng_seed = {sp1['rng_seed']}")
print(f"  spec 20001 rng_seed = {sp2['rng_seed']}")
print(f"  rng_seed changed    : {sp1['rng_seed'] != sp2['rng_seed']}")

print("\n--- step 5: is the grid built from that RNG at all? ---")
# Rebuild the ego position by hand from the documented recipe and compare.
src = open("/mnt/h/E5/driving/e5_sumo_env.py").read()
i = src.find("def initial_state_spec")
j = src.find("def reset", i)
body = src[i:j]
print("  ---- initial_state_spec body (first 60 lines) ----")
for n, line in enumerate(body.splitlines()[:60], 1):
    print(f"  {n:3d}| {line}")
env.close()
