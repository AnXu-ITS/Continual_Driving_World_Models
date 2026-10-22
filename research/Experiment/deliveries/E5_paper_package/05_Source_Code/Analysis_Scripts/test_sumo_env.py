#!/usr/bin/env python3
"""
E5-B smoke test: does the SUMO driving environment actually work, and does the
S shift actually change behaviour?

This checks the environment BEFORE any world model is built on it, so a failure
here cannot be confused with a modelling failure.
"""
import sys
import time

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import (BEV_CHANNELS, BEV_SIZE, EPISODE_STEPS, Scenario,
                         SUMODrivingEnv, base_style, shift_style)

print("=" * 74)
print("E5-B SUMO ENVIRONMENT SMOKE TEST")
print("=" * 74)

def run_episode(spec_id, style_name, seed, policy="constant"):
    sc = Scenario(style=base_style() if style_name == "N" else shift_style())
    env = SUMODrivingEnv(sc)
    obs = env.reset(episode_seed=seed, spec_id=spec_id)
    assert obs.shape == (BEV_CHANNELS, BEV_SIZE, BEV_SIZE), obs.shape
    assert obs.dtype == np.float32
    # Neighbour visibility is measured over the WHOLE episode, not only at the
    # final step: an earlier version of this test sampled the last frame after
    # every vehicle had driven apart, and wrongly concluded that the environment
    # rendered no neighbours at all.
    neigh_px = [int((obs[1] > 0).sum())]
    log = []
    t0 = time.time()
    while not env.is_done():
        a = 0.5 if policy == "constant" else 0.0
        obs, info = env.step(a)
        log.append(info)
        assert obs.shape == (BEV_CHANNELS, BEV_SIZE, BEV_SIZE), obs.shape
        neigh_px.append(int((obs[1] > 0).sum()))
    dt = time.time() - t0
    m = env.episode_metrics(log)
    bev_stats = {
        "ego_nonzero": int((obs[0] > 0).sum()),
        "neigh_final": neigh_px[-1],
        "neigh_mean": round(float(np.mean(neigh_px)), 1),
        "neigh_frames_visible": int(sum(1 for x in neigh_px if x > 0)),
        "n_frames": len(neigh_px),
        "lane_nonzero": int((obs[2] > 0).sum()),
        "drivable_nonzero": int((obs[3] > 0).sum()),
        "hist_nonzero": int((obs[4] > 0).sum()),
        "max": float(obs.max()),
        "min": float(obs.min()),
    }
    env.close()
    return m, bev_stats, dt, len(log)


print("\n--- 1. N episode ---")
mN, bN, dtN, nN = run_episode("N", "N", seed=1)
print(f"  steps={nN}  wall={dtN:.2f}s  steps/s={nN/dtN:.1f}")
print(f"  metrics: {({k: round(v,3) for k,v in mN.items()})}")
print(f"  BEV channels nonzero: {bN}")

print("\n--- 2. S episode ---")
mS, bS, dtS, nS = run_episode("S", "S", seed=1)
print(f"  steps={nS}  wall={dtS:.2f}s  steps/s={nS/dtS:.1f}")
print(f"  metrics: {({k: round(v,3) for k,v in mS.items()})}")

print("\n--- 3. determinism: same spec twice must be identical ---")
mA1, _, _, _ = run_episode("N", "N", seed=7)
mA2, _, _, _ = run_episode("N", "N", seed=7)
same = all(abs(mA1[k] - mA2[k]) < 1e-9 for k in mA1)
print(f"  identical: {same}   (N vs N, same seed)")
print(f"  run1 distance={mA1['distance']:.3f}  run2 distance={mA2['distance']:.3f}")

print("\n--- 4. fresh draws: different seed must differ ---")
mB, _, _, _ = run_episode("N", "N", seed=8)
print(f"  seed7 distance={mA1['distance']:.3f}  seed8 distance={mB['distance']:.3f}")
print(f"  differ: {abs(mA1['distance'] - mB['distance']) > 1e-6}")

print("\n--- 5. BEV content check (is anything actually rendered?) ---")
ok = all(bN[k] > 0 for k in ("ego_nonzero", "lane_nonzero", "drivable_nonzero", "hist_nonzero"))
ok = ok and bN["neigh_frames_visible"] >= bN["n_frames"] * 0.5   # traffic must be observable
print(f"  ego/lane/drivable/history all non-empty: {ok}")
print(f"  neighbours visible in {bN['neigh_frames_visible']}/{bN['n_frames']} frames, mean {bN['neigh_mean']} px/frame")
print(f"  value range: [{bN['min']:.3f}, {bN['max']:.3f}]  (must be within [0,1])")
assert 0.0 <= bN["min"] and bN["max"] <= 1.0
assert ok, "BEV is missing expected content"

print("\n--- 6. does S change behaviour vs N? (multi-seed) ---")
dN, dS = [], []
for s in range(5):
    m1, _, _, _ = run_episode("N", "N", seed=100 + s)
    m2, _, _, _ = run_episode("S", "S", seed=100 + s)
    dN.append(m1["distance"]); dS.append(m2["distance"])
print(f"  N distances: {[round(x,1) for x in dN]}")
print(f"  S distances: {[round(x,1) for x in dS]}")
print(f"  mean N={np.mean(dN):.2f}  mean S={np.mean(dS):.2f}  delta={np.mean(dS)-np.mean(dN):+.2f} m")
print(f"  S differs from N: {abs(np.mean(dS)-np.mean(dN)) > 1e-6}")

print("\nRESULT: SUMO ENVIRONMENT SMOKE TEST COMPLETE")
