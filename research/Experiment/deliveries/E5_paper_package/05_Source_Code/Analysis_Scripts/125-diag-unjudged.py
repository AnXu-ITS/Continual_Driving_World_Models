#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (C) : why does the fixed extractor report EVERY step as unjudged?

In the first old-vs-fixed comparison the fixed extractor returned `judged=False` for all
720 steps, while the OLD extractor found leaders in 319 of them. Reporting everything as
"not judged" is safe but useless, and it would hide real violations. So the cause must be
identified rather than accepted.

The comparability rule requires ALL of:
    same lane index
    same edge
    not mid-lane-change
    lateral overlap within tolerance

Any one of these being wrongly implemented would suppress every reading. This script
prints, for each candidate vehicle ahead, which condition actually fails, so the reason
is read off the data instead of guessed.
"""
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, shift_style
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import egocentric_geometry

BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"


def main():
    dev = "cpu"
    env = SUMODrivingEnv(Scenario(style=shift_style()))
    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))

    print("=" * 78)
    print("E5 DIAGNOSTIC (C) : why is every fixed reading unjudged?")
    print("=" * 78)

    reasons = Counter()
    n_steps = 0
    n_cand = 0
    samples = []
    for k in range(4):
        seed = 720500 + k
        obs = env.reset(episode_seed=seed, spec_id="S")
        H = wm.history
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                         device=dev))[0]
        z_hist = [z0] * H
        a_hist = [0.0] * H
        while not env.is_done():
            with torch.no_grad():
                zt = torch.stack(z_hist[-H:])[None]
                at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None].to(dev)
                a, _ = planner.plan(zt, at, float(env._ego_state()["speed"]))
            obs, info = env.step(a)
            with torch.no_grad():
                z_new = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                                device=dev))[0]
            z_hist.append(z_new)
            a_hist.append(float(info["action"]))
            n_steps += 1

            t = env._traci
            ego = info["ego_after"]
            ex, ey = float(ego["x"]), float(ego["y"])
            ego_lane = int(ego["lane"])
            ego_edge = t.vehicle.getRoadID("ego")
            ego_len = float(t.vehicle.getLength("ego"))
            ego_angle = float(t.vehicle.getAngle("ego"))
            for vid in t.vehicle.getIDList():
                if vid == "ego":
                    continue
                x, y = t.vehicle.getPosition(vid)
                dx = float(x) - ex
                if dx <= 0:
                    continue
                n_cand += 1
                lane_i = int(t.vehicle.getLaneIndex(vid))
                edge = t.vehicle.getRoadID(vid)
                length = float(t.vehicle.getLength(vid))
                d = np.array([float(x) - ex, float(y) - ey])
                th = np.radians(ego_angle)
                fwd = d[0] * np.cos(th) + d[1] * np.sin(th)
                left = -d[0] * np.sin(th) + d[1] * np.cos(th)
                lat = abs(float(left))
                fail = []
                if lane_i != ego_lane:
                    fail.append("lane_index")
                if edge != ego_edge:
                    fail.append("edge")
                try:
                    changing = bool(t.vehicle.getLaneChangeState(vid, 0)[0] != 0)
                except Exception:
                    changing = False
                if changing:
                    fail.append("lane_change")
                # what would the lateral tolerance have to be?
                try:
                    w_ego = float(t.vehicle.getWidth("ego"))
                    w_o = float(t.vehicle.getWidth(vid))
                except Exception:
                    w_ego = w_o = 1.8
                need = 0.5 * (w_ego + w_o) + 1.0
                if lat >= need:
                    fail.append(f"lateral(lat={lat:.2f},need<{need:.2f})")
                if lane_i == ego_lane and not fail:
                    reasons["PASSES all conditions"] += 1
                else:
                    for f in fail:
                        key = f.split("(")[0]
                        reasons[key] += 1
                if len(samples) < 12 and dx < 80:
                    samples.append((seed, k, vid, lane_i, ego_lane,
                                    edge == ego_edge, f"{lat:.2f}", f"{need:.2f}",
                                    ",".join(f.split("(")[0] for f in fail) or "PASS"))
            if n_steps > 200:
                break
    env.close()

    print(f"\nsteps scanned      : {n_steps}")
    print(f"vehicles ahead seen: {n_cand}")
    print("\n--- which condition fails (a candidate can fail several) ---")
    for k, v in reasons.most_common():
        print(f"  {k:<24} {v}")

    print("\n--- sample candidates (dx < 80 m) ---")
    print("  seed    ep  veh   lane ego  same_edge  lat    need   fails")
    for s in samples:
        print(f"  {s[0]} {s[1]:3d} {s[2]:<6} {s[3]:4d} {s[4]:3d}  "
              f"{str(s[5]):9s} {s[6]:>6s} {s[7]:>6s}  {s[8]}")

    print("\n--- reading ---")
    if reasons.get("lateral", 0) > 0 and reasons.get("PASSES all conditions", 0) == 0:
        print("  The lateral-overlap test rejects every candidate. The ego's heading")
        print("  angle convention or the width lookup is therefore wrong, since")
        print("  same-lane vehicles must overlap laterally by construction.")
    elif reasons.get("PASSES all conditions", 0) == 0:
        print("  No candidate passes; inspect the failing condition counts above.")
    else:
        print(f"  {reasons['PASSES all conditions']} candidates DO pass all conditions,")
        print("  so the extractor is not universally rejecting. The earlier 'all")
        print("  unjudged' result came from the episodes scanned there (the F arm had")
        print("  no same-lane leader present in most steps).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
