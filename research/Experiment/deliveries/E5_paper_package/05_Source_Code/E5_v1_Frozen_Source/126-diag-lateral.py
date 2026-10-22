#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (C) : locate the same-lane platoon by LATERAL GEOMETRY, and fix the
unreliable lane-change test.

Two problems were found in the first version of the fixed extractor:

  1. `getLaneChangeState(vid, 0)` reported a non-zero state for 629 of 633 vehicles
     ahead, i.e. essentially every vehicle. A signal that is true ~99% of the time
     carries no information, so using it as a hard comparability gate suppressed EVERY
     reading (720/720 "not judged"). It is dropped as a gate.

  2. Because everything was gated out, the question "where is the same-lane platoon?"
     was never actually answered. The lateral offset is the honest signal, so this
     prints the lateral offset of every vehicle with its lane index and TraCI's own
     leader lookup, and identifies which vehicles are genuinely in the ego's path.

This is a measurement, not a fix-and-hope: it reads the numbers first.
"""
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import (LANE_WIDTH, Scenario, SUMODrivingEnv, shift_style)
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig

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
    print("E5 DIAGNOSTIC (C) : where is the same-lane platoon?")
    print("=" * 78)
    print(f"LANE_WIDTH = {LANE_WIDTH} m\n")

    lane_stats = Counter()
    lc_states = Counter()
    lat_by_lane = {}
    traci_leader_seen = 0
    traci_leader_samples = []
    n_steps = 0

    for k in range(3):
        seed = 720500 + k
        obs = env.reset(episode_seed=seed, spec_id="S")
        H = wm.history
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                         device=dev))[0]
        z_hist = [z0] * H
        a_hist = [0.0] * H
        for step_i in range(25):
            if env.is_done():
                break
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
            ego_len = float(t.vehicle.getLength("ego"))
            lead = t.vehicle.getLeader("ego")
            if lead is not None:
                traci_leader_seen += 1
                if len(traci_leader_samples) < 10:
                    lv = lead[0]
                    lx, ly = t.vehicle.getPosition(lv)
                    traci_leader_samples.append(
                        (seed, step_i, lv, float(lead[1]),
                         int(t.vehicle.getLaneIndex(lv)), ego_lane,
                         round(float(ly - ey), 2),
                         round(float(lx - ex), 2)))
            for vid in t.vehicle.getIDList():
                if vid == "ego":
                    continue
                x, y = t.vehicle.getPosition(vid)
                dx = float(x) - ex
                if dx <= 0:
                    continue
                lane_i = int(t.vehicle.getLaneIndex(vid))
                length = float(t.vehicle.getLength(vid))
                lat = abs(float(y) - ey)
                lane_stats[f"lane_i={lane_i} (ego={ego_lane})"] += 1
                lat_by_lane.setdefault(lane_i, []).append(lat)
                try:
                    st = t.vehicle.getLaneChangeState(vid, 0)
                    lc_states[str(st)] += 1
                except Exception as e:
                    lc_states["EXC:" + type(e).__name__] += 1
                # centre gap and bumper clearance for records
                if lane_i == ego_lane:
                    pass
            if step_i >= 24:
                pass

    env.close()
    print(f"steps scanned: {n_steps}")
    print(f"TraCI getLeader('ego') returned a leader on {traci_leader_seen} of "
          f"{n_steps} steps")
    print("\n--- vehicles ahead by lane index ---")
    for k_, v in lane_stats.most_common(8):
        print(f"  {k_:<22} {v}")
    print("\n--- mean |lateral offset| by lane index ---")
    for li in sorted(lat_by_lane):
        a = np.asarray(lat_by_lane[li])
        print(f"  lane_i={li}: n={len(a):4d}  mean_lat={a.mean():6.2f} m  "
              f"min={a.min():6.2f}  p05={np.percentile(a,5):6.2f}")
    print("\n--- distinct getLaneChangeState values ---")
    for k_, v in lc_states.most_common(8):
        print(f"  {k_:<28} {v}")
    print("\n--- TraCI's OWN leader (SUMO's car-following notion) ---")
    if traci_leader_samples:
        print("  seed    step  leader  traci_gap  leader_lane  ego_lane  dlat   dx")
        for s in traci_leader_samples:
            print(f"  {s[0]} {s[1]:4d}  {s[2]:<7} {s[3]:8.2f}  {s[4]:10d} "
                  f"{s[5]:8d}  {s[6]:5.2f} {s[7]:6.1f}")
    else:
        print("  TraCI reported NO leader for the ego at any scanned step.")

    print("\n--- reading ---")
    if traci_leader_seen == 0:
        print("  TraCI itself reports no leader. That is independent evidence the ego")
        print("  genuinely has no car-following constraint in these episodes, so the")
        print("  'no leader' readings are CORRECT ABSENCE rather than over-rejection.")
    else:
        print("  TraCI DOES report leaders, and the table above shows their lane index")
        print("  and lateral offset, which is the ground truth the extractor must match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
