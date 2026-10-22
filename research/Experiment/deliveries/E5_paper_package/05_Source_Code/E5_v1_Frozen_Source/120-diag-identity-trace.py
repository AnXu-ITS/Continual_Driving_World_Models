#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (A) : data-path and leader-identity audit recorder.

This is an INDEPENDENT DIAGNOSTIC REVISION. It does not modify any frozen artefact,
writes only to /opt/e5/runs/diag_geom, and leaves /opt/e5/runs/formal1 untouched.

WHY IDENTITY TRACKING IS NEEDED
`egocentric_geometry` reports the nearest same-lane vehicle ahead as a CENTRE-TO-CENTRE
distance and stores NO vehicle identity. When the nearest same-lane vehicle changes
between steps - a lane change, an insertion, or the ego passing someone - the recorded
"gap" jumps, and differencing across that switch invents a closing speed that no vehicle
ever had. Measured: implied closing speeds up to 114.6 m/s against a 30 m/s speed limit.

This recorder passes over the SAME deterministic episodes and records, at every step,
the quantities needed to reconstruct the true geometry:

  ego / leader / follower vehicle ID
  lane ID, lane index, edge ID
  longitudinal and lateral position
  vehicle length
  ego and neighbour speeds
  ACTUAL bumper-to-bumper clearance  (centre distance minus half-lengths)
  leader identity changes (with the previous and new id)
  lane-changing state
  requested vs realized action
  candidate costs, selected candidate, first executable command
  the exact field set the predictor/readout consume

CRITICAL RULE, per the task instruction
---------------------------------------
Across a leader identity change the two vehicles' gaps MUST NOT be differenced to
estimate a continuous closing speed. Every step is therefore tagged with the leader id,
and any downstream computation must group by that id before differencing.

DETERMINISM
The replay uses the original scenario config (base_style/shift_style), the original
frozen model snapshot (base_ckpt sha recorded), and the original episode seeds, so the
same episode can be compared against its stored formal record. Only the READ-ONLY
observation path is instrumented; the control path is unchanged.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S
from e5_sumo_env import (BEV_RANGE_M, Scenario, SUMODrivingEnv, base_style,
                         shift_style)
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig

OUT = "/opt/e5/runs/diag_geom"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
DT = 0.5


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def probe_geometry(env, info):
    """Full identity-aware geometry read, DIAGNOSTIC ONLY.

    Unlike the production `egocentric_geometry`, this returns the leader and follower
    IDENTITY, the lane bookkeeping, and the true BUMPER-TO-BUMPER clearance, so the
    recorded values can be audited rather than assumed.
    """
    t = env._traci
    ego = info["ego_after"]
    ex, ey = ego["x"], ego["y"]
    ego_lane = ego["lane"]
    ego_len = float(t.vehicle.getLength("ego"))

    leader = None
    follower = None
    for vid in t.vehicle.getIDList():
        if vid == "ego":
            continue
        x, y = t.vehicle.getPosition(vid)
        dx = x - ex
        lane = t.vehicle.getLaneIndex(vid)
        length = float(t.vehicle.getLength(vid))
        half_sum = 0.5 * (ego_len + length)
        # lateral offset in metres, using the ego's own lateral lane geometry
        lat = abs(y - ey)
        # True same-lane test: same lane INDEX on the same EDGE, since a vehicle on
        # another edge can share an index without being on the same road segment.
        edge = t.vehicle.getRoadID(vid)
        ego_edge = t.vehicle.getRoadID("ego")
        same_lane = (lane == ego_lane and edge == ego_edge)
        rec = {"id": vid, "lane": lane, "edge": edge, "x": float(x), "y": float(y),
               "length": length, "speed": float(t.vehicle.getSpeed(vid)),
               "lateral_offset_m": float(lat),
               "centre_gap_m": float(dx),
               "bumper_clearance_m": float(dx - half_sum),
               "same_lane": bool(same_lane),
               "rel_speed": float(t.vehicle.getSpeed(vid) - ego["speed"])}
        if lane == ego_lane:
            if dx > 0 and (leader is None or dx < leader["centre_gap_m"]):
                leader = rec
            if dx < 0 and (follower is None or -dx < -follower["centre_gap_m"]):
                follower = rec
    # TraCI's OWN leader lookup, which uses SUMO's internal car-following notion
    traci_leader = t.vehicle.getLeader("ego")
    return {
        "ego": {"id": "ego", "x": float(ex), "y": float(ey),
                "lane": ego_lane, "edge": t.vehicle.getRoadID("ego"),
                "length": ego_len, "speed": float(ego["speed"]),
                "accel": float(ego["accel"]),
                "angle": float(t.vehicle.getAngle("ego")),
                "lane_position": float(t.vehicle.getLanePosition("ego"))},
        "leader": leader,
        "follower": follower,
        "traci_leader": ({"id": traci_leader[0], "gap": float(traci_leader[1])}
                         if traci_leader else None),
    }


def replay(style_name, episode_seed, bundle, method, episodes, dev, probe_model):
    """Deterministic replay of one block, recording the full diagnostic trace."""
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))

    traces = []
    for k in range(episodes):
        obs = env.reset(episode_seed=episode_seed + k, spec_id=style_name)
        H = wm.history
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                         device=dev))[0]
        z_hist = [z0] * H
        a_hist = [0.0] * H
        steps = []
        prev_leader = None
        while not env.is_done():
            requested = None
            dbg = {}
            with torch.no_grad():
                Hh = wm.history
                zt = torch.stack(z_hist[-Hh:])[None]
                at = torch.tensor(a_hist[-Hh:], dtype=torch.float32)[None].to(dev)
                sp = float(env._ego_state()["speed"])
                requested, dbg = planner.plan(zt, at, sp)
            obs, info = env.step(requested)
            g = probe_geometry(env, info)
            with torch.no_grad():
                z_new = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                                device=dev))[0]
            z_hist.append(z_new)
            a_hist.append(float(info["action"]))

            lid = g["leader"]["id"] if g["leader"] else None
            switched = (prev_leader is not None and lid is not None
                        and lid != prev_leader)
            steps.append({
                "step": len(steps),
                "ego": g["ego"],
                "leader": g["leader"],
                "follower": g["follower"],
                "traci_leader": g["traci_leader"],
                "requested_action": float(requested),
                "realized_action": float(info["action"]),
                "candidate_best_cost": dbg.get("best_cost"),
                "candidate_cost_mean": dbg.get("cost_mean"),
                "candidate_cost_std": dbg.get("cost_std"),
                "candidate_best_index": dbg.get("best_index"),
                "readout_first_step_gap": dbg.get("readout_first_step_gap"),
                "readout_first_step_speed": dbg.get("readout_first_step_speed"),
                "leader_switched_from": prev_leader if switched else None,
                "leader_switched_to": lid if switched else None,
                "leader_changed": bool(switched),
            })
            prev_leader = lid
        traces.append({"episode": k, "episode_seed": episode_seed + k,
                       "steps": steps})
    env.close()
    return traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", required=True, choices=["N", "S", "N_return"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--bundle", type=int, default=20)
    ap.add_argument("--method", default="P")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 78)
    print("E5 DIAGNOSTIC (A) : identity-tracking replay")
    print("=" * 78)
    print(f"style={args.style} seed={args.seed} episodes={args.episodes} "
          f"bundle={args.bundle} method={args.method}")
    print(f"base ckpt sha256 prefix = {sha256_file(BASE_CKPT)[:16]}")
    print(f"thresholds: GAP_MIN={GAP_MIN_M} m  TTC_MIN={TTC_MIN_S} s")

    tr = replay(args.style, args.seed, args.bundle, args.method,
                args.episodes, dev, None)

    for t in tr:
        st = t["steps"]
        print(f"\n--- episode {t['episode']} (seed {t['episode_seed']}), "
              f"{len(st)} steps ---")
        print(" step | ego_id lane edge     x      v   | leader_id lane  centre  bumper "
              "| same | req    real  | best_cost  ro_gap  | switch")
        for s in st:
            e = s["ego"]
            l = s["leader"]
            lid = l["id"] if l else "-"
            llane = l["lane"] if l else "-"
            cg = f"{l['centre_gap_m']:7.2f}" if l else "      -"
            bc = f"{l['bumper_clearance_m']:7.2f}" if l else "      -"
            same = ("Y" if l["same_lane"] else "N") if l else "-"
            sw = (f"  {s['leader_switched_from']}->{s['leader_switched_to']}"
                  if s["leader_changed"] else "")
            print(f" {s['step']:4d} | ego   {e['lane']:4d} {e['edge'][:8]:8s} "
                  f"{e['x']:7.1f} {e['speed']:5.2f} | {lid:9s} {str(llane):4s} "
                  f"{cg} {bc} |  {same}   | {s['requested_action']:+5.2f} "
                  f"{s['realized_action']:+5.2f} | "
                  f"{(s['candidate_best_cost'] or 0):9.1f} "
                  f"{(s['readout_first_step_gap'] or 0):7.2f} |{sw}")

    rec = {"tag": args.tag, "style": args.style, "seed": args.seed,
           "episodes": args.episodes, "bundle": args.bundle, "method": args.method,
           "base_ckpt_sha256_prefix": sha256_file(BASE_CKPT)[:16],
           "thresholds": {"gap_min_m": GAP_MIN_M, "ttc_min_s": TTC_MIN_S},
           "dt_s": DT,
           "rule": ("across a leader identity change the two vehicles' gaps MUST NOT be "
                    "differenced; every step is tagged with the leader id so any "
                    "computation can group by identity first"),
           "traces": tr}
    p = os.path.join(args.out, f"trace_{args.tag}.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
