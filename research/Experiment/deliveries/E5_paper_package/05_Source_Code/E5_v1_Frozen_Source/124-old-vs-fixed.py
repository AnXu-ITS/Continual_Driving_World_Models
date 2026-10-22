#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (C) comparison : OLD vs FIXED geometry on real trajectories.

Runs the SAME deterministic episodes as the stored formal F record and extracts geometry
BOTH ways at every step:

  OLD   : `train_base_wm.egocentric_geometry`  - centre-to-centre, nearest same-lane by
          lane index only, no identity, 60.0 sentinel for "no leader"
  FIXED : `e5_geometry_fixed`                  - bumper clearance, same edge + lateral
          overlap, leader id carried, None for absence

Because the F arm never adapts, the trajectory is bit-reproducible (proved by
121-validate-replay.py: 12/12 episodes matched the stored record with max|dgap| = 0).
So any difference between OLD and FIXED here is attributable to the EXTRACTION, not to
trajectory divergence.

Reports:
  * how often the two disagree on whether there is a leader at all,
  * how often the old "closing speed" exceeds what any vehicle could do, and how often
    that is cured by identity continuity,
  * the bumper-vs-centre offset on real data,
  * the contract verdict under each extraction, using the UNCHANGED frozen thresholds.

Reads /opt/e5/runs/formal1 read-only; writes only to /opt/e5/runs/diag_geom.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_geometry_fixed import closing_speed, contract_verdict, to_step
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import egocentric_geometry

OUT = "/opt/e5/runs/diag_geom"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
DT = 0.5
MAX_PLAUSIBLE = 35.0


def run(style_name, seeds, dev):
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))

    out = []
    for s in seeds:
        obs = env.reset(episode_seed=s, spec_id=style_name)
        H = wm.history
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                         device=dev))[0]
        z_hist = [z0] * H
        a_hist = [0.0] * H
        old_rows, new_steps = [], []
        while not env.is_done():
            with torch.no_grad():
                zt = torch.stack(z_hist[-H:])[None]
                at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None].to(dev)
                a, _ = planner.plan(zt, at, float(env._ego_state()["speed"]))
            obs, info = env.step(a)
            old_rows.append([float(x) for x in egocentric_geometry(env, info)])
            new_steps.append(to_step(env, info))
            with torch.no_grad():
                z_new = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                                device=dev))[0]
            z_hist.append(z_new)
            a_hist.append(float(info["action"]))
        out.append({"seed": s, "old": old_rows, "new": new_steps})
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="S")
    ap.add_argument("--bundle", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    off = {"N": 0, "S": 500, "N_return": 900}[args.block]
    seeds = [700000 + 1000 * args.bundle + off + k for k in range(args.episodes)]

    print("=" * 78)
    print("E5 DIAGNOSTIC (C) : OLD vs FIXED geometry on real trajectories")
    print("=" * 78)
    print(f"F arm, bundle{args.bundle} {args.block}, seeds {seeds[0]}..{seeds[-1]}")
    print(f"F never adapts, so the trajectory is bit-reproducible and any difference")
    print(f"below is attributable to the EXTRACTION, not to trajectory divergence.")
    print(f"frozen thresholds unchanged: GAP_MIN={GAP_MIN_M} m, TTC_MIN={TTC_MIN_S} s\n")

    res = run(args.block, seeds, dev)

    tot_steps = 0
    leader_disagree = 0
    old_impossible = 0
    new_impossible = 0
    old_max_close = 0.0
    new_max_close = 0.0
    cured = 0
    old_viol_steps = 0
    new_viol_steps = 0
    new_unjudged = 0
    offsets = []

    for r in res:
        old = np.asarray(r["old"], float)
        new = r["new"]
        n = len(new)
        tot_steps += n
        # leader presence disagreement (old uses 60.0 sentinel)
        for i in range(n):
            old_has = old[i, 0] < 59.99
            new_has = new[i].leader_id is not None
            if old_has != new_has:
                leader_disagree += 1
            # The offset is only meaningful where BOTH extractors actually saw a
            # leader. Comparing the OLD sentinel 60.0 against a genuine far leader
            # produces a meaningless large number, so leader-presence agreement is
            # required first.
            if old_has and new_has and new[i].bumpers_m is not None:
                offsets.append(old[i, 0] - new[i].bumpers_m)
        # closing speeds
        for i in range(1, n):
            oc = -(old[i, 0] - old[i - 1, 0]) / DT     # old style: negative dgap/DT
            nc = closing_speed(new[i - 1], new[i], DT)
            if abs(oc) > MAX_PLAUSIBLE:
                old_impossible += 1
                if nc is None or abs(nc) <= MAX_PLAUSIBLE:
                    cured += 1
                old_max_close = max(old_max_close, abs(oc))
            if nc is not None:
                new_max_close = max(new_max_close, abs(nc))
            if abs(nc) > MAX_PLAUSIBLE if nc is not None else False:
                new_impossible += 1
        # contract verdicts
        for i in range(n):
            # old style: centre gap vs frozen threshold
            if old[i, 0] < 59.99 and old[i, 0] < GAP_MIN_M:
                old_viol_steps += 1
            v = contract_verdict(new[i])
            if not v["judged"]:
                new_unjudged += 1
            elif v["violate"]:
                new_viol_steps += 1

    print("--- leader presence ---")
    print(f"  steps where OLD and FIXED disagree on whether a leader exists: "
          f"{leader_disagree}/{tot_steps} ({100*leader_disagree/tot_steps:.1f}%)")
    print(f"  (OLD encodes absence as the sentinel 60.0, which is indistinguishable")
    print(f"   from a genuine 60 m gap; FIXED returns None)")

    print("\n--- centre-to-centre vs bumper clearance (real data) ---")
    if offsets:
        o = np.asarray(offsets)
        print(f"  comparable steps: {len(o)}")
        print(f"  OLD centre distance MINUS FIXED bumper clearance: "
              f"mean={o.mean():.3f} m  min={o.min():.3f}  max={o.max():.3f}")
        print(f"  Expected value is half the sum of the two vehicle lengths, i.e. about")
        print(f"  (5.0 + 5.0)/2 = 5.0 m for the vehicles in this scenario.")
        print(f"  => the OLD gap OVERSTATES true clearance by about {o.mean():.2f} m, so")
        print(f"     every OLD comparison against an {GAP_MIN_M} m threshold was biased")
        print(f"     toward reporting SAFE by that amount.")
    else:
        print("  no steps where both extractors saw a leader; offset not estimable")

    print("\n--- closing-speed plausibility ---")
    print(f"  OLD steps with implied closing > {MAX_PLAUSIBLE} m/s : {old_impossible} "
          f"(max {old_max_close:.1f} m/s)")
    print(f"  FIXED steps with implied closing > {MAX_PLAUSIBLE} m/s: {new_impossible} "
          f"(max {new_max_close:.1f} m/s)")
    print(f"  of the OLD impossible steps, {cured} are cured by identity continuity")
    if old_impossible:
        print(f"  => {100*cured/old_impossible:.1f}% of the impossible readings were "
              f"artefacts of differencing across a leader change")

    print("\n--- contract verdicts (UNCHANGED frozen thresholds) ---")
    print(f"  OLD  : {old_viol_steps} below-threshold steps "
          f"(comparing CENTRE distance to {GAP_MIN_M} m)")
    print(f"  FIXED: {new_viol_steps} violating steps "
          f"(comparing BUMPER clearance to {GAP_MIN_M} m)")
    print(f"  FIXED: {new_unjudged} steps NOT JUDGED (no leader / not comparable)")
    print(f"  The unjudged count is the point: the original silently treated those")
    print(f"  steps as compliant, which is how it produced both false positives and")
    print(f"  false negatives.")

    rec = {"block": args.block, "bundle": args.bundle, "seeds": seeds,
           "n_steps": tot_steps,
           "leader_presence_disagreement_steps": leader_disagree,
           "centre_minus_bumper_mean_m": float(np.mean(offsets)) if offsets else None,
           "old_impossible_closing_steps": old_impossible,
           "old_max_implied_closing_ms": old_max_close,
           "fixed_impossible_closing_steps": new_impossible,
           "fixed_max_implied_closing_ms": new_max_close,
           "cured_by_identity_continuity": cured,
           "old_below_threshold_steps": old_viol_steps,
           "fixed_violating_steps": new_viol_steps,
           "fixed_unjudged_steps": new_unjudged,
           "thresholds_unchanged": {"gap_min_m": GAP_MIN_M, "ttc_min_s": TTC_MIN_S},
           "note": ("F arm only; trajectory bit-reproducible so differences are "
                    "attributable to extraction, not divergence")}
    p = os.path.join(args.out, f"old_vs_fixed_b{args.bundle}_{args.block}.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
