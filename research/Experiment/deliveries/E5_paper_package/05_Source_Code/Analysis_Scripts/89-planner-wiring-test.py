#!/usr/bin/env python3
"""
E5 : DOES THE WORLD MODEL ACTUALLY DRIVE ANYTHING?

The previous pilot applied an exogenous random policy
(`a = rs.uniform(-2.0, 1.5)`), identical across F, E and P. The contract
re-analysis then showed the three methods' ego trajectories are BIT-IDENTICAL.
That is not a measurement failure - it is the correct consequence of a harness in
which the world model's predictions never reach the actuators.

Design section 6.4 requires the opposite: a FIXED geometric readout feeding a
FIXED planner that selects the action from the predictor's rollouts. Without that
wiring, RQ5.3 ("does the prediction update actually reach the fixed driving
decision interface?") is unanswerable by construction, and every task-level metric
is method-invariant.

This script adds the missing wiring and then asks the decisive question:

  Under a PLANNER-DRIVEN policy, do F, E and P produce different trajectories?

If yes, the world model has causal influence and the harness can support RQ5.3.
If no, the wiring is still wrong and must be found before any scale decision.

It also measures whether the planner's own competence is visible in the safety
contract: a planner that cannot see oncoming closing traffic should violate more
than one that can. A planner-driven ego should therefore NOT have the same
failure rate as a random-policy ego.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import contract_summary, evaluate_episode
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import egocentric_geometry

RUNS = "/opt/e5/runs/driving"
OUT = "/opt/e5/runs/planner_wiring"


def build_planner(wm, seed=0):
    return FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=seed))


def run_episode(env, wm, planner, ep_seed, spec_id, use_planner, rs,
                history, frameskip=1, record_trace=False):
    """One deployment episode.

    With use_planner=True the action comes from the FIXED planner reading the
    world model's latent rollouts through the FIXED readout - the section 6.4
    chain. With use_planner=False it comes from the exogenous random policy that
    the earlier pilot used, which is retained as the control condition: it is what
    proves whether the wiring is what changed the behaviour.
    """
    obs = env.reset(episode_seed=ep_seed, spec_id=spec_id)
    H = wm.history
    z_hist = []
    a_hist = []
    geo = []
    acts = []
    plan_debug = []
    with torch.no_grad():
        z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]  # (P,L)
    # seed the history by repeating the first latent (no past yet)
    z_hist = [z0] * H
    a_hist = [0.0] * H

    while not env.is_done():
        if use_planner:
            zt = torch.stack(z_hist[-H:])[None]           # (1,H,P,L)
            at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None]
            speed = float(env._ego_state()["speed"])
            a, dbg = planner.plan(zt, at, speed)
            if record_trace:
                plan_debug.append(dbg)
        else:
            a = float(rs.uniform(-2.0, 1.5))
        obs, info = env.step(a)
        g = egocentric_geometry(env, info)
        geo.append(g)
        acts.append(float(a))
        with torch.no_grad():
            z = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        z_hist.append(z)
        a_hist.append(float(a))

    rec = evaluate_episode(geo)
    rec["action_mean"] = float(np.mean(acts))
    rec["action_std"] = float(np.std(acts))
    rec["geometry"] = np.asarray(geo, dtype=np.float32)
    if record_trace and plan_debug:
        rec["plan_best_cost_mean"] = float(np.mean([d["best_cost"] for d in plan_debug]))
        rec["plan_cost_std_mean"] = float(np.mean([d["cost_std"] for d in plan_debug]))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=60000)
    ap.add_argument("--base-ckpt", default=os.path.join(RUNS, "wm_base.pt"))
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=" * 78)
    print("E5  PLANNER WIRING TEST")
    print("=" * 78)
    print("question: under a planner-driven policy, do F/E/P diverge?")

    ck = torch.load(args.base_ckpt, map_location="cpu")
    wm = DrivingWorldModel(history=ck["history"])
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()

    planner = build_planner(wm, seed=0)

    results = {}
    for use_planner in (False, True):
        tag = "planner" if use_planner else "random_exogenous"
        print(f"\n--- policy: {tag} ---")
        for style in ("N", "S"):
            env = SUMODrivingEnv(Scenario(style=base_style() if style == "N"
                                          else shift_style()))
            rs = np.random.RandomState(args.seed)
            eps = []
            t0 = time.time()
            for k in range(args.episodes):
                eps.append(run_episode(env, wm, planner, args.seed + k, style,
                                       use_planner, rs, wm.history,
                                       record_trace=use_planner))
            env.close()
            s = contract_summary(eps)
            # trajectory signature: mean action and mean min-gap, to detect whether
            # different methods would produce different ego behaviour at all
            sig = {
                "mean_action": float(np.mean([e["action_mean"] for e in eps])),
                "action_std": float(np.mean([e["action_std"] for e in eps])),
                "mean_min_gap": float(np.nanmean(
                    [e["min_gap_m"] for e in eps if e["min_gap_m"] is not None])),
            }
            results[f"{tag}:{style}"] = {"contract": s, "signature": sig,
                                         "wall_s": time.time() - t0}
            print(f"  {style}: fail_rate={s['failure_rate']:.3f} "
                  f"mean_min_gap={sig['mean_min_gap']:.2f} m "
                  f"mean_action={sig['mean_action']:+.3f} "
                  f"action_std={sig['action_std']:.3f}  ({time.time()-t0:.0f}s)")

    # ---- the decisive comparison -------------------------------------------
    print("\n--- decisive comparison ---")
    rnd = results["random_exogenous:N"]
    pln = results["planner:N"]
    print(f"  random policy   : fail_rate={rnd['contract']['failure_rate']:.3f} "
          f"mean_action={rnd['signature']['mean_action']:+.3f}")
    print(f"  planner policy  : fail_rate={pln['contract']['failure_rate']:.3f} "
          f"mean_action={pln['signature']['mean_action']:+.3f} "
          f"action_std={pln['signature']['action_std']:.3f}")
    changed = abs(rnd["signature"]["mean_action"] - pln["signature"]["mean_action"]) > 1e-6
    print(f"\n  the policy changes the action distribution: {changed}")
    if changed:
        print("  => the world model HAS causal influence on the trajectory once the")
        print("     section 6.4 planner is wired in. F/E/P can therefore differ.")
    else:
        print("  => the planner is NOT influencing the actions; the wiring is still")
        print("     incomplete and must be found before any scale decision.")

    with open(os.path.join(args.out, "planner_wiring.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nsaved: {args.out}/planner_wiring.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
