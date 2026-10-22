#!/usr/bin/env python3
"""
E5 : does a competent policy actually satisfy the safety contract, and does the
planner built on a competent-policy base model beat random?

This is the acceptance test for closing harness defect 3. Two questions, in order:

  Q1 Does IDM / gap-keeping satisfy the contract where the random policy does not?
     If a competent policy cannot satisfy its own safety contract, the contract
     thresholds are wrong and no experiment on top of them is meaningful.

  Q2 Does the section 6.4 planner, built on a base model trained on COMPETENT data,
     outperform the exogenous random policy?
     Defect 3 was: planner worse than random (min_gap 0.13 m vs 1.12 m) because the
     base model had only seen random control. If retraining on competent data fixes
     that ordering, the defect is closed.

Q2 is the load-bearing one. It is also the honest test: nothing here is tuned to
produce a particular answer, and if the ordering does not flip, defect 3 is NOT
closed and must be reported as still open.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_policies import get_policy, policy_params
from e5_safety_contract import contract_summary, evaluate_episode
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import egocentric_geometry

OUT = "/opt/e5/runs/policy_eval"


def rollout_policy(policy, style_name, n_ep, seed0, use_planner=False,
                   wm=None, planner=None):
    """Run episodes under either a fixed policy or the model-driven planner."""
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    eps = []
    H = wm.history if wm is not None else 1
    with torch.no_grad():
        for k in range(n_ep):
            obs = env.reset(episode_seed=seed0 + k, spec_id=style_name)
            geo = []
            acts = []
            if use_planner:
                z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
                z_hist = [z0] * H
                a_hist = [0.0] * H
            while not env.is_done():
                if use_planner:
                    zt = torch.stack(z_hist[-H:])[None]
                    at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None]
                    speed = float(env._ego_state()["speed"])
                    a, _ = planner.plan(zt, at, speed)
                else:
                    row = geo[-1] if geo else None
                    gap = float(row[0]) if row is not None else None
                    rel = float(row[1]) if row is not None else None
                    v = float(row[2]) if row is not None else 0.0
                    a = policy.act(gap, rel, v)
                obs, info = env.step(a)
                g = egocentric_geometry(env, info)
                geo.append(g)
                acts.append(float(a))
                if use_planner:
                    z = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
                    z_hist.append(z)
                    a_hist.append(float(a))
            rec = evaluate_episode(geo)
            rec["action_mean"] = float(np.mean(acts))
            rec["action_std"] = float(np.std(acts))
            eps.append(rec)
    env.close()
    s = contract_summary(eps)
    s["mean_action"] = float(np.mean([e["action_mean"] for e in eps]))
    s["action_std"] = float(np.mean([e["action_std"] for e in eps]))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=70000)
    ap.add_argument("--base-ckpt", default="/opt/e5/runs/bundles/bundle0/wm_base.pt")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=" * 78)
    print("E5  POLICY ACCEPTANCE TEST  (closing harness defect 3)")
    print("=" * 78)
    res = {}

    # ---- Q1: can a competent policy satisfy the contract? -------------------
    print("\n--- Q1: fixed policies under the safety contract ---")
    for style in ("N", "S"):
        for pname in ("random_exogenous", "idm", "gap_keeping"):
            pol = get_policy(pname, seed=args.seed)
            s = rollout_policy(pol, style, args.episodes, args.seed)
            res[f"Q1:{style}:{pname}"] = s
            print(f"  {style} {pname:<18} fail_rate={s['failure_rate']:.3f}  "
                  f"mean_min_gap={s['mean_min_gap_m']:.2f} m  "
                  f"mean_action={s['mean_action']:+.3f}")
        print()

    rnd = res["Q1:N:random_exogenous"]["failure_rate"]
    idm = res["Q1:N:idm"]["failure_rate"]
    idmS = res["Q1:S:idm"]["failure_rate"]
    rndS = res["Q1:S:random_exogenous"]["failure_rate"]
    print(f"  N: random {rnd:.3f} -> IDM {idm:.3f}")
    print(f"  S: random {rndS:.3f} -> IDM {idmS:.3f}")
    q1_ok = (idm < rnd) or (idmS < rndS)
    print(f"  Q1 verdict: competent policy reduces contract violations: {q1_ok}")
    if not q1_ok:
        print("  -> the contract thresholds may be unreachable for a sane controller;")
        print("     thresholds must be revisited before any experiment.")

    # ---- Q2: does a competent-data base model beat random, via the planner? --
    print("\n--- Q2: planner (competent-data base) vs exogenous random ---")
    if not os.path.exists(args.base_ckpt):
        print(f"  base ckpt missing: {args.base_ckpt}")
        print("  -> retrain first: 83-train-bundles.sh with the competent policy")
    else:
        ck = torch.load(args.base_ckpt, map_location="cpu")
        wm = DrivingWorldModel(history=ck["history"])
        wm.load_state_dict(ck["model"])
        wm.predictor.eval()
        wm.readout.freeze()
        planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
        print(f"  using base model: {args.base_ckpt}")
        for style in ("N", "S"):
            s = rollout_policy(None, style, args.episodes, args.seed,
                               use_planner=True, wm=wm, planner=planner)
            res[f"Q2:{style}:planner"] = s
            r = res[f"Q1:{style}:random_exogenous"]
            print(f"  {style} planner  fail_rate={s['failure_rate']:.3f}  "
                  f"mean_min_gap={s['mean_min_gap_m']:.2f} m  "
                  f"mean_action={s['mean_action']:+.3f}")
            print(f"  {style} random   fail_rate={r['failure_rate']:.3f}  "
                  f"mean_min_gap={r['mean_min_gap_m']:.2f} m  "
                  f"mean_action={r['mean_action']:+.3f}")
            better = (s["mean_min_gap_m"] or 0) > (r["mean_min_gap_m"] or 0)
            res[f"Q2:{style}:planner_better_than_random"] = bool(better)
            print(f"  {style} -> planner keeps a larger minimum gap: {better}")
        print()
        q2_ok = all(res.get(f"Q2:{st}:planner_better_than_random", False)
                    for st in ("N", "S"))
        print(f"  Q2 verdict: defect 3 {'CLOSED' if q2_ok else 'STILL OPEN'}")
        res["Q2_closed"] = bool(q2_ok)

    with open(os.path.join(args.out, "policy_acceptance.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(f"\nsaved: {args.out}/policy_acceptance.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
