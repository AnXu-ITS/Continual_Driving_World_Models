#!/usr/bin/env python3
"""
E5 : variance pilot v2, on the CORRECTED harness.

The v1 pilot's numbers are void, for four independent reasons:

  1. Defect 5 (seed collapse): every episode in every block shared one initial-state
     grid, so "12 episodes per block" was pseudo-replication. The v1 variance was
     therefore OPTIMISTIC, not merely stale.
  2. Defect 7 (contract lane scope): the contract counted adjacent-lane vehicles, so
     its "violations" were overtaking manoeuvres.
  3. Defect 4/6 (no same-lane platoon): the ego had no car-following task at all for
     most steps.
  4. Defect 2/3 (planner not wired; base trained on random policy): the world model
     never influenced the trajectory, so F/E/P were bit-identical.

This version uses the corrected seed derivation, the same-lane platoon, a base model
trained on competent-policy data, and the section 6.4 planner in the deployment loop -
so the world model genuinely drives the ego and the three methods can differ.

DESIGN NOTES THAT MATTER
  * The same episode seeds are used for every method, so effects are PAIRED per
    episode. Pairing is what the section 13 bundle-level analysis assumes; it was
    vacuous in v1 because the seeds did not change the grid.
  * Audit panels are FIXED and shared. The audit runs under torch.no_grad() and never
    calls finetune, so it cannot contaminate what it measures (section 10.2).
  * N_return uses FRESH seeds, as section 12.1 requires - which only became true
    after the defect-5 fix.
  * The safety contract is evaluated from the recorded per-step geometry, so a
    threshold change never requires a re-run.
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
from verify_ep_lifecycle import Method, evaluate_panel

OUT = "/opt/e5/runs/pilot2"
BUNDLES = "/opt/e5/runs/bundles"


def deploy_block(meth, wm, planner, style_name, n_ep, seed0, dev):
    """Run one deployment block with the world model IN the control loop."""
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    H = wm.history
    recs = []
    for k in range(n_ep):
        ep_seed = seed0 + k
        obs = env.reset(episode_seed=ep_seed, spec_id=style_name)
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32).to(dev))[0]
        z_hist = [z0] * H
        a_hist = [0.0] * H
        geo, acts = [], []
        while not env.is_done():
            with torch.no_grad():
                zt = torch.stack(z_hist[-H:])[None].to(dev)
                at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None].to(dev)
                speed = float(env._ego_state()["speed"])
                a, _ = planner.plan(zt, at, speed)
                obs, info = env.step(a)
                g = egocentric_geometry(env, info)
                geo.append(g)
                acts.append(float(a))
                z = wm.encoder(torch.tensor(obs[None], dtype=torch.float32).to(dev))[0]
            z_hist.append(z)
            a_hist.append(float(a))
            # --- the adaptation the method prescribes -----------------------
            if meth.name != "F" and len(z_hist) > H:
                zb = torch.stack(z_hist[-(H + 1):-1])[None]
                ab = torch.tensor(a_hist[-(H + 1):-1], dtype=torch.float32)[None].to(dev)
                tb = torch.stack(z_hist[-H:])[None]
                meth.adapt(zb, ab, tb)
        m = env.episode_metrics(info)
        rec = evaluate_episode(geo)
        rec.update({"episode": k, "episode_seed": ep_seed, "block": style_name,
                    "metrics": m, "action_mean": float(np.mean(acts)),
                    "action_std": float(np.std(acts)),
                    "geometry": np.asarray(geo, dtype=np.float32)})
        recs.append(rec)
        meth.episode_end()
    env.close()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["F", "E", "P"])
    ap.add_argument("--bundle", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--base-seed", type=int, default=30000)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="pilot2")
    args = ap.parse_args()

    # pin threads: several jobs run in parallel and BLAS oversubscription was
    # measurably slowing the v1 pilot
    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    ckpt = os.path.join(BUNDLES, "bundle%d" % args.bundle, "wm_base.pt")
    ck = torch.load(ckpt, map_location=dev)
    base_state = ck["model"]

    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(base_state)
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    meth = Method(args.method, wm, base_state)

    # FIXED audit panels, rebuilt deterministically in each process so no tensors
    # need shipping between jobs. Panels are the same for every method/bundle.
    from train_base_wm import collect
    panel_N = collect("N", 4, seed0=90000, policy="idm")
    panel_S = collect("S", 4, seed0=91000, policy="idm")

    rec = {"method": args.method, "bundle": args.bundle,
           "episodes": args.episodes, "device": dev, "base_ckpt": ckpt,
           "base_sha256_prefix": None}
    import hashlib
    h = hashlib.sha256()
    with open(ckpt, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    rec["base_sha256_prefix"] = h.hexdigest()[:16]

    t0 = time.time()
    ep_seed0 = args.base_seed + args.bundle * 1000

    recN = deploy_block(meth, wm, planner, "N", args.episodes, ep_seed0, dev)
    pN0, gN0 = evaluate_panel(wm, panel_N, dev)
    pS0, gS0 = evaluate_panel(wm, panel_S, dev)

    recS = deploy_block(meth, wm, planner, "S", args.episodes, ep_seed0 + 500, dev)
    # SECTION 9 RETENTION AUDIT: after S, BEFORE any N_return update
    pN1, gN1 = evaluate_panel(wm, panel_N, dev)
    pS1, gS1 = evaluate_panel(wm, panel_S, dev)

    recR = deploy_block(meth, wm, planner, "N_return", args.episodes,
                        ep_seed0 + 900, dev)
    pN2, gN2 = evaluate_panel(wm, panel_N, dev)
    pS2, gS2 = evaluate_panel(wm, panel_S, dev)

    rec["audit"] = {"N_before": pN0, "N_after_S": pN1, "N_after_R": pN2,
                    "S_before": pS0, "S_after_S": pS1, "S_after_R": pS2,
                    "geo_N_before": gN0, "geo_N_after_S": gN1,
                    "geo_S_before": gS0, "geo_S_after_S": gS1}
    rec["R_N_pred"] = pN1 - pN0
    rec["R_N_geo"] = gN1 - gN0
    rec["transfer_S_pred"] = pS1 - pS0
    rec["return_N_pred"] = pN2 - pN1
    rec["adapt_calls"] = meth.n_adapt_calls

    for blk, rr in (("N", recN), ("S", recS), ("N_return", recR)):
        rec["ep_%s" % blk] = [
            {k: (v if not isinstance(v, np.ndarray) else v.tolist())
             for k, v in r.items()} for r in rr]
        rec["contract_%s" % blk] = contract_summary(rr)
    rec["wall_s"] = time.time() - t0

    fn = os.path.join(args.out, "%s_%s_bundle%02d.json" % (args.tag, args.method, args.bundle))
    with open(fn, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print("wrote %s  R_N(pred)=%+.6f  wall=%.0fs" % (fn, rec["R_N_pred"], rec["wall_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
