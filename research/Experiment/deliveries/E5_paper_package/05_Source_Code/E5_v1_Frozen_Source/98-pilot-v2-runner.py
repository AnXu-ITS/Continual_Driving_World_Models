#!/usr/bin/env python3
"""
E5 : variance pilot v2, on the CORRECTED harness.

The v1 pilot's numbers are VOID, for four independent reasons - all of them harness
defects documented in H:\\E5\\env-profile\\HARNESS-DEFECTS.md:

  1. Seed collapse: every episode in every block shared ONE initial-state grid, so
     "12 episodes per block" was pseudo-replication of a single initial condition.
     The v1 variance was therefore OPTIMISTIC, not merely stale.
  2. Contract lane scope: the safety contract counted adjacent-lane vehicles, so its
     "violations" were ordinary overtaking manoeuvres.
  3. No same-lane platoon: the ego had no car-following task at all for most steps.
  4. Planner not wired, base trained on random policy: the world model never
     influenced the trajectory, so F/E/P were BIT-IDENTICAL and the world model was
     worse at driving than random.

This version uses the corrected seed derivation, the same-lane platoon, a base model
trained on competent-policy (IDM) data, and the section 6.4 planner inside the
deployment loop - so the world model genuinely drives the ego and the three methods
can differ.

WHY THE EPISODE COUNT IS SMALL
Section 12.2's proposed scale is a PROPOSAL, and section 12.2 requires it to be frozen
after a variance measurement rather than assumed. A variance estimate needs many
independent UNITS (bundles); an effect estimate needs many episodes per unit. This
pilot is for the former.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import contract_summary, evaluate_episode
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import collect
from verify_ep_lifecycle import Method, evaluate_panel, run_deployment

BUNDLES = "/opt/e5/runs/bundles"
OUT = "/opt/e5/runs/pilot2"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["F", "E", "P"])
    ap.add_argument("--bundle", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--base-seed", type=int, default=30000)
    ap.add_argument("--policy", default="planner",
                    choices=["planner", "random_exogenous"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="pilot2")
    args = ap.parse_args()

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
    planner = (FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
               if args.policy == "planner" else None)
    meth = Method(args.method, wm, base_state)

    # FIXED audit panels, shared by every method/bundle. Rebuilt deterministically in
    # each process so no tensors need shipping between jobs.
    panel_N = collect("N", 4, seed0=90000, policy="idm")
    panel_S = collect("S", 4, seed0=91000, policy="idm")

    rec = {"method": args.method, "bundle": args.bundle, "policy": args.policy,
           "episodes": args.episodes, "device": dev, "base_ckpt": ckpt,
           "base_sha256_prefix": sha256_file(ckpt)[:16]}

    t0 = time.time()
    ep_seed0 = args.base_seed + args.bundle * 1000

    kw = dict(dev=dev, policy=args.policy, planner=planner)

    recN = run_deployment(meth, "N", args.episodes, seed0=ep_seed0, **kw)
    pN0, gN0 = evaluate_panel(wm, panel_N, dev)
    pS0, gS0 = evaluate_panel(wm, panel_S, dev)

    recS = run_deployment(meth, "S", args.episodes, seed0=ep_seed0 + 500, **kw)
    # SECTION 9 RETENTION AUDIT: after S, BEFORE any N_return update.
    pN1, gN1 = evaluate_panel(wm, panel_N, dev)
    pS1, gS1 = evaluate_panel(wm, panel_S, dev)

    recR = run_deployment(meth, "N_return", args.episodes, seed0=ep_seed0 + 900, **kw)
    pN2, gN2 = evaluate_panel(wm, panel_N, dev)
    pS2, gS2 = evaluate_panel(wm, panel_S, dev)

    rec["audit"] = {"N_before": pN0, "N_after_S": pN1, "N_after_R": pN2,
                    "S_before": pS0, "S_after_S": pS1, "S_after_R": pS2,
                    "geo_N_before": gN0, "geo_N_after_S": gN1}
    rec["R_N_pred"] = pN1 - pN0
    rec["R_N_geo"] = gN1 - gN0
    rec["transfer_S_pred"] = pS1 - pS0
    rec["return_N_pred"] = pN2 - pN1
    rec["adapt_calls"] = meth.n_adapt_calls

    for blk, rr in (("N", recN), ("S", recS), ("N_return", recR)):
        # run_deployment returns DEPLOYMENT records (episode, metrics, geometry);
        # contract_summary wants CONTRACT records, so the geometry is re-judged here.
        # Judging from the persisted geometry rather than recomputing means the
        # contract can be re-evaluated from the saved JSON if a threshold changes,
        # without another run.
        contract_eps = [evaluate_episode(r["geometry"]) for r in rr
                        if r.get("geometry") is not None]
        rec["contract_%s" % blk] = contract_summary(contract_eps)
        rec["ep_%s" % blk] = [
            {k: (v if not isinstance(v, np.ndarray) else v.tolist())
             for k, v in r.items() if k != "final_obs"} for r in rr]
    rec["wall_s"] = time.time() - t0

    fn = os.path.join(args.out, "%s_%s_bundle%02d.json"
                      % (args.tag, args.method, args.bundle))
    with open(fn, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print("wrote %s  R_N(pred)=%+.6f  wall=%.0fs" % (fn, rec["R_N_pred"], rec["wall_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
