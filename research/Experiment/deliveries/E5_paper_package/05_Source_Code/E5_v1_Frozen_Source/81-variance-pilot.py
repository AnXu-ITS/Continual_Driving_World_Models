#!/usr/bin/env python3
"""
E5 : variance pilot for the section 12.2 scale freeze.

WHY THIS EXISTS
---------------
Design section 12.2 proposes 5 seed bundles x 3 blocks x 20 episodes = 900
deployment episodes. That is a PROPOSAL. The design document itself says the
scale must be frozen after a variance measurement, never assumed. Freezing it
without measuring would mean either an underpowered study or wasted compute, and
neither is recoverable after the fact.

WHAT IT MEASURES
----------------
For each method (F/E/P), each seed bundle and each block, it records:
  * the online deployment metrics per episode (distance, collisions, ...)
  * the FROZEN independent audit readout on a fixed N panel and a fixed S panel,
    taken immediately after the block and BEFORE any next-block update
The retention quantity of interest is  R_N = audit_N(after S) - audit_N(before S)
and the transfer quantity is the within-S change in audit_S.

DESIGN DECISIONS THAT MATTER
  * The same episode seeds are used for every method, so effects can be PAIRED
    per episode. Unpaired comparison would inflate the variance by exactly the
    episode-to-episode spread that pairing removes.
  * Audit panels are FIXED and shared across all methods/seeds/blocks. Section
    10.2 requires a frozen independent audit, and a per-method panel would make
    the numbers incomparable.
  * Audit evaluation runs under torch.no_grad() and never calls finetune, so it
    cannot contaminate the thing it measures.
  * Design section 12.1: N_return uses FRESH episodes drawn from the same
    distribution as N, never the same episode seeds replayed.

This script runs ONE (method, bundle, ...) job and writes a JSON of raw
per-episode and per-block records. Aggregation and power analysis are done
separately so the raw data survives any change of analysis.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from e5_world_model import DrivingWorldModel
from train_base_wm import collect, egocentric_geometry
from verify_ep_lifecycle import Method, evaluate_panel, run_deployment

RUNS = "/opt/e5/runs/driving"
OUT = "/opt/e5/runs/pilot"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["F", "E", "P"])
    ap.add_argument("--bundle", type=int, required=True, help="seed bundle index")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--base-seed", type=int, default=20000,
                    help="episode seeds are base + bundle*1000 + k, shared by all methods")
    ap.add_argument("--ckpt", default=os.path.join(RUNS, "wm_base.pt"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="pilot")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    ck = torch.load(args.ckpt, map_location=dev)
    base_state = ck["model"]

    def fresh_wm():
        m = DrivingWorldModel(history=ck["history"]).to(dev)
        m.load_state_dict(base_state)
        m.predictor.eval()
        m.readout.freeze()
        return m

    # ---- FIXED audit panels, shared across every job -----------------------
    # Deterministic seeds so each process rebuilds an IDENTICAL panel. Building
    # them independently in each process avoids shipping tensors between jobs.
    panel_N = collect("N", 4, seed0=90000)
    panel_S = collect("S", 4, seed0=91000)

    wm = fresh_wm()
    meth = Method(args.method, wm, base_state)

    ep_seed0 = args.base_seed + args.bundle * 1000
    rec = {"method": args.method, "bundle": args.bundle,
           "episodes": args.episodes, "ep_seed0": ep_seed0, "device": dev}

    t0 = time.time()

    # ---- block N -----------------------------------------------------------
    recN = run_deployment(meth, "N", args.episodes, seed0=ep_seed0, dev=dev)
    pN_before, gN_before = evaluate_panel(wm, panel_N, dev)
    pS_before, gS_before = evaluate_panel(wm, panel_S, dev)

    # ---- block S -----------------------------------------------------------
    s_seed0 = ep_seed0 + 500          # fresh draws, different seeds
    recS = run_deployment(meth, "S", args.episodes, seed0=s_seed0, dev=dev)
    # SECTION 9 RETENTION AUDIT: after S, BEFORE any N_return update.
    pN_afterS, gN_afterS = evaluate_panel(wm, panel_N, dev)
    pS_afterS, gS_afterS = evaluate_panel(wm, panel_S, dev)

    # ---- block N_return ----------------------------------------------------
    r_seed0 = ep_seed0 + 900          # fresh draws again (section 12.1)
    recR = run_deployment(meth, "N_return", args.episodes, seed0=r_seed0, dev=dev)
    pN_afterR, gN_afterR = evaluate_panel(wm, panel_N, dev)
    pS_afterR, gS_afterR = evaluate_panel(wm, panel_S, dev)

    rec["audit"] = {
        "N_before_S": {"pred": pN_before, "geo": gN_before},
        "S_before_S": {"pred": pS_before, "geo": gS_before},
        "N_after_S": {"pred": pN_afterS, "geo": gN_afterS},
        "S_after_S": {"pred": pS_afterS, "geo": gS_afterS},
        "N_after_Nreturn": {"pred": pN_afterR, "geo": gN_afterR},
        "S_after_Nreturn": {"pred": pS_afterR, "geo": gS_afterR},
    }
    rec["R_N_pred"] = pN_afterS - pN_before
    rec["R_N_geo"] = gN_afterS - gN_before
    rec["transfer_S_pred"] = pS_afterS - pS_before
    rec["return_N_pred"] = pN_afterR - pN_afterS
    rec["adapt_calls"] = meth.n_adapt_calls

    # Per-episode deployment metrics AND the per-step geometry rows.
    #
    # The geometry is persisted deliberately: it is exactly the input the safety
    # contract of section 6.1 consumes, so storing it means the contract (and any
    # later threshold change) can be evaluated on FROZEN raw data rather than
    # requiring a re-run. The first version of this pilot stored only aggregate
    # metrics, and that omission meant the contract could not be assessed without
    # re-running - a concrete lesson about what "raw data" has to include.
    for blk, rr in (("N", recN), ("S", recS), ("N_return", recR)):
        rec["ep_%s" % blk] = [
            {"episode": r["episode"], "episode_seed": r["episode_seed"],
             "geometry": [[float(x) for x in row] for row in r.get("geometry", [])],
             **{k: float(v) for k, v in r["metrics"].items()}}
            for r in rr
        ]
    rec["wall_s"] = time.time() - t0

    fn = os.path.join(args.out, "%s_%s_bundle%02d.json" % (args.tag, args.method, args.bundle))
    with open(fn, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print("wrote %s   R_N(pred)=%+.6f  wall=%.0fs" % (fn, rec["R_N_pred"], rec["wall_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
