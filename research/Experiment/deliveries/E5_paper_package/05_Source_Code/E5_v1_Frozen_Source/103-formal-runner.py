#!/usr/bin/env python3
"""
E5 FORMAL RUNNER (formal-1).

One job = one (method, bundle) cell of the formal matrix. Executes the N -> S ->
N_return sequence, taking the section 9 retention audit AFTER S and BEFORE any
N_return update, and persisting everything needed for independent recomputation.

FROZEN PROTOCOL (see H:\\E5\\env-profile\\FORMAL-PROTOCOL.md):
  bundles           : 0..22  (23, per user decision)
  blocks            : N / S / N_return
  episodes per block: 12
  base weights      : /opt/e5/runs/bundles/bundle0/wm_base.pt (FIXED for all formal
                      bundles; the bundle index varies the EPISODE DRAW, not the M0)
  episode seeds     : 700000 + 1000*bundle + {0, 500, 900}
  primary metric    : R_N_pred on the fixed N audit panel, paired at bundle level

WHY THE BASE WEIGHTS ARE FIXED
The user's scale decision was derived from the preformal pilot, in which the
bundle-to-bundle spread came from the EPISODE DRAWS at a fixed M0. Holding the M0
fixed reproduces exactly the design whose variance was measured, so the 23-bundle
derivation transfers. Varying the M0 as well would introduce a second variance
component that was never measured and would invalidate the sample-size calculation.

The bundle index therefore still defines an independent statistical unit: it selects
an independent set of episode draws, and the section 13 pairing is on those draws.

Raw outputs persisted per episode so any analysis can be redone without a re-run:
  geometry (per step), actions (per step), metrics, online probe (optional),
  contract outcome (derived from geometry).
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

BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
OUT = "/opt/e5/runs/formal1"
TAG = "formal1"
SEED_BASE = 700000
SEED_STRIDE = 1000
BLOCK_OFFSET = {"N": 0, "S": 500, "N_return": 900}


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
    ap.add_argument("--probe", action="store_true",
                    help="also run the online paired prediction probe")
    ap.add_argument("--tag", default=None,
                    help="output filename prefix; defaults to the --out directory "
                         "name so the launcher's tag and the written filename can "
                         "never disagree")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    # The tag defaults to the output directory's basename. An earlier version
    # hardcoded TAG="formal1", so the probe overlay wrote formal1_*.json into the
    # probe directory while its launcher looked for probe_*.json and reported 0/46
    # complete even though 46 cells had actually succeeded. Deriving the tag from
    # the destination removes that whole class of mismatch.
    tag = args.tag or os.path.basename(os.path.normpath(args.out)) or TAG

    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    ck = torch.load(BASE_CKPT, map_location=dev)
    base_state = ck["model"]

    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(base_state)
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    meth = Method(args.method, wm, base_state)

    # frozen reference for the online probe (same base weights, never adapted)
    ref = None
    if args.probe:
        ref = DrivingWorldModel(history=ck["history"]).to(dev)
        ref.load_state_dict(base_state)
        ref.predictor.eval()
        ref.readout.freeze()

    # FIXED audit panels, shared by every cell. Rebuilt deterministically per process.
    panel_N = collect("N", 4, seed0=90000, policy="idm")
    panel_S = collect("S", 4, seed0=91000, policy="idm")

    b = args.bundle
    rec = {"tag": tag, "protocol": "formal-1", "method": args.method,
           "bundle": b, "episodes_per_block": args.episodes, "device": dev,
           "base_ckpt": BASE_CKPT, "base_sha256_prefix": sha256_file(BASE_CKPT)[:16],
           "seed_base": SEED_BASE, "seed_stride": SEED_STRIDE,
           "block_offset": BLOCK_OFFSET, "probe_enabled": bool(args.probe)}

    kw = dict(dev=dev, policy="planner", planner=planner,
              ref_model=ref, probe=bool(args.probe))
    t0 = time.time()

    def block_seed(blk):
        return SEED_BASE + SEED_STRIDE * b + BLOCK_OFFSET[blk]

    recN = run_deployment(meth, "N", args.episodes, seed0=block_seed("N"), **kw)
    pN0, gN0 = evaluate_panel(wm, panel_N, dev)
    pS0, gS0 = evaluate_panel(wm, panel_S, dev)

    recS = run_deployment(meth, "S", args.episodes, seed0=block_seed("S"), **kw)
    # SECTION 9 RETENTION AUDIT: after S, BEFORE any N_return update.
    pN1, gN1 = evaluate_panel(wm, panel_N, dev)
    pS1, gS1 = evaluate_panel(wm, panel_S, dev)

    recR = run_deployment(meth, "N_return", args.episodes,
                          seed0=block_seed("N_return"), **kw)
    pN2, gN2 = evaluate_panel(wm, panel_N, dev)
    pS2, gS2 = evaluate_panel(wm, panel_S, dev)

    rec["audit"] = {
        "N_before": pN0, "N_after_S": pN1, "N_after_R": pN2,
        "S_before": pS0, "S_after_S": pS1, "S_after_R": pS2,
        "geo_N_before": gN0, "geo_N_after_S": gN1, "geo_N_after_R": gN2,
        "geo_S_before": gS0, "geo_S_after_S": gS1, "geo_S_after_R": gS2,
    }
    rec["R_N_pred"] = pN1 - pN0            # PRIMARY (post-S retention, pre-N_return)
    rec["R_N_geo"] = gN1 - gN0
    rec["transfer_S_pred"] = pS1 - pS0
    rec["return_N_pred"] = pN2 - pN1
    rec["adapt_calls"] = meth.n_adapt_calls

    for blk, rr in (("N", recN), ("S", recS), ("N_return", recR)):
        contract_eps = [evaluate_episode(r["geometry"]) for r in rr
                        if r.get("geometry") is not None]
        rec["contract_%s" % blk] = contract_summary(contract_eps)
        rec["ep_%s" % blk] = [
            {k: (v if not isinstance(v, np.ndarray) else v.tolist())
             for k, v in r.items() if k != "final_obs"} for r in rr]
    rec["wall_s"] = time.time() - t0

    fn = os.path.join(args.out, "%s_%s_bundle%02d.json" % (tag, args.method, b))
    tmp = fn + ".part"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    os.replace(tmp, fn)                    # atomic: a killed job cannot leave a stub
    print("wrote %s  R_N(pred)=%+.6f  adapt=%d  wall=%.0fs"
          % (fn, rec["R_N_pred"], rec["adapt_calls"], rec["wall_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
