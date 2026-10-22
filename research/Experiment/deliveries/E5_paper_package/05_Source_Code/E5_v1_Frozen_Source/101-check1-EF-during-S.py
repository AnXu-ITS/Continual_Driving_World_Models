#!/usr/bin/env python3
"""
E5 CHECK 1 : verify that the IMMEDIATE benefit of episodic adaptation during S
deployment is actually measured.

WHY THIS EXISTS
---------------
The user's pre-GO_FORMAL condition 1, verbatim intent:

  the block-boundary E-F = 0 is only a reset-integrity check. Separately confirm,
  from existing preformal pilot records, the E vs F differences in PREDICTION,
  UPDATE and CONTROL during S deployment, so that the immediate benefit of the
  robot episodic adaptation is actually measured. If the corresponding evidence is
  absent, FIX the evaluation interface and re-run the affected preformal; do not GO
  directly to formal.

THE PROBLEM THIS EXPOSED
------------------------
1. `ep_S` records in the preformal pilot hold only `geometry`, `metrics` and
   `final_act`. There is NO prediction measurement and NO update-loss record, so the
   required E-vs-F comparison during S **could not** be made from them.

2. More fundamentally: E resets to the base weights at every episode boundary
   (section 7), so on a block-BOUNDARY audit E == F by construction. That audit
   therefore CANNOT show what episodic adaptation buys. The boundary number is a
   reset-integrity check and nothing more - exactly as the user says.

So the interface is extended with an ONLINE paired probe: at every step of every
deployment episode, the one-step-ahead latent prediction error is evaluated for BOTH
the method's current predictor AND a frozen reference predictor, on the SAME
actually-observed transition. Pairing on identical samples is what makes this a
measurement of adaptation rather than of differing trajectories.

WHAT THIS SCRIPT REPORTS
------------------------
  PREDICTION : online one-step latent MSE, method vs frozen reference
  UPDATE     : number of gradient steps actually taken (adapt_calls)
  CONTROL    : the executed acceleration sequence and its consequences (geometry)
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
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import collect
from verify_ep_lifecycle import Method, run_deployment

BUNDLES = "/opt/e5/runs/bundles"
OUT = "/opt/e5/runs/check1"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--base-seed", type=int, default=40000)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    ckpt = os.path.join(BUNDLES, "bundle%d" % args.bundle, "wm_base.pt")
    ck = torch.load(ckpt, map_location=dev)
    base_state = ck["model"]

    # The FROZEN reference: base weights, never adapted. Held for the whole run so
    # the paired comparison is against a fixed quantity.
    ref = DrivingWorldModel(history=ck["history"]).to(dev)
    ref.load_state_dict(base_state)
    ref.predictor.eval()
    ref.readout.freeze()

    rec = {"bundle": args.bundle, "base_ckpt": ckpt,
           "base_sha256_prefix": sha256_file(ckpt)[:16], "dev": dev,
           "episodes": args.episodes, "methods": {}}

    for meth_name in ("F", "E"):
        wm = DrivingWorldModel(history=ck["history"]).to(dev)
        wm.load_state_dict(base_state)
        wm.predictor.eval()
        wm.readout.freeze()
        planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
        meth = Method(meth_name, wm, base_state)

        t0 = time.time()
        # S block only: this check is about behaviour under the shift.
        rr = run_deployment(meth, "S", args.episodes,
                            seed0=args.base_seed + args.bundle * 1000,
                            dev=dev, policy="planner", planner=planner,
                            ref_model=ref, probe=True)
        wall = time.time() - t0

        em = [e["online_pred_err_method"] for e in rr if e["online_pred_err_method"] is not None]
        er = [e["online_pred_err_ref"] for e in rr if e["online_pred_err_ref"] is not None]
        ed = [e["online_pred_err_delta"] for e in rr if e["online_pred_err_delta"] is not None]
        acts = [e["final_act"] for e in rr]
        geos = [e["geometry"] for e in rr]
        dists = [e["metrics"]["distance"] for e in rr]
        # action-sequence divergence between the two methods is what "control
        # difference" means: identical seeds, so identical initial states
        rec["methods"][meth_name] = {
            "online_pred_err_method": float(np.mean(em)) if em else None,
            "online_pred_err_ref": float(np.mean(er)) if er else None,
            "online_pred_err_delta": float(np.mean(ed)) if ed else None,
            "online_n_steps": int(sum(e["online_n"] for e in rr)),
            "adapt_calls": int(meth.n_adapt_calls),
            "action_mean": float(np.mean([a.mean() for a in acts])),
            "action_std": float(np.mean([a.std() for a in acts])),
            "distance_mean": float(np.mean(dists)),
            "gap_mean": float(np.mean([g[:, 0].mean() for g in geos])),
            "wall_s": wall,
        }
        # persist the raw action and geometry traces so the control comparison can be
        # recomputed independently rather than taken on trust
        rec["methods"][meth_name]["_act_traces"] = [
            np.asarray(a, dtype=float).round(6).tolist() for a in acts]
        rec["methods"][meth_name]["_gap_traces"] = [
            np.asarray(g[:, 0], dtype=float).round(6).tolist() for g in geos]
        print(f"  {meth_name}: adapt_calls={meth.n_adapt_calls} "
              f"online_delta={rec['methods'][meth_name]['online_pred_err_delta']} "
              f"({wall:.0f}s)")

    # ---- the three comparisons ---------------------------------------------
    Fm, Em = rec["methods"]["F"], rec["methods"]["E"]
    print("\n--- CHECK 1 RESULTS ---")
    print("\nPREDICTION (online one-step latent MSE, paired on identical transitions)")
    print(f"  F (frozen)   : {Fm['online_pred_err_method']:.6f}")
    print(f"  E (episodic) : {Em['online_pred_err_method']:.6f}")
    print(f"  frozen ref   : F {Fm['online_pred_err_ref']:.6f}  "
          f"E {Em['online_pred_err_ref']:.6f}")
    print(f"  E delta vs ref: {Em['online_pred_err_delta']:+.6f}  "
          f"(negative = adaptation improved prediction)")
    print(f"  F delta vs ref: {Fm['online_pred_err_delta']:+.6f}  "
          f"(must be ~0; F never adapts)")

    print("\nUPDATE")
    print(f"  F adapt_calls = {Fm['adapt_calls']}   E adapt_calls = {Em['adapt_calls']}")
    print(f"  E online steps probed = {Em['online_n_steps']}")

    print("\nCONTROL (identical episode seeds, so identical initial states)")
    print(f"  F action mean={Fm['action_mean']:+.4f} std={Fm['action_std']:.4f} "
          f"distance={Fm['distance_mean']:.2f} gap={Fm['gap_mean']:.2f}")
    print(f"  E action mean={Em['action_mean']:+.4f} std={Em['action_std']:.4f} "
          f"distance={Em['distance_mean']:.2f} gap={Em['gap_mean']:.2f}")
    # per-episode action-sequence divergence: same seeds => directly comparable
    n = min(len(Fm["_act_traces"]), len(Em["_act_traces"]))
    divs = []
    for i in range(n):
        aF = np.asarray(Fm["_act_traces"][i], dtype=float)
        aE = np.asarray(Em["_act_traces"][i], dtype=float)
        L = min(len(aF), len(aE))
        if L:
            divs.append(float(np.abs(aF[:L] - aE[:L]).mean()))
    rec["control_action_divergence_per_episode"] = divs
    rec["control_action_divergence_mean"] = float(np.mean(divs)) if divs else None
    print(f"  per-episode mean |a_E - a_F| = "
          f"{[round(d, 4) for d in divs]}")
    print(f"  mean over episodes = {rec['control_action_divergence_mean']}")

    # ---- verdict -----------------------------------------------------------
    pred_ok = (Fm["online_pred_err_delta"] is not None
               and abs(Fm["online_pred_err_delta"]) < 1e-9)
    update_ok = (Fm["adapt_calls"] == 0 and Em["adapt_calls"] > 0)
    ctrl_ok = rec["control_action_divergence_mean"] is not None and \
        rec["control_action_divergence_mean"] > 1e-9
    rec["verdict"] = {"prediction_measured": bool(Em["online_pred_err_delta"] is not None),
                      "F_reference_is_frozen": bool(pred_ok),
                      "update_differs": bool(update_ok),
                      "control_differs": bool(ctrl_ok)}
    print("\n--- VERDICT ---")
    print(f"  prediction measured during S        : {rec['verdict']['prediction_measured']}")
    print(f"  F's probe matches its frozen ref    : {pred_ok}  (sanity: F never adapts)")
    print(f"  UPDATE differs (0 vs >0 steps)      : {update_ok}")
    print(f"  CONTROL differs (actions diverge)   : {ctrl_ok}")
    allok = all(rec["verdict"].values())
    print(f"\n  CHECK 1 {'PASS' if allok else 'FAIL'}: the immediate benefit of episodic")
    print(f"  adaptation during S deployment is {'now' if allok else 'NOT'} measured.")

    with open(os.path.join(args.out, "check1_bundle%02d.json" % args.bundle), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {args.out}/check1_bundle{args.bundle:02d}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
