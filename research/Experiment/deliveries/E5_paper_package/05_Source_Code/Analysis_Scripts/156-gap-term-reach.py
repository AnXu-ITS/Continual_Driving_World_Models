#!/usr/bin/env python3
"""
E5 v2 : the gap readout's accuracy in the region the PLANNER actually uses.

WHY THIS REFRAMES THE PREVIOUS RESULT
The gap readout's global mean|err| is 42.62 m, which is worse than a constant predictor's
34.78 m and much worse than a speed-binned predictor's 27.34 m. Taken alone that looks like
a clear failure.

But the planner does not consume the clearance as a quantity to be estimated well on
average. It consumes it through ONE nonlinearity:

    + gap_penalty * relu(gap_knee - gap_pred)        with gap_knee = 3.0 m

This term is ZERO for every prediction at or above 3 m and linear below it. So the readout's
global error is largely irrelevant to the decision; what matters is:

  Q1  does the readout ever predict below the knee, which would inject a spurious 40-per-metre
      braking incentive where none exists?
  Q2  in the observed data, is the true clearance ever near the knee at all?

Q2 matters because if every observed clearance is far above 3 m, the penalty is dormant by
construction and the readout's error in that region cannot be exercised.

This separates "the readout is inaccurate" from "the readout's inaccuracy reaches the
decision", which are different claims and must not be conflated.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import TARGET_NAMES
from e5_planner_v2 import V2PlannerConfig
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/v2_dev"
CKPT = os.path.join(OUT, "wm_v2_base_96.pt")
HOLD = os.path.join(OUT, "episodes_holdN_24.pt")
TRAIN = os.path.join(OUT, "episodes_trainN_96.pt")


def gather(wm, eps, H):
    P, L = [], []
    with torch.no_grad():
        for e in eps:
            obs = torch.tensor(e["bev"], dtype=torch.float32)
            act = torch.tensor(e["action"], dtype=torch.float32)
            geo = torch.tensor(e["geometry"], dtype=torch.float32)
            msk = torch.tensor(e["geometry_mask"], dtype=torch.float32)
            z = wm.encoder(obs)
            zs = torch.stack([z[i - H:i] for i in range(H, len(z))])
            as_ = torch.stack([act[i - H:i] for i in range(H, len(act))])
            g = wm.readout(wm.predictor(zs, as_))
            m = msk[H:, 0] > 0.5
            if m.any():
                P.append(g[m, 0].numpy())
                L.append(geo[H:, 0][m].numpy())
    return np.concatenate(P), np.concatenate(L)


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    ck = torch.load(CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.eval()
    H = ck["history"]
    cfg = V2PlannerConfig()

    print("=" * 78)
    print("E5 v2 : does the gap readout's error reach the planner's decision?")
    print("=" * 78)
    print(f"gap knee = {cfg.gap_knee} m, gap penalty = {cfg.gap_penalty}/m below it\n")

    for tag, path in (("held-out", HOLD), ("train", TRAIN)):
        eps = torch.load(path)
        P, L = gather(wm, eps, H)
        print(f"--- {tag} ({len(L)} observations with a leader) ---")

        # Q2: is the true clearance ever near the knee?
        print(f"  TRUE clearance: min={L.min():.2f}  p01={np.percentile(L,1):.2f}  "
              f"p05={np.percentile(L,5):.2f}")
        n_true_below = int((L < cfg.gap_knee).sum())
        n_true_near = int((L < 3 * cfg.gap_knee).sum())
        print(f"  true clearance below the knee ({cfg.gap_knee} m): {n_true_below}"
              f"/{len(L)}")
        print(f"  true clearance below 3x knee ({3*cfg.gap_knee} m): {n_true_near}"
              f"/{len(L)}")
        if np.percentile(L, 1) > 3 * cfg.gap_knee:
            print(f"  => even the 1st percentile is {np.percentile(L,1):.1f} m, far above")
            print(f"     the knee: the penalty is DORMANT by construction in this data,")
            print(f"     so the readout's error in that region cannot be exercised.")

        # Q1: does the readout inject a spurious penalty?
        print(f"  PREDICTED clearance: min={P.min():.2f}  "
              f"p01={np.percentile(P,1):.2f}")
        n_pred_below = int((P < cfg.gap_knee).sum())
        print(f"  predicted clearance below the knee: {n_pred_below}/{len(P)}")
        if n_pred_below:
            spurious = cfg.gap_penalty * np.maximum(0.0, cfg.gap_knee - P[P < cfg.gap_knee])
            print(f"    spurious penalty injected: mean={spurious.mean():.2f} "
                  f"max={spurious.max():.2f}")
        else:
            print(f"    no spurious penalty: the readout never predicts below the knee")

        # the penalty term's actual reach
        pen = cfg.gap_penalty * np.maximum(0.0, cfg.gap_knee - P)
        print(f"  penalty as the planner computes it: mean={pen.mean():.2f} "
              f"max={pen.max():.2f}")
        print(f"  penalty as it WOULD be with true clearance: "
              f"{float((cfg.gap_penalty*np.maximum(0.0, cfg.gap_knee-L)).mean()):.2f}")

        # classification-style summary at a few thresholds
        print(f"  usefulness at thresholds (does the readout separate near from far?):")
        for thr in (30.0, 50.0, 80.0):
            true_pos = float(((L < thr) & (P < thr)).sum())
            n_t = int((L < thr).sum())
            n_p = int((P < thr).sum())
            print(f"    clearance < {thr:5.1f} m: true {n_t:4d}, predicted {n_p:4d}, "
                  f"agreement {true_pos:.0f}")
        print()

    print("--- reading ---")
    eps = torch.load(HOLD)
    P, L = gather(wm, eps, H)
    dormant = bool(np.percentile(L, 1) > 3 * cfg.gap_knee)
    spurious = int((P < cfg.gap_knee).sum())
    if dormant and spurious == 0:
        print("  The gap penalty is DORMANT in this data: the 1st percentile of true")
        print("  clearance is far above the knee, and the readout never predicts below it")
        print("  either. So the readout's 42.6 m global error does NOT reach the planner's")
        print("  gap term at all - that term is identically zero in every observed state.")
        print()
        print("  This is a substantive finding for E5: the section 6.1 safety term in the")
        print("  planner's cost is inactive under the current scenario, so the planner is")
        print("  effectively a speed-tracking controller with a comfort penalty. Any")
        print("  safety-flavoured claim about the decision chain is therefore vacuous as")
        print("  the scenario currently stands.")
        verdict = ("gap penalty is dormant; the readout's gap error does not reach the "
                   "decision, and the planner's safety term is inactive")
    else:
        print(f"  The gap term is NOT dormant: {spurious} predicted values fall below the")
        print(f"  knee, so the readout's error DOES reach the decision.")
        verdict = "gap error reaches the decision"

    rec = {"gap_knee": cfg.gap_knee, "gap_penalty": cfg.gap_penalty,
           "true_p01": float(np.percentile(L, 1)), "true_min": float(L.min()),
           "n_true_below_knee": int((L < cfg.gap_knee).sum()),
           "pred_min": float(P.min()), "n_pred_below_knee": spurious,
           "dormant": dormant, "verdict": verdict,
           "note": ("global gap MAE is 42.6 m but the planner consumes the clearance only "
                    "through relu(knee - gap); that term is identically zero here"),
           "scope": "diagnostic; no threshold, weight, range or scenario changed"}
    with open(os.path.join(OUT, "gap_term_reach.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nVERDICT: {verdict}")
    print(f"\nsaved: {OUT}/gap_term_reach.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
