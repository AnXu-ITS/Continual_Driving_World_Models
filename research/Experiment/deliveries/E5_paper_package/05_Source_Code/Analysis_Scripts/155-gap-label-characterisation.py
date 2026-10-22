#!/usr/bin/env python3
"""
E5 v2 : characterise the bumper-gap label - is 43.6 m error a defect or a property?

WHY
The v2 readout's held-out error on `bumper_gap_m` is 43.61 m, against observed clearances
spanning 13-373 m. The held-out/train ratio of 0.858 says the model is UNDERFITTING, so
more data is not the fix. But "underfitting" does not say WHY, and three very different
causes need different responses:

  C1  The label is intrinsically hard: the clearance is dominated by a long tail (a leader
      300 m ahead), so the mean absolute error is large even for a model that predicts the
      conditional mean well. Then the error is a reporting artefact of averaging over a
      heavy-tailed quantity, and the median or a bucketed error is the honest summary.

  C2  The label has high CONDITIONAL variance: the same latent can precede very different
      clearances (because the leader identity and the surrounding traffic vary), so no
      deterministic regressor can do better. Then the achievable error is bounded by the
      noise floor, and comparing against that floor is the only meaningful test.

  C3  The model genuinely fails: the error is far above the achievable floor, i.e. the
      readout is not capturing information that IS present in the latent.

The discriminating measurement is the NOISE FLOOR: the error of the best constant predictor
(predict the mean) and of the conditional mean estimated from the data. If the readout is at
or below that floor it is not failing; if it is far above, it is.

WHAT THIS MEASURES
  * the label distribution, including how much of the mean absolute error the tail carries;
  * the achievable floor: mean-absolute-deviation from the global mean, and from a
    state-conditioned mean;
  * the readout's error against that floor, per quantile bucket, so the tail is visible
    rather than averaged away.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import TARGET_NAMES
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/v2_dev"
CKPT = os.path.join(OUT, "wm_v2_base_96.pt")
HOLD = os.path.join(OUT, "episodes_holdN_24.pt")


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    ck = torch.load(CKPT, map_location=dev)
    ho = torch.load(HOLD)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.eval()
    H = ck["history"]

    print("=" * 78)
    print("E5 v2 : is the 43.6 m gap error a defect or a property of the label?")
    print("=" * 78)

    # gather predictions and labels on the held-out set, mask-aware
    preds, labels, ego_speeds = [], [], []
    with torch.no_grad():
        for e in ho:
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
                preds.append(g[m, 0].numpy())
                labels.append(geo[H:, 0][m].numpy())
                ego_speeds.append(geo[H:, 2][m].numpy())
    P = np.concatenate(preds)
    L = np.concatenate(labels)
    V = np.concatenate(ego_speeds)
    err = np.abs(P - L)
    print(f"\nheld-out observations with a leader: {len(L)}")

    # ---- label distribution ---------------------------------------------
    print("\n--- label distribution (bumper clearance, m) ---")
    for q in (0, 5, 25, 50, 75, 95, 99, 100):
        print(f"  p{q:<3} = {np.percentile(L, q):8.2f}")
    print(f"  mean = {L.mean():.2f}   sd = {L.std():.2f}")
    print(f"  fraction of labels above 150 m: {float((L > 150).mean()):.3f}")

    # ---- error, and the tail's contribution ------------------------------
    print("\n--- error decomposition ---")
    print(f"  mean|err| (all)      = {err.mean():8.3f} m")
    print(f"  median|err|          = {np.median(err):8.3f} m")
    hi = L > 150
    print(f"  mean|err| where label >150 m : {err[hi].mean():8.3f} m "
          f"(n={int(hi.sum())}, {100*hi.mean():.1f}% of samples)")
    print(f"  mean|err| where label <=150 m: {err[~hi].mean():8.3f} m "
          f"(n={int((~hi).sum())})")
    contrib = err[hi].sum() / err.sum()
    print(f"  share of TOTAL absolute error contributed by labels >150 m: "
          f"{100*contrib:.1f}%")

    # ---- achievable floors ----------------------------------------------
    print("\n--- achievable error floors (what a deterministic regressor can do) ---")
    mad_global = float(np.abs(L - L.mean()).mean())
    print(f"  best CONSTANT predictor (global mean {L.mean():.2f} m): "
          f"mean|err| = {mad_global:.3f} m")
    # state-conditioned floor: bin by ego speed and use the bin mean
    bins = np.digitize(V, np.percentile(V, [20, 40, 60, 80]))
    pred_bin = np.zeros_like(L)
    for b in np.unique(bins):
        m = bins == b
        pred_bin[m] = L[m].mean()
    mad_bin = float(np.abs(L - pred_bin).mean())
    print(f"  best SPEED-BINNED predictor ({len(np.unique(bins))} bins): "
          f"mean|err| = {mad_bin:.3f} m")
    # leader-distance-conditioned floor using the PREVIOUS gap as a predictor
    print(f"  (a previous-gap predictor is not available here: the held-out arrays keep "
          f"only the observed step)")

    print("\n--- readout vs the floors ---")
    print(f"  readout mean|err|      = {err.mean():.3f} m")
    print(f"  global-mean floor      = {mad_global:.3f} m")
    print(f"  speed-binned floor     = {mad_bin:.3f} m")
    print(f"  readout / global floor = {err.mean()/mad_global:.3f}")
    print(f"  readout / binned floor = {err.mean()/mad_bin:.3f}")

    print("\n--- error by label quantile bucket ---")
    qs = np.percentile(L, [0, 20, 40, 60, 80, 100])
    print(f"  {'bucket (m)':<22} {'n':>6} {'mean label':>11} {'mean|err|':>11} "
          f"{'mean pred':>11}")
    for i in range(len(qs) - 1):
        m = (L >= qs[i]) & (L <= qs[i + 1])
        if m.sum() == 0:
            continue
        print(f"  [{qs[i]:7.1f},{qs[i+1]:7.1f}]   {int(m.sum()):>6} "
              f"{L[m].mean():>11.2f} {err[m].mean():>11.2f} {P[m].mean():>11.2f}")

    print("\n--- reading ---")
    ratio = err.mean() / max(1e-9, mad_global)
    if ratio <= 1.05:
        print(f"  The readout is at or below the global-mean floor ({ratio:.3f}), so the")
        print(f"  43.6 m figure is NOT a modelling failure: the label is heavy-tailed and a")
        print(f"  mean-absolute-error summary over it is dominated by cases where a leader is")
        print(f"  300 m away. The honest summary is the median error and a bucketed table.")
        verdict = "C1 - heavy-tailed label; error summary is misleading"
    elif err.mean() < 0.5 * float(L.std()):
        print(f"  The readout beats the constant floor ({ratio:.3f}) and explains a")
        print(f"  meaningful share of the label variance, but does not reach the binned")
        print(f"  floor. This is genuine underfitting with informative structure remaining.")
        verdict = "C3 (partial) - genuine underfitting, information remains"
    else:
        print(f"  The readout is far above the floors ({ratio:.3f}), so it is failing to")
        print(f"  capture information that is available.")
        verdict = "C3 - genuine modelling failure"
    print(f"\n  VERDICT: {verdict}")

    rec = {"n": int(len(L)), "label_mean": float(L.mean()), "label_sd": float(L.std()),
           "err_mean": float(err.mean()), "err_median": float(np.median(err)),
           "tail_frac": float(hi.mean()),
           "err_tail": float(err[hi].mean()) if hi.any() else None,
           "err_body": float(err[~hi].mean()) if (~hi).any() else None,
           "tail_error_share": float(contrib),
           "floor_global_mean": mad_global, "floor_speed_binned": mad_bin,
           "ratio_to_global_floor": float(ratio),
           "ratio_to_binned_floor": float(err.mean() / mad_bin),
           "verdict": verdict}
    with open(os.path.join(OUT, "gap_label_characterisation.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/gap_label_characterisation.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
