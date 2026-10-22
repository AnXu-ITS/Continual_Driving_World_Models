#!/usr/bin/env python3
"""
E5 v2 : retrain on 4x the data and report HELD-OUT accuracy.

WHY THIS RUN EXISTS
Round 2's readout was trained on 24 episodes and every accuracy figure reported so far
was measured on that SAME training set, so none of it was held-out evidence. The gap MAE
of 46.95 m in particular motivated the "is the readout just undertrained?" question, and
that cannot be answered without a disjoint evaluation set.

This run therefore:
  * trains on 96 episodes (4x);
  * evaluates on 24 episodes drawn from DISJOINT seeds (5000..5023 vs 1000..1095), used
    only here and never in training;
  * reports both training and held-out error per target, mask-aware, so the gap error is
    not diluted by steps with no leader;
  * re-measures the action response, including whether the braking-side non-monotonicity
    that survived the label correction persists with more data.

If held-out error is close to training error the model is underfitting and more capacity or
epochs would not help much; if held-out error is much worse it was overfitting and more data
is the right fix.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import TARGET_NAMES
from e5_world_model import DrivingWorldModel, train_base

OUT = "/opt/e5/runs/v2_dev"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"


def masked_metrics(wm, eps, dev):
    wm.predictor.eval()
    wm.readout.eval()
    H = wm.history
    errs = {n: [] for n in TARGET_NAMES}
    with torch.no_grad():
        for e in eps:
            obs = torch.tensor(e["bev"], dtype=torch.float32, device=dev)
            act = torch.tensor(e["action"], dtype=torch.float32, device=dev)
            geo = torch.tensor(e["geometry"], dtype=torch.float32, device=dev)
            msk = torch.tensor(e["geometry_mask"], dtype=torch.float32, device=dev)
            z = wm.encoder(obs)
            zs = torch.stack([z[i - H:i] for i in range(H, len(z))])
            as_ = torch.stack([act[i - H:i] for i in range(H, len(act))])
            tgt = torch.stack([geo[i] for i in range(H, len(geo))])
            mskw = torch.stack([msk[i] for i in range(H, len(msk))])
            pred = wm.predictor(zs, as_)
            g = wm.readout(pred)
            for i, n in enumerate(TARGET_NAMES):
                m = mskw[:, i] > 0.5
                if m.any():
                    errs[n].append(float((g[m, i] - tgt[m, i]).abs().mean()))
    return {n: (float(np.mean(v)) if v else None) for n, v in errs.items()}


def action_response(wm, dev, n_grid=141):
    wm.predictor.eval()
    wm.readout.eval()
    H = wm.history
    torch.manual_seed(3)
    with torch.no_grad():
        z0 = wm.encoder(torch.rand(1, 5, 224, 224))
    zh = z0[0][None].repeat(1, H, 1, 1).contiguous()
    grid = np.linspace(-4.5, 2.6, n_grid)
    sp = []
    for a in grid:
        ah = torch.zeros(1, H)
        ah[0, -1] = float(a)
        with torch.no_grad():
            g = wm.readout(wm.predictor(zh, ah))
        sp.append(float(g[0, 2]))
    sp = np.asarray(sp)
    d = np.gradient(sp, grid)
    amin = float(grid[int(np.argmin(sp))])
    reg = {"braking [-4.5,-2.0]": (grid >= -4.5) & (grid <= -2.0),
           "mild    [-1.0, 0.0]": (grid >= -1.0) & (grid <= 0.0),
           "accel   [ 0.0,+2.6]": (grid >= 0.0) & (grid <= 2.6)}
    return {"min_at_action": amin, "min_speed": float(sp.min()),
            "speed_at_-4.5": float(sp[0]),
            "speed_at_0": float(sp[int(np.argmin(np.abs(grid)))]),
            "speed_at_+2.6": float(sp[-1]),
            "local_slopes": {k: float(d[m].mean()) for k, m in reg.items()},
            "range": float(sp.max() - sp.min())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(OUT, "episodes_trainN_96.pt"))
    ap.add_argument("--hold", default=os.path.join(OUT, "episodes_holdN_24.pt"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"

    tr = torch.load(args.train)
    ho = torch.load(args.hold)
    print("=" * 78)
    print("E5 v2 : retrain on 4x data, report HELD-OUT accuracy")
    print("=" * 78)
    print(f"train episodes: {len(tr)}   held-out episodes: {len(ho)} (disjoint seeds)")
    print(f"train seeds {tr[0]['episode_seed']}..{tr[-1]['episode_seed']}   "
          f"held-out seeds {ho[0]['episode_seed']}..{ho[-1]['episode_seed']}")
    overlap = ({e["episode_seed"] for e in tr} & {e["episode_seed"] for e in ho})
    print(f"seed overlap between train and held-out: {len(overlap)} "
          f"{'(none - valid)' if not overlap else '(INVALID)'}\n")

    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    src = {k: v for k, v in ck["model"].items() if not k.startswith("readout.")}
    wm.load_state_dict(src, strict=False)

    hist = train_base(tr, wm, epochs=args.epochs, batch_size=64, seed=args.seed,
                      device=dev, verbose=False, use_mask=True)
    print("--- training history ---")
    for h in hist:
        if h["epoch"] % 4 == 0 or h["epoch"] == hist[-1]["epoch"]:
            print(f"  epoch {h['epoch']:2d}: pred {h['pred']:.6f}  "
                  f"readout {h['readout']:.4f}")

    m_tr = masked_metrics(wm, tr, dev)
    m_ho = masked_metrics(wm, ho, dev)
    print("\n--- per-target mean|error|, mask-aware ---")
    print(f"  {'target':<22} {'train':>12} {'held-out':>12} {'ratio':>8}")
    ratios = {}
    for n in TARGET_NAMES:
        a, b = m_tr[n], m_ho[n]
        r = (b / a) if (a and b and a > 0) else float("nan")
        ratios[n] = r
        print(f"  {n:<22} {a:>12.4f} {b:>12.4f} {r:>8.3f}")

    ar = action_response(wm, dev)
    print("\n--- action response (held-out model) ---")
    print(f"  min at a={ar['min_at_action']:+.3f}  speed at -4.5/0/+2.6 = "
          f"{ar['speed_at_-4.5']:.3f}/{ar['speed_at_0']:.3f}/{ar['speed_at_+2.6']:.3f}")
    for k, v in ar["local_slopes"].items():
        print(f"    {k}: {v:+.5f}")
    print(f"  response range: {ar['range']:.4f}")

    print("\n--- comparison against the 24-episode v2 model ---")
    prev = json.load(open(os.path.join(OUT, "readout_v2_training.json")))
    print(f"  {'quantity':<26} {'24 eps':>12} {'96 eps':>12}")
    for n in TARGET_NAMES:
        print(f"  {n:<26} {prev['label_metrics'][n]:>12.4f} {m_ho[n]:>12.4f}")
    print(f"  {'speed response range':<26} "
          f"{prev['action_response_v2']['range']:>12.4f} {ar['range']:>12.4f}")

    print("\n--- reading ---")
    gap_ratio = ratios.get("bumper_gap_m", float("nan"))
    print(f"  held-out/train ratio for the gap target: {gap_ratio:.3f}")
    if gap_ratio < 1.5:
        print("  Held-out error is close to training error, so the model is UNDERFITTING")
        print("  rather than overfitting: more data alone will not fix the gap error, and")
        print("  capacity, features or the label definition would need attention.")
        fit = "underfitting"
    else:
        print("  Held-out error is materially worse than training error, so the model was")
        print("  overfitting and the additional data helps.")
        fit = "overfitting (data helps)"
    br = ar["local_slopes"]["braking [-4.5,-2.0]"]
    print(f"\n  braking-side slope {br:+.5f} -> non-monotonicity "
          f"{'PERSISTS' if br <= 0 else 'RESOLVED'} with 4x data")

    ckpt = os.path.join(OUT, "wm_v2_base_96.pt")
    torch.save({"model": wm.state_dict(), "history": ck["history"],
                "targets": list(TARGET_NAMES), "labels": "corrected-v2",
                "geometry_schema": "e5_geometry_v2",
                "train_episodes": len(tr), "hold_episodes": len(ho),
                "train_hist": hist}, ckpt)
    rec = {"train_episodes": len(tr), "hold_episodes": len(ho),
           "seed_overlap": len(overlap), "epochs": args.epochs,
           "train_metrics": m_tr, "holdout_metrics": m_ho, "ratios": ratios,
           "action_response": ar, "fit_diagnosis": fit,
           "braking_side_slope": br, "checkpoint": ckpt}
    with open(os.path.join(OUT, "readout_v2_96_training.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {ckpt}")
    print(f"saved: {OUT}/readout_v2_96_training.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
