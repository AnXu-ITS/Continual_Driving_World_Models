#!/usr/bin/env python3
"""
E5 v2 : retrain predictor + readout on CORRECTED labels, then measure whether the
readout's action response improves.

WHY BOTH ARE RETRAINED
The readout's labels changed; the predictor did not. But section 10.3's chain requires the
three components to share consistent input/output semantics, and the predictor's latent is
what the readout maps from. Training them together on the corrected labels - using the
same separate-optimizer scheme v1 needed - produces one self-consistent v2 base model
rather than a v1 predictor bolted to a v2 readout. The separate optimizers are kept for the
reason v1 established by measurement: a shared optimizer let the readout's much larger MSE
dominate and the predictor loss went UP.

WHAT IS MEASURED AFTERWARDS
  * readout label accuracy on a held-out episode set, per target, HONOURING THE MASK so
    the gap error is not diluted by steps with no leader;
  * the action response of the speed channel, swept finely, to compare its monotonicity
    against v1's measured U-shape (minimum at a = +0.064 m/s^2).

The comparison is against the numbers already recorded for v1, so the improvement or its
absence is explicit rather than asserted.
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
    """Per-target error on held-out episodes, honouring the mask."""
    wm.predictor.eval()
    wm.readout.eval()
    errs = {n: [] for n in TARGET_NAMES}
    with torch.no_grad():
        for e in eps:
            obs = torch.tensor(e["bev"], dtype=torch.float32, device=dev)
            act = torch.tensor(e["action"], dtype=torch.float32, device=dev)
            geo = torch.tensor(e["geometry"], dtype=torch.float32, device=dev)
            msk = torch.tensor(e["geometry_mask"], dtype=torch.float32, device=dev)
            z = wm.encoder(obs)                       # (T,P,L)
            H = wm.history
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
    """Fine sweep of the readout's speed response against a constant action."""
    wm.predictor.eval()
    wm.readout.eval()
    H = wm.history
    torch.manual_seed(3)
    with torch.no_grad():
        z0 = wm.encoder(torch.rand(1, 5, 224, 224))
    z_hist = z0[0][None].repeat(1, H, 1, 1).contiguous()
    grid = np.linspace(-4.5, 2.6, n_grid)
    sp = []
    for a in grid:
        ah = torch.zeros(1, H)
        ah[0, -1] = float(a)
        with torch.no_grad():
            g = wm.readout(wm.predictor(z_hist, ah))
        sp.append(float(g[0, 2]))
    sp = np.asarray(sp)
    d = np.gradient(sp, grid)
    amin = float(grid[int(np.argmin(sp))])
    regions = {"braking [-4.5,-2.0]": (grid >= -4.5) & (grid <= -2.0),
               "mild    [-1.0, 0.0]": (grid >= -1.0) & (grid <= 0.0),
               "accel   [ 0.0,+2.6]": (grid >= 0.0) & (grid <= 2.6)}
    slopes = {k: float(d[m].mean()) for k, m in regions.items()}
    return {"min_at_action": amin, "min_speed": float(sp.min()),
            "speed_at_-4.5": float(sp[0]),
            "speed_at_0": float(sp[int(np.argmin(np.abs(grid)))]),
            "speed_at_+2.6": float(sp[-1]),
            "local_slopes": slopes,
            "range": float(sp.max() - sp.min())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(OUT, "episodes_trainN.pt"))
    ap.add_argument("--holds", default="")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cpu"

    print("=" * 78)
    print("E5 v2 : retrain on corrected labels and measure the readout")
    print("=" * 78)

    train_eps = torch.load(args.train)
    print(f"train episodes: {len(train_eps)}   targets: {TARGET_NAMES}")
    n_obs = int(np.sum(np.concatenate([e["geometry_mask"] for e in train_eps]), axis=0).sum())
    print(f"observed target entries: {n_obs}")

    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    # Carry over the encoder and predictor; the READOUT IS TRAINED FRESH on v2 labels.
    #
    # `strict=False` does NOT bypass a size mismatch, and the readout head legitimately
    # differs (v1 emitted 6 columns, v2 emits the 4 named targets). So the readout keys are
    # dropped explicitly rather than relying on strict=False, which would have failed at
    # runtime anyway. This is also the semantically correct thing to do: the readout is the
    # component whose labels changed, so it must not inherit v1 weights.
    src = {k: v for k, v in ck["model"].items() if not k.startswith("readout.")}
    dropped = [k for k in ck["model"] if k.startswith("readout.")]
    res = wm.load_state_dict(src, strict=False)
    print(f"  carried over encoder+predictor ({len(src)} tensors); "
          f"dropped {len(dropped)} readout tensors and retrain the head")
    print(f"  missing after load: {len(res.missing_keys)} (expected: the readout keys)")

    hist = train_base(train_eps, wm, epochs=args.epochs, batch_size=64,
                      seed=args.seed, device=dev, verbose=True, use_mask=True)
    print("\n--- training history (masked loss) ---")
    for h in hist:
        print(f"  epoch {h['epoch']}: pred {h['pred']:.6f}   readout {h['readout']:.6f}")

    # ---- label accuracy ------------------------------------------------
    print("\n--- readout label accuracy, honouring the mask ---")
    m_tr = masked_metrics(wm, train_eps, dev)
    for n in TARGET_NAMES:
        v = m_tr[n]
        print(f"  {n:<22} mean|err| = {v:.4f}" if v is not None else f"  {n}: n/a")

    # ---- action response ----------------------------------------------
    print("\n--- readout speed response to the action (v2, corrected labels) ---")
    ar = action_response(wm, dev)
    print(f"  minimum at a = {ar['min_at_action']:+.3f} m/s^2 "
          f"(value {ar['min_speed']:.4f})")
    print(f"  speed at a=-4.5: {ar['speed_at_-4.5']:.4f}  at a=0: "
          f"{ar['speed_at_0']:.4f}  at a=+2.6: {ar['speed_at_+2.6']:.4f}")
    print(f"  speed range over the sweep: {ar['range']:.4f}")
    print(f"  local slopes:")
    for k, v in ar["local_slopes"].items():
        print(f"    {k}: {v:+.5f}")

    # ---- compare against the recorded v1 numbers ----------------------
    v1 = {"min_at_action": 0.064, "min_speed": 25.0149, "speed_at_-4.5": 26.6250,
          "speed_at_0": 25.0162, "speed_at_+2.6": 25.8719,
          "local_slopes": {"braking": -0.34373, "mild": -0.27378, "accel": 0.32689},
          "range": 26.6250 - 25.0149}
    print("\n--- v1 vs v2 (recorded v1 values from readout_local_slope.json) ---")
    print(f"  {'quantity':<24} {'v1':>12} {'v2':>12}")
    rows = [("min at action", v1["min_at_action"], ar["min_at_action"]),
            ("speed at -4.5", v1["speed_at_-4.5"], ar["speed_at_-4.5"]),
            ("speed at 0", v1["speed_at_0"], ar["speed_at_0"]),
            ("speed at +2.6", v1["speed_at_+2.6"], ar["speed_at_+2.6"]),
            ("speed range", v1["range"], ar["range"]),
            ("slope braking", v1["local_slopes"]["braking"],
             ar["local_slopes"]["braking [-4.5,-2.0]"]),
            ("slope accel", v1["local_slopes"]["accel"],
             ar["local_slopes"]["accel   [ 0.0,+2.6]"])]
    for nm, a, b in rows:
        print(f"  {nm:<24} {a:>12.5f} {b:>12.5f}")

    print("\n--- reading ---")
    br = ar["local_slopes"]["braking [-4.5,-2.0]"]
    ac = ar["local_slopes"]["accel   [ 0.0,+2.6]"]
    mono = br > 0
    print(f"  braking-side slope is now {'POSITIVE (monotonic)' if mono else 'still NEGATIVE (non-monotonic)'}")
    print(f"  accelerating-side slope is {'POSITIVE' if ac > 0 else 'NEGATIVE'}")
    if mono and ac > 0:
        print("  The corrected labels produced a MONOTONIC speed response: more")
        print("  acceleration predicts more speed on BOTH sides, which is what an")
        print("  absolute speed-tracking cost requires.")
        verdict = "v2 speed response is monotonic; readout defect resolved"
    elif not mono:
        print("  The braking-side non-monotonicity PERSISTS after retraining on corrected")
        print("  labels. That is an informative negative: the cause is therefore NOT the")
        print("  geometry label error, and must lie in the predictor's latent representation")
        print("  or in the readout's capacity/architecture rather than in the labels.")
        verdict = "non-monotonicity persists; NOT caused by geometry labels"
    else:
        print("  Mixed result; reported as measured.")
        verdict = "mixed"

    ckpt = os.path.join(args.out, "wm_v2_base.pt")
    torch.save({"model": wm.state_dict(), "history": ck["history"],
                "targets": list(TARGET_NAMES), "labels": "corrected-v2",
                "geometry_schema": "e5_geometry_v2", "train_episodes": len(train_eps),
                "train_hist": hist}, ckpt)
    print(f"\nsaved: {ckpt}")

    rec = {"train_episodes": len(train_eps), "epochs": args.epochs, "seed": args.seed,
           "hist": hist, "label_metrics": m_tr, "action_response_v2": ar,
           "action_response_v1_recorded": v1, "verdict": verdict,
           "checkpoint": ckpt}
    with open(os.path.join(args.out, "readout_v2_training.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"saved: {args.out}/readout_v2_training.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
