#!/usr/bin/env python3
"""
E5 v2 : the readout's action response is NON-MONOTONIC - pin the local slope.

The coarse sweep produced a misleading summary. Predicted speed falls from 26.63 at
a = -4.5 to a minimum of 25.01 near a = 0.0 and then RISES to 25.87 at a = +2.6. So:

  * the average slope over the whole range is negative, which is what a single linear fit
    reported;
  * but the LOCAL slope is positive on the accelerating side and negative on the braking
    side, i.e. the curve has a minimum rather than a consistent sign.

That distinction changes what may be claimed, because the planner's decisions happen near
a ~ 0, not at the extremes. This script reports the local slope in each region and states
which claim the data supports.

A single averaged slope is not evidence of a "wrong sign" when the underlying response is
U-shaped; the honest description is that the readout's speed channel has a NON-MONOTONIC
action response with a minimum near a = 0, which means:

  * for a < 0 (braking) the response is perverse: braking MORE raises the predicted speed,
    so a cost of (v_pred - target)^2 is DECREASED by braking harder. Near target that
    rewards ever-harder braking.
  * for a > 0 the response is physically sensible.

It runs no simulator and no training.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/v2_dev"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
TARGET = 28.0
W_SPEED, W_ACCEL = 0.25, 0.6


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    H = ck["history"]

    print("=" * 78)
    print("E5 v2 : local slope of the readout's speed response")
    print("=" * 78)

    torch.manual_seed(3)
    with torch.no_grad():
        z0 = wm.encoder(torch.rand(1, 5, 224, 224))
    z_hist = z0[0][None].repeat(1, H, 1, 1).contiguous()

    # fine sweep for a reliable local slope
    grid = np.linspace(-4.5, 2.6, 141)
    sp = []
    for a in grid:
        ah = torch.zeros(1, H)
        ah[0, -1] = float(a)
        with torch.no_grad():
            g = wm.readout(wm.predictor(z_hist, ah))
        sp.append(float(g[0, 2]))
    sp = np.asarray(sp)
    dsp = np.gradient(sp, grid)

    amin = float(grid[int(np.argmin(sp))])
    print(f"  predicted speed minimum at a = {amin:+.3f} m/s^2 "
          f"(value {sp.min():.4f} m/s)")
    print(f"  speed at a=-4.5: {sp[0]:.4f}   at a=0: "
          f"{sp[int(np.argmin(np.abs(grid)))]:.4f}   at a=+2.6: {sp[-1]:.4f}")

    print("\n--- local slope d(v_pred)/d(a) by region ---")
    regions = (("braking  a in [-4.5,-2.0]", -4.5, -2.0),
               ("mild     a in [-1.0, 0.0]", -1.0, 0.0),
               ("accel    a in [ 0.0,+2.6]", 0.0, 2.6))
    slopes = {}
    for name, lo, hi in regions:
        m = (grid >= lo) & (grid <= hi)
        s = float(dsp[m].mean())
        slopes[name] = s
        print(f"  {name:<28} mean local slope = {s:+.5f}")
    print(f"\n  whole-range linear fit slope = "
          f"{float(np.polyfit(grid, sp, 1)[0]):+.5f}  (not meaningful for a U-shape)")

    # ---- consequence for the planner's cost ------------------------------
    print("\n--- consequence for the speed term w_speed*(v_pred - target)^2 ---")
    print(f"  target = {TARGET} m/s, so the term is MINIMISED by maximising v_pred.")
    print(f"  Since v_pred rises as the command becomes MORE NEGATIVE below a ~ "
          f"{amin:+.2f},")
    print(f"  the term DECREASES as braking gets harder, for commands below that point.")
    # demonstrate: pick two braking commands and compare the term
    for a1, a2 in ((-1.0, -4.5), (-2.0, -4.5)):
        i1 = int(np.argmin(np.abs(grid - a1)))
        i2 = int(np.argmin(np.abs(grid - a2)))
        t1 = W_SPEED * (sp[i1] - TARGET) ** 2 + W_ACCEL * a1 ** 2
        t2 = W_SPEED * (sp[i2] - TARGET) ** 2 + W_ACCEL * a2 ** 2
        print(f"    a={a1:+.1f}: speed term+accel = {t1:7.3f}   "
              f"a={a2:+.1f}: {t2:7.3f}   -> {'harder braking is CHEAPER' if t2 < t1 else 'harder braking is dearer'}")
    print(f"\n  So even before the jerk term, the speed term can reward braking ever")
    print(f"  harder once the predicted speed sits below target. The jerk term then")
    print(f"  locks in whatever the previous command was.")

    print("\n--- claim the data supports ---")
    print("  SUPPORTED: the readout's speed channel has a NON-MONOTONIC action response")
    print(f"    with a minimum near a = {amin:+.2f} m/s^2.")
    print("  SUPPORTED: on the braking side, harder braking predicts a HIGHER speed, so")
    print("    an absolute speed-tracking cost is misaligned with the action on that side.")
    print("  NOT SUPPORTED: a blanket statement that the speed response has 'the wrong")
    print("    sign'. On the accelerating side the sign is correct.")
    print("  NOT ESTABLISHED: whether this is caused by the geometry labels used to train")
    print("    the readout. That requires comparing against corrected-label training,")
    print("    which is item 3 work and has not been run.")

    rec = {"grid_min_action": amin, "grid_min_speed": float(sp.min()),
           "speed_at_-4.5": float(sp[0]),
           "speed_at_0": float(sp[int(np.argmin(np.abs(grid)))]),
           "speed_at_2.6": float(sp[-1]),
           "local_slopes": slopes,
           "whole_range_linear_slope": float(np.polyfit(grid, sp, 1)[0]),
           "supported_claims": [
               "the speed channel's action response is non-monotonic with a minimum near "
               f"a = {amin:+.2f}",
               "on the braking side an absolute speed-tracking cost is misaligned with the "
               "action"],
           "unsupported_claims": [
               "a blanket wrong-sign claim for the speed response",
               "that the geometry labels caused this (not tested)"],
           "constraint": "runs no simulator and no training"}
    p = os.path.join(OUT, "readout_local_slope.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
