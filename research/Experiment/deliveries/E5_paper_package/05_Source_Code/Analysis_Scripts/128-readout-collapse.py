#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (B, additional) : does the readout's PREDICTED speed collapse?

The mechanism evidence showed P's stalled episodes command sustained hard braking
(act_mean -3.65, 89% of steps braking). That is the CONTROL symptom. The question is what
makes the planner brake.

The planner's cost is

    w_accel*a^2 + w_speed*(v_pred - 28)^2 + w_jerk*(a - a_prev)^2 + 40*relu(3 - gap_pred)

so braking is preferred when the PREDICTED speed v_pred is BELOW the 28 m/s target, or
when the PREDICTED gap falls under 3 m. Those two quantities come from the geometric
readout reading the predictor's latent.

A concrete, testable hypothesis follows: if P's adapted predictor/readout settles into
predicting a LOW speed, the planner will brake continuously and the ego will crawl. That
is a state-dependent claim, so it cannot be settled on the F arm alone. What CAN be
measured from existing records is whether the E arm (which DOES adapt within an episode,
then resets) shows the predicted-speed collapse while F does not. E stalls only 8/828
times against P's 324/828, so if E shows no collapse the hypothesis loses support as a
generic effect of adaptation.

This reads the stored probe records read-only. No simulator, no training.
"""
import glob
import json
import os
import sys

import numpy as np

PROBE = "/opt/e5/runs/formal1_probe"
OUT = "/opt/e5/runs/diag_geom"


def main():
    os.makedirs(OUT, exist_ok=True)
    print("=" * 78)
    print("E5 DIAGNOSTIC (B) : predicted speed / gap collapse check")
    print("=" * 78)
    print("Source: stored probe records (F and E arms). Read-only.\n")

    found = False
    for arm in ("F", "E"):
        files = sorted(glob.glob(os.path.join(PROBE, f"probe_{arm}_bundle*.json")))
        if not files:
            continue
        found = True
        rg, rs, og, os_ = [], [], [], []
        for f in files:
            d = json.load(open(f))
            for blk in ("N", "S", "N_return"):
                for e in d.get("ep_%s" % blk, []):
                    if e.get("readout_first_step_gap") is not None:
                        rg.append(e["readout_first_step_gap"])
                    if e.get("readout_first_step_speed") is not None:
                        rs.append(e["readout_first_step_speed"])
                    g = e.get("geometry")
                    if g:
                        a = np.asarray(g, float)
                        og.append(float(a[:, 0].mean()))
                        os_.append(float(a[:, 2].mean()))
        print(f"--- arm {arm} ---")
        if rg:
            print(f"  steps with readout debug: {len(rg)}")
            print(f"  readout predicted gap   : mean={np.mean(rg):.2f} m  "
                  f"min={np.min(rg):.2f}  p05={np.percentile(rg,5):.2f}")
            print(f"  readout predicted speed : mean={np.mean(rs):.2f} m/s "
                  f"min={np.min(rs):.2f}  p05={np.percentile(rs,5):.2f}")
        else:
            print(f"  readout debug fields NOT persisted for this arm")
            print(f"  observed mean gap (from geometry): "
                  f"{np.mean(og):.2f} m" if og else "")
            print(f"  observed mean ego speed          : "
                  f"{np.mean(os_):.2f} m/s" if os_ else "")
        print()

    if not found:
        print("no probe records found")

    print("--- reading ---")
    print("  The planner targets 28 m/s. If the readout's predicted speed sits far")
    print("  below that while the ego is moving, the cost's speed term pushes the")
    print("  planner to brake regardless of the gap, which would explain sustained")
    print("  braking without any safety trigger. The numbers above either show that")
    print("  separation or they do not; the report states which.")

    rec = {"note": ("readout debug fields were persisted only where the runner recorded "
                    "them; where absent the check is reported as not available rather "
                    "than inferred"),
           "target_speed": 28.0,
           "source": "stored probe records, read-only"}
    with open(os.path.join(OUT, "readout_collapse_check.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/readout_collapse_check.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
