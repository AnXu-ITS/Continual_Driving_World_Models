#!/usr/bin/env python3
"""
E5 v2 : characterise the readout's response to the candidate action.

WHY THIS FOLLOWS THE ALIGNMENT TESTS
With the alignment corrected, test 5 of the alignment suite produced an unexpected
result: a constant -4.5 m/s^2 candidate was predicted at 26.54 m/s while a constant
+2.6 m/s^2 candidate was predicted at 25.77 m/s, i.e. the readout predicted the BRAKING
candidate as FASTER.

That is not an alignment failure - the alignment suite shows v2 responds to the action
while v1 does not - but it is a property worth measuring, because the planner's cost uses
the readout's speed as the task signal. If the readout's action response has the wrong
SIGN for the speed channel, then a planner cost of the form (v_pred - target)^2 would push
the vehicle the wrong way.

WHAT IS MEASURED
The readout is swept over a range of constant action values, holding the latent history
fixed, and the sign of d(predicted speed)/d(action) is reported. Two readings are
distinguishable:

  (a) the readout tracks the action with the physically expected sign, and the earlier
      result was an artefact of comparing two specific sequences;
  (b) the readout's speed response has the WRONG sign, which is a readout/label defect
      rather than a planner defect, and would need the readout retrained on corrected
      labels - which is what item 3 of the instruction anticipates.

It also separates the two channels, since the GAP channel responded sensibly in the
alignment tests (dgap 2.19) while the SPEED channel is the suspect one.

This runs no simulator and no training.
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_planner_v2 import FixedPlannerV2, V2PlannerConfig
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/v2_dev"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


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
    print("E5 v2 : readout response to the candidate action")
    print("=" * 78)
    print(f"snapshot {sha256_file(BASE_CKPT)[:16]}   history H={H}")
    print(f"readout targets: {wm.readout.TARGETS}\n")

    torch.manual_seed(3)
    with torch.no_grad():
        z0 = wm.encoder(torch.rand(1, 5, 224, 224))
    z_hist = z0[0][None].repeat(1, H, 1, 1).contiguous()
    a_hist = torch.zeros(1, H)

    # ---- direct primitive sweep: hold the latent history, vary the LAST action ----
    print("--- primitive sweep: fixed z_hist, vary a_hist[-1] ---")
    print(f"  {'a_last':>8} {'gap':>10} {'rel_v':>10} {'ego_v':>10} {'ego_a':>10}")
    rows = []
    for a in np.linspace(-4.5, 2.6, 15):
        ah = torch.zeros(1, H)
        ah[0, -1] = float(a)
        with torch.no_grad():
            g = wm.readout(wm.predictor(z_hist, ah))
        rows.append({"a": float(a), "gap": float(g[0, 0]), "rel": float(g[0, 1]),
                     "speed": float(g[0, 2]), "accel": float(g[0, 3])})
        print(f"  {a:>+8.2f} {g[0,0].item():>10.4f} {g[0,1].item():>10.4f} "
              f"{g[0,2].item():>10.4f} {g[0,3].item():>10.4f}")

    aa = np.array([r["a"] for r in rows])
    sp = np.array([r["speed"] for r in rows])
    ga = np.array([r["gap"] for r in rows])
    ac = np.array([r["accel"] for r in rows])

    def slope(y):
        return float(np.polyfit(aa, y, 1)[0])

    print("\n--- slopes d(prediction)/d(action) over the sweep ---")
    print(f"  predicted gap   : {slope(ga):+.5f}   (physics expects the gap to change "
          f"with speed, so a non-zero slope is plausible)")
    print(f"  predicted speed : {slope(sp):+.5f}   (physics expects POSITIVE: more "
          f"acceleration -> higher speed)")
    print(f"  predicted accel : {slope(ac):+.5f}   (physics expects POSITIVE)")

    # ---- the constant-candidate comparison used in the alignment test ----
    print("\n--- constant candidates (as in alignment test 5) ---")
    plc = FixedPlannerV2(wm.predictor, wm.readout, V2PlannerConfig(seed=0),
                         alignment="v2")
    for name, seq in (("all -4.5 (hard brake)", [-4.5] * 8),
                      ("all  0.0 (coast)", [0.0] * 8),
                      ("all +2.6 (hard accel)", [+2.6] * 8)):
        plc._candidates = torch.tensor(np.asarray([seq], dtype=np.float32))
        _, dbg = plc.plan(z_hist, a_hist, 0.0)
        print(f"  {name:<22} pred_gap={dbg['cand_first_step_gap'][0]:8.4f}  "
              f"pred_speed={dbg['cand_first_step_speed'][0]:8.4f}")

    print("\n--- interpretation ---")
    s_speed = slope(sp)
    if s_speed > 1e-6:
        print("  The readout's speed response has the physically expected sign.")
        verdict = "readout speed response sign is correct"
    else:
        print("  The readout's speed response has the WRONG sign: increasing the commanded")
        print("  acceleration DECREASES the predicted speed. The planner's speed-tracking")
        print("  term (v_pred - target)^2 therefore pushes the vehicle in the wrong")
        print("  direction.")
        print()
        print("  This is a READOUT/LABEL defect, not a planner-alignment defect: the")
        print("  alignment suite shows v2's response exists and v1's does not. It also")
        print("  explains the P-stall without invoking adaptation: a readout whose speed")
        print("  channel is not action-consistent cannot support speed tracking, so the")
        print("  cost's task term cannot steer the vehicle, and the action penalties")
        print("  decide the command.")
        verdict = "readout speed response has the WRONG sign - readout/label defect"

    rec = {"snapshot": sha256_file(BASE_CKPT)[:16], "sweep": rows,
           "slope_gap": slope(ga), "slope_speed": slope(sp), "slope_accel": slope(ac),
           "verdict": verdict,
           "note": ("the readout was trained as a regressor on geometry labels; a wrong "
                    "sign here would be a label/interface defect addressed by retraining "
                    "on corrected labels, as item 3 of the instruction anticipates"),
           "constraint": "runs no simulator and no training"}
    p = os.path.join(OUT, "readout_action_response.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
