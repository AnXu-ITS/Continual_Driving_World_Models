#!/usr/bin/env python3
"""
E5 DIAGNOSTIC : is the readout action-conditioned at all, as the planner uses it?

WHY THIS EXISTS
The planner's cost is

    cost = w_accel*a^2 + w_speed*(v_pred - 28)^2 + w_jerk*(a - a_prev)^2
           + 40*relu(3 - gap_pred)

with (v_pred, gap_pred) = readout(predictor(z_hist, a_hist)). For that cost to select
between candidate actions, the readout's output must DEPEND on the candidate's action.
Otherwise the entire task term is a constant offset and the planner is selecting purely on
the action penalties.

MEASUREMENT
The planner's per-candidate first-step readout was found to be EXACTLY constant
(spread 0.000000) in EVERY sampled step, for EVERY method, including F - the unadapted
baseline - and at every speed. That is suspicious enough to test the primitive directly
rather than infer it:

    take one latent history, sweep the injected action over the executable range, and
    measure how much the readout output moves.

If the output does not move, action-conditioning is absent where the planner needs it,
which is a BASELINE property of the model interface rather than a consequence of
adaptation or of reaching low speed.

This runs no simulator and no training. It loads the frozen snapshot, forwards a few
tensors, and writes to /opt/e5/runs/diag_geom.
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/diag_geom"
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
    H = wm.history

    print("=" * 78)
    print("E5 DIAGNOSTIC : is the readout action-conditioned as the planner uses it?")
    print("=" * 78)
    print(f"snapshot {sha256_file(BASE_CKPT)[:16]}  history={H}")
    print(f"planner candidate actions span {wm.predictor and -4.5}..{2.6} m/s^2\n")

    torch.manual_seed(0)
    # a plausible latent history: same shape the planner builds, (1, H, P, L)
    with torch.no_grad():
        z0 = wm.encoder(torch.zeros(1, 5, 224, 224))
    print(f"encoder output shape for a zero BEV: {tuple(z0.shape)}")
    z_hist = z0[0][None].repeat(1, H, 1, 1)          # (1,H,P,L)

    rows = []
    print("\n--- sweep the injected action (last slot), holding everything else ---")
    print(f"  {'a_last':>8} {'pred_gap':>10} {'pred_speed':>11} {'pred_accel':>11}")
    for a in (-4.5, -2.0, 0.0, 1.5, 2.6):
        a_hist = torch.zeros(1, H)
        a_hist[0, -1] = a
        with torch.no_grad():
            z_next = wm.predictor(z_hist, a_hist)
            g = wm.readout(z_next)
        rows.append({"a_last": a, "gap": float(g[0, 0]),
                     "speed": float(g[0, 2]), "accel": float(g[0, 3])})
        print(f"  {a:>+8.2f} {g[0,0].item():>10.6f} {g[0,2].item():>11.6f} "
              f"{g[0,3].item():>11.6f}")

    gaps = np.array([r["gap"] for r in rows])
    spds = np.array([r["speed"] for r in rows])
    accs = np.array([r["accel"] for r in rows])
    print(f"\n  spread over the action sweep:")
    print(f"    predicted gap   : {np.ptp(gaps):.8f}")
    print(f"    predicted speed : {np.ptp(spds):.8f}")
    print(f"    predicted accel : {np.ptp(accs):.8f}")

    # how does the predictor respond to the action at all?
    print("\n--- does the PREDICTOR's latent respond to the action? ---")
    with torch.no_grad():
        za = wm.predictor(z_hist, torch.tensor([[-4.5] + [0.0] * (H - 1)]))
        zb = wm.predictor(z_hist, torch.tensor([[2.6] + [0.0] * (H - 1)]))
    dlat = float((za - zb).abs().mean())
    print(f"  mean |latent(a=-4.5) - latent(a=+2.6)| = {dlat:.8f}")
    print(f"  relative to latent scale {float(za.abs().mean()):.6f}")

    print("\n--- and does the readout respond to a DIRECT latent change? ---")
    with torch.no_grad():
        g1 = wm.readout(za)
        g2 = wm.readout(zb)
    print(f"  readout difference from the latent change: "
          f"gap {abs(float(g1[0,0]-g2[0,0])):.8f}  "
          f"speed {abs(float(g1[0,2]-g2[0,2])):.8f}")

    print("\n--- interpretation ---")
    if np.ptp(spds) < 1e-6 and np.ptp(gaps) < 1e-6:
        print("  The readout output does NOT move when the action moves. Where the planner")
        print("  needs action-conditioning - the first step of each candidate rollout -")
        print("  it is absent, so the cost's task term is a CONSTANT offset across")
        print("  candidates and the planner selects purely on the action penalties.")
        print("  This holds for the UNadapted baseline as well, so it is a property of")
        print("  the model interface as wired, not of adaptation.")
        verdict = ("NO action-conditioning at the planner's first step; task term cannot "
                   "select; baseline property")
    else:
        print("  The readout DOES move with the action, so action-conditioning exists here")
        print("  and the earlier zero spreads came from the planner's wiring rather than")
        print("  from the model.")
        verdict = "action-conditioning present at the primitive level"

    rec = {"snapshot": sha256_file(BASE_CKPT)[:16], "history": H,
           "sweep": rows,
           "spread_gap": float(np.ptp(gaps)), "spread_speed": float(np.ptp(spds)),
           "spread_accel": float(np.ptp(accs)),
           "latent_response_to_action": dlat,
           "verdict": verdict,
           "constraint": ("runs no simulator and no training; loads the frozen snapshot "
                          "and forwards tensors; writes to diag_geom only")}
    p = os.path.join(OUT, "action_conditioning_check.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
