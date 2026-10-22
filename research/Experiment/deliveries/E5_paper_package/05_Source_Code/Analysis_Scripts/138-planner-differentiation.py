#!/usr/bin/env python3
"""
E5 DIAGNOSTIC : does FixedPlanner.plan actually differentiate its candidates?

A contradiction needs resolving and it must not be resolved by assumption.

  * Direct primitive test (137): the readout output MOVES with the action
        predicted gap spread 7.42, predicted speed spread 2.68
  * Yet the per-candidate values captured from `plan()` were EXACTLY constant
        predicted-speed spread 0.000000 in 100% of steps, for every method

Both cannot be true of the same computation. Reading `plan()` shows

    z = z_hist.expand(K, -1, -1, -1)
    a = a_hist.expand(K, -1)
    ...
    for t in range(T):
        z_next = self.predictor(z, a)
        geo = self.readout(z_next)
        accel_cmd = cands[:, t]
        ...
        a = torch.cat([a[:, 1:], accel_cmd.unsqueeze(1)], dim=1)

so the candidate's action enters `a` AFTER the prediction that is scored at that step.
The first step therefore scores `predictor(z_hist, a_hist)` and the candidate's own action
only influences LATER steps.

This script tests that reading directly: it calls `plan()` twice with identical history and
prints the full per-candidate arrays, then perturbs the history to confirm the captured
arrays are genuinely per-candidate and not a broadcast artefact.

It runs no simulator and no training.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig

OUT = "/opt/e5/runs/diag_geom"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    H = wm.history

    print("=" * 78)
    print("E5 DIAGNOSTIC : does plan() differentiate its candidates?")
    print("=" * 78)
    print(f"history H={H}\n")

    torch.manual_seed(1)
    with torch.no_grad():
        z0 = wm.encoder(torch.rand(1, 5, 224, 224))
    z_hist = z0[0][None].repeat(1, H, 1, 1)
    a_hist = torch.zeros(1, H)

    with torch.no_grad():
        cmd, dbg = planner.plan(z_hist, a_hist, 15.0)

    ca = dbg["_cands_first"]
    cs = dbg["cand_first_step_speed"]
    cg = dbg["cand_first_step_gap"]
    cc = dbg["cand_total_cost"]
    print(f"  candidate count: {len(ca)}")
    print(f"  FIRST-step action spread : {np.ptp(np.asarray(ca)):.6f}")
    print(f"  FIRST-step pred speed sd : {np.std(np.asarray(cs)):.8f}")
    print(f"  FIRST-step pred speed spread: {np.ptp(np.asarray(cs)):.8f}")
    print(f"  FIRST-step pred gap spread  : {np.ptp(np.asarray(cg)):.8f}")
    print(f"  TOTAL cost spread           : {np.ptp(np.asarray(cc)):.6f}")
    print(f"  selected index {dbg['best_index']}, cmd {cmd:+.4f}")

    print("\n  first 6 candidates:")
    print(f"  {'idx':>4} {'a_first':>8} {'pred_v':>10} {'pred_gap':>10} {'cost':>10}")
    for i in range(min(6, len(ca))):
        print(f"  {i:>4} {ca[i]:>+8.2f} {cs[i]:>10.6f} {cg[i]:>10.6f} {cc[i]:>10.2f}")

    uniform = len(set(round(x, 12) for x in cs)) == 1
    print(f"\n  first-step predicted speed IDENTICAL across all candidates: {uniform}")

    # ---- now vary the HISTORY, which should change the first-step values ----
    print("\n--- control: perturb the history and re-plan ---")
    z2 = z_hist.clone()
    z2[0, -1] = z2[0, -1] + 0.05
    with torch.no_grad():
        cmd2, dbg2 = planner.plan(z2, a_hist, 15.0)
    cs2 = dbg2["cand_first_step_speed"]
    print(f"  predicted speed before: {cs[0]:.6f}")
    print(f"  predicted speed after : {cs2[0]:.6f}")
    print(f"  changed with the history: {abs(cs[0]-cs2[0]) > 1e-9}")

    # ---- the decisive test: vary a_hist, which IS the first-step input -----
    print("\n--- decisive: vary the LAST action in a_hist (the first step's input) ---")
    for av in (-4.5, 0.0, 2.6):
        ah = torch.zeros(1, H)
        ah[0, -1] = av
        with torch.no_grad():
            _, d = planner.plan(z_hist, ah, 15.0)
        print(f"  a_hist[-1]={av:+.1f} -> first-step pred speed {d['cand_first_step_speed'][0]:.6f}"
              f"  (spread across candidates {np.ptp(np.asarray(d['cand_first_step_speed'])):.8f})")

    print("\n--- interpretation ---")
    if uniform:
        print("  `plan()` scores the FIRST step with the prediction made from the HISTORY")
        print("  ONLY. The candidate's own action enters `a` after that prediction, so it")
        print("  affects later steps but not the first. Consequently the first-step readout")
        print("  is identical for every candidate and CANNOT discriminate between them.")
        print("  The measured per-candidate cost still differs, but only through the")
        print("  action penalties and the later horizon steps.")
        verdict = ("planner scores step 0 using the history only; the candidate action is "
                   "applied one step late, so the first-step readout cannot discriminate")
    else:
        print("  plan() DOES differentiate the first step, so the zero spreads captured")
        print("  earlier came from the capture path rather than from plan().")
        verdict = "planner differentiates the first step; the earlier zeros came from the capture"

    rec = {"history": H, "n_candidates": len(ca),
           "first_step_action_spread": float(np.ptp(np.asarray(ca))),
           "first_step_pred_speed_spread": float(np.ptp(np.asarray(cs))),
           "first_step_pred_gap_spread": float(np.ptp(np.asarray(cg))),
           "total_cost_spread": float(np.ptp(np.asarray(cc))),
           "first_step_speed_identical": bool(uniform),
           "selected_index": int(dbg["best_index"]), "cmd": float(cmd),
           "verdict": verdict,
           "constraint": ("runs no simulator and no training; loads the frozen snapshot "
                          "and calls plan() directly")}
    p = os.path.join(OUT, "planner_differentiation_check.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
