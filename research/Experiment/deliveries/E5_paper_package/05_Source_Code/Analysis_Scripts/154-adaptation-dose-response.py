#!/usr/bin/env python3
"""
E5 v2 : adaptation-strength dose-response - at what strength does behaviour move?

THE OBSERVATION TO EXPLAIN
With both fixes in place (deterministic grid candidates, 96-episode readout whose speed
error fell to 0.87 m/s and whose braking-side non-monotonicity resolved), F, E and P still
execute BIT-IDENTICAL commands over a whole S block. So the methods remain behaviourally
indistinguishable.

That must not be reported as "adaptation does not work" without establishing whether it is a
mechanism failure or simply an insufficient dose. The v2 adaptation is deliberately weak:
one gradient step per decision, last transformer layer only, lr 5e-4.

WHAT THIS MEASURES
The dose-response: for a ladder of adaptation strengths, does the executor's command
sequence diverge from the frozen baseline? Strength is varied through the levers the design
already exposes - the number of gradient steps per call and the learning rate - and NOT
through any cost weight, threshold, action range or scenario parameter.

A monotone dose-response (no divergence at the design strength, divergence at higher
strength) means the mechanism is intact and the design strength is simply small relative to
the planner's penalty dominance. No divergence even at very high strength would instead
indicate a broken pathway and would be a defect to fix.

This is a diagnostic ladder, NOT a hyperparameter search: nothing is selected for its effect
size, no formal result is consulted, and the design value remains the design value.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import TARGET_NAMES, closing_speed, read_step
from e5_planner_v2 import FixedPlannerV2, V2PlannerConfig
from e5_sumo_env import Scenario, SUMODrivingEnv, shift_style
from e5_world_model import AdaptTrainer, DrivingWorldModel, make_windows

OUT = "/opt/e5/runs/v2_dev"
CKPT = os.path.join(OUT, "wm_v2_base_96.pt")


def run(method, steps, lr, seeds, dev, n_steps=60):
    """Drive one method with a given adaptation strength; return the command trace."""
    ck = torch.load(CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    base = {k[len("predictor."):]: v.clone()
            for k, v in ck["model"].items() if k.startswith("predictor.")}
    tr = AdaptTrainer(wm, lr=lr, steps=steps, last_layer_only=True)
    H = ck["history"]
    out = []
    for seed in seeds:
        env = SUMODrivingEnv(Scenario(style=shift_style()))
        pl = FixedPlannerV2(wm.predictor, wm.readout, V2PlannerConfig(seed=0),
                            alignment="v2")
        obs = env.reset(episode_seed=seed, spec_id="S")
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh = [z0] * H
        ah = [0.0] * H
        bevs, acts, cmds, spds = [obs.copy()], [], [], []
        for _ in range(n_steps):
            if env.is_done():
                break
            with torch.no_grad():
                zv = torch.stack(zh[-H:])[None]
                av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
                a, _ = pl.plan(zv, av, float(env._ego_state()["speed"]))
            obs, info = env.step(a)
            with torch.no_grad():
                zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
            zh.append(zn); ah.append(float(info["action"]))
            bevs.append(obs.copy()); acts.append(info["action"])
            cmds.append(float(a)); spds.append(float(info["ego_after"]["speed"]))
            if method != "F" and len(acts) >= H + 1:
                with torch.no_grad():
                    zz = wm.encoder(torch.tensor(np.asarray(bevs, np.float32)[None],
                                                 device=dev))[0]
                pk = make_windows(zz, torch.tensor(np.asarray(acts, np.float32),
                                                   device=dev), H)
                if pk is not None:
                    tr.finetune(pk[0][-1:], pk[1][-1:], pk[2][-1:])
        env.close()
        # E resets to base at the episode boundary; P does not
        if method == "E":
            wm.predictor.load_state_dict(base, strict=True)
            tr.reset()
        out.append({"seed": seed, "cmds": cmds, "speeds": spds})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="90100,90101")
    ap.add_argument("--ladder", default="1:5e-4,4:5e-4,16:5e-4,16:5e-3,64:5e-3")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cpu"
    seeds = [int(s) for s in args.seeds.split(",")]
    ladder = []
    for item in args.ladder.split(","):
        s, l = item.split(":")
        ladder.append((int(s), float(l)))

    print("=" * 78)
    print("E5 v2 : adaptation-strength dose-response")
    print("=" * 78)
    print(f"checkpoint: {CKPT}")
    print(f"seeds: {seeds}")
    print(f"ladder (gradient steps : lr): {ladder}")
    print(f"NOTE: only adaptation strength is varied. Cost weights, thresholds, the")
    print(f"      action range, the candidate set and the scenario are UNCHANGED.\n")

    base = run("F", 1, 5e-4, seeds, dev)
    print(f"baseline (F, never adapts): cmd mean="
          f"{np.mean([c for r in base for c in r['cmds']]):+.4f}  "
          f"cmd sd={np.std([c for r in base for c in r['cmds']]):.4f}")

    rows = []
    print(f"\n  {'steps':>6} {'lr':>8} | {'E-F div':>10} {'P-E div':>10} | "
          f"{'E cmd sd':>10} {'P cmd sd':>10}")
    print("  " + "-" * 62)
    for steps, lr in ladder:
        E = run("E", steps, lr, seeds, dev)
        P = run("P", steps, lr, seeds, dev)

        def div(a, b):
            ds = []
            for ra, rb in zip(a, b):
                x = np.asarray(ra["cmds"], float)
                y = np.asarray(rb["cmds"], float)
                L = min(len(x), len(y))
                ds.append(float(np.abs(x[:L] - y[:L]).mean()) if L else float("nan"))
            return float(np.nanmean(ds))

        ef = div(E, base)
        pe = div(P, E)
        esd = float(np.std([c for r in E for c in r["cmds"]]))
        psd = float(np.std([c for r in P for c in r["cmds"]]))
        rows.append({"steps": steps, "lr": lr, "E_minus_F_divergence": ef,
                     "P_minus_E_divergence": pe, "E_cmd_sd": esd, "P_cmd_sd": psd})
        print(f"  {steps:>6} {lr:>8.0e} | {ef:>10.6f} {pe:>10.6f} | "
              f"{esd:>10.4f} {psd:>10.4f}")

    print("\n--- reading ---")
    design = [r for r in rows if r["steps"] == 1 and r["lr"] == 5e-4]
    any_div = [r for r in rows if r["E_minus_F_divergence"] > 1e-9
               or r["P_minus_E_divergence"] > 1e-9]
    d = design[0] if design else None
    if d:
        print(f"  At the DESIGN strength (1 step, lr 5e-4): "
              f"E-F divergence {d['E_minus_F_divergence']:.6f}, "
              f"P-E divergence {d['P_minus_E_divergence']:.6f}")
    if any_div:
        first = any_div[0]
        print(f"  Divergence first appears at {first['steps']} step(s), "
              f"lr {first['lr']:.0e}: E-F {first['E_minus_F_divergence']:.6f}, "
              f"P-E {first['P_minus_E_divergence']:.6f}")
        print("  The pathway is INTACT: adaptation strength is the limit, not a broken")
        print("  mechanism. The design strength is simply small relative to the planner's")
        print("  penalty dominance, which round 4 measured at ~480x the task margin.")
        verdict = ("mechanism intact; behaviour moves once the adaptation dose is raised "
                   "above the design value")
    else:
        print("  NO divergence at ANY tested strength, up to 64 steps at lr 5e-3.")
        print("  That is not a dose problem: the pathway itself is not reaching the")
        print("  planner's argmin and must be treated as a defect.")
        verdict = "no divergence at any tested strength - pathway defect"

    rec = {"checkpoint": CKPT, "seeds": seeds, "ladder": ladder, "rows": rows,
           "verdict": verdict,
           "note": ("diagnostic ladder only; no hyperparameter was selected for its effect "
                    "size and no formal result was consulted; the design value remains the "
                    "design value"),
           "scope": "bounded diagnostic; cost weights, thresholds, action range and scenario unchanged"}
    with open(os.path.join(args.out, "adaptation_dose_response.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {args.out}/adaptation_dose_response.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
