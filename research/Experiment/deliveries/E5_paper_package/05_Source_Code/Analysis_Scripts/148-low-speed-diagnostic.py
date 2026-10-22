#!/usr/bin/env python3
"""
E5 v2 : small press perturbation diagnostic separating the TWO low-speed mechanisms.

WHY TWO MECHANISMS MUST BE SEPARATED
The v1 audit established that P stalls in 39.1% of episodes while F and E do not, and that
the stall is maintained by the action penalties once the vehicle is slow. But "P enters low
speed more often" and "once slow, a method cannot leave" are DIFFERENT claims with
different implications:

  M_ENTER   the method drives itself into low speed during ordinary operation
  M_STICK   once in low speed, the controller cannot recover on its own

Only M_STICK would make the stall a property of the controller; M_ENTER alone would mean it
is a property of the trajectory. The v1 evidence could not separate them because F and E
never entered low speed at all, so there was no baseline at that speed.

THE BOUNDED DESIGN
Each method (F, E, P) is driven on the SAME episode seeds, and at a FIXED step index a
FIXED braking press is applied (the same negative command for every method) to place all
three in the low-speed region. From there the planner is left to choose freely.

  * If F and E recover while P does not, M_STICK is P-specific.
  * If none recover, the mechanism is generic to the controller and NOT a P property.
  * If F and E also fail to recover, then the v1 stall rate difference must be explained by
    M_ENTER, not M_STICK.

This is a diagnostic press, not an environment change: the scenario, the thresholds, the
candidate set and the cost weights are untouched, and no difficulty is adjusted. It is
bounded - a fixed small number of episodes at fixed seeds - and is explicitly NOT to be
extended into a formal experiment.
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
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from e5_world_model import AdaptTrainer, DrivingWorldModel, make_windows

OUT = "/opt/e5/runs/v2_dev"
V2_CKPT = os.path.join(OUT, "wm_v2_base.pt")
PRESS_ACTION = -4.5          # the fixed press, same for every method
LOW_SPEED = 1.0              # m/s: entering the low-speed region
DT = 0.5


class Lifecycle:
    def __init__(self, name, wm, base_state, lr=5e-4, steps=1):
        self.name = name
        self.wm = wm
        self.n = 0
        self.trainer = AdaptTrainer(wm, lr=lr, steps=steps, last_layer_only=True)
        self.base = {k[len("predictor."):]: v.clone()
                     for k, v in base_state.items() if k.startswith("predictor.")}

    def episode_begin(self):
        pass

    def episode_end(self):
        if self.name == "E":
            self.wm.predictor.load_state_dict(self.base, strict=True)
            self.trainer.reset()

    def adapt(self, zh, ah, tgt):
        if self.name == "F":
            return []
        self.n += 1
        return self.trainer.finetune(zh, ah, tgt)


def run_one(wm, meth, style_name, seed, press_step, dev, total_steps=60):
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    H = wm.history
    planner = FixedPlannerV2(wm.predictor, wm.readout,
                             V2PlannerConfig(seed=0), alignment="v2")
    meth.episode_begin()
    obs = env.reset(episode_seed=seed, spec_id=style_name)
    with torch.no_grad():
        z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
    zh = [z0] * H
    ah = [0.0] * H
    bevs, acts, steps = [obs.copy()], [], []
    prev = None
    speeds, actions = [], []
    spec_gap = None
    pressed = False
    for i in range(total_steps):
        if env.is_done():
            break
        if i == press_step:
            a = PRESS_ACTION
            pressed = True
        else:
            with torch.no_grad():
                zv = torch.stack(zh[-H:])[None]
                av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
                a, _ = planner.plan(zv, av, float(env._ego_state()["speed"]))
        obs, info = env.step(a)
        with torch.no_grad():
            zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh.append(zn); ah.append(float(info["action"]))
        st = read_step(env, info)
        st.closing_speed_ms = closing_speed(prev, st, DT)
        steps.append(st); prev = st
        bevs.append(obs.copy()); acts.append(info["action"])
        v = float(info["ego_after"]["speed"])
        speeds.append(v); actions.append(float(info["action"]))
        if len(acts) >= H + 1:
            with torch.no_grad():
                zz = wm.encoder(torch.tensor(np.asarray(bevs, np.float32)[None],
                                             device=dev))[0]
            pk = make_windows(zz, torch.tensor(np.asarray(acts, np.float32),
                                               device=dev), H)
            if pk is not None:
                meth.adapt(pk[0][-1:], pk[1][-1:], pk[2][-1:])
    env.close()
    meth.episode_end()
    speeds = np.asarray(speeds)
    # the recovery window starts right after the press
    after = speeds[press_step + 1:] if press_step + 1 < len(speeds) else np.array([])
    entered = bool((speeds <= LOW_SPEED).any())
    recovered = bool(after.size and after.max() > 5.0)
    return {"seed": seed, "method": meth.name, "speeds": speeds.tolist(),
            "actions": actions, "entered_low_speed": entered,
            "min_speed": float(speeds.min()),
            "speed_after_press_max": float(after.max()) if after.size else None,
            "recovered": recovered,
            "stall_frac": float((speeds < 0.5).mean()),
            "action_after_press_mean": float(np.mean(actions[press_step + 1:]))
            if press_step + 1 < len(actions) else None,
            "n_adapt_calls": meth.n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=90000)
    ap.add_argument("--press-step", type=int, default=8)
    ap.add_argument("--style", default="S")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cpu"

    print("=" * 78)
    print("E5 v2 : low-speed press diagnostic (M_ENTER vs M_STICK)")
    print("=" * 78)
    print(f"fixed press: {PRESS_ACTION} m/s^2 at step {args.press_step}, "
          f"identical for every method")
    print(f"style={args.style}  episodes={args.episodes}  "
          f"seeds {args.seed0}..{args.seed0+args.episodes-1}")
    print(f"NOTE: bounded diagnostic. Scenario, thresholds, candidate set and cost")
    print(f"      weights are UNCHANGED; no difficulty was adjusted.\n")

    ck = torch.load(V2_CKPT, map_location=dev)
    base_state = ck["model"]
    res = {}
    for method in ("F", "E", "P"):
        rows = []
        for k in range(args.episodes):
            wm = DrivingWorldModel(history=ck["history"],
                                   readout_targets=list(TARGET_NAMES)).to(dev)
            wm.load_state_dict(ck["model"])
            wm.predictor.eval()
            wm.readout.freeze()
            meth = Lifecycle(method, wm, base_state)
            rows.append(run_one(wm, meth, args.style, args.seed0 + k,
                                args.press_step, dev))
        res[method] = rows
        ent = float(np.mean([r["entered_low_speed"] for r in rows]))
        rec = float(np.mean([r["recovered"] for r in rows]))
        print(f"--- {method} ---")
        for r in rows:
            print(f"  seed {r['seed']}: min_speed={r['min_speed']:.3f} "
                  f"entered={r['entered_low_speed']} "
                  f"speed_after_press_max={r['speed_after_press_max']} "
                  f"recovered={r['recovered']} stall_frac={r['stall_frac']:.3f} "
                  f"adapt={r['n_adapt_calls']}")
        print(f"  entered low speed: {100*ent:.0f}%   recovered: {100*rec:.0f}%\n")

    print("--- verdict ---")
    ent = {m: float(np.mean([r["entered_low_speed"] for r in res[m]]))
           for m in res}
    rc = {m: float(np.mean([r["recovered"] for r in res[m]])) for m in res}
    print(f"  entered low speed : " +
          "  ".join(f"{m}={100*ent[m]:.0f}%" for m in ("F", "E", "P")))
    print(f"  recovered         : " +
          "  ".join(f"{m}={100*rc[m]:.0f}%" for m in ("F", "E", "P")))

    if all(v == 0.0 for v in rc.values()):
        verdict = ("M_STICK is GENERIC: with an identical press, NO method recovers. The "
                   "inability to leave low speed is therefore a property of the "
                   "controller/cost, not of any method, and P's higher v1 stall rate must "
                   "be explained by M_ENTER (how often low speed is reached), not by a "
                   "P-specific trapping.")
    elif rc["P"] < rc["F"] and rc["P"] < rc["E"]:
        verdict = ("M_STICK is P-SPECIFIC: P recovers less often than F and E after the "
                   "same press.")
    elif all(v == 1.0 for v in rc.values()):
        verdict = ("ALL methods recover: the press is too weak to trap anyone, so this "
                   "diagnostic does not separate the mechanisms. Report as inconclusive.")
    else:
        verdict = "MIXED: report the per-method recovery rates as measured."

    print(f"\n  VERDICT: {verdict}")

    rec = {"press_action": PRESS_ACTION, "press_step": args.press_step,
           "style": args.style, "episodes": args.episodes,
           "low_speed_threshold": LOW_SPEED, "recovery_threshold": 5.0,
           "entered_frac": ent, "recovered_frac": rc,
           "per_method": {m: [{k: v for k, v in r.items() if k != "speeds"}
                              for r in res[m]] for m in res},
           "verdict": verdict,
           "scope": ("bounded diagnostic; scenario/thresholds/candidates/cost unchanged; "
                     "not to be extended into a formal experiment")}
    p = os.path.join(args.out, "low_speed_diagnostic.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
