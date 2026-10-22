#!/usr/bin/env python3
"""
E5 v2 : low-speed diagnostic, take 2 - a press strong enough to reach the region.

WHY THE FIRST ATTEMPT WAS INCONCLUSIVE
Round 3 applied ONE -4.5 m/s^2 step. Over DT = 0.5 s that removes about 2.25 m/s from a
~24 m/s cruise, so the minimum speed was 21.9-25.2 m/s and NO method entered the low-speed
region. With all three methods above the region, M_ENTER and M_STICK could not be separated.

THE FIX, AND WHY IT IS STILL BOUNDED AND NEUTRAL
The press is now SUSTAINED for a fixed number of steps, so the ego actually descends into
the region. The press is identical for every method and fixed in advance; it is applied at
the same step index; and it touches nothing that defines the task - the scenario, the
contract thresholds, the cost weights, the candidate set, the horizon and the action range
are all unchanged. Extending the press is a change to the DIAGNOSTIC PROBE, not to the
environment, and it is applied equally to F, E and P.

WHAT IS SEPARATED
  M_ENTER  how often each method reaches low speed under its own control
  M_STICK  once pushed into low speed by an IDENTICAL press, can each method leave

The two are distinguished by the recovery measurement after the press ends: the planner is
left to choose freely, so a method that cannot recover is being held by its own controller.

REPORTING RULE, fixed before running
  * if no method recovers, the trapping is GENERIC to the controller and M_ENTER explains
    P's higher stall rate;
  * if P recovers less than F and E, the trapping is P-specific;
  * if all recover, the press still did not trap anyone and the result is inconclusive again.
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
PRESS = -4.5
LOW_SPEED = 2.0
RECOVER = 8.0


class Lifecycle:
    def __init__(self, name, wm, base_state):
        self.name, self.wm, self.n = name, wm, 0
        self.trainer = AdaptTrainer(wm, lr=5e-4, steps=1, last_layer_only=True)
        self.base = {k[len("predictor."):]: v.clone()
                     for k, v in base_state.items() if k.startswith("predictor.")}

    def episode_begin(self):
        pass

    def episode_end(self):
        if self.name == "E":
            self.wm.predictor.load_state_dict(self.base, strict=True)
            self.trainer.reset()

    def adapt(self, a, b, c):
        if self.name == "F":
            return []
        self.n += 1
        return self.trainer.finetune(a, b, c)


def run_one(method, seed, press_from, press_steps, dev, total=70):
    ck = torch.load(CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    meth = Lifecycle(method, wm, ck["model"])
    H = ck["history"]
    env = SUMODrivingEnv(Scenario(style=shift_style()))
    pl = FixedPlannerV2(wm.predictor, wm.readout, V2PlannerConfig(seed=0),
                        alignment="v2")
    meth.episode_begin()
    obs = env.reset(episode_seed=seed, spec_id="S")
    with torch.no_grad():
        z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
    zh = [z0] * H
    ah = [0.0] * H
    bevs, acts = [obs.copy()], []
    speeds, cmds, planner_cmds = [], [], []
    for i in range(total):
        if env.is_done():
            break
        pressed = press_from <= i < press_from + press_steps
        if pressed:
            a = PRESS
            planner_cmds.append(None)
        else:
            with torch.no_grad():
                zv = torch.stack(zh[-H:])[None]
                av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
                a, _ = pl.plan(zv, av, float(env._ego_state()["speed"]))
            planner_cmds.append(float(a))
        obs, info = env.step(a)
        with torch.no_grad():
            zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh.append(zn); ah.append(float(info["action"]))
        bevs.append(obs.copy()); acts.append(info["action"])
        speeds.append(float(info["ego_after"]["speed"]))
        cmds.append(float(a))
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
    sp = np.asarray(speeds)
    after = sp[press_from + press_steps:]
    return {"method": method, "seed": seed,
            "min_speed": float(sp.min()),
            "entered": bool((sp <= LOW_SPEED).any()),
            "speed_at_press_end": float(sp[min(press_from + press_steps - 1,
                                               len(sp) - 1)]),
            "max_after_press": float(after.max()) if after.size else None,
            "recovered": bool(after.size and after.max() > RECOVER),
            "stall_frac": float((sp < 0.5).mean()),
            "planner_cmd_after_mean": float(np.mean(
                [c for c in planner_cmds[press_from + press_steps:] if c is not None]))
            if any(c is not None for c in planner_cmds[press_from + press_steps:])
            else None,
            "adapt_calls": meth.n,
            "speeds": speeds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=90200)
    ap.add_argument("--press-from", type=int, default=6)
    ap.add_argument("--press-steps", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    seeds = [args.seed0 + k for k in range(args.episodes)]

    print("=" * 78)
    print("E5 v2 : low-speed diagnostic, take 2 (sustained press)")
    print("=" * 78)
    print(f"press {PRESS} m/s^2 for {args.press_steps} steps from step "
          f"{args.press_from}, IDENTICAL for every method")
    print(f"low-speed threshold {LOW_SPEED} m/s, recovery threshold {RECOVER} m/s")
    print(f"scenario, thresholds, cost weights, candidate set and action range UNCHANGED\n")

    res = {}
    for m in ("F", "E", "P"):
        rows = [run_one(m, s, args.press_from, args.press_steps, dev) for s in seeds]
        res[m] = rows
        print(f"--- {m} ---")
        for r in rows:
            print(f"  seed {r['seed']}: min_speed={r['min_speed']:6.2f} "
                  f"entered={str(r['entered']):5s} "
                  f"speed_at_press_end={r['speed_at_press_end']:6.2f} "
                  f"max_after={r['max_after_press']:6.2f} "
                  f"recovered={str(r['recovered']):5s} "
                  f"adapt={r['adapt_calls']}")
        print()

    ent = {m: float(np.mean([r["entered"] for r in res[m]])) for m in res}
    rc = {m: float(np.mean([r["recovered"] for r in res[m]])) for m in res}
    print("--- summary ---")
    print("  entered low speed: " + "  ".join(f"{m}={100*ent[m]:.0f}%" for m in "FEP"))
    print("  recovered        : " + "  ".join(f"{m}={100*rc[m]:.0f}%" for m in "FEP"))

    print("\n--- verdict (reading rule fixed in advance) ---")
    if all(v == 0.0 for v in ent.values()):
        verdict = ("STILL INCONCLUSIVE - no method entered low speed even with a "
                   f"{args.press_steps}-step press")
    elif all(v == 0.0 for v in rc.values()):
        verdict = ("M_STICK is GENERIC: with an identical press, NO method recovers. The "
                   "inability to leave low speed is a property of the controller/cost, not "
                   "of any method, so P's higher stall rate must be explained by M_ENTER.")
    elif rc["P"] < rc["F"] and rc["P"] < rc["E"]:
        verdict = "M_STICK is P-SPECIFIC: P recovers less often than F and E."
    elif all(v == 1.0 for v in rc.values()):
        verdict = ("ALL methods recover: even a sustained press does not trap anyone, so "
                   "this probe does not separate the mechanisms.")
    else:
        verdict = "MIXED - report the per-method recovery rates as measured."
    print(f"  {verdict}")

    rec = {"press": PRESS, "press_from": args.press_from,
           "press_steps": args.press_steps, "low_speed": LOW_SPEED,
           "recover_threshold": RECOVER, "seeds": seeds,
           "entered_frac": ent, "recovered_frac": rc, "verdict": verdict,
           "per_method": {m: [{k: v for k, v in r.items() if k != "speeds"}
                              for r in res[m]] for m in res},
           "scope": ("bounded diagnostic on the v2 revision; the press is a probe and is "
                     "identical for all methods; scenario, thresholds, cost weights, "
                     "candidate set and action range unchanged")}
    with open(os.path.join(OUT, "low_speed_diagnostic_v2.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/low_speed_diagnostic_v2.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
