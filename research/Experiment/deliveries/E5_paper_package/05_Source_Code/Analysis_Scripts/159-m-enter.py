#!/usr/bin/env python3
"""
E5 v2 : quantify M_ENTER - how often does each method drive ITSELF into low speed?

WHY THIS IS THE RIGHT NEXT MEASUREMENT
Round 7 established that M_STICK is GENERIC: with an identical press, F, E and P all fail
to recover (0% each). So the inability to leave low speed belongs to the controller and cost,
not to any method. That leaves M_ENTER - how often a method reaches low speed under its OWN
control - as the only mechanism that can explain why v1's P stalled far more often than F and
E.

THE DISTINCTION THAT MATTERS
In v1, P stalled in 39.1% of episodes while F stalled 0.0% and E 1.0%. Two readings were
possible and the audit could not separate them:

  reading 1  P's persistence makes it DRIVE ITSELF into low speed more often
  reading 2  P is no more likely to enter low speed; it merely fails to leave

With M_STICK shown to be generic, reading 2 cannot by itself produce a P-specific stall rate
unless the METHODS DIFFER IN ENTRY. So this measures entry directly.

SCOPE
Bounded: fixed seeds, fixed episode count, no scenario change, no threshold or weight change,
no press. The ego is driven by each method's own policy and the speed trace is recorded. This
is a measurement of behaviour that already exists in the runs, not a manipulation.

IMPORTANT CAVEAT RECORDED IN ADVANCE
The v2 stack does not reproduce v1's stall at all: F, E and P all drive ~690-726 m at
22-23 m/s with stall fraction 0.000 (development test 1). So a v2 entry rate near zero for
ALL methods would be consistent with the alignment fix having removed the v1 pathology, and
would mean the v1 entry asymmetry can no longer be reproduced in v2. That is itself the
finding, and it must be reported as such rather than as a failure to measure.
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
CKPT = os.path.join(OUT, "wm_v2_base_96.pt")
LOW_SPEED = 2.0
DT = 0.5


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


def episode(method, seed, style_name, dev, n_steps=60):
    ck = torch.load(CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    meth = Lifecycle(method, wm, ck["model"])
    H = ck["history"]
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    pl = FixedPlannerV2(wm.predictor, wm.readout, V2PlannerConfig(seed=0),
                        alignment="v2")
    meth.episode_begin()
    obs = env.reset(episode_seed=seed, spec_id=style_name)
    with torch.no_grad():
        z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
    zh = [z0] * H
    ah = [0.0] * H
    bevs, acts = [obs.copy()], []
    speeds, cmds = [], []
    while not env.is_done():
        with torch.no_grad():
            zv = torch.stack(zh[-H:])[None]
            av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
            a, _ = pl.plan(zv, av, float(env._ego_state()["speed"]))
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
    return {"method": method, "seed": seed, "style": style_name,
            "entered": bool((sp <= LOW_SPEED).any()),
            "min_speed": float(sp.min()), "mean_speed": float(sp.mean()),
            "stall_frac": float((sp < 0.5).mean()),
            "cmd_mean": float(np.mean(cmds)), "adapt_calls": meth.n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--seed0", type=int, default=90300)
    ap.add_argument("--styles", default="N,S")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"

    print("=" * 78)
    print("E5 v2 : M_ENTER - spontaneous low-speed entry rate by method")
    print("=" * 78)
    print(f"no press, no scenario change; {args.episodes} episodes/style, "
          f"seeds {args.seed0}..{args.seed0+args.episodes-1}")
    print(f"low-speed threshold {LOW_SPEED} m/s\n")

    rows = []
    for style in args.styles.split(","):
        print(f"--- style {style} ---")
        for m in ("F", "E", "P"):
            for k in range(args.episodes):
                r = episode(m, args.seed0 + k, style, dev)
                rows.append(r)
            sub = [x for x in rows if x["method"] == m and x["style"] == style]
            ent = float(np.mean([x["entered"] for x in sub]))
            print(f"  {m}: entered {100*ent:5.0f}%   min_speed="
                  f"{min(x['min_speed'] for x in sub):6.2f}   "
                  f"mean_speed={np.mean([x['mean_speed'] for x in sub]):5.2f}   "
                  f"stall_frac={np.mean([x['stall_frac'] for x in sub]):.3f}   "
                  f"cmd_mean={np.mean([x['cmd_mean'] for x in sub]):+.4f}")
        print()

    print("--- entry rate by method, pooled over styles ---")
    pooled = {}
    for m in ("F", "E", "P"):
        sub = [x for x in rows if x["method"] == m]
        pooled[m] = {"entered_frac": float(np.mean([x["entered"] for x in sub])),
                     "min_speed": float(min(x["min_speed"] for x in sub)),
                     "mean_speed": float(np.mean([x["mean_speed"] for x in sub])),
                     "stall_frac": float(np.mean([x["stall_frac"] for x in sub])),
                     "n": len(sub)}
        r = pooled[m]
        print(f"  {m}: entered {100*r['entered_frac']:5.1f}%   "
              f"min_speed={r['min_speed']:6.2f}   mean_speed={r['mean_speed']:5.2f}   "
              f"stall_frac={r['stall_frac']:.3f}  (n={r['n']})")

    print("\n--- comparison with v1's stall rates (recorded) ---")
    print(f"  v1 stall fraction: F 0.000, E 0.010, P 0.391  (from the formal matrix)")
    v2_any = any(pooled[m]["entered_frac"] > 0 for m in pooled)
    v2_diff = (max(pooled[m]["entered_frac"] for m in pooled)
               - min(pooled[m]["entered_frac"] for m in pooled))
    print(f"  v2 entry rate spread across methods: {v2_diff:.3f}")

    print("\n--- reading ---")
    if not v2_any:
        print("  NO method enters low speed in v2 at all. The v1 entry asymmetry therefore")
        print("  CANNOT be reproduced in the v2 stack. Combined with the alignment fix and")
        print("  the corrected geometry, the most economical explanation is that v1's stall")
        print("  was produced by the v1 planner defect (candidates scored against a")
        print("  prediction that did not depend on them, leaving only the action penalties")
        print("  in control) rather than by any property of F, E or P.")
        print()
        print("  This is a substantive claim and it is stated with its limits: it is")
        print("  consistent with every measurement in this log, but it rests on v1 and v2")
        print("  differing in more than one respect, so it cannot isolate the planner")
        print("  alignment as the sole cause.")
        verdict = ("no method enters low speed in v2; the v1 stall is not reproducible, "
                   "and the v1 planner defect is the most economical explanation")
    elif v2_diff > 0.2:
        print(f"  Methods differ in entry rate by {v2_diff:.2f}, so M_ENTER IS method-")
        print(f"  dependent in v2 and can explain a method-specific stall rate.")
        verdict = f"M_ENTER is method-dependent (spread {v2_diff:.2f})"
    else:
        print(f"  Entry rates are similar across methods (spread {v2_diff:.2f}), so M_ENTER")
        print(f"  does not distinguish them in v2 either.")
        verdict = f"M_ENTER similar across methods (spread {v2_diff:.2f})"

    rec = {"episodes_per_cell": args.episodes, "seed0": args.seed0,
           "styles": args.styles.split(","), "low_speed": LOW_SPEED,
           "pooled": pooled, "v1_stall_reference": {"F": 0.0, "E": 0.010, "P": 0.391},
           "v2_entry_spread": v2_diff, "verdict": verdict,
           "rows": rows,
           "scope": ("bounded measurement of existing behaviour; no press, no scenario, "
                     "threshold or weight change")}
    with open(os.path.join(OUT, "m_enter_by_method.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/m_enter_by_method.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
