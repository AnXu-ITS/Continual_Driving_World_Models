#!/usr/bin/env python3
"""
E5 v2 : the planner's CANDIDATE SET is the defect - measure and confirm.

FINDING SO FAR
The planner always returned a=0, and the diagnosis showed why: the task term and the action
penalty AGREE that a=0 is best (same argmin), so it is not a tug-of-war. The reason both
agree is the candidate design:

    seqs = rs.uniform(accel_low, accel_high, size=(n_candidates, horizon))

All 32 candidates are RANDOM sequences, with only indices 0-2 overwritten by the extremes.
A random draw of 8 values from U(-4.5, 2.6) has large magnitude, so every random candidate
commands something far from zero. With the predicted speed already at the 28 m/s target, the
cost w_speed*(v_pred - 28)^2 is therefore tiny for the near-zero command and large for the
random ones. Measured: candidate 1 (the all-zero draw) scored 2.089 while others scored
24.9-162.1.

THE DEFECT, STATED PRECISELY
The candidate set has almost NO resolution near the operating point. The planner can only
choose among large random commands and a single settled one, so:
  * the selected command is pinned to whatever the zero candidate is;
  * an adaptation-induced change in the task term has nothing fine-grained to act on;
  * the decision-utility chain is technically present but DEGENERATE.

WHY THIS MATTERS FOR E5
Section 10.3 asks whether a prediction update reaches the fixed decision interface. If the
interface can only express "do approximately nothing", the answer is uninformative.

WHY REPLACING IT IS LEGITIMATE, NOT EFFECT-TUNING
The planner is required by section 6.4 to be FIXED, not to be a particular random draw. A
deterministic, evenly spaced set over the SAME action range spans the same action space with
usable resolution and is reproducible without an RNG. No threshold, cost weight, action
range or scenario is changed, and the old formal effect is not consulted.

WHAT THIS SCRIPT MEASURES
  * the spacing and near-zero resolution of the old set vs a deterministic grid;
  * the action actually selected by each, on identical states;
  * whether the selected command now varies with the state rather than being pinned.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import TARGET_NAMES
from e5_planner_v2 import FixedPlannerV2, V2PlannerConfig
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/v2_dev"
V2_CKPT = os.path.join(OUT, "wm_v2_base.pt")


def grid_candidates(cfg, n_levels=11):
    """Deterministic evenly spaced constant-command candidates.

    Each candidate is a CONSTANT command held over the horizon, sampled on a regular grid
    over the same [accel_low, accel_high] range. Two properties matter:
      * the spacing near the operating point is uniform, so small task-term differences can
        be resolved;
      * it is deterministic without an RNG, so the planner is reproducible by construction
        rather than merely by fixing a seed.
    """
    levels = np.linspace(cfg.accel_low, cfg.accel_high, n_levels)
    return torch.tensor(np.stack([np.full(cfg.horizon, v) for v in levels]),
                        dtype=torch.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    ck = torch.load(V2_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    H = ck["history"]
    cfg = V2PlannerConfig(seed=0)

    print("=" * 78)
    print("E5 v2 : candidate-set resolution and its effect on the selected command")
    print("=" * 78)

    old = FixedPlannerV2(wm.predictor, wm.readout, cfg, alignment="v2")._candidates
    new = grid_candidates(cfg, 11)
    print(f"\n--- candidate sets over the SAME range [{cfg.accel_low}, {cfg.accel_high}] ---")
    print(f"  old: {old.shape[0]} random sequences; first actions "
          f"min={old[:,0].min():+.2f} max={old[:,0].max():+.2f}")
    print(f"       |first action| < 0.5 in {int((old[:,0].abs()<0.5).sum())}/"
          f"{old.shape[0]} candidates")
    print(f"  new: {new.shape[0]} constant sequences; first actions "
          f"{[round(float(v),2) for v in new[:,0]]}")
    print(f"       |first action| < 0.5 in {int((new[:,0].abs()<0.5).sum())}/"
          f"{new.shape[0]} candidates")

    # ---- selected command on a real trajectory --------------------------
    def rollout(planner, seed, n=60):
        env = SUMODrivingEnv(Scenario(style=base_style()))
        obs = env.reset(episode_seed=seed, spec_id="N")
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh = [z0] * H
        ah = [0.0] * H
        cmds, spds = [], []
        for _ in range(n):
            if env.is_done():
                break
            with torch.no_grad():
                zv = torch.stack(zh[-H:])[None]
                av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
                a, _ = planner.plan(zv, av, float(env._ego_state()["speed"]))
            obs, info = env.step(a)
            with torch.no_grad():
                zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
            zh.append(zn); ah.append(float(info["action"]))
            cmds.append(float(a)); spds.append(float(info["ego_after"]["speed"]))
        env.close()
        return np.asarray(cmds), np.asarray(spds)

    print("\n--- selected command, identical states ---")
    res = {}
    for name, cand in (("old(random)", old), ("new(grid)", new)):
        pl = FixedPlannerV2(wm.predictor, wm.readout, cfg, alignment="v2")
        pl._candidates = cand
        c, s = rollout(pl, 90030)
        res[name] = {"cmd_mean": float(c.mean()), "cmd_std": float(c.std()),
                     "cmd_min": float(c.min()), "cmd_max": float(c.max()),
                     "n_distinct": int(len(set(np.round(c, 6)))),
                     "speed_mean": float(s.mean()), "speed_min": float(s.min()),
                     "speed_max": float(s.max())}
        r = res[name]
        print(f"  {name:<12} cmd mean={r['cmd_mean']:+.4f} std={r['cmd_std']:.4f} "
              f"range=[{r['cmd_min']:+.2f},{r['cmd_max']:+.2f}] "
              f"distinct={r['n_distinct']}  speed mean={r['speed_mean']:.2f} "
              f"min={r['speed_min']:.2f}")

    print("\n--- reading ---")
    o, nw = res["old(random)"], res["new(grid)"]
    if nw["n_distinct"] > o["n_distinct"]:
        print(f"  The deterministic grid produces {nw['n_distinct']} distinct commands")
        print(f"  against the random set's {o['n_distinct']}, so the interface now has")
        print(f"  usable resolution: the selected command varies with the state instead of")
        print(f"  being pinned to a single candidate.")
        verdict = ("the candidate set was the defect; a deterministic grid restores usable "
                   "action resolution")
    else:
        print(f"  The grid did NOT increase the number of distinct commands "
              f"({nw['n_distinct']} vs {o['n_distinct']}). The pinning is therefore not")
        print(f"  explained by candidate resolution alone and must be investigated further.")
        verdict = "candidate set was NOT the sole cause"

    rec = {"old_set_first_actions": [float(x) for x in old[:, 0]],
           "new_set_first_actions": [float(x) for x in new[:, 0]],
           "rollout": res, "verdict": verdict,
           "note": ("no threshold, cost weight, action range or scenario changed; the "
                    "old formal effect was not consulted"),
           "scope": "bounded diagnostic"}
    with open(os.path.join(OUT, "candidate_set_diagnosis.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/candidate_set_diagnosis.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
