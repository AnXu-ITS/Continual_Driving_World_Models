#!/usr/bin/env python3
"""
E5 v2 : the decisive test - does the planner's task term have enough SPREAD to select?

The candidate-set change improved the number of distinct commands from 1 to 2, which is
progress but not a demonstration that the decision interface is usable. The number of
distinct commands is a weak statistic: a planner whose task term is nearly flat will pick
essentially arbitrarily among a few candidates.

THE RIGHT MEASUREMENT
What matters for section 10.3 is whether the TASK TERM, evaluated over the candidate set,
has enough spread to identify a preferred action with margin. So this measures, at every
decision over a real episode:

    task_spread      = max(task) - min(task) over candidates
    runner_up_margin = task(best) - task(second best)     (how decisive the choice is)
    pen_spread       = the same for the action penalty terms

and compares the grid candidate set against the old random one. If the task term's
runner-up margin is consistently far above zero, a change in the task term CAN flip the
selection, and section 10.3 is meaningful. If the margin is near zero, the selection is
effectively arbitrary and the interface is not usable regardless of the alignment fix.

This is a measurement, not a tuning exercise: no weight, threshold or range is changed.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import TARGET_NAMES
from e5_planner_v2 import FixedPlannerV2, V2PlannerConfig
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/v2_dev"
V2_CKPT = os.path.join(OUT, "wm_v2_base.pt")


def grid_candidates(cfg, n_levels=31):
    levels = np.linspace(cfg.accel_low, cfg.accel_high, n_levels)
    return torch.tensor(np.stack([np.full(cfg.horizon, v) for v in levels]),
                        dtype=torch.float32)


def cost_terms(wm, cfg, zv, av, cands):
    """Full-horizon task and penalty terms for every candidate, exactly as plan() does."""
    K, T = cands.shape
    task = np.zeros(K)
    pen = np.zeros(K)
    with torch.no_grad():
        for i in range(K):
            z = zv.expand(1, -1, -1, -1).contiguous()
            prev = av[:, -1]
            ct = 0.0
            cp = 0.0
            for t in range(T):
                c = cands[i:i + 1, t:t + 1]
                a = torch.cat([av[:, 1:], c], dim=1).contiguous()
                z_next = wm.predictor(z, a)
                g = wm.readout(z_next)
                sp = torch.clamp(g[:, 2], min=0.0)
                ct += float(cfg.w_speed * (sp - cfg.target_speed).pow(2)
                            + cfg.gap_penalty * F.relu(cfg.gap_knee - g[:, 0]))
                cp += float(cfg.w_accel * float(c) ** 2
                            + cfg.w_jerk * (float(c) - float(prev)) ** 2)
                prev = c
                z = torch.cat([z[:, 1:], z_next.unsqueeze(1)], dim=1)
            task[i] = ct
            pen[i] = cp
    return task, pen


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
    print("E5 v2 : does the task term have enough spread to select?")
    print("=" * 78)

    sets = {"old(random 32)": FixedPlannerV2(wm.predictor, wm.readout, cfg,
                                             alignment="v2")._candidates,
            "grid(11)": grid_candidates(cfg, 11),
            "grid(31)": grid_candidates(cfg, 31)}

    # collect states from a real episode
    env = SUMODrivingEnv(Scenario(style=base_style()))
    pl0 = FixedPlannerV2(wm.predictor, wm.readout, cfg, alignment="v2")
    obs = env.reset(episode_seed=90040, spec_id="N")
    with torch.no_grad():
        z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
    zh = [z0] * H
    ah = [0.0] * H
    states = []
    for _ in range(24):
        if env.is_done():
            break
        zv = torch.stack(zh[-H:])[None]
        av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
        states.append((zv.clone(), av.clone()))
        with torch.no_grad():
            a, _ = pl0.plan(zv, av, float(env._ego_state()["speed"]))
        obs, info = env.step(a)
        with torch.no_grad():
            zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh.append(zn); ah.append(float(info["action"]))
    env.close()
    print(f"decision states collected: {len(states)}\n")

    summary = {}
    for name, cands in sets.items():
        ts, ps, margins, tots = [], [], [], []
        for zv, av in states:
            task, pen = cost_terms(wm, cfg, zv, av, cands)
            tot = task + pen
            ts.append(float(np.ptp(task)))
            ps.append(float(np.ptp(pen)))
            srt = np.sort(task)
            margins.append(float(srt[1] - srt[0]))
            tots.append(float(np.ptp(tot)))
        summary[name] = {
            "task_spread_mean": float(np.mean(ts)),
            "task_spread_min": float(np.min(ts)),
            "task_runner_up_margin_mean": float(np.mean(margins)),
            "task_runner_up_margin_min": float(np.min(margins)),
            "pen_spread_mean": float(np.mean(ps)),
            "total_spread_mean": float(np.mean(tots)),
            "n_candidates": int(cands.shape[0]),
        }
        s = summary[name]
        print(f"--- {name} ({s['n_candidates']} candidates) ---")
        print(f"  task spread            mean={s['task_spread_mean']:10.4f}  "
              f"min={s['task_spread_min']:10.4f}")
        print(f"  task runner-up margin  mean={s['task_runner_up_margin_mean']:10.4f}  "
              f"min={s['task_runner_up_margin_min']:10.4f}")
        print(f"  penalty spread         mean={s['pen_spread_mean']:10.4f}")
        print(f"  total spread           mean={s['total_spread_mean']:10.4f}")
        print()

    print("--- reading ---")
    g = summary["grid(31)"]
    print(f"  With a 31-level grid the task term's runner-up margin averages")
    print(f"  {g['task_runner_up_margin_mean']:.4f} (min {g['task_runner_up_margin_min']:.4f})")
    print(f"  against a task spread of {g['task_spread_mean']:.4f}.")
    if g["task_runner_up_margin_mean"] > 1e-3:
        print("  The margin is well above zero, so the task term identifies a preferred")
        print("  action with real separation. A change in the task term CAN therefore flip")
        print("  the selection, which is what section 10.3 requires to be measurable.")
        verdict = ("task term has usable selection margin with a fine grid; the earlier "
                   "pinning was a candidate-resolution artefact")
    else:
        print("  The margin is at floating-point scale, so the selection is effectively")
        print("  arbitrary and section 10.3 is NOT measurable in this stack.")
        verdict = "task term has no usable selection margin"

    print(f"\n  CAVEAT: this measures SELECTABILITY, not driving quality. A larger task")
    print(f"  spread does not mean the readout is accurate; the gap MAE of 46.95 m and the")
    print(f"  non-monotonic braking-side speed response both remain open.")

    rec = {"n_states": len(states), "per_set": summary, "verdict": verdict,
           "thresholds_or_weights_changed": False,
           "open_issues": ["readout gap MAE 46.95 m",
                           "braking-side speed response non-monotonic"],
           "scope": "bounded measurement; no threshold, weight, range or scenario changed"}
    with open(os.path.join(OUT, "task_term_selectability.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/task_term_selectability.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
