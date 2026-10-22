#!/usr/bin/env python3
"""
E5 v2 : diagnose why the planner always emits a=0.

THE OBSERVATION
With the v2 checkpoint, the planner returned exactly 0.0 for every method, every seed and
every step (command std = 0.0000). Candidate index 1 in the fixed set is the all-zero
sequence, so "always 0.0" means candidate 1 WON every decision. That is not the same as
"the readout is broken": it can happen for two very different reasons, and they have
different fixes.

  H_COST   the cost's action penalties make a=0 the cheapest option regardless of the task
           term. With v_accel = 0.6*a^2 and the jerk term, a=0 is cheap unless the task term
           pulls elsewhere; if the readout's speed prediction sits far below target for ALL
           candidates, the speed term cannot distinguish them and the penalty decides.

  H_READ   the readout's predictions barely vary across candidates, so the task term has
           almost no spread and cannot outvote the penalties even in principle.

Both were hinted at: the predicted speed sits near 15 m/s against a 28 m/s target (so the
speed term is ~34 for every candidate), and the gap MAE is 46.95 m.

WHAT THIS MEASURES
  1. the task term's spread vs the action terms' spread, per decision - the ratio decides
     which hypothesis holds;
  2. whether a candidate that is NOT a=0 would win if the task term were the only term;
  3. the predicted speed/target relationship, which sets the speed term's offset.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_geometry_v2 import TARGET_NAMES, closing_speed, read_step
from e5_planner_v2 import FixedPlannerV2, V2PlannerConfig
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style
from e5_world_model import DrivingWorldModel

OUT = "/opt/e5/runs/v2_dev"
V2_CKPT = os.path.join(OUT, "wm_v2_base.pt")
TARGET = 28.0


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
    print("E5 v2 : why does the planner always emit a=0?")
    print("=" * 78)

    # build a realistic history by rolling out with the v2 planner
    env = SUMODrivingEnv(Scenario(style=base_style()))
    pl = FixedPlannerV2(wm.predictor, wm.readout, cfg, alignment="v2")
    obs = env.reset(episode_seed=90020, spec_id="N")
    with torch.no_grad():
        z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
    zh = [z0] * H
    ah = [0.0] * H
    for _ in range(H + 4):
        with torch.no_grad():
            zv = torch.stack(zh[-H:])[None]
            av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
            a, _ = pl.plan(zv, av, float(env._ego_state()["speed"]))
        obs, info = env.step(a)
        with torch.no_grad():
            zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh.append(zn); ah.append(float(info["action"]))
    env.close()
    zv = torch.stack(zh[-H:])[None]
    av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
    print(f"history: executed actions {[round(x,3) for x in ah[-H:]]}, "
          f"ego speed {info['ego_after']['speed']:.2f} m/s\n")

    # decompose the cost per candidate over the FULL horizon, exactly as plan() does
    K, T = cfg.n_candidates, cfg.horizon
    cands = pl._candidates
    task = np.zeros(K)
    pen = np.zeros(K)
    pred_speed_first = np.zeros(K)
    pred_gap_first = np.zeros(K)
    with torch.no_grad():
        for i in range(K):
            z = zv.expand(1, -1, -1, -1).contiguous()
            a = av.clone()
            prev = av[:, -1]
            c_task = 0.0
            c_pen = 0.0
            for t in range(T):
                c = cands[i:i + 1, t:t + 1]
                a = torch.cat([av[:, 1:], c], dim=1).contiguous()
                z_next = wm.predictor(z, a)
                g = wm.readout(z_next)
                if t == 0:
                    pred_gap_first[i] = float(g[0, 0])
                    pred_speed_first[i] = float(g[0, 2])
                sp = torch.clamp(g[:, 2], min=0.0)
                c_task += float(cfg.w_speed * (sp - cfg.target_speed).pow(2)
                                + cfg.gap_penalty * F.relu(cfg.gap_knee - g[:, 0]))
                c_pen += float(cfg.w_accel * float(c) ** 2
                               + cfg.w_jerk * (float(c) - float(prev)) ** 2)
                prev = c
                z = torch.cat([z[:, 1:], z_next.unsqueeze(1)], dim=1)
            task[i] = c_task
            pen[i] = c_pen
    total = task + pen
    best = int(np.argmin(total))

    print("--- cost decomposition over all %d candidates ---" % K)
    print(f"  task term : mean={task.mean():9.4f}  sd={task.std():8.4f}  "
          f"range={np.ptp(task):8.4f}")
    print(f"  penalty   : mean={pen.mean():9.4f}  sd={pen.std():8.4f}  "
          f"range={np.ptp(pen):8.4f}")
    print(f"  total     : mean={total.mean():9.4f}  range={np.ptp(total):8.4f}")
    print(f"  argmin of total = candidate {best} (first action {cands[best,0]:+.3f})")
    print(f"  argmin of task  = candidate {int(np.argmin(task))} "
          f"(first action {cands[int(np.argmin(task)),0]:+.3f})")
    print(f"  argmin of pen   = candidate {int(np.argmin(pen))} "
          f"(first action {cands[int(np.argmin(pen)),0]:+.3f})")

    print("\n--- predicted values at step 0 ---")
    print(f"  predicted speed: mean={pred_speed_first.mean():.2f} "
          f"range={np.ptp(pred_speed_first):.4f}")
    print(f"  predicted gap  : mean={pred_gap_first.mean():.2f} "
          f"range={np.ptp(pred_gap_first):.4f}")
    print(f"  gap penalty active (gap<{cfg.gap_knee}): "
          f"{int((pred_gap_first < cfg.gap_knee).sum())}/{K} candidates")

    # first 6 candidates side by side
    print("\n--- first 6 candidates ---")
    print(f"  {'i':>3} {'a0':>7} {'pred_v':>9} {'pred_gap':>9} {'task':>10} "
          f"{'pen':>9} {'total':>10}")
    for i in range(6):
        print(f"  {i:>3} {cands[i,0]:>+7.2f} {pred_speed_first[i]:>9.3f} "
              f"{pred_gap_first[i]:>9.3f} {task[i]:>10.3f} {pen[i]:>9.3f} "
              f"{total[i]:>10.3f}")

    print("\n--- which hypothesis holds? ---")
    # H_COST: penalty spread dominates and a=0 is a penalty minimum
    pen_dom = np.ptp(pen) > np.ptp(task)
    zero_is_pen_winner = int(np.argmin(pen)) == 1
    task_speed = pred_speed_first.mean()
    print(f"  penalty spread ({np.ptp(pen):.3f}) > task spread ({np.ptp(task):.3f}): "
          f"{pen_dom}")
    print(f"  a=0 (candidate 1) is the PENALTY minimum: {zero_is_pen_winner}")
    print(f"  mean predicted speed = {task_speed:.2f} vs target {TARGET} -> "
          f"speed term baseline ~{cfg.w_speed*(task_speed-TARGET)**2:.2f}")
    print(f"  task-term spread is {np.ptp(task):.4f}, i.e. "
          f"{100*np.ptp(task)/max(1e-9,abs(task.mean())):.1f}% of its own mean")

    if pen_dom and zero_is_pen_winner and np.ptp(task) < np.ptp(pen):
        verdict = ("H_COST: the action penalty dominates and a=0 is its minimum, so the "
                   "task term cannot change the selection at this readout quality. The "
                   "fix is readout quality (task spread) or cost weighting, NOT the "
                   "alignment, which is already verified.")
    elif np.ptp(task) < 1e-3:
        verdict = ("H_READ: the task term barely varies across candidates, so it cannot "
                   "outvote the penalties under any weighting.")
    else:
        verdict = "MIXED: report the measured spreads and argmins as-is."
    print(f"\n  VERDICT: {verdict}")

    rec = {"n_candidates": K, "horizon": T,
           "task_mean": float(task.mean()), "task_range": float(np.ptp(task)),
           "pen_mean": float(pen.mean()), "pen_range": float(np.ptp(pen)),
           "total_range": float(np.ptp(total)),
           "argmin_total": best, "argmin_task": int(np.argmin(task)),
           "argmin_pen": int(np.argmin(pen)),
           "first_action_of_argmin_total": float(cands[best, 0]),
           "pred_speed_mean": float(pred_speed_first.mean()),
           "pred_speed_range": float(np.ptp(pred_speed_first)),
           "pred_gap_mean": float(pred_gap_first.mean()),
           "target_speed": TARGET, "verdict": verdict,
           "scope": "diagnostic; no simulator change, no threshold change"}
    p = os.path.join(OUT, "planner_zero_diagnosis.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
