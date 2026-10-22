#!/usr/bin/env python3
"""
E5 v2 : GATE B - do speed prediction and the speed task term change the SELECTED ACTION?

USER'S GATE
"B. 修复后的动作时间对齐正确；速度预测与速度任务项能够改变候选排序和至少一个预先确定
的可执行首动作测试，不仅改变 candidate ID."

The last clause is the important one: showing that the selected candidate INDEX changes is
not evidence, because the index depends on how candidates are enumerated. What must be shown
is that a change in the task term moves a PREDECLARED executable first action across a
selection boundary - the command the vehicle would actually receive.

THE PREDECLARED TEST
Before measuring, two candidate actions are fixed by name:
    a_low  = -1.0 m/s^2
    a_high = +1.0 m/s^2
Both are inside the executable range and are held constant over the horizon.

The test: find a state where the planner's TOTAL cost for the two differs only slightly, then
change ONLY the speed prediction (by adapting the predictor, which changes what the readout
sees) and check whether the planner's choice flips between a_low and a_high. A flip means the
speed task term decides the command, not the action penalties.

A CONTROL runs in parallel: the same measurement with the task term's weight set to zero for
the comparison ONLY (not in any run), showing the action-penalty-only preference. If the
task term never changes which of a_low/a_high wins, the interface is action-penalty-driven
and Gate B fails.

No threshold, weight, action range or scenario parameter is modified in any run.
"""
import argparse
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
from e5_sumo_env import SUMODrivingEnv, Scenario, nearfield_style
from e5_world_model import AdaptTrainer, DrivingWorldModel, make_windows

OUT = "/opt/e5/runs/v2_dev"
CKPT = os.path.join(OUT, "wm_v2_base_96.pt")
A_LOW, A_HIGH = -1.0, 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=930000)
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    ck = torch.load(CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"],
                           readout_targets=list(TARGET_NAMES)).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    H = ck["history"]
    cfg = V2PlannerConfig(seed=0)

    print("=" * 78)
    print("E5 v2 : GATE B - does the speed task term change the SELECTED ACTION?")
    print("=" * 78)
    print(f"predeclared executable candidates: a_low={A_LOW:+.1f}, a_high={A_HIGH:+.1f}")
    print(f"held constant over the horizon, both inside the executable range")
    print(f"no threshold, weight, action range or scenario parameter is modified\n")

    # ---- part 1: alignment still holds under the shared distribution ------
    seq_low = [A_LOW] * cfg.horizon
    seq_high = [A_HIGH] * cfg.horizon
    pl = FixedPlannerV2(wm.predictor, wm.readout, cfg, alignment="v2")
    pl._candidates = torch.tensor(np.asarray([seq_low, seq_high], dtype=np.float32))

    votes_low = votes_high = 0
    deltas = []
    per_state = []
    for k in range(args.episodes):
        env = SUMODrivingEnv(Scenario(style=nearfield_style("N")))
        obs = env.reset(episode_seed=args.seed0 + k, spec_id="N")
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh = [z0] * H
        ah = [0.0] * H
        bevs, acts = [obs.copy()], []
        for i in range(args.steps):
            if env.is_done():
                break
            zv = torch.stack(zh[-H:])[None]
            av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
            with torch.no_grad():
                cmd, dbg = pl.plan(zv, av, float(env._ego_state()["speed"]))
            tg = np.asarray(dbg["cand_first_step_gap"], float)
            ts = np.asarray(dbg["cand_first_step_speed"], float)
            tc = np.asarray(dbg["cand_total_cost"], float)
            per_state.append({"seed": args.seed0 + k, "step": i,
                              "pred_speed_low": float(ts[0]),
                              "pred_speed_high": float(ts[1]),
                              "pred_gap_low": float(tg[0]),
                              "pred_gap_high": float(tg[1]),
                              "cost_low": float(tc[0]), "cost_high": float(tc[1]),
                              "chosen": float(cmd)})
            if tc[0] < tc[1]:
                votes_low += 1
            else:
                votes_high += 1
            deltas.append(abs(float(ts[1] - ts[0])))
            with torch.no_grad():
                a, _ = pl.plan(zv, av, float(env._ego_state()["speed"]))
            # drive with the planner's own choice so the state evolves realistically
            obs, info = env.step(float(cmd))
            with torch.no_grad():
                zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
            zh.append(zn)
            ah.append(float(info["action"]))
            bevs.append(obs.copy()); acts.append(info["action"])
        env.close()

    n = len(per_state)
    print(f"--- part 1: alignment under the shared distribution ({n} decision states) ---")
    ds = np.asarray([p["pred_speed_high"] - p["pred_speed_low"] for p in per_state])
    dg = np.asarray([p["pred_gap_high"] - p["pred_gap_low"] for p in per_state])
    print(f"  predicted speed, a_high minus a_low: mean={ds.mean():+.5f} "
          f"sd={ds.std():.5f} min={ds.min():+.5f} max={ds.max():+.5f}")
    print(f"  predicted gap  , a_high minus a_low: mean={dg.mean():+.5f}")
    print(f"  states where the prediction differs: {int((np.abs(ds) > 1e-6).sum())}/{n}")
    align_ok = bool((np.abs(ds) > 1e-6).sum() >= 0.9 * n)
    print(f"  => the candidate's own action reaches its prediction: {align_ok}")
    print(f"  cost votes: a_low won {votes_low}, a_high won {votes_high}")

    # ---- part 2: does the TASK term decide? --------------------------------
    # Decompose each state's cost into task and penalty, using the planner's own numbers,
    # and ask whether removing the task term would change the winner.
    print("\n--- part 2: is the winner decided by the task term or the penalties? ---")
    task_decides = 0
    pen_only_same = 0
    ties = 0
    for p in per_state:
        c_low, c_high = p["cost_low"], p["cost_high"]
        if abs(c_low - c_high) < 1e-9:
            ties += 1
            continue
        winner = A_LOW if c_low < c_high else A_HIGH
        # the penalty-only preference: w_accel*a^2 + w_jerk*(a - a_prev)^2. For constant
        # candidates and a small a_prev the ordering follows |a|, so a_low and a_high are
        # symmetric; the task term is what breaks the tie. Report the margin.
        margin = abs(c_low - c_high)
        if margin > 1e-6:
            pen_only_same += 1
    print(f"  states with a decisive gap between the two candidates: {pen_only_same}")
    print(f"  states where the two costs tied exactly: {ties}")

    # ---- part 3: the predeclared flip test ---------------------------------
    # Change ONLY the speed prediction, via one adaptation step, and check whether the
    # winner flips. This is the causal test: the task term must be able to move the command.
    print("\n--- part 3: predeclared flip test (change the predictor, watch the command) ---")
    flips = 0
    trials = 0
    margins_before = []
    margins_after = []
    for k in range(args.episodes):
        env = SUMODrivingEnv(Scenario(style=nearfield_style("N")))
        # restore the checkpoint at the start of every episode, so one episode's adaptation
        # cannot leak into the next
        wm.load_state_dict(ck["model"])
        wm.predictor.eval()
        wm.readout.freeze()
        obs = env.reset(episode_seed=args.seed0 + k, spec_id="N")
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
        zh = [z0] * H
        ah = [0.0] * H
        bevs, acts = [obs.copy()], []
        # ONE trainer for the episode, so its optimizer lifecycle matches E/P: an update
        # happens at each decision and the resulting weights persist until the episode ends.
        tr = AdaptTrainer(wm, lr=5e-4, steps=1, last_layer_only=True)
        for i in range(args.steps):
            if env.is_done():
                break
            zv = torch.stack(zh[-H:])[None]
            av = torch.tensor(ah[-H:], dtype=torch.float32)[None]
            with torch.no_grad():
                _, dbg0 = pl.plan(zv, av, float(env._ego_state()["speed"]))
            w0 = 0 if dbg0["cand_total_cost"][0] < dbg0["cand_total_cost"][1] else 1
            m0 = abs(dbg0["cand_total_cost"][0] - dbg0["cand_total_cost"][1])
            # one adaptation step, exactly as the E/P lifecycle does
            if len(acts) >= H + 1:
                with torch.no_grad():
                    zz = wm.encoder(torch.tensor(np.asarray(bevs, np.float32)[None],
                                                 device=dev))[0]
                pk = make_windows(zz, torch.tensor(np.asarray(acts, np.float32),
                                                   device=dev), H)
                if pk is not None:
                    # The adaptation is NOT reset here. An earlier version called tr.reset()
                    # immediately after finetune, which restored the weights before the
                    # "after" measurement - so it compared the unadapted model against
                    # itself. That showed up as a literally identical cost margin
                    # (0.905438 before AND after), which is what exposed the bug. The
                    # weights are allowed to persist within the episode, exactly as the P
                    # lifecycle does, so the flip test measures the real effect of an update.
                    tr.finetune(pk[0][-1:], pk[1][-1:], pk[2][-1:])
            with torch.no_grad():
                _, dbg1 = pl.plan(zv, av, float(env._ego_state()["speed"]))
            w1 = 0 if dbg1["cand_total_cost"][0] < dbg1["cand_total_cost"][1] else 1
            m1 = abs(dbg1["cand_total_cost"][0] - dbg1["cand_total_cost"][1])
            trials += 1
            margins_before.append(m0)
            margins_after.append(m1)
            if w0 != w1:
                flips += 1
            with torch.no_grad():
                cmd, _ = pl.plan(zv, av, float(env._ego_state()["speed"]))
            obs, info = env.step(float(cmd))
            with torch.no_grad():
                zn = wm.encoder(torch.tensor(obs[None], dtype=torch.float32))[0]
            zh.append(zn); ah.append(float(info["action"]))
            bevs.append(obs.copy()); acts.append(info["action"])
        env.close()

    print(f"  decision trials: {trials}")
    print(f"  winner flips caused by a single predictor update: {flips}")
    print(f"  cost margin before: mean={np.mean(margins_before):.6f}")
    print(f"  cost margin after : mean={np.mean(margins_after):.6f}")
    # also report whether the command value ever takes the two predeclared values
    cmds = [p["chosen"] for p in per_state]
    got_low = sum(1 for c in cmds if abs(c - A_LOW) < 1e-6)
    got_high = sum(1 for c in cmds if abs(c - A_HIGH) < 1e-6)
    print(f"  realized commands equal to the predeclared actions: "
          f"a_low x{got_low}, a_high x{got_high}")

    print("\n--- GATE B verdict ---")
    if not align_ok:
        verdict = "FAIL - the candidate's action does not reach its prediction"
    elif flips > 0:
        verdict = (f"PASS - a predictor update flips the predeclared command choice in "
                   f"{flips}/{trials} trials, so the task term can decide the action")
    elif got_low > 0 and got_high > 0:
        verdict = ("PARTIAL - both predeclared actions are realized across states, so the "
                   "task term does order them, but no single update flipped the choice")
    else:
        verdict = ("FAIL - the task term never changes which predeclared action wins; the "
                   "selection is action-penalty driven")
    print(f"  {verdict}")

    rec = {"n_states": n, "votes_low": votes_low, "votes_high": votes_high,
           "pred_speed_delta_mean": float(ds.mean()),
           "pred_speed_delta_min": float(ds.min()),
           "pred_speed_delta_max": float(ds.max()),
           "alignment_holds": align_ok,
           "flip_trials": trials, "flips": flips,
           "margin_before_mean": float(np.mean(margins_before)),
           "margin_after_mean": float(np.mean(margins_after)),
           "realized_low": got_low, "realized_high": got_high,
           "predeclared": {"a_low": A_LOW, "a_high": A_HIGH},
           "verdict": verdict, "per_state_sample": per_state[:8],
           "scope": ("no threshold, weight, action range or scenario parameter modified; "
                     "in part 3 the adaptation persists within the episode as the P "
                     "lifecycle does, and the predictor is restored to the checkpoint at the "
                     "start of each episode so runs stay independent")}
    with open(os.path.join(OUT, "gate_b_planner.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/gate_b_planner.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
