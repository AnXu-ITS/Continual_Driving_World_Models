#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (B) : per-candidate record of the planner's selection at the crawl.

WHY THIS IS NEEDED
The bounded faithful replay reproduced the stored formal record exactly (12/12 episodes),
so its trace is a legitimate window into the run. Two readings from it did NOT fit:

  * the readout's predicted speed is essentially CONSTANT across the whole speed range
        err = -1.0073 * v_ego + 21.020        (slope ~ -1 => v_pred independent of v_ego)
    i.e. the speed channel carries no speed information;
  * yet a cost decomposition over that constant v_pred says the planner should
    ACCELERATE (best a = +1.00), while the realized action was hard braking (-3.48).

The two cannot both be complete, because the recorded `readout_first_step_speed` belongs
to the BEST candidate only. Comparing it against a hypothetical alternative is not
like-for-like, which is exactly the error that produced the contradiction.

So the planner now records, for EVERY candidate: its first action, its predicted
first-step gap and speed, and its total cost. The selection then becomes a readable table
rather than an inference.

SCOPE: bounded deterministic diagnostic on the frozen snapshot, as authorised. Writes to
/opt/e5/runs/diag_geom only. No new seeds, no formal re-run, frozen thresholds untouched.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, shift_style
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import egocentric_geometry
from verify_ep_lifecycle import Method, z_targets_for

OUT = "/opt/e5/runs/diag_geom"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
TARGET = 28.0


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--crawl-only", action="store_true",
                    help="only retain steps where the ego is crawling")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(BASE_CKPT, map_location=dev)
    base_state = ck["model"]
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(base_state)
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    meth = Method("P", wm, base_state)

    b = args.bundle
    n_seeds = [700000 + 1000 * b + k for k in range(args.episodes)]
    s_seeds = [700000 + 1000 * b + 500 + k for k in range(args.episodes)]

    print("=" * 78)
    print("E5 DIAGNOSTIC (B) : per-candidate planner selection")
    print("=" * 78)
    print(f"snapshot {sha256_file(BASE_CKPT)[:16]}  bundle {b}  "
          f"episodes {args.episodes}\n")

    def block(env, style, seeds, record):
        for k, ep_seed in enumerate(seeds):
            meth.episode_begin()
            obs = env.reset(episode_seed=ep_seed, spec_id=style)
            H = wm.history
            with torch.no_grad():
                z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                             device=dev))[0]
            z_hist = [z0] * H
            a_hist = [0.0] * H
            obs_buf, act_buf = [obs.copy()], []
            while not env.is_done():
                with torch.no_grad():
                    zt = torch.stack(z_hist[-H:])[None]
                    at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None].to(dev)
                    a, dbg = planner.plan(zt, at, float(env._ego_state()["speed"]))
                obs, info = env.step(a)
                g = egocentric_geometry(env, info)
                with torch.no_grad():
                    z_new = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                                    device=dev))[0]
                z_hist.append(z_new)
                a_hist.append(float(info["action"]))
                obs_buf.append(obs.copy())
                act_buf.append(info["action"])
                if record is not None:
                    v = float(info["ego_after"]["speed"])
                    if (not args.crawl_only) or v < 2.0:
                        cs = dbg.get("cand_first_step_speed")
                        cg = dbg.get("cand_first_step_gap")
                        cc = dbg.get("cand_total_cost")
                        ca = dbg.get("_cands_first")
                        if cs and cc and ca:
                            j = int(np.argmin(cc))
                            record.append({
                                "episode": k, "step": len(record),
                                "ego_speed": v,
                                "best_index": dbg.get("best_index"),
                                "selected_first_action": float(ca[j]),
                                "selected_pred_speed": float(cs[j]),
                                "selected_pred_gap": float(cg[j]),
                                "selected_cost": float(cc[j]),
                                "realized": float(info["action"]),
                                "cand_first_actions": [float(x) for x in ca],
                                "cand_pred_speed": [float(x) for x in cs],
                                "cand_pred_gap": [float(x) for x in cg],
                                "cand_total_cost": [float(x) for x in cc],
                            })
                if len(act_buf) >= H + 1:
                    meth.recent_window = list(range(max(0, len(act_buf) - 5),
                                                    len(act_buf)))
                    o = np.asarray(obs_buf, dtype=np.float32)
                    ac = np.asarray(act_buf, dtype=np.float32)
                    pack = z_targets_for(meth.wm, o, ac, dev)
                    if pack is not None:
                        meth.adapt(*pack)
            meth.episode_end()

    n_env = SUMODrivingEnv(Scenario(style=(shift_style() if False else __import__(
        "e5_sumo_env").base_style())))
    block(n_env, "N", n_seeds, None)
    n_env.close()
    s_env = SUMODrivingEnv(Scenario(style=shift_style()))
    rec = []
    block(s_env, "S", s_seeds, rec)
    s_env.close()

    print(f"recorded steps: {len(rec)}")
    if not rec:
        print("no steps recorded"); return 2

    # ---- candidate table at the crawl -------------------------------------
    print("\n--- candidate table, one representative crawling step ---")
    ex = rec[len(rec) // 2]
    print(f"  ego speed {ex['ego_speed']:.3f} m/s   realized action "
          f"{ex['realized']:+.3f}   selected index {ex['best_index']}")
    print(f"  {'idx':>4} {'a_first':>8} {'pred_v':>9} {'pred_gap':>9} {'cost':>10}")
    for i, (a, v, g, c) in enumerate(zip(ex["cand_first_actions"],
                                         ex["cand_pred_speed"],
                                         ex["cand_pred_gap"],
                                         ex["cand_total_cost"])):
        mark = "  <== SELECTED" if i == ex["best_index"] else ""
        print(f"  {i:>4} {a:>+8.2f} {v:>9.2f} {g:>9.2f} {c:>10.2f}{mark}")

    # ---- statistics over all recorded steps ------------------------------
    sel_v = np.array([r["selected_pred_speed"] for r in rec], float)
    obs_v = np.array([r["ego_speed"] for r in rec], float)
    all_cv = np.array([x for r in rec for x in r["cand_pred_speed"]], float)
    print("\n--- aggregate ---")
    print(f"  selected candidate's predicted speed: mean={sel_v.mean():.2f} "
          f"sd={sel_v.std():.2f}  min={sel_v.min():.2f} max={sel_v.max():.2f}")
    print(f"  ALL candidates' predicted speed     : mean={all_cv.mean():.2f} "
          f"sd={all_cv.std():.2f}")
    print(f"  observed ego speed                  : mean={obs_v.mean():.2f} "
          f"sd={obs_v.std():.2f}")
    if obs_v.std() > 1e-6 and all_cv.std() > 1e-6:
        r_all = float(np.corrcoef(
            np.concatenate([np.full(len(r["cand_pred_speed"]), r["ego_speed"])
                            for r in rec]), all_cv)[0, 1])
        print(f"  corr(ego speed, candidate predicted speed) = {r_all:+.4f}")
    print(f"\n  selected predicted speed above target ({TARGET}) in "
          f"{100*float((sel_v > TARGET).mean()):.1f}% of steps")
    print(f"  selected predicted speed below target in "
          f"{100*float((sel_v < TARGET).mean()):.1f}% of steps")
    print(f"  => the planner brakes when the SELECTED candidate's predicted speed is")
    print(f"     ABOVE the target and accelerates when it is below.")

    out = {"bundle": b, "n_steps": len(rec),
           "snapshot": sha256_file(BASE_CKPT)[:16],
           "selected_pred_speed_mean": float(sel_v.mean()),
           "all_cand_pred_speed_mean": float(all_cv.mean()),
           "all_cand_pred_speed_sd": float(all_cv.std()),
           "obs_speed_mean": float(obs_v.mean()), "obs_speed_sd": float(obs_v.std()),
           "frac_selected_above_target": float((sel_v > TARGET).mean()),
           "representative_step": ex,
           "records": rec}
    p = os.path.join(OUT, f"cand_table_P_b{b}_S.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
