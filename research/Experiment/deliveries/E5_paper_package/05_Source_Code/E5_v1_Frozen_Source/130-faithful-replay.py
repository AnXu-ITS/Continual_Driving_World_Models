#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (B) : faithful replay of the P arm's ADAPTATION HISTORY, with the
planner's predicted values recorded.

WHY THE EARLIER REPLAY COULD NOT ANSWER THE QUESTION
A replay from FRESH base weights does not reproduce the stored P trajectory, because the
formal P arm carries 2,052 accumulated adaptation steps across the preceding episodes and
blocks. That was verified: the same replayer reproduces the F arm bit-for-bit (12/12
episodes, max|dgap| = 0.000e+00) but diverges on P. So a fresh-model replay answers a
different question.

WHAT THIS DOES INSTEAD
Replays the SAME bounded sequence the formal run used - N block (12 episodes, adapting),
then S block (12 episodes, adapting) - with the SAME seeds, starting from the SAME frozen
snapshot, applying P's lifecycle (weights persist, recent window clears each episode).
That reconstructs the state in which the stall actually occurred.

It then MEASURES the two quantities the planner's cost depends on:

    cost = w_accel*a^2 + w_speed*(v_pred - 28)^2 + w_jerk*(a - a_prev)^2
           + 40*relu(3.0 - gap_pred)

	* predicted gap  -> if the readout predicts a gap below 3 m, the penalty dominates
	                    and the planner brakes hard regardless of the real situation
	* predicted speed -> if the readout predicts a speed far below the 28 m/s target,
	                    the speed term alone drives sustained braking

and compares them against the OBSERVED values, so a collapse is visible as a divergence
rather than inferred.

SCOPE AND CONSTRAINTS
This is a bounded deterministic diagnostic on a FROZEN snapshot, explicitly authorised
("有限的、确定性重放... 使用原始配置、模型快照和固定初态"). It writes only to
/opt/e5/runs/diag_geom, does not modify the formal records, adds no seeds, and changes no
statistical convention.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import egocentric_geometry
from verify_ep_lifecycle import Method

OUT = "/opt/e5/runs/diag_geom"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
TARGET_SPEED = 28.0


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_block(env, wm, planner, meth, style_name, seeds, dev, trace_out=None):
    """One block with the method's adaptation lifecycle applied."""
    recs = []
    for k, ep_seed in enumerate(seeds):
        meth.episode_begin()
        obs = env.reset(episode_seed=ep_seed, spec_id=style_name)
        H = wm.history
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                         device=dev))[0]
        z_hist = [z0] * H
        a_hist = [0.0] * H
        obs_buf, act_buf, geo_buf = [obs.copy()], [], []
        speeds, gaps = [], []
        steps = []
        # `episode_metrics` expects the FULL per-step info log, not the final entry:
        # it reads i["ego_after"]["speed"] for every i. Passing the last dict raised
        # "TypeError: string indices must be integers" because iterating a dict yields
        # its keys.
        log = []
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
            geo_buf.append(g)
            log.append(info)
            speeds.append(float(info["ego_after"]["speed"]))
            gaps.append(float(g[0]))
            steps.append({
                "step": len(steps),
                "ego_speed": float(info["ego_after"]["speed"]),
                "requested": float(a),
                "realized": float(info["action"]),
                "observed_gap_centre": float(g[0]),
                "observed_rel_speed": float(g[1]),
                "best_cost": dbg.get("best_cost"),
                "cost_mean": dbg.get("cost_mean"),
                "cost_std": dbg.get("cost_std"),
                "best_index": dbg.get("best_index"),
                "PRED_GAP": dbg.get("readout_first_step_gap"),
                "PRED_SPEED": dbg.get("readout_first_step_speed"),
            })
            # ---- P's adaptation lifecycle, unchanged -----------------------
            if len(act_buf) >= H + 1:
                meth.recent_window = list(range(max(0, len(act_buf) - 5),
                                                len(act_buf)))
                o = np.asarray(obs_buf, dtype=np.float32)
                ac = np.asarray(act_buf, dtype=np.float32)
                from verify_ep_lifecycle import z_targets_for
                pack = z_targets_for(meth.wm, o, ac, dev)
                if pack is not None:
                    meth.adapt(*pack)
        m = env.episode_metrics(log)
        recs.append({"episode": k, "episode_seed": ep_seed,
                     "distance": float(m["distance"]),
                     "min_speed": float(m["min_speed"]),
                     "mean_speed": float(m["mean_speed"]),
                     "stall_frac": float(np.mean(np.asarray(speeds) < 0.5)),
                     "adapt_calls": int(meth.n_adapt_calls)})
        if trace_out is not None:
            trace_out.append({"episode": k, "episode_seed": ep_seed, "steps": steps})
        meth.episode_end()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--method", default="P")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(BASE_CKPT, map_location=dev)
    base_state = ck["model"]
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(base_state)
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    meth = Method(args.method, wm, base_state)

    b = args.bundle
    n_seeds = [700000 + 1000 * b + 0 + k for k in range(args.episodes)]
    s_seeds = [700000 + 1000 * b + 500 + k for k in range(args.episodes)]

    print("=" * 78)
    print(f"E5 DIAGNOSTIC (B) : faithful {args.method} replay with adaptation history")
    print("=" * 78)
    print(f"base snapshot sha256 prefix = {sha256_file(BASE_CKPT)[:16]}")
    print(f"bundle {b}; N seeds {n_seeds[0]}..{n_seeds[-1]}; "
          f"S seeds {s_seeds[0]}..{s_seeds[-1]}")
    print(f"method lifecycle: {args.method} "
          f"({'weights persist' if args.method == 'P' else 'reset each episode'})\n")

    n_env = SUMODrivingEnv(Scenario(style=base_style()))
    print("--- replaying N block (adaptation ON) ---")
    n_recs = run_block(n_env, wm, planner, meth, "N", n_seeds, dev)
    n_env.close()
    print(f"  N done: adapt_calls total = {meth.n_adapt_calls}")

    s_env = SUMODrivingEnv(Scenario(style=shift_style()))
    print("--- replaying S block (adaptation ON), tracing every step ---")
    trace = []
    s_recs = run_block(s_env, wm, planner, meth, "S", s_seeds, dev, trace_out=trace)
    s_env.close()

    # ---- validate against the stored formal record -------------------------
    fn = f"/opt/e5/runs/formal1/formal1_{args.method}_bundle{b:02d}.json"
    stored = json.load(open(fn))
    stored_S = {e["episode_seed"]: e for e in stored["ep_S"]}
    print("\n--- validation against the STORED formal record (S block) ---")
    print(f"{'seed':>8} | {'stall_frac':>10} {'stored':>10} | {'distance':>10} {'stored':>10}")
    matched = 0
    for r in s_recs:
        st = stored_S.get(r["episode_seed"])
        if st is None:
            continue
        sg = np.asarray(st["geometry"], float)
        st_stall = float((sg[:, 2] < 0.5).mean())
        st_dist = float(st["metrics"]["distance"])
        ok = abs(st_stall - r["stall_frac"]) < 1e-6 and abs(st_dist - r["distance"]) < 1e-3
        matched += int(ok)
        print(f"{r['episode_seed']:>8} | {r['stall_frac']:>10.3f} {st_stall:>10.3f} | "
              f"{r['distance']:>10.2f} {st_dist:>10.2f}  {'MATCH' if ok else 'DIFF'}")
    print(f"\n  matched {matched}/{len(s_recs)} episodes")
    reproduced = matched == len(s_recs)

    # ---- mechanism measurement --------------------------------------------
    print("\n--- PLANNER PREDICTED vs OBSERVED (the cost's two inputs) ---")
    all_steps = [s for t in trace for s in t["steps"]]
    pg = np.array([s["PRED_GAP"] for s in all_steps if s["PRED_GAP"] is not None])
    ps = np.array([s["PRED_SPEED"] for s in all_steps if s["PRED_SPEED"] is not None])
    og = np.array([s["observed_gap_centre"] for s in all_steps])
    ov = np.array([s["ego_speed"] for s in all_steps])
    acts = np.array([s["realized"] for s in all_steps])
    print(f"  PREDICTED gap   : mean={pg.mean():7.2f}  min={pg.min():7.2f}  "
          f"p05={np.percentile(pg,5):7.2f}")
    print(f"  OBSERVED  gap   : mean={og.mean():7.2f}  min={og.min():7.2f}")
    print(f"  PREDICTED speed : mean={ps.mean():7.2f}  min={ps.min():7.2f}  "
          f"p05={np.percentile(ps,5):7.2f}   (target {TARGET_SPEED})")
    print(f"  OBSERVED  speed : mean={ov.mean():7.2f}  min={ov.min():7.2f}")
    print(f"  realized action : mean={acts.mean():+7.3f}  "
          f"frac_braking={float((acts < -0.5).mean()):.3f}")

    # split by whether the vehicle was moving
    moving = ov > 1.0
    if moving.any():
        print(f"\n  while ego was MOVING ({int(moving.sum())} steps):")
        print(f"    PREDICTED speed mean={ps[moving].mean():.2f}  "
              f"OBSERVED speed mean={ov[moving].mean():.2f}  "
              f"realized action mean={acts[moving].mean():+.3f}")
        print(f"    PREDICTED gap   mean={pg[moving].mean():.2f}  "
              f"OBSERVED gap mean={og[moving].mean():.2f}")
        # how often is the predicted gap below the cost's 3 m penalty knee?
        below3 = float((pg[moving] < 3.0).mean())
        print(f"    predicted gap < 3.0 m (the cost's penalty knee): "
              f"{100*below3:.1f}% of moving steps")
        # how far below target is the predicted speed?
        print(f"    predicted speed below target by: "
              f"{(TARGET_SPEED - ps[moving].mean()):.2f} m/s on average")

    print("\n--- mechanism verdict ---")
    verdicts = {}
    if pg.size and moving.any():
        v = {}
        v["M2a_pred_gap_below_penalty_knee"] = {
            "frac_moving_steps": float((pg[moving] < 3.0).mean()),
            "supported": bool((pg[moving] < 3.0).mean() > 0.5)}
        v["M1_pred_speed_collapse"] = {
            "pred_speed_mean_moving": float(ps[moving].mean()),
            "observed_speed_mean_moving": float(ov[moving].mean()),
            "gap_to_target": float(TARGET_SPEED - ps[moving].mean()),
            "supported": bool(ps[moving].mean() < 0.5 * TARGET_SPEED)}
        verdicts = v
        for k, vv in v.items():
            print(f"  {k}: {vv}")

    rec = {"method": args.method, "bundle": b,
           "base_ckpt_sha256_prefix": sha256_file(BASE_CKPT)[:16],
           "n_seeds": n_seeds, "s_seeds": s_seeds,
           "reproduced_stored_record": bool(reproduced),
           "episodes_matched": matched, "episodes_total": len(s_recs),
           "adapt_calls_total": int(meth.n_adapt_calls),
           "pred_gap": {"mean": float(pg.mean()), "min": float(pg.min()),
                        "p05": float(np.percentile(pg, 5))} if pg.size else None,
           "obs_gap": {"mean": float(og.mean()), "min": float(og.min())},
           "pred_speed": {"mean": float(ps.mean()), "min": float(ps.min()),
                          "p05": float(np.percentile(ps, 5))} if ps.size else None,
           "obs_speed": {"mean": float(ov.mean()), "min": float(ov.min())},
           "realized_action_mean": float(acts.mean()),
           "frac_braking": float((acts < -0.5).mean()),
           "target_speed": TARGET_SPEED,
           "mechanism_verdicts": verdicts,
           "scope": ("bounded deterministic diagnostic on a frozen snapshot; authorised "
                     "limited replay; original formal records unmodified; no new seeds; "
                     "no statistical convention changed"),
           "trace": trace}
    p = os.path.join(args.out, f"preplay_{args.method}_b{b}_S.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
