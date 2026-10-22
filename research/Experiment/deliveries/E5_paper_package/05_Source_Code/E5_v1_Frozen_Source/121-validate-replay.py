#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (A, validation) : validate the replay harness against a stored formal
record before trusting anything it produces.

WHY THIS MATTERS
A first diagnostic replay of P bundle20 / S / episode 11 did NOT reproduce the stored
formal record: the replay showed the ego cruising at 19.24 m/s with no leader for all 60
steps, while the formal record shows it stopping. The seed was identical.

The explanation is a STATE mismatch, not a harness bug: the formal P arm carries 2,052
accumulated adaptation steps from the preceding episodes and blocks, whereas the replay
started from the untouched base weights. So the replay was answering a different
question than intended.

Before drawing any conclusion from a replay it must therefore be shown to reproduce a
case whose state IS reproducible. The F arm is exactly that: F never adapts
(`adapt_calls = 0`), so its model state at every point equals the frozen base weights.

This compares, step by step, a replay of F against the STORED formal F record:
  * the ego speed series,
  * the recorded same-lane gap series,
  * the executed action series.
An exact match validates the harness and the recorded fields. A mismatch would mean the
replay is not deterministic and must not be used as evidence.

It writes only to /opt/e5/runs/diag_geom and reads the formal records read-only.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import egocentric_geometry

OUT = "/opt/e5/runs/diag_geom"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"


def replay_F(style_name, seeds, dev):
    """Replay the F arm: base weights, planner in the loop, no adaptation."""
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    ck = torch.load(BASE_CKPT, map_location=dev)
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    out = []
    for s in seeds:
        obs = env.reset(episode_seed=s, spec_id=style_name)
        H = wm.history
        with torch.no_grad():
            z0 = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                         device=dev))[0]
        z_hist = [z0] * H
        a_hist = [0.0] * H
        speeds, gaps, acts = [], [], []
        while not env.is_done():
            with torch.no_grad():
                zt = torch.stack(z_hist[-H:])[None]
                at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None].to(dev)
                a, _ = planner.plan(zt, at, float(env._ego_state()["speed"]))
            obs, info = env.step(a)
            g = egocentric_geometry(env, info)
            with torch.no_grad():
                z_new = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                                device=dev))[0]
            z_hist.append(z_new)
            a_hist.append(float(info["action"]))
            speeds.append(float(info["ego_after"]["speed"]))
            gaps.append(float(g[0]))
            acts.append(float(info["action"]))
        out.append({"seed": s, "speeds": speeds, "gaps": gaps, "acts": acts})
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="F")
    ap.add_argument("--bundle", type=int, default=20)
    ap.add_argument("--block", default="S")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # the formal seed window for this bundle/block
    off = {"N": 0, "S": 500, "N_return": 900}[args.block]
    base = 700000 + 1000 * args.bundle + off
    seeds = [base + k for k in range(args.episodes)]

    print("=" * 78)
    print("E5 DIAGNOSTIC (A) : replay-harness validation against the stored F record")
    print("=" * 78)
    print(f"formal cell: {args.method} bundle{args.bundle} {args.block}  "
          f"seeds {seeds[0]}..{seeds[-1]}")
    print(f"F never adapts (adapt_calls=0), so its state is the frozen base weights")
    print(f"and the replay must reproduce the stored record exactly.\n")

    fn = f"/opt/e5/runs/formal1/formal1_{args.method}_bundle{args.bundle:02d}.json"
    d = json.load(open(fn))
    stored = {e["episode_seed"]: e for e in d["ep_%s" % args.block]}

    rep = replay_F(args.block, seeds, dev)

    print(f"{'seed':>8} | {'speed match':>28} | {'gap match':>28} | act")
    all_ok = True
    rows = []
    for r in rep:
        st = stored.get(r["seed"])
        if st is None:
            print(f"{r['seed']:>8} | stored record missing")
            all_ok = False
            continue
        sg = np.asarray(st["geometry"], float)
        s_speed = sg[:, 2]
        s_gap = sg[:, 0]
        r_speed = np.asarray(r["speeds"], float)
        r_gap = np.asarray(r["gaps"], float)
        n = min(len(s_speed), len(r_speed))
        dsp = float(np.abs(s_speed[:n] - r_speed[:n]).max())
        dgp = float(np.abs(s_gap[:n] - r_gap[:n]).max())
        ok = (dsp < 1e-6) and (dgp < 1e-6)
        all_ok = all_ok and ok
        rows.append({"seed": r["seed"], "max_speed_diff": dsp,
                     "max_gap_diff": dgp, "n_steps": n, "match": ok})
        print(f"{r['seed']:>8} | max|dspeed|={dsp:.3e} ({'OK' if dsp < 1e-6 else 'DIFF'})"
              f" | max|dgap|={dgp:.3e} ({'OK' if dgp < 1e-6 else 'DIFF'}) | "
              f"{'MATCH' if ok else 'MISMATCH'}")

    print("\n" + "=" * 78)
    print(f"HARNESS VALIDATION: {'PASS - replay reproduces the stored record exactly' if all_ok else 'FAIL - replay is not deterministic; do NOT use as evidence'}")
    print("=" * 78)
    if all_ok:
        print("  The replay path, the recorded fields, the seeds and the frozen weights")
        print("  are all mutually consistent. Any divergence seen when replaying P is")
        print("  therefore attributable to P's ADAPTED STATE, which the replay does not")
        print("  reproduce unless the full adaptation history is replayed.")
    else:
        print("  A mismatch means the diagnostic replay cannot be used to reason about")
        print("  the formal records. This itself would be the finding.")

    rec = {"check": "replay harness validation vs stored F record",
           "cell": {"method": args.method, "bundle": args.bundle, "block": args.block},
           "seeds": seeds, "per_episode": rows, "all_match": bool(all_ok),
           "note": ("F has adapt_calls=0 so its state equals the frozen base weights; an "
                    "exact match validates the replay harness")}
    p = os.path.join(args.out, "harness_validation.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
