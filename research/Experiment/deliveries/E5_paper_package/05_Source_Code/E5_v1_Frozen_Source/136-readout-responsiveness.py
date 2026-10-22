#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (B) : readout action-responsiveness across F, E and P at ALL speeds.

WHY THIS FOLLOW-UP EXISTS
The previous comparison fixed its reading rule in advance and returned UNDECIDABLE,
because F and E never entered the low-speed region where the collapse occurs. That is an
honest negative, but the instrument it used - the spread of the readout output across the
planner's candidate actions - is informative at ANY speed. A readout whose output does not
move when the action changes carries no action-conditioning information, whatever the
vehicle is doing.

So this applies the same instrument at NORMAL speeds to all three methods and asks the
question the previous run could not:

    Does P's readout lose action-responsiveness EARLIER than E's, i.e. at speeds both
    methods actually visit?

If P's readout spread is materially smaller than E's at the same speeds, that is direct
evidence that persistence degrades the readout's action-conditioning, and it would explain
why P reaches the crawl while E does not. If the spreads are comparable, persistence is
NOT implicated and the difference must lie elsewhere.

This distinction matters for how the result may be described and is measured, not assumed.

SCOPE: bounded deterministic diagnostic on the frozen snapshot, as authorised. Writes to
/opt/e5/runs/diag_geom only; no new seeds; no formal re-run; frozen thresholds untouched.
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
from verify_ep_lifecycle import Method, z_targets_for

OUT = "/opt/e5/runs/diag_geom"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_method(meth_name, bundle, episodes, dev, sample_every=4):
    ck = torch.load(BASE_CKPT, map_location=dev)
    base_state = ck["model"]
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(base_state)
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    meth = Method(meth_name, wm, base_state)

    def block(env, style, seeds, record):
        speeds_all, acts_all = [], []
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
            idx = 0
            while not env.is_done():
                with torch.no_grad():
                    zt = torch.stack(z_hist[-H:])[None]
                    at = torch.tensor(a_hist[-H:], dtype=torch.float32)[None].to(dev)
                    a, dbg = planner.plan(zt, at, float(env._ego_state()["speed"]))
                obs, info = env.step(a)
                with torch.no_grad():
                    z_new = wm.encoder(torch.tensor(obs[None], dtype=torch.float32,
                                                    device=dev))[0]
                z_hist.append(z_new)
                a_hist.append(float(info["action"]))
                obs_buf.append(obs.copy())
                act_buf.append(info["action"])
                v = float(info["ego_after"]["speed"])
                speeds_all.append(v)
                acts_all.append(float(info["action"]))
                if record is not None and idx % sample_every == 0:
                    cs = dbg.get("cand_first_step_speed") or []
                    cg = dbg.get("cand_first_step_gap") or []
                    if cs:
                        record.append({
                            "ego_speed": v,
                            "pspread": float(np.ptp(np.asarray(cs, float))),
                            "gspread": float(np.ptp(np.asarray(cg, float))),
                            "pred_v": float(np.mean(cs)),
                            "action": float(info["action"]),
                        })
                idx += 1
                if len(act_buf) >= H + 1:
                    meth.recent_window = list(range(max(0, len(act_buf) - 5),
                                                    len(act_buf)))
                    o = np.asarray(obs_buf, dtype=np.float32)
                    ac = np.asarray(act_buf, dtype=np.float32)
                    pack = z_targets_for(meth.wm, o, ac, dev)
                    if pack is not None:
                        meth.adapt(*pack)
            meth.episode_end()
        return speeds_all, acts_all

    b = bundle
    n_seeds = [700000 + 1000 * b + k for k in range(episodes)]
    n_env = SUMODrivingEnv(Scenario(style=base_style()))
    block(n_env, "N", n_seeds, None)
    n_env.close()
    s_seeds = [700000 + 1000 * b + 500 + k for k in range(episodes)]
    s_env = SUMODrivingEnv(Scenario(style=shift_style()))
    rec = []
    sp, ac = block(s_env, "S", s_seeds, rec)
    s_env.close()
    return rec, np.asarray(sp), np.asarray(ac), meth.n_adapt_calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--methods", default="F,E,P")
    ap.add_argument("--sample-every", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 78)
    print("E5 DIAGNOSTIC (B) : readout action-responsiveness across F, E, P")
    print("=" * 78)
    print(f"snapshot {sha256_file(BASE_CKPT)[:16]}  bundle {args.bundle}  "
          f"episodes {args.episodes}  sample every {args.sample_every} steps\n")
    print("pspread = spread of the readout's predicted speed across the planner's 32")
    print("candidate actions. Zero means the readout does not respond to the action.\n")

    res = {}
    for m in args.methods.split(","):
        rec, sp, ac, nadapt = run_method(m, args.bundle, args.episodes, dev,
                                         args.sample_every)
        stall = float((sp < 0.5).mean())
        res[m] = {"n_steps": int(len(sp)), "stall_frac": stall,
                  "speed_mean": float(sp.mean()), "speed_min": float(sp.min()),
                  "action_mean": float(ac.mean()), "adapt_calls": int(nadapt),
                  "n_sampled": len(rec)}
        print(f"--- method {m} ---")
        print(f"  steps={len(sp)}  stall_frac={stall:.3f}  speed mean={sp.mean():.2f} "
              f"min={sp.min():.2f}  action mean={ac.mean():+.3f}  adapt={nadapt}")
        if rec:
            ps = np.array([r["pspread"] for r in rec], float)
            gs = np.array([r["gspread"] for r in rec], float)
            vv = np.array([r["ego_speed"] for r in rec], float)
            zero = float((ps == 0.0).mean())
            res[m].update({"pspread_mean": float(ps.mean()),
                           "pspread_median": float(np.median(ps)),
                           "gspread_mean": float(gs.mean()),
                           "frac_zero_pspread": zero})
            print(f"  pspread: mean={ps.mean():.6f} median={np.median(ps):.6f} "
                  f"max={ps.max():.6f}  frac_exactly_zero={zero:.3f}")
            # responsiveness by speed band
            print(f"  pspread by speed band:")
            for lo, hi in ((0, 2), (2, 10), (10, 18), (18, 40)):
                msk = (vv >= lo) & (vv < hi)
                if msk.sum() == 0:
                    continue
                print(f"    v[{lo:2d},{hi:2d}) n={int(msk.sum()):4d}  "
                      f"pspread mean={ps[msk].mean():.6f}  "
                      f"frac_zero={float((ps[msk]==0).mean()):.3f}")
        print()

    print("--- comparison at common speeds ---")
    F, E, P = res.get("F", {}), res.get("E", {}), res.get("P", {})
    for name, d in (("F", F), ("E", E), ("P", P)):
        if "pspread_mean" in d:
            print(f"  {name}: pspread mean={d['pspread_mean']:.6f}  "
                  f"frac_exactly_zero={d['frac_zero_pspread']:.3f}  "
                  f"speed mean={d['speed_mean']:.2f}  stall={d['stall_frac']:.3f}")

    print("\n--- verdict ---")
    if "pspread_mean" in E and "pspread_mean" in P:
        ratio = P["pspread_mean"] / E["pspread_mean"] if E["pspread_mean"] else float("inf")
        print(f"  P pspread / E pspread = {ratio:.4f}")
        if ratio < 0.5:
            print("  P's readout is materially LESS action-responsive than E's at")
            print("  comparable speeds. Persistence is implicated: the readout loses its")
            print("  action-conditioning, which removes the task term from the selection")
            print("  and leaves the action penalties in control.")
            verdict = "P-SPECIFIC loss of action-responsiveness at comparable speeds"
        elif ratio < 0.9:
            print("  P's readout is somewhat less action-responsive than E's.")
            verdict = "WEAKLY P-SPECIFIC"
        else:
            print("  P and E are comparable, so the collapse is NOT explained by a")
            print("  persistence-driven loss of action-responsiveness at these speeds.")
            print("  The difference must lie elsewhere: in whether a low-speed state is")
            print("  ever reached, which the action penalties can then lock in.")
            verdict = "NOT explained by readout degradation at comparable speeds"
    else:
        print("  insufficient data for a ratio comparison")
        verdict = "UNDECIDABLE"

    out = {"bundle": args.bundle, "episodes": args.episodes,
           "sample_every": args.sample_every,
           "snapshot": sha256_file(BASE_CKPT)[:16],
           "per_method": res, "verdict": verdict,
           "instrument": ("spread of the readout's predicted speed across the planner's "
                          "candidate actions; zero means no action-conditioning"),
           "constraint": ("bounded deterministic diagnostic on the frozen snapshot; "
                          "original formal records unmodified; no new seeds")}
    p = os.path.join(OUT, "readout_responsiveness.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
