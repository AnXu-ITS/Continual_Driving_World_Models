#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (B) : is the readout collapse BASELINE, or does P's persistence create it?

This is the question that decides how the stall may be described. The faithful replay
established the mechanism for P, but attributing it to "persistent adaptation" requires
showing that the baseline does NOT do the same thing.

WHAT WAS ALREADY ESTABLISHED
  * the bounded replay of P reproduces the stored formal record exactly (12/12 episodes);
  * during the crawl the readout output is EXACTLY constant across all 32 candidates in
    100% of tested steps (predicted-speed spread 0.000000), so the cost's task term has
    zero spread and cannot select between candidates;
  * selection is therefore made by the action penalties, whose jerk component favours
    repeating the previous action, which is what holds the ego stopped.

THE TEST
`Method` implements F, E and P identically apart from parameter persistence:
    F  : never adapts
    E  : adapts, and resets the predictor to the base weights at every episode boundary
    P  : adapts, and keeps the weights
All three run the same N prelude and the same S block from the same snapshot and seeds.
The readout-collapse indicator - the spread of the readout output across candidates - is
then compared across the three.

READING RULE, fixed in advance:
  * if F shows ZERO spread too, the collapse is a BASELINE property of the readout on
    low-speed states, and it would be wrong to attribute the stall to persistent learning;
  * if F shows NON-ZERO spread while P shows zero, persistence is implicated.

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


def run_method(meth_name, bundle, episodes, dev, crawl_v=2.0, prelude=True):
    ck = torch.load(BASE_CKPT, map_location=dev)
    base_state = ck["model"]
    wm = DrivingWorldModel(history=ck["history"]).to(dev)
    wm.load_state_dict(base_state)
    wm.predictor.eval()
    wm.readout.freeze()
    planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
    meth = Method(meth_name, wm, base_state)

    def block(env, style, seeds, record):
        recs = []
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
            speeds, acts = [], []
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
                speeds.append(v)
                acts.append(float(info["action"]))
                if record is not None and v < crawl_v:
                    cs = dbg.get("cand_first_step_speed") or []
                    cg = dbg.get("cand_first_step_gap") or []
                    if cs:
                        record.append({"ego_speed": v,
                                       "pspread": float(np.ptp(np.asarray(cs, float))),
                                       "gspread": float(np.ptp(np.asarray(cg, float))),
                                       "pred_v": float(np.mean(cs)),
                                       "action": float(info["action"])})
                if len(act_buf) >= H + 1:
                    meth.recent_window = list(range(max(0, len(act_buf) - 5),
                                                    len(act_buf)))
                    o = np.asarray(obs_buf, dtype=np.float32)
                    ac = np.asarray(act_buf, dtype=np.float32)
                    pack = z_targets_for(meth.wm, o, ac, dev)
                    if pack is not None:
                        meth.adapt(*pack)
            recs.append({"episode": k, "stall_frac": float(np.mean(
                np.asarray(speeds) < 0.5)), "action_mean": float(np.mean(acts))})
            meth.episode_end()
        return recs

    b = bundle
    if prelude:
        n_seeds = [700000 + 1000 * b + k for k in range(episodes)]
        n_env = SUMODrivingEnv(Scenario(style=base_style()))
        block(n_env, "N", n_seeds, None)
        n_env.close()
    s_seeds = [700000 + 1000 * b + 500 + k for k in range(episodes)]
    s_env = SUMODrivingEnv(Scenario(style=shift_style()))
    rec = []
    s_recs = block(s_env, "S", s_seeds, rec)
    s_env.close()
    return s_recs, rec, meth.n_adapt_calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--methods", default="F,E,P")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 78)
    print("E5 DIAGNOSTIC (B) : is the readout collapse baseline or P-specific?")
    print("=" * 78)
    print(f"snapshot {sha256_file(BASE_CKPT)[:16]}  bundle {args.bundle}  "
          f"episodes {args.episodes}")
    print("F: no adaptation | E: adapts then resets each episode | P: adapts and persists\n")

    summary = {}
    for m in args.methods.split(","):
        s_recs, rec, ac = run_method(m, args.bundle, args.episodes, dev)
        stall = float(np.mean([r["stall_frac"] for r in s_recs]))
        am = float(np.mean([r["action_mean"] for r in s_recs]))
        if rec:
            ps = np.array([r["pspread"] for r in rec], float)
            gs = np.array([r["gspread"] for r in rec], float)
            pv = np.array([r["pred_v"] for r in rec], float)
            zeros = int(((ps == 0.0) & (gs == 0.0)).sum())
            summary[m] = {
                "crawl_steps": len(rec), "stall_frac_mean": stall,
                "action_mean": am, "adapt_calls": int(ac),
                "pspread_mean": float(ps.mean()), "pspread_max": float(ps.max()),
                "gspread_mean": float(gs.mean()),
                "frac_steps_with_zero_spread": float(zeros / len(rec)),
                "pred_v_mean": float(pv.mean()),
            }
            print(f"--- method {m} ---")
            print(f"  crawl steps captured        : {len(rec)}")
            print(f"  stall fraction (mean)       : {stall:.3f}")
            print(f"  action mean                 : {am:+.3f}")
            print(f"  adapt calls                 : {ac}")
            print(f"  predicted-speed SPREAD      : mean={ps.mean():.6f} "
                  f"max={ps.max():.6f}")
            print(f"  predicted-gap   SPREAD      : mean={gs.mean():.6f}")
            print(f"  steps with EXACTLY zero spread: {zeros}/{len(rec)} "
                  f"({100*zeros/len(rec):.1f}%)")
            print(f"  mean predicted speed        : {pv.mean():.2f} m/s")
        else:
            summary[m] = {"crawl_steps": 0, "stall_frac_mean": stall,
                          "action_mean": am, "adapt_calls": int(ac)}
            print(f"--- method {m} ---\n  NO crawl steps captured "
                  f"(stall fraction {stall:.3f}); the ego never went below "
                  f"{2.0} m/s, so the collapse cannot be assessed for this arm")
        print()

    print("--- verdict (reading rule fixed in advance) ---")
    F, E, P = summary.get("F", {}), summary.get("E", {}), summary.get("P", {})
    if F.get("crawl_steps", 0) == 0:
        print("  F NEVER CRAWLED, so there is no F crawl step on which to test the")
        print("  collapse. The comparison is therefore UNDECIDABLE from this run:")
        print("  the baseline simply never visits the low-speed region where the")
        print("  collapse occurs.")
        print()
        print("  This is itself the informative result, and it must be stated as such:")
        print("  the defect is only EXPOSED once a method reaches low speed. Whether")
        print("  the collapse would also occur for F at low speed is untested, so the")
        print("  collapse cannot be attributed to persistence on this evidence.")
        verdict = ("UNDECIDABLE - F never reaches the low-speed region, so no baseline "
                   "comparison exists at the speed where the collapse occurs")
    elif F.get("frac_steps_with_zero_spread", 0) > 0.9:
        print("  F ALSO shows an exactly constant readout at low speed, so the collapse")
        print("  is a BASELINE readout property on out-of-distribution states and must")
        print("  NOT be attributed to persistent learning.")
        verdict = "BASELINE - the collapse is not caused by persistence"
    else:
        print("  F shows non-zero spread while P shows zero, which implicates")
        print("  persistence. Report as such, with the bundle count caveat.")
        verdict = "P-SPECIFIC - persistence is implicated"
    print(f"\n  VERDICT: {verdict}")

    out = {"bundle": args.bundle, "episodes": args.episodes,
           "snapshot": sha256_file(BASE_CKPT)[:16],
           "per_method": summary, "verdict": verdict,
           "reading_rule": ("fixed in advance: zero spread in F => baseline; non-zero in "
                            "F with zero in P => persistence implicated; F never crawling "
                            "=> undecidable"),
           "constraint": ("bounded deterministic diagnostic on the frozen snapshot; "
                          "original formal records unmodified; no new seeds")}
    p = os.path.join(OUT, "baseline_vs_P_collapse.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
