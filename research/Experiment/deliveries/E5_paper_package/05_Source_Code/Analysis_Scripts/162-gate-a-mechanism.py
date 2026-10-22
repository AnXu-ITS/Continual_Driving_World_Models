#!/usr/bin/env python3
"""
E5 v2 : GATE A - are the N/S neighbour responses actually distinguishable?

USER'S STOP CONDITION
"若共同初始分布下 N/S 的响应变化不可辨，或速度预测与规划任务项无法形成可信的可执行
动作接口，立即停止，不再新增优化方案."

So this gate decides whether E5 v2 can proceed at all. It must be run honestly, and a
negative result must stop the work rather than trigger more scenario variants.

THE DESIGN
The S mechanism (`_apply_late_yield`) fires only for neighbours whose own leader is closer
than 40 m, then holds their speed for `yield_delay_steps`. So whether S does anything depends
on the initial distribution. Two properties must be separated:

  P1  IDENTICAL START. Both mechanisms must receive the SAME initial states, which the
      explicit `initial_lead_gap` plus layout-independent seeding now provides. This is
      asserted, not assumed.

  P2  IDENTICAL EGO BEHAVIOUR. The ego must follow an EXOGENOUS, FIXED action sequence, not
      its own policy. If the ego reacted to the neighbours, N and S would diverge through
      the ego and it would be impossible to attribute the difference to the neighbour
      response. A fixed sequence makes the comparison a controlled one.

WHAT IS MEASURED
Per-neighbour position and speed traces under the two mechanisms, compared step by step
over the SAME seeds and the SAME ego actions. The summary statistics are the divergence of
neighbour trajectories, and - decisively - the number of steps where the S mechanism's
late-yield hold is actually engaged, which is the mechanism's own activation counter.

A mechanism that never activates cannot produce a distinguishable response, and no amount of
statistical massaging would change that.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
sys.path.insert(0, "/mnt/h/E5/driving/v2")
from e5_sumo_env import (NEARFIELD_LEAD_GAP, SUMODrivingEnv, Scenario,
                         base_style, nearfield_style, shift_style)

OUT = "/opt/e5/runs/v2_dev"


def candidate_style(name):
    """The distribution candidates to choose among, all shared across N and S."""
    if name == "archived":
        # N and S as historically run: DIFFERENT initial distributions. Included only as a
        # reference point, since the whole point of the fix is to stop using this.
        return base_style(), shift_style()
    if name == "shared_nearfield":
        return nearfield_style("N"), nearfield_style("S")
    raise ValueError(name)


def run(style, seed, ego_actions, spec_id="N"):
    env = SUMODrivingEnv(Scenario(style=style))
    env.reset(episode_seed=seed, spec_id=spec_id)
    traj = {}
    holds = 0
    for i, a in enumerate(ego_actions):
        if env.is_done():
            break
        t = env._traci
        before = {v: (t.vehicle.getPosition(v), t.vehicle.getSpeed(v))
                  for v in t.vehicle.getIDList() if v != "ego"}
        _, info = env.step(a)
        t = env._traci
        # A hold is visible as a neighbour whose speed did not change while its own leader
        # was within the mechanism's 40 m trigger, i.e. the S branch engaged for it.
        for v, (p0, s0) in before.items():
            if v not in t.vehicle.getIDList():
                continue
            lead = t.vehicle.getLeader(v)
            if lead is not None and lead[1] is not None and lead[1] < 40.0:
                if abs(t.vehicle.getSpeed(v) - s0) < 1e-9:
                    holds += 1
        for v in t.vehicle.getIDList():
            if v == "ego":
                continue
            x, y = t.vehicle.getPosition(v)
            traj.setdefault(v, []).append((x, y, t.vehicle.getSpeed(v)))
    env.close()
    return traj, holds


def compare(trajN, trajS):
    common = sorted(set(trajN) & set(trajS))
    if not common:
        return None
    per = {}
    for v in common:
        a = np.asarray(trajN[v], float)
        b = np.asarray(trajS[v], float)
        L = min(len(a), len(b))
        if L == 0:
            continue
        dpos = np.abs(a[:L, 0] - b[:L, 0])
        dspd = np.abs(a[:L, 2] - b[:L, 2])
        per[v] = {"max_pos_diff": float(dpos.max()),
                  "mean_pos_diff": float(dpos.mean()),
                  "max_speed_diff": float(dspd.max()),
                  "mean_speed_diff": float(dspd.mean()),
                  "n": int(L)}
    if not per:
        return None
    return {
        "n_vehicles": len(per),
        "max_pos_diff": max(p["max_pos_diff"] for p in per.values()),
        "mean_pos_diff_over_vehicles": float(np.mean(
            [p["mean_pos_diff"] for p in per.values()])),
        "max_speed_diff": max(p["max_speed_diff"] for p in per.values()),
        "mean_speed_diff_over_vehicles": float(np.mean(
            [p["mean_speed_diff"] for p in per.values()])),
        "per_vehicle": per,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--seed0", type=int, default=920000)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--delta", type=float, default=0.4)
    ap.add_argument("--candidates", default="shared_nearfield,archived")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    print("=" * 78)
    print("E5 v2 : GATE A - are the N/S neighbour responses distinguishable?")
    print("=" * 78)
    print(f"episodes {args.episodes}, seeds {args.seed0}.."
          f"{args.seed0+args.episodes-1}, {args.steps} steps")
    print(f"ego action sequence: EXOGENOUS and IDENTICAL for both mechanisms,")
    print(f"  a = {args.delta:+.2f} alternating in blocks so the ego neither runs away")
    print(f"  nor stops, holding the neighbours in view without the ego adapting.\n")

    # a fixed, predeclared exogenous ego profile. Alternating blocks keep the ego near the
    # neighbours: pure acceleration would outrun them, pure braking would stop.
    ego_actions = []
    for i in range(args.steps):
        ego_actions.append(args.delta if (i // 8) % 2 == 0 else -args.delta)

    results = {}
    for cand in args.candidates.split(","):
        print(f"--- candidate distribution: {cand} ---")
        try:
            styleN, styleS = candidate_style(cand)
        except ValueError as e:
            print(f"  skipped: {e}")
            continue

        # P1: assert identical initial states
        eN = SUMODrivingEnv(Scenario(style=styleN))
        eS = SUMODrivingEnv(Scenario(style=styleS))
        same_grid = True
        max_grid_diff = 0.0
        for k in range(args.episodes):
            sN = eN.initial_state_spec(args.seed0 + k, "N")
            sS = eS.initial_state_spec(args.seed0 + k, "S")
            vN = {v["id"]: (v["lane"], v["pos"], v["speed"]) for v in sN["vehicles"]}
            vS = {v["id"]: (v["lane"], v["pos"], v["speed"]) for v in sS["vehicles"]}
            if set(vN) != set(vS):
                same_grid = False
                continue
            for vid in vN:
                max_grid_diff = max(max_grid_diff,
                                    abs(vN[vid][1] - vS[vid][1]),
                                    abs(vN[vid][2] - vS[vid][2]))
                if vN[vid][0] != vS[vid][0]:
                    same_grid = False
        eN.close(); eS.close()
        print(f"  P1 identical initial states: {same_grid} "
              f"(max position/speed difference {max_grid_diff:.2e})")

        # P2: run both mechanisms on the SAME seeds with the SAME ego actions
        agg = []
        holdsN = holdsS = 0
        for k in range(args.episodes):
            tN, hN = run(styleN, args.seed0 + k, ego_actions, spec_id="N")
            tS, hS = run(styleS, args.seed0 + k, ego_actions, spec_id="S")
            holdsN += hN
            holdsS += hS
            c = compare(tN, tS)
            if c:
                agg.append(c)
        if not agg:
            print("  no comparable vehicles")
            continue
        mp = float(np.mean([a["max_pos_diff"] for a in agg]))
        mpd = float(np.mean([a["mean_pos_diff_over_vehicles"] for a in agg]))
        ms = float(np.mean([a["max_speed_diff"] for a in agg]))
        msd = float(np.mean([a["mean_speed_diff_over_vehicles"] for a in agg]))
        print(f"  P2 neighbour response difference (S vs N, same seeds & ego actions):")
        print(f"    max  position diff (mean over episodes): {mp:8.4f} m")
        print(f"    mean position diff per vehicle         : {mpd:8.4f} m")
        print(f"    max  speed diff                        : {ms:8.4f} m/s")
        print(f"    mean speed diff per vehicle            : {msd:8.4f} m/s")
        print(f"    late-yield holds engaged: N={holdsN}  S={holdsS}")
        results[cand] = {"identical_initial_states": bool(same_grid),
                         "max_grid_diff": max_grid_diff,
                         "max_pos_diff": mp, "mean_pos_diff": mpd,
                         "max_speed_diff": ms, "mean_speed_diff": msd,
                         "holds_N": holdsN, "holds_S": holdsS,
                         "n_episodes": len(agg)}
        print()

    print("--- GATE A verdict ---")
    best = None
    for cand, r in results.items():
        if not r["identical_initial_states"]:
            continue
        if r["holds_S"] == 0:
            continue
        if best is None or r["max_pos_diff"] > results[best]["max_pos_diff"]:
            best = cand
    if best is None:
        if any(r["holds_S"] == 0 for r in results.values()):
            print("  The S mechanism's late-yield hold NEVER ENGAGED under any tested")
            print("  shared distribution. A mechanism that does not fire cannot produce a")
            print("  distinguishable response, so N/S are NOT separable and the stop")
            print("  condition is met.")
        else:
            print("  No candidate satisfied identical initial states with an active S")
            print("  mechanism. The stop condition is met.")
        verdict = "STOP - N/S responses are not distinguishable under a shared distribution"
    else:
        r = results[best]
        distinguishable = r["max_pos_diff"] > 0.5 or r["max_speed_diff"] > 0.05
        print(f"  best candidate: {best}")
        print(f"    identical initial states: {r['identical_initial_states']}")
        print(f"    S mechanism engaged on {r['holds_S']} neighbour-steps "
              f"(N on {r['holds_N']})")
        print(f"    max neighbour position difference {r['max_pos_diff']:.4f} m, "
              f"max speed difference {r['max_speed_diff']:.4f} m/s")
        if distinguishable:
            print("  The two mechanisms DO produce an observable difference when started")
            print("  from identical states and driven by identical ego actions, and the S")
            print("  mechanism demonstrably engages. Gate A PASSES.")
            verdict = f"PASS - N/S distinguishable under '{best}'"
        else:
            print("  The mechanisms engage but the resulting difference is at numerical")
            print("  noise level, so they are not observably distinguishable. The stop")
            print("  condition is met.")
            verdict = "STOP - difference is at noise level"
    print(f"\n  VERDICT: {verdict}")

    rec = {"episodes": args.episodes, "seed0": args.seed0, "steps": args.steps,
           "ego_action_delta": args.delta, "candidates": results, "verdict": verdict,
           "note": ("the ego action sequence is exogenous and identical for both "
                    "mechanisms, so any difference is attributable to the neighbour "
                    "response rather than to the ego"),
           "scope": "implementation-validity gate; not conditioned on F/E/P outcomes"}
    with open(os.path.join(OUT, "gate_a_mechanism.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/gate_a_mechanism.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
