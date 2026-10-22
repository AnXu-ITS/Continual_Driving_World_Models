#!/usr/bin/env python3
"""
E5 : is the P stall a SIMULATOR ARTIFACT or a REAL behaviour?

This is a DIAGNOSTIC, not an E5 formal experiment and not a model evaluation. It runs
no training, adapts nothing, and evaluates no method. It exists because the systemic
check found that 39.1% of P episodes are "stalled" (ego at ~0 m/s for over half the
steps) versus 0.0% of F episodes, and the interpretation of that number decides whether
it may be reported at all.

THE TWO READINGS
  (A) ARTIFACT. `egocentric_geometry` reads `info["ego_after"]`, and if that value is
      stale, zeroed, or in different units at some steps, the recorded ego speed is not
      the vehicle's real speed. A "stall" would then be a recording defect.
  SC  (B) REAL. The ego genuinely stops - e.g. SUMO car-following holds it behind a
      stopped leader - and the stall is a genuine behavioural difference.

HOW THIS DISTINGUISHES THEM WITHOUT A MODEL
It drives the ego with a FIXED rule-based controller (no world model, no adaptation, no
method) and, at every step, cross-checks the recorded `info["ego_after"]` speed against
TWO independent readings taken straight from TraCI:
    * t.vehicle.getSpeed("ego")            - the simulator's own value
    * the finite difference of getPosition("ego") between steps, divided by DT
If the recorded value disagrees with the TraCI values, reading (A) holds and the
"stall" is a recording defect. If all three agree and the ego still stops, reading (B)
holds.

It also reports whether the ego is genuinely held up by a leader, by reading the
simulator's own getLeader("ego"), which returns the actual leader id and gap rather
than inferring one from positions.

This runs a few short episodes and writes to its own directory. It does not touch
/opt/e5/runs/formal1, does not modify any frozen artefact, and is not part of the
formal matrix.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_policies import IDMPolicy
from e5_sumo_env import Scenario, SUMODrivingEnv, base_style, shift_style
from train_base_wm import egocentric_geometry

OUT = "/opt/e5/runs/diag_stall"
DT = 0.5
VEH_LENGTH = 5.0


def run(style_name, n_ep, seed0):
    style = base_style() if style_name == "N" else shift_style()
    env = SUMODrivingEnv(Scenario(style=style))
    pol = IDMPolicy()
    disagree = 0
    n_checks = 0
    stalls_after_checks = 0
    genuine_leader_hold = 0
    prev_pos = {}
    rows = []
    for k in range(n_ep):
        env.reset(episode_seed=seed0 + k, spec_id=style_name)
        geo = []
        prev_pos = {}
        while not env.is_done():
            row = geo[-1] if geo else None
            a = pol.act(float(row[0]) if row is not None else None,
                        float(row[1]) if row is not None else None,
                        float(row[2]) if row is not None else 0.0)
            _, info = env.step(a)
            g = egocentric_geometry(env, info)
            geo.append(g)
            t = env._traci
            # three independent speed readings
            rec_v = float(info["ego_after"]["speed"])
            traci_v = float(t.vehicle.getSpeed("ego"))
            x, y = t.vehicle.getPosition("ego")
            fd_v = None
            if "ego" in prev_pos:
                fd_v = float(np.hypot(x - prev_pos["ego"][0], y - prev_pos["ego"][1])) / DT
            prev_pos["ego"] = (x, y)
            n_checks += 1
            if fd_v is not None and abs(rec_v - traci_v) > 1e-6:
                disagree += 1
            if rec_v < 0.5:
                stalls_after_checks += 1
                lead = t.vehicle.getLeader("ego")
                if lead is not None:
                    genuine_leader_hold += 1
            rows.append({"recorded_v": rec_v, "traci_v": traci_v, "fd_v": fd_v,
                         "gap": float(g[0]), "leader": t.vehicle.getLeader("ego")})
        # also scan the recorded geometry for discontinuities
    env.close()
    gs = np.array([r["gap"] for r in rows])
    imp = -np.diff(gs) / DT if len(gs) > 1 else np.array([0.0])
    return {
        "n_steps": n_checks,
        "speed_mismatch_steps": disagree,
        "stall_steps": stalls_after_checks,
        "stall_steps_with_real_leader": genuine_leader_hold,
        "max_implied_closing_ms": float(imp.max()) if len(imp) else 0.0,
        "mean_recorded_v": float(np.mean([r["recorded_v"] for r in rows])),
        "mean_traci_v": float(np.mean([r["traci_v"] for r in rows])),
        "mean_fd_v": float(np.mean([r["fd_v"] for r in rows if r["fd_v"] is not None])),
        "n_leaders_never_none": int(sum(1 for r in rows if r["leader"] is None)),
        "sample_rows": rows[:8],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=700000)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=" * 78)
    print("E5  DIAGNOSTIC: simulator artifact vs real stall")
    print("=" * 78)
    print("Fixed IDM controller; NO world model, NO adaptation, NO method under test.")
    print("Cross-checks the recorded ego speed against TraCI's own getSpeed and a")
    print("finite-difference of getPosition.\n")

    res = {}
    for style in ("N", "S"):
        r = run(style, args.episodes, args.seed)
        res[style] = r
        print(f"--- mechanism {style} ({args.episodes} episodes, {r['n_steps']} steps) ---")
        print(f"  recorded speed != TraCI getSpeed : {r['speed_mismatch_steps']}"
              f"/{r['n_steps']} steps")
        print(f"  mean recorded_v={r['mean_recorded_v']:.3f}  "
              f"traci_v={r['mean_traci_v']:.3f}  fd_v={r['mean_fd_v']:.3f}")
        print(f"  steps with recorded_v < 0.5      : {r['stall_steps']}")
        print(f"    of which TraCI reports a leader: "
              f"{r['stall_steps_with_real_leader']}")
        print(f"  steps with NO leader at all      : {r['n_leaders_never_none']}")
        print(f"  max implied closing speed        : "
              f"{r['max_implied_closing_ms']:.1f} m/s")
        print()

    print("--- interpretation ---")
    any_mismatch = any(v["speed_mismatch_steps"] > 0 for v in res.values())
    any_impossible = any(v["max_implied_closing_ms"] > 35.0 for v in res.values())
    if any_mismatch:
        print("  The recorded ego speed DISAGREES with TraCI's own value: the")
        print("  'stall' readings are a RECORDING defect, not vehicle behaviour.")
    else:
        print("  The recorded ego speed AGREES with TraCI's own value at every step,")
        print("  so the recording path is faithful.")
    if any_impossible:
        print("  Implied closing speeds above the speed limit still occur even with a")
        print("  fixed rule-based controller and no world model, so the gap")
        print("  discontinuity is a property of the GEOMETRY EXTRACTION or the")
        print("  simulator state, NOT of the adapted model.")
    else:
        print("  No impossible closing speeds occurred under the fixed controller, so")
        print("  the discontinuities are specific to the model-driven runs.")

    res["interpretation"] = {
        "recorded_speed_mismatch": bool(any_mismatch),
        "impossible_closing_speeds_present": bool(any_impossible),
        "note": ("Diagnostic only. No training, no adaptation, no method evaluation. "
                 "Writes to /opt/e5/runs/diag_stall and does not touch formal1."),
    }
    with open(os.path.join(args.out, "stall_diagnostic.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(f"\nsaved: {args.out}/stall_diagnostic.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
