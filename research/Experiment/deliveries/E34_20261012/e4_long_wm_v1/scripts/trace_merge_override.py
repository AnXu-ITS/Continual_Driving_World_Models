"""Trace the mechanism behind the -4.5 m/s^2 'full deceleration' residual at merge.

Round-7 finding: the residual outliers are always exactly -EGO_MAX_DECEL while a positive or
mild acceleration was requested, they cluster around the merge step, and the environment
reports no collision and no abnormal removal. That pattern means the realised speed is NOT
being produced by the setSpeed command at those steps.

This instrumented trace prints, for the steps around a merge: the commanded target speed, the
speed actually requested of TraCI, the speed SUMO reported before and after, the lane, the
lead-vehicle gap, and the termination flags. The goal is to identify which mechanism overrides
the command so it can be documented rather than assumed benign.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402
from src.stream import collection_policy  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "merge_override_trace.json"


def main() -> int:
    rid, seed = "A", 0
    env = se.SumoRampMergeEnv(regime=rid)
    rng = np.random.default_rng(seed)
    rows = []
    try:
        env.reset(rid, se.InitCondition.sample(rng))
        traci = se.traci
        for step in range(se.MAX_EPISODE_STEPS):
            obs = np.asarray(env._read_obs())
            a_req = float(collection_policy(obs, rng))

            # read state through the environment's live TraCI handle
            t = getattr(env, "_traci", None) or traci
            alive = True
            try:
                v_before = float(t.vehicle.getSpeed(se.EGO))
                lane = int(t.vehicle.getLaneIndex(se.EGO))
                road = str(t.vehicle.getRoadID(se.EGO))
                lead = t.vehicle.getLeader(se.EGO)
                lead_gap = float(lead[1]) if lead else None
                vmax_now = float(t.vehicle.getMaxSpeed(se.EGO))
                speed_mode = int(t.vehicle.getSpeedMode(se.EGO))
                lc_mode = int(t.vehicle.getLaneChangeMode(se.EGO))
            except Exception as exc:  # noqa: BLE001
                alive = False
                v_before = lane = road = lead_gap = vmax_now = speed_mode = lc_mode = None

            obs, done, info = env.step(a_req)

            try:
                v_after = float(t.vehicle.getSpeed(se.EGO))
            except Exception:  # noqa: BLE001
                v_after = None

            a_safe = float(np.clip(a_req, -se.EGO_MAX_DECEL, se.EGO_MAX_ACCEL))
            v_target = float(np.clip((v_before or 0.0) + a_safe * se.DT, 0.0, se.VMAX))

            rows.append({
                "step": step, "a_req": a_req, "a_safe": a_safe,
                "v_before": v_before, "v_target_cmd": v_target, "v_after": v_after,
                "a_actual": float(info.get("action_actual", float("nan"))),
                "residual": float(info.get("action_residual", float("nan"))),
                "alive_before": alive, "lane": lane, "road": road,
                "lead_gap": lead_gap, "vmax": vmax_now,
                "speed_mode": speed_mode, "lc_mode": lc_mode,
                "reason": info.get("reason"), "collision": info.get("collision"),
                "merged": info.get("merged"), "lane_change_mode": info.get("lane_change_mode"),
            })
            if done:
                break
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

    # find the first big residual and print a window around it
    idx = next((i for i, r in enumerate(rows)
                if abs(r["residual"]) > 4.5 + 1e-9), None)
    print(f"steps recorded: {len(rows)}; first |residual|>4.5 at index {idx}")
    if idx is not None:
        lo, hi = max(0, idx - 4), min(len(rows), idx + 5)
        hdr = (f"{'step':>5} {'a_req':>7} {'v_before':>9} {'v_target':>9} {'v_after':>9} "
               f"{'a_act':>8} {'res':>8} {'lane':>5} {'road':>10} {'lead':>7} "
               f"{'smode':>6} {'lcmode':>7} {'reason':>9}")
        print(hdr)
        print("-" * len(hdr))
        for r in rows[lo:hi]:
            def f(x, w=7, p=2):
                return " " * (w - 1) + "?" if x is None else f"{x:>{w}.{p}f}"
            print(f"{r['step']:>5} {f(r['a_req'])} {f(r['v_before'],9,4)} "
                  f"{f(r['v_target_cmd'],9,4)} {f(r['v_after'],9,4)} {f(r['a_actual'],8,3)} "
                  f"{f(r['residual'],8,3)} {str(r['lane']):>5} {str(r['road']):>10} "
                  f"{f(r['lead_gap'])} {str(r['speed_mode']):>6} {str(r['lc_mode']):>7} "
                  f"{str(r['reason']):>9}")

    # aggregate: what distinguishes outlier steps?
    out = [r for r in rows if abs(r["residual"]) > 4.5 + 1e-9]
    norm = [r for r in rows if abs(r["residual"]) <= 4.5 + 1e-9]
    print()
    print(f"outlier steps: {len(out)}  normal steps: {len(norm)}")
    if out:
        print("outlier step lane/road values:",
              {(r["lane"], r["road"]) for r in out})
        print("outlier a_actual values      :",
              sorted({round(r["a_actual"], 6) for r in out}))
        print("outlier v_before present     :",
              sum(1 for r in out if r["v_before"] is not None), "/", len(out))
    if norm:
        print("normal  step lane/road values:",
              {(r["lane"], r["road"]) for r in norm})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "script": "scripts/trace_merge_override.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "regime": rid, "seed": seed,
        "n_steps": len(rows),
        "n_outliers": len(out),
        "outlier_a_actual_values": sorted({round(r["a_actual"], 6) for r in out}),
        "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
