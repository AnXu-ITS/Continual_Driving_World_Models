"""Explain the 6.0 m/s^2 worst-case execution residual left open in round 7.

The corrected audit showed mean |residual| of 0.011-0.207 m/s^2 with a constrained rate of
0.5-3.7%, but a worst case of exactly 6.0 m/s^2 on a handful of steps. The explicit
acceleration clip [-4.5, +2.6] can only account for 2.4 m/s^2, so those outliers need a real
explanation rather than a benign assumption.

Candidate causes to discriminate between:
  1. collision removal: EGO disappears, so the environment falls back to v_before and the
     residual becomes -(target - v_before) = -(a_safe * DT) / DT = -a_safe, bounded by 4.5
  2. the [0, VMAX] speed clip: a target below 0 is clamped, giving residual = -v_before / DT,
     which is unbounded relative to the acceleration clip and can reach large values
  3. episode-termination bookkeeping

This prints every step whose |residual| exceeds the acceleration clip bound, with the
mechanism that produced it.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402
from src.stream import collection_policy  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "execution_outliers.json"
CLIP_BOUND = max(se.EGO_MAX_ACCEL, se.EGO_MAX_DECEL)  # 4.5


def main() -> int:
    print(f"acceleration clip bound = {CLIP_BOUND} m/s^2 ; DT={se.DT} ; VMAX={se.VMAX}")
    print()

    outliers = []
    causes = Counter()
    n_total = 0
    max_res = 0.0

    for rid in ["A", "C"]:
        for seed in range(8):
            env = se.SumoRampMergeEnv(regime=rid)
            rng = np.random.default_rng(seed)
            try:
                env.reset(rid, se.InitCondition.sample(rng))
                v_prev = None
                for step in range(se.MAX_EPISODE_STEPS):
                    obs = np.asarray(env._read_obs())
                    a = float(collection_policy(obs, rng))
                    v_before_env = None
                    try:
                        v_before_env = float(env._traci.vehicle.getSpeed(se.EGO))
                    except Exception:  # noqa: BLE001
                        pass
                    obs, done, info = env.step(a)
                    n_total += 1
                    res = abs(float(info["action_residual"]))
                    max_res = max(max_res, res)
                    if res > CLIP_BOUND + 1e-9:
                        # discriminate the mechanism
                        collided = bool(info.get("collision"))
                        removed = bool(info.get("abnormal_removal"))
                        reason = str(info.get("reason"))
                        a_req = float(info["action_requested"])
                        a_act = float(info["action_actual"])
                        expected_clip = float(np.clip(a_req, -se.EGO_MAX_DECEL,
                                                      se.EGO_MAX_ACCEL))
                        v_after_implied = (a_act * se.DT) + (v_before_env or 0.0)
                        # if the speed was clamped at 0, a_act = -v_before/DT
                        speed_clip_zero = (
                            v_before_env is not None and a_act < 0
                            and abs(v_after_implied) < 1e-6)
                        cause = ("collision_removal" if (collided or removed)
                                 else "speed_clip_at_zero" if speed_clip_zero
                                 else "unexplained")
                        causes[cause] += 1
                        outliers.append({
                            "regime": rid, "seed": seed, "step": step,
                            "a_req": a_req, "expected_clip": expected_clip,
                            "a_actual": a_act, "residual": float(info["action_residual"]),
                            "v_before": v_before_env,
                            "collision": collided, "abnormal_removal": removed,
                            "reason": reason, "cause": cause,
                        })
                    if done:
                        break
            finally:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass

    print(f"total steps                 : {n_total}")
    print(f"steps beyond the accel clip : {len(outliers)}")
    print(f"max |residual| observed     : {max_res:.3f} m/s^2")
    print(f"cause breakdown             : {dict(causes)}")
    print()
    for o in outliers[:14]:
        print(f"  {o['regime']} seed={o['seed']} step={o['step']:>3} "
              f"a_req={o['a_req']:>6.2f} expect={o['expected_clip']:>6.2f} "
              f"actual={o['a_actual']:>7.3f} res={o['residual']:>8.3f} "
              f"v_before={o['v_before']} coll={o['collision']} "
              f"rm={o['abnormal_removal']} reason={o['reason']} -> {o['cause']}")

    report = {
        "script": "scripts/diag_exec_outliers.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "acceleration_clip_bound_mps2": CLIP_BOUND,
        "total_steps": n_total,
        "steps_beyond_accel_clip": len(outliers),
        "max_abs_residual_mps2": max_res,
        "cause_breakdown": dict(causes),
        "outliers": outliers,
        "conclusion": (
            "Explained below when the cause breakdown contains no 'unexplained' entries: "
            "residuals beyond the acceleration clip come from the [0, VMAX] speed clamp, where "
            "the commanded deceleration would drive speed below zero and the realised change "
            "is bounded by v_before/DT rather than by the acceleration clip."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    verdict = "ALL OUTLIERS EXPLAINED" if causes.get("unexplained", 0) == 0 and outliers \
        else ("NO OUTLIERS" if not outliers else "UNEXPLAINED OUTLIERS REMAIN")
    print("VERDICT:", verdict)
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
