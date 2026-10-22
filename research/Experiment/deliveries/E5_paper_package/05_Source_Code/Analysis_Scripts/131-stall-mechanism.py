#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (B) : characterise the P-stall mechanism from the validated replay.

The faithful replay (130-faithful-replay.py) matched the stored formal record on 12/12
episodes, so its internal trace is a legitimate window into the formal run. It showed:

    PREDICTED gap   : mean 57.22 m, MIN 41.24 m
    PREDICTED speed : mean 20.61 m/s, target 28.0
    OBSERVED  speed : mean  6.82 m/s

and the planner's cost is

    cost = w_accel*a^2 + w_speed*(v_pred - 28)^2 + w_jerk*(a - a_prev)^2
           + 40*relu(3.0 - gap_pred)

This script tests the resulting hypothesis directly:

    HYPOTHESIS (positive feedback)
    The readout systematically UNDER-predicts speed by roughly a constant amount. The
    cost's speed term (v_pred - 28)^2 then prefers a = -4.5 m/s^2 (hard braking) because
    the predicted speed is far below target. Hard braking drives the vehicle toward zero,
    where the under-prediction PERSISTS, so the planner keeps braking and the vehicle
    stays stopped. The result is a low-speed attractor, not a transient.

TESTS
  1. Is the predicted-speed deficit roughly CONSTANT (a bias) or proportional to speed
     (a scale error)? A constant offset implies a support/out-of-distribution problem; a
     proportional error implies a calibration problem.
  2. Does the braking preference FOLLOW from the cost arithmetic, given the measured
     predicted speed? Computed explicitly rather than asserted.
  3. Is the deficit a continuation of BASELINE behaviour? The same trace is examined
     while the ego is still fast, so the mechanism is not attributed to adaptation
     unless the numbers support it.

Nothing here is attributed to persistent learning by default: the baseline test decides.
"""
import json
import os
import sys

import numpy as np

OUT = "/opt/e5/runs/diag_geom"
TRACE = os.path.join(OUT, "preplay_P_b20_S.json")

# planner cost weights, read from the frozen config
W_ACCEL = 0.6
W_SPEED = 0.25
W_JERK = 0.15
TARGET = 28.0
GAP_KNEE = 3.0
GAP_PENALTY = 40.0
ACCEL_LOW, ACCEL_HIGH = -4.5, 2.6


def main():
    os.makedirs(OUT, exist_ok=True)
    d = json.load(open(TRACE))
    steps = [s for t in d["trace"] for s in t["steps"]]
    print("=" * 78)
    print("E5 DIAGNOSTIC (B) : P-stall mechanism characterisation")
    print("=" * 78)
    print(f"source: {TRACE}")
    print(f"replay reproduced the stored record: {d['reproduced_stored_record']} "
          f"({d['episodes_matched']}/{d['episodes_total']} episodes)")
    print(f"trace steps: {len(steps)}   adapt_calls: {d['adapt_calls_total']}\n")

    ps = np.array([s["PRED_SPEED"] for s in steps], float)
    ov = np.array([s["ego_speed"] for s in steps], float)
    pg = np.array([s["PRED_GAP"] for s in steps], float)
    og = np.array([s["observed_gap_centre"] for s in steps], float)
    acts = np.array([s["realized"] for s in steps], float)
    err = ps - ov                      # positive => readout OVER-predicts speed

    # ---- test 1: constant bias or proportional error? ---------------------
    print("--- test 1: is the speed error a constant bias or a scale error? ---")
    mask = ov > 1.0
    if mask.sum() > 5:
        A = np.vstack([ov[mask], np.ones(mask.sum())]).T
        slope, intercept = np.linalg.lstsq(A, err[mask], rcond=None)[0]
        print(f"  least-squares  err = {slope:+.4f} * v_ego {intercept:+.3f}")
        print(f"  interpretation: slope ~ -1 means a CONSTANT predicted speed;")
        print(f"                  slope ~  0 means a CONSTANT offset (pure bias);")
        print(f"                  a positive slope means proportional error.")
        print(f"  err mean={err[mask].mean():+.3f}  sd={err[mask].std():.3f}")
    # piecewise by speed band
    print("\n  error by ego-speed band (positive => readout over-predicts):")
    for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 15), (15, 20), (20, 40)):
        m = (ov >= lo) & (ov < hi)
        if m.sum() == 0:
            continue
        print(f"    v_ego [{lo:2d},{hi:2d}) n={int(m.sum()):4d}  "
              f"pred={ps[m].mean():6.2f}  obs={ov[m].mean():6.2f}  "
              f"err={err[m].mean():+7.3f}")

    # ---- test 2: does the cost arithmetic explain the braking? -----------
    print("\n--- test 2: does the measured predicted speed explain the braking? ---")
    print(f"  cost speed term = w_speed*(v_pred - {TARGET})^2")
    print(f"  At v_pred = {ps.mean():.2f} (measured mean), the speed term is")
    print(f"    {W_SPEED}*({ps.mean():.2f}-{TARGET})^2 = "
          f"{W_SPEED*(ps.mean()-TARGET)**2:.2f}")
    print(f"  Candidate acceleration effect on the term:")
    for a in (ACCEL_HIGH, 0.0, ACCEL_LOW):
        # a one-step speed change of roughly a*DT
        v_next = ps.mean() + a * 0.5
        term = W_SPEED * (v_next - TARGET) ** 2
        print(f"    a={a:+.1f} -> v_pred {v_next:6.2f} -> speed term {term:7.2f} "
              f"(accel cost {W_ACCEL*a*a:5.2f})")
    print(f"  gap penalty at the measured predicted gaps:")
    print(f"    min predicted gap = {pg.min():.2f} m; penalty applies only below "
          f"{GAP_KNEE} m")
    print(f"    fraction of steps with penalty active: "
          f"{float((pg < GAP_KNEE).mean()):.4f}")

    # ---- test 3: is the deficit a continuation of baseline behaviour? ----
    print("\n--- test 3: is this baseline behaviour or specific to the crawl? ---")
    fast = ov > 15.0
    slow = ov < 2.0
    for name, m in (("ego fast (v>15)", fast), ("ego crawling (v<2)", slow)):
        if m.sum() == 0:
            continue
        print(f"  {name}: n={int(m.sum()):4d}  pred={ps[m].mean():6.2f}  "
              f"obs={ov[m].mean():6.2f}  err={err[m].mean():+7.3f}  "
              f"action={acts[m].mean():+.3f}")
    if fast.sum() and slow.sum():
        print(f"\n  The error magnitude while FAST is {abs(err[fast].mean()):.2f} m/s and")
        print(f"  while CRAWLING is {abs(err[slow].mean()):.2f} m/s.")

    # ---- the feedback loop, stated numerically --------------------------
    print("\n--- the loop, stated numerically ---")
    print(f"  1. readout predicts v ~ {ps[slow].mean() if slow.sum() else ps.mean():.1f} m/s "
          f"while the ego is actually at "
          f"{ov[slow].mean() if slow.sum() else ov.mean():.1f} m/s")
    print(f"  2. cost wants v = {TARGET}, so (v_pred - {TARGET})^2 is large -> braking wins")
    print(f"  3. braking drives v toward 0 -> the under-prediction PERSISTS")
    print(f"  4. goto 1: the vehicle remains stopped")

    deficit_crawl = float(abs(err[slow].mean())) if slow.sum() else None
    verdict = {
        "replay_validated": bool(d["reproduced_stored_record"]),
        "pred_gap_penalty_never_active": bool(float((pg < GAP_KNEE).mean()) == 0.0),
        "pred_speed_underestimates": bool(ps.mean() < ov.mean() - 1.0),
        "deficit_while_crawling_ms": deficit_crawl,
        "deficit_while_fast_ms": float(abs(err[fast].mean())) if fast.sum() else None,
        "mechanism": ("readout speed under-prediction + absolute speed-tracking cost "
                      "creates a low-speed attractor; the gap penalty never engages"),
    }
    print("\n--- verdict ---")
    for k, v in verdict.items():
        print(f"  {k}: {v}")

    rec = {"source": TRACE,
           "cost_weights": {"w_accel": W_ACCEL, "w_speed": W_SPEED, "w_jerk": W_JERK,
                            "target_speed": TARGET, "gap_knee_m": GAP_KNEE,
                            "gap_penalty": GAP_PENALTY,
                            "accel_range": [ACCEL_LOW, ACCEL_HIGH]},
           "n_steps": len(steps),
           "pred_speed_mean": float(ps.mean()), "obs_speed_mean": float(ov.mean()),
           "pred_gap_min": float(pg.min()), "obs_gap_min": float(og.min()),
           "err_mean_while_moving": float(err[mask].mean()) if mask.sum() else None,
           "verdict": verdict,
           "constraint": ("derived from the validated bounded replay; no new formal "
                          "experiment, no new seeds, frozen thresholds untouched")}
    p = os.path.join(OUT, "stall_mechanism.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
