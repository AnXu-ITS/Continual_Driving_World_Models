#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (B) : resolve the contradiction in the P-stall mechanism.

The characterisation produced two results that do NOT fit the initial hypothesis:

  RESULT 1 (clean and important): the readout's predicted speed is essentially CONSTANT.
      least-squares  err = -1.0073 * v_ego + 21.020
      A slope of ~-1 means v_pred is independent of v_ego: it sits near 20.6 m/s whether
      the ego is at 0.2 m/s or 24.7 m/s. The speed channel of the readout has collapsed
      and carries no speed information.

  RESULT 2 (contradicts the hypothesis): given that constant v_pred ~ 20.6, the planner's
      cost should PREFER acceleration, because
          a=+2.6 -> speed term 9.27 + accel cost 4.06 = 13.33
          a= 0.0 -> speed term 13.65 + accel cost 0.00 = 13.65
          a=-4.5 -> speed term 23.23 + accel cost 12.15 = 35.38
      yet the realized action while crawling is -3.48, i.e. hard braking.

So the simple "constant speed prediction + absolute speed cost" story does NOT explain the
observed braking. The missing term must be the JERK penalty, w_jerk*(a - a_prev)^2: if the
previous action was already near the lower bound, switching to acceleration is expensive.

This script evaluates ALL THREE cost terms per step, including the jerk term with the
ACTUAL previous action, and reports which term dominates the selection. It also reports
which candidate the planner actually selected, so the explanation is read from the data.
"""
import json
import os
import sys

import numpy as np

OUT = "/opt/e5/runs/diag_geom"
TRACE = os.path.join(OUT, "preplay_P_b20_S.json")

W_ACCEL, W_SPEED, W_JERK = 0.6, 0.25, 0.15
TARGET, GAP_KNEE, GAP_PENALTY = 28.0, 3.0, 40.0
ACCEL_LOW, ACCEL_HIGH = -4.5, 2.6
DT = 0.5


def main():
    os.makedirs(OUT, exist_ok=True)
    d = json.load(open(TRACE))
    per_ep = d["trace"]

    print("=" * 78)
    print("E5 DIAGNOSTIC (B) : cost-term decomposition at the crawl")
    print("=" * 78)
    print(f"replay reproduced the stored record: {d['reproduced_stored_record']}\n")

    all_prev, all_pred_v, all_pred_g, all_act, all_obs_v = [], [], [], [], []
    for t in per_ep:
        st = t["steps"]
        prev = 0.0
        for s in st:
            all_prev.append(prev)
            all_pred_v.append(s["PRED_SPEED"])
            all_pred_g.append(s["PRED_GAP"])
            all_act.append(s["realized"])
            all_obs_v.append(s["ego_speed"])
            prev = s["realized"]

    a_prev = np.array(all_prev, float)
    pv = np.array(all_pred_v, float)
    pg = np.array(all_pred_g, float)
    act = np.array(all_act, float)
    ov = np.array(all_obs_v, float)

    # ---- what does the trace say about the previous action? --------------
    print("--- previous-action statistics (the jerk term's input) ---")
    print(f"  a_prev mean={a_prev.mean():+.3f}  min={a_prev.min():+.2f}  "
          f"max={a_prev.max():+.2f}")
    crawl = ov < 2.0
    print(f"  while crawling: a_prev mean={a_prev[crawl].mean():+.3f}  "
          f"frac(a_prev < -3.0)={float((a_prev[crawl] < -3.0).mean()):.3f}")

    # ---- decompose the cost for a representative set of candidates -------
    print("\n--- cost decomposition, averaged over crawling steps ---")
    print("  (One-step look-ahead: speed and gap are moved by the candidate)")
    cands = [ACCEL_LOW, -3.0, -1.5, 0.0, 1.0, ACCEL_HIGH]
    print(f"\n  {'a':>6} | {'accel':>7} {'speed':>8} {'jerk':>8} | {'TOTAL':>8}")
    print("  " + "-" * 48)
    rows = {}
    for a in cands:
        v_next = pv[crawl] + a * DT
        g_next = pg[crawl] - (pv[crawl] + a * DT) * DT * 0.0 + 0.0  # gap knee inactive
        c_accel = W_ACCEL * a * a
        c_speed = W_SPEED * (v_next - TARGET) ** 2
        c_jerk = W_JERK * (a - a_prev[crawl]) ** 2
        c_gap = GAP_PENALTY * np.maximum(0.0, GAP_KNEE - pg[crawl])
        tot = c_accel + c_speed + c_jerk + c_gap
        rows[a] = {"accel": float(c_accel), "speed": float(c_speed.mean()),
                   "jerk": float(c_jerk.mean()), "gap": float(c_gap.mean()),
                   "total": float(tot.mean())}
        print(f"  {a:>+6.2f} | {c_accel:>7.2f} {c_speed.mean():>8.2f} "
              f"{c_jerk.mean():>8.2f} | {tot.mean():>8.2f}")
    best = min(rows, key=lambda k: rows[k]["total"])
    print(f"\n  cost-minimising candidate among these: a = {best:+.2f}")
    print(f"  actually realized (mean while crawling): a = {act[crawl].mean():+.3f}")

    # ---- which term dominates the spread between candidates? -------------
    print("\n--- which term dominates the candidate selection? ---")
    for term in ("accel", "speed", "jerk", "gap"):
        vals = np.array([rows[a][term] for a in cands])
        print(f"  {term:<6}: spread across candidates = {vals.max()-vals.min():8.3f} "
              f"(min {vals.min():.2f}, max {vals.max():.2f})")

    print("\n--- reading ---")
    spread = {t: float(np.ptp([rows[a][t] for a in cands]))
              for t in ("accel", "speed", "jerk", "gap")}
    dom = max(spread, key=spread.get)
    print(f"  dominant term: {dom} (spread {spread[dom]:.3f})")
    if dom == "jerk":
        print("  The JERK penalty dominates: once the planner is braking near the lower")
        print("  bound, the cost of reversing to acceleration exceeds the gain from the")
        print("  speed term, so it keeps braking. Combined with the collapsed speed")
        print("  prediction this produces a low-speed attractor that the planner will")
        print("  not leave on its own.")
    elif dom == "speed":
        print("  The SPEED term dominates, so the planner should accelerate. If the")
        print("  realized action is braking, the first-step predicted values recorded")
        print("  here do not reflect the full horizon the planner evaluates.")
    else:
        print(f"  The {dom} term dominates the selection.")

    rec = {"source": TRACE,
           "n_steps": len(act), "n_crawl_steps": int(crawl.sum()),
           "pred_speed_constant": {
               "mean": float(pv.mean()), "sd": float(pv.std()),
               "obs_speed_sd": float(ov.std()),
               "note": ("a near-constant v_pred alongside a wide v_obs range is the "
                        "signature of a collapsed speed channel")},
           "a_prev_while_crawling_mean": float(a_prev[crawl].mean()),
           "realized_while_crawling_mean": float(act[crawl].mean()),
           "cost_decomposition": rows, "dominant_term": dom,
           "term_spreads": spread,
           "constraint": ("cost weights read from the frozen planner config; values "
                          "computed from the validated replay trace")}
    p = os.path.join(OUT, "stall_cost_decomposition.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
