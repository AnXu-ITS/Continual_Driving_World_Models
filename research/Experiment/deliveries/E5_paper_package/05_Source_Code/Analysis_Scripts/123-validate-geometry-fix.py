#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (C) validation : synthetic, hand-checkable cases for the fixed geometry
channel.

The task requires validation on "manually computable two-vehicle scenarios, lane-change
scenarios, leader-switch scenarios, and real diagnostic trajectories". These cases are
constructed so the correct answer can be worked out on paper, which is what makes them
evidence rather than a smoke test.

Each case states the expected result BEFORE running, and the test fails loudly if the
implementation disagrees.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_geometry_fixed import GeometryStep, closing_speed, contract_verdict
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S

DT = 0.5
FAILS = []


def check(name, got, want, tol=1e-9):
    if want is None:
        ok = got is None
    elif isinstance(want, bool):
        ok = (got == want)
    else:
        ok = (got is not None) and abs(float(got) - float(want)) <= tol
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}: got={got}  want={want}")
    if not ok:
        FAILS.append(name)


def step(bumpers, leader="L1", comparable=True, ego_v=20.0, rel=-2.0):
    return GeometryStep(
        gap_centre_m=(bumpers + 5.0) if bumpers is not None else None,
        bumpers_m=bumpers, rel_speed=rel, ego_speed=ego_v, ego_accel=0.0,
        leader_id=leader, comparable=comparable, ttc_s=None, close_speed_ms=None)


def main():
    print("=" * 78)
    print("E5 DIAGNOSTIC (C) : fixed geometry channel, hand-checkable validation")
    print("=" * 78)
    print(f"frozen thresholds reused, unchanged: GAP_MIN={GAP_MIN_M} m, "
          f"TTC_MIN={TTC_MIN_S} s\n")

    # ---- case 1: two vehicles, closing, same leader ------------------------
    print("--- case 1: two-vehicle scenario, same leader, closing ---")
    # gap shrinks 50 m -> 45 m over 0.5 s => closing speed 10 m/s  (hand-checkable)
    a = step(50.0)
    b = step(45.0)
    check("closing speed over 0.5 s for a 5 m shrink", closing_speed(a, b, DT), 10.0)

    # ---- case 2: leader identity switch ------------------------------------
    print("\n--- case 2: leader identity switch (the defect that produced 114 m/s) ---")
    a = step(60.0, leader="L1")
    b = step(3.0, leader="L2")           # a DIFFERENT vehicle, much closer
    check("closing speed across an identity change must be None, not 114 m/s",
          closing_speed(a, b, DT), None)
    # the naive computation, for the record
    naive = (a.bumpers_m - b.bumpers_m) / DT
    print(f"        (the original code would have reported {naive:.1f} m/s)")

    # ---- case 3: gap opens up, still same leader ---------------------------
    print("\n--- case 3: same leader, gap opening ---")
    a = step(30.0)
    b = step(35.0)
    check("closing speed is NEGATIVE when the gap opens",
          closing_speed(a, b, DT), -10.0)

    # ---- case 4: lane-change makes the pair incomparable -------------------
    print("\n--- case 4: leader mid-lane-change is not comparable ---")
    a = step(40.0, leader="L1", comparable=True)
    b = step(38.0, leader="L1", comparable=False)
    check("closing speed across a lane-change step must be None",
          closing_speed(a, b, DT), None)

    # ---- case 5: no leader is ABSENCE, not a 60 m gap ----------------------
    print("\n--- case 5: missing-value semantics ---")
    no_leader = GeometryStep(gap_centre_m=None, bumpers_m=None, rel_speed=None,
                             ego_speed=20.0, ego_accel=0.0, leader_id=None,
                             comparable=True, ttc_s=None, close_speed_ms=None)
    v = contract_verdict(no_leader)
    check("no leader -> not judged (not 'compliant at 60 m')", v["judged"], False)
    check("no leader -> cannot violate", v["violate"], False)
    check("no leader -> closing speed is None", closing_speed(no_leader, no_leader, DT), None)

    # ---- case 6: contract uses BUMPER clearance, not centre distance -------
    print("\n--- case 6: bumper clearance vs centre distance ---")
    # bumpers 7.9 m < 8.0 threshold -> VIOLATION
    # centre distance would be 12.9 m, which the old code would call SAFE
    s = step(7.9, comparable=True)
    s.ttc_s = None
    v = contract_verdict(s)
    check(f"bumpers {7.9} m < {GAP_MIN_M} m -> gap violation", v["violate_gap"], True)
    print(f"        centre distance for the same geometry would be "
          f"{s.gap_centre_m:.1f} m, which the ORIGINAL code would have judged SAFE")
    # inverse: centre distance below threshold but bumpers well clear
    s2 = GeometryStep(gap_centre_m=7.0, bumpers_m=2.0, rel_speed=0.0, ego_speed=0.0,
                      ego_accel=0.0, leader_id="L1", comparable=True, ttc_s=None,
                      close_speed_ms=None)
    v2 = contract_verdict(s2)
    check("bumpers 2.0 m < 8.0 -> violation (both metrics agree here)",
          v2["violate_gap"], True)

    # ---- case 7: TTC only within one identity -----------------------------
    print("\n--- case 7: TTC pairing semantics ---")
    s = step(20.0, comparable=True)
    s.ttc_s = 1.0                      # closing, below the frozen 1.5 s
    v = contract_verdict(s)
    check("TTC 1.0 s < 1.5 s -> ttc violation", v["violate_ttc"], True)
    s2 = step(20.0, comparable=True)
    s2.ttc_s = None                    # not closing -> no TTC, no violation
    v2 = contract_verdict(s2)
    check("no TTC (not closing) -> no ttc violation", v2["violate_ttc"], False)

    # ---- case 8: incomparable step is UNJUDGED, not compliant -------------
    print("\n--- case 8: incomparable step must not be reported as compliant ---")
    s = step(2.0, comparable=False)    # would be a violation if judged
    v = contract_verdict(s)
    check("incomparable -> judged=False", v["judged"], False)
    check("incomparable -> violate=False but NOT a clean bill of health",
          v["violate"], False)
    print(f"        reason: {v['reason']}")

    # ---- case 9: full synthetic trajectory with a switch ------------------
    print("\n--- case 9: synthetic trajectory, switch in the middle ---")
    seq = [step(50.0, "L1"), step(48.0, "L1"), step(46.0, "L1"),
           step(10.0, "L2"), step(9.0, "L2")]
    closes = []
    for i in range(1, len(seq)):
        closes.append(closing_speed(seq[i - 1], seq[i], DT))
    # expected: 4, 4, None (identity switch), 2
    check("step1 closing", closes[0], 4.0)
    check("step2 closing", closes[1], 4.0)
    check("step3 closing across the switch is None", closes[2], None)
    check("step4 closing within L2", closes[3], 2.0)
    print(f"        series = {closes}")
    worst = max((c for c in closes if c is not None), default=0.0)
    print(f"        max valid closing speed = {worst:.1f} m/s "
          f"(the original code reported the naive value across the switch)")

    # ---- case 10: thresholds unchanged ------------------------------------
    print("\n--- case 10: frozen thresholds are reused, not redefined ---")
    from e5_safety_contract import GAP_MIN_M as G0, TTC_MIN_S as T0
    from e5_geometry_fixed import GAP_MIN_M as G1, TTC_MIN_S as T1
    check("GAP_MIN_M unchanged", G1, G0)
    check("TTC_MIN_S unchanged", T1, T0)

    print("\n" + "=" * 78)
    print(f"VALIDATION: {'PASS - all cases agree with the hand-computed expectation' if not FAILS else 'FAIL: ' + str(FAILS)}")
    print("=" * 78)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
