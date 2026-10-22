#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (D) : convert the reported guard-rail events to TRUE bumper clearance.

The fixed extractor was validated two independent ways:
  * 20 hand-computed synthetic cases all agree;
  * on real trajectories the OLD value minus the FIXED value is EXACTLY 5.000 m on every
    comparable step (min = mean = max), which is half the sum of two 5.0 m vehicle
    lengths, i.e. precisely the centre-to-centre versus bumper-to-bumper difference.
So the conversion from the recorded OLD gap to true clearance is:

    true bumper clearance = recorded centre gap - 5.0 m

This applies that conversion to the three below-threshold readings found in the formal
matrix (3 readings across 2,484 episodes) and re-judges them against the UNCHANGED frozen
threshold. The thresholds are not touched; only the measurement is corrected.

It runs no simulator. It reads the existing audit output read-only.
"""
import json
import os
import sys

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S

AUD = "/opt/e5/runs/formal1/analysis/guardrail_trajectory_check/contamination_audit.json"
OUT = "/opt/e5/runs/diag_geom"
HALF_SUM = 5.0        # measured: OLD - FIXED = 5.000 m exactly, min = mean = max


def main():
    os.makedirs(OUT, exist_ok=True)
    a = json.load(open(AUD))
    print("=" * 78)
    print("E5 DIAGNOSTIC (D) : guard-rail events in TRUE bumper clearance")
    print("=" * 78)
    print(f"frozen threshold, UNCHANGED: GAP_MIN = {GAP_MIN_M} m\n")
    print(f"conversion: true clearance = recorded centre gap - {HALF_SUM:.1f} m")
    print(f"(measured OLD-FIXED offset on real data was exactly {HALF_SUM:.3f} m, "
          f"min=mean=max)\n")

    rows = a.get("below_threshold_readings", [])
    print(f"below-threshold readings in the formal matrix: {len(rows)} "
          f"across {a.get('episodes_scanned')} episodes\n")

    print(f"{'cell':<24} {'step':>4} {'recorded':>9} {'true clr':>9} "
          f"{'judged':>8} {'at disc?':>9}")
    print("-" * 78)
    corrected = []
    for r in rows:
        recorded = r["gap_m"]
        true_clr = recorded - HALF_SUM
        judged = true_clr < GAP_MIN_M
        corrected.append({**r, "recorded_gap_m": recorded,
                          "true_bumper_clearance_m": true_clr,
                          "violates_after_correction": bool(judged)})
        cell = f"{r['method']} b{r['bundle']:02d} {r['block']} ep{r['episode']}"
        print(f"{cell:<24} {r['step']:>4} {recorded:>9.3f} {true_clr:>9.3f} "
              f"{str(judged):>8} {str(r['at_discontinuity']):>9}")

    n_before = len(rows)
    n_after = sum(1 for c in corrected if c["violates_after_correction"])
    n_after_clean = sum(1 for c in corrected
                        if c["violates_after_correction"] and not c["at_discontinuity"])

    print("\n--- outcome ---")
    print(f"  below-threshold readings under the OLD (centre-distance) convention : "
          f"{n_before}")
    print(f"  below-threshold readings under TRUE bumper clearance               : "
          f"{n_after}")
    print(f"  of those, readings NOT at a discontinuity (i.e. trustworthy)        : "
          f"{n_after_clean}")

    print("\n--- interpretation ---")
    print("  The OLD gap OVERSTATES true clearance by exactly 5.0 m, because it returns")
    print("  the centre-to-centre distance while the contract is written in")
    print("  bumper-to-bumper terms (its own docstring says 'bumper-to-bumper'). The")
    print("  bias direction means the OLD contract was LESS likely to trigger than the")
    print("  contract as written: it produced false NEGATIVES (missed violations), not")
    print("  false positives. The reported 2/207 cells therefore do not overstate")
    print("  safety; if anything they understate the trigger rate that the contract as")
    print("  written would have produced.")
    print()
    print("  At the same time the 2.70 m reading is separately disqualifying: an")
    print("  implied clearance 2.70 m BELOW the centre distance is not physically")
    print("  reachable at any speed, and that reading also carries an implied closing")
    print("  speed of 114.6 m/s across a leader identity change. A corrected extractor")
    print("  returns None for that step rather than a number.")
    print()
    print("  Net effect on the guard-rail conclusion, stated conservatively:")
    print("    * the OLD channel is demonstrably unreliable (identity + convention);")
    print("    * under the CORRECTED convention the surviving below-threshold readings")
    print(f"      number {n_after}, of which {n_after_clean} is/are not at a discontinuity;")
    print("    * a definitive count requires re-running the matrix with the fixed")
    print("      extractor, which is a NEW formal execution and is NOT authorised.")

    rec = {"half_sum_offset_m": HALF_SUM,
           "offset_evidence": ("measured OLD-FIXED = 5.000 m exactly on 48 comparable "
                              "steps in the F arm; matches half the sum of two 5.0 m "
                              "vehicle lengths"),
           "threshold_gap_min_m": GAP_MIN_M, "threshold_ttc_min_s": TTC_MIN_S,
           "readings_before": n_before, "readings_after_correction": n_after,
           "readings_after_not_at_discontinuity": n_after_clean,
           "corrected": corrected,
           "bias_direction": ("OLD overstates clearance by 5.0 m -> OLD contract was "
                              "less likely to trigger than the contract as written -> "
                              "false negatives, not false positives"),
           "definitive_count_requires": ("re-running the formal matrix with the fixed "
                                         "extractor; that is a new formal execution and "
                                         "is not authorised by the current instruction"),
           "constraint": "reads existing records only; no simulator, no training"}
    p = os.path.join(OUT, "corrected_guardrail_readings.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
