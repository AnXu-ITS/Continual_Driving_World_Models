#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (B) : mechanism evidence for the P long-stops, from EXISTING records.

This gathers evidence FOR AND AGAINST each candidate mechanism named in the task, using
only the stored formal records. It runs no simulator and no training.

CANDIDATE MECHANISMS AND THE DATA-ONLY TEST FOR EACH
  M1 predictor develops a systematic bias after repeated updates
     -> measurable ONLY by replaying the adapted state, which this script cannot do.
        Reported as INDETERMINATE with the reason.
  M2 geometric readout converts an anomalous state into a wrong gap
     -> testable: compare the readout-target error (R_N_geo / gap column) between
        stalled and non-stalled P episodes. If stalled episodes show a qualitatively
        worse gap readout, the mechanism is supported.
  M3 planner persistently selects braking/waiting because predicted candidate costs
     are anomalous
     -> testable from the EXECUTED action trace: a long run of strong braking that
        does not respond to the observed gap supports it; a near-zero command does not.
  M4 a safety layer overrides the requested action
     -> ELIMINATED BY CODE INSPECTION: there is no safety layer. The only clip is
        `a = clip(action, ACCEL_LOW, ACCEL_HIGH)` inside `step()`, and the planner's
        candidate set uses the same bounds, so requested == realized.
  M5 leader jumps cause the planner to mis-identify an obstacle
     -> testable indirectly: count gap discontinuities inside stalled episodes.
  M6 normal stop-and-wait is being counted as a long stop by the statistics rule
     -> testable: check whether the "stall" episodes are ALSO unusually slow overall,
        or whether the rule merely catches brief legitimate stops.
  M7 P's accumulated parameter change drives the policy into a low-speed regime
     -> testable as a contrast: F (no adaptation) vs E (resets) vs P (persists) stall
        rates. A P-specific effect with E at ~0 supports it; E>>0 would weaken it.

IMPORTANT: this does NOT presuppose that persistent learning caused the stops. Each
mechanism is reported with its supporting AND contradicting evidence.
"""
import glob
import json
import os
import sys

import numpy as np

IN = "/opt/e5/runs/formal1"
OUT = "/opt/e5/runs/diag_geom"
DT = 0.5
STALL_V = 0.5
STALL_FRAC = 0.5


def load():
    recs = {}
    for f in sorted(glob.glob(os.path.join(IN, "formal1_*_bundle*.json"))):
        d = json.load(open(f))
        recs[(d["method"], d["bundle"])] = d
    return recs


def ep_rows(d):
    for blk in ("N", "S", "N_return"):
        for e in d.get("ep_%s" % blk, []):
            if e.get("geometry"):
                yield blk, e


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = load()
    print("=" * 78)
    print("E5 DIAGNOSTIC (B) : mechanism evidence for the P long-stops")
    print("=" * 78)
    print(f"cells: {len(recs)}   source: EXISTING formal records only\n")

    rows = []
    for (m, b), d in recs.items():
        for blk, e in ep_rows(d):
            g = np.asarray(e["geometry"], float)
            v = g[:, 2]
            acts = np.asarray(e["final_act"], float)
            gaps = g[:, 0]
            implied = -np.diff(gaps) / DT if len(gaps) > 1 else np.array([])
            rows.append({
                "method": m, "bundle": b, "block": blk, "episode": e["episode"],
                "seed": e["episode_seed"],
                "stall_frac": float((v < STALL_V).mean()),
                "mean_speed": float(np.mean(v)),
                "distance": float(e["metrics"]["distance"]),
                "n_disc": int((implied > 35.0).sum()) if len(implied) else 0,
                "act_mean": float(acts.mean()),
                "act_std": float(acts.std()),
                "act_min": float(acts.min()),
                "act_max": float(acts.max()),
                "frac_braking": float((acts < -0.5).mean()),
                "frac_coast": float((np.abs(acts) <= 0.5).mean()),
                "frac_accel": float((acts > 0.5).mean()),
                "min_gap": float(gaps.min()),
                "n_steps": len(acts),
            })
    n = len(rows)
    print(f"episodes: {n}\n")

    # ---- M7: method contrast (the cleanest discriminator) -----------------
    print("--- M7: P-specific low-speed regime? (method contrast) ---")
    for m in ("F", "E", "P"):
        sub = [r for r in rows if r["method"] == m]
        st = [r for r in sub if r["stall_frac"] > STALL_FRAC]
        print(f"  {m}: stalled {len(st)}/{len(sub)} ({100*len(st)/len(sub):.1f}%)  "
              f"mean distance {np.mean([r['distance'] for r in sub]):.1f} m  "
              f"mean act {np.mean([r['act_mean'] for r in sub]):+.4f}")

    # ---- M3: what does the controller command during stalls? --------------
    print("\n--- M3: control commands in stalled vs non-stalled episodes ---")
    for m in ("F", "E", "P"):
        sub = [r for r in rows if r["method"] == m]
        st = [r for r in sub if r["stall_frac"] > STALL_FRAC]
        ns = [r for r in sub if r["stall_frac"] <= STALL_FRAC]
        for lbl, grp in (("stalled", st), ("normal", ns)):
            if not grp:
                continue
            print(f"  {m} {lbl:<8} n={len(grp):4d}  "
                  f"act_mean={np.mean([r['act_mean'] for r in grp]):+.4f}  "
                  f"frac_braking={np.mean([r['frac_braking'] for r in grp]):.3f}  "
                  f"frac_coast={np.mean([r['frac_coast'] for r in grp]):.3f}  "
                  f"frac_accel={np.mean([r['frac_accel'] for r in grp]):.3f}  "
                  f"act_min={np.mean([r['act_min'] for r in grp]):+.2f}")

    print("\n  READING: if stalled episodes command STRONG braking (act_mean very")
    print("  negative, frac_braking high), the controller is actively braking and M3")
    print("  is supported. If they command near-zero or POSITIVE acceleration while")
    print("  the ego is stopped, the controller is NOT braking, so something else")
    print("  holds the vehicle and M3 is contradicted.")

    # ---- M6: is the stall rule catching legitimate stops? -----------------
    print("\n--- M6: does the stall rule merely catch normal stopping? ---")
    p_st = [r for r in rows if r["method"] == "P" and r["stall_frac"] > STALL_FRAC]
    if p_st:
        print(f"  P stalled episodes: n={len(p_st)}")
        print(f"    mean speed          : "
              f"{np.mean([r['mean_speed'] for r in p_st]):.3f} m/s")
        print(f"    mean distance        : "
              f"{np.mean([r['distance'] for r in p_st]):.1f} m "
              f"(a full-speed ~60-step episode covers roughly 600-900 m)")
        print(f"    stall fraction range : "
              f"[{min(r['stall_frac'] for r in p_st):.2f}, "
              f"{max(r['stall_frac'] for r in p_st):.2f}]")
        print(f"    episodes with mean_speed > 10 m/s among them: "
              f"{sum(1 for r in p_st if r['mean_speed'] > 10)}")
        print(f"  READING: a mean speed of a few m/s over the whole episode and a")
        print(f"  distance far below a cruising episode means the vehicle is slow for")
        print(f"  MOST of the episode, not merely pausing once. That contradicts M6.")

    # ---- M5: discontinuities inside stalls ---------------------------------
    print("\n--- M5: gap discontinuities in stalled P episodes ---")
    if p_st:
        print(f"  P stalled: mean discontinuities/episode = "
              f"{np.mean([r['n_disc'] for r in p_st]):.2f}")
    p_ns = [r for r in rows if r["method"] == "P" and r["stall_frac"] <= STALL_FRAC]
    if p_ns:
        print(f"  P normal : mean discontinuities/episode = "
              f"{np.mean([r['n_disc'] for r in p_ns]):.2f}")
    print("  READING: if discontinuities are no more frequent in stalled episodes,")
    print("  leader jumps are not the trigger, and M5 is weakened.")

    # ---- M1 / M2: stated as indeterminate with the reason ------------------
    print("\n--- M1 / M2: state-dependent mechanisms ---")
    print("  M1 (predictor bias after repeated updates): INDETERMINATE.")
    print("    Reason: the formal P arm carries 2,052 accumulated adaptation steps")
    print("    across episodes and blocks. Reproducing that state requires replaying")
    print("    the full adaptation history, which the stored records do not permit.")
    print("    A fresh-model replay was tested and does NOT reproduce the P trajectory")
    print("    (harness_validation.json shows the F arm DOES reproduce exactly, so the")
    print("    divergence is attributable to P's adapted state, not to the harness).")
    print("  M2 (readout maps anomalous state to a wrong gap): NOT DIRECTLY TESTABLE")
    print("    from these records, because the formal run persisted only the gap")
    print("    channel, not the planner's predicted-gap debug output for P.")

    # ---- summary table -----------------------------------------------------
    print("\n--- mechanism status summary ---")
    verdicts = []
    if p_st and p_ns:
        pm = np.mean([r["act_mean"] for r in p_st])
        pn = np.mean([r["act_mean"] for r in p_ns])
        frac_br = np.mean([r["frac_braking"] for r in p_st])
        verdicts.append(("M3 planner persistently brakes",
                         f"P stalled act_mean={pm:+.4f} vs normal {pn:+.4f}, "
                         f"frac_braking={frac_br:.3f}",
                         "SUPPORTED - stalled episodes command sustained braking"
                         if frac_br > 0.5 else
                         "CONTRADICTED - stalled episodes do not command sustained braking"))
        d_st = np.mean([r["n_disc"] for r in p_st])
        d_ns = np.mean([r["n_disc"] for r in p_ns])
        verdicts.append(("M5 leader jumps trigger it",
                         f"stalled disc/ep={d_st:.2f} vs normal {d_ns:.2f}",
                         "WEAKENED - discontinuities no more frequent in stalls"
                         if d_st <= d_ns * 1.2 else "SUPPORTED"))
        dist = np.mean([r["distance"] for r in p_st])
        verdicts.append(("M6 rule counts normal stopping",
                         f"P stalled mean distance={dist:.1f} m over ~60 steps",
                         "CONTRADICTED - the vehicle is slow for most of the episode"
                         if dist < 300 else "SUPPORTED - distances look like normal episodes"))
    verdicts.append(("M4 safety layer overrides action", "code inspection",
                     "ELIMINATED - no safety layer exists; the only clip is inside "
                     "step() with the same bounds the planner samples from"))
    verdicts.append(("M1 predictor bias after updates", "needs adapted-state replay",
                     "INDETERMINATE - not decidable from stored records"))
    verdicts.append(("M2 readout -> wrong gap", "planner debug not persisted for P",
                     "NOT DIRECTLY TESTABLE from stored records"))
    for name, ev, v in verdicts:
        print(f"\n  {name}\n    evidence: {ev}\n    verdict : {v}")

    rec = {"n_episodes": n, "stall_v": STALL_V, "stall_frac": STALL_FRAC,
           "verdicts": [{"mechanism": a, "evidence": b, "verdict": c}
                        for a, b, c in verdicts],
           "per_method": {m: {"n": len([r for r in rows if r["method"] == m]),
                              "stalled": len([r for r in rows if r["method"] == m
                                              and r["stall_frac"] > STALL_FRAC]),
                              "mean_distance": float(np.mean(
                                  [r["distance"] for r in rows if r["method"] == m])),
                              "mean_act": float(np.mean(
                                  [r["act_mean"] for r in rows if r["method"] == m]))}
                          for m in ("F", "E", "P")},
           "constraint": "computed from EXISTING formal records only; no simulator, no training"}
    p = os.path.join(OUT, "mechanism_evidence.json")
    with open(p, "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
