#!/usr/bin/env python3
"""
E5 : the fixed safety contract of design section 6.1.

WHY THIS EXISTS
---------------
Section 6.1 lists "设置固定安全合同" (set a fixed safety contract) as one of the
reasons for using SUMO. It was not implemented, and the variance pilot then found
the deployment task DEGENERATE: completion 1.000 and collision 0.000 for all three
methods across 108 episodes each, so no deployment metric could separate F, E and P.
The missing safety contract is exactly that gap.

WHY IT CAN BE ADDED WITHOUT CHANGING THE ENVIRONMENT
----------------------------------------------------
A safety contract is a PROPERTY OF THE EXECUTED TRAJECTORY, not a reward and not a
control input. It is evaluated offline from the recorded per-step geometry, so
adding it changes no environment code, no observation interface, no scenario
parameter, and therefore does NOT invalidate the five M0 hashes or the frozen
scenario hash. That property is what makes this the right place to close the defect:
the alternative (adding a reward or a failure trigger inside the env) would have
invalidated every M0 checkpoint.

DEFINITION
----------
Two independent clauses, both evaluated on quantities the ego can observe:

  1. GAP   : the minimum bumper-to-bumper gap to a SAME-LANE leader must stay
             >= GAP_MIN metres.
  2. TTC   : the time-to-collision implied by the closing speed must stay
             >= TTC_MIN seconds whenever the gap is closing.

TTC = gap / max(0, ego_speed - leader_speed), i.e. time until contact at the
current closing rate. When not closing, TTC is +inf and the clause passes.

LANE SCOPE IS LOAD-BEARING. The contract applies to SAME-LANE leaders only. An
earlier version also treated ADJACENT-lane vehicles as constraints, which produced
a demonstrable false positive: in a trace the reported gap collapsed from 31.78 m
to 3.02 m in a single step while the closing rate stayed POSITIVE (+6.54 m/s, i.e.
the ego was pulling away from the vehicle in question). The cause was ordinary
overtaking - the ego in lane 1 passing a slower vehicle in lane 0, 3.2 m away
laterally. A vehicle the ego is driving past is not a car-following constraint and
the ego is not obliged to brake for it, so counting it made a competent controller
appear to violate the contract on every episode.

Adjacent-lane vehicles are still OBSERVED (they appear in the BEV neighbour channel
and in geometry columns 4-5 as `lat_gap` / `lat_speed`), but they are kept out of
the longitudinal contract. They would belong in a lateral-conflict clause, which
this contract deliberately does not define: the environment has no lateral action
and therefore imposes no lateral obligation.

The thresholds are FIXED here and are part of the analysis spec, not tuned per
method or per bundle. Changing either threshold changes the outcome, so they are
frozen in FREEZE-MANIFEST.json.

HONEST SCOPE
------------
This is a SAFETY CONTRACT, not a crash model. A violation means "the ego entered a
gap/time headway that a deployed system should not accept", not "a collision
occurred". SUMO's own collision count remains reported separately. Any E5 claim
resting on this contract must say which of the two it means.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

# --- frozen thresholds ------------------------------------------------------
GAP_MIN_M = 8.0        # m   minimum acceptable bumper-to-bumper gap
TTC_MIN_S = 1.5        # s   minimum acceptable time-to-collision while closing
# ---------------------------------------------------------------------------


def ttc(gap: float, ego_speed: float, leader_speed: Optional[float]) -> float:
    """Time to collision in seconds, or +inf when not closing / no leader."""
    if leader_speed is None:
        return float("inf")
    closing = ego_speed - leader_speed
    if closing <= 1e-6:
        return float("inf")
    if gap <= 0:
        return 0.0
    return gap / closing


def evaluate_step(gap: float, leader_rel_speed: Optional[float],
                  ego_speed: float, gap_min: float = GAP_MIN_M,
                  ttc_min: float = TTC_MIN_S) -> Dict[str, Any]:
    """Judge one decision step against the contract.

    `leader_rel_speed` is leader_speed - ego_speed (the sign convention the
    environment's geometry vector already uses). Passing None means no leader was
    observed within range, in which case the step cannot violate.
    """
    if leader_rel_speed is None:
        return {"violate_gap": False, "violate_ttc": False, "violate": False,
                "ttc": float("inf"), "gap": float(gap), "gap_min": gap_min,
                "ttc_min": ttc_min}
    leader_speed = ego_speed + leader_rel_speed
    t = ttc(gap, ego_speed, leader_speed)
    v_gap = gap < gap_min
    v_ttc = t < ttc_min
    return {"violate_gap": bool(v_gap), "violate_ttc": bool(v_ttc),
            "violate": bool(v_gap or v_ttc), "ttc": float(t), "gap": float(gap),
            "gap_min": gap_min, "ttc_min": ttc_min}


def evaluate_episode(geometry: Sequence[Sequence[float]],
                     gap_min: float = GAP_MIN_M,
                     ttc_min: float = TTC_MIN_S) -> Dict[str, Any]:
    """Judge a whole episode from its recorded geometry rows.

    Each row is (gap, rel_speed, ego_speed, ego_accel) - the same vector the
    world model's geometric readout predicts, which is why the contract can also
    be evaluated on a PREDICTED rollout for the decision-utility chain.
    """
    n_viol = 0
    first_viol = None
    min_gap = float("inf")
    min_ttc = float("inf")
    n_steps = 0
    for i, row in enumerate(geometry):
        gap = float(row[0]); rel = float(row[1]); v = float(row[2])
        n_steps += 1
        r = evaluate_step(gap, rel, v, gap_min, ttc_min)
        if r["gap"] < min_gap:
            min_gap = r["gap"]
        if r["ttc"] < min_ttc:
            min_ttc = r["ttc"]
        if r["violate"]:
            n_viol += 1
            if first_viol is None:
                first_viol = i
    return {
        "n_steps": n_steps,
        "n_violations": n_viol,
        "violation_rate": (n_viol / n_steps) if n_steps else 0.0,
        "first_violation_step": first_viol,
        "min_gap_m": min_gap if min_gap != float("inf") else None,
        "min_ttc_s": None if min_ttc == float("inf") else min_ttc,
        "episode_failed": bool(n_viol > 0),
        "gap_min_m": gap_min,
        "ttc_min_s": ttc_min,
    }


def contract_summary(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate contract outcomes over a set of episodes.

    Reports the FAILURE RATE, which is the quantity the degenerate task lacked:
    before the contract existed every method scored 1.000 completion, so nothing
    could separate them. A non-degenerate task needs this rate to be strictly
    between 0 and 1 and to differ across methods.
    """
    if not episodes:
        return {}
    failed = [e["episode_failed"] for e in episodes]
    rates = [e["violation_rate"] for e in episodes]
    gaps = [e["min_gap_m"] for e in episodes if e["min_gap_m"] is not None]
    ttcs = [e["min_ttc_s"] for e in episodes if e["min_ttc_s"] is not None]
    return {
        "n_episodes": len(episodes),
        "failure_rate": sum(failed) / len(failed),
        "mean_violation_rate": sum(rates) / len(rates),
        "mean_min_gap_m": (sum(gaps) / len(gaps)) if gaps else None,
        "mean_min_ttc_s": (sum(ttcs) / len(ttcs)) if ttcs else None,
        "degenerate": len({bool(f) for f in failed}) == 1,
    }
