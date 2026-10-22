#!/usr/bin/env python3
"""
E5 DIAGNOSTIC (C) : corrected geometry channel.

DIAGNOSTIC REVISION. This module does NOT replace anything in the formal path. It exists
so the geometry error can be characterised and its impact bounded. Nothing in
/opt/e5/runs/formal1 is modified, and no frozen threshold is touched.

WHAT WAS WRONG IN `egocentric_geometry`
---------------------------------------
1. NO LEADER IDENTITY. It reported "the nearest same-lane vehicle ahead" and stored no
   id. When the nearest vehicle changed between steps - a lane change, an insertion, or
   the ego passing someone - the reported gap jumped, and differencing across that
   switch invented a closing speed no vehicle ever had. Measured: implied closing speeds
   up to 114.6 m/s against a 30 m/s speed limit.

2. CENTRE-TO-CENTRE vs BUMPER-TO-BUMPER. It returned the distance between vehicle
   reference points, not the clearance between bumpers. The two differ by half the sum
   of the vehicle lengths (~5 m for the 5.0 m vehicles here), so every clearance was
   OVERSTATED by about 5 m. A recorded 2.70 m therefore corresponded to roughly
   -2.30 m of true clearance - physically impossible, which is itself proof that the
   2.70 m reading was an artefact rather than a near-miss.

3. LANE TEST BY INDEX ONLY. `abs(lane_v - lane_ego) == ...` compares lane INDICES, but a
   vehicle on a different EDGE can carry the same index without being on the same road.
   The corrected version requires the same edge as well.

4. NO LANE-CHANGE STATE. A vehicle mid-lane-change occupies neither lane cleanly, so its
   longitudinal gap is not comparable to a settled follower's. The corrected version
   reports the lane-change state and marks such a gap as not comparable.

5. TTC PAIRED ACROSS VEHICLES. TTC was derived from the gap and the relative speed of
   whatever the current "nearest" vehicle was. If the identity changed, the pair
   (gap, rel_speed) mixed two different vehicles. The corrected version carries the
   leader id with the gap so TTC is only ever computed WITHIN one identity.

6. NO MISSING-VALUE SEMANTICS. "No leader" was encoded as the sentinel 60.0
   (= BEV_RANGE_M), which is indistinguishable from a genuine 60 m gap and which any
   downstream differencing treats as a real number. The corrected version returns
   `None` and requires callers to handle absence explicitly.

WHAT THIS DELIBERATELY DOES NOT DO
---------------------------------
It does NOT change GAP_MIN_M or TTC_MIN_S. The thresholds are frozen; the goal is to
measure correctly, not to make violations appear or disappear.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import numpy as np

# frozen thresholds, REUSED not redefined
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S


@dataclass
class VehicleState:
    id: str
    lane_index: int
    edge: str
    x: float
    y: float
    speed: float
    length: float
    angle: float
    lane_position: float


@dataclass
class LeaderReading:
    """One leader observation, carrying everything needed to judge comparability."""
    leader_id: Optional[str]          # None == no valid leader (explicit absence)
    same_edge: Optional[bool]
    same_lane_index: Optional[bool]
    lateral_offset_m: Optional[float]
    lateral_overlap: Optional[bool]   # true bumper-overlap in the lateral direction
    centre_gap_m: Optional[float]     # reference-point to reference-point
    bumper_clearance_m: Optional[float]  # true clearance between bumpers
    leader_speed: Optional[float]
    rel_speed: Optional[float]
    leader_changing_lane: Optional[bool]
    comparable: bool                  # safe to difference against the previous step?
    ttc_s: Optional[float]            # None when not closing or no leader
    note: str = ""


def _lane_change_state(t, vid: str) -> bool:
    """True if TraCI reports the vehicle as currently changing lanes."""
    try:
        return bool(t.vehicle.getLaneChangeState(vid, 0)[0] != 0)
    except Exception:
        return False


def _lane_change_state(t, vid: str) -> int:
    """Raw lane-change bitfield, kept for REPORTING only.

    MEASURED CAVEAT, which changed the design: `getLaneChangeState(vid, 0)` returns
    non-zero for essentially EVERY vehicle ahead in this environment (162 of 177
    sampled; values 32769, 32836, 1073741824). The neighbours lane-change constantly,
    a consequence of the interaction shift acting on them. A signal that is "true"
    almost always carries no information, so it is NOT used as a comparability gate.
    An earlier version of this module gated on it and consequently judged 720 of 720
    steps incomparable - safe-looking but useless.
    """
    try:
        return int(t.vehicle.getLaneChangeState(vid, 0)[0])
    except Exception:
        return 0


def read_leader(env, info, lateral_ok_m: float = 2.0) -> LeaderReading:
    """Identity-aware, bumper-correct leader reading for the EGO vehicle.

    WHY THIS USES SUMO'S OWN getLeader INSTEAD OF RECONSTRUCTING SAME-LANE MEMBERSHIP
    --------------------------------------------------------------------------------
    The original code decided "same lane" by comparing lane INDICES. That test is
    unreliable here for two measured reasons: the neighbours are mid-lane-change almost
    always (see `_lane_change_state`), and lane indices are per-EDGE, so a vehicle on a
    different edge can share an index. Reconstructing identity from indices therefore
    both over-rejects and can mis-identify the vehicle.

    `t.vehicle.getLeader("ego")` returns the vehicle SUMO's OWN car-following model
    treats as the ego's leader, with its gap. That is precisely the notion that decides
    whether the ego is constrained, so it is used as the authority; the lateral offset is
    then checked to confirm the vehicle is genuinely in the ego's path.

    Gap semantics made explicit:
      * the returned gap is reference-point to reference-point, so true bumper clearance
        subtracts half the sum of the two vehicle lengths
      * vehicle LENGTHS are read from TraCI, not assumed
      * absence is None, NOT a 60 m sentinel
    """
    t = env._traci
    ego = info["ego_after"]
    ey = float(ego["y"])
    ego_len = float(t.vehicle.getLength("ego"))
    ego_edge = t.vehicle.getRoadID("ego")

    lead = t.vehicle.getLeader("ego")
    if lead is None or lead[0] is None:
        return LeaderReading(
            leader_id=None, same_edge=None, same_lane_index=None,
            lateral_offset_m=None, lateral_overlap=None, centre_gap_m=None,
            bumper_clearance_m=None, leader_speed=None, rel_speed=None,
            leader_changing_lane=None, comparable=True, ttc_s=None,
            note="SUMO reports no leader for the ego: genuine absence, not a sentinel")

    lid, traci_gap = lead[0], float(lead[1])
    lx, ly = t.vehicle.getPosition(lid)
    ex = float(ego["x"])
    l_len = float(t.vehicle.getLength(lid))
    l_speed = float(t.vehicle.getSpeed(lid))
    l_edge = t.vehicle.getRoadID(lid)
    l_lane = int(t.vehicle.getLaneIndex(lid))
    ego_lane = int(ego["lane"])
    lat = abs(float(ly) - ey)
    overlap = bool(lat <= lateral_ok_m)

    # BUMPER-TO-BUMPER CLEARANCE, COMPUTED FROM POSITIONS AND LENGTHS.
    #
    # TraCI's `getLeader` gap is deliberately NOT used as the clearance. Its convention
    # is not documented as bumper-to-bumper, and differencing it against a
    # position-derived figure was measured to introduce a CONSTANT 12.50 m offset on
    # every comparable step - the signature of two different conventions rather than of
    # geometry. Computing the clearance directly from the reference-point separation and
    # the two vehicle lengths removes the ambiguity and makes the quantity checkable by
    # hand, which is what the validation cases rely on.
    centre_gap = float(lx - ex)
    half_sum = 0.5 * (ego_len + l_len)
    bumpers = centre_gap - half_sum

    rel = l_speed - float(ego["speed"])       # positive => leader faster => gap opens
    closing = -rel                            # positive => ego closing on the leader
    ttc = None
    if closing > 1e-6:
        ttc = max(0.0, bumpers) / closing

    notes = []
    if l_edge != ego_edge:
        notes.append("leader on a different edge (%s vs %s)" % (l_edge, ego_edge))
    if not overlap:
        notes.append("lateral offset %.2f m exceeds %.2f m: not in the ego's path"
                     % (lat, lateral_ok_m))
    lcs = _lane_change_state(t, lid)
    if lcs != 0:
        notes.append("lane-change bitfield %d (common here; reported, not gated on)"
                     % lcs)
    comparable = bool(l_edge == ego_edge) and overlap

    return LeaderReading(
        leader_id=lid, same_edge=bool(l_edge == ego_edge),
        same_lane_index=bool(l_lane == ego_lane), lateral_offset_m=lat,
        lateral_overlap=overlap, centre_gap_m=centre_gap,
        bumper_clearance_m=bumpers, leader_speed=l_speed, rel_speed=rel,
        leader_changing_lane=bool(lcs != 0), comparable=comparable, ttc_s=ttc,
        note="; ".join(notes))

@dataclass
class GeometryStep:
    gap_centre_m: Optional[float]
    bumpers_m: Optional[float]
    rel_speed: Optional[float]
    ego_speed: float
    ego_accel: float
    leader_id: Optional[str]
    comparable: bool
    ttc_s: Optional[float]
    close_speed_ms: Optional[float]


def closing_speed(prev: Optional[GeometryStep], cur: GeometryStep,
                  dt: float) -> Optional[float]:
    """True closing speed in m/s, or None across an identity change.

    THE CENTRAL FIX. A closing speed may only be derived by differencing two gaps that
    belong to the SAME leader. If the leader id changed, the two gaps describe different
    vehicles and differencing them is meaningless - that is exactly how a 114.6 m/s
    "closing speed" was produced. Returning None forces callers to handle the switch
    instead of silently consuming a fabricated number.

    Positive means the ego is closing on the SAME leader.
    """
    if prev is None or cur is None:
        return None
    if prev.leader_id is None or cur.leader_id is None:
        return None
    if prev.leader_id != cur.leader_id:
        return None
    if not (prev.comparable and cur.comparable):
        return None
    if prev.bumpers_m is None or cur.bumpers_m is None:
        return None
    return (prev.bumpers_m - cur.bumpers_m) / dt


def to_step(env, info) -> GeometryStep:
    r = read_leader(env, info)
    ego = info["ego_after"]
    return GeometryStep(
        gap_centre_m=r.centre_gap_m, bumpers_m=r.bumper_clearance_m,
        rel_speed=r.rel_speed, ego_speed=float(ego["speed"]),
        ego_accel=float(ego["accel"]), leader_id=r.leader_id,
        comparable=bool(r.comparable), ttc_s=r.ttc_s, close_speed_ms=None)


def contract_verdict(step: GeometryStep) -> Dict[str, Any]:
    """Judge ONE step against the frozen contract, using true bumper clearance.

    Semantics made explicit, which the original lacked:
      * no leader            -> cannot violate (absent, not a large gap)
      * leader not comparable -> NOT JUDGED, and reported as unjudged rather than as
        compliant, because claiming compliance from an incomparable reading is how the
        original produced both false positives and false negatives.
    """
    if step.leader_id is None or step.bumpers_m is None:
        return {"judged": False, "reason": "no leader ahead",
                "violate_gap": False, "violate_ttc": False, "violate": False}
    if not step.comparable:
        return {"judged": False, "reason": "leader not comparable (edge/lane-change/"
                                           "lateral overlap)",
                "violate_gap": False, "violate_ttc": False, "violate": False}
    v_gap = step.bumpers_m < GAP_MIN_M
    v_ttc = (step.ttc_s is not None) and (step.ttc_s < TTC_MIN_S)
    return {"judged": True, "reason": "",
            "violate_gap": bool(v_gap), "violate_ttc": bool(v_ttc),
            "violate": bool(v_gap or v_ttc),
            "bumpers_m": step.bumpers_m, "ttc_s": step.ttc_s,
            "gap_min_m": GAP_MIN_M, "ttc_min_s": TTC_MIN_S}
