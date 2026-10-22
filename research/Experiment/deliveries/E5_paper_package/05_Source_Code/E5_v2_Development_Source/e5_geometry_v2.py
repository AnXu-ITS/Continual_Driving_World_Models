#!/usr/bin/env python3
"""
E5 v2 : canonical geometry schema, and the readout's target vector.

WHY A SCHEMA IS NEEDED AT ALL
v1's geometry vector grew from 4 to 6 columns during defect repair, and that growth caused
real damage:

  * the readout had to be widened mid-investigation;
  * a diagnostic compared a column against the wrong reference and produced a sign
    contradiction I had to retract;
  * the vector carried no leader identity, which is what allowed a gap to be differenced
    across two different vehicles and invent a 114.6 m/s closing speed.

The root problem is that no single place DEFINED what each column means, what units it
carries, and what its missing value is. This module is that place. Everything downstream -
readout targets, contract inputs, diagnostics - refers to the schema instead of to column
indices.

DESIGN RULES, decided explicitly:

  R1  MISSING IS None, never a sentinel. v1 used 60.0 for "no leader", which is
      indistinguishable from a genuine 60 m gap and which any differencing treats as real.

  R2  CLEARANCE, NOT CENTRE DISTANCE. The contract is written in bumper-to-bumper terms,
      so the schema exposes bumper clearance as the primary quantity and keeps the
      centre-to-centre distance only as a derived diagnostic.

  R3  IDENTITY TRAVELS WITH THE MEASUREMENT. A gap without its leader id cannot be
      differenced safely, so the id is part of the step record, not an afterthought.

  R4  NO RAW ID IN THE REGRESSION TARGET. A vehicle id is a label, not a quantity; a
      regressor cannot generalise over it. The readout predicts NUMBERS. Identity is used
      to decide WHICH steps may be differenced, never as an output.

  R5  TTC IS PAIRED WITHIN ONE IDENTITY, using the true clearance and the true closing
      rate, and is None when not closing.

  R6  THRESHOLDS ARE IMPORTED, NEVER REDEFINED. The module re-exports the frozen contract
      thresholds so no code path can silently carry a different number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

# frozen thresholds: imported, never redefined (rule R6)
from e5_safety_contract import GAP_MIN_M, TTC_MIN_S

# ---------------------------------------------------------------------------
# The readout's target vector. Order is part of the interface: the readout emits
# these in this order, and the planner reads them by NAME through `target_index`.
# ---------------------------------------------------------------------------
TARGET_NAMES: Tuple[str, ...] = ("bumper_gap_m", "leader_rel_speed_ms",
                                 "ego_speed_ms", "ego_accel_ms2")

# units, recorded so a downstream user cannot mistake a speed for a gap
TARGET_UNITS: Dict[str, str] = {
    "bumper_gap_m": "m",
    "leader_rel_speed_ms": "m/s",
    "ego_speed_ms": "m/s",
    "ego_accel_ms2": "m/s^2",
}


def target_index(name: str) -> int:
    """Column index for a named target, so downstream code never hardcodes an offset."""
    return TARGET_NAMES.index(name)


@dataclass
class GeometryStepV2:
    """One decision step's geometry, with identity and explicit absence."""
    # --- the readout's targets, in TARGET_NAMES order ---------------------
    bumper_gap_m: Optional[float]           # None == no leader (rule R1, R2)
    leader_rel_speed_ms: Optional[float]    # leader_speed - ego_speed
    ego_speed_ms: float
    ego_accel_ms2: float
    # --- identity and comparability (rules R3) ---------------------------
    leader_id: Optional[str]
    ego_edge: str
    leader_edge: Optional[str]
    same_edge: Optional[bool]
    leader_lane_index: Optional[int]
    ego_lane_index: int
    lateral_offset_m: Optional[float]
    lateral_overlap: Optional[bool]
    leader_changing_lane: bool
    comparable: bool
    # --- derived -----------------------------------------------------------
    centre_gap_m: Optional[float]           # kept as a DIAGNOSTIC (rule R2)
    leader_speed_ms: Optional[float]
    ttc_s: Optional[float]                  # rule R5
    closing_speed_ms: Optional[float]       # None across an identity change
    note: str = ""

    def targets(self) -> np.ndarray:
        """The readout target vector. Absent values are encoded as 0.0 for TRAINING
        ONLY, together with `target_mask`; see `targets_with_mask`."""
        return np.array([
            0.0 if self.bumper_gap_m is None else self.bumper_gap_m,
            0.0 if self.leader_rel_speed_ms is None else self.leader_rel_speed_ms,
            self.ego_speed_ms,
            self.ego_accel_ms2,
        ], dtype=np.float32)

    def targets_with_mask(self) -> Tuple[np.ndarray, np.ndarray]:
        """Targets plus a 1/0 mask saying which entries are REAL.

        Absence cannot be represented by a sentinel, and it cannot be represented by 0.0
        either - a genuine 0 m gap is a collision. So the mask is returned alongside and
        the loss must honour it (rule R1). A masked-out entry contributes no gradient.
        """
        vals = self.targets()
        mask = np.array([
            0.0 if self.bumper_gap_m is None else 1.0,
            0.0 if self.leader_rel_speed_ms is None else 1.0,
            1.0,                                     # ego speed always observed
            1.0,                                     # ego accel always observed
        ], dtype=np.float32)
        return vals, mask


def lane_change_bits(t, vid: str) -> int:
    """Raw lane-change bitfield, REPORTED but never used as a comparability gate.

    Measured in this environment: non-zero for 162 of 177 sampled vehicles ahead, because
    the interaction shift keeps the neighbours lane-changing. A signal that is almost
    always true carries no information, and gating on it once made 720 of 720 steps
    incomparable.
    """
    try:
        return int(t.vehicle.getLaneChangeState(vid, 0)[0])
    except Exception:
        return 0


def read_step(env, info, lateral_ok_m: float = 2.0) -> GeometryStepV2:
    """Read one identity-aware, bumper-correct geometry step.

    The leader is taken from SUMO's OWN `getLeader`, i.e. the vehicle the car-following
    model treats as the constraint, rather than reconstructed from lane indices. Lane
    indices are per-edge and the neighbours lane-change constantly, so index-based
    reconstruction both over-rejects and can mis-identify.
    """
    t = env._traci
    ego = info["ego_after"]
    ey = float(ego["y"])
    ego_len = float(t.vehicle.getLength("ego"))
    ego_edge = t.vehicle.getRoadID("ego")
    ego_lane = int(ego["lane"])

    lead = t.vehicle.getLeader("ego")
    if lead is None or lead[0] is None:
        return GeometryStepV2(
            bumper_gap_m=None, leader_rel_speed_ms=None,
            ego_speed_ms=float(ego["speed"]), ego_accel_ms2=float(ego["accel"]),
            leader_id=None, ego_edge=ego_edge, leader_edge=None, same_edge=None,
            leader_lane_index=None, ego_lane_index=ego_lane,
            lateral_offset_m=None, lateral_overlap=None,
            leader_changing_lane=False, comparable=True,
            centre_gap_m=None, leader_speed_ms=None, ttc_s=None,
            closing_speed_ms=None,
            note="SUMO reports no leader: absence, not a sentinel (rule R1)")

    lid = lead[0]
    lx, ly = t.vehicle.getPosition(lid)
    ex = float(ego["x"])
    l_len = float(t.vehicle.getLength(lid))
    l_speed = float(t.vehicle.getSpeed(lid))
    l_edge = t.vehicle.getRoadID(lid)
    l_lane = int(t.vehicle.getLaneIndex(lid))
    lat = abs(float(ly) - ey)
    overlap = bool(lat <= lateral_ok_m)
    # clearance computed from positions and lengths rather than from TraCI's gap, whose
    # convention is not documented as bumper-to-bumper; using it produced a constant
    # 12.50 m discrepancy.
    centre = float(lx - ex)
    bumpers = centre - 0.5 * (ego_len + l_len)
    rel = l_speed - float(ego["speed"])
    closing = -rel
    ttc = None
    if closing > 1e-6:
        ttc = max(0.0, bumpers) / closing
    bits = lane_change_bits(t, lid)
    notes = []
    if l_edge != ego_edge:
        notes.append(f"leader on a different edge ({l_edge} vs {ego_edge})")
    if not overlap:
        notes.append(f"lateral offset {lat:.2f} m > {lateral_ok_m} m")
    if bits:
        notes.append(f"lane-change bitfield {bits} (common here; reported, not gated)")
    return GeometryStepV2(
        bumper_gap_m=bumpers, leader_rel_speed_ms=rel,
        ego_speed_ms=float(ego["speed"]), ego_accel_ms2=float(ego["accel"]),
        leader_id=lid, ego_edge=ego_edge, leader_edge=l_edge,
        same_edge=bool(l_edge == ego_edge), leader_lane_index=l_lane,
        ego_lane_index=ego_lane, lateral_offset_m=lat, lateral_overlap=overlap,
        leader_changing_lane=bool(bits != 0),
        comparable=bool(l_edge == ego_edge) and overlap,
        centre_gap_m=centre, leader_speed_ms=l_speed, ttc_s=ttc,
        closing_speed_ms=None, note="; ".join(notes))


def closing_speed(prev: Optional[GeometryStepV2],
                  cur: Optional[GeometryStepV2], dt: float) -> Optional[float]:
    """Closing speed, or None when the two steps are not eligible.

    A closing speed may only be formed from two clearances that belong to the SAME leader
    and are both comparable. Differencing across an identity change is what manufactured a
    114.6 m/s figure from a 30 m/s scenario.
    """
    if prev is None or cur is None:
        return None
    if prev.leader_id is None or cur.leader_id is None:
        return None
    if prev.leader_id != cur.leader_id:
        return None
    if not (prev.comparable and cur.comparable):
        return None
    if prev.bumper_gap_m is None or cur.bumper_gap_m is None:
        return None
    return (prev.bumper_gap_m - cur.bumper_gap_m) / dt


def contract_verdict(step: GeometryStepV2) -> Dict[str, Any]:
    """Judge one step against the FROZEN contract, in true bumper clearance.

    Unjudged is distinct from compliant. v1 silently treated "no leader" and "not
    comparable" as compliant, which produced both false positives and false negatives.
    """
    if step.leader_id is None or step.bumper_gap_m is None:
        return {"judged": False, "reason": "no leader ahead", "violate": False}
    if not step.comparable:
        return {"judged": False, "reason": "leader not comparable", "violate": False}
    v_gap = step.bumper_gap_m < GAP_MIN_M
    v_ttc = (step.ttc_s is not None) and (step.ttc_s < TTC_MIN_S)
    return {"judged": True, "reason": "", "violate": bool(v_gap or v_ttc),
            "violate_gap": bool(v_gap), "violate_ttc": bool(v_ttc),
            "bumper_gap_m": step.bumper_gap_m, "ttc_s": step.ttc_s,
            "gap_min_m": GAP_MIN_M, "ttc_min_s": TTC_MIN_S}
