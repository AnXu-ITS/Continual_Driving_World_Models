# =============================================================================
# E5 : ego policies — the competent baseline and the exogenous control
#
# WHY THIS MODULE EXISTS
# ----------------------
# Harness defect 3 (see H:\E5\env-profile\HARNESS-DEFECTS.md): the base world
# model was trained on data collected with an EXOGENOUS RANDOM policy
# (`a = rs.uniform(-2.0, 1.5)`), identical for all three methods. Two consequences,
# both fatal to the intended experiment:
#
#   1. The predictor only ever saw the dynamics induced by random control, so the
#      section 6.4 planner built on it performed WORSE than random
#      (measured: mean_min_gap 0.13 m vs 1.12 m).
#   2. Because the policy did not depend on the world model, F/E/P produced
#      bit-identical trajectories, so no task metric could separate them.
#
# The fix is a COMPETENT policy that (a) keeps the safety contract satisfiable and
# (b) is model-independent, so it can serve as the collection policy for the base
# world model without leaking any adaptation into the data.
#
# DESIGN CONSTRAINT: the collection policy must be a FIXED function of observable
# state only. It must not consult the world model, the method, the bundle, or the
# block — otherwise the base training set would depend on what is being measured.
# The class below therefore takes only the current geometry row.
# =============================================================================

"""Ego policies for the E5 driving domain."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from e5_safety_contract import GAP_MIN_M, TTC_MIN_S

# comfort / control limits, matching the environment's executable range
ACCEL_LOW, ACCEL_HIGH = -4.5, 2.6
DT = 0.5


class IDMPolicy:
    """Intelligent-Driver-Model longitudinal controller.

    IDM is chosen because it is the standard competent car-following model and,
    importantly here, it is a FIXED rule: it does not learn, does not consult the
    world model, and produces the same action for the same observable state. That
    makes it a legitimate data-collection policy and a legitimate baseline.

        a = a_max * [ 1 - (v/v0)^delta - (s*/s)^2 ]
        s* = s0 + max(0, v*T + v*dv / (2*sqrt(a_max*b)))

    with v the ego speed, v0 the desired speed, s the bumper-to-bumper gap, dv the
    closing speed (v - v_lead), s0 the standstill gap, T the desired time headway,
    a_max the comfortable acceleration and b the comfortable deceleration.

    The parameters are set so that the contract (GAP_MIN_M, TTC_MIN_S) is
    satisfiable: the desired headway T is chosen to keep the steady-state gap well
    above GAP_MIN_M at the speeds this scenario reaches.
    """

    def __init__(self, v0: float = 27.0, t_headway: float = 1.6,
                 s0: float = 6.0, a_max: float = 1.8, b: float = 2.4,
                 delta: float = 4.0, no_leader_accel: float = 1.2):
        self.v0 = v0                # desired speed (m/s); scenario limits ~30
        self.T = t_headway          # desired time headway (s)
        self.s0 = s0                # standstill gap (m)
        self.a_max = a_max
        self.b = b
        self.delta = delta
        # when no leader is in range, accelerate gently toward v0 rather than
        # pinning to the limit, which keeps the ego's speed distribution realistic
        self.no_leader_accel = no_leader_accel

    def act(self, gap: Optional[float], rel_speed: Optional[float],
            ego_speed: float) -> float:
        """Return an acceleration command in m/s^2.

        gap       : bumper-to-bumper distance to the leader, or None if none in range
        rel_speed : leader_speed - ego_speed (the environment's sign convention)
        ego_speed : current ego speed
        """
        if gap is None or rel_speed is None or gap > 1e5:
            # free flow: accelerate toward the desired speed, tapering off
            a = self.no_leader_accel * (1.0 - (ego_speed / self.v0) ** self.delta)
            return float(np.clip(a, ACCEL_LOW, ACCEL_HIGH))

        v = max(0.0, ego_speed)
        dv = -float(rel_speed)          # closing rate = ego - leader
        s = max(0.1, float(gap))
        s_star = self.s0 + max(0.0, v * self.T + v * dv / (2.0 * math.sqrt(self.a_max * self.b)))
        a = self.a_max * (1.0 - (v / self.v0) ** self.delta - (s_star / s) ** 2)
        return float(np.clip(a, ACCEL_LOW, ACCEL_HIGH))


class GapKeepingPolicy:
    """Simpler fallback: a proportional controller on gap error and TTC.

    Kept as an independently-coded alternative so the competent-policy result does
    not rest on one controller's quirks. If IDM and this agree on the qualitative
    outcome, the conclusion is more robust than it would be from either alone.
    """

    def __init__(self, target_gap: float = 25.0, k_gap: float = 0.18,
                 k_rel: float = 0.55, v_target: float = 27.0,
                 k_speed: float = 0.25):
        self.target_gap = target_gap
        self.k_gap = k_gap
        self.k_rel = k_rel
        self.v_target = v_target
        self.k_speed = k_speed

    def act(self, gap: Optional[float], rel_speed: Optional[float],
            ego_speed: float) -> float:
        a_speed = self.k_speed * (self.v_target - ego_speed)
        if gap is None or rel_speed is None or gap > 1e5:
            return float(np.clip(a_speed, ACCEL_LOW, ACCEL_HIGH))
        # positive gap error = too close -> brake; positive rel_speed = leader
        # pulling away -> accelerate
        a = (self.k_gap * (float(gap) - self.target_gap)
             + self.k_rel * float(rel_speed)
             + a_speed)
        return float(np.clip(a, ACCEL_LOW, ACCEL_HIGH))


class RandomPolicy:
    """The exogenous random policy, retained as the CONTROL condition.

    It is kept deliberately: it is what proves that the planner wiring is what
    changed behaviour, and it is the policy the first base model was trained on.
    Removing it would erase the evidence for defect 3.
    """

    def __init__(self, low: float = -2.0, high: float = 1.5, seed: int = 0):
        self.low, self.high = low, high
        self.rs = np.random.RandomState(seed)

    def act(self, gap, rel_speed, ego_speed) -> float:
        return float(self.rs.uniform(self.low, self.high))


def get_policy(name: str, seed: int = 0):
    """Factory. `name` is recorded in the freeze manifest."""
    if name == "idm":
        return IDMPolicy()
    if name == "gap_keeping":
        return GapKeepingPolicy()
    if name == "random_exogenous":
        return RandomPolicy(seed=seed)
    raise ValueError("unknown policy %r" % name)


def policy_params(policy) -> Dict[str, Any]:
    """Introspectable parameter record, for the freeze manifest."""
    d = {"class": type(policy).__name__}
    for k, v in vars(policy).items():
        if k == "rs":
            continue
        if isinstance(v, (int, float, str, bool)):
            d[k] = v
    return d
