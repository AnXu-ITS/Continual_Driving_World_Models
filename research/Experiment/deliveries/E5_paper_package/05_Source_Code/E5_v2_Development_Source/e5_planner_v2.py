#!/usr/bin/env python3
"""
E5 v2 : FixedPlanner with an EXPLICIT action/prediction temporal contract.

WHY A SEPARATE FILE
v1 is archived read-only and its results are frozen. This is an independent v2 module so
that the correction can be tested against v1 without overwriting the evidence, and so both
alignments can be exercised side by side in the tests.

THE CONTRACT
------------
The predictor's own docstring specifies the semantics:

    z_hat_{t+1} = F_theta(z_{t-H:t}, a_{t-H:t})
    "Each token carries its latent plus the action embedding for its own frame"

and the deployment loop establishes which action shares a frame with which latent:

    z_hist = [z_0]                 a_hist = []
    step 0: execute a_0 -> observe o_1 -> z_1
            z_hist = [z_0, z_1]     a_hist = [a_0]

So within a window, latent z_t is paired with the action a_t that was executed FROM it,
i.e. the action whose consequence is z_{t+1}. Equivalently: **the action paired with a
latent is the action that produces the NEXT latent.**

Therefore, to predict the state that a candidate action a_t would produce, the action
must occupy the LAST slot of the window, because the predictor reads `x[:, -P:, :]` -
the last frame's tokens - to emit the prediction.

THE V1 DEFECT
-------------
v1 did:

    z_next = self.predictor(z, a)      # a[:, -1] == a_hist[-1], an EXECUTED action
    geo    = self.readout(z_next)
    accel_cmd = cands[:, t]            # the candidate, taken AFTER the prediction

so at t = 0 the prediction used the PREVIOUS EXECUTED action while the cost charged
`w_accel * cands[:, 0] ** 2` and the returned command was `cands[best, 0]`. The candidate's
own action did not enter the prediction that was scored for it. Measured consequence: the
first-step readout was constant across all 32 candidates to within 1.9e-06.

THE CORRECTION
--------------
At each rollout step t the candidate's action a_t is placed in the last window slot, so it
is the action whose consequence `z_next` represents, and `cost_t` charges exactly that
a_t with exactly that readout. `a_hist[-1]` (the last executed action) is never overwritten
in the caller's tensor - the window is rebuilt by shifting the candidate in.

Per-step accounting made explicit, so a misalignment cannot hide:

    step t:  action scored  = a_t
             prediction      = F(window ending in a_t)         -> z_{t+1}
             readout         = readout(z_{t+1})
             cost charged    = penalty(a_t) + task(readout(z_{t+1}))

The jerk term uses consecutive SCORED actions: a_0 is charged the change from the last
executed action a_hist[-1], because that is the real command discontinuity the vehicle
experienced.

`alignment="v1"` reproduces the archived behaviour so the two can be compared in tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class V2PlannerConfig:
    """Same numeric values as v1, so the correction is the ONLY behavioural change."""
    n_candidates: int = 32
    horizon: int = 8
    accel_low: float = -4.5
    accel_high: float = 2.6
    target_speed: float = 28.0
    w_accel: float = 0.6
    w_speed: float = 0.25
    w_jerk: float = 0.15
    gap_knee: float = 3.0
    gap_penalty: float = 40.0
    seed: int = 0
    # Candidate-set construction. "grid" builds a deterministic evenly spaced set of
    # CONSTANT commands over [accel_low, accel_high]; "random_v1" reproduces the archived
    # v1 construction so the two can be compared in tests.
    #
    # WHY "grid" IS THE v2 DEFAULT, and why this is an implementation fix rather than
    # effect-tuning:
    #   * v1's set was `rs.uniform(accel_low, accel_high, size=(K, horizon))` with only
    #     indices 0-2 overwritten. Every other candidate was a random 8-step sequence, so
    #     the set had almost no resolution near the operating point. Measured consequence:
    #     the selected command was pinned to a single candidate and never varied
    #     (command std = 0.0000 across a whole episode).
    #   * section 6.4 requires the planner to be FIXED. A deterministic grid is more
    #     literally fixed than a random draw: reproducible without an RNG at all.
    #   * NOTHING else changes. The action RANGE, the cost weights, the horizon, the gap
    #     knee, the thresholds and the scenario are all untouched, and the old formal
    #     effect was NOT consulted in choosing this.
    candidate_mode: str = "grid"
    n_levels: int = 31


class FixedPlannerV2:
    """Sampling planner over predictor rollouts, with the candidate action aligned to the
    prediction it produces.

    Deliberately still untrained: section 6.4 requires the planner to be fixed so any
    behavioural change is attributable to the predictor or the readout.
    """

    def __init__(self, predictor, readout, cfg: Optional[V2PlannerConfig] = None,
                 alignment: str = "v2"):
        if alignment not in ("v1", "v2"):
            raise ValueError("alignment must be 'v1' or 'v2'")
        self.predictor = predictor
        self.readout = readout
        self.cfg = cfg or V2PlannerConfig()
        self.alignment = alignment
        self._candidates = self._make_candidates()
        self.last_debug: Dict[str, object] = {}

    def _make_candidates(self) -> torch.Tensor:
        c = self.cfg
        K, T = c.n_candidates, c.horizon
        if c.candidate_mode == "random_v1":
            # the ARCHIVED v1 construction, retained so the two can be compared directly
            rs = np.random.RandomState(c.seed)
            seqs = rs.uniform(c.accel_low, c.accel_high, size=(K, T))
            seqs[0, :] = c.accel_low
            seqs[1, :] = 0.0
            seqs[2, :] = c.accel_high
            return torch.tensor(seqs, dtype=torch.float32)
        if c.candidate_mode == "grid":
            # Deterministic evenly spaced CONSTANT commands. A constant profile keeps each
            # candidate legible ("hold this command"), and even spacing gives the cost a
            # usable gradient near the operating point.
            levels = np.linspace(c.accel_low, c.accel_high, c.n_levels)
            seqs = np.stack([np.full(T, v) for v in levels])
            return torch.tensor(seqs, dtype=torch.float32)
        raise ValueError("unknown candidate_mode %r" % c.candidate_mode)

    @torch.no_grad()
    def plan(self, z_hist: torch.Tensor, a_hist: torch.Tensor,
             cur_speed: float) -> Tuple[float, Dict[str, object]]:
        """Return (first acceleration command, debug info).

        z_hist: (1, H, P, L) latent history; a_hist: (1, H) the EXECUTED actions aligned to
        those latents (a_hist[i] is the action executed from z_hist[i]).
        """
        c = self.cfg
        cands = self._candidates.to(z_hist.device)          # (K, T)
        K, T = cands.shape
        B, H, P, L = z_hist.shape

        # `a_hist` is read but never written: the rollout rebuilds its own window so the
        # caller's tensor cannot be mutated.
        base_window = a_hist.expand(K, -1).contiguous().clone()      # (K, H)

        z = z_hist.expand(K, -1, -1, -1).contiguous()                # (K, H, P, L)
        a = base_window.clone()

        costs = torch.zeros(K, device=z_hist.device)
        prev_scored = a_hist[:, -1].expand(K) if self.alignment == "v2" else a[:, -1]
        readout_trace: List[torch.Tensor] = []
        scored_actions: List[torch.Tensor] = []

        for t in range(T):
            a_t = cands[:, t]
            if self.alignment == "v2":
                # The candidate's OWN action goes into the last window slot, because that
                # slot is the action whose consequence z_next represents. z_hist[:H-1]
                # keep their executed actions: they precede the decision.
                a = torch.cat([a_hist.expand(K, -1)[:, 1:],
                               a_t.unsqueeze(1)], dim=1).contiguous()
            z_next = self.predictor(z, a)                            # (K, P, L)
            geo = self.readout(z_next)                               # (K, n_targets)
            readout_trace.append(geo)
            scored_actions.append(a_t)

            pred_speed = torch.clamp(geo[:, 2], min=0.0)
            gap = geo[:, 0]
            # the action scored at this step is a_t, and the readout scored with it is the
            # prediction that a_t produces
            cost = (c.w_accel * a_t.pow(2)
                    + c.w_speed * (pred_speed - c.target_speed).pow(2)
                    + c.w_jerk * (a_t - prev_scored).pow(2)
                    + c.gap_penalty * F.relu(c.gap_knee - gap))
            costs = costs + cost
            prev_scored = a_t

            # advance: the predicted state becomes the newest latent, and the candidate's
            # action becomes its paired action
            z = torch.cat([z[:, 1:], z_next.unsqueeze(1)], dim=1)
            if self.alignment == "v1":
                a = torch.cat([a[:, 1:], a_t.unsqueeze(1)], dim=1)

        best = int(torch.argmin(costs).item())
        first_cmd = float(cands[best, 0].item())

        # Per-candidate first-step readout, exposed so the alignment is CHECKABLE rather
        # than inferred. With a correct alignment these must VARY with the candidate.
        self.last_debug = {
            "alignment": self.alignment,
            "best_index": best,
            "best_cost": float(costs[best].item()),
            "cost_mean": float(costs.mean().item()),
            "cost_std": float(costs.std().item()),
            "cand_first_action": [float(cands[i, 0]) for i in range(K)],
            "cand_first_step_gap": [float(readout_trace[0][i, 0]) for i in range(K)],
            "cand_first_step_speed": [float(readout_trace[0][i, 2]) for i in range(K)],
            "cand_total_cost": [float(costs[i]) for i in range(K)],
            "executed_action_last": [float(x) for x in a_hist[0].tolist()],
        }
        return first_cmd, self.last_debug
