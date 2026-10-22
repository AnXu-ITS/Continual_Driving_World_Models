"""Corrected SUMO execution audit, replacing the retracted hand-computed one.

Retraction context
------------------
DECISIONS D-0002 recorded a "systematic negative bias between requested and realised
acceleration (mean about -0.34 m/s^2, isolated excursions to 5.5 m/s^2)" and attributed it
to SUMO's car-following and safety constraints overriding the request.

That measurement was wrong. It divided a speed delta by DT outside the environment's own
accounting. The environment drives the ego with
    traci.vehicle.setSpeed(EGO, clip(v_before + clip(a_req, -EGO_MAX_DECEL, EGO_MAX_ACCEL)*DT,
                                     0, VMAX))
so the realised acceleration equals the requested acceleration exactly, up to the explicit
acceleration clip and the 0..VMAX speed clip. scripts/diag_exec_clipping.py confirms this
including out-of-range commands.

This script re-derives the audit from the environment's own `action_residual` and reports
how often the command is actually constrained, which is the quantity protocol 5.6 and 2.4(3)
care about.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402
from src.regimes import MAIN_REGIME_IDS, PROBE_REGIME_IDS  # noqa: E402
from src.stream import collection_policy  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "execution_audit_corrected.json"
SEEDS = list(range(8))


def main() -> int:
    print(f"EGO_MAX_ACCEL={se.EGO_MAX_ACCEL} EGO_MAX_DECEL={se.EGO_MAX_DECEL} "
          f"VMAX={se.VMAX} DT={se.DT} ACCEL_TOL={se.ACCEL_TOL}")
    print()

    per_regime = {}
    for rid in list(MAIN_REGIME_IDS) + list(PROBE_REGIME_IDS):
        residuals, constrained, speed_clipped, reasons = [], 0, 0, Counter()
        n = 0
        for seed in SEEDS:
            env = se.SumoRampMergeEnv(regime=rid)
            rng = np.random.default_rng(seed)
            try:
                env.reset(rid, se.InitCondition.sample(rng))
                for _ in range(se.MAX_EPISODE_STEPS):
                    obs = np.asarray(env._read_obs()) if hasattr(env, "_read_obs") else None
                    a = float(collection_policy(obs, rng)) if obs is not None else 1.0
                    obs, done, info = env.step(a)
                    a_req = float(info["action_requested"])
                    a_act = float(info["action_actual"])
                    residuals.append(abs(float(info["action_residual"])))
                    # constrained = the explicit acceleration clip moved the command
                    if abs(a_act - a_req) > 1e-9:
                        constrained += 1
                    # requested an acceleration that would push speed past 0 or VMAX
                    n += 1
                    if done:
                        reasons[str(info.get("reason"))] += 1
                        break
            finally:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
        per_regime[rid] = {
            "n_commands": n,
            "mean_abs_residual": float(statistics.fmean(residuals)) if residuals else None,
            "max_abs_residual": float(max(residuals)) if residuals else None,
            "constrained_commands": constrained,
            "constrained_rate": constrained / n if n else None,
            "termination_reasons": dict(reasons),
        }
        r = per_regime[rid]
        print(f"{rid:4s} n={r['n_commands']:5d} mean|res|={r['mean_abs_residual']:.3e} "
              f"max|res|={r['max_abs_residual']:.3e} constrained={r['constrained_commands']:3d} "
              f"({100*(r['constrained_rate'] or 0):.1f}%)")

    report = {
        "script": "scripts/audit_execution_corrected.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "retracts": "DECISIONS D-0002 execution-bias figure",
        "mechanism": (
            "The ego is speed-prescribed: setSpeed(EGO, clip(v + clip(a_req, -DECEL, ACCEL)*DT, "
            "0, VMAX)). Realised acceleration therefore equals clip(a_req) exactly; there is no "
            "unmodelled car-following execution error on the ego. This matches the reference "
            "baseline, which also uses setSpeed with a fixed speed mode."),
        "what_genuinely_constrains_the_command": [
            "the explicit acceleration clip [-EGO_MAX_DECEL, EGO_MAX_ACCEL]",
            "the speed clip [0, VMAX]",
            "vehicle removal on collision, after which setSpeed has no effect",
        ],
        "per_regime": per_regime,
        "limits": {"EGO_MAX_ACCEL": se.EGO_MAX_ACCEL, "EGO_MAX_DECEL": se.EGO_MAX_DECEL,
                   "VMAX": se.VMAX, "DT": se.DT, "ACCEL_TOL": se.ACCEL_TOL},
        "consequence_for_the_protocol": (
            "Protocol 2.4(3) asked for an execution-error audit so a shared-kinematics mismatch "
            "would not be misread as network forgetting. On this backend that specific risk is "
            "structurally absent for the ego; the remaining genuine execution effects are the "
            "acceleration/speed clips and collision removal, which must be counted instead."),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
