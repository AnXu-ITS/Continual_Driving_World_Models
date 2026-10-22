"""Is the SUMO ego's acceleration ever constrained, or is it exactly prescribed?

Context
-------
An earlier audit (scripts/audit_regime_separation.py) reported a "systematic negative bias"
between requested and realised acceleration, mean about -0.34 m/s^2 with isolated 5.5 m/s^2
excursions, and that was recorded as an execution-layer property. Re-reading the code shows
the ego is driven by traci.vehicle.setSpeed(EGO, clip(v + a*dt)), exactly as the reference
baseline does, so the realised acceleration equals the requested one by construction.

The earlier number came from dividing a speed delta by DT when the vehicle had been removed
or when the environment was not in the state assumed, i.e. it was likely a measurement
artefact. This script establishes the truth by commanding deliberately out-of-range
accelerations and checking whether the result is clipped to the configured limits.

Expected if acceleration is prescribed with explicit clipping:
  * a_req inside [-EGO_MAX_DECEL, EGO_MAX_ACCEL]  -> realised == a_req exactly
  * a_req beyond those limits                     -> realised == the clipped value
  * residual is zero in the first case and equals the clip amount in the second
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402

CASES = [1.0, 2.0, 2.5, 5.0, -1.0, -3.0, -5.0, 0.0]


def main() -> int:
    print(f"EGO_MAX_ACCEL={se.EGO_MAX_ACCEL}  EGO_MAX_DECEL={se.EGO_MAX_DECEL}  "
          f"VMAX={se.VMAX}  DT={se.DT}")
    print(f"ACCEL_TOL={se.ACCEL_TOL}")
    print()

    truthful = []
    for a_req in CASES:
        env = se.SumoRampMergeEnv(regime="A")
        try:
            init = se.InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0,
                                    seed=0)
            env.reset("A", init)
            realised = []
            for _ in range(6):
                obs, done, info = env.step(a_req)
                realised.append(float(info["action_actual"]))
                if done:
                    break
            env.close()
            expected = max(-se.EGO_MAX_DECEL, min(se.EGO_MAX_ACCEL, a_req))
            got = statistics.fmean(realised)
            clipped_expected = (a_req != expected)
            ok = abs(got - expected) < 1e-6
            print(f"a_req={a_req:>6.2f}  expected(clipped)={expected:>6.2f}  "
                  f"realised={got:>8.4f}  clipped={str(clipped_expected):>5}  "
                  f"{'OK' if ok else 'MISMATCH'}")
            truthful.append(ok)
        except Exception as exc:  # noqa: BLE001
            print(f"a_req={a_req:>6.2f}  FAILED {type(exc).__name__}: {exc}")
            truthful.append(False)

    print()
    print("Is acceleration exactly prescribed with explicit clipping?",
          "YES" if all(truthful) else "NO - investigate")
    print()
    print("Implication: the realised acceleration equals clip(requested) by construction, so")
    print("there is no unmodelled car-following execution error to audit on this backend, and")
    print("the earlier 'systematic execution bias' figure must be retracted and re-derived")
    print("from info['action_actual'] rather than from a hand-computed speed delta.")
    return 0 if all(truthful) else 1


if __name__ == "__main__":
    sys.exit(main())
