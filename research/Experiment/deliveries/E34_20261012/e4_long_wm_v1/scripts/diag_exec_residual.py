"""Print the SUMO step-level execution residual to see whether it is genuinely zero.

`develop.py` reports mean |a_actual - a_req| ~ 1.8e-15 with zero constrained commands, i.e.
machine zero. That is suspicious: it would mean SUMO realises every requested acceleration
exactly. This prints the per-step quantities (speed before/after, requested acceleration,
safe-clamped target, realised acceleration, residual) so the claim can be checked rather
than trusted.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402

REGIMES = ["A", "B", "C", "D"]
STEPS = 12


def main() -> int:
    print(f"HAVE_SUMO={se.HAVE_SUMO}  DT={se.DT}")
    for rid in REGIMES:
        env = se.SumoRampMergeEnv(regime=rid)
        try:
            init = se.InitCondition(initial_gap=18.0, relative_speed=-2.0, main_speed=14.0,
                                    seed=0)
            env.reset(rid, init)
            print()
            print(f"--- regime {rid} ---")
            print(f"{'step':>4} {'a_req':>8} {'a_safe':>8} {'v_before':>9} {'v_after':>9} "
                  f"{'a_actual':>9} {'residual':>10} {'done':>5}")
            for t in range(STEPS):
                a = 1.0
                obs, done, info = env.step(a)
                print(f"{t:>4} {info.get('action_requested', float('nan')):>8.4f} "
                      f"{info.get('action_safe', float('nan')):>8.4f} "
                      f"{info.get('v_before', float('nan')):>9.4f} "
                      f"{info.get('v_after', float('nan')):>9.4f} "
                      f"{info.get('action_actual', float('nan')):>9.4f} "
                      f"{info.get('action_residual', float('nan')):>10.3e} "
                      f"{str(done):>5}")
                if done:
                    print(f"  episode ended at step {t}, reason="
                          f"{info.get('termination_reason')}")
                    break
            audit = env.audit
            resid = getattr(audit, "accel_residuals", [])
            if resid:
                import statistics
                print(f"  audit: n={len(resid)} mean|r|={statistics.fmean(abs(r) for r in resid):.3e} "
                      f"max|r|={max(abs(r) for r in resid):.3e} "
                      f"constrained={getattr(audit, 'commands_constrained', '?')} "
                      f"as_planned={getattr(audit, 'executed_as_planned', '?')}")
            print(f"  info keys: {sorted(info)}")
        finally:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
