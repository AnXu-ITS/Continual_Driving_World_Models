"""Does ANY initial condition / ego policy separate C from A on the SUMO scenario?

The gate sweep showed the deceleration clamp erases C on the default episode. Before
concluding that the C mechanism cannot be validated, this sweeps the documented
initial-state support and the ego action space to find whether a separating region
exists at all.

If a separating region exists, the mechanism is sound and only the sampling policy /
initial-state range needs attention. If no region separates, the intervention itself is
inert at this geometry, which is a design-level finding.
"""
from __future__ import annotations

import itertools
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "gate_separability_scan.json"

# Documented initial-state support (handoff §6.1)
GAPS = [12.0, 14.0, 16.0, 18.0, 20.0, 22.0]
REL_SPEEDS = [0.0]
MAIN_SPEEDS = [12.0, 13.0, 14.0, 15.0, 16.0]
ACTIONS = [1.0, 1.5, 2.0]     # constant requested acceleration prefix


def run(regime: str, init, action: float, max_steps: int = 60) -> dict:
    env = se.SumoRampMergeEnv(regime=regime)
    try:
        obs = env.reset(regime, init)
        gaps = []
        vs = []
        done = False
        n = 0
        for _ in range(max_steps):
            obs, done, info = env.step(action)
            n += 1
            gaps.append(float(obs[se.I_XT]))
            vs.append(float(obs[se.I_VE]))
            if done:
                break
        return {"steps": n, "gap_series": gaps, "v_series": vs,
                "final_gap": gaps[-1] if gaps else None,
                "final_v": vs[-1] if vs else None,
                "reason": info.get("termination_reason") if isinstance(info, dict) else None}
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    print(f"HAVE_SUMO={se.HAVE_SUMO}")
    print("building an initial condition from the documented support ranges...")
    # discover the InitCondition constructor
    import inspect
    ic = se.InitCondition
    print("InitCondition fields:", [f for f in dir(ic) if not f.startswith('_')])
    print()

    # We do not know the exact ctor; try dataclass field names from the signature.
    try:
        sig = inspect.signature(ic)
        print("InitCondition signature:", sig)
        names = list(sig.parameters)
    except (TypeError, ValueError):
        names = []

    results = []
    found = 0
    total = 0
    for gap, rs, ms, act in itertools.product(GAPS, REL_SPEEDS, MAIN_SPEEDS, ACTIONS):
        kwargs = {}
        if names:
            for nm in names:
                low = nm.lower()
                if "gap" in low:
                    kwargs[nm] = gap
                elif "rel" in low:
                    kwargs[nm] = rs
                elif "speed" in low or "main" in low:
                    kwargs[nm] = ms
        if not kwargs:
            break
        try:
            init = ic(**kwargs)
        except Exception as exc:  # noqa: BLE001
            print(f"  cannot build InitCondition({kwargs}): {type(exc).__name__}: {exc}")
            break
        try:
            a = run("A", init, act)
            c = run("C", init, act)
        except Exception as exc:  # noqa: BLE001
            print(f"  run failed for {kwargs} act={act}: {type(exc).__name__}: {exc}")
            break
        total += 1
        n_diff = sum(1 for x, y in zip(a["gap_series"], c["gap_series"])
                     if abs(x - y) > 1e-9)
        max_gap_diff = (max(abs(x - y) for x, y in zip(a["gap_series"], c["gap_series"]))
                        if a["gap_series"] and c["gap_series"] else 0.0)
        if n_diff > 0:
            found += 1
        results.append({"init": kwargs, "action": act, "steps_A": a["steps"], "steps_C": c["steps"],
                        "n_diff_steps": n_diff, "max_gap_diff": max_gap_diff,
                        "final_gap_A": a["final_gap"], "final_gap_C": c["final_gap"],
                        "reason_A": a["reason"], "reason_C": c["reason"]})

    print(f"grid cells evaluated: {total}")
    print(f"cells where C differs from A anywhere: {found}")
    print()
    if results:
        results.sort(key=lambda r: -r["max_gap_diff"])
        print("top separating cells:")
        print(f"{'gap':>5} {'main_v':>7} {'act':>5} {'diffs':>6} {'max_gap_diff':>13} "
              f"{'stepsA':>7} {'stepsC':>7}")
        for r in results[:12]:
            g = r["init"].get("initial_gap", r["init"].get("gap"))
            m = r["init"].get("main_speed", r["init"].get("speed"))
            print(f"{g:>5.1f} {m:>7.1f} {r['action']:>5.1f} {r['n_diff_steps']:>6} "
                  f"{r['max_gap_diff']:>13.4f} {r['steps_A']:>7} {r['steps_C']:>7}")

    payload = {
        "script": "scripts/diag_gate_separability.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "backend": "sumo",
        "grid": {"gaps": GAPS, "relative_speeds": REL_SPEEDS,
                 "main_speeds": MAIN_SPEEDS, "actions": ACTIONS},
        "cells_evaluated": total,
        "cells_with_any_difference": found,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
