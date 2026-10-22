"""Do regimes A and C separate under the ACTUAL development collector policy?

Earlier evidence was confusing because two different ego policies were in play:
  * scripts/audit_regime_separation.py used a constant action of 1.0  -> A and C identical
  * scripts/diag_gate_separability.py swept hard accelerations      -> all 90 cells separate

This resolves it: run full episodes driven by the real `src.stream.collection_policy`
across the documented initial-state support and a seed panel, and report how often the
yield window is actually exercised and whether C is distinguishable from A.

The answer decides whether the C gate constant needs re-choosing (a tuning question) or
whether the collector simply never visits the relevant region (a sampling question).
"""
from __future__ import annotations

import itertools
import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402
from src.stream import collection_policy  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "gate_separability_under_policy.json"

GAPS = [12.0, 16.0, 18.0, 20.0, 22.0]
MAIN_SPEEDS = [12.0, 14.0, 16.0]
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
TOL = 1e-9


def run(regime: str, init, seed: int, max_steps: int = 150) -> dict:
    env = se.SumoRampMergeEnv(regime=regime)
    rng = np.random.default_rng(seed)
    gaps, actions = [], []
    try:
        obs = env.reset(regime, init)
        done = False
        n = 0
        info = {}
        for _ in range(max_steps):
            a = float(collection_policy(obs, rng))
            actions.append(a)
            obs, done, info = env.step(a)
            n += 1
            gaps.append(float(obs[se.I_XT]))
            if done:
                break
        return {
            "steps": n,
            "gap_series": gaps,
            "actions": actions,
            "final_gap": gaps[-1] if gaps else None,
            "reason": info.get("termination_reason") if isinstance(info, dict) else None,
            "action_counts": {str(v): actions.count(v) for v in sorted(set(actions))},
        }
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    print(f"HAVE_SUMO={se.HAVE_SUMO}")
    ic = se.InitCondition
    results = []
    n_cells = 0
    n_sep = 0
    n_identical = 0

    for gap, ms in itertools.product(GAPS, MAIN_SPEEDS):
        for seed in SEEDS:
            init = ic(initial_gap=gap, relative_speed=0.0, main_speed=ms, seed=seed)
            try:
                a = run("A", init, seed)
                c = run("C", init, seed)
            except Exception as exc:  # noqa: BLE001
                print(f"  run failed gap={gap} ms={ms} seed={seed}: {type(exc).__name__}: {exc}")
                continue
            n_cells += 1
            la, lc = a["gap_series"], c["gap_series"]
            m = min(len(la), len(lc))
            n_diff = sum(1 for i in range(m) if abs(la[i] - lc[i]) > TOL)
            max_diff = max((abs(la[i] - lc[i]) for i in range(m)), default=0.0)
            sep = n_diff > 0
            if sep:
                n_sep += 1
            else:
                n_identical += 1
            results.append({
                "gap": gap, "main_speed": ms, "seed": seed,
                "steps_A": a["steps"], "steps_C": c["steps"],
                "n_diff_steps": n_diff, "max_gap_diff": max_diff,
                "separated": sep,
                "final_gap_A": a["final_gap"], "final_gap_C": c["final_gap"],
                "reason_A": a["reason"], "reason_C": c["reason"],
                "action_values_A": sorted(a["action_counts"]),
            })

    print()
    print(f"cells evaluated                     : {n_cells}")
    print(f"cells where C differs from A        : {n_sep}")
    print(f"cells where C is identical to A     : {n_identical}")
    if n_cells:
        rate = 100.0 * n_sep / n_cells
        print(f"separation rate                     : {rate:.1f}%")

    diffs = [r["max_gap_diff"] for r in results if r["separated"]]
    if diffs:
        print()
        print("among separated cells:")
        print(f"  max gap difference: mean={statistics.fmean(diffs):.3f} m  "
              f"median={statistics.median(diffs):.3f} m  max={max(diffs):.3f} m")
        print(f"  discriminating steps: mean="
              f"{statistics.fmean([r['n_diff_steps'] for r in results if r['separated']]):.1f}")

    # which action values did the real policy actually use?
    all_actions = set()
    for r in results:
        all_actions.update(r["action_values_A"])
    print()
    print(f"action values used by the real collector policy: {sorted(all_actions)}")

    print()
    print("summary by initial gap:")
    print(f"{'gap':>5} {'cells':>6} {'separated':>10} {'mean maxdiff':>13}")
    for gap in GAPS:
        sub = [r for r in results if r["gap"] == gap]
        if not sub:
            continue
        s = sum(1 for r in sub if r["separated"])
        md = statistics.fmean([r["max_gap_diff"] for r in sub])
        print(f"{gap:>5.1f} {len(sub):>6} {s:>10} {md:>13.4f}")

    verdict = ("C IS SEPARABLE under the real collector policy"
               if n_sep > 0 else
               "C is NOT separable under the real collector policy")
    print()
    print("VERDICT:", verdict)

    payload = {
        "script": "scripts/diag_separability_under_policy.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "backend": "sumo",
        "collector_policy": "src.stream.collection_policy (mirrors reference toy_env)",
        "grid": {"gaps": GAPS, "main_speeds": MAIN_SPEEDS, "seeds": SEEDS},
        "cells_evaluated": n_cells,
        "cells_separated": n_sep,
        "cells_identical": n_identical,
        "action_values_used": sorted(all_actions),
        "verdict": verdict,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
