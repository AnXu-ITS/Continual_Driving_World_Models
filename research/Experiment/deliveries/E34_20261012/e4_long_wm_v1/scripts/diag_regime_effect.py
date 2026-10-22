"""Diagnose why regimes A and C produce identical closed-loop trajectories on SUMO.

Hypothesis under test: the C trigger gate never changes the commanded acceleration
because the ego/trail geometry keeps the relevant gap outside the gate window, so the
"later yielding" parameter has no effect under the current collector policy.

This instrumented trace prints, per step, the quantities that actually drive the trailing
vehicle's response so the question is answered with numbers instead of inference.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import regimes as rg  # noqa: E402
from src import sumo_env as se  # noqa: E402


def trace(regime: str, steps: int = 70) -> list[dict]:
    env = se.SumoRampMergeEnv(regime=regime)
    rows = []
    try:
        obs = env.reset(regime)
        for t in range(steps):
            obs, done, info = env.step(1.0)
            g = float(obs[se.I_XT])       # gap_trail = x_ego - x_trail
            intent = float(obs[se.I_INTENT])
            rows.append({
                "step": t + 1,
                "gap_trail": g,
                "gap_lead": float(obs[se.I_XL]),
                "v_ego": float(obs[se.I_VE]),
                "v_trail": float(obs[se.I_VT]),
                "intent": intent,
                "x_ego": float(obs[se.I_XE]),
                "done": bool(done),
            })
            if done:
                break
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    return rows


def response_for(regime: str, row: dict) -> dict:
    """Evaluate the regime response function on one observed state."""
    p = rg.REGIMES[regime]
    fn = getattr(rg, "main_lane_accel", None)
    out = {}
    if fn is not None:
        try:
            out["accel"] = fn(regime, row["gap_trail"], row["intent"],
                              row["gap_lead"], row["v_trail"])
        except TypeError:
            try:
                out["accel"] = fn(row["gap_trail"], row["intent"],
                                  row["gap_lead"], row["v_trail"], regime)
            except Exception as exc:  # noqa: BLE001
                out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def main() -> int:
    print("regime params (from the registry):")
    for rid in ("A", "C"):
        p = rg.REGIMES[rid]
        print(f"  {rid}: {p}")
    print()

    a = trace("A")
    c = trace("C")
    print(f"A steps={len(a)}  C steps={len(c)}")
    print()
    hdr = (f"{'step':>4} {'gap':>8} {'intent':>7} {'v_ego':>7} {'v_trail':>8} "
           f"{'A_accel':>9} {'C_accel':>9} {'diff':>8}")
    print(hdr)
    print("-" * len(hdr))
    n_same = 0
    for ra, rc in zip(a, c):
        ga = response_for("A", ra)
        gc = response_for("C", ra)  # same observed state, both regimes
        aa = ga.get("accel")
        ca = gc.get("accel")
        d = None if (aa is None or ca is None) else (aa - ca)
        if d is not None and abs(d) < 1e-12:
            n_same += 1
        print(f"{ra['step']:>4} {ra['gap_trail']:>8.2f} {ra['intent']:>7.2f} "
              f"{ra['v_ego']:>7.2f} {ra['v_trail']:>8.2f} "
              f"{('' if aa is None else f'{aa:9.4f}')} "
              f"{('' if ca is None else f'{ca:9.4f}')} "
              f"{('' if d is None else f'{d:+8.4f}')}")

    print()
    print(f"steps where A and C commands are identical: {n_same}/{len(c)}")
    print()
    print("gate diagnostics (C gate expects gap > -6.5 to yield):")
    gaps = [r["gap_trail"] for r in c]
    print(f"  gap range over episode : [{min(gaps):.2f}, {max(gaps):.2f}]")
    print(f"  steps with gap > -6.5  : {sum(1 for g in gaps if g > -6.5)}")
    intents = [r["intent"] for r in c]
    print(f"  intent range           : [{min(intents):.2f}, {max(intents):.2f}]")
    print(f"  steps with intent>0.5  : {sum(1 for i in intents if i > 0.5)}")
    both = sum(1 for r in c if r["gap_trail"] > -6.5 and r["intent"] > 0.5)
    print(f"  steps where BOTH hold  : {both}  <-- gate can only act here")
    return 0


if __name__ == "__main__":
    sys.exit(main())
