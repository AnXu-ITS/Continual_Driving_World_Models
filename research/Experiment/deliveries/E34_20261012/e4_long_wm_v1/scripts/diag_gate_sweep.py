"""Quantify why the C regime is indistinguishable from A on SUMO.

Finding under test
------------------
The C gate (yield only when gap_to_ego > -6.5) DOES open: 14 steps satisfy both
`gap > -6.5` and `intent > 0.5`. Yet the A and C commanded accelerations are bitwise
identical on all 65 steps.

Reason to check: A's yield onset is gap > -10. The gate therefore only ever removes a
yield contribution inside the window (-10, -6.5]. In the observed trace that window is
reached at step 48 when the unclamped command is already -1.92, i.e. inside the
deceleration clamp [-3, +2]. Clamping can mask the difference entirely.

This script measures, on the observed state trace, (a) the unclamped difference between
A and C, (b) the clamped difference, and (c) how many steps are actually discriminating.
It then scans candidate gate values to report whether ANY gate value can separate C from
A on this geometry - which is the evidence needed before the gate is re-chosen.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import regimes as rg  # noqa: E402
from src import sumo_env as se  # noqa: E402

MAX_ACCEL = 2.0
MAX_DECEL = 3.0


def observed_trace(regime: str = "A", steps: int = 80) -> list[dict]:
    env = se.SumoRampMergeEnv(regime=regime)
    rows = []
    try:
        obs = env.reset(regime)
        for t in range(steps):
            obs, done, info = env.step(1.0)
            rows.append({
                "step": t + 1,
                "gap": float(obs[se.I_XT]),
                "intent": float(obs[se.I_INTENT]),
                "headway_to_front": float(obs[se.I_XL]),
                "v_trail": float(obs[se.I_VT]),
            })
            if done:
                break
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    return rows


def raw_response(row: dict, *, gate: float | None, yield_gain: float = 1.2,
                 headway_gain: float = 0.5, headway_scale: float = 1.0) -> float:
    """Reference response formula with an explicit gate. No clamping applied."""
    v = row["v_trail"]
    desired = headway_scale * (rg.HEADWAY_TIME_S * v) + rg.HEADWAY_STANDSTILL_M
    follow = headway_gain * (row["headway_to_front"] - desired)
    zone = rg.YIELD_ZONE_TIME_S * v + rg.YIELD_ZONE_STANDSTILL_M
    y = 0.0
    if row["intent"] > 0.5 and row["gap"] < zone:
        if gate is None or row["gap"] > gate:
            y = -yield_gain * row["intent"] * (1.0 - row["gap"] / zone)
    return follow + y


def clamp(x: float) -> float:
    return max(-MAX_DECEL, min(MAX_ACCEL, x))


def main() -> int:
    rows = observed_trace("A")
    print(f"observed steps: {len(rows)}")
    print()

    gate_c = rg.C_TRIGGER_GATE_M
    print(f"C gate in use: gap > {gate_c}")
    print()

    # (a)/(b) unclamped vs clamped difference over the whole episode
    hdr = f"{'step':>4} {'gap':>8} {'intent':>7} {'A_raw':>9} {'C_raw':>9} {'d_raw':>8} {'A_cl':>8} {'C_cl':>8} {'d_cl':>8}"
    print(hdr)
    print("-" * len(hdr))
    n_raw_diff = n_cl_diff = 0
    for r in rows:
        a_raw = raw_response(r, gate=None)
        c_raw = raw_response(r, gate=gate_c)
        a_cl, c_cl = clamp(a_raw), clamp(c_raw)
        if abs(a_raw - c_raw) > 1e-9:
            n_raw_diff += 1
        if abs(a_cl - c_cl) > 1e-9:
            n_cl_diff += 1
        if abs(a_raw - c_raw) > 1e-9 or abs(a_cl - c_cl) > 1e-9:
            print(f"{r['step']:>4} {r['gap']:>8.2f} {r['intent']:>7.2f} "
                  f"{a_raw:>9.4f} {c_raw:>9.4f} {a_raw-c_raw:>+8.4f} "
                  f"{a_cl:>8.4f} {c_cl:>8.4f} {a_cl-c_cl:>+8.4f}")

    print()
    print(f"steps with a NONZERO unclamped A-C difference : {n_raw_diff}/{len(rows)}")
    print(f"steps with a NONZERO clamped   A-C difference : {n_cl_diff}/{len(rows)}")
    print("  -> if the clamped count is 0, the deceleration clamp erases C entirely")
    print()

    # (c) can ANY gate value separate C from A on this geometry?
    print("gate sweep on the observed trace (separation = steps with nonzero clamped diff):")
    print(f"{'gate':>8} {'raw_diff_steps':>15} {'clamped_diff_steps':>19}")
    best = (-1, None)
    for gate in (-14.0, -12.0, -10.0, -9.0, -8.5, -8.0, -7.5, -7.0, -6.5,
                 -6.0, -5.0, -4.0, -3.0, -2.0):
        nr = sum(1 for r in rows
                 if abs(raw_response(r, gate=None) - raw_response(r, gate=gate)) > 1e-9)
        nc = sum(1 for r in rows
                 if abs(clamp(raw_response(r, gate=None))
                        - clamp(raw_response(r, gate=gate))) > 1e-9)
        print(f"{gate:>8.1f} {nr:>15} {nc:>19}")
        if nc > best[0]:
            best = (nc, gate)

    print()
    print(f"best gate on this trace: {best[1]} with {best[0]} discriminating steps")
    if best[0] == 0:
        print("*** NO gate value can separate C from A on this geometry. ***")
        print("    The limiting factor is the deceleration clamp / yield-window geometry,")
        print("    not the gate constant. Fixing this needs a change to the scenario or")
        print("    the yield magnitude, which is a design decision, not a tuning choice.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
