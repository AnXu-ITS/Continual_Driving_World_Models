"""SUMO-side A-D / P regime separation and execution-error audit (development evidence).

The E4 implementer flagged a risk: under the current collector policy the ego may cross
the (-10, -6.5] gate window quickly, so the C-vs-A closed-loop difference could be too
small to support the "later yielding" semantics. Protocol §2.4 requires that the regimes
produce a measurable response difference and that they are not saturated into equality;
protocol §5.6 and §2.4 item 3 require that requested-vs-realized execution error is
audited so it is not later mistaken for forgetting.

This script measures both on the REAL SUMO backend, from a shared initial condition and
a shared ego action prefix, across a seed panel. Development evidence only.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402
from src.regimes import MAIN_REGIME_IDS, PROBE_REGIME_IDS  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "sumo_regime_audit.json"

SEEDS = [81101, 81102, 81103, 81104, 81105, 81106, 81107, 81108]
ACTION = 1.0          # shared requested acceleration prefix
MAX_STEPS = se.MAX_EPISODE_STEPS


def run_episode(regime: str, seed: int) -> dict:
    env = se.SumoRampMergeEnv(regime=regime)
    try:
        obs = env.reset(regime)
        init = [float(x) for x in obs]
        requested, realized = [], []
        trail_gap_series = []
        done = False
        steps = 0
        info = {}
        prev_v = init[se.I_VE]
        for _ in range(MAX_STEPS):
            before_v = None
            try:
                before_v = float(env._traci.vehicle.getSpeed(se.EGO))  # noqa: SLF001
            except Exception:  # noqa: BLE001
                pass
            obs, done, info = env.step(ACTION)
            steps += 1
            requested.append(ACTION)
            v_now = float(obs[se.I_VE])
            if before_v is not None:
                realized.append((v_now - before_v) / se.DT)
            else:
                realized.append((v_now - prev_v) / se.DT)
            prev_v = v_now
            trail_gap_series.append(float(obs[se.I_XT]))
            if done:
                break
        return {
            "regime": regime,
            "seed": seed,
            "init": init,
            "steps": steps,
            "final": [float(x) for x in obs],
            "termination_reason": info.get("termination_reason") if isinstance(info, dict) else None,
            "merged": (info.get("termination_reason") == "merged") if isinstance(info, dict) else None,
            "trail_gap_min": min(trail_gap_series) if trail_gap_series else None,
            "trail_gap_first": trail_gap_series[0] if trail_gap_series else None,
            "trail_gap_series_head": trail_gap_series[:12],
            # execution audit
            "exec_err_mean": (statistics.fmean([r - q for r, q in zip(realized, requested)])
                              if realized else None),
            "exec_err_absmax": (max(abs(r - q) for r, q in zip(realized, requested))
                                if realized else None),
            "realized_min": min(realized) if realized else None,
            "realized_max": max(realized) if realized else None,
        }
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    print(f"HAVE_SUMO={se.HAVE_SUMO}  MAX_STEPS={MAX_STEPS}  DT={se.DT}")
    regimes = list(MAIN_REGIME_IDS) + list(PROBE_REGIME_IDS)
    print(f"regimes: {regimes}")
    print()

    results: dict[str, list[dict]] = {r: [] for r in regimes}
    for i, regime in enumerate(regimes, 1):
        for seed in SEEDS:
            results[regime].append(run_episode(regime, seed))
        print(f"  [{i}/{len(regimes)}] {regime}: {len(results[regime])} episodes done",
              flush=True)

    # ---- shared-init check -------------------------------------------------
    inits = {r: tuple(round(x, 9) for x in results[r][0]["init"]) for r in regimes}
    unique_inits = set(inits.values())
    print()
    print(f"distinct reset observations across regimes: {len(unique_inits)} "
          f"(expected 1: protocol §2.4 wants a SHARED initial condition)")

    # ---- separation --------------------------------------------------------
    print()
    print("closed-loop separation (per-seed mean final trail gap, metres):")
    summary = {}
    for r in regimes:
        gaps = [e["final"][se.I_XT] for e in results[r]]
        steps = [e["steps"] for e in results[r]]
        merged = [bool(e["merged"]) for e in results[r]]
        summary[r] = {
            "final_trail_gap_mean": statistics.fmean(gaps),
            "final_trail_gap_sd": statistics.pstdev(gaps),
            "steps_mean": statistics.fmean(steps),
            "merged_rate": sum(merged) / len(merged),
            "trail_gap_first_mean": statistics.fmean([e["trail_gap_first"] for e in results[r]]),
            "trail_gap_min_mean": statistics.fmean([e["trail_gap_min"] for e in results[r]]),
        }
        print(f"  {r:4s} final_gap={summary[r]['final_trail_gap_mean']:8.3f} "
              f"(sd {summary[r]['final_trail_gap_sd']:6.3f})  "
              f"steps={summary[r]['steps_mean']:6.1f}  merged={summary[r]['merged_rate']:.2f}")

    print()
    print("pairwise |mean final trail gap| difference (metres):")
    pairs = {}
    for i, a in enumerate(regimes):
        for b in regimes[i + 1:]:
            d = abs(summary[a]["final_trail_gap_mean"] - summary[b]["final_trail_gap_mean"])
            pairs[f"{a}-{b}"] = d
            print(f"  {a}-{b}: {d:8.3f}")

    # C vs A is the specific risk the implementer flagged
    ca = pairs.get("A-C")
    print()
    print(f"*** A vs C separation = {ca:.3f} m")
    print("    (needs to be non-trivial before the gate value is frozen)")

    # ---- execution audit ---------------------------------------------------
    print()
    print("requested vs realized acceleration audit (protocol §5.6):")
    exec_audit = {}
    for r in regimes:
        m = statistics.fmean([e["exec_err_mean"] for e in results[r]
                              if e["exec_err_mean"] is not None])
        am = max(e["exec_err_absmax"] for e in results[r]
                 if e["exec_err_absmax"] is not None)
        rmin = min(e["realized_min"] for e in results[r] if e["realized_min"] is not None)
        rmax = max(e["realized_max"] for e in results[r] if e["realized_max"] is not None)
        exec_audit[r] = {"mean_signed_err": m, "max_abs_err": am,
                         "realized_min": rmin, "realized_max": rmax}
        print(f"  {r:4s} mean_signed={m:8.4f}  max_abs={am:7.4f}  "
              f"realized_range=[{rmin:6.3f}, {rmax:6.3f}] m/s^2")

    payload = {
        "script": "scripts/audit_regime_separation.py",
        "protocol": "E4-LONG-WM-DESIGN-v1.0",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "writing_authorized": False,
        "backend": "sumo",
        "seeds": SEEDS,
        "shared_action_prefix": ACTION,
        "regimes": regimes,
        "distinct_reset_observations": len(unique_inits),
        "per_regime_summary": summary,
        "pairwise_final_gap_diff": pairs,
        "execution_audit": exec_audit,
        "raw": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
