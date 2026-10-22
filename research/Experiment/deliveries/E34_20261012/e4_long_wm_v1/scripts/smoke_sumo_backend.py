"""Smoke test: does the E4 SUMO backend actually drive the reference network?

Runs a short real-SUMO episode for each regime and reports the audit trail. This is an
integration check, not a development result.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import sumo_env as se  # noqa: E402

sig = inspect.signature(se.SumoRampMergeEnv.__init__)
print(f"HAVE_SUMO           : {se.HAVE_SUMO}")
print(f"SumoRampMergeEnv    : {sig}")
print(f"MAX_EPISODE_STEPS   : {se.MAX_EPISODE_STEPS}")
print(f"DT                  : {se.DT}   VMAX: {se.VMAX}   OBS_DIM: {se.OBS_DIM}")
print(f"lane-change mode ego: {se.LC_MODE_EGO}   safe speed mode: {se.SAFE_SPEED_MODE}")
print()

kwargs = {}
for name, p in sig.parameters.items():
    if name == "self":
        continue
    if p.default is not inspect.Parameter.empty:
        kwargs[name] = p.default

out = {"obs_names": list(se.OBS_NAMES), "regimes": {}}
regimes = ["A", "B", "C", "D", "P1", "P2"]
for regime in regimes:
    env = se.SumoRampMergeEnv(regime=regime)
    try:
        obs = env.reset(regime)
        first = [round(float(x), 4) for x in obs]
        total = 0.0
        steps = 0
        info = {}
        for t in range(se.MAX_EPISODE_STEPS):
            obs, done, info = env.step(1.0)
            steps += 1
            if done:
                break
        reason = info.get("termination_reason") if isinstance(info, dict) else None
        rec = {
            "obs_at_reset": first,
            "obs_at_end": [round(float(x), 4) for x in obs],
            "steps": steps,
            "termination_reason": reason,
            "info_keys": sorted(info) if isinstance(info, dict) else None,
        }
        out["regimes"][regime] = rec
        print(f"[{regime}] steps={steps:3d} reason={reason}")
        print(f"      reset obs={first}")
        print(f"      end   obs={rec['obs_at_end']}")
    except Exception as exc:  # noqa: BLE001
        out["regimes"][regime] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"[{regime}] FAILED: {type(exc).__name__}: {exc}")
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

# regimes must actually differ on the same seed
ends = {k: tuple(v.get("obs_at_end", [])) for k, v in out["regimes"].items()
        if "obs_at_end" in v}
distinct = len(set(ends.values()))
print()
print(f"distinct end-states across regimes: {distinct} of {len(ends)}")
for k, v in ends.items():
    print(f"   {k}: {v}")

p = Path(__file__).with_name("sumo_backend_smoke.json")
p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print("WROTE", p)
