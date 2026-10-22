"""Finite declared D0 grid, isolated artifacts; no test-distribution selection."""
import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.env.sumo_scenario import SumoRampMerge, LC_SAFE_GAP
from src.env.toy_env import InitCondition, I_XT, I_XL, I_VE, I_VT, I_LE
from src.run_io import RunStore
from sumo_feasibility_witness import rule_policy

def centering_policy(obs):
    # Public feedback controller, no future simulator state.
    if obs[I_LE] >= 1:
        return float(np.clip(0.8 * (obs[I_VT] - obs[I_VE]), -2, 2))
    error = (obs[I_XL] - obs[I_XT]) / 2
    target = np.clip(obs[I_VT] + 0.5 * error, 0, 20)
    return float(np.clip(1.5 * (target - obs[I_VE]), -3, 2.4))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--controllers", default="rule,centering")
    args = ap.parse_args()
    controllers = {"rule": rule_policy, "centering": centering_policy}
    chosen = args.controllers.split(",")
    config = {"lead_gap": [32,40,48], "mode": [512,256], "gap": [12,16,20],
              "relative_speed": [-2,0], "main_speed": [12,16], "regime": ["A","B"],
              "controllers": chosen, "seed": 31001, "max_steps": 150,
              "claim": "development_feasibility_witness_not_population_success"}
    store = RunStore(ROOT, args.run_id, "dev", config, {"metric": "task_outcome_and_execution"})
    env = SumoRampMerge.from_defaults(max_steps=150)
    rows = []
    start_time = time.perf_counter()
    try:
        for controller, gap_lead, mode in product(chosen, config["lead_gap"], config["mode"]):
            env.lead_gap, env.lane_change_mode = gap_lead, mode
            batch = []
            for gap, rel, speed, regime in product(config["gap"], config["relative_speed"], config["main_speed"], config["regime"]):
                init = InitCondition(initial_gap=gap, relative_speed=rel, main_speed=speed, seed=31001)
                context = {"controller": controller, "lead_gap": gap_lead, "mode": mode,
                           "init": asdict(init), "regime": regime, "episode_id": f"d0/{len(rows)}"}
                obs = env.reset(regime, init)
                readback = env.verify_safety_modes()
                open_steps = 0
                for t in range(env.max_steps):
                    action = controllers[controller](obs)
                    gate = bool(obs[I_XT] >= LC_SAFE_GAP and obs[I_XL] >= LC_SAFE_GAP)
                    open_steps += gate
                    next_obs, done, info = env.step(action)
                    store.record("trajectories", {**context, "step": t, "obs": obs,
                                 "action": action, "next_obs": next_obs, "info": info, "gap_gate_open": gate})
                    obs = next_obs
                    if done:
                        break
                success = bool(info.get("merged") and not (info.get("collision") or info.get("tailgate") or info.get("abnormal_removal")))
                row = {**context, "success": success, "steps": t+1, "termination": info,
                       "gap_gate_open_steps": open_steps, "safety": asdict(env.audit), "mode_readback": readback}
                rows.append(row); batch.append(row)
                store.record("episodes", row)
            print(controller, gap_lead, mode, {r: sum(x["success"] for x in batch if x["regime"]==r) for r in ("A","B")}, flush=True)
            store.write("summary.json", {"status":"RUNNING", "rows": rows})
        store.write("summary.json", {"status":"COMPLETE", "rows": rows, "wall_seconds": time.perf_counter()-start_time})
    except Exception as exc:
        store.write("status.json", {"status":"FAILED", "error":repr(exc)})
        raise
    finally:
        env.close(); store.close()

if __name__ == "__main__":
    main()
