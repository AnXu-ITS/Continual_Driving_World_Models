"""D0b: rolling finite-candidate planner with exact replayed simulator consequences."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import Config
from src.env.sumo_scenario import SumoRampMerge
from src.env.toy_env import InitCondition
from src.model.planner import Planner
from src.eval.ranking_diagnostic import DecisionPoint, branch_cost
from src.run_io import RunStore

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--gap", type=float, default=12)
    ap.add_argument("--relative-speed", type=float, default=0)
    ap.add_argument("--main-speed", type=float, default=16)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--regimes", default="A,B")
    args = ap.parse_args()
    cfg = Config()
    cfg.planner.horizon = args.horizon
    cfg.eval.audit_repeats_per_candidate = 1
    cfg.planner.violation_merge_timeout = cfg.env.max_episode_steps * cfg.env.dt
    store = RunStore(ROOT, args.run_id, "dev", asdict(cfg),
        {"scope":"exact_simulator_consequences_finite_candidates_gap_proxy", "global_optimality_claim":False})
    env, branch = SumoRampMerge.from_defaults(), SumoRampMerge.from_defaults()
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)
    candidate_seqs = planner.candidate_action_seqs()
    summaries = []
    start_time = time.perf_counter()
    try:
        for regime in args.regimes.split(","):
            init = InitCondition(initial_gap=args.gap, relative_speed=args.relative_speed,
                                 main_speed=args.main_speed, seed=31001)
            obs = env.reset(regime, init)
            history, prefix = [obs.copy()], []
            max_replay_error = 0.
            for t in range(env.max_steps):
                dp = DecisionPoint(regime, init, list(prefix), obs.copy(),
                      np.asarray(history[-11:]), np.asarray(prefix[-10:]).reshape(-1,1))
                # Explicit same-prefix reproduction before counterfactual branches.
                branch.reset(regime, init)
                for action in prefix:
                    _, done, _ = branch.step(action)
                    if done:
                        raise RuntimeError("Replay terminated before decision origin")
                error = float(np.max(np.abs(branch.state - obs)))
                max_replay_error = max(max_replay_error, error)
                if error > 1e-6:
                    raise RuntimeError(f"Replay mismatch {error}")
                costs, reasons = [], []
                for i, sequence in enumerate(candidate_seqs):
                    cost, reason = branch_cost(branch, dp, sequence, planner._profiles[i][2], cfg)
                    costs.append(cost); reasons.append(reason)
                best = int(np.argmin(costs))
                action = float(planner.candidates[best])
                next_obs, done, info = env.step(action)
                store.record("decisions", {"regime":regime,"init":asdict(init),"step":t,
                    "obs":obs,"candidate_costs":costs,"candidate_done_reasons":reasons,
                    "candidate_id":best,"action_requested":action,"next_obs":next_obs,
                    "info":info,"replay_max_abs_error":error})
                history.append(next_obs.copy()); prefix.append(action); obs=next_obs
                if t % 10 == 0 or done:
                    print(regime, "step",t+1,"candidate",best,"gaps",np.round(obs[[3,5]],2).tolist(),
                          "done",done,flush=True)
                if done:
                    break
            summary={"regime":regime,"init":asdict(init),"steps":t+1,"termination":info,
                     "success":bool(info.get("merged") and not (info.get("collision") or info.get("tailgate"))),
                     "max_replay_abs_error":max_replay_error,"safety":asdict(env.audit)}
            summaries.append(summary)
            store.write("summary.json",{"status":"RUNNING","episodes":summaries})
        store.write("summary.json",{"status":"COMPLETE","episodes":summaries,"wall_seconds":time.perf_counter()-start_time})
    except Exception as exc:
        store.write("status.json",{"status":"FAILED","error":repr(exc)})
        raise
    finally:
        env.close(); branch.close(); store.close()

if __name__ == "__main__":
    main()
