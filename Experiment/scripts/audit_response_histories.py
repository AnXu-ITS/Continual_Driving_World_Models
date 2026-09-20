"""Matched A/B histories under shared actions; future differences are audit targets only."""
import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.env.sumo_scenario import SumoRampMerge
from src.env.toy_env import InitCondition
from src.run_io import RunStore

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-id",required=True);args=ap.parse_args()
    cfg={"seed":31003,"history":10,"horizon":15,"shared_action_mps2":2.0,
         "past_match_tolerance":1e-6,"future_gap_difference_descriptive_threshold_m":0.25,
         "use_of_future":"audit_outcome_only_never_input_or_sampling_label"}
    store=RunStore(ROOT,args.run_id,"dev",cfg,{"scope":"paired_deterministic_history_ambiguity_examples"})
    env=SumoRampMerge.from_defaults();rows=[]
    try:
        for gap,rel,speed in product((12,16,20),(-2,0),(12,16)):
            init=InitCondition(initial_gap=gap,relative_speed=rel,main_speed=speed,seed=31003)
            trajectories={}
            for regime in ("A","B"):
                obs=env.reset(regime,init);xs=[obs.copy()]
                for t in range(150):
                    nxt,done,info=env.step(2.0)
                    store.record("trajectories",{"init":asdict(init),"regime":regime,"step":t,
                        "obs":obs,"action":2.0,"next_obs":nxt,"info":info})
                    xs.append(nxt.copy());obs=nxt
                    if done:break
                trajectories[regime]=np.asarray(xs)
            a,b=trajectories["A"],trajectories["B"]
            n=min(len(a),len(b))
            for origin in range(10,n-15):
                past=float(np.max(np.abs(a[origin-10:origin+1]-b[origin-10:origin+1])))
                future=np.abs(a[origin+1:origin+16]-b[origin+1:origin+16])
                row={"init":asdict(init),"origin_step":origin,"history_max_difference":past,
                     "identical_observable_history":past<=1e-6,
                     "future_gap_max_difference_m":float(future[:,[3,5]].max()),
                     "future_trailing_speed_max_difference_mps":float(future[:,4].max())}
                rows.append(row);store.record("matched_histories",row)
        identical=[r for r in rows if r["identical_observable_history"]]
        ambiguous=[r for r in identical if r["future_gap_max_difference_m"]>=.25]
        report={"status":"COMPLETE","matched_origin_pairs":len(rows),"identical_history_pairs":len(identical),
                "identical_history_with_future_gap_difference_ge_025m":len(ambiguous),
                "max_future_gap_difference_for_identical_history_m":max((r["future_gap_max_difference_m"] for r in identical),default=0),
                "note":"Overlapping origins are dependent examples, not independent sample size or a general Bayes bound"}
        store.write("summary.json",report);print(report,flush=True)
    finally:
        env.close();store.close()

if __name__=="__main__":main()
