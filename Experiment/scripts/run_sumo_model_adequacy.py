"""D0c: train exclusively on SUMO; compare in-domain GRU to constant traffic velocity."""
import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys
import time
import numpy as np
import torch
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import Config
from src.env.sumo_scenario import SumoRampMerge
from src.env.toy_env import InitCondition
from src.model.world_model import WorldModel
from src.model.planner import Planner
from src.training.trainer import collect_phase, pretrain_m0
from src.training.data import collect_transitions, group_by_episode
from src.eval.audit_matrix import predictive_rows, episode_equal_mean, closed_loop_episode
from src.run_io import RunStore, derived_seed

class ConstantTrafficVelocity:
    def __init__(self, dt=0.2):
        self.dt = dt
    def eval(self):
        return self
    def encode_history(self, *args):
        return None
    def rollout(self, obs0, actions, h0=None):
        obs, actions = np.asarray(obs0, dtype=np.float32), np.asarray(actions, dtype=np.float32)
        squeeze = obs.ndim == 1
        if squeeze:
            obs, actions = obs[None], actions[None]
        obs = obs.copy()
        out = [obs.copy()]
        for t in range(actions.shape[1]):
            obs[:,1] = np.clip(obs[:,1] + actions[:,t,0]*self.dt, 0,25)
            obs[:,0] += obs[:,1]*self.dt
            obs[:,3] += (obs[:,1]-obs[:,4])*self.dt
            obs[:,5] += (obs[:,6]-obs[:,1])*self.dt
            obs[:,7] = ((obs[:,2]<1)&(-obs[:,3]<10)).astype(np.float32)
            out.append(obs.copy())
        result=np.stack(out,axis=1)
        return result[0] if squeeze else result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run-id",required=True)
    ap.add_argument("--updates",type=int,default=400)
    ap.add_argument("--steps",type=int,default=4000)
    ap.add_argument("--reference-run",required=True)
    args=ap.parse_args()
    import json
    reference=json.loads((Path(args.reference_run)/"summary.json").read_text(encoding="utf-8"))
    if reference.get("status")!="COMPLETE" or not all(any(e["regime"]==r and e["success"] for e in reference["episodes"]) for r in ("A","B")):
        raise RuntimeError("D0b must demonstrate reference-planner feasibility in A and B before D0c")
    cfg=Config()
    cfg.model.hidden=64
    cfg.training.updates_per_phase=args.updates
    cfg.eval.steps_per_phase=args.steps
    cfg.planner.violation_merge_timeout=30
    store=RunStore(ROOT,args.run_id,"dev",asdict(cfg),{"scope":"single_domain_SUMO_adequacy_not_continual_comparison"})
    store.write("reference_dependency.json", {"path":str(Path(args.reference_run).resolve()),"summary":reference})
    env=SumoRampMerge.from_defaults()
    planner=Planner(cfg.planner,tailgate_m=env.tailgate_m)
    summary=[]
    try:
        for regime in ("A","B"):
            record=store.recorder(regime=regime,data_role="train")
            segments=collect_phase(env,regime,args.steps,np.random.default_rng(derived_seed(31002,"train",regime)),
                env.max_steps,cfg.training.seq_len,record,f"31002/train/{regime}")
            torch.manual_seed(31002)
            model=WorldModel(8,1,hidden=64,min_std=cfg.model.min_std)
            start=time.perf_counter()
            checkpoint=pretrain_m0(model,segments,cfg,31002)
            torch.save({**checkpoint,"config":asdict(cfg),"regime":regime},store.path/f"single_domain_{regime}.pt")
            print("trained",regime,"seconds",round(time.perf_counter()-start,2),flush=True)
            transitions=collect_transitions(env,regime,0,np.random.default_rng(derived_seed(31003,"prediction",regime)),
                env.max_steps,n_episodes=8,episode_namespace=f"31003/prediction/{regime}",
                record=store.recorder(regime=regime,data_role="prediction_test"))
            episodes=group_by_episode(transitions)
            for name,predictor in (("constant_velocity",ConstantTrafficVelocity()),("single_domain_GRU",model)):
                rows=list(predictive_rows(predictor,episodes,cfg))
                for row in rows:
                    store.record("predictive_origins",{"model":name,"regime":regime,**row})
                outcomes=[]
                for gap,rel,speed in product((12,16,20),(-2,0),(12,16)):
                    init=InitCondition(initial_gap=gap,relative_speed=rel,main_speed=speed,seed=31003)
                    eid=f"31003/closed/{regime}/{gap}/{rel}/{speed}"
                    store.record("episodes_manifest",{"model":name,"episode_id":eid,"regime":regime,
                        "data_role":"closed_loop_test","init":asdict(init)})
                    context={"model":name,"regime":regime,"episode_id":eid}
                    result=closed_loop_episode(predictor,planner,env,regime,init,cfg.env.history_steps,
                        lambda row,ctx=context:store.record("closed_loop_steps",{**ctx,**row}))
                    result={**context,"init":asdict(init),**result}
                    outcomes.append(result);store.record("closed_loop_episodes",result)
                item={"regime":regime,"model":name,"E_gap":episode_equal_mean(rows,"E_gap"),
                      "trail_gap_mae":episode_equal_mean(rows,"trail_gap_mae"),
                      "lead_gap_mae":episode_equal_mean(rows,"lead_gap_mae"),
                      "n_prediction_episodes":len(episodes),"n_prediction_origins":len(rows),
                      "successes":sum(x["success"] for x in outcomes),"n_closed_loop":len(outcomes),
                      "successes_by_initial_main_speed":{str(v):sum(x["success"] for x in outcomes if x["init"]["main_speed"]==v) for v in (12,16)}}
                summary.append(item)
                print(item,flush=True)
                store.write("summary.json",{"status":"RUNNING","rows":summary})
        store.write("summary.json",{"status":"COMPLETE","rows":summary,"claim":"single_seed_development_only"})
    except Exception as exc:
        store.write("status.json",{"status":"FAILED","error":repr(exc)})
        raise
    finally:
        env.close();store.close()

if __name__=="__main__":
    main()
