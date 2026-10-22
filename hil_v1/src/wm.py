"""Read-only legacy WM import and separately timed CPU planner adapter."""
import importlib
import importlib.util
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
LEGACY=ROOT.parent/'research/Experiment'

def legacy_module(name):
    if 'hil_legacy' not in sys.modules:
        spec=importlib.util.spec_from_file_location('hil_legacy',LEGACY/'src/__init__.py',
                                                   submodule_search_locations=[str(LEGACY/'src')])
        package=importlib.util.module_from_spec(spec)
        sys.modules['hil_legacy']=package;spec.loader.exec_module(package)
    return importlib.import_module('hil_legacy.'+name)

def load_cpu_model(checkpoint):
    data=torch.load(checkpoint,map_location='cpu',weights_only=True)
    state=data['model'] if 'model' in data else data
    hidden=state['encoder.0.weight'].shape[0]
    model=legacy_module('model.world_model').WorldModel(8,1,hidden=hidden)
    model.load_state_dict(state,strict=True)
    return model.eval()

class CPUPlanner:
    def __init__(self, model):
        self.model=model
        self.config=legacy_module('config').Config()
        self.planner=legacy_module('model.planner').Planner(self.config.planner)

    def plan(self, observations, actions):
        starts=time.perf_counter_ns()
        h=self.model.encode_history(observations,actions)
        encoded=time.perf_counter_ns()
        candidates=np.stack(self.planner.candidate_action_seqs())
        obs=np.tile(np.asarray(observations[-1],np.float32)[None],(len(candidates),1))
        trajectories=self.model.rollout(obs,candidates,h0=h)
        predicted=time.perf_counter_ns()
        cost_fn=legacy_module('model.planner').cost_from_gaps
        costs=np.array([cost_fn(p[:,3],p[:,5],self.planner._profiles[i][2],self.config.planner)
                        for i,p in enumerate(trajectories)])
        selected=int(np.argmin(costs));finished=time.perf_counter_ns()
        if not np.isfinite(costs).all() or not np.isfinite(trajectories).all():
            raise FloatingPointError('Non-finite WM planning output')
        return {'profile':selected,'action':self.planner.candidates[selected],
                'plan':candidates[selected].tolist(),'costs':costs.tolist(),
                'prediction':trajectories[selected].tolist(),
                'history_ms':(encoded-starts)/1e6,'rollout_ms':(predicted-encoded)/1e6,
                'planner_score_ms':(finished-predicted)/1e6,'total_ms':(finished-starts)/1e6}
