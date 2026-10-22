"""Shadow-only admission and atomic episode-boundary selection; no formal data I/O."""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
from threading import Lock
from .wm import load_cpu_model

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@dataclass(frozen=True)
class Gate:
    minimum_new_improvement: float
    maximum_old_regression: float
    maximum_decision_regression: float
    deadline_ms: float = 200.
    maximum_miss_fraction: float = 0.

    def evaluate(self, base, candidate):
        finite=all(math.isfinite(float(candidate[k])) for k in ['new_gap','old_gap','regret','max_cycle_ms','miss_fraction'])
        checks={'finite':finite,'new':base['new_gap']-candidate['new_gap']>=self.minimum_new_improvement,
                'retention':candidate['old_gap']-base['old_gap']<=self.maximum_old_regression,
                'decision':candidate['regret']-base['regret']<=self.maximum_decision_regression,
                'deadline':candidate['max_cycle_ms']<=self.deadline_ms and candidate['miss_fraction']<=self.maximum_miss_fraction,
                'identity':candidate.get('identity_valid') is True,
                'role':candidate.get('data_role') in ['development_validation','preformal_validation']}
        return {'accepted':all(checks.values()),'checks':checks,'thresholds':asdict(self)}

class VersionManager:
    def __init__(self, initial_checkpoint, log_path):
        self.lock=Lock()
        self.active=load_cpu_model(initial_checkpoint)
        self.active_path=Path(initial_checkpoint)
        self.active_hash=sha256(initial_checkpoint)
        self.previous=None
        self.shadow={}
        self.log_path=Path(log_path)
        if self.log_path.exists():raise FileExistsError('Version log cannot be overwritten')
        self.log_path.parent.mkdir(parents=True,exist_ok=True)
        self.record('initial',{'hash':self.active_hash,'checkpoint':str(self.active_path)})

    def record(self,event,data):
        with self.log_path.open('a',encoding='utf-8') as file:
            file.write(json.dumps({'event':event,**data},sort_keys=True)+'\n')

    def stage(self,path,provenance):
        if provenance.get('data_role') not in ['development_train','preformal_train']:raise ValueError('No formal/validation training input allowed')
        digest=sha256(path)
        model=load_cpu_model(path)
        with self.lock:self.shadow[digest]=(model,Path(path),provenance)
        self.record('shadow_loaded',{'hash':digest,'checkpoint':str(path),'provenance':provenance})
        return digest

    def switch(self,digest,decision,*,episode_boundary,supervisor_ack):
        if not episode_boundary:raise RuntimeError('Switch requires episode boundary')
        if not decision['accepted']:self.record('rejected',{'hash':digest,'decision':decision});return False
        if supervisor_ack!=digest:raise RuntimeError('Supervisor approval hash mismatch')
        with self.lock:
            staged=self.shadow[digest]
            self.previous=(self.active,self.active_path,self.active_hash)
            self.active,self.active_path,self.active_hash=staged[0],staged[1],digest
        self.record('atomic_switch',{'hash':digest,'previous':self.previous[2],
                                      'hidden_state':'must_reencode_recent_history','decision':decision})
        return True

    def rollback(self,*,episode_boundary,supervisor_ack):
        if not episode_boundary or self.previous is None:raise RuntimeError('No eligible boundary rollback')
        if supervisor_ack!=self.previous[2]:raise RuntimeError('Supervisor rollback approval mismatch')
        with self.lock:
            old=(self.active,self.active_path,self.active_hash)
            self.active,self.active_path,self.active_hash=self.previous
            self.previous=old
        self.record('rollback',{'hash':self.active_hash,'hidden_state':'must_reencode_recent_history'})
        return self.active_hash
