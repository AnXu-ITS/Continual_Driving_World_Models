import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.versions import Gate,VersionManager,sha256

def metrics(**changes):
    return {'new_gap':2.,'old_gap':1.,'regret':.2,'max_cycle_ms':10.,'miss_fraction':0.,
            'identity_valid':True,'data_role':'development_validation',**changes}

def test_admission_retention_deadline_and_roles():
    gate=Gate(.1,.1,.1)
    base=metrics()
    assert gate.evaluate(base,metrics(new_gap=1.8))['accepted']
    assert not gate.evaluate(base,metrics(new_gap=1.8,old_gap=1.2))['accepted']
    assert not gate.evaluate(base,metrics(new_gap=1.8,max_cycle_ms=201))['accepted']
    assert not gate.evaluate(base,metrics(new_gap=1.8,data_role='formal'))['accepted']
    assert not gate.evaluate(base,metrics(new_gap=1.8,old_gap=float('nan')))['accepted']

def test_shadow_atomic_switch_rollback_and_no_live_boundary(tmp_path):
    initial=ROOT/'evidence/candidate_development_700501/M0.pt'
    next_model=ROOT/'evidence/candidate_development_700501/M2.pt'
    manager=VersionManager(initial,tmp_path/'versions.jsonl')
    original_pointer=manager.active;original_hash=manager.active_hash
    staged=manager.stage(next_model,{'data_role':'development_train','data_hash':'dev'})
    assert manager.active is original_pointer and manager.active_hash==original_hash
    with pytest.raises(RuntimeError):manager.switch(staged,{'accepted':True},episode_boundary=False,supervisor_ack=staged)
    with pytest.raises(RuntimeError):manager.switch(staged,{'accepted':True},episode_boundary=True,supervisor_ack='wrong')
    assert not manager.switch(staged,{'accepted':False},episode_boundary=True,supervisor_ack=staged)
    assert manager.active is original_pointer
    assert manager.switch(staged,{'accepted':True},episode_boundary=True,supervisor_ack=staged)
    assert manager.active is not original_pointer
    assert manager.rollback(episode_boundary=True,supervisor_ack=original_hash)==original_hash
    assert manager.active is original_pointer
    with pytest.raises(ValueError):manager.stage(next_model,{'data_role':'formal'})
