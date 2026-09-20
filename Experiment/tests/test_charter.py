"""Bounded checks of inference, snapshot neutrality and exact phase continuation."""
import sys,copy,tempfile
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.eval.paired_analysis import paired,interval
from src.config import Config
from src.model.buffer import Segment
from src.model.world_model import WorldModel
from src.training.trainer import train_arm,_train_phase
from src.resources import process_memory

def test_pairing():
    a=[dict(episode_id=e,origin_step=o,E_gap=x,H_valid=2,history_valid=1,mask_reason='full') for e,o,x in [('a',0,1),('a',1,3),('b',0,8)]]
    b=[{**r,'E_gap':0} for r in a]
    assert paired(a,b,'E_gap',True)['mean']==5
    assert paired(a,list(reversed(b)),'E_gap',True)==paired(a,b,'E_gap',True)
    assert paired(a,a,'E_gap',True)['mean']==0
    try:paired(a,b[:-1],'E_gap',True)
    except ValueError:pass
    else:raise AssertionError('missing pair accepted')
    assert interval([2,2,2])['CI95_seed_bundle_percentile']==[2,2]

def test_snapshots_and_continuation():
    cfg=Config();cfg.model.hidden=8;cfg.training.updates_per_phase=4;cfg.training.recovery_interval=2;cfg.training.batch_size=4;cfg.buffers.capacity_bytes=5000
    rng=np.random.default_rng(123)
    stream=[[Segment(rng.normal(size=(26,8)),rng.normal(size=(25,1)).astype('float32')) for _ in range(4)] for _ in range(3)]
    torch.manual_seed(7);model=WorldModel(8,1,hidden=8);initial=copy.deepcopy(model.state_dict())
    for arm in ('sequential','fifo','reservoir'):
        model.load_state_dict(initial);plain,_=train_arm(arm,model,stream,cfg,7)
        model.load_state_dict(initial);saved={};stages={}
        snap,_=train_arm(arm,model,stream,cfg,7,recovery_callback=lambda u,s:saved.update({u:s}),checkpoint_callback=lambda k,s:stages.update({k:s}))
        assert all(torch.equal(plain[k][n],snap[k][n]) for k in range(3) for n in plain[k])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.pt';torch.save(saved[2],p);s=torch.load(p,weights_only=False)
        model.load_state_dict(s['model']);opt=torch.optim.Adam(model.parameters(),lr=cfg.training.lr);opt.load_state_dict(s['optimizer'])
        r=np.random.default_rng();r.bit_generator.state=s['rng_state'];torch.set_rng_state(s['torch_rng_state'])
        cfg.training.updates_per_phase=2
        _train_phase(model,opt,stream[2],s['buffer'],cfg,r)
        assert all(torch.equal(model.state_dict()[n],snap[2][n]) for n in snap[2]),arm
        cfg.training.updates_per_phase=4
    assert process_memory()['rss_bytes']>0

def test_exact_formal_gate():
    import importlib.util,json
    from dataclasses import asdict
    from src.run_io import digest,source_manifest
    spec=importlib.util.spec_from_file_location('runner',ROOT/'scripts/run_full_experiment.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    cfg=Config();metrics={'primary':'E_gap'}
    gate={'status':'GO_FORMAL','protocol_hashes':[digest(asdict(cfg))],'source_hash':digest(source_manifest(ROOT)),'metrics_hash':digest(metrics)}
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'gate.json';p.write_text(json.dumps(gate))
        runner.check_formal_gate(cfg,metrics,p)
        cfg.training.updates_per_phase+=1
        try:runner.check_formal_gate(cfg,metrics,p)
        except ValueError:pass
        else:raise AssertionError('modified config passed frozen gate')

if __name__=='__main__':
    test_pairing();test_snapshots_and_continuation();test_exact_formal_gate();print('PASS pairing arithmetic/shuffle/self/missing, bootstrap, snapshot neutrality, serialized exact continuation, process RSS, exact formal gate')
