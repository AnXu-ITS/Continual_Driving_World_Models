"""Check frozen manifest completeness in addition to the unchanged scientific validator."""
from collections import defaultdict,Counter
from pathlib import Path
import json,sys
from workflow import ROOT,AREA,load,write,sha,frozen,protect_check,now
from validate_run import validate
from src.run_io import digest
import torch
torch.set_num_threads(1)
def rows(p):
    with p.open(encoding='utf-8') as f:
        for line in f:yield json.loads(line)
def modelhash(sd):
    import hashlib,numpy as np
    h=hashlib.sha256()
    for k in sorted(sd):h.update(k.encode());h.update(np.ascontiguousarray(sd[k].cpu().numpy()).tobytes())
    return h.hexdigest()
def validate_unit(u):
    gate,spec=frozen();p=ROOT/'runs'/u['run_id'];cfg=load(ROOT/u['config'])
    assert load(p/'status.json')['status']=='COMPLETE'
    resolved=load(p/'protocol_resolved.json');provenance=load(p/'provenance.json')
    assert resolved['role']=='formal_test' and resolved['protocol_hash']==u['protocol_hash']
    assert digest(resolved['config'])==u['protocol_hash'] and digest(resolved['metrics'])==gate['metrics_hash']
    assert provenance['source_hash']==gate['source_hash'] and provenance['source_files']==gate['source_files']
    result=load(p/'experiment_results.json');assert result['config']==cfg
    seed=str(u['seed']);assert set(result['seeds'])=={seed}
    assert set(result['seeds'][seed])==set(cfg['eval']['orders'])
    for order,r in result['seeds'][seed].items():
        assert set(r['arms'])==set(cfg['eval']['arms'])
        for a in r['arms'].values():
            for m in ('E_gap','S','S_violation','S_timeout'):assert len(a[m])==3 and all(len(x)==2 for x in a[m])
    report=validate(p)
    expected=len(cfg['eval']['orders'])*len(cfg['eval']['arms'])*3*2
    assert report['recomputed_checkpoint_regime_cells']==expected
    pred=defaultdict(set);closed=defaultdict(dict);cache={};count=Counter();same_panels={}
    for r in rows(p/'predictive_origins.jsonl'):
        key=(r['order'],r['arm'],r['checkpoint'],r['eval_regime']);pred[key].add(r['episode_id'])
    for r in rows(p/'closed_loop_episodes.jsonl'):
        key=(r['order'],r['arm'],r['checkpoint'],r['eval_regime']);eid=r['episode_id']
        assert eid not in closed[key];closed[key][eid]=r['init']
        assert r['success']==bool(r['merged'] and not(r['collision'] or r['tailgate'] or r['abnormal_removal']))
        count['records']+=1;count['reused' if r['evaluation_reused'] else 'executed']+=1
        ck=(r['evaluation_id'],eid);value=(r['success'],r['collision'],r['tailgate'],r['timeout'],r['steps'],digest(r['init']))
        if ck in cache:assert cache[ck]==value
        cache[ck]=value
    assert len(pred)==len(closed)==expected
    for k,ids in pred.items():assert len(ids)==cfg['eval']['n_prediction_episodes_per_regime']
    for k,ids in closed.items():
        assert len(ids)==cfg['eval']['n_test_episodes_per_regime']
        regime=k[-1];h=digest(ids)
        if regime in same_panels:assert same_panels[regime]==h
        same_panels[regime]=h
    manifest={};roles={}
    for r in rows(p/'episodes_manifest.jsonl'):
        k=(r['data_role'],r['episode_id']);v=digest({'regime':r['regime'],'init':r['init']})
        if k in manifest:assert manifest[k]==v
        manifest[k]=v
        if v in roles:assert roles[v]==r['data_role']
        roles[v]=r['data_role']
    import hashlib
    from src.run_io import dumps
    predictive_data={r:hashlib.sha256() for r in ('A','B')}
    for r in rows(p/'transitions.jsonl'):
        if r['data_role']!='prediction_test':break  # panels are generated before phase data, one frozen seed per unit
        value={k:r[k] for k in ('episode_id','regime','step_id','obs','action_requested','next_obs','terminated','truncated')}
        predictive_data[r['regime']].update(dumps(value).encode('utf-8'))
    predictive_hashes={r:h.hexdigest() for r,h in predictive_data.items()}
    coverage=list(rows(p/'coverage.jsonl'));assert len(coverage)==3*len(cfg['eval']['orders'])
    for r in coverage:assert r['n_transitions']==r['n_valid_transitions_in_windows'] and r['n_episodes_excluded']==0
    checkpoints=[]
    for order in cfg['eval']['orders']:
        assert (p/'training_data'/f'{seed}_{order}.pt').is_file()
        for arm in cfg['eval']['arms']:
            folder=p/'checkpoints'/seed/order/arm
            names=[f'M{k}.pt' for k in range(3)]+([] if arm=='frozen' else [f'return_u{k}.pt' for k in (250,500,750,1000)])
            for name in names:
                q=folder/name;state=torch.load(q,map_location='cpu',weights_only=False)
                assert all(k in state for k in ('model','optimizer','rng_state','torch_rng_state','buffer','config','protocol_hash'))
                assert state['config']==cfg and state['protocol_hash']==u['protocol_hash']
                if name.startswith('M'):
                    k=int(name[1]);assert modelhash(state['model'])==result['seeds'][seed][order]['arms'][arm]['checkpoint_hashes'][k]
                if state['buffer'] is not None:
                    assert state['buffer']._payload_bytes()<=cfg['buffers']['capacity_bytes']
                    assert state['buffer']._content_hash()==state['buffer_audit']['buffer_content_hash']
                    if arm=='reservoir':assert state['buffer']._rng.bit_generator.state
                checkpoints.append(str(q.relative_to(ROOT)));del state
    branch_counts=Counter((r['order'],r['arm']) for r in rows(p/'candidate_branches.jsonl'))
    for n in branch_counts.values():assert 0<n<=cfg['eval']['n_decision_states']
    raw_index=[]
    for q in sorted(p.rglob('*')):
        if q.is_file():raw_index.append({'path':str(q.relative_to(ROOT)).replace('\\','/'),'bytes':q.stat().st_size,'sha256':sha(q)})
    protection=protect_check()
    out={'status':'PASS','unit_id':u['unit_id'],'run_id':u['run_id'],'verified_utc':now(),'expected_cells':expected,'frozen_validation':report,'config_hash':u['protocol_hash'],'source_hash':gate['source_hash'],'exact_method_order_checkpoint_matrix':True,'all_prediction_and_closed_episode_counts':True,'shared_closed_panel_hashes':same_panels,'cache_counts':dict(count),'cached_outcomes_consistent':True,'driving_failures_retained':True,'coverage_no_omitted_transitions':True,'full_checkpoint_state_verified':True,'checkpoints':checkpoints,'ranking_available_counts':{str(k):v for k,v in branch_counts.items()},'ranking_requested_per_arm_order':cfg['eval']['n_decision_states'],'artifact_index':raw_index,'protected_manuscripts_unchanged':protection['unchanged']}
    out['prediction_panel_data_hashes']=predictive_hashes
    write(ROOT/'results/charter_v1/validation'/f'{u["unit_id"]}.json',out)
    return out
if __name__=='__main__':
    from workflow import resolve_unit,control,output_fence
    control();output_fence()
    _,s=frozen();u=resolve_unit(next(u for u in s['units'] if u['unit_id']==sys.argv[1]));print(validate_unit(u)['status'])
