"""Small development-only shared reservoir update stream and independent panels.

All reference dynamics here are HOST SIMULATION. This cannot certify HIL gates.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.plant import Plant,Initial
from src.wm import legacy_module,load_cpu_model,CPUPlanner
from src.versions import Gate,VersionManager,sha256

def collect(seed,regime,role,n):
    rng=np.random.default_rng(seed);episodes=[];manifest=[]
    for index in range(n):
        initial=Initial(v=float(rng.uniform(10,14)),gap_trail=float(rng.uniform(-14,-4)),
                        v_trail=float(rng.uniform(12,14)),gap_lead=float(rng.uniform(22,32)),v_lead=12.5)
        plant=Plant(regime,initial,max_ticks=600);obs=[plant.observe()];actions=[];actual=[];states=[deepcopy(plant)]
        for t in range(30):
            action=float(rng.choice([-.4,0.,.5,1.,1.5,2.]))
            for _ in range(20):
                state,done,_=plant.step(action)
            actions.append([action]);actual.append(plant.actual);obs.append(state);states.append(deepcopy(plant))
            if done:break
        episode={'id':f'{role}/{regime}/{seed}/{index}','obs':np.asarray(obs),
                 'actions':np.asarray(actions,dtype=np.float32),'actual':actual,'states':states}
        episodes.append(episode);manifest.append({'episode_id':episode['id'],'data_role':role,
             'regime':regime,'seed':seed,'index':index,'initial':asdict(initial),'steps':len(actions)})
    return episodes,manifest

def segments(episodes,seed):
    data=legacy_module('training.data');transitions=[]
    for ep in episodes:
        for t,a in enumerate(ep['actions']):
            transitions.append(data.Transition(ep['id'],t,ep['obs'][t],float(a[0]),ep['obs'][t+1],False,t==len(ep['actions'])-1))
    return data.transitions_to_segments(transitions,np.random.default_rng(seed),25)[0]

def evaluate(model,old,new):
    wm=legacy_module('model.world_model');planner=CPUPlanner(model)
    rows=[]
    for label,episodes in [('old',old),('new',new)]:
        for ep in episodes:
            origin=min(10,len(ep['actions'])-1)
            end=min(len(ep['actions']),origin+15)
            error=wm.free_roll_error(model,ep['obs'][:origin+1],ep['actions'][:origin],
                                    ep['actions'][origin:end],ep['obs'][origin:end+1])
            decision=planner.plan(ep['obs'][:origin+1],ep['actions'][:origin]);truth=[]
            cost_fn=legacy_module('model.planner').cost_from_gaps
            for index,candidate in enumerate(planner.planner.candidate_action_seqs()):
                branch=deepcopy(ep['states'][origin]);ref=[branch.observe()]
                for action in candidate[:,0]:
                    for _ in range(20):state,done,_=branch.step(float(action))
                    ref.append(state)
                    if done:break
                ref=np.asarray(ref)
                truth.append(cost_fn(ref[:,3],ref[:,5],planner.planner._profiles[index][2],planner.config.planner))
            regret=float(truth[decision['profile']]-min(truth))
            rows.append({'episode_id':ep['id'],'domain':label,'gap_mae':error['gap_mae'],
                         'regret':regret,'truth_cost_span':max(truth)-min(truth),'decision':decision,'true_candidate_costs':truth})
    old_rows=[r for r in rows if r['domain']=='old'];new_rows=[r for r in rows if r['domain']=='new']
    return {'old_gap':float(np.mean([r['gap_mae'] for r in old_rows])),
            'new_gap':float(np.mean([r['gap_mae'] for r in new_rows])),
            'regret':float(np.mean([r['regret'] for r in rows])),
            'max_cycle_ms':max(r['decision']['total_ms'] for r in rows),
            'miss_fraction':sum(r['decision']['total_ms']>200 for r in rows)/len(rows),
            'identity_valid':True,'data_role':old[0]['id'].split('/')[0],'rows':rows,
            'timing_scope':'CPU history/rollout/scoring ONLY, not complete HIL timing'}

def run(out,source,seed,phase='development',gate_from=None):
    if phase=='development' and not 700000<=seed<800000:raise ValueError('Development seeds only')
    if phase=='preformal' and (not 800000<=seed<900000 or gate_from is None):raise ValueError('Independent preformal seed and development thresholds required')
    out.mkdir(parents=True,exist_ok=False);torch.manual_seed(seed);np.random.seed(seed)
    torch.set_num_threads(4)
    train,manifests=[],[]
    for index,regime in enumerate(['N','S','N_return']):
        episodes,manifest=collect(seed+index,regime,phase+'_train',12 if phase=='development' else 6)
        train.append(episodes);manifests+=manifest
    old,m=collect(seed+100,'N',phase+'_validation',4);manifests+=m
    new,m=collect(seed+101,'S',phase+'_validation',4);manifests+=m
    (out/'episodes_manifest.json').write_text(json.dumps(manifests,indent=2),encoding='utf-8')
    raw=[]
    for ep in sum(train,[])+old+new:
        raw.append({'episode_id':ep['id'],'obs':ep['obs'].tolist(),'requested_actions':ep['actions'].tolist(),
                    'actual_last_tick_actions':ep['actual']})
    (out/'data.json').write_text(json.dumps(raw),encoding='utf-8')
    model=load_cpu_model(source)
    cfg=legacy_module('config').Config();cfg.model.hidden=model.hidden
    cfg.training.updates_per_phase=60;cfg.training.batch_size=32;cfg.buffers.capacity_bytes=500000
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg.training.lr)
    buffer=legacy_module('model.buffer').make_buffer('reservoir',cfg.buffers.capacity_bytes,seed=seed)
    rng=np.random.default_rng(seed);costs=[];paths=[]
    for stage,episodes in enumerate(train):
        current=segments(episodes,seed+stage)
        for segment in current:buffer.add(segment,phase=['N','S','N_return'][stage])
        cost=legacy_module('training.trainer')._train_phase(model,optimizer,current,buffer,cfg,rng)
        paths.append(out/f'M{stage}.pt')
        torch.save({'model':deepcopy(model.state_dict()),'config':asdict(cfg),'training_stage':stage,
                    'source_hash':sha256(source),'training_data_hash':sha256(out/'data.json'),
                    'data_role':phase+'_train','seed':seed},paths[-1]);costs.append(cost)
    metrics=[evaluate(load_cpu_model(p),old,new) for p in paths]
    base=metrics[0]
    if phase=='preformal':
        frozen_gate=json.loads(gate_from.read_text());gate=Gate(**frozen_gate['gate'])
    else:
        gate=Gate(minimum_new_improvement=.02*base['new_gap'],
                  maximum_old_regression=.1*base['old_gap'],
                  maximum_decision_regression=.1*float(np.median([r['truth_cost_span'] for r in base['rows']])))
    threshold_record={'status':'DEVELOPMENT_ONLY_NOT_HARDWARE_FROZEN','gate':asdict(gate),
       'basis':'2% new-gap improvement, 10% old-gap tolerance and 10% median true candidate cost span measured on development validation. Engineering choices, not road safety bounds.',
       'needs_hardware_deadline_gate':True,'calibration_panel_ids':[r['episode_id'] for r in base['rows']]}
    if phase=='preformal':
        threshold_record.update({'status':'PREFORMAL_WITH_PRIOR_DEVELOPMENT_THRESHOLDS',
            'gate_from':str(gate_from),'gate_from_sha256':sha256(gate_from),'calibration_panel_ids':frozen_gate['calibration_panel_ids']})
    (out/'gate_development.json').write_text(json.dumps(threshold_record,indent=2),encoding='utf-8')
    results={};provenance={'data_role':phase+'_train','source':str(source),'source_hash':sha256(source),
                         'data_hash':sha256(out/'data.json'),'seed':seed,'method':'existing reservoir trainer, new HIL development data'}
    for policy in ['Frozen','Always-publish','Gated-publish']:
        manager=VersionManager(paths[0],out/f'{policy}_versions.jsonl');selected=[manager.active_hash];decisions=[]
        active_metrics=metrics[0]
        for index in [1,2]:
            digest=manager.stage(paths[index],provenance)
            decision=gate.evaluate(active_metrics,metrics[index])
            if policy=='Always-publish':decision={**decision,'accepted':True,'policy':'Always-publish, no scientific gate'}
            if policy=='Frozen':decision={**decision,'accepted':False,'policy':'Frozen, no releases'}
            if manager.switch(digest,decision,episode_boundary=True,supervisor_ack=digest):active_metrics=metrics[index]
            selected.append(manager.active_hash);decisions.append(decision)
        results[policy]={'selected_hashes':selected,'decisions':decisions}
        if policy=='Always-publish':
            previous=manager.previous[2]
            results[policy]['rollback_hash']=manager.rollback(episode_boundary=True,supervisor_ack=previous)
    # Fault-only diagnostic: intact shape but corrupted prediction head, outside candidate stream.
    harmful=load_cpu_model(paths[0])
    with torch.no_grad():harmful.decoder[-1].bias[[4,6]]+=20
    harmful_path=out/'FAULT_ONLY_degraded.pt';torch.save({'model':harmful.state_dict()},harmful_path)
    harmful_metrics=evaluate(harmful,old,new);harmful_decision=gate.evaluate(base,harmful_metrics)
    for metrics_value in metrics+[harmful_metrics]:metrics_value['rows_count']=len(metrics_value['rows'])
    summary={'evidence_level':'HOST_SIMULATION_'+phase.upper(),'hardware_runtime_gate_passed':False,
        'source_checkpoint':str(source),'source_sha256':sha256(source),'seed':seed,'training_costs':costs,
        'candidate_sequence':[{'name':p.stem,'path':str(p),'sha256':sha256(p)} for p in paths],
        'metrics':metrics,'thresholds':threshold_record,'policies':results,
        'fault_only_degraded':{'decision':harmful_decision,'metrics':harmful_metrics},
        'formal_started':False,'writing_authorized':False,
        'limitations':'One small development training bundle; no independent hardware preformal or statistical effect claim'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'gated_decisions':[d['accepted'] for d in results['Gated-publish']['decisions']],
                      'harmful_probe_accepted':harmful_decision['accepted'],'candidate_metrics':[{k:v for k,v in m.items() if k!='rows'} for m in metrics]},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--seed',type=int,default=700501)
    parser.add_argument('--phase',choices=['development','preformal'],default='development');parser.add_argument('--gate-from',type=Path)
    args=parser.parse_args();run(args.out.resolve(),args.source.resolve(),args.seed,args.phase,args.gate_from.resolve() if args.gate_from else None)
