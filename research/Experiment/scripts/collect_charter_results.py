"""Reconstruct finite-matrix evidence, retaining paired seeds and incomplete units."""
import json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.eval.paired_analysis import analyze,interval
from src.eval.audit_matrix import episode_equal_mean
from src.run_io import digest
from research_state import event,update,now

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8') as f:
        for line in f:yield json.loads(line)

def main():
    spec=load(ROOT/'config/charter_v1/analysis_spec.json');out=ROOT/'results/charter_v1';out.mkdir(exist_ok=True)
    primary=defaultdict(list);all_effects=[];changes=[];recovery=[];resources=[];units=[];strata=[];capacity=[];evaluation_costs=[];ranking=[];storage=[]
    for u in spec['units']:
        path=ROOT/'runs'/u['run_id'];st=load(path/'status.json') if (path/'status.json').exists() else {'status':'NOT_STARTED'}
        units.append({**u,'status':st['status']})
        if st['status']!='COMPLETE':continue
        a=analyze(path)
        for r in a['seed_order_regime_checkpoint_effects']:
            r={**r,'group':u['group'],'budget_bytes':u['budget_bytes']};all_effects.append(r)
            if r['order'] in ('ABA','BAB') and r['checkpoint']==1 and r['eval_regime']==r['old_regime']:primary[u['group']].append(r)
        changes.extend({**r,'group':u['group']} for r in a['M0_changes'])
        grouped=defaultdict(list)
        for r in rows(path/'recovery_origins.jsonl'):grouped[(r['seed'],r['order'],r['arm'],r['return_update'],r['eval_regime'])].append(r)
        for key,rs in grouped.items():recovery.append(dict(zip(('seed','order','arm','return_update','eval_regime'),key),group=u['group'],E_gap=episode_equal_mean(rs,'E_gap')))
        resources.extend({'group':u['group'],**r} for r in rows(path/'training_resources.jsonl'))
        evaluation_costs.extend({'group':u['group'],'cost_scope':'arm',**r} for r in rows(path/'costs.jsonl'))
        evaluation_costs.extend({'group':u['group'],'cost_scope':'executed_prediction',**r} for r in rows(path/'evaluation_resources.jsonl'))
        storage.append({'unit':u['unit_id'],**load(path/'storage_resources.json')})
        ranking.extend({'group':u['group'],**r} for r in rows(path/'candidate_branches.jsonl'))
        for r in rows(path/'buffer_audit.jsonl'):
            # No eviction/replacement/rejection means actual entire admitted history fits.
            capacity.append({'group':u['group'],**r,'capacity_constraint_active':bool(r['evictions'] or r['replacements'] or r['admissions_rejected'])})
        bins=defaultdict(list)
        for r in rows(path/'closed_loop_episodes.jsonl'):
            if not r['evaluation_reused']:
                evaluation_costs.append({'group':u['group'],'cost_scope':'executed_closed_loop','evaluation_id':r['evaluation_id'],'episode_id':r['episode_id'],'history_encoding_and_planning_wall_seconds':r['history_encoding_and_planning_wall_seconds'],'environment_step_wall_seconds':r['environment_step_wall_seconds']})
            i=r['init'];b=(int(i['initial_gap']>=17),int(i['relative_speed']>=-1.5),int(i['main_speed']>=14))
            bins[(r['seed'],r['order'],r['arm'],r['checkpoint'],r['eval_regime'],b)].append(r)
        for key,rs in bins.items():strata.append(dict(zip(('seed','order','arm','checkpoint','eval_regime','initial_condition_bin'),key),group=u['group'],n=len(rs),success_rate=float(np.mean([r['success'] for r in rs]))))
    summaries={}
    for group,rs in primary.items():
        by=defaultdict(list)
        for r in rs:by[r['seed']].append(r)
        summaries[group]={m:interval([np.mean([r[m] for r in by[s]]) for s in sorted(by)]) for m in ('delta_E_m','delta_S_pp')}
        summaries[group]['complete']=len(by)==5
    complete=all(u['status']=='COMPLETE' for u in units)
    def summaries_by(rows,keys,metrics):
        groups=defaultdict(list)
        for r in rows:groups[tuple(r[k] for k in keys)].append(r)
        return [{**dict(zip(keys,key)),**{m:interval([r[m] for r in sorted(rs,key=lambda x:x['seed'])]) for m in metrics}} for key,rs in groups.items()]
    condition_summary=summaries_by(all_effects,['group','order','checkpoint','eval_regime'],['delta_E_m','delta_S_pp'])
    change_summary=summaries_by(changes,['group','order','arm','checkpoint','eval_regime'],['E_change_from_M0_m','S_drop_from_M0_pp'])
    recovery_summary=summaries_by(recovery,['group','order','arm','return_update','eval_regime'],['E_gap'])
    result={'status':'COMPLETE' if complete else 'PARTIAL','generated_utc':now(),'analysis_spec_hash':digest(spec),'units':units,'primary':summaries,'effects':all_effects,'condition_summary':condition_summary,'M0_changes':changes,'M0_change_summary':change_summary,'recovery':recovery,'recovery_summary':recovery_summary,'resources':resources,'capacity':capacity,'initial_condition_strata':strata,'limitations':['No equivalence claim; small-n seed intervals','Prediction-decision association does not identify causal mediation','Hybrid object-state WM and limited synthetic merge setting; no full visual WM generalization','E3 unavailable; real trajectory transfer not established']}
    result.update(evaluation_costs=evaluation_costs,ranking_gap_proxy=ranking,storage_resources=storage)
    (out/'evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    text=['# Frozen E1/E2 result integration','',f'Status: {result["status"]}. Complete units: {sum(u["status"]=="COMPLETE" for u in units)}/15.','', 'Intervals resample paired seed bundles. Positive effects favor Reservoir; zero, negative, or broad intervals are valid outcomes.','']
    for group,x in summaries.items():
        for metric in ('delta_E_m','delta_S_pp'):
            z=x[metric];text.append(f'- {group} {metric}: mean {z["mean"]:.6g}; 95% seed-bundle interval {z["CI95_seed_bundle_percentile"]}; n={z["n_independent_seed_bundles"]}.')
    text+=['','No conclusion of equivalence or prediction–decision decoupling follows from a nonsignificant difference. Stationary controls, new-domain change, return curves, source draw counts and resource payloads are supplied in evidence.json.','']
    (out/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    dest=ROOT.parent/'Survey_paper/Experiment_Results_Integration.md';dest.parent.mkdir(exist_ok=True)
    dest.write_text('\n'.join(text),encoding='utf-8')
    print(result['status'],len(units))
    return complete
if __name__=='__main__':main()
