"""Independent reconstruction of charter_v1 estimates, no imported scientific aggregators."""
import json,csv,math,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from workflow import ROOT,AREA,load,write,sha,now,frozen,resolve_unit,protect_check,control
OUT=ROOT/'results/charter_v1'

def rows(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def mean(xs):
    xs=list(xs);assert xs and all(math.isfinite(float(x)) for x in xs)
    return math.fsum(xs)/len(xs)

def near(x,y,tol=1e-9):assert math.isclose(float(x),float(y),rel_tol=tol,abs_tol=tol),(x,y)

def ci(xs):
    # Independent implementation; each draw resamples whole paired seed bundles.
    vals=np.array(xs,dtype=float);r=np.random.default_rng(90219)
    idx=r.integers(low=0,high=len(vals),size=(10000,len(vals)))
    boot=np.sum(vals[idx],axis=1)/len(vals)
    return {'mean':mean(xs),'CI95_seed_bundle_percentile':np.percentile(boot,[2.5,97.5]).tolist(),'n_independent_seed_bundles':len(xs),'per_seed':list(xs)}

def dump_table(name,items):
    path=OUT/'tables'/name;path.parent.mkdir(exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        fields=list(dict.fromkeys(k for r in items for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items)

def audit(require_complete=True):
    control();gate,spec=frozen();e=load(OUT/'evidence.json');manifest=load(OUT/'completion_manifest.json')
    assert e['analysis_spec_hash']==gate['analysis_spec_hash']
    assert len(e['units'])==len(manifest['units'])==len(spec['units'])==15
    target={u['unit_id']:u for u in spec['units']};accepted={x['unit_id']:x for x in manifest['units'] if x['acceptance']=='PASS'}
    if require_complete:assert len(accepted)==15
    effect_map={(r['group'],r['seed'],r['order'],r['checkpoint'],r['eval_regime']):r for r in e['effects']}
    change_map={(r['group'],r['seed'],r['order'],r['arm'],r['checkpoint'],r['eval_regime']):r for r in e['M0_changes']}
    recovery_map={(r['group'],r['seed'],r['order'],r['arm'],r['return_update'],r['eval_regime']):r for r in e['recovery']}
    cells_out=[];effects_out=[];changes_out=[];recovery_out=[];primary=defaultdict(lambda:defaultdict(dict));counts=Counter();used=[]
    for uid,u0 in target.items():
        if uid not in accepted:continue
        u=resolve_unit(u0);p=ROOT/'runs'/u['run_id'];used.append(u['run_id']);cfg=load(ROOT/u['config'])
        v=load(OUT/'validation'/f'{uid}.json');assert v['status']=='PASS' and v['run_id']==u['run_id'];assert load(p/'status.json')['status']=='COMPLETE'
        pred=defaultdict(dict);closed=defaultdict(dict)
        for r in rows(p/'predictive_origins.jsonl'):
            assert r['run_id']==u['run_id'] and r['protocol_hash']==u['protocol_hash'] and r['run_role']=='formal_test' and r['seed']==u['seed']
            assert 0<r['H_valid']<=15 and r['history_valid']==min(10,r['origin_step'])
            # E_gap is the mean of two future-step-averaged absolute gap errors.
            near(r['E_gap'],(r['trail_gap_mae']+r['lead_gap_mae'])/2,1e-6)
            assert r['mask_reason']==('full' if r['H_valid']==15 else 'episode_end')
            key=(r['order'],r['arm'],r['checkpoint'],r['eval_regime']);ident=(r['episode_id'],r['origin_step'])
            assert ident not in pred[key];pred[key][ident]=r;counts['prediction_origin_records']+=1
        cache={}
        for r in rows(p/'closed_loop_episodes.jsonl'):
            assert r['run_id']==u['run_id'] and r['protocol_hash']==u['protocol_hash'] and r['run_role']=='formal_test' and r['seed']==u['seed']
            assert r['success']==bool(r['merged'] and not(r['collision'] or r['tailgate'] or r['abnormal_removal']))
            key=(r['order'],r['arm'],r['checkpoint'],r['eval_regime']);ident=r['episode_id'];assert ident not in closed[key];closed[key][ident]=r
            ck=(r['evaluation_id'],ident);value=(r['success'],r['collision'],r['tailgate'],r['timeout'],r['steps'],json.dumps(r['init'],sort_keys=True))
            if ck in cache:assert cache[ck]==value
            cache[ck]=value
            counts['closed_episode_records']+=1;counts['cached_records' if r['evaluation_reused'] else 'executed_records']+=1
            counts['failure_records_retained']+=int(not r['success'])
        expected={(o,a,k,g) for o in cfg['eval']['orders'] for a in cfg['eval']['arms'] for k in range(3) for g in 'AB'}
        assert set(pred)==set(closed)==expected
        cell_values={}
        for key in sorted(expected):
            ep=defaultdict(list)
            for (eid,origin),r in sorted(pred[key].items()):ep[eid].append(float(r['E_gap']))
            assert len(ep)==len(closed[key])==60
            ev=mean(mean(z) for z in ep.values());sv=mean(float(r['success']) for r in closed[key].values());cell_values[key]=(ev,sv)
            o,a,k,g=key;cells_out.append({'unit_id':uid,'selected_run_id':u['run_id'],'group':u['group'],'seed':u['seed'],'order':o,'arm':a,'checkpoint':k,'eval_regime':g,'domain_role':'old' if g==o[0] else 'new','is_stationary_control':o in ['AAA','BBB'],'E_gap_m':ev,'success_rate':sv,'prediction_episodes':len(ep),'closed_episodes':len(closed[key]),'failure_episodes':sum(not r['success'] for r in closed[key].values())})
        for o in cfg['eval']['orders']:
            for k in range(3):
                for g in 'AB':
                    fk=(o,'fifo',k,g);rk=(o,'reservoir',k,g)
                    assert pred[fk].keys()==pred[rk].keys() and closed[fk].keys()==closed[rk].keys()
                    paired_ep=defaultdict(list)
                    for ident,x in sorted(pred[fk].items()):
                        y=pred[rk][ident];assert (x['H_valid'],x['history_valid'],x['mask_reason'])==(y['H_valid'],y['history_valid'],y['mask_reason'])
                        paired_ep[ident[0]].append(float(x['E_gap'])-float(y['E_gap']))
                    de=mean(mean(z) for z in paired_ep.values());ds=100*mean(float(closed[rk][eid]['success'])-float(closed[fk][eid]['success']) for eid in sorted(closed[fk]))
                    ref=effect_map[(u['group'],u['seed'],o,k,g)];near(de,ref['delta_E_m']);near(ds,ref['delta_S_pp'])
                    effects_out.append({'group':u['group'],'seed':u['seed'],'order':o,'checkpoint':k,'eval_regime':g,'delta_E_m':de,'delta_S_pp':ds})
                    if o in ['ABA','BAB'] and k==1 and g==o[0]:primary[u['group']][u['seed']][o]=(de,ds)
                    for a in cfg['eval']['arms']:
                        ak=(o,a,k,g);base=(o,a,0,g);assert pred[ak].keys()==pred[base].keys() and closed[ak].keys()==closed[base].keys()
                        ec=cell_values[ak][0]-cell_values[base][0];sd=100*(cell_values[base][1]-cell_values[ak][1])
                        ref=change_map[(u['group'],u['seed'],o,a,k,g)];near(ec,ref['E_change_from_M0_m']);near(sd,ref['S_drop_from_M0_pp'])
                        changes_out.append({'group':u['group'],'seed':u['seed'],'order':o,'arm':a,'checkpoint':k,'eval_regime':g,'E_change_from_M0_m':ec,'S_drop_from_M0_pp':sd})
        rec=defaultdict(lambda:defaultdict(dict))
        for r in rows(p/'recovery_origins.jsonl'):
            assert r['run_id']==u['run_id'];key=(r['order'],r['arm'],r['return_update'],r['eval_regime']);ident=(r['episode_id'],r['origin_step'])
            assert ident[1] not in rec[key][ident[0]];rec[key][ident[0]][ident[1]]=r['E_gap']
        assert set(rec)=={(o,a,k,o[0]) for o in cfg['eval']['orders'] for a in cfg['eval']['arms'] for k in [0,250,500,750,1000]}
        for key,eps in sorted(rec.items()):
            assert len(eps)==60;val=mean(mean(z.values()) for z in eps.values());o,a,k,g=key
            ref=recovery_map[(u['group'],u['seed'],o,a,k,g)];near(val,ref['E_gap'])
            recovery_out.append({'group':u['group'],'seed':u['seed'],'order':o,'arm':a,'return_update':k,'eval_regime':g,'E_gap':val})
        counts['cells']+=len(expected)
        print('independent raw-row PASS',uid,flush=True)
    expected_effects=sum(len(load(ROOT/target[uid]['config'])['eval']['orders'])*6 for uid in accepted)
    assert len(e['effects'])==len(effects_out)==expected_effects
    assert len(e['M0_changes'])==len(changes_out) and len(e['recovery'])==len(recovery_out)
    independent={};seed_rows=[]
    for group,seeds in primary.items():
        ids=sorted(seeds)
        if require_complete:assert ids==sorted(spec['design']['seeds'])
        for seed in ids:
            assert set(seeds[seed])=={'ABA','BAB'}
            seed_rows.append({'group':group,'seed':seed,'delta_E_m':mean(v[0] for v in seeds[seed].values()),'delta_S_pp':mean(v[1] for v in seeds[seed].values())})
        independent[group]={}
        for j,metric in enumerate(['delta_E_m','delta_S_pp']):
            vals=[mean(v[j] for v in seeds[seed].values()) for seed in ids];summary=ci(vals);reference=e['primary'][group][metric]
            for a,b in zip(summary['per_seed'],reference['per_seed']):near(a,b)
            near(summary['mean'],reference['mean']);assert summary['n_independent_seed_bundles']==reference['n_independent_seed_bundles']
            for a,b in zip(summary['CI95_seed_bundle_percentile'],reference['CI95_seed_bundle_percentile']):near(a,b)
            independent[group][metric]=summary
    # Independently verify the numbers actually rendered in RESULTS.md.
    rendered={}
    for line in (OUT/'RESULTS.md').read_text(encoding='utf-8').splitlines():
        col=[x.strip() for x in line.split('|')]
        if len(col)==7 and col[1] in independent:
            rendered[(col[1],col[2])]=(float(col[3]),json.loads(col[4]),int(col[5]))
    assert len(rendered)==2*len(independent)
    for group,d in independent.items():
        for metric,z in d.items():
            value,band,n=rendered[(group,metric)];near(value,float(f"{z['mean']:.6g}"),1e-12)
            for a,b in zip(band,z['CI95_seed_bundle_percentile']):near(a,b)
            assert n==z['n_independent_seed_bundles']
    attempts=load(AREA/'attempt_index.json');assert len(used)==len(set(used))==len(accepted)
    for a in attempts['units'].values():assert a['original_run_id'] not in used
    if require_complete:assert counts['cells']==720 and counts['closed_episode_records']==43200
    if require_complete:
        dump_table('per_seed_primary.csv',seed_rows);dump_table('per_order_effects.csv',effects_out)
        dump_table('absolute_cell_metrics.csv',cells_out)
        dump_table('M0_relative_retention.csv',[r for r in changes_out if r['eval_regime']==r['order'][0]])
        dump_table('new_domain_adaptation.csv',[r for r in changes_out if r['order'] in ['ABA','BAB'] and r['eval_regime']!=r['order'][0]])
        dump_table('stationary_controls.csv',[r for r in cells_out if r['order'] in ['AAA','BBB']])
    report={'status':'PASS' if require_complete else 'PARTIAL_AUDIT_PASS','checked_utc':now(),'accepted_units':len(accepted),'counts':dict(counts),'primary':independent,'selected_runs':used,'analysis_spec_hash':gate['analysis_spec_hash'],'checks':{'delta_E_FIFO_minus_Reservoir':True,'delta_S_100_Reservoir_minus_FIFO':True,'origin_episode_order_seed_equal_weights':True,'ABA_BAB_only_equal_weight_within_seed':True,'bootstrap_draws_10000_RNG90219':True,'paired_ids_and_masks_match':True,'cached_records_do_not_increase_seed_n':True,'interrupted_original_excluded':True,'driving_failures_retained_in_60_episode_denominators':True,'M0_changes_all_arms_all_cells_recomputed':True,'new_domain_and_stationary_controls_recomputed':True,'recovery_all_five_checkpoints_recomputed':True,'rendered_RESULTS_values_verified':True,'no_import_of_frozen_scientific_aggregation_functions':True},'scope':'Independent computation from stored raw origin/episode rows; no rerun of simulator or model. Per-origin E_gap checked against two gap MAEs; detailed future-step arrays are not stored in these rows. Existing unit validations supply checkpoint/mask provenance checks.','manuscript_protection':protect_check()}
    write(OUT/('INDEPENDENT_FINAL_VALIDATION.json' if require_complete else 'INDEPENDENT_PARTIAL_VALIDATION.json'),report)
    return report

if __name__=='__main__':audit('--partial' not in sys.argv)
