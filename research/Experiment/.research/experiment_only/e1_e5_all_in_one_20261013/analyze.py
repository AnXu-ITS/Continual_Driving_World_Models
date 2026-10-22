"""Read-only analysis of delivered E1-E5 evidence. New contrasts are exploratory."""
import csv, json, pathlib, zipfile, collections, hashlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent
B = ROOT.parents[2]
S = B/'.research/experiment_only/supplement_audit_20261013/E34_E3_E4_material_2026-10-13'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p): return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def mean(x): return float(np.mean(list(x)))
def sensitivity(a):
    a=np.array(list(a),float); loo=[float(np.delete(a,i).mean()) for i in range(len(a))]
    return dict(mean=float(a.mean()),n=len(a),positive=int((a>0).sum()),negative=int((a<0).sum()),zero=int((a==0).sum()),leave_one_out_range=[min(loo),max(loo)],values=a.tolist())
def boot(a,seed=90219):
    a=np.array(a,float);r=np.random.default_rng(seed);v=a[r.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
    return np.quantile(v,[.025,.975]).tolist()
T=B/'results/charter_v1/tables'; out={}; e12=[]
for r in rows(T/'primary_intervals.csv'):
    a=json.loads(r['per_seed']); ci=json.loads(r['CI95_seed_bundle_percentile']); rec=sensitivity(a)
    rec.update(group=r['group'],metric=r['metric'],ci=ci,recomputed_ci=boot(a),ci_max_abs_error=float(np.max(np.abs(np.array(ci)-boot(a)))))
    e12.append(rec)
out['E12_primary']=e12
out['E2_exploratory_paired_budget_difference']=[]
for metric in ['delta_E_m','delta_S_pp']:
    a=next(r['values'] for r in e12 if r['group']=='E2small' and r['metric']==metric)
    c=next(r['values'] for r in e12 if r['group']=='E2large' and r['metric']==metric)
    d=np.array(a)-c; rec=sensitivity(d);rec.update(metric=metric,contrast='250000 minus 4000000 bytes',ci_unadjusted_exploratory=boot(d))
    out['E2_exploratory_paired_budget_difference'].append(rec)
ledger=rows(T/'buffer_ledger.csv');out['E12_buffer_M1']=[]
for g in ['E1','E2small','E2large']:
 for arm in ['fifo','reservoir']:
    rr=[r for r in ledger if r['group']==g and r['arm']==arm and r['order'] in ['ABA','BAB'] and r['checkpoint']=='1']
    out['E12_buffer_M1'].append(dict(group=g,arm=arm,n=len(rr),slots=sorted({int(r['buffer_slots']) for r in rr}),old_domain_fraction_mean=mean(json.loads(r['source_phase_distribution']).get(r['order'][0],0)/int(r['buffer_slots']) for r in rr),capacity_active=sum(r['capacity_constraint_active']=='True' for r in rr)))
rec=rows(T/'recovery_curves.csv');out['E12_recovery']=[]
for g in ['E1','E2small','E2large']:
 for arm in sorted({r['arm'] for r in rec if r['group']==g}):
    for u in [0,1000]:
     rr=[r for r in rec if r['group']==g and r['arm']==arm and int(r['return_update'])==u and r['eval_regime']==r['order'][0] and r['order'] in ['ABA','BAB']]
     out['E12_recovery'].append(dict(group=g,arm=arm,update=u,n=len(rr),E_gap=mean(float(r['E_gap']) for r in rr)))
E3=S/'01_P0_E3_formal/results/formal_matrix'; p=read(E3/'reports/primary_contrast.json');out['E3_primary']=p;out['E3_sensitivity']=sensitivity(p['per_seed'].values())
# Numeric tensors are loaded with pickle disabled. Compare distributions, not object scenario IDs.
checks=[]
for unit in sorted((E3/'raw_predictions').iterdir()):
    by=collections.defaultdict(list)
    for r in rows(E3/'units'/f'{unit.name}.csv'):by[(r['checkpoint'],r['method'])].append(r)
    for f in sorted(unit.glob('*.npz')):
        checkpoint,method=f.stem.split('_',1); rr=by[(checkpoint,method)]
        with np.load(f,allow_pickle=False) as z:
            pred=z['predictions'].astype(float);gt=z['gt'].astype(float);mask=z['valid']
        dist=np.linalg.norm(pred-gt,axis=-1);ade=np.where(mask,dist,0).sum(axis=1)/mask.sum(axis=1);fde=dist[:,-1]
        assert mask[:,-1].all() and len(rr)==len(ade)
        checks.append(dict(file=str(f.relative_to(E3)),n=len(rr),ADE_sorted_max_abs_error=float(np.max(np.abs(np.sort(ade)-np.sort([float(r['ADE_m']) for r in rr])))),FDE_sorted_max_abs_error=float(np.max(np.abs(np.sort(fde)-np.sort([float(r['FDE_m']) for r in rr]))))))
out['E3_tensor_verification']={'files':len(checks),'rows':sum(r['n'] for r in checks),'max_ADE_error':max(r['ADE_sorted_max_abs_error'] for r in checks),'max_FDE_error':max(r['FDE_sorted_max_abs_error'] for r in checks),'scope':'Per-cell sorted numeric error distributions; does not independently verify scenario ID alignment','checks':checks}
E4=S/'02_E4_formal/results/formal_matrix'; probe=[]
for f in sorted(E4.glob('probe_seed_*.json')):probe.extend(read(f)['rows'])
curves=collections.defaultdict(list)
for r in probe:curves[(r['seed'],r['order'],r['method'],r['age'],r['probe'])].append(r)
aulc={}
for k,rr in curves.items():
 rr=sorted(rr,key=lambda r:r['update_index']);x=np.array([r['update_index'] for r in rr]);y=np.array([r['E_gap'] for r in rr]);assert x.tolist()==[0,50,100,250,500]
 aulc[k]=float(np.sum((y[1:]+y[:-1])/2*np.diff(x))/500)
seeds=sorted({r['seed'] for r in probe});ages=sorted({r['age'] for r in probe});methods=sorted({r['method'] for r in probe});orders=sorted({r['order'] for r in probe})
assert len(curves)==len(seeds)*len(ages)*len(methods)*len(orders)*2
dp=[]
for seed in seeds:
    dp.append(mean((aulc[seed,o,'Reservoir',20,p]-aulc[seed,o,'Reservoir',4,p])-(aulc[seed,o,'ReservoirCBPInspired',20,p]-aulc[seed,o,'ReservoirCBPInspired',4,p]) for o in ['O1','O2'] for p in ['P1','P2']))
out['E4_executed_primary']=dict(sensitivity(dp),ci=boot(dp,91401),baseline=4,final=20,probe_ages=ages,orders=orders,curves=len(curves),raw_rows=len(probe),age0_present=0 in ages)
out['E4_endpoint_decomposition']=[]
for m in methods:
 for age in [4,20]:
  keys=[k for k in curves if k[1] in ['O1','O2'] and k[2]==m and k[3]==age]
  e0=mean(next(r['E_gap'] for r in curves[k] if r['update_index']==0) for k in keys)
  eu=mean(next(r['E_gap'] for r in curves[k] if r['update_index']==500) for k in keys)
  out['E4_endpoint_decomposition'].append(dict(method=m,age=age,E0=e0,EU=eu,improvement=e0-eu,C=mean(aulc[k] for k in keys),n_curves=len(keys)))
out['E4_decomposition']=[]
for oset,label in [(['O1','O2'],'main'),(['A20'],'stationary')]:
 for m in methods:
  vals={a:mean(v for (s,o,mm,aa,p),v in aulc.items() if o in oset and mm==m and aa==a) for a in [4,20]}
  out['E4_decomposition'].append(dict(scope=label,method=m,C4=vals[4],C20=vals[20],D20minus4=vals[20]-vals[4]))
behavior=read(E4/'behavior_eval.json');out['E4_behavior']=[]
history=read(E4/'history_eval.json');out['E4_history_scopes']=[]
for label,scope in [('main',['O1','O2']),('stationary',['A20']),('all',['O1','O2','A20'])]:
 for m in methods:
  rr=[r for r in history if r['method']==m and r['age']==20 and r['order'] in scope]
  out['E4_history_scopes'].append(dict(scope=label,method=m,n=len(rr),E_gap=mean(r['E_gap'] for r in rr),per_mechanism={c:mean(r['per_mechanism'][c] for r in rr) for c in ['A','B','C','D']}))
out['E4_behavior_all_orders']=[]
for m in methods:
 rr=[r for r in behavior if r['method']==m and r['age']==20]
 out['E4_behavior_all_orders'].append(dict(method=m,n=len(rr),B=mean(r['per_mechanism']['B']['success_ratio'] for r in rr)))
for m in methods:
 rr=[r for r in behavior if r['method']==m and r['age']==20 and r['order'] in ['O1','O2']]
 out['E4_behavior'].append(dict(method=m,cells=len(rr),per_cell_denominators=sorted({r['per_mechanism']['B']['n_total'] for r in rr}),primary=mean(r['primary_pooled']['success_ratio'] for r in rr),B_equal_cell=mean(r['per_mechanism']['B']['success_ratio'] for r in rr),B_total=sum(r['per_mechanism']['B']['n_total'] for r in rr),B_merged=sum(r['per_mechanism']['B']['n_merged'] for r in rr),mixture=mean(r['pooled_all_mechanisms_mixture']['success_ratio'] for r in rr)))
with zipfile.ZipFile(B/'E5_Continual_WM_Research_Paper_Package.zip') as z:
 prefix='E5_Continual_WM_Research_Paper_Package/02_E5_v1_Formal_Results/'
 cells={(m,i):json.loads(z.read(prefix+f'Bundle_Level_Data/formal1_{m}_bundle{i:02d}.json')) for m in ['F','E','P'] for i in range(23)}
 metrics={'R_N_pred':('N_after_S','N_before'),'return_N_pred':('N_after_R','N_after_S'),'transfer_S_pred':('S_after_S','S_before'),'R_N_geo':('geo_N_after_S','geo_N_before')}
 out['E5_derived']={}
 for metric,(a,b) in metrics.items():
  vals=[(cells['P',i]['audit'][a]-cells['P',i]['audit'][b])-(cells['E',i]['audit'][a]-cells['E',i]['audit'][b]) for i in range(23)]
  out['E5_derived'][metric]=sensitivity(vals)
 out['E5_base_paths']=sorted({r['base_ckpt'] for r in cells.values()})
 online=[]; online_s=[]; online_s_first=[]
 for i in range(23):
  v=json.loads(z.read(prefix+f'Raw_Metrics/formal1_probe/probe_E_bundle{i:02d}.json'))
  online.append(mean(e['online_pred_err_delta'] for e in v['ep_N']))
  online_s.append(mean(e['online_pred_err_delta'] for e in v['ep_S']))
  online_s_first.append(v['ep_S'][0]['online_pred_err_delta'])
 out['E5_online_N_probe']=sensitivity(online)
 out['E5_online_S_all12_exploratory']=dict(sensitivity(online_s),ci_unadjusted=boot(online_s,20261008))
 out['E5_online_S_first_episode_reported']=dict(sensitivity(online_s_first),ci=boot(online_s_first,20261008))
out['protected_files_unchanged_from_start']={k:hashlib.sha256((B.parent/k).read_bytes()).hexdigest()==v for k,v in read(ROOT/'protection_before.json').items()}
(ROOT/'analysis_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k not in ['E3_primary','E12_recovery','E3_tensor_verification']},ensure_ascii=True,indent=2))
print('E3 tensors',out['E3_tensor_verification']['files'],out['E3_tensor_verification']['max_ADE_error'],out['E3_tensor_verification']['max_FDE_error'])
