"""ID-aligned paired inference; independent unit = seed bundle, never an origin."""
from collections import defaultdict
import json
import numpy as np

def keyed(rows, fields):
    out={}
    for r in rows:
        key=tuple(r[f] for f in fields)
        if key in out: raise ValueError(f'duplicate observation: {key}')
        out[key]=r
    return out

def paired(a,b,metric,origin=False):
    fields=['episode_id']+(['origin_step'] if origin else [])
    a,b=keyed(a,fields),keyed(b,fields)
    if not a or a.keys()!=b.keys(): raise ValueError('missing paired IDs; incomplete analysis, no imputation')
    per=defaultdict(list); discord={'a_only_success':0,'b_only_success':0,'both_success':0,'both_failure':0}
    for key in sorted(a):
        x,y=a[key],b[key]
        if origin and any(x.get(k)!=y.get(k) for k in ('H_valid','history_valid','mask_reason')):
            raise ValueError('paired masks differ')
        if not np.isfinite(float(x[metric])) or not np.isfinite(float(y[metric])): raise ValueError('nonfinite outcome')
        per[key[0]].append(float(x[metric])-float(y[metric]))
        if metric=='success':
            name='both_success' if x[metric] and y[metric] else 'a_only_success' if x[metric] else 'b_only_success' if y[metric] else 'both_failure'
            discord[name]+=1
    return {'mean':float(np.mean([np.mean(v) for v in per.values()])), 'n_episodes':len(per),'n_origins':len(a) if origin else None,'discordance':discord if metric=='success' else None}

def interval(values):
    values=np.asarray(values,dtype=float)
    if not len(values): raise ValueError('empty seed bundle')
    ci=None
    if len(values)>=2:
        rng=np.random.default_rng(90219)
        draws=values[rng.integers(0,len(values),(10000,len(values)))].mean(axis=1)
        ci=np.quantile(draws,[.025,.975]).tolist()
    return {'mean':float(values.mean()),'CI95_seed_bundle_percentile':ci,'n_independent_seed_bundles':len(values),'per_seed':values.tolist()}

def analyze(path):
    def read(name): return [json.loads(s) for s in (path/(name+'.jsonl')).read_text(encoding='utf-8').splitlines()]
    pred,closed=read('predictive_origins'),read('closed_loop_episodes')
    def cell(rows,seed,order,arm,k,regime):
        return [r for r in rows if (r['seed'],r['order'],r['arm'],r['checkpoint'],r['eval_regime'])==(seed,order,arm,k,regime)]
    combos=sorted({(r['seed'],r['order']) for r in pred}); effects=[];changes=[]
    for seed,order in combos:
        old=order[0]
        for regime in ('A','B'):
            for k in (0,1,2):
                f=cell(pred,seed,order,'fifo',k,regime);r=cell(pred,seed,order,'reservoir',k,regime)
                pe=paired(f,r,'E_gap',True)
                ps=paired(cell(closed,seed,order,'reservoir',k,regime),cell(closed,seed,order,'fifo',k,regime),'success')
                effects.append({'seed':seed,'order':order,'checkpoint':k,'eval_regime':regime,'old_regime':old,'delta_E_m':pe['mean'],'delta_S_pp':100*ps['mean'],'prediction_n_episodes':pe['n_episodes'],'closed_n_episodes':ps['n_episodes'],'success_discordance_reservoir_vs_fifo':ps['discordance']})
                for arm in sorted({x['arm'] for x in pred if x['seed']==seed and x['order']==order}):
                    e=paired(cell(pred,seed,order,arm,k,regime),cell(pred,seed,order,arm,0,regime),'E_gap',True)
                    s=paired(cell(closed,seed,order,arm,0,regime),cell(closed,seed,order,arm,k,regime),'success')
                    changes.append({'seed':seed,'order':order,'arm':arm,'checkpoint':k,'eval_regime':regime,'E_change_from_M0_m':e['mean'],'S_drop_from_M0_pp':100*s['mean']})
    primary=[r for r in effects if r['order'] in ('ABA','BAB') and r['checkpoint']==1 and r['eval_regime']==r['old_regime']]
    bundles=defaultdict(list)
    for r in primary: bundles[r['seed']].append(r)
    if any({r['order'] for r in rs}!={'ABA','BAB'} for rs in bundles.values()): raise ValueError('incomplete order bundle')
    summary={m:interval([np.mean([r[m] for r in bundles[s]]) for s in sorted(bundles)]) for m in ('delta_E_m','delta_S_pp')}
    return {'status':'COMPLETE','target':'joint training/data/panel seed-bundle variability; shared methods/orders/checkpoints kept paired','weights':'origins within episode -> episodes -> ABA/BAB -> seeds, equal at each level','primary':summary,'seed_order_regime_checkpoint_effects':effects,'M0_changes':changes,'limitation':'five-seed intervals are descriptive and imprecise; no equivalence or significance-driven extension'}
