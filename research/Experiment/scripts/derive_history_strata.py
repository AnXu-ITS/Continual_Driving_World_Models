"""Reuse raw independent diagnostic trajectories; no new simulator feasibility gate."""
import json,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.run_io import digest

def derive(source):
    groups=defaultdict(lambda:defaultdict(dict))
    for line in (source/'trajectories.jsonl').read_text(encoding='utf-8').splitlines():
        r=json.loads(line);groups[digest(r['init'])][r['regime']][r['step']]=r
    result=[]
    for pair,regs in groups.items():
        for origin in sorted(set(regs['A'])|set(regs['B'])):
            start=max(0,origin-10);keys=list(range(start,origin+1))
            full=origin>=10 and all(k in regs[r] for r in ('A','B') for k in keys)
            past=None;action=None;future=None
            if full:
                past=max(abs(np.array(regs['A'][k]['obs'])-np.array(regs['B'][k]['obs'])).max() for k in keys)
                action=max(abs(regs['A'][k]['action']-regs['B'][k]['action']) for k in range(start,origin))
            label='unpaired_or_insufficient' if not full else 'matched_history' if max(past,action)<=1e-6 else 'diverged_history'
            available=[k for k in range(origin,origin+15) if all(k in regs[r] for r in ('A','B'))]
            if available:
                future=max(abs(np.array(regs['A'][k]['next_obs'])[[3,5]]-np.array(regs['B'][k]['next_obs'])[[3,5]]).max() for k in available)
            result.append(dict(pair_id=pair,origin_step=origin,stratum=label,history_max_abs_difference=None if past is None else float(past),action_max_abs_difference=action,mask='all_valid' if full else 'insufficient_or_unpaired',hidden_initialization='zero at history start',context='common dt=.2, geometry, action interface; regime label unavailable to model',future_gap_max_difference_m=None if future is None else float(future),future_valid_steps=len(available)))
    return result

if __name__=='__main__':
    source=ROOT/'runs/dev_history_ambiguity_20260918';out=ROOT/'.research/history_strata';out.mkdir(exist_ok=True)
    rows=derive(source)
    (out/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    report=dict(source=str(source.relative_to(ROOT)),input_sha256=__import__('hashlib').sha256((source/'trajectories.jsonl').read_bytes()).hexdigest(),counts=dict(Counter(r['stratum'] for r in rows)),tolerance=1e-6,history_required=10,primary_exclusions=0,scope='independent development diagnostic; overlapping origins not independent n; future outcome never input')
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(report)
