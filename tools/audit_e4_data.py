"""Read-only E4 data/provenance audit. Does not import or execute legacy training code."""
from pathlib import Path
import json, hashlib, math, itertools, collections
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=next((ROOT/'research/Experiment/.research/experiment_only').rglob('E34_E3_E4_material_2026-10-13'))
FORMAL=BASE/'02_E4_formal/results/formal_matrix'
OUT=ROOT/'project_admin/e4_audit_20261014'
FIELDS=('seed','order','method','age','probe','update_index')
SEEDS=list(range(81001,81006));ORDERS=['O1','O2','A20']
METHODS=['Frozen','Sequential','Reservoir','DualMemoryInspired','ReservoirCBPInspired']
AGES=[0,4,8,12,20];UPDATES=[0,50,100,250,500]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def key(r):return tuple(r[k] for k in FIELDS)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 sources=list(FORMAL.glob('probe_seed_*.json'))
 rows=[r for p in sources for r in read(p)['rows']]
 count=collections.Counter(key(r) for r in rows);bykey={key(r):r for r in rows}
 expected=set(itertools.product(SEEDS,ORDERS,METHODS,AGES,['P1','P2'],UPDATES))
 observed=set(count);missing=sorted(expected-observed)
 curves=collections.defaultdict(list)
 for r in rows:curves[key(r)[:-1]].append(r)
 badgrid=[];aulc={}
 for k,rs in curves.items():
  rs.sort(key=lambda r:r['update_index']);u=[r['update_index'] for r in rs];v=[r['E_gap'] for r in rs]
  if u!=UPDATES:badgrid.append(list(k));continue
  aulc[k]=sum((v[i]+v[i+1])*.5*(u[i+1]-u[i]) for i in range(4))/500
 bundles={}
 for seed in SEEDS:
  diffs=[]
  for order,probe in itertools.product(['O1','O2'],['P1','P2']):
   dr=aulc[(seed,order,'Reservoir',20,probe)]-aulc[(seed,order,'Reservoir',4,probe)]
   dc=aulc[(seed,order,'ReservoirCBPInspired',20,probe)]-aulc[(seed,order,'ReservoirCBPInspired',4,probe)]
   diffs.append(dr-dc)
  bundles[seed]=sum(diffs)/len(diffs)
 values=np.array(list(bundles.values()));rng=np.random.default_rng(91401)
 boot=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
 rec=BASE/'03_P1_delivery_provenance/recovered_evidence/e4_probe_recovery'
 original=read(rec/'probe_backups/probe_seed_81001_20260928_real_400rows.json')['rows']
 staged=[]
 for p in (rec/'probe_recovery_staging').glob('seed_*_rows.json'):
  obj=read(p);staged.extend(obj['rows'] if isinstance(obj,dict) else obj)
 evidence=original+staged;ekeys={key(r) for r in evidence}
 conflicts=[list(key(r)) for r in evidence if key(r) in bykey and r!=bykey[key(r)]]
 fixture=read(rec/'probe_backups/probe_seed_81001_20260928_fixture_copy.json')['rows']
 realkeys={key(r) for r in original};fixture_only=[r for r in fixture if key(r) not in realkeys]
 fixture_only_matches=[list(key(r)) for r in fixture_only if key(r) in bykey and r==bykey[key(r)]]
 required=['adapt_data_hash','eval_data_hash','optimizer_origin','main_state_hash_before','main_state_hash_after']
 omitted={f:sum(f not in r for r in rows) for f in required}
 units=[read(p) for p in (FORMAL/'units').glob('*.json')]
 unitmap={(u['seed'],u['order']):u for u in units}
 timing=[]
 for u in units:
  for block in u['per_block']:
   age=int(block['block'])
   if age not in u['checkpoint_ages']:continue
   expected_updates=age*u['transitions_per_block']//u['trigger_every']*u['updates_per_trigger']
   actual=block['valid_updates']['Reservoir']
   timing.append({'unit':u['unit'],'age_label':age,'expected_block_end_updates':expected_updates,'logged_updates':actual,'shortfall':expected_updates-actual,'inferred_main_transitions':actual//u['updates_per_trigger']*u['trigger_every']})
 statehash_mismatches=[]
 for r in rows:
  u=unitmap[(r['seed'],r['order'])];h=u['checkpoint_hashes'][str(r['age'])][r['method']]
  if r['cell_state_hash']!=h:statehash_mismatches.append({**dict(zip(FIELDS,key(r))),'row_hash':r['cell_state_hash'],'unit_hash':h})
 idx=read(BASE/'CHECKPOINT_INDEX.json')['e4']
 sizes={x['bytes'] for x in idx['entries']}
 candidates=[p for p in ROOT.rglob('*.pt') if p.stat().st_size in sizes]
 found={sha(p):str(p.relative_to(ROOT)) for p in candidates}
 matched=[e['path'] for e in idx['entries'] if e['sha256'] in found]
 manifests={}
 for p in (BASE/'02_E4_formal/data_manifests').glob('*.jsonl'):
  records=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
  manifests[p.name]={'rows':len(records),'scales':dict(collections.Counter(r.get('scale','MISSING') for r in records))}
 history=read(FORMAL/'history_eval.json');behavior=read(FORMAL/'behavior_eval.json')
 primary=[r for r in behavior if r['order'] in ['O1','O2'] and r['age']==20]
 ceiling={m:[r['primary_pooled']['success_ratio'] for r in primary if r['method']==m] for m in METHODS}
 freeze=read(BASE/'02_E4_formal/protocol/PROTOCOL_FREEZE.json')
 report={
  'date':'2026-10-14','scope':'local supplied records and static source audit; no training or remote access',
  'probe_rows':len(rows),'unique_curve_count':len(curves),'seeds':sorted({r['seed'] for r in rows}),
  'observed_ages':sorted({r['age'] for r in rows}),'duplicate_keys':[list(k) for k,n in count.items() if n>1],
  'nonfinite_or_negative_errors':sum(not math.isfinite(r['E_gap']) or r['E_gap']<0 for r in rows),
  'incomplete_update_grids':badgrid,'expected_rows_full_age_grid':len(expected),'missing_rows':len(missing),
  'missing_ages':sorted({k[3] for k in missing}),'unexpected_keys':[list(k) for k in observed-expected],
  'executed_20_minus_4':{'per_seed':bundles,'mean':float(values.mean()),'bootstrap_95':np.quantile(boot,[.025,.975]).tolist(),'n_seeds':5},
  'original_backup_rows':len(original),'staging_rows':len(staged),'untraced_final_rows':len(observed-ekeys),
  'backup_staging_field_conflicts':conflicts,'fixture_only_rows':len(fixture_only),'fixture_only_exact_matches_in_final':fixture_only_matches,
  'missing_provenance_fields':omitted,'probe_vs_unit_state_hash_mismatch_rows':len(statehash_mismatches),
  'probe_vs_unit_state_hash_mismatch_note':'String comparison only. A different hash construction must be evidenced; mismatch alone is not proof of altered weights.',
  'formal_manifests':manifests,'checkpoint_index_entries':len(idx['entries']),'checkpoint_bytes':idx['total_bytes'],
  'checkpoint_payload_local_matches':len(matched),'checkpoint_age0_index_entries':sum('/age0.pt' in e['path'] for e in idx['entries']),
  'unit_checkpoint_age_sets':sorted({tuple(u['checkpoint_ages']) for u in units}),
  'checkpoint_timing_checked':len(timing),'checkpoint_timing_wrong':sum(x['shortfall']!=0 for x in timing),
  'checkpoint_timing_examples':timing[:4],
  'frozen_analysis_probe_ages':freeze['analysis_spec']['probe_ages'],
  'frozen_source_includes_formal_driver':'scripts/run_formal.py' in freeze['source_hash']['files'],
  'history_rows':len(history),'behavior_rows':len(behavior),'age20_primary_ACD_success':ceiling,
  'data_contamination_proven':False,'formal_acceptance':'NOT_ACCEPTED',
  'reason':'Checkpoints are saved after the first packet of the labelled block, not its end; missing baseline, conflicting protocol grids, incomplete formal-data provenance and missing local checkpoints. Descriptive comparisons of the delivered states can be reproduced but are not the planned age endpoints.'}
 (OUT/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'missing_expected_rows.json').write_text(json.dumps(missing,indent=2),encoding='utf-8')
 (OUT/'state_hash_crosscheck.json').write_text(json.dumps(statehash_mismatches,indent=2),encoding='utf-8')
 (OUT/'checkpoint_timing.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
 manifest={str(p.relative_to(ROOT)):sha(p) for p in sources+[BASE/'02_E4_formal/protocol/PROTOCOL_FREEZE.json',BASE/'CHECKPOINT_INDEX.json']}
 (OUT/'input_hashes.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in report.items() if k not in ['age20_primary_ACD_success','backup_staging_field_conflicts','fixture_only_exact_matches_in_final']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
