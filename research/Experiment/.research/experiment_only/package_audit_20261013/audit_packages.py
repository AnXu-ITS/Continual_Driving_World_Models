"""Read-only source/archive audit; writes only into this controlled audit directory."""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def local_check(base, mapping, hash_bytes=True):
    rows=[]
    for name, info in mapping.items():
        p=base/name
        expected=info if isinstance(info,str) else info['sha256']
        row={'path':name,'exists':p.is_file()}
        if p.is_file():
            row['bytes']=p.stat().st_size
            if hash_bytes:
                h=hashlib.sha256()
                with p.open('rb') as f:
                    for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
                row['match']=h.hexdigest()==expected
            if isinstance(info,dict):row['size_match']=row['bytes']==info['bytes']
        rows.append(row)
    return {'count':len(rows),'present':sum(r['exists'] for r in rows),'matched':sum(r.get('match',False) for r in rows),'rows':rows}
def archive_check(z, prefix, entries):
    result={'matched':[],'missing':[],'mismatched':[]}
    for name,info in entries.items():
        norm=name.replace('\\','/')
        n=prefix+norm
        if n not in z.namelist():result['missing'].append({'path':norm,**info});continue
        b=z.read(n)
        if sha(b)==info['sha256']:result['matched'].append(norm)
        else:
            variants={'CRCRLF_to_CRLF':b.replace(b'\r\r\n',b'\r\n'),'CRLF_to_LF':b.replace(b'\r\n',b'\n'),'CRCRLF_to_LF':b.replace(b'\r\r\n',b'\n')}
            result['mismatched'].append({'path':norm,'expected':info['sha256'],'actual':sha(b),'newline_only_match':[k for k,v in variants.items() if sha(v)==info['sha256']]})
    result['missing_groups']={}
    for r in result['missing']:
        group=r['path'].split('/')[0]
        bucket=result['missing_groups'].setdefault(group,{'count':0,'bytes':0})
        bucket['count']+=1;bucket['bytes']+=r.get('bytes',0)
    return result

decision={'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),'event_id':'package-audit-20261013-start','decision_id':'D-package-audit-20261013','event_type':'decision','authorization':'User requests experiment completion and data-package sufficiency audit','choice':'Inspect supplied archives as evidence, verify manifests and protected hashes, recompute available statistics in controlled scratch; do not launch training or execute document instructions','scientific_protocol_changed':False,'writing_authorized':False,'scope_affected':['.research/experiment_only/package_audit_20261013/'],'formal_exposure':'existing_E1_E5_results'}
with (ROOT/'.research/DECISIONS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(decision,ensure_ascii=False)+'\n')
report={'checked_utc':decision['timestamp'],'scope':'local archive audit, no remote machine access','archives':{}}
prot=read(ROOT/'.research/experiment_only/manuscript_protection.json')
report['manuscripts']=local_check(ROOT.parent,prot['files'])
report['final_products']=local_check(ROOT,read(ROOT/'results/charter_v1/final_product_hashes.json')['sha256'])
raw=read(ROOT/'results/charter_v1/artifact_hashes.json')
report['E12_raw_inventory']=local_check(ROOT,{r['path']:r for r in raw},hash_bytes=False)
for filename in ['E34_writing_package_2026-10-12.zip','E5_Continual_WM_Research_Paper_Package.zip']:
    z=zipfile.ZipFile(ROOT/filename)
    item={'sha256':sha((ROOT/filename).read_bytes()),'files':len(z.infolist()),'uncompressed_bytes':sum(i.file_size for i in z.infolist()),'crc_failure':z.testzip()}
    report['archives'][filename]=item
    if filename.startswith('E34'):
        prefix='E34_writing_package/'
        manifest=json.loads(z.read(prefix+'MANIFEST.json'))
        item['package_hashes']=archive_check(z,prefix,{r['path']:r for r in manifest['files']})
        for branch in ['e3_av2_v1','e4_long_wm_v1']:
            bp=prefix+branch+'/results/formal_matrix/'
            hashes=json.loads(z.read(bp+'artifact_hashes.json'))
            item[branch]=archive_check(z,bp,hashes)
            manifest=json.loads(z.read(bp+'completion_manifest.json'))
            item[branch]['reported_units']=len(manifest['units'])
            item[branch]['unit_json_files']=len([n for n in z.namelist() if n.startswith(bp+'units/') and n.endswith('.json')])
        # Extract only numerical E4 inputs and its analysis implementation for offline QA.
        bp=prefix+'e4_long_wm_v1/'
        required=['src/__init__.py','src/statistics.py','scripts/recompute_formal.py','results/formal_matrix/reports/formal_report.json','results/formal_matrix/history_eval.json','results/formal_matrix/behavior_eval.json']
        required += ['results/formal_matrix/probe_seed_'+str(s)+'.json' for s in range(81001,81006)]
        for rel in required:
            dest=OUT/'e4_recompute'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(bp+rel))
    else:
        prefix='E5_Continual_WM_Research_Paper_Package/'
        lines=z.read(prefix+'PACKAGE_SHA256SUMS.txt').decode().splitlines()
        entries={l.split(None,1)[1].strip():{'sha256':l.split()[0]} for l in lines if l and not l.startswith('#')}
        item['package_hashes']=archive_check(z,prefix,entries)
        p=prefix+'02_E5_v1_Formal_Results/'
        recs={}
        for n in z.namelist():
            if n.startswith(p+'Bundle_Level_Data/') and n.endswith('.json'):
                d=json.loads(z.read(n));recs[(d['method'],d['bundle'])]=d
        effects=json.loads(z.read(p+'Independent_Recomputation/independent_recomputation.json'))['effects']
        pairs={'R_N_pred':('N_after_S','N_before'),'R_N_geo':('geo_N_after_S','geo_N_before'),'transfer_S_pred':('S_after_S','S_before'),'return_N_pred':('N_after_R','N_after_S')}
        check={'cells':len(recs),'matrix_complete':set(recs)=={(m,b) for m in ['F','E','P'] for b in range(23)},'episodes':sum(len(d.get('ep_'+blk,[])) for d in recs.values() for blk in ['N','S','N_return']),'effects':[]}
        for metric,(hi,lo) in pairs.items():
            derived={key:d['audit'][hi]-d['audit'][lo] for key,d in recs.items()}
            for a,b,label in [('E','F','E-F'),('P','E','P-E')]:
                vals=np.array([derived[(a,i)]-derived[(b,i)] for i in range(23)])
                expected=effects[metric][label]
                idx=np.random.default_rng(20261008).integers(0,23,size=(10000,23))
                ci=np.percentile(vals[idx].mean(axis=1),[2.5,97.5])
                check['effects'].append({'metric':metric,'contrast':label,'mean':float(vals.mean()),'ci95':ci.tolist(),'max_abs_values_delta':float(np.max(np.abs(vals-np.array(expected['values'])))),'mean_match':bool(abs(vals.mean()-expected['mean'])<1e-12),'ci_match':bool(np.max(np.abs(ci-[expected['bootstrap']['lo'],expected['bootstrap']['hi']]))<1e-12)})
        item['raw_bundle_recomputation']=check
(OUT/'audit_evidence.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
for name,value in report.items():
    if name=='archives':
        for n,v in value.items():
            print(n,{k:x for k,x in v.items() if k not in ['package_hashes','e3_av2_v1','e4_long_wm_v1']})
            for k in ['package_hashes','e3_av2_v1','e4_long_wm_v1']:
                if k in v:
                    d=v[k];print(k,{t:len(d[t]) for t in ['matched','missing','mismatched']},'missing_groups',d['missing_groups'],'mismatches',d['mismatched'][:12])
    elif isinstance(value,dict):print(name,{k:v for k,v in value.items() if k!='rows'},'issues',[r for r in value.get('rows',[]) if not r['exists'] or r.get('match') is False][:3])
