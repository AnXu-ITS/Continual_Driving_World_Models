import pathlib,json,hashlib,zipfile,sys,shutil
sys.stdout.reconfigure(encoding='utf-8')
OUT=pathlib.Path(__file__).resolve().parent
ROOT=OUT.parents[2]
PKG=OUT/'E34_E3_E4_material_2026-10-13'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
results={}
manifest=read(PKG/'MANIFEST_FINAL.json')
issues=[]
for r in manifest['files']:
 p=PKG/r['path']
 if not p.is_file() or sha(p.read_bytes())!=r['sha256']:issues.append(r['path'])
results['E34_package']={'checked':len(manifest['files']),'issues':issues}
old=zipfile.ZipFile(ROOT/'E34_writing_package_2026-10-12.zip')
for br,folder in [('e3_av2_v1','01_P0_E3_formal'),('e4_long_wm_v1','02_E4_formal')]:
 base=PKG/folder/'results/formal_matrix'
 original=json.loads(old.read('E34_writing_package/'+br+'/results/formal_matrix/artifact_hashes.json'))
 matched=[];missing=[];mismatch=[];old_package_diffs=[]
 for n,info in original.items():
  q=base/n.replace('\\','/')
  if not q.is_file():missing.append(n);continue
  h=sha(q.read_bytes())
  (matched if h==info['sha256'] else mismatch).append(n)
  on='E34_writing_package/'+br+'/results/formal_matrix/'+n.replace('\\','/')
  if on in old.namelist() and sha(old.read(on))!=h:old_package_diffs.append(n)
 results[br]={'matched_original_run_hashes':len(matched),'missing':missing,'mismatches':mismatch,'changed_from_previous_package':old_package_diffs}
results['E3_parquet_hashes']={}
for n,expect in [('data/splits_formal/splits/split_manifest.parquet','5800a3b470434df5d587772f031a0ecd05cd3a9395dc976312be85c958dd71eb'),('data/inventory_hashed/inventory/scenario_inventory.parquet','6f50da312e7682e46486670e3d3e90497d70920c6ff58d2347175e33d3566368')]:
 results['E3_parquet_hashes'][n]=sha((PKG/'01_P0_E3_formal'/n).read_bytes())==expect
supp=zipfile.ZipFile(ROOT/'E5_Supplement_Audit_Response.zip');main=zipfile.ZipFile(ROOT/'E5_Continual_WM_Research_Paper_Package.zip')
lines=supp.read('E5_Supplement/SUPPLEMENT_SHA256SUMS.txt').decode().splitlines();bad=[];count=0
for l in lines:
 if not l or l.startswith('#'):continue
 h,n=l.split(None,1);n=n.strip();count+=1
 if sha(supp.read('E5_Supplement/'+n))!=h:bad.append(n)
results['E5_supplement']={'checked':count,'issues':bad,'crc_failure':supp.testzip()}
prefix='E5_Continual_WM_Research_Paper_Package/'
cells=[json.loads(main.read(n)) for n in main.namelist() if '/Bundle_Level_Data/formal1_' in n]
check={'cells':len(cells),'protocols':sorted(set(d['protocol'] for d in cells)),'checkpoint_paths':sorted(set(d['base_ckpt'] for d in cells)),'checkpoint_prefixes':sorted(set(d['base_sha256_prefix'] for d in cells))}
bp=prefix+'02_E5_v1_Formal_Results/Raw_Metrics/bundles/'
check['base_full_sha256']=sha(main.read(bp+'bundle0/wm_base.pt'))
check['panel_hashes']={name:sorted(set(sha(main.read(bp+'bundle'+str(i)+'/'+name)) for i in range(5))) for name in ['audit_panel.npz','audit_panel_S.npz']}
check['source_matches_main']={}
for n in supp.namelist():
 if '/execution_source/' in n:
  target=prefix+'05_Source_Code/E5_v1_Frozen_Source/'+pathlib.PurePosixPath(n).name
  check['source_matches_main'][pathlib.PurePosixPath(n).name]=supp.read(n)==main.read(target)
results['E5_identity']=check
for n in ['formal1_identity_map.json','asset_hash_index.json']:
 name=next(k for k in supp.namelist() if k.endswith('/'+n));(OUT/n).write_bytes(supp.read(name))
# Numerical E3-only workspace; preserved supplement remains untouched.
runtime=OUT/'e3_recompute'
for n in old.namelist():
 pref='E34_writing_package/e3_av2_v1/'
 if n.startswith(pref) and (n[len(pref):].startswith('src/') and n.endswith('.py') or n[len(pref):]=='scripts/recompute_formal.py'):
  dest=runtime/n[len(pref):];dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(old.read(n))
base=runtime/'results/formal_matrix';(base/'units').mkdir(parents=True,exist_ok=True);(base/'reports').mkdir(exist_ok=True)
original=PKG/'01_P0_E3_formal/results/formal_matrix'
for p in (original/'units').glob('*.csv'):shutil.copy2(p,base/'units'/p.name)
shutil.copy2(original/'reports/formal_report.json',base/'reports/formal_report.json')
results['manuscripts']={'checked':11,'all_match':all(sha((ROOT.parent/n).read_bytes())==h for n,h in read(ROOT/'.research/experiment_only/manuscript_protection.json')['files'].items())}
(OUT/'supplement_verification.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
for k,v in results.items():
 if isinstance(v,dict) and 'missing' in v:v={**v,'missing':len(v['missing'])}
 print(k,json.dumps(v,ensure_ascii=False))
