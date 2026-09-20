"""Read-only project inventory; writes only audit outputs beside this script."""
from pathlib import Path
from collections import Counter
import csv, json, re, hashlib
import openpyxl

OUT = Path(__file__).resolve().parent
SUPPORT = OUT/'support'
SUPPORT.mkdir(exist_ok=True)
PROJECT = OUT.parents[1]
ROOT = PROJECT.parent
def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def counts(records, key):
    return dict(Counter(r.get(key, '') for r in records))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

ledger = rows(PROJECT/'evidence/evidence_ledger.csv')
papers = rows(ROOT/'library/database/papers.csv')
summary = {'scope':'local structural audit, not independent full reading of 134 papers',
           'ledger_rows':len(ledger), 'ledger_counts':{k:counts(ledger,k) for k in ['category','grade','claim_tier','verification']},
           'library_rows':len(papers), 'library_counts':{k:counts(papers,k) for k in ['relevance_score','download_status','search_query_source']}}
summary['library_empty_abstract'] = sum(not p['abstract'].strip() for p in papers)
summary['library_high_score_empty_abstract'] = sum(not p['abstract'].strip() and int(p['relevance_score'] or 0)>=4 for p in papers)
summary['library_pdf_files'] = len(list((ROOT/'library/library/pdf').glob('*.pdf')))
summary['source_files'] = len(list((PROJECT/'evidence/_md').glob('*.md')))
summary['notes_files'] = len([p for p in (PROJECT/'evidence').glob('*.md') if re.fullmatch(r'[A-D]\d+',p.stem)])
summary['workbooks'] = {}
for rel in ['Survey_paper/Selected_Papers_Survey_v2.xlsx','process/Selected_Papers_Survey.xlsx','process/TIV_WM_Literature_Coverage_Audit.xlsx']:
    wb=openpyxl.load_workbook(PROJECT/rel, read_only=True, data_only=True)
    sheets={}
    for ws in wb:
        vals=[list(r) for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]
        sheets[ws.title]={'rows':len(vals),'columns':ws.max_column,'first_rows':vals[:4]}
        (SUPPORT/(Path(rel).stem+'_'+re.sub(r'[^\w-]','_',ws.title)+'.json')).write_text(json.dumps(vals,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    summary['workbooks'][rel]=sheets
    wb.close()
checks=[]
fields=['world_model_role','predicted_variables','action_interface','knowledge_changed','persistence_or_reset','adaptation_location','shift_type','stage_sequence','task_or_boundary_information','new_context_evidence','historical_retention_evidence','decision_evidence','memory_and_compute_reporting','independent_evaluation']
for r in ledger:
    p=PROJECT/'evidence'/f"{r['id']}.md"
    s=p.read_text(encoding='utf-8-sig') if p.exists() else ''
    source=PROJECT/'evidence/_md'/f"{r['id']}.md"
    checks.append({'id':r['id'],'category':r['category'],'verification':r['verification'],
                   'note_exists':p.exists(),'source_exists':source.exists(),'source_bytes':source.stat().st_size if source.exists() else 0,
                   'missing_field_names':';'.join(k for k in fields if k not in s),
                   'legacy_text_cache_ref':'_text/' in s or '_text\\' in s})
with (OUT/'evidence_structure_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
summary['evidence_checks']={'missing_note':[r['id'] for r in checks if not r['note_exists']],
 'missing_source':[r['id'] for r in checks if not r['source_exists']],
 'legacy_text_cache_refs':sum(r['legacy_text_cache_ref'] for r in checks),
 'missing_field_names':[{'id':r['id'],'fields':r['missing_field_names']} for r in checks if r['missing_field_names']]}
summary['recoding_counts']=dict(Counter(x.strip() for r in rows(PROJECT/'evidence/independent_evaluation_recoding.csv') for x in r['indep_eval_v2'].split(';')))
work=[]
for fn in ['_worklist_ab.json','_worklist_cd.json']:
    work.extend(json.loads((PROJECT/'evidence'/fn).read_text(encoding='utf-8')))
byid={r['id']:r for r in work}
manifest=[]
for r in ledger:
    w=byid.get(r['id'],{})
    pdf=Path(w['pdf_abs']) if w.get('pdf_abs') else None
    src=PROJECT/'evidence/_md'/f"{r['id']}.md"
    manifest.append({'study_id':r['id'],'title':r['title'],'category_current':r['category'],
      'category_selection':w.get('category',''),'selection_excel_row':w.get('v2_row',''),
      'arxiv_worklist':w.get('arxiv',''),'doi_worklist':w.get('doi',''),
      'verification_recorded':r['verification'],
      'pdf_path':str(pdf) if pdf else '', 'pdf_exists':bool(pdf and pdf.exists()),
      'pdf_header_valid':bool(pdf and pdf.exists() and pdf.read_bytes()[:1024].lstrip().startswith(b'%PDF-')),
      'source_markdown':str(src.relative_to(PROJECT)), 'source_sha256':digest(src),
      'evidence_note':f"evidence/{r['id']}.md",
      'audit_priority':'P0' if r['category']=='A' or r['id'] in ['C78','C84','D01','D03','D07'] else 'P1' if r['category']=='B' else 'P2'})
with (OUT/'study_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
summary['pdf_worklist']={'matched_ids':len(byid),'existing':sum(r['pdf_exists'] for r in manifest),'missing':[r['study_id'] for r in manifest if not r['pdf_exists']], 'valid_pdf_headers':sum(r['pdf_header_valid'] for r in manifest),'non_pdf_files':[r['study_id'] for r in manifest if not r['pdf_header_valid']]}
summary['library_pdf_mapped']=sum(bool(p.get('local_pdf_path')) for p in papers)
summary['library_duplicate_identifiers']={k:[{'identifier':v,'n':n} for v,n in Counter(p.get(k,'').strip().lower() for p in papers if p.get(k,'').strip()).items() if n>1] for k in ['doi','arxiv_id']}
logs=[json.loads(s) for s in (ROOT/'library/database/search_log.jsonl').read_text(encoding='utf-8-sig').splitlines() if s.strip()]
summary['search_log']={'n_entries':len(logs),'entries_with_errors':sum(bool(r.get('errors')) for r in logs), 'last_timestamp':logs[-1].get('timestamp'), 'sources':dict(Counter(r.get('source') for r in logs))}
summary['source_quality']={'control_character_files':[], 'unresolved_ref_files':[]}
for p in (PROJECT/'evidence/_md').glob('*.md'):
    s=p.read_text(encoding='utf-8-sig')
    ctrl=sum(ord(c)<32 and c not in '\n\r\t' for c in s)
    ref=s.count('\\ref{')+s.count('\\cite{')
    if ctrl:summary['source_quality']['control_character_files'].append({'id':p.stem,'n':ctrl})
    if ref:summary['source_quality']['unresolved_ref_files'].append({'id':p.stem,'n':ref})
summary['result_files']={p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in (PROJECT/'Experiment/results').iterdir() if p.is_file()}
data=json.loads((PROJECT/'Experiment/results/experiment_results.json').read_text(encoding='utf-8'))
summary['experiment_result']={'keys':list(data),'config':data.get('config'),'orders':data.get('orders'),'seeds':list(data.get('seeds',{}))}
first_seed=next(iter(data.get('seeds',{}).values()),{})
summary['experiment_result']['first_order']=next(iter(first_seed.values()),{})
(OUT/'inventory_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
compact={k:v for k,v in summary.items() if k not in ['workbooks','result_files','experiment_result','library_counts']}
compact['library_score_counts']=summary['library_counts']['relevance_score']
compact['workbooks']={k:{s:{'rows':v['rows'],'columns':v['columns'],'first_rows':v['first_rows'][:2]} for s,v in vv.items()} for k,vv in summary['workbooks'].items()}
compact['experiment_result']={k:v for k,v in summary['experiment_result'].items() if k!='first_order'}
print(json.dumps(compact,ensure_ascii=False,indent=2,default=str))
