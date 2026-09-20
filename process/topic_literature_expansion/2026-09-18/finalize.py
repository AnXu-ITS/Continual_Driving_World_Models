"""Reconcile candidate artifacts and integrate only this bounded round, with backups."""
import csv, json, hashlib, shutil, re, io
from datetime import datetime, timezone
from pathlib import Path
from openpyxl import load_workbook
from collect import BASE, ROOT, norm, validate

def write_csv(path,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r if k!='attempts'))
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

if (BASE/'database_changes.csv').exists(): raise SystemExit('Already integrated; do not repeat.')
rows=json.loads((BASE/'candidates.json').read_text(encoding='utf-8'))
extra=[]
for name in ['additional_downloads.json','last_downloads.json','implementation_download.json']:
 if (BASE/name).exists():extra+=json.loads((BASE/name).read_text(encoding='utf-8'))
for e in extra:
 if e['kind']=='main' and e['status']=='verified_pdf':
  r=next(v for v in rows if v['id']==e['id']);r.update(local_pdf_path=e['path'],download_status='downloaded_valid',resolved_pdf_url=e['url'],pages=e['pages'],sha256=e['sha256'],bytes=e['bytes']);r['attempts'].append(e)
versions={'X01':'arxiv_2110.03270v1_2021; IV2022 citation','X02':'AAAI2026 publisher','X03':'TIV2023 institutional copy with 2 cover pages','X04':'PMLR2023 proceedings','X05':'arxiv copy with appendix','X06':'arxiv_2310.06253v2_2024-04-06','X07':'arxiv_2607.07196v1_workshop','X08':'arxiv conference copy','X09':'CVPR2023 publisher','X10':'arxiv preprint; ECAI2024 citation','X11':'metadata_only','X12':'RAL2023 institutional copy','X13':'author manuscript 18 pages; project URL v=20260829-2; not verified identical to SSRN 17 pages','X14':'institutional manuscript','X15':'publisher_HTML_read_PDF_not_obtained'}
si={'X01':'not_found_on_checked_arxiv_page','X02':'not_found_on_checked_AAAI_page','X03':'implementation_PDF_obtained; separate_results_SI_unresolved','X04':'separate_SI_PDF_obtained','X05':'separate_SI_PDF_obtained_and_appendix_in_main','X06':'not_found_on_checked_arxiv_page','X07':'appendix_in_main','X08':'appendix_in_main','X09':'not_found_on_checked_CVF_page','X10':'supplement_referenced_not_obtained; code_repo_checked','X11':'unresolved_with_main','X12':'not_found_on_checked_institution_page','X13':'not_found_on_checked_project_page','X14':'ACM_supplement_zip_listed_not_obtained','X15':'peer_review_file_listed_not_downloaded; main_PDF_pending'}
wb=load_workbook(ROOT/'TIV_Continual_Driving_World_Models_survey/process/Selected_Papers_Survey.xlsx',read_only=True,data_only=True)
old_titles={norm(str(v)) for ws in wb for line in ws.iter_rows(values_only=True) for v in line if isinstance(v,str) and len(v)>20};wb.close()
for r in rows:
 if r['id']=='X08':r['authors']='Cole Gulino; Justin Fu; Wenjie Luo; George Tucker; Eli Bronstein; Yiren Lu; Jean Harb; Xinlei Pan; Yan Wang; Xiangyu Chen; John D. Co-Reyes; Rishabh Agarwal; Rebecca Roelofs; Yao Lu; Nico Montali; Paul Mougin; Zoey Yang; Brandyn White; Aleksandra Faust; Rowan McAllister; Dragomir Anguelov; Benjamin Sapp'
 r['version']=versions[r['id']];r['si_status']=si[r['id']];r['in_selected_v1']=norm(r['title']) in old_titles
 r['verification_level']='targeted_fulltext_available_not_complete_evidence_coding' if r['local_pdf_path'] else 'metadata_only' if r['id']=='X11' else 'publisher_html_read_pdf_unavailable'
 if r['id']=='X13':r['role']='D-neighbor-survey';r['source_url']='https://huanghuan945-ops.github.io/ADWM-survey/'
 if r['local_pdf_path']:
  p=Path(r['local_pdf_path']);data=p.read_bytes();texts=validate(data)
  assert hashlib.sha256(data).hexdigest()==r['sha256']
  r['title_check_preview']=' '.join(texts[:min(3,len(texts))])[:1800].replace('\n',' ')
  r['pages']=len(texts)
  (BASE/'text'/f"{r['id']}.md").write_text('\n\n'.join(f'## PDF page {i+1}\n\n{t}' for i,t in enumerate(texts)).replace('\x00',''),encoding='utf-8')
assert not any(r['in_selected_134'] or r['in_previous_9'] for r in rows)
(BASE/'candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');write_csv(BASE/'candidates.csv',rows)

lib=ROOT/'library'; db=lib/'database'; backup=BASE/'backup';backup.mkdir(exist_ok=True)
for name in ['papers.csv','papers.jsonl']:shutil.copy2(db/name,backup/name)
records=[json.loads(s) for s in (db/'papers.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
old={r['paper_id']:json.loads(json.dumps(r)) for r in records}
csv_before=list(csv.DictReader((db/'papers.csv').open(encoding='utf-8-sig')))
assert set(old)=={r['paper_id'] for r in csv_before}
template=records[0];changes=[];stamp=datetime.now(timezone.utc).isoformat()
for r in rows:
 matches=[v for v in records if v['paper_id'] in r['library_match_ids'].split('|')]
 assert len(matches)<=1
 action='updated' if matches else 'added'
 if matches:v=matches[0]
 else:
  v={k:[] if isinstance(val,list) else None for k,val in template.items()}
  doi=r['doi'] or ('10.48550/arXiv.'+r['arxiv_id'] if r['arxiv_id'] else '')
  v.update(paper_id='doi:'+doi.lower() if doi else 'url:'+r['source_url'],title=r['title'],authors=[x.strip() for x in r['authors'].split(';')],year=r['year'],venue=r['venue'],doi=doi or None,arxiv_id=r['arxiv_id'] or None,url=r['source_url'],first_seen=stamp)
  v.update(relevance_score=4 if r['priority']=='P0' else 3,research_category=r['role'].split('-')[0],relevance_reason='Manual topic-driven candidate; not included in the 134-study evidence corpus.')
  records.append(v)
 if r['local_pdf_path']:
  v.update(local_pdf_path=str(Path(r['local_pdf_path']).relative_to(lib)),pdf_available=True,download_status='downloaded_verified_2026-09-18',download_source='topic_expansion_public_sources',pdf_url=r.get('resolved_pdf_url') or r['pdf_url'])
 elif not matches:v.update(pdf_available=False,download_status='pending_fulltext')
 v['notes']=((v.get('notes') or '')+' | topic_literature_expansion/2026-09-18 '+r['id']+': '+r['why']+'; '+r['version']+'; candidate only.').strip(' |')
 v['last_checked']=stamp
 changes.append(dict(id=r['id'],paper_id=v['paper_id'],action=action))
fields=list(csv_before[0])
def c(v):return '' if v is None else '|'.join(str(x) for x in v) if isinstance(v,list) else str(v).lower() if isinstance(v,bool) else str(v)
tmp=db/'papers.topic-part.csv'
with tmp.open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:c(r.get(k)) for k in fields} for r in records)
tmpj=db/'papers.topic-part.jsonl';tmpj.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
assert len({r['paper_id'] for r in records})==len(records)
touched={r['paper_id'] for r in changes}
assert all(r==old[r['paper_id']] for r in records if r['paper_id'] in old and r['paper_id'] not in touched)
tmp.replace(db/'papers.csv');tmpj.replace(db/'papers.jsonl');write_csv(BASE/'database_changes.csv',changes)
verification={'candidates':len(rows),'in_library_before':sum(r['in_library_before'] for r in rows),'new_to_library':sum(not r['in_library_before'] for r in rows),'in_selected_v1':sum(r['in_selected_v1'] for r in rows),'in_selected_134':0,'in_previous_9':0,'main_pdfs_available':sum(bool(r['local_pdf_path']) for r in rows),'main_downloaded':sum(r['download_status']=='downloaded_valid' for r in rows),'main_reused':sum(r['download_status']=='reused_valid_existing' for r in rows),'supporting_pdfs':sum(e['kind']=='SI' and e['status']=='verified_pdf' for e in extra),'database_before':len(old),'database_after':len(records),'unrelated_records_unchanged':len(old)-sum(x['action']=='updated' for x in changes)}
(BASE/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
(BASE/'downloads.json').write_text(json.dumps(extra,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(verification,ensure_ascii=False),flush=True)
