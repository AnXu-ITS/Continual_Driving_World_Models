"""Integrate only this round's verified files; back up every changed source first."""
import csv, hashlib, json, re, shutil, sys
from datetime import datetime, timezone
from pathlib import Path

BASE=Path(__file__).resolve().parent
PROJECT=BASE.parents[2]
ROOT=PROJECT.parent
LIB=ROOT/'library'
def new_record():
 template=json.loads((LIB/'database/papers.jsonl').open(encoding='utf-8').readline())
 return {k:[] if isinstance(v,list) else None for k,v in template.items()}

def write_papers(records,csv_path,jsonl_path):
 fields=next(csv.reader(csv_path.open(encoding='utf-8-sig')))
 def convert(v):
  if v is None:return ''
  if isinstance(v,bool):return str(v).lower()
  if isinstance(v,list):return '|'.join(str(x) for x in v if x is not None and x!='')
  return str(v)
 for dest in [csv_path,jsonl_path]:
  temp=dest.with_suffix(dest.suffix+'.repair-part')
  with temp.open('w',encoding='utf-8',newline='') as f:
   if dest==jsonl_path:
    for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
   else:
    w=csv.writer(f);w.writerow(fields)
    for r in records:w.writerow([convert(r.get(k)) for k in fields])
  temp.replace(dest)

SPECS=[
 ('A12','Toward zero-forget continual learning for interactive trajectory prediction: A dynamically expandable approach','Huiqian Li|Xiaozhou Wu|Jin Huang|Zhihua Zhong',2026,'Communications in Transportation Research 6(1):9640015','10.26599/COMMTR.2026.9640015','','A','publisher_final','https://www.sciopen.com/article/10.26599/COMMTR.2026.9640015','login_required','DEITP：任务身份已知与未知结果须分开；ETSD 复现包需要登录。'),
 ('C78','Iso-Dream: Isolating and Leveraging Noncontrollable Visual Dynamics in World Models','Minting Pan|Xiangming Zhu|Yunbo Wang|Xiaokang Yang',2022,'NeurIPS 35','10.52202/068431-1684','2205.13817','B','conference_final','https://papers.nips.cc/paper_files/paper/2022/hash/9316769afaaeeaad42a9e3633b14e801-Abstract-Conference.html','downloaded','CARLA 驾驶底座；未测试持续学习。'),
 ('C84','Continual learning-based trajectory prediction with memory augmented networks','Biao Yang|Fucheng Fan|Rongrong Ni|Jie Li|Chu Kiong Loo|Xiaofeng Liu',2022,'Knowledge-Based Systems 258:110022','10.1016/j.knosys.2022.110022','','D','metadata_only','https://www.sciencedirect.com/science/article/pii/S0950705122011157','unresolved_with_main','作者规范名经 OpenAlex 对照；出版社将 Chu Kiong Loo 显示为 Loochu Kiong。行人 ETH/UCY、SDD；仅摘要核验。'),
 ('D07','Progressive Robustness-Aware World Models in Autonomous Driving: A Review and Outlook','Feiyang Jia|Caiyan Jia|Ziying Song|Zhicheng Bao|Lin Liu|Shaoqing Xu|Yan Gong|Lei Yang|Xinyu Zhang|Bin Sun|Xiaoshuai Hao|Long Chen|Yadan Luo',2025,'TechRxiv preprint','10.36227/techrxiv.176523308.84756413/v1','','D','metadata_only','https://www.techrxiv.org/doi/full/10.36227/techrxiv.176523308.84756413/v1','unresolved_with_main','13 位作者由作者仓库 citation 核验；仓库 README 不等于论文全文。'),
 ('S01','Complementary Learning System Empowers Online Continual Learning of Vehicle Motion Forecasting in Smart Cities','Zirui Li|Yunlong Lin|Guodong Du|Xiaocong Zhao|Cheng Gong|Chen Lv|Chao Lu|Jianwei Gong',2025,'arXiv preprint','10.48550/arXiv.2508.19597','2508.19597','A','arxiv_v2','https://arxiv.org/abs/2508.19597v2','referenced_not_obtained','Dual-LS；正文提及独立 SI，落地页/作者仓库未发现对应 SI 文件；arXiv source 下载失败。与 SyReM/H2C 的研究族关联待精读。'),
 ('S02','Rethinking Trajectory Prediction in Real-World Applications: An Online Task-Free Continual Learning Perspective','Yunlong Lin|Zirui Li|Cheng Gong|Qi Liu|Chao Lu|Jianwei Gong',2023,'IEEE ITSC 2023:5020–5026','10.1109/ITSC57777.2023.10421951','','D','metadata_only','https://ieeexplore.ieee.org/document/10421951','unresolved_with_main','协议/评测补充候选；从 score 2 漏筛项补入待全文复核队列。'),
 ('S03','DESN: A Continual Interactive Behavior Learning Network for Vehicle Trajectory Prediction','Yuan Gao|Zhicheng He|Kailin Zhang|Hui Gao|Jin Huang|Ruidong Yan',2026,'SSRN preprint','10.2139/ssrn.6178780','','A','metadata_only','https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6178780','unresolved_with_main','动态拼接/扩展组件候选；预印本，不以摘要升级实证结论。'),
 ('S04','Continual Interactive Behavior Learning With Traffic Divergence Measurement: A Dynamic Gradient Scenario Memory Approach','Yunlong Lin|Zirui Li|Cheng Gong|Chao Lu|Xinwei Wang|Jianwei Gong',2024,'IEEE T-ITS 25(3):2355–2372','10.1109/TITS.2023.3324983','2212.11167','A','publisher_final_author_hosted','https://lzrbit.github.io/publications/J6/file.pdf','included_in_main','D-GSM；online first 2023，卷期 2024；附录已包含于正文。'),
 ('S05','Lifelong Vehicle Trajectory Prediction Framework Based on Generative Replay','Peng Bao|Zonghai Chen|Jikai Wang|Deyun Dai|Hao Zhao',2023,'IEEE T-ITS 24(12):13729–13741','10.1109/TITS.2023.3300545','2111.07511','A','arxiv_v1_2021','https://arxiv.org/abs/2111.07511','not_found_on_checked_sources','下载的是 2021 arXiv v1，不是 2023 最终出版版；按一个版本族统计。'),
 ('S06','Continual Multi-Agent Interaction Behavior Prediction With Conditional Generative Memory','Hengbo Ma|Yaofeng Sun|Jiachen Li|Masayoshi Tomizuka|Chiho Choi',2021,'IEEE RA-L 6(4):8410–8417','10.1109/LRA.2021.3104334','','A','publisher_final_author_hosted','https://jiachenli94.github.io/publications/Mix/RAL2021.pdf','not_found_on_checked_sources','条件生成记忆和轨迹预测组件；作者发布 PDF。'),
 ('S07','Continual driver behaviour learning for connected vehicles and intelligent transportation systems: Framework, survey and challenges','Zirui Li|Cheng Gong|Yunlong Lin|Guopeng Li|Xinwei Wang|Chao Lu|Miao Wang|Shanzhi Chen|Jianwei Gong',2023,'Green Energy and Intelligent Transportation 2:100103','10.1016/j.geits.2023.100103','','D','publisher_final_author_hosted','https://lzrbit.github.io/publications/J8/file.pdf','not_found_on_checked_sources','近邻综述；清除原库误识别的 arXiv ID 2023.10010（来自 DOI 尾部）。'),
 ('S08','Escaping Stability-Plasticity Dilemma in Online Continual Learning for Motion Forecasting via Synergetic Memory Rehearsal','Yunlong Lin|Chao Lu|Tongshuai Wu|Xiaocong Zhao|Guodong Du|Yanwei Sun|Zirui Li|Jianwei Gong',2025,'arXiv preprint; author homepage reports TNNLS acceptance 2026','10.48550/arXiv.2508.19571','2508.19571','A','arxiv_v1','https://arxiv.org/abs/2508.19571','not_found_on_checked_sources','SyReM；本地文件是 2025 预印本；2026 接收消息与最终版 DOI 尚未合并。'),
 ('S09','C2INet: Continual Causal Intervention with memorizable priors for incremental trajectory forecasting','Xiaohe Li|Kaixin Zhang|Zide Fan|Fangli Mou|Leilei Lin|Ying Geng|Yingyan Hou',2026,'Pattern Recognition','10.1016/j.patcog.2026.113829','','C','metadata_only','https://www.sciencedirect.com/science/article/abs/pii/S0031320326007946','unresolved_with_main','OpenReview 5IvTw0qMKj 是相关匿名稿线索，版本关系未核实，不冒充期刊全文。'),
]

FAILURES={
 'C84':('publisher_verification_and_no_authorized_pdf','DOI/OA 路由未获得全文；OpenAlex closed；精确题名检索；ScienceDirect 侧栏反复安全验证；未配置 Elsevier API/机构会话。','在有权限的图书馆入口下载 DOI 对应正文，或提供作者合法稿。'),
 'D07':('pdf_transport_failed','Node、urllib、curl 的 TechRxiv CDN TLS 握手均失败；官方 DOI/PDF HTTP 403；侧栏文章页可打开，PDF 路由空白，未获得文件。','手工在可正常访问 TechRxiv 的网络下载；当前不是已证实付费墙。'),
 'S02':('institution_login_required','DOI/OA 路由、作者主页和精确题名检索均未发现合法全文；OpenAlex closed；IEEE 侧栏 PDF 明确弹出机构/会员登录。','用所在机构 IEEE Xplore 权限取得全文。'),
 'S03':('pdf_delivery_failed','SSRN Delivery 两个官方入口直连均 403；侧栏文章页在自动等待后可读，Download/Open PDF 操作未产生可验证的本地 PDF。','浏览器手工下载 SSRN 6178780，并核验标题与 12 页；非已证实付费墙。'),
 'S09':('no_authorized_pdf_found','DOI/OA 路由未获得全文；OpenAlex closed；期刊/作者页面仅提供出版入口；相关 OpenReview PDF 返回验证/错误页。','优先取得 DOI 对应期刊版；若用作者稿，先核实版本。'),
}

def backup(p):
 dest=BASE/'backup'/p.relative_to(ROOT)
 dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():shutil.copy2(p,dest)

def save_csv(p,rows,fields=None):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

def norm(s):return re.sub(r'[^a-z0-9]','',s.lower())

if __name__=='__main__':
 if (BASE/'database_changes.csv').exists():
  raise SystemExit('This dated round is already integrated; use a new dated round instead of overwriting its audit trail.')
 verified=json.loads((BASE/'verification.json').read_text(encoding='utf-8'))
 pdfs={r['id']:r for r in verified if r.get('kind')!='supporting_pdf' and r.get('header_valid') and r.get('pages',0)>0 and r.get('text_chars',0)>500}
 # Content titles have also been manually checked in each extracted first page.
 assert set(pdfs)=={'A12','C78','S01','S04','S05','S06','S07','S08'}
 old=list(csv.DictReader((PROJECT/'project_audit/2026-09-18/study_manifest.csv').open(encoding='utf-8-sig')))
 old={r['study_id']:r for r in old}
 records=[json.loads(l) for l in (LIB/'database/papers.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
 csvrows=list(csv.DictReader((LIB/'database/papers.csv').open(encoding='utf-8-sig')))
 assert {r['paper_id'] for r in csvrows}=={r['paper_id'] for r in records}
 before=len(records);changed=[];manifest=[];stamp=datetime.now(timezone.utc).isoformat()
 for n in ['papers.csv','papers.jsonl']:backup(LIB/'database'/n)
 for ident,title,authors,year,venue,doi,arxiv,category,version,url,si,note in SPECS:
  local='';pdf=pdfs.get(ident);qpath=''
  if ident in old and ident in {'A12','C78','C84','D07'}:
   src=Path(old[ident]['pdf_path']).resolve()
   assert src.is_relative_to((LIB/'library/pdf').resolve())
   q=BASE/'quarantine'/f'{ident}_original_not_pdf.html';q.parent.mkdir(exist_ok=True)
   if src.exists() and not src.read_bytes().startswith(b'%PDF'):
    if not q.exists():shutil.copy2(src,q)
    if not pdf:src.rename(src.with_suffix('.invalid.html'))
   qpath=str(q.relative_to(ROOT)) if q.exists() else ''
  if pdf:
   src=Path(pdf['path'])
   dest=Path(old[ident]['pdf_path']) if ident in {'A12','C78'} else LIB/'library/pdf'/f'{year}_{ident}_{re.sub(r"[^a-zA-Z0-9]+","_",title)[:105]}.pdf'
   if dest.exists() and dest.read_bytes().startswith(b'%PDF'):
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==pdf['sha256'],'Refuse to overwrite a different valid PDF'
   shutil.copy2(src,dest);local=str(dest.relative_to(LIB))
   if ident in {'A12','C78'}:
    target=PROJECT/'evidence/_md'/f'{ident}.md';backup(target)
    shutil.copy2(BASE/'extracted_text'/f'{ident}.md',target)
  match=next((r for r in records if (r.get('doi') or '').lower()==doi.lower() or norm(r.get('title') or '')==norm(title) or (arxiv and r.get('arxiv_id')==arxiv)),None)
  action='updated' if match else 'added'
  if match is None:
   match=new_record();match['paper_id']='doi:'+doi.lower();match['first_seen']=stamp;records.append(match)
  match.update(title=title,authors=authors.split('|'),year=year,venue=venue,doi=doi,arxiv_id=arxiv,url=url,local_pdf_path=local,pdf_available=bool(pdf),last_checked=stamp)
  match['download_status']='downloaded_verified_2026-09-18' if pdf else 'failed:'+FAILURES[ident][0]
  match['download_source']='targeted_repair_public_sources' if pdf else ''
  match['pdf_url']=url if url.endswith('.pdf') else ('https://arxiv.org/pdf/'+arxiv if arxiv and pdf else '')
  match['relevance_score']=5 if category=='A' else 4 if category in {'B','D'} else 3
  match['relevance_reason']='Manual targeted supplementation; candidate role '+category+'; full evidence inclusion pending for S-series.'
  match['version_family']=doi.lower();match['version_role']=version
  match['notes']=((match.get('notes') or '')+' | literature_repair/2026-09-18 '+ident+': '+note).strip(' |')
  match['search_query_source']=((match.get('search_query_source') or '')+'|targeted_citation_snowball_2026-09-18').strip('|')
  changed.append({'id':ident,'paper_id':match['paper_id'],'action':action})
  manifest.append(dict(id=ident,title=title,doi=doi,arxiv_id=arxiv,authors=authors,year=year,venue=venue,candidate_category=category,version=version,status='verified_pdf' if pdf else FAILURES[ident][0],pages=pdf['pages'] if pdf else 0,bytes=pdf['bytes'] if pdf else 0,sha256=pdf['sha256'] if pdf else '',local_pdf_path=str((LIB/local).relative_to(ROOT)) if local else '',source_url=url,si_status=si,quarantine=qpath,notes=note))
 for name in ['_worklist_ab.json','_worklist_cd.json']:
  p=PROJECT/'evidence'/name;data=json.loads(p.read_text(encoding='utf-8'));backup(p)
  for row in data:
   m=next((x for x in manifest if x['id']==row.get('id')),None)
   if not m:continue
   row.update(authors=m['authors'].replace('|',', '),year=m['year'],venue=m['venue'],doi=m['doi'],arxiv=m['arxiv_id'] or None,category=m['candidate_category'],pdf_abs=str(ROOT/m['local_pdf_path']) if m['local_pdf_path'] else '',pages=m['pages'],pdf_verified=bool(m['pages']),download_status=m['status'])
   if row['id'] in pdfs:row['text_chars']=pdfs[row['id']]['text_chars']
  p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 # Preserve all unrelated records and canonical schema types.
 write_papers(records,LIB/'database/papers.csv',LIB/'database/papers.jsonl')
 supplement=LIB/'library/supplementary/C78';supplement.mkdir(parents=True,exist_ok=True)
 for p in (BASE/'downloads/C78/SupportingInformation').iterdir():shutil.copy2(p,supplement/p.name)
 save_csv(BASE/'manifest.csv',manifest)
 (BASE/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 save_csv(BASE/'database_changes.csv',changed)
 failures=[dict(id=i,title=next(m['title'] for m in manifest if m['id']==i),component='main_pdf',status=s,attempts=a,next_action=n) for i,(s,a,n) in FAILURES.items()]
 failures += [dict(id='A12',title=manifest[0]['title'],component='supporting_package',status='login_required',attempts='PDF p.10 指向 ETSD DOI；侧栏确认 8.09 MB ZIP；点击后跳转登录。',next_action='登录 ETS-Data 后下载 ETSD.2026.9190004。'),dict(id='S01',title=next(m['title'] for m in manifest if m['id']=='S01'),component='supporting_document',status='referenced_not_obtained',attempts='正文多次引用独立 SI；检查 arXiv/作者 Dual-LS 仓库未发现 SI 文档；arXiv src 下载失败。',next_action='取得作者补充文档；外链数据/结果仓库不能自动充当 SI。')]
 save_csv(BASE/'download_failures.csv',failures)
 save_csv(BASE/'supplement_candidates.csv',[m for m in manifest if m['id'].startswith('S')])
 print(json.dumps({'before':before,'after':len(records),'verified_main_pdfs':len(pdfs),'new_fulltexts':6,'repaired':2,'main_failures':len(FAILURES),'supplement_failures':2,'changes':changed},ensure_ascii=False,indent=2))
