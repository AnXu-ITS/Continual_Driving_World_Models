import json, re, hashlib, concurrent.futures
from pathlib import Path
from collect import BASE, ROOT, fetch, validate

TARGETS=[
 ('X13','main','https://huanghuan945-ops.github.io/ADWM-survey/assets/World-Models-for-Autonomous-Driving.pdf?v=20260829-2'),
 ('X04','SI','https://proceedings.mlr.press/v205/farid23a/farid23a-supp.pdf'),
 ('X05','SI','https://papers.nips.cc/paper_files/paper/2020/file/3bb585ea00014b0e3ebe4c6dd165a358-Supplemental.pdf'),
]
def work(t):
 ident,kind,url=t;r=dict(id=ident,kind=kind,url=url)
 try:
  data,headers,resolved=fetch(url);texts=validate(data)
  folder=ROOT/'library/library'/('pdf' if kind=='main' else 'supplementary/topic_expansion_2026-09-18')
  folder.mkdir(exist_ok=True,parents=True);p=folder/f'2026_{ident}_{kind}.pdf'
  p.write_bytes(data)
  (BASE/'text'/f'{ident}_{kind}.md').write_text('\n\n'.join(f'## PDF page {i+1}\n\n{v}' for i,v in enumerate(texts)).replace('\x00',''),encoding='utf-8')
  r.update(status='verified_pdf',path=str(p),pages=len(texts),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
 except Exception as e:r.update(status='failed',error=str(e))
 print(ident,kind,r['status'],flush=True);return r
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(work,TARGETS))
 (BASE/'additional_downloads.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
