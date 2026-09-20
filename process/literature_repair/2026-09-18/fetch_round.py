"""Bounded public-source retrieval; never automates login or stores cookies."""
import argparse, concurrent.futures, hashlib, json, re, subprocess, urllib.request, urllib.error
from datetime import datetime, timezone
from pathlib import Path
from html.parser import HTMLParser

BASE = Path(__file__).resolve().parent
NODE = Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe'
BATCH = Path.home()/'.codex/skills/nature-downloader/scripts/batch_download.mjs'

TARGETS = [
 ('S02','Rethinking Trajectory Prediction in Real-World Applications: An Online Task-Free Continual Learning Perspective','10.1109/ITSC57777.2023.10421951','doi'),
 ('S03','DESN A Continual Interactive Behavior Learning Network for Vehicle Trajectory Prediction','https://papers.ssrn.com/sol3/Delivery.cfm/ecdc97f7-880a-4c4e-9efe-7eabe7edfb2c-MECA.pdf?abstractid=6178780&mirid=1','pdf'),
 ('S04','Continual Interactive Behavior Learning With Traffic Divergence Measurement A Dynamic Gradient Scenario Memory Approach','https://lzrbit.github.io/publications/J6/file.pdf','pdf'),
 ('S05','Lifelong Vehicle Trajectory Prediction Framework Based on Generative Replay','https://arxiv.org/pdf/2111.07511','pdf'),
 ('S06','Continual Multi-Agent Interaction Behavior Prediction With Conditional Generative Memory','https://jiachenli94.github.io/publications/Mix/RAL2021.pdf','pdf'),
 ('S07','Continual driver behaviour learning for connected vehicles and intelligent transportation systems Framework survey and challenges','https://lzrbit.github.io/publications/J8/file.pdf','pdf'),
 ('S08','Escaping Stability-Plasticity Dilemma in Online Continual Learning for Motion Forecasting via Synergetic Memory Rehearsal','https://arxiv.org/pdf/2508.19571','pdf'),
 ('C84','Continual learning-based trajectory prediction with memory augmented networks','10.1016/j.knosys.2022.110022','doi'),
 ('S09','C2INet Continual Causal Intervention with memorizable priors for incremental trajectory forecasting','10.1016/j.patcog.2026.113829','doi'),
]

def batch(t):
 ident,title,url,mode=t
 out=BASE/'downloads'/ident/'batch'
 out.mkdir(parents=True,exist_ok=True)
 args=[str(NODE),str(BATCH), '--dois' if mode=='doi' else '--pdf-url',url,'--out',str(out),'--si','--no-api-fallback-web']
 if mode!='doi': args+=['--title',title]
 try:
  r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=150)
  (out/'console.log').write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
  print(ident,'exit',r.returncode,r.stdout[-260:],flush=True)
 except subprocess.TimeoutExpired:
  (out/'console.log').write_text('Bounded 150-second timeout; no institutional browser fallback attempted.',encoding='utf-8')
  print(ident,'timeout',flush=True)

def public_fetch(ident,url,name,kind='pdf'):
 out=BASE/'downloads'/ident;out.mkdir(parents=True,exist_ok=True)
 record={'id':ident,'url':url.split('?')[0], 'route':'public_http_urllib', 'accessMode':'open_access', 'time':datetime.now(timezone.utc).isoformat()}
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (compatible; literature-repair/1.0)','Accept':'application/pdf,application/zip,text/html'})
  with urllib.request.urlopen(req,timeout=50) as r:
   data=r.read(); record.update(http_status=r.status,mime=r.headers.get('Content-Type',''),bytes=len(data))
  good=(data.startswith(b'%PDF') if kind=='pdf' else data.startswith(b'PK') if kind=='zip' else True)
  if good:
   p=out/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
   record.update(status='saved_pending_content_validation',file=str(p),sha256=hashlib.sha256(data).hexdigest())
  else:
   record.update(status='rejected_non_'+kind,head=data[:120].decode('utf-8','replace'))
  return record,data
 except Exception as e:
  record.update(status='failed',error=str(e)[:250]);return record,b''
 finally:
  with (BASE/'http_attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--batch',action='store_true');parser.add_argument('--id');parser.add_argument('--url');parser.add_argument('--name');parser.add_argument('--kind',default='pdf');args=parser.parse_args()
 if args.batch:
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(batch,TARGETS))
 else:
  r,_=public_fetch(args.id,args.url,args.name,args.kind);print(json.dumps(r,ensure_ascii=False))
