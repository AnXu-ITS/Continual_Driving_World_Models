"""Small atomic state and append-only decision helpers, shared by local batch runner."""
import json,os
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def now():return datetime.now(timezone.utc).isoformat()
def update(**fields):
    p=ROOT/'.research/STATE.json';s=json.loads(p.read_text(encoding='utf-8'));s.update(fields)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p);return s
def event(row):
    with (ROOT/'.research/DECISIONS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'timestamp':now(),**row},ensure_ascii=False)+'\n')
