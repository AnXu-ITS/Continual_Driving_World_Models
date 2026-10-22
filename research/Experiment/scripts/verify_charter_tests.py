"""Run finite meaningful regression checks and persist actual exit codes/output."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
dest=ROOT/'.research/verification';dest.mkdir(exist_ok=True)
reports=[]
for file in ('test_protocol.py','test_smoke.py','test_vnext.py','test_charter.py'):
    r=subprocess.run([sys.executable,str(ROOT/'tests'/file)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (dest/(file+'.log')).write_text(r.stdout+r.stderr,encoding='utf-8')
    reports.append({'test':file,'exit_code':r.returncode,'output':str((dest/(file+'.log')).relative_to(ROOT))})
    print(file,r.returncode,flush=True)
(dest/'tests.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
assert all(r['exit_code']==0 for r in reports)
