"""Output-only workflow guard outside the frozen scientific source manifest."""
import ast,ctypes,difflib,hashlib,json,os,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from src.run_io import digest,source_manifest
from research_state import update,event
AREA=ROOT/'.research/experiment_only'
def now():return datetime.now(timezone.utc).isoformat()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def control():
    c=load(ROOT/'.research/WORKFLOW_CONTROL.json')
    if not (c.get('mode')=='experiments_only' and c.get('writing_authorized') is False and c.get('manuscript_export_enabled') is False and c.get('stop_after_experiments') is True):raise RuntimeError('Missing/invalid experiment-only authorization; fail closed')
    return c
def frozen():
    g=load(ROOT/'config/charter_v1/gate.json');s=load(ROOT/g['analysis_spec_path'])
    assert digest(source_manifest(ROOT))==g['source_hash'],'Frozen source changed'
    assert digest(s)==g['analysis_spec_hash'],'Frozen analysis spec changed'
    assert digest(load(ROOT/'config/charter_v1/metrics.json'))==g['metrics_hash']
    for u in s['units']:assert digest(load(ROOT/u['config']))==u['protocol_hash']
    return g,s
def protect_check():
    baseline=load(AREA/'manuscript_protection.json');changed=[]
    for rel,h in baseline['files'].items():
        p=ROOT.parent/rel
        if not p.is_file() or sha(p)!=h:changed.append(rel)
    original={r for r in baseline['files'] if r.startswith('Survey_paper/')}
    current={str(p.relative_to(ROOT.parent)).replace('\\','/') for p in (ROOT.parent/'Survey_paper').rglob('*') if p.is_file()}
    changed+=sorted(current-original)
    for rel in baseline['absent_paths']:
        if (ROOT.parent/rel).exists():changed.append(rel)
    result={'checked_utc':now(),'protected_since_utc':baseline['protected_since_utc'],'unchanged':not changed,'changed_paths':sorted(set(changed)),'protected_file_count':len(baseline['files'])}
    write(AREA/'protection_verification.json',result)
    if changed:raise RuntimeError('Protected manuscript changed: '+repr(changed))
    return result
def output_fence():
    """Python audit hook covers old loaded modules too; no paper writes, mkdir, rename or delete."""
    def inside(p):
        if isinstance(p,int):return
        if not Path(os.fsdecode(p)).resolve().is_relative_to(ROOT):raise PermissionError('Experiment-only output fence: '+str(p))
    def audit(name,args):
        if name=='open':
            p,mode,flags=args
            if (isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):inside(p)
        elif name in ('os.mkdir','os.remove','os.rmdir'):inside(args[0])
        elif name in ('os.rename','os.replace'):inside(args[0]);inside(args[1])
    sys.addaudithook(audit)
def collector_module():
    """Keep every numerical AST statement byte-equivalent; omit the complete prose/export tail."""
    control();frozen();src=ROOT/'scripts/collect_charter_results.py';text=src.read_text(encoding='utf-8');tree=ast.parse(text)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    cut=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='text' for t in n.targets))
    keep=fn.body[:cut]
    assert isinstance(keep[-1],ast.Expr) and 'evidence.json' in ast.unparse(keep[-1])
    original_ast=ast.dump(ast.Module(body=keep,type_ignores=[]),include_attributes=False)
    fn.body=keep+[ast.Return(value=ast.Name(id='result',ctx=ast.Load()))]
    tree.body=[n for n in tree.body if not(isinstance(n,ast.If) and '__name__' in ast.unparse(n.test))]
    ast.fix_missing_locations(tree)
    assert ast.dump(ast.Module(body=fn.body[:-1],type_ignores=[]),include_attributes=False)==original_ast
    transformed=ast.unparse(tree)
    patch=''.join(difflib.unified_diff(text.splitlines(True),(transformed+'\n').splitlines(True),fromfile='frozen/collect_charter_results.py',tofile='workflow/in-memory-numerical-only.py'))
    (AREA/'collector_output_only.patch').write_text(patch,encoding='utf-8')
    write(AREA/'collector_transform.json',{'frozen_source_sha256':sha(src),'transformed_sha256':hashlib.sha256(transformed.encode()).hexdigest(),'numerical_prefix_ast_sha256':hashlib.sha256(original_ast.encode()).hexdigest(),'numerical_statements_preserved':True,'removed':'prose result rendering and all Survey_paper mkdir/write calls; return evidence dict instead','frozen_source_file_modified':False})
    ns={'__name__':'technical_collector','__file__':str(src)};exec(compile(tree,str(src),'exec'),ns);return ns

class ProcessHandle:
    def __init__(self,pid,terminate=False):
        from ctypes import wintypes
        self.pid=pid;self.k=ctypes.WinDLL('kernel32',use_last_error=True)
        self.k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];self.k.OpenProcess.restype=wintypes.HANDLE
        self.k.CloseHandle.argtypes=[wintypes.HANDLE];self.k.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
        self.k.GetProcessTimes.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
        self.k.TerminateProcess.argtypes=[wintypes.HANDLE,wintypes.UINT]
        self.h=self.k.OpenProcess(0x1000|0x100000|(1 if terminate else 0),False,pid)
        if not self.h:raise ProcessLookupError(pid)
        a,b,c,d=[wintypes.FILETIME() for _ in range(4)]
        assert self.k.GetProcessTimes(self.h,ctypes.byref(a),ctypes.byref(b),ctypes.byref(c),ctypes.byref(d))
        ticks=(a.dwHighDateTime<<32)+a.dwLowDateTime
        self.created=datetime.fromtimestamp(ticks/1e7-11644473600,timezone.utc).isoformat()
    def running(self):return self.k.WaitForSingleObject(self.h,0)==258
    def terminate(self):
        if self.running() and not self.k.TerminateProcess(self.h,0):raise ctypes.WinError(ctypes.get_last_error())
    def close(self):self.k.CloseHandle(self.h)

def test():
    control();before=protect_check();ns=collector_module()
    fixture=AREA/'workflow_test_fixture';fixture.mkdir(exist_ok=True)
    source=ROOT/'runs/preformal_charter_instrumentation_41007'
    # Existing development outputs exercise the original computation without any new training.
    ns['ROOT']=fixture
    real_load=ns['load'];real_rows=ns['rows'];real_analyze=ns['analyze']
    spec={'units':[{'unit_id':'workflow_fixture','run_id':'fixture','seed':41007,'budget_bytes':30000,'group':'E1'}]}
    def loader(p):
        if p.name=='analysis_spec.json':return spec
        return real_load(source/p.name)
    ns['load']=loader;ns['rows']=lambda p:real_rows(source/p.name);ns['analyze']=lambda p:real_analyze(source)
    # status.json existence is checked before loader; use an explicit fixture file.
    (fixture/'runs/fixture').mkdir(parents=True,exist_ok=True);write(fixture/'runs/fixture/status.json',{'status':'COMPLETE'})
    (fixture/'results').mkdir(exist_ok=True)
    output_fence();result=ns['main']()
    assert result['primary']['E1']['delta_E_m']['n_independent_seed_bundles']==1
    assert (fixture/'results/charter_v1/evidence.json').exists()
    assert not (fixture/'results/charter_v1/RESULTS.md').exists()
    blocked=False
    try:(ROOT.parent/'Survey_paper/Experiment_Results_Integration.md').write_text('probe',encoding='utf-8')
    except PermissionError:blocked=True
    assert blocked and not (ROOT.parent/'Survey_paper/Experiment_Results_Integration.md').exists()
    after=protect_check();frozen()
    write(AREA/'workflow_validation.json',{'status':'PASS','time':now(),'numeric_collector_runs':True,'numerical_prefix_ast_identical':True,'prose_tail_removed':True,'actual_paper_write_attempt_blocked':blocked,'manuscript_hashes_unchanged':after['unchanged'],'frozen_source_unchanged':True,'fixture':'independent existing preformal; not formal evidence'})
    print('PASS technical computation; prose omitted; actual manuscript write rejected; hashes unchanged')
if __name__=='__main__':test()
