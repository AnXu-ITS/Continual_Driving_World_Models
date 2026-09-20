"""Record protection and suspend only the obsolete orchestration process, not its experiment."""
import json,sys,hashlib,ctypes,subprocess,os
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from src.run_io import source_manifest,digest
from research_state import event,update
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=ROOT/'.research/experiment_only';protection=dest/'manuscript_protection.json'
    assert not protection.exists(),'Protection baseline already exists; never reset it'
    inventory={str(p.relative_to(ROOT.parent)).replace('\\','/'):sha(p) for p in (ROOT.parent/'Survey_paper').rglob('*') if p.is_file()}
    # Also retain hashes of existing prose outside Survey_paper.
    for p in ROOT.parent.glob('*.md'):inventory[str(p.relative_to(ROOT.parent))]=sha(p)
    started=now()
    protection.write_text(json.dumps({'protected_since_utc':started,'files':inventory,'absent_paths':['Survey_paper/Experiment_Results_Integration.md'],'policy':'no new or modified manuscript; only Experiment technical outputs'},ensure_ascii=False,indent=2),encoding='utf-8')
    gate=json.loads((ROOT/'config/charter_v1/gate.json').read_text(encoding='utf-8'))
    assert digest(source_manifest(ROOT))==gate['source_hash']
    proc=json.loads(subprocess.check_output(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process -Filter 'ProcessId=3956' | Select-Object ProcessId,ParentProcessId,@{n='created';e={$_.CreationDate.ToUniversalTime().ToString('o')}},CommandLine | ConvertTo-Json -Compress"],text=True,encoding='utf-8',errors='replace'))
    assert proc['ProcessId']==3956 and proc['ParentProcessId']==25488 and 'scripts/run_charter_batch.py' in proc['CommandLine'] and proc['created'].startswith('2026-09-18T22:11:38'),proc
    event({'event_id':'D-0003-writing-stop','decision_id':'D-0003','event_type':'decision','phase':'workflow_control','question':'Disable already-loaded automatic manuscript postprocessing without changing frozen science or interrupting active unit','evidence_refs':['scripts/run_charter_batch.py','scripts/collect_charter_results.py','.research/experiment_only/manuscript_protection.json'],'evidence_level':'inspected_artifacts','formal_exposure':'partial','exposed_run_ids':['formal_charter_v1_E1_61001'],'options':['edit frozen scripts (rejected: changes gate and does not affect loaded code)','suspend obsolete coordinator only; active child continues; validate at boundary and replace coordinator with technical-only wrapper'],'choice':'Suspend verified PID3956 only; preserve child28348/26056 and SUMO27600. External wrapper retains exact frozen computation and removes prose/mirror export only. Retire old coordinator after current unit exits and is checked.','rationale':'Parent has loaded old collector; text switches alone cannot revoke it. Process suspension prevents old call from executing immediately, while current training is untouched.','scope_affected':['workflow scheduling and output only'],'validation_plan':'all old coordinator threads suspended; child still live/output advances; frozen hashes unchanged; sandboxed collector test normal evidence output/no paper output; manuscript hashes checked at every boundary','revisit_condition':'workflow isolation failure or user explicit writing authorization','protocol_version':'charter_v1 unchanged','supersedes':'old concurrent-writing and automatic manuscript integration authorization'})
    control={'mode':'experiments_only','writing_authorized':False,'manuscript_export_enabled':False,'stop_after_experiments':True,'resume_requires_explicit_user_authorization':True,'effective_utc':started,'old_coordinator':proc,'old_coordinator_action':'suspend now; terminate only after active unit completion/check','active_original_run_id':'formal_charter_v1_E1_61001','active_original_launcher_pid':28348,'active_original_worker_pid':26056,'active_original_created_utc':'2026-09-18T22:11:41','scientific_protocol_changed':False,'source_hash':gate['source_hash']}
    (ROOT/'.research/WORKFLOW_CONTROL.json').write_text(json.dumps(control,ensure_ascii=False,indent=2),encoding='utf-8')
    from ctypes import wintypes
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE;k.CloseHandle.argtypes=[wintypes.HANDLE]
    n=ctypes.WinDLL('ntdll');n.NtSuspendProcess.argtypes=[wintypes.HANDLE];n.NtSuspendProcess.restype=ctypes.c_long
    h=k.OpenProcess(0x0800|0x1000,False,3956)
    if not h:raise ctypes.WinError(ctypes.get_last_error())
    try:
        status=n.NtSuspendProcess(h)
        if status!=0:raise RuntimeError(f'NtSuspendProcess returned {status}')
    finally:k.CloseHandle(h)
    update(writing_authorized=False,stop_after_experiments=True,workflow_control='.research/WORKFLOW_CONTROL.json',current_phase='formal_running_workflow_handoff',current_task='active unit continues; obsolete coordinator suspended',next_action='validate active unit, retire old coordinator, resume exact remaining units via experiment_only queue',latest_decision_id='D-0003',last_verified_utc=now(),E3_status='DEFERRED_LICENSE_UNVERIFIED')
    event({'event_id':'D-0003-suspension-outcome','decision_id':'D-0003','event_type':'outcome','result':'NtSuspendProcess succeeded for coordinator3956 only; experiment child not suspended','protected_since_utc':started,'validation':'frozen source SHA unchanged; baseline saved','next_action':'verify suspension and active child, install external wrapper'})
    print(json.dumps({'suspended_coordinator':3956,'protected_files':len(inventory),'effective_utc':started}))
if __name__=='__main__':main()
