"""One experiment at a time; adopt existing child, retire old writer, stop after technical acceptance."""
import os,sys,time,subprocess,msvcrt,shutil
from workflow import ROOT,AREA,control,frozen,protect_check,output_fence,ProcessHandle,load,write,now,event,update
from acceptance import validate_unit
from technical_delivery import build
def progress(**fields):
    write(AREA/'QUEUE_STATUS.json',{'pid':os.getpid(),'checked_utc':now(),**fields})
def wait_handle(handle,unit):
    while handle.running():
        control();protect_check();progress(phase='ADOPTING_EXISTING_UNIT',unit_id=unit,existing_pid=handle.pid,created_utc=handle.created)
        time.sleep(30)
def retire_old():
    c=control()
    try:
        h=ProcessHandle(c['old_coordinator']['ProcessId'],terminate=True)
    except ProcessLookupError:return
    try:
        assert h.created.startswith('2026-09-18T22:11:38'),'Old PID was reused; do not terminate'
        h.terminate()
    finally:h.close()
    event({'event_id':'D-0003-retire-loaded-writer','decision_id':'D-0003','event_type':'outcome','result':'Old coordinator3956 retired only after adopted experiment process exited and validation was attempted. No training/SUMO process terminated.','next_action':'continue remaining frozen units via technical-only queue'})
def accepted(u):
    p=ROOT/'results/charter_v1/validation'/f'{u["unit_id"]}.json'
    if not p.exists():return False
    v=load(p)
    return v['status']=='PASS' and v['config_hash']==u['protocol_hash'] and v['source_hash']==frozen()[0]['source_hash']
def main():
    lock=(AREA/'queue.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    c=control();frozen();protect_check();output_fence()
    if load(ROOT/'.research/STATE.json').get('current_phase')=='WAITING_FOR_USER_OPTIMIZATION':
        progress(phase='WAITING_FOR_USER_OPTIMIZATION',message='No work restarted');return
    _,spec=frozen();first=next(u for u in spec['units'] if u['run_id']==c['active_original_run_id'])
    failed=[];completed=[]
    try:
        adopted=ProcessHandle(c['active_original_launcher_pid'])
    except ProcessLookupError:adopted=None
    if adopted:
        assert adopted.created.startswith(c['active_original_created_utc']),'Adopted PID reused; refuse'
        update(workflow_executor_pid=os.getpid(),workflow_executor_started_utc=now(),current_phase='formal_running_workflow_handoff',current_task=first['unit_id'],next_action='finish existing unit; validate; retire old coordinator; continue fixed queue',writing_authorized=False,stop_after_experiments=True)
        try:wait_handle(adopted,first['unit_id'])
        finally:adopted.close()
    status=ROOT/'runs'/first['run_id']/'status.json'
    try:
        if status.exists() and load(status)['status']=='COMPLETE' and not accepted(first):validate_unit(first)
    finally:retire_old()
    for u in spec['units']:
        control();frozen();protect_check()
        if accepted(u):completed.append(u['unit_id']);continue
        path=ROOT/'runs'/u['run_id'];status=path/'status.json'
        if status.exists() and load(status)['status']=='COMPLETE':
            validate_unit(u);completed.append(u['unit_id']);continue
        if path.exists():
            failed.append(u['unit_id'])
            event({'event_id':'D-0003-existing-incomplete-'+u['unit_id'],'decision_id':'D-0003','event_type':'outcome','result':'Existing incomplete attempt preserved; no duplicate or silent retry','unit_id':u['unit_id'],'status':load(status) if status.exists() else 'NO_FINAL_STATUS','next_action':'classify technical failure from logs/checkpoint; independent units continue'})
            continue
        if shutil.disk_usage(ROOT).free<15_000_000_000:
            update(current_phase='BLOCKED_RESOURCE',blockers=['Free disk below frozen15GB rule'],next_action='restore available resources then resume controlled queue; no source/data deletion',writing_authorized=False,stop_after_experiments=True,active_jobs=[]);return
        log=ROOT/'.research/formal_logs'/f'{u["unit_id"]}.log'
        cmd=[sys.executable,str(ROOT/'scripts/run_full_experiment.py'),'--env','sumo','--formal','--config',str(ROOT/u['config']),'--metrics',str(ROOT/'config/charter_v1/metrics.json'),'--gate',str(ROOT/'config/charter_v1/gate.json'),'--run-id',u['run_id']]
        with log.open('x',encoding='utf-8') as f:
            p=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            job={'pid':p.pid,'parent_pid':os.getpid(),'command':cmd,'cwd':str(ROOT),'run_id':u['run_id'],'started_utc':now(),'log':str(log),'status':'RUNNING'}
            update(current_phase='formal_running_experiments_only',current_task=u['unit_id'],active_jobs=[job],completed_units=completed,failed_units=failed,pending_units=[x['unit_id'] for x in spec['units'] if x['unit_id'] not in completed],next_action='validate units, technical package, then await user; writing disabled',writing_authorized=False,stop_after_experiments=True)
            while p.poll() is None:
                protect_check();progress(phase='RUNNING',unit_id=u['unit_id'],child_pid=p.pid,completed_units=completed,failed_units=failed)
                time.sleep(30)
            code=p.returncode
        if code!=0:
            failed.append(u['unit_id']);event({'event_id':'unit-process-failure-'+u['unit_id'],'decision_id':'D-0003','event_type':'outcome','result':'TECHNICAL_OR_ALGORITHMIC_FAILURE_REQUIRES_CLASSIFICATION','exit_code':code,'run_id':u['run_id'],'next_action':'retain logs; do not replace seed; continue independent units'})
        else:
            v=validate_unit(u);completed.append(u['unit_id'])
            event({'event_id':'unit-accepted-'+u['unit_id'],'decision_id':'D-0003','event_type':'outcome','result':'PASS','run_id':u['run_id'],'validation':f'results/charter_v1/validation/{u["unit_id"]}.json','next_action':'next frozen unit'})
        update(active_jobs=[],completed_units=completed,failed_units=failed,writing_authorized=False,stop_after_experiments=True)
        build()
    if failed:
        build();update(current_phase='BLOCKED_AWAITING_USER',current_task='partial experiment package; failed attempts retained',failed_units=failed,next_action='classify failures and original-config recovery; no writing',active_jobs=[],writing_authorized=False,stop_after_experiments=True);return
    assert build(require_complete=True)
    control();protect_check();frozen()
    event({'event_id':'D-0003-experiment-package-complete','decision_id':'D-0003','event_type':'outcome','result':'E1/E2 accepted15/15; E3 DEFERRED_LICENSE_UNVERIFIED; no manuscript edits; stop for user optimization','validation':'results/charter_v1/PACKAGE_VALIDATION.json','next_action':'await_user_review_and_explicit_writing_authorization'})
    update(current_phase='WAITING_FOR_USER_OPTIMIZATION',current_task='E1/E2 technical package accepted; E3 deferred',next_action='await_user_review_and_explicit_writing_authorization',writing_authorized=False,stop_after_experiments=True,active_jobs=[],completed_units=completed,pending_units=[],failed_units=[],formal_access_state='complete',last_verified_utc=now(),technical_handoff='results/charter_v1/EXPERIMENT_HANDOFF.md')
    progress(phase='WAITING_FOR_USER_OPTIMIZATION',accepted_units=15)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        event({'event_id':'experiment-only-queue-error-'+now(),'decision_id':'D-0003','event_type':'outcome','result':'CONTROLLED_QUEUE_STOPPED','error':repr(exc),'next_action':'inspect real active processes and saved artifacts; no duplicate launches or manuscript output'})
        update(current_phase='BLOCKED_TECHNICAL',blockers=[repr(exc)],writing_authorized=False,stop_after_experiments=True,next_action='inspect exact workflow failure and resume safely; writing remains disabled',last_verified_utc=now())
        raise
