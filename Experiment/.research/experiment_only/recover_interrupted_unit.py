"""One predeclared technical retry, original config, then technical acceptance and stop."""
import os,sys,time,msvcrt,subprocess,shutil
from workflow import ROOT,AREA,control,frozen,protect_check,output_fence,load,write,now,event,update,resolve_unit,sha
from acceptance import validate_unit
from technical_delivery import build

def main():
    lock=(AREA/'queue.lock').open('r+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    control();gate,spec=frozen();protect_check();output_fence()
    if load(ROOT/'.research/STATE.json').get('current_phase')=='WAITING_FOR_USER_OPTIMIZATION':return
    original=next(u for u in spec['units'] if u['unit_id']=='E1_61005');u=resolve_unit(original)
    assert u['run_id']==original['run_id']+'_retry1'
    for other in spec['units']:
        if other['unit_id']==u['unit_id']:continue
        v=load(ROOT/'results/charter_v1/validation'/f"{other['unit_id']}.json")
        assert v['status']=='PASS' and v['run_id']==other['run_id'] and v['config_hash']==other['protocol_hash'] and v['source_hash']==gate['source_hash']
    interrupted=load(ROOT/'.research/experiment_only/interruption_E1_61005_20260919.json')
    for a in interrupted['artifacts']:assert sha(ROOT/a['path'])==a['sha256']
    run=ROOT/'runs'/u['run_id'];status=run/'status.json'
    if not run.exists():
        assert shutil.disk_usage(ROOT).free>=15_000_000_000
        cmd=[sys.executable,str(ROOT/'scripts/run_full_experiment.py'),'--env','sumo','--formal','--config',str(ROOT/u['config']),'--metrics',str(ROOT/'config/charter_v1/metrics.json'),'--gate',str(ROOT/'config/charter_v1/gate.json'),'--run-id',u['run_id']]
        log=ROOT/'.research/formal_logs'/f"{u['unit_id']}_retry1.log"
        with log.open('x',encoding='utf-8') as f:
            p=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            update(current_phase='formal_running_experiments_only',current_task='E1_61005_retry1',active_jobs=[{'pid':p.pid,'parent_pid':os.getpid(),'command':cmd,'cwd':str(ROOT),'run_id':u['run_id'],'started_utc':now(),'log':str(log),'status':'RUNNING'}],workflow_executor_pid=os.getpid(),workflow_executor_started_utc=now(),pending_units=['E1_61005'],blockers=[],next_action='validate exact-config retry; full technical package acceptance then wait for user; no writing',writing_authorized=False,stop_after_experiments=True)
            while p.poll() is None:
                control();protect_check();write(AREA/'QUEUE_STATUS.json',{'pid':os.getpid(),'checked_utc':now(),'phase':'RUNNING_TECHNICAL_RETRY','unit_id':u['unit_id'],'run_id':u['run_id'],'child_pid':p.pid,'accepted_units':14});time.sleep(30)
            assert p.returncode==0,f'Retry exited {p.returncode}; preserve without additional retry'
    assert status.exists() and load(status)['status']=='COMPLETE','Existing retry incomplete; never overwrite'
    validate_unit(u)
    event({'event_id':'unit-accepted-E1_61005-retry1','decision_id':'D-0004-retry-index','event_type':'outcome','run_id':u['run_id'],'result':'PASS; original interrupted attempt preserved; one logical seed','validation':'results/charter_v1/validation/E1_61005.json'})
    assert build(require_complete=True)
    control();frozen();protect_check()
    state=load(ROOT/'.research/STATE.json');history=state.get('historical_failed_attempts',[])
    if original['run_id'] not in history:history.append(original['run_id'])
    update(current_phase='WAITING_FOR_USER_OPTIMIZATION',current_task='E1/E2 technical package accepted; E3 deferred',next_action='await_user_review_and_explicit_writing_authorization',writing_authorized=False,stop_after_experiments=True,active_jobs=[],completed_units=[x['unit_id'] for x in spec['units']],pending_units=[],failed_units=[],historical_failed_attempts=history,recovery_pending={},blockers=[],formal_access_state='complete',last_verified_utc=now(),technical_handoff='results/charter_v1/EXPERIMENT_HANDOFF.md',technical_results_status='COMPLETE')
    event({'event_id':'E1-E2-package-accepted-after-technical-retry','decision_id':'D-0004-retry-index','event_type':'outcome','result':'15/15 accepted; E3 deferred; writing disabled; wait for user','validation':'results/charter_v1/PACKAGE_VALIDATION.json'})
    write(AREA/'QUEUE_STATUS.json',{'pid':os.getpid(),'checked_utc':now(),'phase':'WAITING_FOR_USER_OPTIMIZATION','accepted_units':15})
if __name__=='__main__':
    try:main()
    except Exception as exc:
        event({'event_id':'retry-wrapper-error-'+now(),'decision_id':'D-0004-retry-index','event_type':'outcome','error':repr(exc),'next_action':'inspect live processes and artifacts; do not overwrite or launch duplicates'})
        update(current_phase='BLOCKED_TECHNICAL',blockers=[repr(exc)],last_verified_utc=now(),writing_authorized=False,stop_after_experiments=True)
        raise
