"""One-worker persistent local batch; exact frozen units, no adaptive research choices."""
import json,sys,subprocess,os,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.run_io import source_manifest,digest
from research_state import update,event,now
from validate_run import validate
from collect_charter_results import main as collect

def main():
    gate=json.loads((ROOT/'config/charter_v1/gate.json').read_text(encoding='utf-8'));spec=json.loads((ROOT/'config/charter_v1/analysis_spec.json').read_text(encoding='utf-8'))
    assert gate['status']=='GO_FORMAL' and digest(source_manifest(ROOT))==gate['source_hash']
    logs=ROOT/'.research/formal_logs';logs.mkdir(exist_ok=True)
    completed=[];failed=[]
    for index,u in enumerate(spec['units']):
        p=ROOT/'runs'/u['run_id']
        if (p/'status.json').exists() and json.loads((p/'status.json').read_text(encoding='utf-8')).get('status')=='COMPLETE':
            validate(p);completed.append(u['unit_id']);continue
        if p.exists():
            failed.append(u['unit_id']);event({'event_id':u['unit_id']+'-existing-incomplete','decision_id':'GO-FORMAL-v1','event_type':'outcome','result':'Existing incomplete unit preserved; no automatic overwrite/retry','next_action':'inspect failure and record same-config retry; independent units continue'});continue
        if shutil.disk_usage(ROOT).free<15_000_000_000:
            update(current_phase='paused_resource',blockers=['Free disk below frozen 15GB stop rule'],next_action='resume run_charter_batch.py after disk available',active_jobs=[]);return
        assert digest(source_manifest(ROOT))==gate['source_hash'],'Source changed after freeze; isolate formal branch'
        cmd=[sys.executable,str(ROOT/'scripts/run_full_experiment.py'),'--env','sumo','--formal','--config',str(ROOT/u['config']),'--metrics',str(ROOT/'config/charter_v1/metrics.json'),'--gate',str(ROOT/'config/charter_v1/gate.json'),'--run-id',u['run_id']]
        log=logs/(u['unit_id']+'.log')
        with log.open('x',encoding='utf-8') as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            job={'pid':proc.pid,'parent_pid':os.getpid(),'command':cmd,'cwd':str(ROOT),'run_id':u['run_id'],'log':str(log),'started_utc':now(),'status':'RUNNING'}
            update(current_phase='formal_running',current_task=u['unit_id'],next_action='complete frozen matrix then collect',active_jobs=[job],completed_units=completed,pending_units=[x['unit_id'] for x in spec['units'][index:]],failed_units=failed)
            code=proc.wait()
        if code==0:
            try:report=validate(p);completed.append(u['unit_id'])
            except Exception as exc:failed.append(u['unit_id']);report={'validation_error':repr(exc)}
        else:failed.append(u['unit_id']);report={'exit_code':code}
        event({'event_id':u['unit_id']+'-outcome','decision_id':'GO-FORMAL-v1','event_type':'outcome','command':cmd,'run_id':u['run_id'],'validation':report,'result':'COMPLETE' if u['unit_id'] in completed else 'FAILED','deviation':None if code==0 else 'retained failure; requires classification','next_action':'next frozen independent unit'})
        update(active_jobs=[],completed_units=completed,failed_units=failed)
    complete=collect()
    update(current_phase='formal_complete' if complete and not failed else 'formal_partial',current_task='analysis and manuscript integration',next_action='review results/charter_v1/evidence.json and manuscript; inspect any failed units',active_jobs=[],pending_units=[],failed_units=failed,completed_units=completed,formal_access_state='complete' if complete else 'partial')
if __name__=='__main__':
    try:main()
    except Exception as exc:
        event({'event_id':'batch-exception-'+now(),'decision_id':'GO-FORMAL-v1','event_type':'outcome','result':'BATCH_STOPPED','error':repr(exc),'next_action':'inspect saved process/status; do not change frozen scientific choices'})
        update(current_phase='batch_stopped',blockers=[repr(exc)],next_action='inspect process/status then resume exact frozen units')
        raise
