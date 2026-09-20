"""Finite closeout: wait for existing retry supervisor, regenerate and independently verify, then stop."""
import sys,time,os,msvcrt,json,math,csv
from pathlib import Path
from collections import Counter
from workflow import ROOT,AREA,load,write,sha,now,control,frozen,resolve_unit,protect_check,output_fence,ProcessHandle,event,update
from independent_closeout_audit import audit,dump_table,rows
from technical_delivery import build
OUT=ROOT/'results/charter_v1'

def parsed_rows(path,allow_truncated=False):
    data=[];malformed=[]
    if not path.exists():return data,[{'issue':'missing_file','path':str(path.relative_to(ROOT))}]
    with path.open('rb') as f:
        for line_no,line in enumerate(f,1):
            if not line.strip():continue
            try:data.append(json.loads(line))
            except (ValueError,UnicodeDecodeError):
                if not allow_truncated:raise
                malformed.append({'line':line_no,'bytes':len(line),'issue':'incomplete_or_invalid_record'})
    return data,malformed

def resource_accounting():
    gate,spec=frozen();attempts=load(AREA/'attempt_index.json');inventory=[];problems=[]
    selected=[(u,resolve_unit(u)['run_id'],True) for u in spec['units']]
    selected += [(next(u for u in spec['units'] if u['unit_id']==uid),a['original_run_id'],False) for uid,a in attempts['units'].items()]
    for u,rid,scientific in selected:
        path=ROOT/'runs'/rid
        tr,bad1=parsed_rows(path/'training_resources.jsonl',not scientific)
        arms,bad2=parsed_rows(path/'costs.jsonl',not scientific)
        pr,bad3=parsed_rows(path/'evaluation_resources.jsonl',not scientific)
        cl,bad4=parsed_rows(path/'closed_loop_episodes.jsonl',not scientific)
        issues=bad1+bad2+bad3+bad4;problems += [{'run_id':rid,**x} for x in issues]
        def measured_sum(rs,key):
            vals=[r[key] for r in rs if r.get(key) is not None]
            return math.fsum(vals) if vals else None
        unique={}
        for r in cl:
            if not r['evaluation_reused']:
                k=(r['evaluation_id'],r['episode_id']);assert k not in unique;unique[k]=r
        storage=sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
        peaks=[r['process_lifetime_peak_rss_bytes'] for r in tr+arms if r.get('process_lifetime_peak_rss_bytes') is not None]
        row={'unit_id':u['unit_id'],'run_id':rid,'group':u['group'],'seed':u['seed'],'selected_for_scientific_estimates':scientific,'status':'COMPLETE_ACCEPTED' if scientific else 'TECHNICAL_INTERRUPTION_PRESERVED','actual_updates_recorded':sum(r['actual_updates'] for r in tr) if tr else None,'training_update_seconds_recorded':measured_sum(tr,'update_wall_seconds'),'completed_arm_wall_seconds_recorded':measured_sum(arms,'total_wall_seconds'),'shared_M0_update_seconds_recorded':measured_sum([r for r in tr if r['arm']=='shared_M0'],'update_wall_seconds'),'prediction_evaluation_seconds_recorded':measured_sum(pr,'prediction_and_nll_wall_seconds'),'closed_planning_seconds_executed':measured_sum(unique.values(),'history_encoding_and_planning_wall_seconds'),'closed_environment_seconds_executed':measured_sum(unique.values(),'environment_step_wall_seconds'),'closed_records':len(cl),'closed_records_executed':len(unique),'closed_records_cached':sum(r['evaluation_reused'] for r in cl),'completed_arms_recorded':len(arms),'process_peak_rss_bytes_recorded':max(peaks) if peaks else None,'artifact_bytes_current':storage,'energy_joules':None,'unparsed_or_missing_record_count':len(issues),'coverage':'complete logged scopes; timings are overlapping components, not additive whole-run wall time' if scientific else 'partial observed records only; missing/unflushed work unknown, not zero'}
        inventory.append(row)
    assert len(inventory)==16 and sum(x['selected_for_scientific_estimates'] for x in inventory)==15
    summary={}
    for name,subset in [('accepted_runs',[r for r in inventory if r['selected_for_scientific_estimates']]),('interrupted_originals',[r for r in inventory if not r['selected_for_scientific_estimates']]),('all_attempts',inventory)]:
        summary[name]={'run_count':len(subset),'training_update_seconds_recorded':sum(r['training_update_seconds_recorded'] or 0 for r in subset) if all(r['training_update_seconds_recorded'] is not None for r in subset) else None,'actual_updates_recorded':sum(r['actual_updates_recorded'] or 0 for r in subset) if all(r['actual_updates_recorded'] is not None for r in subset) else None,'artifact_bytes_current':sum(r['artifact_bytes_current'] for r in subset),'closed_records_executed':sum(r['closed_records_executed'] for r in subset),'closed_records_cached':sum(r['closed_records_cached'] for r in subset)}
    result={'checked_utc':now(),'summary':summary,'runs':inventory,'malformed_or_missing':problems,'rules':['Retry and interrupted original both count toward resources, only selected retry counts toward scientific estimates.','Partial timing sums are measured lower bounds; unlogged work is unknown.','Training, arm, prediction and closed-loop timings overlap: do not sum timing columns.','No energy estimate; no zero imputation for unavailable measurements.','Artifact bytes are logical file sizes, not de-duplicated physical disk allocation.']}
    write(OUT/'technical_retry_accounting.json',result);dump_table('attempt_resource_accounting.csv',inventory)
    return result

def history_recount():
    summary=load(ROOT/'.research/history_strata/summary.json');source=ROOT/'.research/history_strata/rows.jsonl';counts=Counter(r['stratum'] for r in rows(source));assert dict(counts)==summary['counts']
    assert sha(ROOT/'runs/dev_history_ambiguity_20260918/trajectories.jsonl')==summary['input_sha256']
    result={**summary,'counts':dict(counts),'recounted_from_rows':True,'rows_path':str(source.relative_to(ROOT)),'rows_sha256':sha(source),'checked_utc':now()}
    write(OUT/'history_ambiguity.json',result);dump_table('history_ambiguity_strata.csv',[{'stratum':k,'dependent_origin_count':v,'scope':'development descriptive only; not independent samples; no primary exclusions'} for k,v in counts.items()]);return result

def finalize():
    lock=(AREA/'queue.lock').open('r+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    control();frozen();protect_check();output_fence()
    update(current_phase='FINAL_TECHNICAL_ACCEPTANCE',current_task='full raw-row regeneration and independent final audit',next_action='complete final validation and technical handoff, then stop',closeout_status='RUNNING',writing_authorized=False,stop_after_experiments=True,active_jobs=[])
    assert build(require_complete=True)
    report=audit(require_complete=True);resources=resource_accounting();history=history_recount()
    e=load(OUT/'evidence.json');e['technical_retry_accounting']='technical_retry_accounting.json';e['independent_final_validation']='INDEPENDENT_FINAL_VALIDATION.json';e['history_ambiguity_descriptive_strata']=history;write(OUT/'evidence.json',e)
    # Refresh figures only because evidence metadata hash changed, same frozen estimates.
    import subprocess
    subprocess.run([str(AREA/'plot_env/Scripts/python.exe'),str(AREA/'plot_technical.py'),str(OUT/'evidence.json')],cwd=ROOT,check=True)
    old=resources['summary']['interrupted_originals'];allres=resources['summary']['all_attempts']
    note=['','## Final technical verification','',f"Independent raw-row audit: PASS; {report['counts']['cells']} checkpoint/regime cells, {report['counts']['closed_episode_records']} closed-loop records. Three groups each contain exactly five independent seed bundles.",'','Delta E = FIFO minus Reservoir; Delta S = 100*(Reservoir minus FIFO). Equal origin→episode→ABA/BAB→seed weights; 10,000 seed-bundle resamples, RNG90219. Cached rows remain comparison records, not new independent samples. Driving failures remain in each60-episode denominator. Interrupted original is excluded from scientific estimates.','',f"Technical retry: one interrupted original plus one exact-config retry for the same E1_61005 seed. Interrupted recorded training updates: {old['actual_updates_recorded']}; recorded training-update time: {old['training_update_seconds_recorded']:.3f}s. All16 attempts recorded training-update time: {allres['training_update_seconds_recorded']:.3f}s. These are measured training scopes, not whole-run elapsed time; missing interruption overhead is unknown. Full resource details: technical_retry_accounting.json and tables/attempt_resource_accounting.csv.",'','Reproducible supplementary tables: per_seed_primary.csv, per_order_effects.csv, absolute_cell_metrics.csv, M0_relative_retention.csv, new_domain_adaptation.csv, stationary_controls.csv, recovery_curves.csv and history_ambiguity_strata.csv under tables/. Validation: INDEPENDENT_FINAL_VALIDATION.json and PACKAGE_VALIDATION.json.','', 'Interpretation boundaries: interval crossing zero is uncertainty, not proof of no effect. No equivalence or causal mediation claim, and no claim that prediction–decision decoupling has been proved. E3 remains DEFERRED_LICENSE_UNVERIFIED.']
    with (OUT/'RESULTS.md').open('a',encoding='utf-8') as f:f.write('\n'.join(note)+'\n')
    with (OUT/'EXPERIMENT_HANDOFF.md').open('a',encoding='utf-8') as f:f.write('\n独立收尾复算：PASS，720 个评价单元、43,200 条闭环记录，三组各5个独立种子。DeltaE/DeltaS 符号、等权层级、10000次配对种子bootstrap（RNG90219）、缓存与驾驶失败分母均核验。详见 INDEPENDENT_FINAL_VALIDATION.json。\n\n技术中断额外成本已从保留的原始资源行另行汇总到 technical_retry_accounting.json；只有完整重试参与科学估计，重试不增加种子数。日志缺失的开销保持未知。\n\n审查边界：区间跨零不等于无影响；不主张等效、因果中介或已证明预测—决策脱钩。完成后停止，等待用户优化审查和明确写作授权。\n')
    # Recheck the final rendered report after technical additions.
    report=audit(require_complete=True)
    v=load(OUT/'PACKAGE_VALIDATION.json');v['checks'].update(independent_raw_row_final_audit=True,technical_retry_costs_separately_accounted=True,history_strata_recounted_from_rows=True,all_three_groups_exactly_five_seed_bundles=True,final_results_rendered_numbers_verified=True)
    v['time']=now();v['independent_validation']='INDEPENDENT_FINAL_VALIDATION.json';write(OUT/'PACKAGE_VALIDATION.json',v)
    protect_check();frozen()
    # Final product checksum index excludes itself; raw/checkpoint hashes already indexed.
    products={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='final_product_hashes.json'}
    products.update({str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in AREA.glob('*.py')})
    write(OUT/'final_product_hashes.json',{'checked_utc':now(),'sha256':products})
    update(current_phase='WAITING_FOR_USER_OPTIMIZATION',current_task='E1/E2 fully closed out; E3 deferred',next_action='await_user_review_and_explicit_writing_authorization',writing_authorized=False,stop_after_experiments=True,closeout_required=False,closeout_status='PASS',closeout_validation='results/charter_v1/INDEPENDENT_FINAL_VALIDATION.json',active_jobs=[],pending_units=[],failed_units=[],blockers=[],recovery_pending={},last_verified_utc=now(),writing_protection_verified_utc=now(),technical_results_status='COMPLETE',latest_verified_evidence='results/charter_v1/PACKAGE_VALIDATION.json',technical_handoff='results/charter_v1/EXPERIMENT_HANDOFF.md')
    event({'event_id':'charter-v1-final-closeout-'+now(),'decision_id':'D-0005-final-closeout','event_type':'outcome','result':'PASS15/15; all three groups5/5; independent raw-row recomputation and rendered RESULTS verified; interrupted cost retained separately; E3 deferred; no manuscript changes; STOP','evidence_refs':['results/charter_v1/INDEPENDENT_FINAL_VALIDATION.json','results/charter_v1/technical_retry_accounting.json','results/charter_v1/final_product_hashes.json'],'next_action':'await_user_review_and_explicit_writing_authorization'})
    with (ROOT/'.research/EXEC_PLAN.md').open('a',encoding='utf-8') as f:f.write('\n## Final closeout accepted — '+now()+'\n\n15/15 units accepted; E1/E2small/E2large each5/5 independent seed bundles. Frozen raw-row collection fully regenerated, independent statistics and rendered report audit PASS; retry resource accounting includes preserved interrupted attempt, no added independent seed. Final outputs in results/charter_v1, independent and package validation PASS. E3 DEFERRED_LICENSE_UNVERIFIED. WAITING_FOR_USER_OPTIMIZATION; writing_authorized=false; stop_after_experiments=true. No further work without user instruction.\n')
    write(AREA/'CLOSEOUT_STATUS.json',{'checked_utc':now(),'phase':'COMPLETE_STOPPED','accepted_units':15,'validation':'results/charter_v1/INDEPENDENT_FINAL_VALIDATION.json'})
    write(AREA/'QUEUE_STATUS.json',{'checked_utc':now(),'phase':'WAITING_FOR_USER_OPTIMIZATION','accepted_units':15,'pid':None,'active_jobs':[]})
    print('FINAL_CLOSEOUT_PASS_STOP',flush=True)

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--resources-only':resource_accounting();return
    if len(sys.argv)>1 and sys.argv[1]=='--finalize-now':finalize();return
    # Adopt by PID AND creation time; never spawn another experiment.
    try:h=ProcessHandle(24504)
    except ProcessLookupError:h=None
    if h:
        assert h.created.startswith('2026-09-19T15:17:10'),'PID reused; refuse assumption'
        try:
            while h.running():
                control();protect_check();write(AREA/'CLOSEOUT_STATUS.json',{'checked_utc':now(),'phase':'WAITING_EXISTING_RETRY_SUPERVISOR','pid':os.getpid(),'watched_pid':24504});time.sleep(30)
        finally:h.close()
    finalize()
if __name__=='__main__':
    try:main()
    except Exception as exc:
        event({'event_id':'closeout-error-'+now(),'decision_id':'D-0005-final-closeout','event_type':'outcome','error':repr(exc),'next_action':'preserve evidence, inspect specific technical closeout failure; no scientific changes'})
        update(current_phase='BLOCKED_TECHNICAL_CLOSEOUT',closeout_status='FAILED',blockers=[repr(exc)],writing_authorized=False,stop_after_experiments=True,last_verified_utc=now())
        write(AREA/'CLOSEOUT_STATUS.json',{'checked_utc':now(),'phase':'FAILED','error':repr(exc)})
        raise
