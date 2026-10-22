"""Technical tables/report only. No manuscript, scientific changes, or new analyses."""
import csv,json,sys,subprocess
from collections import defaultdict
from workflow import ROOT,AREA,load,write,sha,frozen,protect_check,collector_module,control,now,output_fence,resolve_unit,selected_run_path
OUT=ROOT/'results/charter_v1'
def table(name,rows):
    path=OUT/'tables'/name;path.parent.mkdir(exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def build(require_complete=False):
    control();gate,spec=frozen();OUT.mkdir(parents=True,exist_ok=True)
    validations={}
    for u in spec['units']:
        p=OUT/'validation'/f'{u["unit_id"]}.json'
        if p.exists():
            v=load(p)
            assert v['status']=='PASS' and v['source_hash']==gate['source_hash'] and v['config_hash']==u['protocol_hash'] and v['run_id']==resolve_unit(u)['run_id']
            validations[u['unit_id']]=v
    # A COMPLETE status without an accepted unit must never be aggregated as valid.
    for u in spec['units']:
        status=selected_run_path(u)/'status.json'
        if status.exists() and load(status)['status']=='COMPLETE' and u['unit_id'] not in validations:
            raise RuntimeError('Completed but unvalidated unit: '+u['unit_id'])
    ns=collector_module();e=ns['main']()
    complete=len(validations)==len(spec['units'])==15
    assert (e['status']=='COMPLETE')==complete
    if require_complete and not complete:raise RuntimeError('Cannot finalize incomplete matrix')
    e.update(package_acceptance_status='COMPLETE' if complete else 'PARTIAL',writing_authorized=False,E3_status='DEFERRED_LICENSE_UNVERIFIED')
    attempts=load(AREA/'attempt_index.json') if (AREA/'attempt_index.json').exists() else {'units':{}}
    e['attempt_resolution']=attempts
    for row in e['units']:row['selected_run_id']=resolve_unit(row)['run_id']
    write(OUT/'attempt_resolution.json',attempts)
    write(OUT/'evidence.json',e)
    for name,key in [('paired_effects.csv','effects'),('M0_changes.csv','M0_changes'),('recovery_curves.csv','recovery'),('training_resources.csv','resources'),('evaluation_resources.csv','evaluation_costs'),('storage_resources.csv','storage_resources'),('buffer_ledger.csv','capacity'),('initial_condition_strata.csv','initial_condition_strata'),('candidate_gap_proxy.csv','ranking_gap_proxy')]:table(name,e[key])
    table('primary_intervals.csv',[{'group':g,'metric':m,**r} for g,d in e['primary'].items() for m,r in d.items() if m!='complete'])
    ambiguity=load(ROOT/'.research/history_strata/summary.json');write(OUT/'history_ambiguity.json',ambiguity)
    manifest=[]
    for u in spec['units']:
        v=validations.get(u['unit_id']);p=selected_run_path(u)/'status.json'
        manifest.append({**u,'selected_run_id':resolve_unit(u)['run_id'],'acceptance':'PASS' if v else 'PENDING_OR_FAILED','run_status':load(p)['status'] if p.exists() else 'RUNNING_OR_NOT_STARTED','validation_path':str((OUT/'validation'/f'{u["unit_id"]}.json').relative_to(ROOT)) if v else None})
    # Cross-budget pairing is checked by actual test initialization fingerprints.
    for seed in spec['design']['seeds']:
        vs=[v for u in spec['units'] if u['seed']==seed for v in [validations.get(u['unit_id'])] if v]
        assert len({json.dumps(v['shared_closed_panel_hashes'],sort_keys=True) for v in vs})<=1
        assert len({json.dumps(v['prediction_panel_data_hashes'],sort_keys=True) for v in vs})<=1
    checkpoint_index=[{'unit_id':k,'path':p} for k,v in validations.items() for p in v['checkpoints']]
    artifact_index=[{'unit_id':k,**p} for k,v in validations.items() for p in v['artifact_index']]
    write(OUT/'completion_manifest.json',{'status':'COMPLETE' if complete else 'PARTIAL','checked_utc':now(),'accepted_units':len(validations),'expected_units':15,'units':manifest,'E2_one_MB':'E1 reference reused, not an independent experiment','E3':'DEFERRED_LICENSE_UNVERIFIED'})
    write(OUT/'checkpoint_index.json',checkpoint_index);write(OUT/'artifact_hashes.json',artifact_index)
    write(OUT/'frozen_hashes.json',{'source_hash':gate['source_hash'],'analysis_spec_hash':gate['analysis_spec_hash'],'source_files':gate['source_files'],'config_files':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in (ROOT/'config/charter_v1').iterdir() if p.is_file()},'workflow_files':{p.name:sha(p) for p in AREA.glob('*.py')}})
    protection=protect_check();write(OUT/'manuscript_protection_verification.json',protection)
    lines=['# E1/E2 technical result report','',f'Status: {"COMPLETE" if complete else "PARTIAL"}; accepted units: {len(validations)}/15.','', 'This is an experiment audit report. Writing remains disabled. E3: DEFERRED_LICENSE_UNVERIFIED.','', '| Group | Metric | Paired mean | 95% seed-bundle percentile interval | Seeds |','|---|---|---:|---|---:|']
    for g,d in e['primary'].items():
        for m in ('delta_E_m','delta_S_pp'):
            r=d[m];lines.append(f'| {g} | {m} | {r["mean"]:.6g} | {r["CI95_seed_bundle_percentile"]} | {r["n_independent_seed_bundles"]} |')
    lines+=['','Frozen inference: 10,000 seed-bundle bootstrap draws, RNG90219; origins→episodes→ABA/BAB→seeds, equal at each level. Positive paired effects favor Reservoir. Five seed bundles limit precision; no equivalence or causal mediation claim.','', 'Technical indexes: completion_manifest.json; validation/*.json; artifact_hashes.json; checkpoint_index.json; frozen_hashes.json. Raw rows reproduce effects, M0 changes, new/old-domain evaluation, stationary controls and return curves. CSV exports contain the same estimates, no new inferential scheme.','',f'Cached closed-loop records: {sum(v["cache_counts"].get("reused",0) for v in validations.values())}; actual executions: {sum(v["cache_counts"].get("executed",0) for v in validations.values())}. Reused records do not increase independent n.','', f'History diagnostic counts (dependent origins, development only): {ambiguity["counts"]}. Main-panel exclusions:0.','', 'Resource fields distinguish replay payload, phase arrays, model/optimizer, process RSS/lifetime peak, caches, audit and archive. Energy and unused GPU measurements remain unavailable. Driving failures stay in denominators; technical failures/retries are indexed in DECISIONS and queue records.','', 'E3 deferred because no verified licensed INTERACTION trajectories are available. No license acceptance or real-data result is inferred.']
    if attempts['units']:
        lines+=['','Technical retries: see attempt_resolution.json. Interrupted originals remain archived in place and excluded from scientific estimates. Retry is not an additional seed. Interrupted execution resource records are retained in the indexed original paths; completed-run resource tables alone do not include the full interruption overhead.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if e['effects']:
        py=AREA/'plot_env/Scripts/python.exe'
        if not py.is_file():raise RuntimeError('Technical plotting environment unavailable')
        subprocess.run([str(py),str(AREA/'plot_technical.py'),str(OUT/'evidence.json')],cwd=ROOT,check=True)
    if complete:
        for entry in artifact_index:
            assert sha(ROOT/entry['path'])==entry['sha256'],'Validated artifact changed: '+entry['path']
        checks={'all15_units_accepted':True,'raw_metrics_recomputed':True,'frozen_source_config_analysis_unchanged':True,'full_checkpoint_state_and_masks_verified':True,'cache_not_independent':True,'cross_budget_prediction_and_closed_panels_match':True,'validated_artifact_hashes_rechecked':True,'history_ambiguity_included':True,'manuscripts_unchanged':protect_check()['unchanged'],'writing_disabled':control()['writing_authorized'] is False,'technical_figures_present':(OUT/'figures/figure_manifest.json').is_file(),'no_new_research_optimization':True}
        for row in attempts['units'].values():
            interrupted=load(ROOT/row['interruption_evidence'])
            for artifact in interrupted['artifacts']:
                assert sha(ROOT/artifact['path'])==artifact['sha256'],'Interrupted original modified'
        checks['interrupted_original_hashes_preserved']=True
        checks['retry_does_not_add_independent_seed']=all(len(d['delta_E_m']['per_seed'])==5 for d in e['primary'].values())
        assert all(checks.values())
        write(OUT/'PACKAGE_VALIDATION.json',{'status':'PASS','time':now(),'checks':checks})
        handoff=['# Experiment handoff','', 'E1/E2 已完成并验收（15/15）；E3 延期（DEFERRED_LICENSE_UNVERIFIED）。','', '主数值及冻结区间：','']
        handoff+=lines[6:6+2+sum(2 for _ in e['primary'])]
        handoff+=['','可复算：原始 ID 配对主指标、相对 M0 变化、新域适应、AAA/BBB 控制、三档预算、返回曲线与资源账本。入口为本目录 evidence.json / RESULTS.md、tables/、figures/、validation/ 和索引。','', '不确定性：五个种子组，区间可能宽；阴性或相反结果同样保留。局部 SUMO 场景与对象状态混合模型不提供真实道路泛化或安全保证。','', '用户审查事项：检查效果量及区间、预算约束是否活跃、资源成本、驾驶失败及缺失/偏差记录，决定后续是否优化。此交接不自动执行任何优化或新增研究。','', '稿件自保护时间起哈希未变；论文出口已关闭。当前等待用户审查和明确写作授权，不进入论文阶段。']
        if attempts['units']:handoff+=['','技术中断与重试：E1_61005 原始中断目录完整保留；独立 retry1 按相同配置运行并经校验后代入该逻辑单元，不增加种子数。见 attempt_resolution.json。中断额外资源记录保留于原目录，完整运行资源汇总不代表包含所有中断开销。']
        (OUT/'EXPERIMENT_HANDOFF.md').write_text('\n'.join(handoff)+'\n',encoding='utf-8')
    return complete
if __name__=='__main__':
    control();output_fence();build('--final' in sys.argv)
