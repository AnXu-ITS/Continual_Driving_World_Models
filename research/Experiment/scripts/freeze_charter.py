"""Executable evidence-based release gate; failure leaves formal branch closed."""
import json,sys,hashlib,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.run_io import digest,source_manifest
from validate_run import validate
from research_state import event,update,now

def main():
    state=json.loads((ROOT/'.research/STATE.json').read_text(encoding='utf-8'))
    assert state['formal_access_state']=='unopened'
    assert hashlib.sha256((ROOT/'config/frozen.json').read_bytes()).hexdigest()=='5a3d81eb23596d818babebfed2429ac88bbccd60bc04433b883b2db6c069a13a'
    runs=['preformal_charter_41004_41005','preformal_charter_e2_41006','preformal_charter_instrumentation_41007']
    evidence=[]
    critical=['src/config.py','src/training/trainer.py','src/eval/audit_matrix.py','src/eval/ranking_diagnostic.py','src/eval/paired_analysis.py','src/resources.py','scripts/run_full_experiment.py']
    manifest=source_manifest(ROOT)
    for name in runs:
        p=ROOT/'runs'/name;assert json.loads((p/'status.json').read_text(encoding='utf-8'))['status']=='COMPLETE'
        protocol=json.loads((p/'protocol_resolved.json').read_text(encoding='utf-8'));assert protocol['role']=='preformal_dev'
        evidence.append({'run_id':name,'validation':validate(p)})
    # Updated formal gate/access bookkeeping is covered by final two-arm run; scientific code by both.
    last=json.loads((ROOT/'runs'/runs[-1]/'provenance.json').read_text(encoding='utf-8'))
    assert all(last['source_files'][f]==manifest[f] for f in critical), 'preformal source differs'
    last_path=ROOT/'runs'/runs[-1]
    resources=[json.loads(x) for x in (last_path/'evaluation_resources.jsonl').read_text(encoding='utf-8').splitlines()]
    assert resources and all(r['prediction_and_nll_wall_seconds']>=0 for r in resources)
    branch=[json.loads(x) for x in (last_path/'candidate_branches.jsonl').read_text(encoding='utf-8').splitlines()]
    assert branch and all(r['branch_seconds']>=0 and r['prediction_planning_seconds']>=0 for r in branch)
    assert json.loads((last_path/'candidate_manifest.json').read_text(encoding='utf-8'))['candidate_hash']==json.loads((ROOT/'config/charter_v1/metrics.json').read_text(encoding='utf-8'))['candidate_set_hash']
    tests=json.loads((ROOT/'.research/verification/tests.json').read_text(encoding='utf-8'));assert all(r['exit_code']==0 for r in tests)
    spec_path='config/charter_v1/analysis_spec.json';spec=json.loads((ROOT/spec_path).read_text(encoding='utf-8'))
    metrics=json.loads((ROOT/'config/charter_v1/metrics.json').read_text(encoding='utf-8'))
    assert len(spec['units'])==15
    for u in spec['units']:
        assert digest(json.loads((ROOT/u['config']).read_text(encoding='utf-8')))==u['protocol_hash']
        from src.config import Config
        from dataclasses import asdict
        cfg=Config.from_json(ROOT/u['config'])
        assert digest(asdict(cfg))==u['protocol_hash']
        assert cfg.env.dt*cfg.env.max_episode_steps==cfg.planner.violation_merge_timeout==30
        assert cfg.eval.seeds==[u['seed']] and cfg.model.hidden==64
        assert cfg.training.updates_per_phase==1000 and cfg.training.recovery_interval==250
        assert cfg.eval.n_test_episodes_per_regime==cfg.eval.n_prediction_episodes_per_regime==60
    gate={'status':'GO_FORMAL','ready_for_formal':True,'protocol_version':'charter_v1','protocol_hashes':[u['protocol_hash'] for u in spec['units']],
          'analysis_spec_path':spec_path,'analysis_spec_hash':digest(spec),'metrics_hash':digest(metrics),'source_hash':digest(manifest),'source_files':manifest,
          'validated_utc':now(),'evidence':evidence,'test_evidence':'.research/verification/tests.json','scope':'local automated acceptance, not independent preregistration'}
    import torch,numpy,platform,subprocess
    gate['environment']={'python':sys.version,'executable':sys.executable,'torch':torch.__version__,'numpy':numpy.__version__,'platform':platform.platform(),'SUMO_version':subprocess.check_output([str(Path.home()/'sumo/bin/sumo.exe'),'--version'],text=True).splitlines()[0],'device':'cpu','torch_threads':1}
    dest=ROOT/'config/charter_v1/gate.json';assert not dest.exists()
    dest.write_text(json.dumps(gate,indent=2),encoding='utf-8')
    with zipfile.ZipFile(ROOT/'config/charter_v1/source_frozen.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in manifest:z.write(ROOT/f,f)
    old=ROOT/'.research/readiness_before_charter_freeze.json';old.write_bytes((ROOT/'readiness.json').read_bytes())
    (ROOT/'readiness.json').write_text(json.dumps(gate,indent=2),encoding='utf-8')
    event({'event_id':'GO-FORMAL-v1','decision_id':'GO-FORMAL-v1','event_type':'decision','phase':'formal_release','question':'Release frozen E1/E2 matrix after independent validation','evidence_refs':[e['run_id'] for e in evidence]+['.research/verification/tests.json'],'evidence_level':'executed_check','formal_exposure':'unopened','options':['release','keep closed if any check fails'],'choice':'GO_FORMAL charter_v1 15 units','rationale':'All executable gates pass; feasibility/adequacy reused from inspected prior records','scope_affected':['E1','E2'],'validation_plan':'validate each unit; final cross-unit paired analysis','revisit_condition':'technical validity error only; preserve exposed data/version','protocol_version':'charter_v1','supersedes':None})
    update(current_phase='formal_ready',current_task='launch fixed batch',next_action='scripts/run_charter_batch.py',latest_decision_id='GO-FORMAL-v1',active_protocol_version='charter_v1',protocol_hash=digest(gate['protocol_hashes']),analysis_spec_hash=digest(spec),source_snapshot_or_commit='config/charter_v1/source_frozen.zip',working_tree_state='frozen source hash '+gate['source_hash'])
    print('GO_FORMAL',gate['source_hash'])
if __name__=='__main__':main()
