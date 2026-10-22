"""One-time prospective research log initialization; never overwrite previous events."""
import json, sys, shutil
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.run_io import source_manifest, digest
now=datetime.now(timezone.utc).isoformat()
research=ROOT/'.research'; research.mkdir(exist_ok=True)
assert not (research/'DECISIONS.jsonl').exists()
roles={str(p.relative_to(ROOT)):json.loads(p.read_text(encoding='utf-8')).get('role') for p in ROOT.rglob('protocol_resolved.json')}
assert all(x in ('dev','preformal_dev') for x in roles.values()), roles
snapshot=research/'source_before_charter.zip'
import zipfile
with zipfile.ZipFile(snapshot,'x',zipfile.ZIP_DEFLATED) as z:
    for p in source_manifest(ROOT): z.write(ROOT/p,p)
state=dict(current_phase='implementation',current_task='paired analysis, recovery, resource accounting',next_action='implement D-0001',latest_verified_report='7TIV_Execution_Report_20260918.md',latest_decision_id='D-0001',active_protocol_version='unfrozen_vnext',protocol_hash=None,analysis_spec_hash=None,source_snapshot_or_commit=str(snapshot.relative_to(ROOT)),working_tree_state='no_git_repository; snapshot_saved',formal_access_state='unopened',first_formal_access_time=None,exposed_run_ids=[],active_jobs=[],completed_units=list(roles),pending_units=['analysis','ambiguity strata','recovery/resources','independent preformal','joint freeze E1/E2','E1/E2','manuscript'],failed_units=['runs/preformal_toy_vnext_20260918'],checkpoint_and_rng_resume_refs=[],readiness_path='readiness.json',blockers=[],deferred_work=['E3 pending licensed trajectory dataset'],resource_limits={'concurrent_experiments':1,'paid_resources':False,'stop_free_disk_below_GB':15},actual_resource_status={'checked_utc':now,'RAM_total_GiB':31.40,'RAM_available_GiB':16.69,'disk_free_bytes':shutil.disk_usage(ROOT).free,'GPU':'RTX 3060 Laptop 6144 MiB; no allocation','project_processes':[]},metadata_role_inventory=roles)
(research/'STATE.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
d=dict(event_id='D-0001-decision',decision_id='D-0001',event_type='decision',timestamp=now,phase='analysis_lock',question='Close remaining implementation without reopening completed feasibility',evidence_refs=['7TIV_Execution_Report_20260918.md','runs/preformal_sumo_cached_20260918','runs/dev_history_ambiguity_20260918','src/training/trainer.py','src/eval/audit_matrix.py'],evidence_level='inspected_artifacts',formal_exposure='unopened',options=['fixed common panel and training-only inference','retain seed-specific paired panels; infer seed bundles including train/panel variation'],choice={'inference':'seed-bundle bootstrap percentile 95%, 10000 draws RNG 90219; equal origins within episode, equal episodes, equal ABA/BAB within seed; controls separately; per-order and per-seed retained; no equivalence claim','pairing':'strict ID and mask agreement; reject missing/nonfinite pairs, preserve incomplete status; success discordant counts','ambiguity':'independent existing A/B trajectories; full 10 past transitions + current obs, past requested actions, all-valid masks, zero GRU initialization, common context; atol 1e-6 rtol 0; insufficient/unpaired retained; future difference outcome only','recovery':'M1 update 0 and every 250 updates through M2; predict all, closed loop endpoints only; no early stop','resources':'CPU one worker, stage data archive for exact phase replay; checkpoint model/optimizer/numpy/torch/buffer RNG and payload; sampled RSS and OS peak where available; no energy claim'},rationale='Preserves existing panels and question, respects shared data across methods/orders, avoids overlapping-origin pseudo-replication and new expensive simulator gates.',scope_affected=['training','analysis','audit','protocol'],validation_plan='hand-calculated ID pairing/shuffle/missing tests; RNG-neutral snapshots; replay state roundtrip; independent preformal complete path and raw-row recomputation',revisit_condition='implementation inconsistency, leakage or demonstrable validity error; never direction/significance',protocol_version='unfrozen_vnext',supersedes=None)
(research/'DECISIONS.jsonl').write_text(json.dumps(d,ensure_ascii=False)+'\n',encoding='utf-8')
(research/'EXEC_PLAN.md').write_text('''# T-IV execution plan (rolling)

Authority: [charter](../9TIV_Codex_Autonomous_Research_Charter.md). Latest recovered evidence: [report 7](../7TIV_Execution_Report_20260918.md). No project process active; metadata inventory finds only dev/preformal_dev. Existing feasibility and model-adequacy checks remain closed.

## Current sequence
1. Implement strict ID-paired estimates and seed-bundle intervals; independent history strata; recovery snapshots and measured resources (D-0001).
2. Run independent preformal_dev through the updated runner; validate masks, denominators, controls, snapshots, replay and resources.
3. Jointly freeze finite E1/E2 matrix with executable automated gate, then GO_FORMAL and run. Preserve old frozen.json.
4. Recompute effects, M0 changes, adaptation, controls, recovery, resources; integrate evidence and limitations into manuscript.
5. E3: inspect availability, explicitly defer if licensed dataset unavailable.

Completion follows charter §9.3, never a winner or significance target. Pending formal sizes will be decided from measured development cost before exposure. All changes and outcomes append to DECISIONS.jsonl; STATE.json is the restart index. No repeated numbered review reports.
''',encoding='utf-8')
print(json.dumps(state,ensure_ascii=False))
