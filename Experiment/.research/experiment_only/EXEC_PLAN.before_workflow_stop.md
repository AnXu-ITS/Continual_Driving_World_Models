# T-IV execution plan (rolling)

Authority: [charter](../9TIV_Codex_Autonomous_Research_Charter.md). Recovered baseline: [report 7](../7TIV_Execution_Report_20260918.md). Existing feasibility and model-adequacy checks remain closed. Current runtime truth is [STATE.json](STATE.json), not older numbered reports.

## Current sequence
1. **DONE** D-0001: strict ID-paired effects, seed-bundle intervals, discordance counts; independent ambiguity strata; recovery checkpoints including model/optimizer/numpy/torch/replay contents and RNG; measured process and separated training/prediction/planning/branch costs.
2. **DONE** independent preformal validation: `preformal_charter_41004_41005` (192 checkpoint/regime cells, 3,840 prediction origins, 576 closed-loop records), `preformal_charter_e2_41006` (24 cells), and final timing instrumentation `preformal_charter_instrumentation_41007` (24 cells). Raw aggregation, IDs, masks, M0, frozen hashes, return endpoints, updates and replay bounds pass. Four test files contain 24 test functions; exact serialized continuation and formal config tamper rejection pass.
3. **RUNNING** D-0002 / GO-FORMAL-v1: jointly frozen 15-unit matrix, [analysis spec](../config/charter_v1/analysis_spec.json), [executable gate evidence](../config/charter_v1/gate.json), source snapshot. First formal access: 2026-09-18 22:11:44 UTC = 2026-09-19 06:11:44 Singapore. Old `config/frozen.json` unchanged. Fixed seeds 61001–61005; E1 four methods/four orders/1MB; E2 two methods/two orders/0.25 and4MB, reusing E1 at1MB. A single persistent local batch schedules and validates each unit, then writes aggregate evidence and manuscript results. No outcomes have been used to change the protocol.
4. **IMPLEMENTED / RESULTS PENDING** `collect_charter_results.py` reconstructs effects, per-order controls, M0 changes/new-regime adaptation, recovery, discordance, descriptive initial-state strata and resources. Full matrix output will be `results/charter_v1/evidence.json` and `RESULTS.md`; manuscript results mirror goes to `Survey_paper/Experiment_Results_Integration.md`. Existing legacy plotting scripts are not the source of these new estimates.
5. **DONE (DEFERRED WITH REASON)** E3: no verified licensed trajectory dataset found in project inventory. No real-data transfer claim; does not block E1/E2.

## Reviewable manuscript and evidence

[Empirical sections](../../Survey_paper/Continual_Update_Empirical_Sections.md) now include motivation and the cited U01 contribution boundary, methods, frozen inference, recovery/resource definitions, ambiguity, and claim–evidence–scope map. Formal results are not fabricated. A10/S02 citations are grounded in existing source-located cards and labelled as such; this pass does not claim a new full-paper reread.

History strata reuse the archived trajectories, not another feasibility run: 160 matched, 702 diverged, 774 unpaired/insufficient origins; these are dependent descriptive origins. See [summary](history_strata/summary.json).

## Runtime, restart and deviations

The batch was launched hidden on this computer with stdout/stderr in `.research/formal_batch.*.log`, unit logs in `.research/formal_logs/`. STATE records batch/child PID, command, working directory, timestamps, unit and access scope. Initial cost allocation was 8–24 hours; this is an estimate, not a completion promise. The process can continue while the computer remains awake. There is no automatic conversational wake-up or cloud executor.

On recovery, inspect recorded PIDs and logs before launching anything. If a batch is absent, `python scripts/run_charter_batch.py` validates and skips completed units; it preserves existing incomplete units for explicit same-config retry classification. Never start a duplicate active batch. Runtime technical faults do not authorize changing seeds or removing driving failures.

Preserved technical failures: original September18 toy attempt; two gate attempts stopped before GO due Windows text encoding (including a failed inline quoting edit). UTF-8 reads fixed the gate, all acceptance assertions then passed. Candidate hash and descriptive strata metadata were corrected **before** formal exposure, with old versions preserved in source/config archives. See append-only DECISIONS.

Completion follows charter §9.3, never a winner or significance target. Pending formal sizes will be decided from measured development cost before exposure. All changes and outcomes append to DECISIONS.jsonl; STATE.json is the restart index. No repeated numbered review reports.
