# Technical reproduction and acceptance

Scientific specification: `config/charter_v1/analysis_spec.json`. Original gate: `config/charter_v1/gate.json`. Original scripts and source snapshot remain byte-identical to the gate. All commands use `Experiment/` as working directory.

1. Check `.research/STATE.json`, `.research/WORKFLOW_CONTROL.json`, `.research/experiment_only/QUEUE_STATUS.json` and actual process creation times. Never duplicate a running experiment or supervisor.
2. Resume a stopped controlled supervisor: `C:\Users\xuan1\.venvs\rlvenv\Scripts\python.exe .research/experiment_only/run_experiments_only.py`. It skips accepted units and preserves incomplete attempts.
3. Recompute one finished unit: `C:\Users\xuan1\.venvs\rlvenv\Scripts\python.exe .research/experiment_only/acceptance.py E1_61001` (select an actual frozen unit ID). This resolves the selected attempt via attempt_index.json, checks raw rows and complete checkpoints, and writes a technical validation index. For E1_61005 the selected attempt is retry1; the interrupted original is retained and excluded.
4. Rebuild technical aggregates: `C:\Users\xuan1\.venvs\rlvenv\Scripts\python.exe .research/experiment_only/technical_delivery.py`. `--final` refuses an incomplete package. It never invokes the removed prose/mirror tail.
5. Plot existing estimates: `.research\experiment_only\plot_env\Scripts\python.exe .research/experiment_only/plot_technical.py results/charter_v1/evidence.json`. Plot dependencies are isolated from the training runtime; lockfile: `.research/experiment_only/plot_requirements.lock.txt`.

The output-only transformation has a saved patch and hashes; its numerical AST is asserted identical to the frozen collector after normalizing the sole input-path routing change for declared retries. The frozen logical analysis-spec hash is retained. A Python audit fence restricts write/mkdir/rename/delete to `Experiment/`. Missing or invalid workflow authorization fails closed. Direct legacy batch/collector entry points are retired; unchanged source is retained for provenance.

PARTIAL identifies incomplete matrices. Cached rows do not add seed bundles. Collisions, timeouts and unsuccessful merges remain in denominators. Technical failures, original-configuration retry relationships and invalid units remain in DECISIONS and validation indexes. E3 remains DEFERRED_LICENSE_UNVERIFIED.

After complete acceptance, the supervisor stops at WAITING_FOR_USER_OPTIMIZATION. These instructions do not authorize manuscript work or additional research optimization.

## Independent final closeout

- `.research/experiment_only/attempt_index.json` declares the original-to-retry relationship; `attempt_resolution.json` is its delivered copy. The interrupted original remains under its original run directory. It never contributes another scientific seed.
- Independently verify final raw rows and rendered RESULTS: `C:\Users\xuan1\.venvs\rlvenv\Scripts\python.exe .research/experiment_only/independent_closeout_audit.py`. This requires15 accepted units; `--partial` is only a development check on accepted units and is not final acceptance.
- After all experiments and supervisors have stopped, complete technical regeneration plus independent validation and retry resource accounting: `C:\Users\xuan1\.venvs\rlvenv\Scripts\python.exe .research/experiment_only/finalize_charter_closeout.py --finalize-now`. This takes the queue lock and never launches an experiment. Do not duplicate a running finalizer.
- Final acceptance evidence: `INDEPENDENT_FINAL_VALIDATION.json`, `PACKAGE_VALIDATION.json`, `technical_retry_accounting.json`, `final_product_hashes.json`, and `EXPERIMENT_HANDOFF.md`. Completed-run timing columns overlap and must not be summed as full elapsed time; interrupted costs are separate observed lower bounds, with unlogged costs unknown.
- `tables/per_seed_primary.csv`, `per_order_effects.csv`, `absolute_cell_metrics.csv`, `M0_relative_retention.csv`, `new_domain_adaptation.csv`, `stationary_controls.csv`, and `history_ambiguity_strata.csv` expose the frozen contrasts and descriptive strata. Existing recovery/resource tables remain available.
- Any manual regeneration changes product hashes; regenerate the complete technical closeout before relying on the final checksum index. No command authorizes training changes or manuscript outputs.
