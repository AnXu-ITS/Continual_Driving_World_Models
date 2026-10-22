# E1/E2 execution plan — EXPERIMENTS_ONLY

Latest authority: [experiment-only workflow](../TIV_Codex_Experiment_Only_Stop_Before_Writing.md). This replaces all concurrent-writing/automatic manuscript integration permissions, without changing frozen science. Actual control: [WORKFLOW_CONTROL](WORKFLOW_CONTROL.json); restart indexes: [STATE](STATE.json), [queue heartbeat](experiment_only/QUEUE_STATUS.json). Old plan retained as `experiment_only/EXEC_PLAN.before_workflow_stop.md`.

## Scope and stop condition

- Complete frozen15 units: E1 five seeds; E2small five; E2large five. E2's1MB reference reuses E1. No changes to scientific choices or outcome-driven retries/extensions.
- Writing paused: no manuscript drafting, revision, integration, compilation or export. Existing drafts preserved; hashes and effective time in `experiment_only/manuscript_protection.json`.
- E3 remains DEFERRED_LICENSE_UNVERIFIED, outside the E1/E2 completion denominator.
- After complete technical acceptance: WAITING_FOR_USER_OPTIMIZATION; writing_authorized=false; stop_after_experiments=true; next_action=await_user_review_and_explicit_writing_authorization. Further optimization does not authorize writing.

## Actual implementation

1. DONE: source/config/gate/logs/processes inspected. At takeover E1_61001 remained active and0 units accepted; live counts are in STATE, not this dated observation.
2. DONE: manuscript protection baseline at2026-09-18T22:35:37UTC (September19 06:35:37Singapore),11 existing files plus absent manuscript output path. Frozen source remains997fe9ba60200c66ffb3d3af1d447d4ff31cec4c40c2d8094c4f5bd4f85c540f.
3. DONE: verified old coordinator3956 suspended, all16 threads checked. Original experiment launcher28348/worker26056 and SUMO27600 continue. This immediately prevents already-loaded writing calls; a text switch alone would not.
4. RUNNING: technical-only supervisor adopts that same child, validates it at completion, then retires the old coordinator. It holds a singleton lock and runs remaining frozen units one at a time. Verify current PID and creation time using heartbeat and OS state before any recovery.
5. DONE: isolated output test executes the frozen numerical AST unchanged, omits the entire prose/mirror tail, rejects an actual manuscript-path write, and verifies unchanged manuscript hashes. Evidence: workflow_validation.json, collector_transform.json, collector_output_only.patch and protection_verification.json under experiment_only/. Original frozen scripts and gate not modified.

## Pending acceptance and technical package

- Recompute each unit using unchanged scientific validator plus full expected method/order/checkpoint matrix, episode counts, masked coverage, M0/frozen hashes, complete optimizer/RNG/replay state, actual cached-vs-executed counts and cross-budget panel hashes.
- Technical failures retain original attempts and require classification/original-config recovery. Driving collisions/timeouts/failed merges remain in denominators and do not trigger retries. Invalid/missing units remain PARTIAL.
- Preserve frozen origin→episode→order→seed weights and10,000-draw paired seed-bundle intervals. Include M0 changes, new-domain adaptation, stationary controls, budgets, return curves, history ambiguity and resource accounting. No new research optimization.
- Deliver only to results/charter_v1/: evidence.json, technical RESULTS.md, CSV tables, PNG/SVG/PDF technical plots, completion/validation/artifact/checkpoint indexes, hashes, PACKAGE_VALIDATION.json and final EXPERIMENT_HANDOFF.md.
- Current technical output is PARTIAL. Final handoff is produced only after all15 units and package checks pass. Manuscript hashes are checked every30seconds during monitoring and at boundaries/acceptance.

## Recovery entry and process ownership

Only authorized queue entry, working directory Experiment/:
`C:\Users\xuan1\.venvs\rlvenv\Scripts\python.exe .research/experiment_only/run_experiments_only.py`

Inspect actual processes/creation times first. Singleton lock rejects a duplicate supervisor. Accepted units are skipped; incomplete attempts preserved. Never directly invoke legacy scripts/run_charter_batch.py or scripts/collect_charter_results.py: their unchanged frozen source retains retired writing behavior.

Current supervisor logs: experiment_only/queue_r3.stdout.log and queue_r3.stderr.log. Initial workflow filename queue.py shadowed Python stdlib queue; that launcher failed before touching the experiment and was renamed. A later waiting supervisor was replaced before launching any experiment to load final validation checks. Both events are retained in DECISIONS; no experimental unit was restarted.

This finite local executor requires the computer/processes to remain available. No claim of indefinitely awake conversational monitoring or automatic model wake-up. On interruption inspect real artifacts, PIDs and errors before resuming.

## Retained baseline

Completed feasibility, SUMO adequacy, ambiguity and three preformal runs remain closed. Gate evidence records240 recomputed cells and24 tests. Existing manuscript sections are protected historical drafts, not pending writing work. Numerical authority remains config/charter_v1/analysis_spec.json, not older suggestions.

## Verified progress — 2026-09-19T01:58:36.927726+00:00

E1_61001 and E1_61002 accepted (96 cells each); E1_61003 running in the existing singleton queue. Old writing coordinator retired at the first accepted-unit boundary. Actual process identities/CWD, advancing CPU, frozen hashes and 11 protected manuscript hashes verified; no formal failures. Two-seed estimates remain PARTIAL and do not authorize any protocol change. Continue existing queue; E2 remains pending, E3 license-deferred. See STATE, DECISIONS and experiment_only/runtime_verification.json for live evidence.

## Algorithm-options assessment — 2026-09-19T02:04:34.096714+00:00

User requested an assessment of waiting versus optimization and external algorithms. Continue frozen E1/E2 unchanged; no additional runs authorized by this assessment. Source-grounded candidates and exposure status recorded in DECISIONS (algorithm-options event): WMAR/Continual-Dreamer for context, MIR as a bounded retrieval comparator, DER-style regression distillation and value-aware losses as adaptations. Current/replay mixing is already implemented; fixed planner has no learned actor. Any later extension is separate, post-exposure work requiring development-only tuning and independent evaluation. Writing remains disabled.

## Technical interruption and recovery — 2026-09-19T06:06:25.428006+00:00

4/15 accepted (E1_61001–61004); E1_61005 interrupted without final status after 12 partial arms. Supervisor/worker/SUMO absent and singleton lock free. Codex hang event at14:00:38 local is temporally associated; cause unproven. Original interrupted artifacts hashed and retained in place. Resume unaffected E2 through existing controlled queue, skipping accepted and incomplete units. Fifth E1 remains missing until separately indexed same-config retry and validation; frozen runner has no supported CLI resume. Do not mix partial original with retry or select by outcome. See interruption_E1_61005_20260919.json and DECISIONS. Four-seed delta_E=0.187821m, delta_S=-0.833333pp; success interval spans zero; PARTIAL.

## Final missing-unit recovery — 2026-09-19T15:17:10.128495+00:00

14/15 accepted: E1 four seeds and both E2 budgets five seeds each. Queue exited after E2 completion; old RUNNING heartbeat is stale. Independent full same-config E1_61005_retry1 selected solely because original suffered technical interruption. Original106 artifact hashes retained; no partial-original/retry mixing. Workflow-only attempt_index.json maps logical unit to retry; numerical AST unchanged except input path, frozen analysis spec hash retained. Existing14-unit estimates compared exactly unchanged; independent preformal fixture, invalid mapping rejection, and actual manuscript fence test PASS.

Recovery entry (Experiment cwd): C:\Users\xuan1\.venvs\rlvenv\Scripts\python.exe .research/experiment_only/recover_interrupted_unit.py . Holds same singleton lock, refuses overwriting existing partial retry, validates retry and entire technical package, then sets WAITING_FOR_USER_OPTIMIZATION. No further optimization/writing. Evidence: retry_workflow_validation.json and retry_workflow_release.json. Extra interrupted execution overhead is separate from completed-run resource tables.

## Explicit final-closeout mode — 2026-09-19T15:54:21.671115+00:00

Latest user requires final independent audit and technical retry accounting before handoff. Missing E1_61005 confirmed by manifest/validation/attempt mapping; retry1 is healthy, no duplicate launch. Independent raw-row audit PASS on existing14 units. Finite .research/experiment_only/finalize_charter_closeout.py waits for existing supervisor24504 (creation time verified), then takes queue lock, regenerates frozen evidence from all raw rows, independently verifies numerical and rendered outputs, accounts all16 attempts separately, recounts archived development ambiguity strata, records product hashes and stops at WAITING_FOR_USER_OPTIMIZATION. No new algorithms/scenarios or manuscript output. Validation before launch: closeout_workflow_validation.json.

## Final closeout accepted — 2026-09-19T17:00:37.608216+00:00

15/15 units accepted; E1/E2small/E2large each5/5 independent seed bundles. Frozen raw-row collection fully regenerated, independent statistics and rendered report audit PASS; retry resource accounting includes preserved interrupted attempt, no added independent seed. Final outputs in results/charter_v1, independent and package validation PASS. E3 DEFERRED_LICENSE_UNVERIFIED. WAITING_FOR_USER_OPTIMIZATION; writing_authorized=false; stop_after_experiments=true. No further work without user instruction.

## User-authorized private GitHub sync — 2026-09-20T14:04:39.637941+00:00

Verify current15/15 completion and immutable hashes, then push source/config/technical results/literature preparation to experiment-closeout-20260920. Preserve independent origin/main README history and all protected local bytes. Local raw runs and environments excluded; see Experiment/GITHUB_SYNC.md. No experiment restart, science change or writing authorization.
