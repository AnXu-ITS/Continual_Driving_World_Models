# E1/E2 technical result report

Status: COMPLETE; accepted units: 15/15.

This is an experiment audit report. Writing remains disabled. E3: DEFERRED_LICENSE_UNVERIFIED.

| Group | Metric | Paired mean | 95% seed-bundle percentile interval | Seeds |
|---|---|---:|---|---:|
| E1 | delta_E_m | 0.188078 | [0.15211097874823543, 0.22404449697961618] | 5 |
| E1 | delta_S_pp | 0 | [-2.166666666666667, 2.166666666666667] | 5 |
| E2small | delta_E_m | 0.174381 | [0.1331618875118697, 0.21560089325030435] | 5 |
| E2small | delta_S_pp | 1.66667 | [0.33333333333333337, 3.3333333333333335] | 5 |
| E2large | delta_E_m | 0.014378 | [0.006214649598217675, 0.022071115582663982] | 5 |
| E2large | delta_S_pp | 0.833333 | [-1.0, 3.3333333333333335] | 5 |

Frozen inference: 10,000 seed-bundle bootstrap draws, RNG90219; origins→episodes→ABA/BAB→seeds, equal at each level. Positive paired effects favor Reservoir. Five seed bundles limit precision; no equivalence or causal mediation claim.

Technical indexes: completion_manifest.json; validation/*.json; artifact_hashes.json; checkpoint_index.json; frozen_hashes.json. Raw rows reproduce effects, M0 changes, new/old-domain evaluation, stationary controls and return curves. CSV exports contain the same estimates, no new inferential scheme.

Cached closed-loop records: 15600; actual executions: 27600. Reused records do not increase independent n.

History diagnostic counts (dependent origins, development only): {'unpaired_or_insufficient': 774, 'matched_history': 160, 'diverged_history': 702}. Main-panel exclusions:0.

Resource fields distinguish replay payload, phase arrays, model/optimizer, process RSS/lifetime peak, caches, audit and archive. Energy and unused GPU measurements remain unavailable. Driving failures stay in denominators; technical failures/retries are indexed in DECISIONS and queue records.

E3 deferred because no verified licensed INTERACTION trajectories are available. No license acceptance or real-data result is inferred.

Technical retries: see attempt_resolution.json. Interrupted originals remain archived in place and excluded from scientific estimates. Retry is not an additional seed. Interrupted execution resource records are retained in the indexed original paths; completed-run resource tables alone do not include the full interruption overhead.

## Final technical verification

Independent raw-row audit: PASS; 720 checkpoint/regime cells, 43200 closed-loop records. Three groups each contain exactly five independent seed bundles.

Delta E = FIFO minus Reservoir; Delta S = 100*(Reservoir minus FIFO). Equal origin→episode→ABA/BAB→seed weights; 10,000 seed-bundle resamples, RNG90219. Cached rows remain comparison records, not new independent samples. Driving failures remain in each60-episode denominator. Interrupted original is excluded from scientific estimates.

Technical retry: one interrupted original plus one exact-config retry for the same E1_61005 seed. Interrupted recorded training updates: 21000; recorded training-update time: 1414.794s. All16 attempts recorded training-update time: 18997.156s. These are measured training scopes, not whole-run elapsed time; missing interruption overhead is unknown. Full resource details: technical_retry_accounting.json and tables/attempt_resource_accounting.csv.

Reproducible supplementary tables: per_seed_primary.csv, per_order_effects.csv, absolute_cell_metrics.csv, M0_relative_retention.csv, new_domain_adaptation.csv, stationary_controls.csv, recovery_curves.csv and history_ambiguity_strata.csv under tables/. Validation: INDEPENDENT_FINAL_VALIDATION.json and PACKAGE_VALIDATION.json.

Interpretation boundaries: interval crossing zero is uncertainty, not proof of no effect. No equivalence or causal mediation claim, and no claim that prediction–decision decoupling has been proved. E3 remains DEFERRED_LICENSE_UNVERIFIED.
