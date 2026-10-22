# Data Dictionary

Every artefact a writer or auditor is likely to open, with its meaning, structure and the
specific fields that matter. Paths are relative to the package root.

---

## 1. The four load-bearing v1 artefacts

### 1.1 `02_E5_v1_Formal_Results/Independent_Recomputation/independent_recomputation.json`

`sha256 0f9fcbcb42338fc5…` — the independent recomputation of the whole matrix.

| Field | Meaning |
|---|---|
| `tag` | `"formal1"` |
| `n_bundles` | **23** — the number of independent statistical units |
| `bundles` | array of 23 bundle indices `0..22` |
| `recomputation_clean` | the recomputation agreed with the primary analysis |
| `construction_ok` | the paired design was constructed as specified |
| `effects` | **the main results**; four quantities × two contrasts |
| `resources` | `cells` (69), `deployment_episodes_total` (2484), `adaptation_gradient_steps_total` (94392), `per_cell_wall_s`, `adaptable_params` (52,240), `adaptable_fraction_of_predictor` (0.2326) |

**`effects` structure.** Keys are the four quantities:

| Quantity | Meaning | Role |
|---|---|---|
| `R_N_pred` | return-block latent prediction error | **PRIMARY** |
| `transfer_S_pred` | S-block latent prediction error | secondary |
| `return_N_pred` | return-block, alternative aggregation | secondary |
| `R_N_geo` | geometric readout error | **restricted diagnostic** |

Each holds two contrasts, `"E-F"` and `"P-E"`, each with:

| Field | Meaning |
|---|---|
| `values` | **23 per-bundle effects** — the raw material for any figure or table |
| `mean`, `sd` | mean and standard deviation over bundles |
| `ci95_t` | t-based 95% interval half-width |
| `bootstrap` | `lo`, `hi`, `mean_of_means`, `n_boot` (10000), `rng_seed` (20261008) |
| `sign_flips` | whether resampling flips the sign — **read this before claiming a direction** |
| `n_positive`, `n_negative` | per-bundle sign counts |

**Key values to quote.** `R_N_pred` `P-E`: mean **+0.0039173884**, bootstrap **[−0.0004328939,
+0.0083943046]**, **spans zero**, `+15/−8`, `sign_flips = true`. `R_N_pred` `E-F`: **exactly
0.0** on every field (F never adapts).

### 1.2 `02_.../Statistical_Analysis/check1_formal.json`

`sha256 9f5e7a208d6c8216…` — Condition 1, the online paired prediction probe.

| Field | Meaning |
|---|---|
| `bundles_with_both_arms` | 23 bundle indices with both arms present |
| `F_delta_vs_ref_mean`, `F_delta_vs_ref_max_abs` | **0.0** — the frozen control |
| `E_delta_vs_ref_mean` | **−0.0080558920** |
| `E_delta_vs_ref_sd` | 0.0035186 |
| `E_delta_ci95_t` | 0.0015217 |
| `E_delta_bootstrap` | `lo −0.0094780659`, `hi −0.0066514827`, `n_boot 10000`, `rng_seed 20261008` |
| `E_negative_bundles` | **23** of 23 |
| `cross_arm_F_mean`, `cross_arm_E_mean` | 0.0086030184 / 0.0084470554 — **UNCONTROLLED** |
| `cross_arm_controlled` | **false** — the file itself flags this |
| `control_mean_abs_action_diff` | **1.6578404 m/s²** |
| `control_episodes_identical` / `control_n_episodes` | **0 / 276** |

### 1.3 `02_.../Statistical_Analysis/contract_guardrail_investigation.json`

`sha256 2881e6757d63f37f…` — the safety contract investigation.

| Field | Meaning |
|---|---|
| `thresholds.gap_min_m` | **8.0** |
| `thresholds.ttc_min_s` | **1.5** |
| `flagged_cells` | **2** entries, each with `method`, `bundle`, `block`, `n_episodes`, `n_failed`, `failure_rate`, `mean_min_gap_m`, `mean_min_ttc_s` |
| `n_flagged`, `n_cells` | **2 / 207** |
| `interpretation` | states the contract is a **guard rail, not an endpoint** |

### 1.4 `02_.../Resource_Profiling/latency_breakdown.json`

`sha256 4b3d026ebf3ef2fb…` — post-formal latency profiling, **supplemental**.

| Field | Meaning |
|---|---|
| `supplemental` | true |
| `base_ckpt`, `base_sha256_prefix` | `…/bundle0/wm_base.pt`, `96cc03d6a8979db4` |
| `device`, `n_parallel_processes`, `cuda_synchronised` | `cuda`, **1**, **true** |
| `episodes_per_block` | 6 |
| `rows` | 9 rows: `method`, `bundle`, `wall_s`, `n_steps`, `n_adapt_calls`, `encode_per_step`, `plan_per_step`, `env_step_per_step`, `cycle_per_step`, `adapt_per_call` |
| `summary_by_method` | per method F/E/P: the five per-step timings plus `cycle_vs_dt_ratio` |
| `memory` | `peak_vram_allocated_MB` 151.28, `peak_vram_reserved_MB` 162.0, `peak_rss_MB` 1593.14 |
| `control_period_ms` | **500.0** |
| `latency_label` | "synchronous simulated plan-act-adapt (section 14); NOT a real-time vehicle claim" |
| `buffer_size` | "no long-term replay buffer (section 7 default)" |

**Scope conditions that must accompany any latency number:** three bundles, CUDA synchronised,
single process, and the source revision is the frozen v1 protocol.

---

## 2. Per-bundle and per-cell data

| Path | Contents |
|---|---|
| `02_.../Bundle_Level_Data/formal1_{F,E,P}_bundle{00..22}.json` | **69 cells** = 23 bundles × 3 methods. Each holds that cell's per-block metrics. These are the **minimal raw bundle-level data** from which the main statistics are formed. |
| `02_.../Raw_Metrics/formal1_probe/probe_*_bundle*.json` | **46 files** — the Condition 1 probe cells |
| `02_.../Raw_Metrics/bundles/bundle{0..4}/` | 20 files: `wm_base.pt` (base world model), `audit_panel.npz`, `audit_panel_S.npz` (N and S audit panels), `base_training_summary.json` |
| `02_.../Independent_Recomputation/guardrail_trajectory_check/` | 3 files — the independent trajectory check of the guard-rail events |

**Bundle → seed mapping:** bundle `b` uses seed window `700000 + 1000*b`; within a bundle the
blocks are N (`+0..11`), S (`+500..511`), N_return (`+900..911`).

---

## 3. E5 v2 development artefacts

All under `03_E5_v2_Development/`. **`DEVELOPMENT_ONLY` — never merge with `02_`.**

| File | Contents |
|---|---|
| `Gate_A_PASS/gate_a_mechanism.json` | `candidates` dict keyed by distribution name, each with `identical_initial_states`, `max_grid_diff`, `max_pos_diff`, `mean_pos_diff`, `max_speed_diff`, `mean_speed_diff`, `holds_N`, `holds_S`, `n_episodes`; plus `verdict` |
| `Gate_B_FAIL/gate_b_planner.json` | `n_states` 160, `votes_low` 160, `votes_high` 0, `pred_speed_delta_mean` **0.0104310**, `pred_speed_delta_min/max` −0.0493584 / +0.0557880, `alignment_holds` true, `flip_trials` 160, `flips` **0**, `margin_before_mean` **0.9061627**, `margin_after_mean` **0.9369780**, `realized_low` 160, `realized_high` **0**, `predeclared` {`a_low` −1.0, `a_high` +1.0}, `per_state_sample` (8 rows: `seed`, `step`, `pred_speed_low/high`, `pred_gap_low/high`, `cost_low/high`, `chosen`) |
| `Gate_B_FAIL/planner_alignment_tests.json` | `snapshot` `96cc03d6a8979db4`, `history` 3, `test1_first_action_sensitivity` {v1 `{dgap 0.0, dspeed 0.0}`, v2 `{dgap 2.1871033, dspeed 0.7669716}`}, `failures` [], `passed` **true** |
| `Geometry_and_Planner_Fixes/development_tests.json` | `results` with 8 keys: `1_solvability`, `2_adajepa`, `3_lifecycle`, `4_readout`, `5_update_reaches_planner`, `6_retention`, `7_interface`, `8_resources`; `failures` [], `passed` **true** |
| `Geometry_and_Planner_Fixes/readout_v2_96_training.json` | 96-episode model: `train_metrics`, `holdout_metrics`, `ratios`, `action_response`, `fit_diagnosis` (`underfitting`), `braking_side_slope` (+0.01991) |
| `Geometry_and_Planner_Fixes/readout_action_response.json` | `sweep` of 15 rows (`a`, `gap`, `rel`, `speed`, `accel`), `slope_gap`, `slope_speed`, `slope_accel`. **Its `verdict` string was RETRACTED — see the limitations file.** |
| `Geometry_and_Planner_Fixes/readout_local_slope.json` | 141-point sweep summary: `grid_min_action` +0.0642857, `grid_min_speed` 25.0148773, `speed_at_-4.5/0/2.6`, `local_slopes` (three regions), `whole_range_linear_slope`, and crucially `supported_claims` / `unsupported_claims` |
| `Geometry_and_Planner_Fixes/mask_backcompat.json` | proves the masked loss leaves v1 training bit-identical |
| `Geometry_and_Planner_Fixes/gap_term_reach.json` | the dormancy finding: true minimum clearance, count below the knee, predicted minimum, penalty as computed (**0.00**) |
| `Geometry_and_Planner_Fixes/gap_label_characterisation.json` | label distribution and the error floors (global-mean 34.783, speed-binned 27.344) |
| `Geometry_and_Planner_Fixes/m_enter_by_method.json` | per-method spontaneous low-speed entry (all **0%**), with `v1_stall_reference` {F 0.0, E 0.010, P 0.391} |
| `Geometry_and_Planner_Fixes/low_speed_diagnostic_v2.json` | sustained-press diagnostic: `entered_frac` and `recovered_frac` per method (all recovered **0%**) |
| `Geometry_and_Planner_Fixes/adaptation_dose_response.json` | `rows` over a strength ladder: `steps`, `lr`, `E_minus_F_divergence`, `P_minus_E_divergence`, `E_cmd_sd`, `P_cmd_sd` |
| `Geometry_and_Planner_Fixes/wm_v2_base_96.pt` | representative v2 checkpoint (96-episode readout) |
| `Geometry_and_Planner_Fixes/wm_v2_base_24ep.pt` | the superseded 24-episode checkpoint, kept as the record of the retracted finding |
| `A2_Nearfield_Negative_Result/nearfield_coverage.json` | `clearance_min` 15.43, `frac_below_3` **0**, `frac_below_8` **0**, `frac_below_20` 0.0043, per-cell breakdown, `verdict` |
| `A2_Nearfield_Negative_Result/nearfield_construction_check_NOTE.md` | the construction-check result, transcribed because the script wrote no JSON |
| `Development_Log/E5-v2-DEVELOPMENT-LOG.md` | the full round-by-round development log, including all self-corrections |

---

## 4. Figures

`06_Figures/Editable_Source/make_fig_F{1,2,3}_*.py` generate
`06_Figures/PDF_or_SVG/*.svg` and `06_Figures/PNG_Previews/*.png`.

| Figure | Consumes |
|---|---|
| `F1_v1_formal_results` | `independent_recomputation.json`, `check1_formal.json` |
| `F2_v2_gates` | `gate_a_mechanism.json`, `gate_b_planner.json` |
| `F3_planner_alignment` | `planner_alignment_tests.json`, `readout_action_response.json`, `readout_local_slope.json` |

---

## 5. Terminology

| Term | Definition |
|---|---|
| **Bundle** | the independent statistical unit; 23 of them. Episodes, candidates, checkpoints and latent patches are **forbidden** as replicates. |
| **Cell** | one (bundle, method) pair; 69 cells total |
| **Block** | one of N, S, N_return within a bundle; 12 episodes each |
| **R_N_pred** | the **primary** endpoint: return-block latent prediction error |
| **R_N_geo** | geometric readout error; **restricted diagnostic**, not a primary claim |
| **Condition 1** | the online paired prediction probe measured during S |
| **Guard rail** | the safety contract, evaluated but **not** an endpoint |
| **Gate A / Gate B** | v2 implementation-validity gates: mechanism distinguishability / decision-interface reach |
| **M_ENTER / M_STICK** | the two low-speed mechanisms: how often low speed is reached / whether it can be left |
| **gap_knee** | the planner cost's gap threshold, **3.0 m** — distinct from `GAP_MIN` |
| **GAP_MIN / TTC_MIN** | independent contract thresholds, **8.0 m** / **1.5 s** — distinct from `gap_knee` |
| **F / E / P** | Frozen / Episodic / Persistent — differing only in parameter persistence |
