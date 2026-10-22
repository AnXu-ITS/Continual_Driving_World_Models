# Claims–Evidence Matrix

**Purpose.** This matrix exists so that writing on a personal computer cannot accidentally
promote a development observation, an invalidated finding, or a guard-rail reading into a
scientific claim. Every row links to a real file in this package and a specific metric.

**Read the `Evidence level` column before using any number.** Three levels appear:

| Level | Meaning |
|---|---|
| `FORMAL` | Produced by the frozen 23-bundle v1 matrix and independently recomputed. Usable, within the stated interpretation. |
| `DEVELOPMENT_ONLY` | Produced by bounded E5 v2 development. Establishes only that an implementation property holds or fails. Never a result about method performance. |
| `INVALID / LIMITED / INSUFFICIENT` | Retracted, artefactual, or uncontrolled. Must not be used as support. |

**Standing constraints.** `writing_authorized = false`. `E5_v2 = DEVELOPMENT_ONLY`.
Final status `STOPPED_AT_GATE_B / NO_GO_FORMAL`. E1–E4 were never modified.

---

## 1. Primary and secondary endpoints

| Claim | Supporting artifact | Specific metric | Evidence level | Allowed interpretation |
|---|---|---|---|---|
| Persistent adaptation (P) differs from episodic adaptation (E) on the return-block latent prediction error | `02_E5_v1_Formal_Results/Independent_Recomputation/independent_recomputation.json` → `effects.R_N_pred["P-E"]` | mean **+0.003917**, bootstrap 95% **[−0.000433, +0.008394]**, per-bundle **+15 / −8** | `FORMAL` | **Direction undetermined.** The interval spans zero and signs are mixed. |
| There is no effect of persistence | same metric | interval contains zero | — | **NOT ALLOWED.** "Undetermined" is not "no effect", not "equivalent", not "persistent improvement", not "persistent harm". |
| Frozen baseline is an exact procedural control | same file → `effects.*["E-F"]` | mean and interval **exactly 0.000000** for all four quantities | `FORMAL` | Allowed: F never adapts, so E−F ≡ 0 by construction. This validates the harness, not a hypothesis. |
| Adaptation improves retention across the return block | same file → `effects.return_N_pred["P-E"]` | mean **−0.001951**, bootstrap **[−0.005249, +0.001142]**, **+8 / −15** | `FORMAL` | Not supported. Interval spans zero; the point estimate is negative. |
| The S-block shift is a composite of interaction and initial-state effects | `01_Study_Design/E5_Protocol_and_Analysis_Spec/analysis-spec.md`; `02_.../Raw_Metrics/formal1_probe/` | 2×2 cross measurement: initial-state components +0.90 / +0.13 m, response −0.16 / −0.93 m, total −0.03 m | `FORMAL` | Absolute N−S differences must **not** be attributed to the response mechanism alone. |

## 2. Condition 1 online paired probe

| Claim | Supporting artifact | Specific metric | Evidence level | Allowed interpretation |
|---|---|---|---|---|
| Episodic adaptation improves the latent prediction probe | `02_E5_v1_Formal_Results/Statistical_Analysis/check1_formal.json` | E delta vs frozen reference **−0.008056**, bootstrap **[−0.009478, −0.006651]**, negative in **23/23** bundles; F delta **+0.000000** | `FORMAL` (old implementation) | A gain at the **latent prediction layer only**, measured online during S, on the **v1 implementation**. |
| The same probe demonstrates a driving benefit | `.../check1_formal.json` → `cross_arm_*` | `cross_arm_controlled = false`; F mean 0.008603 vs E mean 0.008447 | `INVALID` for that purpose | Not allowed. The arms are **uncontrolled**; the file itself flags this. |
| The E and F arms are comparable in what they do | `.../check1_formal.json` → `control_*` | mean abs action difference **1.6578 m/s²**; identical-action episodes **0 / 276** | `FORMAL` | Not allowed as a controlled comparison: the methods behave differently by construction. |

## 3. Driving safety

| Claim | Supporting artifact | Specific metric | Evidence level | Allowed interpretation |
|---|---|---|---|---|
| Adaptation improves driving safety | `02_.../Statistical_Analysis/contract_guardrail_investigation.json` | **2 flagged cells / 207**; thresholds gap 8.0 m, TTC 1.5 s | `INVALID / LIMITED` | **Not allowed in any direction.** The file labels the contract a guard rail, not an endpoint. |
| The contract terms are actually exercised by the task | same file + `03_E5_v2_Development/Geometry_and_Planner_Fixes/gap_term_reach.json` | true clearance never below **13.17 m** over **4341** observations; below the 8 m threshold **0** times | `FORMAL` + `DEVELOPMENT_ONLY` | Allowed and important: the contract **never triggered**, so a null result here is uninformative about safety. |
| The 2 flagged cells are real safety violations | `02_.../Independent_Recomputation/guardrail_trajectory_check/`; `04_Technical_Audits/Geometry_and_Stall_Audit/TECHNICAL-AUDIT-geometry-and-stall.md` | after the −5.0 m bumper conversion: b09 N ep9 `7.930 → 2.930`; b20 S ep11 step23 `2.699 → −2.301` (**physically impossible → artefact**); step24 `7.949 → 2.949` (the only clean reading) | `INVALID / LIMITED` | At most **one** of the readings is trustworthy. Must not be reported as three violations. |

## 4. Geometry and the diagnostic quantities

| Claim | Supporting artifact | Specific metric | Evidence level | Allowed interpretation |
|---|---|---|---|---|
| The geometric readout tracks clearance and relative speed | `02_.../Raw_Metrics/bundles/*/audit_panel*.npz`; `.../independent_recomputation.json` → `effects.R_N_geo` | P−E mean **+14.924**, bootstrap **[+1.088, +31.579]**, +12 / −11 | `FORMAL` but `RESTRICTED DIAGNOSTIC` | **Not a primary claim.** The interval excludes zero but the spread is enormous and the geometry labels are known-defective (see next row). |
| The v1 geometric labels are fit for a scientific endpoint | `04_Technical_Audits/Geometry_and_Stall_Audit/TECHNICAL-AUDIT-geometry-and-stall.md`; `03_E5_v2_Development/Geometry_and_Planner_Fixes/gap_label_characterisation.json` | centre-minus-bumper offset **exactly 5.000 m** (min = mean = max); sentinel `60.0` disagreed on leader presence for 55.7% of steps; false closing speeds up to 77.6 m/s from missing identity continuity | `INVALID / LIMITED` | `R_N_geo` should be reported at most as a restricted diagnostic, never as a validated geometric result. |
| The geometry defects affected the primary latent endpoint | `04_.../TECHNICAL-AUDIT-geometry-and-stall.md` §Case determination | `BEVRenderer.render()` never reads the gap; `egocentric_geometry` has two production call sites, both only appending to a buffer | `FORMAL` | `R_N_pred` (latent space) is **unaffected**. This is why the primary endpoint survives the geometry defects while `R_N_geo` does not. |

## 5. E5 v2 development

| Claim | Supporting artifact | Specific metric | Evidence level | Allowed interpretation |
|---|---|---|---|---|
| E5 v2 supports a matched N/S interaction shift | `03_E5_v2_Development/Gate_A_PASS/gate_a_mechanism.json` | identical initial states (**max diff 0.00e+00**); S mechanism engaged **243** times vs N **0**; neighbour position divergence max **103.12 m**; same seeds, same exogenous ego actions | `DEVELOPMENT_ONLY` — **PASS** | Allowed: **design validity** — the two mechanisms are separable from identical starting states. |
| E5 v2 proves decision utility | `03_E5_v2_Development/Gate_B_FAIL/gate_b_planner.json` | speed-channel sensitivity **+0.01043 m/s** for a ±1.0 m/s² action change; `a_low` won **160/160**; winner flips **0/160**; realized `a_high` **0** | `DEVELOPMENT_ONLY` — **FAIL** | **Not allowed.** The task term cannot move an executable command; it is outvoted by the action penalty by roughly two orders of magnitude. |
| The planner action–prediction alignment is correct | `03_E5_v2_Development/Gate_B_FAIL/planner_alignment_tests.json`; `05_Source_Code/Analysis_Scripts/141-test-planner-alignment.py` | suite **PASS** (22/22); v1 `|dgap| = 0.00000000` vs v2 `|dgap| = 2.59501648` on a real SUMO trajectory | `DEVELOPMENT_ONLY` — PASS for alignment | Allowed: the temporal alignment defect is fixed. This is an implementation property, not a method result. |
| Adaptation updates reach the planner's task term | `03_.../Geometry_and_Planner_Fixes/development_tests.json` → `5_update_reaches_planner` | task-term movement **0.580535** against a candidate range of **0.018392** | `DEVELOPMENT_ONLY` | Allowed with care: expressible, but **not sufficient** to change the selected action (see Gate B). |
| The v2 near-field scenario improves interaction coverage | `03_.../A2_Nearfield_Negative_Result/nearfield_coverage.json` | min clearance **15.43 m** vs archived **13.17 m**; below 20 m on **6 / 1380** steps (**0.43%**); below the 8 m threshold **0**; below the 3 m knee **0** | `DEVELOPMENT_ONLY` — **negative** | **Not allowed.** Coverage was not established; the safety term stayed dormant. |
| A2 is a negative result that constrains the design | same file + `03_.../Development_Log/E5-v2-DEVELOPMENT-LOG.md` §9.4 | IDM steady-state headway ≈ `s0 + vT` ≈ **49 m** at the task's speed; sustained sub-8 m clearance implies collision risk | `DEVELOPMENT_ONLY` | Allowed: sustained near-field clearance is not achievable under physically credible car-following, so the safety term is dormant **by construction**, not by tuning failure. |

## 6. Adaptation mechanism

| Claim | Supporting artifact | Specific metric | Evidence level | Allowed interpretation |
|---|---|---|---|---|
| An AdaJEPA update changes the predictor | `03_.../Geometry_and_Planner_Fixes/development_tests.json` → `2_adajepa` | **14** predictor tensors moved; **0** encoder tensors moved; reset residue **0.000e+00**; **52,240 / 224,576 (23.26%)** adaptable | `DEVELOPMENT_ONLY` — PASS | Allowed: E5 is an explicitly **predictor-only** variant. |
| E and P differ in parameter persistence | same file → `3_lifecycle` | F adapt calls **0**; E **114**; P **114**; after the block E residual from base **0.000e+00** vs P **4.944e-02** | `DEVELOPMENT_ONLY` — PASS | Allowed: identical call counts make the comparison fair; the difference is persistence alone. |
| Method differences are behaviourally visible at the design adaptation strength | `03_.../Geometry_and_Planner_Fixes/adaptation_dose_response.json` | at 1 step / lr 5e-4: E−F **0.000000**, P−E **0.001972**; at 16 steps / lr 5e-3: **0.059167** / **0.035500** | `DEVELOPMENT_ONLY` | Allowed: the pathway is intact and dose-dependent. E−F = 0 is expected because E resets at each episode boundary. |
| The v1 stall was a property of persistent adaptation | `03_.../Geometry_and_Planner_Fixes/m_enter_by_method.json`; `.../low_speed_diagnostic_v2.json` | v2 entry rate **0%** for F, E, P; M_STICK recovery **0%** for all three under an identical press | `DEVELOPMENT_ONLY` | Allowed **with its limit stated**: the v1 stall is not reproducible in v2 and the v1 planner defect is the most economical explanation, but v1 and v2 differ in more than one respect, so the alignment cannot be isolated as the sole cause. |

## 7. Generalisation

| Claim | Supporting artifact | Specific metric | Evidence level | Allowed interpretation |
|---|---|---|---|---|
| Robotic world-model algorithms generally transfer to driving | `04_Technical_Audits/TRACK-A-POINTMAZE-STATUS.md`; `.../JEPA-TTT-VERIFICATION.md` | one predictor-only variant, one simulated driving task, untrained planner | `INSUFFICIENT` | **Not allowed.** No basis for generalisation. |
| The robot→driving transfer is demonstrated | `04_.../JEPA-TTT-VERIFICATION.md` | source-domain adaptation value across 3 episodes: **−242.5% / +40.4% / +88.9%** (mean **−13.6%**), explicitly not evidence of benefit | `INSUFFICIENT` | Not allowed. The recorded values do not support a benefit claim. |
| Persistence across episodes is novel to E5 | `08_Literature_and_Limitations/Source_Texts/_jepa-ttt-fulltext.txt` | JEPA-TTT §3.3 carry-over equation; Table A5 persistent **0.7292** vs reset **0.2890** | prior art | **Not allowed as novelty.** E5's contribution narrows to return-and-retention after N→S→N_return plus robot→AD transfer. |
| The method runs in real time on a vehicle | `02_.../Resource_Profiling/latency_breakdown.json` | cycle/step **22.5–26.6 s** against a 0.5 s control period; `latency_label` = "synchronous simulated plan-act-adapt; NOT a real-time vehicle claim" | `INVALID` for real-time | **Not allowed.** Section 14 permits only the synchronous simulated claim. |

---

## How to use this matrix

1. Before writing a sentence containing a number, find its row here.
2. If the row says `DEVELOPMENT_ONLY`, the sentence may describe an **implementation
   property** ("the alignment was corrected", "Gate B fails"), never a **method result**
   ("P retains better").
3. If the row says `INVALID / LIMITED / INSUFFICIENT`, do not use it as support at all. It may
   only appear in a limitations section describing what was retracted and why.
4. `02_E5_v1_Formal_Results` is v1 only. `03_E5_v2_Development` is v2 development only.
   **Never merge numbers across the two trees.**
5. The retraction history is in `08_Literature_and_Limitations/Limitations_and_Invalidated_Claims.md`.
