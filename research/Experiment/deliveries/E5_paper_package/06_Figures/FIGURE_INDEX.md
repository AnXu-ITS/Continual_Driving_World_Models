# Figure Index

**Status of these files.** Research material for **secondary editing**, not a finished paper
figure set. Each figure is generated from data already inside this package, by a script that
also lives inside this package.

All three scripts were executed during packaging and produced both outputs. They require only
`numpy` and `matplotlib`.

---

## Regenerating everything

```bat
python 06_Figures\Editable_Source\make_fig_F1_formal_results.py
python 06_Figures\Editable_Source\make_fig_F2_v2_gates.py
python 06_Figures\Editable_Source\make_fig_F3_alignment.py
```

Each writes an SVG into `06_Figures/PDF_or_SVG/` and a 200-dpi PNG into
`06_Figures/PNG_Previews/`.

---

## F1 — `F1_v1_formal_results`

| | |
|---|---|
| Script | `06_Figures/Editable_Source/make_fig_F1_formal_results.py` |
| Outputs | `PDF_or_SVG/F1_v1_formal_results.svg`, `PNG_Previews/F1_v1_formal_results.png` |
| Evidence level | **FORMAL** (v1 only) |

**Inputs**

| File | Fields used |
|---|---|
| `02_E5_v1_Formal_Results/Independent_Recomputation/independent_recomputation.json` | `effects.R_N_pred["P-E"].values` (23), `.mean`, `.bootstrap`, `.n_positive`, `.n_negative`, `.sign_flips`; the same for `E-F`; `effects.transfer_S_pred`, `effects.return_N_pred`, `effects.R_N_geo` |
| `02_E5_v1_Formal_Results/Statistical_Analysis/check1_formal.json` | `E_delta_vs_ref_mean`, `E_delta_bootstrap`, `F_delta_vs_ref_mean`, `E_negative_bundles`, `n_bundles` |

**Panels**

| Panel | Shows |
|---|---|
| F1a | **Primary endpoint** per-bundle P−E effects, with the bootstrap band, annotated that the interval spans zero and signs are mixed → **direction undetermined** |
| F1b | **Procedural control** E−F, exactly zero by construction |
| F1c | **Condition 1** online paired probe: E vs the frozen reference, with F as control |
| F1d | Secondary quantities, all intervals including zero, with `R_N_geo` marked a restricted diagnostic |
| F1e | Evidence-boundary table |

**Caution.** F1 must not be drawn or captioned in a way that presents F1a as an improvement.
The annotation is part of the figure for that reason.

---

## F2 — `F2_v2_gates`

| | |
|---|---|
| Script | `06_Figures/Editable_Source/make_fig_F2_v2_gates.py` |
| Outputs | `PDF_or_SVG/F2_v2_gates.svg`, `PNG_Previews/F2_v2_gates.png` |
| Evidence level | **DEVELOPMENT_ONLY** — labelled as such in the figure title |

**Inputs**

| File | Fields used |
|---|---|
| `03_E5_v2_Development/Gate_A_PASS/gate_a_mechanism.json` | per candidate: `identical_initial_states`, `max_grid_diff`, `holds_N`, `holds_S`, `max_pos_diff`, `max_speed_diff` |
| `03_E5_v2_Development/Gate_B_FAIL/gate_b_planner.json` | `pred_speed_delta_mean`, `votes_low`, `votes_high`, `n_states`, `flips`, `flip_trials`, `margin_before_mean`, `margin_after_mean`, `predeclared` |

**Panels**

| Panel | Shows |
|---|---|
| F2a | Gate A: the S mechanism engages (243) while N never does (0) |
| F2b | Gate A: identical initial states under `shared_nearfield`, but **not** under the archived rule |
| F2c | Gate A PASS: neighbour response divergence under identical ego actions |
| F2d | Gate B: speed-channel sensitivity **0.01043 m/s** |
| F2e | Gate B FAIL: `a_low` wins **160/160**; **0/160** flips |
| F2f | The update **does** move the task term (margin 0.906 → 0.937) but never flips the winner |

**Caution.** The suptitle fixes `DEVELOPMENT_ONLY` and the footer states these are not 23-bundle
results. Keep both when adapting it.

---

## F3 — `F3_planner_alignment`

| | |
|---|---|
| Script | `06_Figures/Editable_Source/make_fig_F3_alignment.py` |
| Outputs | `PDF_or_SVG/F3_planner_alignment.svg`, `PNG_Previews/F3_planner_alignment.png` |
| Evidence level | **DEVELOPMENT_ONLY** |

**Inputs**

| File | Fields used |
|---|---|
| `03_E5_v2_Development/Gate_B_FAIL/planner_alignment_tests.json` | `test1_first_action_sensitivity.v1.dgap` (0.0), `.v2.dgap` (2.1871033), `passed`, `failures` |
| `03_E5_v2_Development/Geometry_and_Planner_Fixes/readout_action_response.json` | `sweep` (15 rows: `a`, `gap`, `rel`, `speed`, `accel`) |
| `03_E5_v2_Development/Geometry_and_Planner_Fixes/readout_local_slope.json` | `local_slopes` (three regions), `grid_min_action`, `speed_at_-4.5/0/2.6` |

**Panels**

| Panel | Shows |
|---|---|
| F3a | The decisive separation: v1 `0.00000000` vs v2 `2.187103` (synthetic); the real SUMO trajectory gave `2.59501648` |
| F3b | Alignment suite PASS |
| F3c | Readout speed response, original vs corrected: braking side **−0.344 → +0.020** |
| F3d | The 15-point response sweep: speed is **non-monotonic**, gap decreases monotonically |
| F3e | What the fix changed, v1 vs v2 |

**Caution.** `readout_action_response.json` still carries the **retracted** verdict string
"wrong sign". F3's footer says so explicitly. Do not reproduce that verdict in prose — see
`08_Literature_and_Limitations/Limitations_and_Invalidated_Claims.md` R1.

---

## Not yet drawn

Ranked by how much they would add, if you want more figures later. All are derivable from data
already in the package; none was drawn here because the instruction asked for the five named
priorities, of which F1 and F2 cover four.

| Candidate figure | Data available |
|---|---|
| Gate B per-state scatter (`pred_speed_low/high`, `cost_low/high`) | `gate_b_planner.json` → `per_state_sample` (8 rows only — the full 160 were not retained) |
| Low-speed recovery speed traces per method | not retained in JSON; only summaries |
| Readout held-out error by clearance bucket | `gap_label_characterisation.json` |
| Adaptation dose-response curve | `adaptation_dose_response.json` → `rows` (complete) |
| Task-term selectability by candidate set | `task_term_selectability.json` → `per_set` (complete) |

The last two have complete data and would make good additions.
