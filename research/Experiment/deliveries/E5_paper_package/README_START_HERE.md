# README — start here

**Package:** `E5_Continual_WM_Research_Paper_Package.zip`
**Purpose:** paper writing, results auditing, and figure production on a personal Windows PC.
**Status of the study:** `E5 = ARCHIVED_FOR_PAPER_WRITING`, `E5_v2 = NO_GO_FORMAL`,
`writing_authorized = false`.

This is a **paper-writing and audit package**, not an image of the experiment machine. It
contains every artefact needed to read the reports, recompute the main statistics, and redraw
the figures — and nothing that only serves to re-run the simulator.

---

## 1. Read these four files, in this order

| # | File | Why |
|---|---|---|
| 1 | `08_Literature_and_Limitations/Claims_Evidence_Matrix.md` | **Read before writing any number.** Which claims are formal, which are development-only, which are retracted. |
| 2 | `E5_FINAL_HANDOFF.md` | The study's story: what was done, what the result is, why v2 stopped. |
| 3 | `08_Literature_and_Limitations/Limitations_and_Invalidated_Claims.md` | The retraction history, so an old finding is not reused by accident. |
| 4 | `07_Reproducibility/Recompute_Instructions.md` | What you can recompute offline (a lot) and what you cannot (retraining). |

---

## 2. The one-sentence result, stated at its true strength

The **primary endpoint is undetermined**: `R_N_pred` for persistent-minus-episodic adaptation
has mean **+0.003917** with a bootstrap 95% interval of **[−0.000433, +0.008394]**, which
**spans zero**, with per-bundle signs of **+15 / −8**.

This may **not** be written as "no effect", "equivalent", "a persistent improvement", or
"persistent harm". See `Claims_Evidence_Matrix.md` §1.

---

## 3. Directory map

| Directory | Contents | Evidence level |
|---|---|---|
| `01_Study_Design/` | Design v2, frozen protocol, analysis spec, stopping rule, freeze manifest | Design record |
| `02_E5_v1_Formal_Results/` | The 23-bundle formal results, per-bundle cells, the four key JSONs, bundle panels | **FORMAL** (v1 only) |
| `03_E5_v2_Development/` | Gate A PASS, Gate B FAIL, geometry/planner fixes, A2 negative result, development log | **DEVELOPMENT_ONLY** |
| `04_Technical_Audits/` | Harness defects, geometry/stall audit, preparation report, technical handoff | Audit record |
| `05_Source_Code/` | v1 frozen source (62 files), v2 development source, all analysis scripts | Repro record |
| `06_Figures/` | Three figures in SVG + PNG, with their generating scripts | Derived from the above |
| `07_Reproducibility/` | Environment spec, seeds, hashes, data dictionary, recompute script | Repro record |
| `08_Literature_and_Limitations/` | Claims matrix, literature mapping, five paper PDFs, retractions | Writing aid |

**Never merge numbers across `02_` and `03_`.** The first is the frozen v1 matrix; the second
is an unreleased development revision that was never formally run.

---

## 4. The two things most likely to be misread

**a) `E5_v2` is development only.** It has **no** 23-bundle formal results. Its Gate B **FAIL**
is a statement about the *decision interface* — the speed channel moves the planner's task term
by only **0.01043 m/s** for a ±1.0 m/s² action change, so it cannot outvote the action penalty
(≈1.8). It is **not** a statement that persistent adaptation is ineffective.

**b) The safety channel was never active.** Across **4341 observations plus a 360-step
independent scan**, the true bumper clearance never fell below **13.17 m**, while the planner's
gap penalty activates only below **3 m**. The term was therefore **identically zero** in every
observed state. `GAP_MIN = 8.0` and `TTC_MIN = 1.5` are **independent contract thresholds** and
must not be confused with the planner's `gap_knee = 3.0`. See
`Claims_Evidence_Matrix.md` §3–§4 and `03_E5_v2_Development/A2_Nearfield_Negative_Result/`.

---

## 5. Offline recomputation — what works on a plain Windows machine

Verified on this machine with Python 3.11.9, numpy 1.24.3, matplotlib 3.9.2. See
`07_Reproducibility/requirements-analysis.txt`.

```bat
python 07_Reproducibility\recompute_main_results.py
python 06_Figures\Editable_Source\make_fig_F1_formal_results.py
python 06_Figures\Editable_Source\make_fig_F2_v2_gates.py
python 06_Figures\Editable_Source\make_fig_F3_alignment.py
```

`recompute_main_results.py` was run during packaging and its verdict is **PASS**: it
reproduces the paired bundle effects and the bootstrap intervals **exactly**, and verifies the
four key artefacts against their recorded SHA256 values.

Requires `numpy` and `matplotlib`. `pandas` is optional. **No SUMO, no GPU, no checkpoints.**

---

## 6. What is NOT possible from this package

| Task | Possible? | Why |
|---|---|---|
| Recompute bundle effects, bootstrap, tables | **Yes** | All recorded data is included |
| Redraw the figures | **Yes** | Scripts plus inputs included |
| Verify artefact hashes | **Yes** | SHA256 manifest included |
| Re-run the SUMO simulations | **No** | SUMO scenarios, the environment and the large raw episode tensors are not included |
| Retrain or continue adaptation | **No** | Training corpora are excluded (see `Missing_Large_Assets.md`) |
| Re-derive per-episode metrics from raw pixels | **No** | The 2.72 GB of raw pixel tensors are excluded; their hashes are recorded |

This is the deliberate boundary of a *paper-writing* package. It is **not** a claim of full
reproducibility from scratch, and it must not be described as one.

---

## 7. Integrity

- `PACKAGE_SHA256SUMS.txt` — SHA256 of every file in the package.
- `PACKAGE_MANIFEST.csv` — per-file size, hash, and original source path on the experiment
  machine.
- `07_Reproducibility/Source_Hashes/integrity-manifest.txt` — the original v1 freeze manifest.
- `07_Reproducibility/Missing_Large_Assets.md` — excluded large files with sizes and hashes.

The four load-bearing v1 artefacts are byte-identical to the frozen originals:

| File | SHA256 prefix |
|---|---|
| `independent_recomputation.json` | `0f9fcbcb42338fc5` |
| `check1_formal.json` | `9f5e7a208d6c8216` |
| `contract_guardrail_investigation.json` | `2881e6757d63f37f` |
| `latency_breakdown.json` | `4b3d026ebf3ef2fb` |

---

## 8. Standing constraints

- `writing_authorized = false` — this package is technical material, **not** permission to
  write paper prose, and it contains no paper text.
- **E1–E4 were never modified.**
- No new E5 experiment, no new training, and no new formal matrix was run to produce this
  package. It is a copy-and-document operation.
- The original research tree was **not** modified, moved, or deleted.
