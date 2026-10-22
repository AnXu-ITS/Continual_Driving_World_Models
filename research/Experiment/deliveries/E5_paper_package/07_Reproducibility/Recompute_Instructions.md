# Recompute Instructions (Windows, offline)

**Scope.** Everything here runs on a plain Windows machine with **numpy** and **matplotlib**.
No SUMO, no GPU, no CUDA, no model checkpoints, no internet.

**What "recompute" means here.** Re-deriving the reported statistics and figures from the
recorded per-bundle data. It does **not** mean re-running the simulation or retraining the world
model — see §5.

**Verified during packaging** on Python 3.11.9 / numpy 1.24.3 / matplotlib 3.9.2. The main
recomputation script returned **PASS**.

---

## 1. Setup

```bat
python -m pip install -r 07_Reproducibility\requirements-analysis.txt
```

`requirements-analysis.txt` pins only what is needed: `numpy`, `matplotlib`, and optionally
`pandas`. Nothing else is required, and no GPU package is needed.

If a package is missing, the scripts fail loudly with an import error rather than silently
producing a wrong number.

---

## 2. Recompute the main results

```bat
python 07_Reproducibility\recompute_main_results.py
```

It performs six steps and prints each one:

| Step | What it does |
|---|---|
| 1 | Verifies the **four key artefacts** against their recorded SHA256 prefixes |
| 2 | Recomputes the paired bundle effects for all four quantities × two contrasts |
| 3 | Recomputes the **bootstrap** intervals (10,000 replicates, seed 20261008) and compares them to the recorded ones |
| 4 | Reprints the Condition 1 probe with its control flags |
| 5 | Reprints the guard-rail investigation |
| 6 | Reprints the resource profiling with its scope label |

**Expected verdict:** `RECOMPUTATION VERDICT: PASS - every recomputed value matches the
recorded one`, and exit code `0`.

It writes `07_Reproducibility/recomputed_main_results.csv` with one row per
quantity × contrast: `mean`, `sd`, `boot_lo`, `boot_hi`, `n_positive`, `n_negative`,
`spans_zero`, and two agreement flags.

### The primary number you should see

```
R_N_pred   P-E   mean=+0.003917  [-0.000433, +0.008394]  spans 0   +15/-8
```

The script prints, immediately after, that this may **not** be written as no effect, equivalent,
a persistent improvement, or persistent harm.

---

## 3. Regenerate the figures

```bat
python 06_Figures\Editable_Source\make_fig_F1_formal_results.py
python 06_Figures\Editable_Source\make_fig_F2_v2_gates.py
python 06_Figures\Editable_Source\make_fig_F3_alignment.py
```

Each writes an **SVG** (vector, for editing) into `06_Figures/PDF_or_SVG/` and a **PNG**
preview into `06_Figures/PNG_Previews/`. Each script reads only files inside this package and
resolves its own paths, so it works from any working directory.

| Figure | Shows |
|---|---|
| **F1** | v1 formal results: per-bundle primary effects with the bootstrap band, the exact E−F control, the Condition 1 probe, the secondary quantities, and the evidence-boundary table |
| **F2** | v2 gates: Gate A PASS (mechanism engagement, identical initial states, response divergence) and Gate B FAIL (sensitivity, votes, flips, cost margins) |
| **F3** | the alignment defect and its fix, plus the readout response sweep |

These are **research material for secondary editing**, not a finished paper figure set.

---

## 4. Verify integrity

```bat
python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" <file>
```

Or check every file at once against `PACKAGE_SHA256SUMS.txt`. The four load-bearing artefacts
must match:

| File | SHA256 prefix |
|---|---|
| `independent_recomputation.json` | `0f9fcbcb42338fc5` |
| `check1_formal.json` | `9f5e7a208d6c8216` |
| `contract_guardrail_investigation.json` | `2881e6757d63f37f` |
| `latency_breakdown.json` | `4b3d026ebf3ef2fb` |

Step 1 of `recompute_main_results.py` performs exactly this check and reports per file.

---

## 5. What is NOT reproducible offline

| Task | Needs | In package? |
|---|---|---|
| Re-run the SUMO simulations | SUMO 1.27.1, the scenario definitions, the environment module | **No** |
| Retrain the base world model | the training corpora and a GPU | **No** |
| Retrain the v2 readout | `episodes_trainN_96.pt` (1.81 GB) | **No** — excluded, hash recorded |
| Re-derive per-episode geometry from pixels | `episodes_*.pt` (2.72 GB total) | **No** — excluded, hashes recorded |
| Reproduce the source-domain adaptation numbers | the robot-domain rollout data | **No** |
| Run the base world model forward | a checkpoint **and** torch | checkpoints partly included; torch not required for anything above |

**Do not describe this package as fully reproducible from scratch.** It is fully recomputable
**at the analysis level from the recorded data**, which is a narrower and accurate statement.
This is also distinct from retraining a world model from zero — nothing here attempts that.

`Missing_Large_Assets.md` lists every excluded large file with its size, SHA256, and whether it
affects recomputation or only full retraining.

---

## 6. A note on reproducing the bootstrap exactly

The interval is reproducible **exactly**, but only if two implementation details match the
original:

1. the generator is `np.random.default_rng(seed)` — the PCG64 **Generator** API, **not**
   `np.random.RandomState`;
2. the resample indices are drawn in **one vectorised call**,
   `rng.integers(0, n, size=(n_boot, n))`, not one draw per replicate.

Getting either wrong shifts the interval in the fourth decimal (for example
`[−0.000425, +0.008417]` instead of the recorded `[−0.000433, +0.008394]`). Both were got wrong
on the first attempt during packaging; `recompute_main_results.py` documents this in its
docstring and now matches the original, which is what makes the PASS verdict meaningful.

Resampling is over **bundles**, because §13 makes the bundle the independent unit. Resampling
episodes would understate the interval.

---

## 7. Suggested order of work

1. `README_START_HERE.md`
2. `08_Literature_and_Limitations/Claims_Evidence_Matrix.md`
3. `E5_FINAL_HANDOFF.md`
4. Run `recompute_main_results.py` and confirm **PASS**
5. Regenerate the three figures
6. `08_Literature_and_Limitations/Limitations_and_Invalidated_Claims.md` before drafting any
   limitations text
7. `07_Reproducibility/Data_Dictionary.md` when a field's meaning is unclear
