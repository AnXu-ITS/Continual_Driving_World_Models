# Missing Large Assets

**Purpose.** This package is a paper-writing and audit package, not an experiment-machine
image. Three files under the v2 development tree were **excluded** because they alone total
**2.72 GB** of raw image tensors, which would have consumed the entire size budget while adding
nothing that the included JSON artefacts do not already provide.

Nothing was deleted. Every excluded file remains on the experiment machine and is listed here
with its path, size and SHA256.

---

## 1. Excluded files

| Package-relevant path (experiment machine) | Size (bytes) | SHA256 | Reason for exclusion | Affects recomputation? | Affects full retraining? |
|---|---|---|---|---|---|
| `/opt/e5/runs/v2_dev/episodes_trainN_96.pt` | 1,897,917,644 | `7531ca021277d023022c3f4df582b25fb7bf753582d1d40ba3b006e68ce3fe62` | 96 episodes of 5×224×224 float pixel tensors; ~1.81 GB alone | **No** — all derived metrics are in `collection_trainN_96.json`, `readout_v2_96_training.json` and `development_tests.json` | **Yes** — the v2 readout cannot be retrained without it |
| `/opt/e5/runs/v2_dev/episodes_trainN.pt` | 474,481,920 | `05c84f4b74f7361b5533bc8675b2f71a78d57577bea50ba3332ca2b0d16344b3` | the 24-episode training corpus, superseded by the 96-episode set | **No** | **Yes** for the superseded 24-episode checkpoint |
| `/opt/e5/runs/v2_dev/episodes_holdN_24.pt` | 474,478,408 | `ec4e77162528ca531707bb9d6a42b7a7f00b2970c8618659417c562d3a3b8213` | the held-out corpus; its **derived** held-out errors are included | **No** — held-out errors are recorded in `readout_v2_96_training.json` | **Yes** for re-deriving held-out metrics |

**Combined excluded size: 2,846,877,972 bytes (2.85 GB).**

### Why they are effectively incompressible
Each file is a dense float tensor of 224×224×5 frames. There is no long-range redundancy for
ZIP to exploit, so including them would have produced a roughly 2.7 GB archive and left almost
no room for the formal results, the figures, the sources and the paper PDFs.

### Budget arithmetic
| | Bytes | Decimal |
|---|---|---|
| Hard cap | 3,000,000,000 | 3.00 GB |
| This package (staged content, pre-ZIP) | ≈144,751,024 | ≈0.145 GB |
| Excluded tensors | 2,846,877,972 | 2.85 GB |
| If excluded tensors were included | ≈2.99 GB | at the cap with no margin |

The excluded tensors are therefore the difference between a package that fits with margin and
one that would have sat on the hard limit while carrying no additional analysable content.

---

## 2. Other deliberately excluded material

Recorded here for completeness. These are **not** part of the study's evidence.

| Category | Why excluded |
|---|---|
| Conda / virtual environments | Rebuildable from `Environment_Spec/`; large and machine-specific |
| pip cache, CUDA and PyTorch caches | Rebuildable; no evidentiary value |
| SUMO and MuJoCo installations | Publicly downloadable; not study evidence |
| MuJoCo and DINOv2 model download caches | Publicly downloadable weights |
| Repeated base-WM checkpoints | Five bundle checkpoints are included as representatives; the rest are near-duplicates |
| Intermediate debug logs | Not used in any result |
| Downloaded public datasets | Re-downloadable; the derived splits are documented in `Seed_and_Split_Manifest/` |
| Simulation videos | Reproducible from the scenarios; large |
| Git credentials, API keys, tokens | **Never included** |

---

## 3. What this means in practice

**Can be done offline, from this package:** recompute the paired bundle effects, reproduce the
bootstrap intervals exactly, rebuild the main results table, regenerate all three figures,
verify every artefact hash, and check the validity labels. This was **verified during
packaging** — `07_Reproducibility/recompute_main_results.py` returns **PASS**.

**Cannot be done offline, from this package:**
- re-running the SUMO simulations (needs SUMO, the scenario definitions and the environment);
- retraining the v2 readout or continuing adaptation (needs the excluded corpora above);
- re-deriving per-episode geometric metrics from raw pixels (needs the excluded tensors).

**Do not describe this package as fully reproducible from scratch.** It is fully recomputable
**at the analysis level**, and that is a narrower and accurate statement.

---

## 4. If the full assets are ever needed

The excluded files are intact at the paths above on the experiment machine. Transferring them
requires a separate medium; they will not fit in a package subject to the 3 GB cap. Their
SHA256 values are recorded so any future copy can be verified against this record.

Note also that the v2 development artefacts correspond to **`E5_v2 = DEVELOPMENT_ONLY`**. The
excluded corpora belong to a revision that reached `NO_GO_FORMAL`, so their value for
retraining is limited to reproducing the recorded development diagnostics.
