# E5 Supplement — Audit Response

**Companion to** `E5_Continual_WM_Research_Paper_Package.zip`.
**Responds to** `AUDIT_AND_TRANSFER_CHECKLIST.txt` (核验日期 2026-10-13), **E5-relevant items only**.
**Status unchanged:** `E5 = ARCHIVED_FOR_PAPER_WRITING`, `E5_v2 = NO_GO_FORMAL`,
`writing_authorized = false`.

This supplement contains **two prose corrections, one provenance reconstruction, and hash
indexes**. It contains no new experiment, no new training, no formal matrix, and no edit to any
frozen artefact.

---

## 1. What the checklist asked for, and what this delivers

| Checklist | Item | Outcome |
|---|---|---|
| **§五** | The handoff's resource table labels ~22.47/26.60/25.62 as **seconds**; the instrument source uses milliseconds | **CORRECTED** → `01_CORRECTIONS/CORRECTION_1_latency_units.md` |
| **§五** | `R_N_pred` is not a return-block error; the real definition is `N_after_S − N_before` | **CORRECTED** → `01_CORRECTIONS/CORRECTION_2_R_N_pred_definition.md` |
| **§三B** | formal-1 identity mapping | **DELIVERED**, and shown to be **self-recording in all 69 cells** → `02_Formal1_Identity_Mapping/` |
| **§三B** | "if no record existed, mark it 'historical gap, provenance reconstructed'" | **DONE explicitly** → identity mapping §6. No pre-freeze time was invented and no old manifest was relabelled |
| **§四3** | "all 23 groups' base checkpoint and audit panel SHA256" | **RESOLVED, premise corrected** → `03_Asset_Index/`. There is **1** shared checkpoint and **2** shared panels, not 23 sets, and all three are **already in the main package** |
| **§四4** | E5 v2 raw tensors: paths, sizes, SHA256 | **RECORDED**; inclusion decision justified → `05_Outstanding_Gaps/OUTSTANDING_GAPS.md` §3 |
| **§三C** | E5 final status summary | **PROVIDED** → `04_Status/E5_FINAL_STATUS_SUMMARY.md` |

---

## 2. The two headline findings

### 2.1 The unit error was real, and correcting it strengthens the conclusion

The instrument writes `timing_ms`, prints `ms`, and divides by `dt_ms = 500.0`. The ratio
confirms it independently: `26.598218 / 500.0 = 0.053196`, reproducing the recorded
`cycle_vs_dt_ratio` **0.0531964** exactly.

So the cycle times are **22.47 / 26.60 / 25.62 ms** against a 500 ms control period —
about **4.5–5.3%** of the period, not the ~2200–2660% that reading them as seconds implied.

### 2.2 The formal-1 identity is not missing — it is inside every cell

The checklist was right that the two `FREEZE-MANIFEST.json` files are **preformal-2** and
`integrity-manifest.txt` is **DEVELOPMENT**. But formal-1 self-identifies:

| Check | Result |
|---|---|
| Cells recording `protocol` | **69 / 69**, all exactly `"formal-1"` |
| Cells recording `base_sha256_prefix` | **69 / 69**, all `96cc03d6a8979db4` |
| Cells missing either field | **0** |
| Recorded prefix matches the checkpoint on disk | **exact match** |

**And there is no 23-checkpoint gap.** The runner pins one shared base
(`BASE_CKPT = bundle0/wm_base.pt`, *"FIXED for all formal"*), and both audit panels are
**byte-identical across all five bundle directories**, verified by hashing every copy. All three
files ship inside the main package at `02_E5_v1_Formal_Results/Raw_Metrics/bundles/bundle0/`.

So **nothing needed for statistical recomputation or forward evaluation of the primary metric
is missing.**

---

## 3. Contents

```
E5_Supplement/
├── README_START_HERE.md              ← this file
├── SUPPLEMENT_MANIFEST.csv
├── SUPPLEMENT_SHA256SUMS.txt
├── 01_CORRECTIONS/
│   ├── CORRECTION_1_latency_units.md
│   └── CORRECTION_2_R_N_pred_definition.md
├── 02_Formal1_Identity_Mapping/
│   ├── FORMAL1_IDENTITY_MAPPING.md
│   ├── formal1_identity_map.json     ← 69 cell hashes + shared assets + source hashes
│   ├── verify_formal1_identity.py    ← runnable check
│   ├── protocol/                     ← FORMAL-PROTOCOL, analysis-spec, stopping-rule
│   └── execution_source/             ← 103 runner, 104 launcher, 105 recompute, 110 latency
├── 03_Asset_Index/
│   └── asset_hash_index.json         ← shared base, panels, bundle dirs, v2 tensors
├── 04_Status/
│   └── E5_FINAL_STATUS_SUMMARY.md
└── 05_Outstanding_Gaps/
    └── OUTSTANDING_GAPS.md           ← incl. E3/E4 items not addressable from this host
```

---

## 4. Verify it

```bat
python 02_Formal1_Identity_Mapping\verify_formal1_identity.py ..\E5_Continual_WM_Research_Paper_Package
```

Expected: `VERDICT: PASS - formal-1 identity verified from the artefacts`.

Then verify this supplement's own files against `SUPPLEMENT_SHA256SUMS.txt`.

---

## 5. Scope boundaries, stated plainly

**This supplement does NOT address** the E3/E4 items in the checklist's §二 and §三A — those
artefacts live on a different host (`C:\Users\Sti\Desktop\E34\...`) and no copy exists here.
`05_Outstanding_Gaps/OUTSTANDING_GAPS.md` lists them so the boundary is explicit.

**This supplement does NOT change any scientific conclusion.** The primary endpoint remains
**direction undetermined** (P−E mean +0.003917, bootstrap 95%
[−0.00043289394183691754, +0.008394304637761744], per-bundle +15 / −8).

**Corrections are to prose only.** No JSON, checkpoint, panel or protocol file was modified.
The four load-bearing artefacts retain their recorded hashes.

**No new experiment, no training, no formal matrix.** Consistent with the checklist's own
statement that "负结果或区间跨零不是追加实验的理由".
