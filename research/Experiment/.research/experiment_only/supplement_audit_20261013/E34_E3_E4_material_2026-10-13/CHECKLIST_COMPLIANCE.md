# Checklist compliance report

Package: `E34_E3_E4_material_2026-10-13`
Source checklist: `99_original_checklist/AUDIT_AND_TRANSFER_CHECKLIST.txt`
Generated: 2026-10-13 (Asia/Singapore)

Status vocabulary:

- **INCLUDED** — present in this package, with size and SHA256 in `MANIFEST_FINAL.json`.
- **INDEXED** — payload deliberately not copied (P2 allowance); paths, sizes and complete
  SHA256 supplied instead.
- **OUT OF SCOPE** — belongs to E5, not E3/E4. Not addressed by this package.
- **OPEN** — needs a decision or action on the experiment machine; recorded, not fixed here.

Machine locations found for this build:

- E3 root: `C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e3_av2_v1`
- E4 root: `C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e4_long_wm_v1`

---

## §2 P0 — copy existing files only, no training

| # | Item | Required | Found | Bytes | Expectation | Status |
|---|---|---|---|---|---|---|
| 2.A | E3 `results/formal_matrix/units/*.csv` | 10 | 10 | 541,193,622 | 541,193,622 | **INCLUDED** (exact) |
| 2.B | E3 `results/formal_matrix/raw_predictions/**/*.npz` | 70 | 70 | 263,693,996 | 263,693,996 | **INCLUDED** (exact) |
| 2.C | `data/splits_formal/splits/split_manifest.parquet` | 1 | 1 | 21,859,364 | fixed SHA256 | **INCLUDED** (hash match) |
| 2.C | `data/inventory_hashed/inventory/scenario_inventory.parquet` | 1 | 1 | 57,371,074 | fixed SHA256 | **INCLUDED** (hash match) |
| 2.C | source notes, scenario ID / role / city mapping, duplicate-check ID list | — | partial | — | — | **OPEN** (see below) |
| 2.C | data licence / acquisition-source record | — | not found | — | — | **OPEN** (see below) |

A+B combined: 804,887,618 bytes, exactly the checklist's stated 805 MB pre-compression.
No AV2 raw corpus was moved back, as the checklist directs.

**Open detail for 2.C.** `data/splits_formal/splits/domains.json` and `split_report.json`
are included as the available scenario/domain mapping companions. A separate
licence/acquisition record was **not found on this machine**, so none is asserted here.
This package does **not** claim the licence was verified, and does not touch the
`charter_v1` historical E3 deferral record. Per checklist §2.C, "data downloaded/used" in the
package and the local `charter_v1` licence deferral are different pieces of evidence.

---

## §3 P1 — delivery provenance

| # | Item | Status | Where |
|---|---|---|---|
| 3.A | Unified final-export manifest + difference note | **INCLUDED** | `VERSION_DIFF_NOTES.md`, `MANIFEST_FINAL.json` |
| 3.A | Keep old manifest; do not overwrite frozen records | **HONOURED** | stale `artifact_hashes.json` copied as-is |
| 3.A | E3 frozen execution surface 19/20, `scripts/delivery_status.py` mismatch | **PARTIAL / OPEN** | current revision included at `01_P0_E3_formal/invalidated_evidence/scripts/delivery_status.py`; frozen revision or patch + event still owed |
| 3.A | E4 frozen source files 13/13 | **CONFIRMED** | matched during this build |
| 3.B | E5 formal-1 identity mapping | **OUT OF SCOPE** | E5, not E3/E4 |
| 3.C | E3 source invalidation record (`INVALIDATION.json` etc.) | **INCLUDED** | `01_P0_E3_formal/invalidated_evidence/` |
| 3.C | E4 probe recovery + memory-report repair records, backup index | **INCLUDED** | `03_P1_delivery_provenance/recovered_evidence/` |
| 3.C | GPU sharing time windows | **OPEN** | not located on this machine |
| 3.C | Final status summary while keeping historical `DEVELOPMENT` STATE | **PARTIAL / OPEN** | both `STATE.json` files included unchanged; summary still owed |

### The 12 export-layer deltas (checklist §3.A)

Reproduced independently during this build, and they are **exactly** the 12 named in the
checklist — no more, no fewer:

- **E3, 3 items** — `delivery_status.json`, `run.log`, `source_identity.json`
  (150 manifest entries: 147 match, 3 differ, 0 missing)
- **E4, 9 items** — `artifact_hashes.json` (self-referential), `completion_manifest.json`,
  `figures/fig2_probe_curves.png`, `figures/fig3_probe_aulc_decomposition.png`,
  `PACKAGE_VALIDATION_FORMAL.json`, `reports/independent_recomputation.json`,
  `reports/tables_and_figures.json`, `tables/probe_aulc_decomposition.csv`,
  `tables/probe_curves.csv`
  (112 manifest entries: 103 match, 9 differ, 0 missing)

Both old and new hashes for all 12 are tabulated in `VERSION_DIFF_NOTES.md`. No
line-ending conversion explains these, and this package does **not** conclude a scientific
data error from them.

---

## §4 P2 — full reproduction / long-term archiving

| # | Item | Required | Found | Bytes | Status |
|---|---|---|---|---|---|
| 4.1 | E3 `checkpoints/` | 50 | 50 | 7,431,189,387 | **INDEXED** (exact) |
| 4.2 | E4 `checkpoints/` | 60 | 60 | 17,046,903,612 | **INDEXED** (exact) |
| 4.1-4.2 | combined | — | 110 | 24,478,092,999 (~24.48 GB) | **INDEXED** |
| 4.3 | E5 23 formal base checkpoints + N/S audit panels | — | — | — | **OUT OF SCOPE** |
| 4.4 | E5 v2 three tensors (2,846,877,972 B) | — | — | — | **OUT OF SCOPE** |
| 4.5 | Real AV2 corpus, E4 trajectories, E5 rollouts | — | — | — | **OUT OF SCOPE** |

Every one of the 110 checkpoints was **re-hashed from disk** for this index — not merely
restated from a manifest — and all 110 match their recorded SHA256, with counts and byte
totals reproducing the checklist figures exactly. See `CHECKPOINT_INDEX.csv` /
`CHECKPOINT_INDEX.json`. The checklist permits the payload to remain on the experiment
machine with an independent backup provided path, size and complete SHA256 are supplied;
that condition is met. **Confirm the independent backup exists** — this package cannot
verify that remotely.

---

## §5 Documentation claims that need correction

| Item | Status |
|---|---|
| `E5_FINAL_HANDOFF.md` labels ~22.47/26.60/25.62 as seconds; source uses ms | **OUT OF SCOPE** (E5 doc fix, needs no new run) |
| `R_N_pred` described as "return-block error" is inaccurate | **NOTED** in this report; `N_after_S − N_before` is the actual recomputation definition |

No original package or manuscript file was modified by this build.

---

## Summary of what remains genuinely open

1. Confirm an **independent backup** of the 24.48 GB checkpoint payload on the experiment
   machine (checklist §4.1-4.2 allowance).
2. E3 `scripts/delivery_status.py` frozen revision or patch **plus** its event record (§3.A).
3. Final status summary reconciling the `DEVELOPMENT` `STATE.json` markers with formal
   completion and acceptance (§3.C).
4. Data licence / acquisition-source record for the AV2 material (§2.C).
5. E5-side items: formal-1 identity mapping (§3.B), base checkpoints and N/S panels (§4.3),
   v2 tensors (§4.4), corpus provenance (§4.5), and the two §5 wording corrections.

No item on this list requires a new experiment, a new seed, a metric change, a restart of
E5 v2, or an expanded run for significance.
