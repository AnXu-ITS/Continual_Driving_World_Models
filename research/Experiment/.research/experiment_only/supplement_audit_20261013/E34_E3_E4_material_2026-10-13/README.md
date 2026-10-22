# E3 / E4 supplementary material package (P0 + P1)

Generated 2026-10-13 from this machine's run directories:

- E3: `C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e3_av2_v1`
- E4: `C:\Users\Sti\Desktop\E34\continual_driving_extensions\extensions\e4_long_wm_v1`

Basis: `AUDIT_AND_TRANSFER_CHECKLIST.txt` (included at `99_original_checklist/`).

This package is a **record of material, not a result statement**. It does not modify the
original writing package, the frozen protocols, or any historical acceptance record.
`writing_authorized` remains **false**.

---

## 1. Why this package exists

The checklist's single most explicit debt was:

> §2.A/B — E3 `results/formal_matrix/units/*.csv` (10 files) and
> `results/formal_matrix/raw_predictions/**/*.npz` (70 files)

Those files were **absent from the delivered writing package** — confirmed: the package
`E34_writing_package_2026-10-12.zip` contains the 10 E3 unit `*.json` sidecars but **zero**
`units/*.csv`, **zero** `raw_predictions/*.npz` and **zero** checkpoints.

**The headline finding of this build: those files were not lost.** Every checklist P0 item
is present on this machine and matches the checklist's stated byte counts exactly:

| Checklist item | Required | Found here | Byte total | Checklist expectation | Match |
|---|---|---|---|---|---|
| §2.A E3 `units/*.csv` | 10 | **10** | 541,193,622 | 541,193,622 (~541.2 MB) | exact |
| §2.B E3 `raw_predictions/**/*.npz` | 70 | **70** | 263,693,996 | 263,693,996 (~263.7 MB) | exact |
| §2.C `split_manifest.parquet` | 1 | **1** | 21,859,364 | SHA256 frozen | **hash match** |
| §2.C `scenario_inventory.parquet` | 1 | **1** | 57,371,074 | SHA256 frozen | **hash match** |

So the P0 debt is a **delivery gap, not a data-loss gap**. No training or re-execution was
required or performed to produce this package — it is a copy of existing files.

Frozen hashes confirmed in place:

```
split_manifest.parquet       5800a3b470434df5d587772f031a0ecd05cd3a9395dc976312be85c958dd71eb  ✓
scenario_inventory.parquet   6f50da312e7682e46486670e3d3e90497d70920c6ff58d2347175e33d3566368  ✓
```

---

## 2. Scope of this package

Per the agreed scope decision (2026-10-13): **P0 + P1 only.**

- **Included:** P0 (the E3 sample-level recomputation material), plus P1 (delivery
  provenance, version-difference notes, recovery evidence, state summaries).
- **Not included:** P2 checkpoint payload — E3 50 checkpoints (7,431,189,387 B) and
  E4 60 checkpoints (17,046,903,612 B), together ~24.48 GB. Checklist §4.1/§4.2 explicitly
  allows these to stay on the experiment machine with an independent backup **provided
  paths, sizes and complete SHA256 are supplied**. That is satisfied by
  `CHECKPOINT_INDEX.csv` / `CHECKPOINT_INDEX.json`, which index all **110** checkpoints with
  freshly recomputed SHA256 and exact byte sizes.
- **Not in scope at all:** E5 material (§3.B, §4.3, §4.4) and real AV2 corpus transfer (§4.5).

Final size: see `MANIFEST_FINAL.json` (`n_files`, `total_bytes`).

---

## 3. Layout

```
00_README/                    orientation + the two frozen E3/E4 protocols and the
                              machine handoff (context for the file meanings)
MANIFEST_FINAL.json           every file in this package: size + SHA256 + source path
INVENTORY_FINAL.txt           the same listing, human-readable
CHECKLIST_COMPLIANCE.md       checklist item -> included / not-included-by-design / open
VERSION_DIFF_NOTES.md         §3.A deliverable: final export manifest + old -> new deltas
CHECKPOINT_INDEX.csv/.json    §4.1-4.2 deliverable: P2 index, 110 checkpoints, SHA256
REPRODUCE_VERIFY.py           re-verifies this package against MANIFEST_FINAL.json

01_P0_E3_formal/
  results/formal_matrix/
    units/*.csv                       <-- P0-A, the 10 sample-level files (541 MB)
    units/*.json                      the 10 sidecars the earlier package did ship
    raw_predictions/**/*.npz          <-- P0-B, 70 prediction archives (264 MB)
    PACKAGE_VALIDATION_FORMAL.json    remote acceptance record (PASS)
    artifact_hashes.json              the stale manifest (retained deliberately)
    completion_manifest.json, delivery_status.json, source_identity.json,
    formal_panel_gate.json, freeze_verification.json, audit_in_flight.json,
    run_attempt_index.json, throughput_accounting.json, run.log
    reports/  tables/  figures/
  data/
    splits_formal/splits/split_manifest.parquet      <-- P0-C (frozen hash verified)
    splits_formal/splits/{domains.json,split_report.json}
    inventory_hashed/inventory/scenario_inventory.parquet  <-- P0-C (frozen hash verified)
    splits/                       non-formal split context for comparison
  logs/   state/                 inventory logs, .research/STATE.json, DECISIONS.jsonl
  invalidated_evidence/          the invalidated pre-revision run's RECORDS
                                 (INVALIDATION.json etc.) - not its 2.4 GB payload
  results/preformal_unified_source/, results/preformal/

02_E4_formal/
  results/formal_matrix/         15/15 unit JSONs, probes, history/behavior eval,
                                 tables, figures, acceptance records (no .pt weights)
  runs/                          recovery/dev records incl. delivery_status_2026-09-21.json
  data_manifests/  protocol/  state/

03_P1_delivery_provenance/
  recovered_evidence/            E4 probe recovery + backups, E3 re-hash, pipeline state,
                                 reproducibility check, WORKFLOW_CONTROL/STATE summaries
  reproducibility_tooling/       make_package_validation.py, verify_guardrails.py,
                                 check_objective_deliverables.py
  reference_package_snapshot/    the E3 canonical-source protocol snapshot as delivered

04_P2_checkpoint_index/          (index files live at the package root)

99_original_checklist/           the checklist this package answers
```

---

## 4. What was verified while building this package

1. **E3 `results/formal_matrix` — 150 manifest entries checked on disk:**
   147 match, **3 differ**, 0 missing.
2. **E4 `results/formal_matrix` — 112 manifest entries checked on disk:**
   103 match, **9 differ**, 0 missing.
3. Those 3 + 9 are **exactly** the 12 artefacts the checklist §3.A names. No additional
   unlisted inconsistency was found. Detail and both hash values: `VERSION_DIFF_NOTES.md`.
4. **110/110 checkpoints** re-hashed from disk; counts and byte totals reproduce the
   checklist's figures exactly, and for E3 all 50 match their recorded manifest hash.
5. The three large CSV copies inside `formal_matrix_invalidated_by_source_revision/units/`
   were proved **byte-identical** to the formal P0-A units, so they were **not** duplicated
   into this package (saves ~155 MB). The invalidation *records* are included instead.

---

## 5. How to verify this package

```powershell
python REPRODUCE_VERIFY.py
```

It re-hashes every file listed in `MANIFEST_FINAL.json` and reports mismatches, missing
files and extras. For the two frozen parquet files it additionally asserts the checklist's
frozen SHA256 values.

---

## 6. Open items that are NOT resolved here

These need action on the experiment machine; they are recorded, not silently fixed.

1. **§3.A** The stale `artifact_hashes.json` in each run directory should be kept as-is and
   a *new* final-delivery manifest plus a reason/timestamp/decision note added. This package
   supplies a first-pass version of that note but should not be treated as the machine's
   authoritative record.
2. **§3.A** E3 frozen execution surface is 19/20: `scripts/delivery_status.py` differs.
   A frozen revision or a patch plus its event record is still required to state explicitly
   that the change is delivery-layer only.
3. **§3.B (E5)** formal-1 identity mapping — out of scope for this E3/E4 package.
4. **§3.C** `STATE.json` for E3 and E4 still carries `DEVELOPMENT` markers while formal
   completion and acceptance say otherwise. Both states are preserved here unchanged; the
   final status summary is still owed. Do not let the old label overturn the formal artifacts.
5. **§4.3-4.5** E5 base checkpoints / N-S audit panels, E5 v2 tensors, and AV2 source corpus —
   out of scope for this package.
6. **§5** The `E5_FINAL_HANDOFF.md` seconds-vs-milliseconds wording (~22.47/26.60/25.62 ms)
   is a documentation fix requiring no new runs. Out of scope here.

---

## 7. E4 recomputation shape (for the reviewer)

`02_E4_formal/results/formal_matrix/reports/independent_recomputation.json` records
`verdict = "PASS"` with `model_loaded: false` and `training_rerun: false`, sourced from
`probe_rows: 3000`, `history_rows: 300`, `behavior_rows: 300`. Those 3000 probe rows
aggregate to the **600** curve rows in `tables/probe_curves.csv` and the **20** pooled cells
in `tables/probe_aulc_decomposition.csv`.

As the checklist notes, this layer is recomputation **from saved evaluation rows** — not
from simulated trajectories, and not a model load. The 60 missing checkpoints would only
matter for a deeper re-simulation, not for this statistics layer.
