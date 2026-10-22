# Outstanding gaps, and what can and cannot be addressed from this machine

This supplement responds to the E5-relevant items of `AUDIT_AND_TRANSFER_CHECKLIST.txt`.
Several checklist items concern **E3 and E4**, which live on a **different host** and are
outside E5. They are listed here so the boundary is explicit rather than silently ignored.

---

## 1. Addressed by this supplement

| Checklist item | Status | Where |
|---|---|---|
| §五 — latency resource table unit is ms, not s | **RESOLVED** | `01_CORRECTIONS/CORRECTION_1_latency_units.md` |
| §五 — `R_N_pred` is not a return-block error | **RESOLVED** | `01_CORRECTIONS/CORRECTION_2_R_N_pred_definition.md` |
| §三B — formal-1 identity mapping | **RESOLVED**, and shown to be self-recording in all 69 cells | `02_Formal1_Identity_Mapping/` |
| §三B — pre-freeze manifest / source snapshot / launch log | **CONFIRMED ABSENT**, recorded as a historical gap without back-filling | `02_Formal1_Identity_Mapping/FORMAL1_IDENTITY_MAPPING.md` §6 |
| §四3 — all 23 groups' base checkpoint and audit panel hashes | **RESOLVED, and the premise corrected**: there is 1 shared checkpoint and 2 shared panels, not 23 sets; all three are **already in the main package** | `03_Asset_Index/asset_hash_index.json` |
| §四4 — E5 v2 raw tensor paths/sizes/SHA256 | **RECORDED**; inclusion decision explained below | `03_Asset_Index/asset_hash_index.json` |
| §三C — E5 final status summary | **PROVIDED** | `04_Status/E5_FINAL_STATUS_SUMMARY.md` |

## 2. Not addressable from this machine

The following checklist items belong to **E3/E4 on the remote host**
(`C:\Users\Sti\Desktop\E34\continual_driving_extensions\...`). This machine holds no copy
and no route to it, so nothing here can supply them. They are **not** E5 gaps.

| Checklist item | Why not addressable here |
|---|---|
| §二A — E3 `units/*.csv`, 10 files, ~541.2 MB | E3 artefact; different host |
| §二B — E3 `raw_predictions/**/*.npz`, 70 files, ~263.7 MB | E3 artefact; different host |
| §二C — E3 split and inventory parquet + licences | E3 artefact; different host |
| §三A — E34 unified final manifest and 12 hash discrepancies | E3/E4 delivery layer; different host |
| §三C (E3/E4 part) — E3 invalidation records, E4 recovery records | Different host |
| §四1 — E3/E4 checkpoints, ~24.48 GB | Different host |
| §四5 — AV2 corpus, E4 trajectories, E5 robot-domain rollouts | Not held here; see §4 below |

**Recommendation unchanged from the checklist:** copy the E3 P0 set from the remote host
first. Nothing in this supplement substitutes for it.

## 3. The E5 v2 raw tensors: recorded, deliberately not duplicated

| File | Bytes | SHA256 |
|---|---|---|
| `episodes_trainN_96.pt` | 1,897,917,644 | `7531ca021277d023022c3f4df582b25fb7bf753582d1d40ba3b006e68ce3fe62` |
| `episodes_trainN.pt` | 474,481,920 | `05c84f4b74f7361b5533bc8675b2f71a78d57577bea50ba3332ca2b0d16344b3` |
| `episodes_holdN_24.pt` | 474,478,408 | `ec4e77162528ca531707bb9d6a42b7a7f00b2970c8618659417c562d3a3b8213` |

**Combined: 2,846,877,972 bytes**
(2.85 GB decimal).

**Why they are not in this ZIP.** Two independent reasons, either sufficient:

1. **Not required for the stated purpose.** The checklist itself scopes them: *"only needed to
   re-examine development training, held-out measurement, or retraining."* The E5 v2
   development numbers are already recorded in the main package's JSON artefacts, and E5 v2 is
   `NO_GO_FORMAL`, so there is no formal result that depends on them.
2. **Size.** They are 2.85 GB of dense float
   tensors — effectively incompressible — and belong to a revision that was never formally run.

Their paths, sizes and SHA256 are recorded in **both** the main package
(`07_Reproducibility/Missing_Large_Assets.md`) and this index, so a future transfer can be
verified byte-for-byte without re-deriving anything. **If you want them transferred, say so and
it becomes a separate ~2.9 GB copy operation.**

## 4. Assets this machine genuinely does not hold

| Asset | Status |
|---|---|
| AV2 source corpus | **Not present.** Only derived, hashed inventories were used. |
| E4 trajectories / generated data | **Not present.** |
| E5 robot-domain (PointMaze) rollouts | **Not present as raw data.** Recorded *results* are in `04_Technical_Audits/TRACK-A-POINTMAZE-STATUS.md`; the raw rollouts were not retained. |
| E5 v1 per-episode raw trajectories | **Not retained.** The 69 cell JSONs hold the per-block aggregates from which the reported statistics are formed; the per-step traces were not kept. |

These are stated so that **no claim of full from-scratch reproducibility** is made. The package
supports **analysis-level** recomputation, which was verified by execution.

## 5. Nothing in this supplement changes a scientific conclusion

- No experiment was run, no training was performed, no formal matrix was started.
- No frozen protocol, threshold, or statistical convention was modified.
- No original artefact was edited; the two corrections are to **prose** in the handoff.
- The primary result stands exactly as recorded: **direction undetermined**.
- `writing_authorized = false` remains in force. This is technical material, not a writing
  licence.
