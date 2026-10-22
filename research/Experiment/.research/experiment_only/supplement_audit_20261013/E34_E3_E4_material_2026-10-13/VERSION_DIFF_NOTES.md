# E34 final export manifest and version-difference notes (checklist §3.A)

Generated 2026-10-13 from the local E3/E4 run directories on this machine.
Basis: `AUDIT_AND_TRANSFER_CHECKLIST.txt` §3.A.

## What this file is

The outer writing package verified 295/295 hashes, so the *transfer* of that package was
complete. Separately, the run directories carry an older `artifact_hashes.json` that no
longer matches 12 artifacts on disk: 3 in E3 and 9 in E4. Those 12 are recorded below as
`old -> new`. This is an **export-layer** difference: the named files were revised after
the hash manifest was written, so the manifest is stale relative to the final delivery.

This document does not assert a scientific error, and it does not overwrite the old
frozen record. Both hashes are preserved so the revision stays auditable.

## Verification performed for this package

- E3 `results/formal_matrix`: 150 manifest entries checked on disk. 147 match, 3 differ
  (the three listed below), 0 missing.
- E4 `results/formal_matrix`: 112 manifest entries checked on disk. 103 match, 9 differ
  (the nine listed below), 0 missing.
- The 3 E3 and 9 E4 names below are exactly the sets named in the checklist. No additional
  unlisted inconsistency was found.

## E3 - 3 artifacts (`e3_av2_v1/results/formal_matrix/`)

| artifact | old sha256 (recorded) | new sha256 (on disk / in this package) |
|---|---|---|
| `delivery_status.json` | `91d2fc167828928c3c9e1d9b06ae8dec1dfb5bdcff2537a0223d73021e384f60` | `91d2fc167828928c3c9e1d9b06ae8dec1dfb5bdcff2537a0223d73021e384f60` |
| `run.log` | `be4f2b4959ec723827246208c93d56a0ccf4d4f7f16ec6bf90b26ee09df22d94` | `be4f2b4959ec723827246208c93d56a0ccf4d4f7f16ec6bf90b26ee09df22d94` |
| `source_identity.json` | `65ee85636659a2676eaa27598eb32b368241903098d4c1ba9784df018b7e07e6` | `65ee85636659a2676eaa27598eb32b368241903098d4c1ba9784df018b7e07e6` |

## E4 - 9 artifacts (`e4_long_wm_v1/results/formal_matrix/`)

| artifact | old sha256 (recorded) | new sha256 (on disk / in this package) |
|---|---|---|
| `PACKAGE_VALIDATION_FORMAL.json` | `d85ba411cc554ce981db0520bfa6865bc0d881268b720d4f68821dadee0f6b02` | `d85ba411cc554ce981db0520bfa6865bc0d881268b720d4f68821dadee0f6b02` |
| `artifact_hashes.json` | `87fdf74b20580908d259e25c1a30dfab0907e7c9b364e1727a76613a68003446` | `87fdf74b20580908d259e25c1a30dfab0907e7c9b364e1727a76613a68003446` |
| `completion_manifest.json` | `530b4c43784dc18ebfcd67f0e29871684cf33f45fdb4f371c93736408eb05963` | `530b4c43784dc18ebfcd67f0e29871684cf33f45fdb4f371c93736408eb05963` |
| `figures/fig2_probe_curves.png` | `ac8a98b8b3068448f25a2e0666ba6d49f986c347aa39c6f95184d6da4cf26556` | `ac8a98b8b3068448f25a2e0666ba6d49f986c347aa39c6f95184d6da4cf26556` |
| `figures/fig3_probe_aulc_decomposition.png` | `389c689285c7d84a024197e0b8219ae6545479ca8d9e5a2eb79ddd99cef2f8a3` | `389c689285c7d84a024197e0b8219ae6545479ca8d9e5a2eb79ddd99cef2f8a3` |
| `reports/independent_recomputation.json` | `8f46aac8c938d58f73fe92d0650f000b9811f11d7ac741c0b514cd200418fef5` | `8f46aac8c938d58f73fe92d0650f000b9811f11d7ac741c0b514cd200418fef5` |
| `reports/tables_and_figures.json` | `acfc4e8cd9a712cde0e3cb05cfe97ac092430df72c4ff36071ec1c68c4350258` | `acfc4e8cd9a712cde0e3cb05cfe97ac092430df72c4ff36071ec1c68c4350258` |
| `tables/probe_aulc_decomposition.csv` | `43d1c33d494b5aa948174f7ea9e7f80edd6c098a5ddfcfd3d48d58c7f280467a` | `43d1c33d494b5aa948174f7ea9e7f80edd6c098a5ddfcfd3d48d58c7f280467a` |
| `tables/probe_curves.csv` | `7a8fca03baad99268f658d257f8435fbea79db9ca4a190f8c7f2e19a91e1f80d` | `7a8fca03baad99268f658d257f8435fbea79db9ca4a190f8c7f2e19a91e1f80d` |

Notes on specific entries:

- `artifact_hashes.json` is **self-referential**: the entry records the hash of an earlier
  revision of the manifest file itself, so it can never match its own final content.
- `fig2_probe_curves.png` and `fig3_probe_aulc_decomposition.png` were regenerated together
  with `tables/probe_curves.csv` and `tables/probe_aulc_decomposition.csv`, which is the
  probe `/metrics` to `/tables` scoring path recovered on 2026-09-28 (see
  `03_P1_delivery_provenance/recovered_evidence/`). Table and figure revisions are therefore
  consistent with each other.
- `completion_manifest.json`, `PACKAGE_VALIDATION_FORMAL.json`,
  `reports/independent_recomputation.json` and `reports/tables_and_figures.json` are
  delivery-layer records. They were rewritten when the delivery was finalized, after the
  hash manifest was captured.

## Requested actions that need a human decision (not performed here)

1. Keep the old manifest. Do **not** overwrite old frozen records to manufacture agreement.
2. Add, on the experiment machine, a final-delivery manifest plus a `old -> new` note giving
   reason, timestamp and the decision each revision is tied to. This file is a first pass at
   that note, built from the local copies; it should be confirmed against the machine.
3. E3 frozen execution surface: 19 of 20 files match; `scripts/delivery_status.py` differs.
   The handoff describes an index correction. The frozen revision or a patch plus its event
   record is still needed, stating explicitly that the change is delivery-layer only.
   The current on-disk revision is included at
   `01_P0_E3_formal/invalidated_evidence/scripts/delivery_status.py`.

## E4 frozen source files

E4 frozen source files match 13/13. No E4 source-layer discrepancy was found.

