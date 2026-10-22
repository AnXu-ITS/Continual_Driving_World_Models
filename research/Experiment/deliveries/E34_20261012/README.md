# E3 / E4 writing package

Generated 2026-10-12T15:36:21+0800 from `C:\Users\Sti\Desktop\E34`.
293 files, 14.34 MB uncompressed.

This package is a **record, not a result statement**: every number in it was produced by
the frozen code in `src/` + `scripts/` and is reported by the files under
`results/formal_matrix/`. `writing_authorized` is false throughout, so no prose results
are included - that is the writing this package is for.

## Layout

```
project/                       the shared contract and the cross-experiment ledger
  .research/DECISIONS.jsonl    every decision and incident, in order (see below)
  src/, scripts/               code shared by both experiments
e3_av2_v1/                     Argoverse2 continual prediction
  protocol/                    design.md, PROTOCOL_FREEZE.json, evidence JSONs
  src/, scripts/, tests/       the frozen implementation and its tests
  results/formal_matrix/       reports, figures, tables, unit records, run records
e4_long_wm_v1/                 long-horizon world-model retention / plasticity
  protocol/                    design.md, method_diff.md, PROTOCOL_FREEZE.json, evidence
  src/, scripts/, tests/       the frozen implementation and its tests
  config/, data_manifests/     configuration and data provenance
  results/formal_matrix/       reports, figures, tables, unit records, evaluation rows,
                               probe matrices, freeze records, validation verdicts
provenance/                    how the run survived its incidents (scripts + records)
  RESUME_HERE.md               the running chronicle of state and decisions
  progress_reports.jsonl       the 10 h snapshots, machine readable
  _recover_probe_matrices.py   the probe-matrix recovery (used for real)
  _finish_e4_report.py         the report step, with one frozen function replaced in
                               memory (see the note below)
  _verify_delivery.py          the end-to-end delivery check (counts rows, not claims)
  _check_reproducibility.py    re-scores cells that ran while the GPU was shared
  reproducibility_check.json   its verdict
MANIFEST.json                  every file with bytes and sha256
INVENTORY.txt                  the same list, human readable
```

## Where the design lives

| what | file |
|---|---|
| E3 protocol, frozen constants, analysis spec | `e3_av2_v1/protocol/PROTOCOL_FREEZE.json` |
| E3 design narrative | `e3_av2_v1/protocol/design.md`, `implementation_notes.md` |
| E4 protocol, frozen constants, analysis spec | `e4_long_wm_v1/protocol/PROTOCOL_FREEZE.json` |
| E4 design narrative | `e4_long_wm_v1/protocol/design.md`, `method_diff.md` |
| E4 regime registry, gate separability evidence | `e4_long_wm_v1/protocol/*.json` |
| data provenance | `e3_av2_v1/protocol/*real*.json`, `e4_long_wm_v1/data_manifests/` |

## Where the results live

| what | file |
|---|---|
| E3 report (all rows and aggregates) | `e3_av2_v1/results/formal_matrix/reports/formal_report.json` |
| E3 primary contrast | `.../reports/primary_contrast.json` |
| E3 independent recomputation | `.../reports/independent_recomputation.json` |
| E3 package validation verdict | `e3_av2_v1/results/formal_matrix/PACKAGE_VALIDATION_FORMAL.json` |
| E3 figures / tables | `.../figures/*.png`, `.../tables/*.csv` |
| E3 per-unit records | `.../units/*.json` |
| E4 report (all rows and aggregates) | `e4_long_wm_v1/results/formal_matrix/reports/formal_report.json` |
| E4 primary summary | `.../reports/primary_summary.json` |
| E4 probe statistics (per seed and pooled) | `.../reports/probe_statistics.json`, `.../probe_stats_seed_*.json` |
| E4 probe rows (the D_m / delta_P input) | `.../probe_seed_*.json` |
| E4 history and closed-loop rows | `.../history_eval.json`, `.../behavior_eval.json` |
| E4 independent recomputation | `.../reports/independent_recomputation.json` |
| E4 package validation verdict | `e4_long_wm_v1/results/formal_matrix/PACKAGE_VALIDATION_FORMAL.json` |
| E4 figures / tables | `.../figures/*.png`, `.../tables/*.csv` |
| E4 cost accounting | `.../tables/cost_accounting.csv`, `.../reports/resource_report.json` |

## Provenance you should read before writing

`project/.research/DECISIONS.jsonl` is the authoritative trail (51 entries). The three
items below are the ones that touch how results were produced:

1. **E4's report was written by the frozen code with one function replaced in memory.**
   `scripts/run_formal.py:1150` and `:1159` reference an out-of-scope `r` inside a dict
   comprehension, so the driver dies at the final statistics step
   (`NameError: name 'r' is not defined`). The user authorised replacing
   `summarise_primary` in memory (its sibling line 1132 shows the intended
   `sub[0]["per_mechanism"]`); the file on disk was never modified and
   `source_tree_match` is true. See `provenance/_finish_e4_report.py` and ledger entries
   `E4_USER_AUTHORISED_OPTION_A_IN_MEMORY_REPORT_FIX`.
2. **E4's probe matrices were rebuilt from the existing checkpoints.** Four resume attempts
   of the driver overwrite `probe_seed_<seed>.json` with whatever that attempt scored, so
   matrices were emptied twice. Every cell was re-scored with the frozen
   `run_probe_matrix`; seed 81001's O2/A20 rows come from a byte-verified backup kept
   during an earlier rehearsal (sha256 in `provenance/probe_matrix_recovery.json`).
3. **Two intervals on 2026-10-08 shared the GPU with another project's CARLA suite**
   (00:14-11:00 and ~22:00-10-09 11:00). Those cells' wall-clock times are inflated and
   are not comparable with the serial units; the 10 h snapshots in
   `provenance/progress_reports.jsonl` mark the intervals. The *values* were checked on an
   idle card (`provenance/reproducibility_check.json`, script
   `provenance/_check_reproducibility.py`):
   - four history rows produced in those windows re-scored **bit-identical** (E_gap and
     every per-mechanism value); the check was run twice and agreed both times
   - one closed-loop panel cell (A20_81005 DualMemoryInspired age 4) re-scored with **all
     fields identical** -- per-mechanism, primary pooled, mixture, mechanism B, controller --
     while its wall-clock went from 4 586.2 s (shared) to 2 171.7 s (idle). So the
     contention moved the clock, not the numbers

## Freeze records

```json
{
  "e3": {
    "project": "e3_av2_v1",
    "freeze_file": "C:\\Users\\Sti\\Desktop\\E34\\continual_driving_extensions\\extensions\\e3_av2_v1\\protocol\\PROTOCOL_FREEZE.json",
    "frozen_at_local": "2026-09-22T11:02:51+0800",
    "source_tree_frozen": "08b92ac432931a306fb3d4f640bdae924ad686018bb718cfa5ce28c8a80cb93b",
    "source_tree_recomputed": "08b92ac432931a306fb3d4f640bdae924ad686018bb718cfa5ce28c8a80cb93b",
    "source_tree_match": true,
    "protocol_hash_frozen": "0de8f206967f350602a5c79d9d5b96a495f788033a3e9c019bad9cb59fb71009",
    "protocol_hash_match": true,
    "decision": "GO_FORMAL",
    "note": "The freeze record is READ here, never rewritten. A source-tree hash mismatch is reported as it is found, together with the per-file digests, and does not silently authorise a change to any protocol constant: every scientific quantity (config, data manifests, cities, seeds, orders, budget, metrics, bootstrap) is verified separately below.",
    "freeze_keys": [
      "analysis_spec_recomputed",
      "artifact",
      "checked_at_local",
      "config_not_modified_after_freeze",
      "data_dir",
      "decision",
      "executed_config_hash",
      "files_present",
      "fixed_methods_recomputed",
      "fixed_orders_recomputed",
      "fixed_seeds_recomputed",
      "freeze_file",
      "freeze_file_sha256",
      "frozen_at_local",
      "gates",
      "hash_scope",
      "note",
      "per_file_sha256",
      "protocol_hash_frozen",
      "protocol_hash_match",
      "protocol_hash_recomputed",
      "results_dir",
      "source_tree_frozen",
      "source_tree_match",
      "source_tree_recomputed",
      "update_budget_recomputed"
    ],
    "report_keys": [
      "ade_recompute_from_saved_raw",
      "artifact",
      "cities",
      "city_order",
      "elapsed_seconds",
      "evaluation_panel_role",
      "experiment",
      "freeze",
      "learnability_trace",
      "manuscript_export_enabled",
      "methods",
      "not_a_manuscript_section",
      "orders",
      "phase",
      "primary_contrast",
      "protocol_hash",
      "protocol_scale",
      "resources",
      "sealed_panel_gate",
      "seeds",
      "stopping_rule",
      "tables",
      "unit_checks",
      "units",
      "writing_authorized"
    ],
    "report_protocol_scale": true,
    "report_writing_authorized": false,
    "report_seeds": [
      71001,
      71002,
      71003,
      71004,
      71005
    ]
  },
  "e4": {
    "project": "e4_long_wm_v1",
    "freeze_file": "C:\\Users\\Sti\\Desktop\\E34\\continual_driving_extensions\\extensions\\e4_long_wm_v1\\protocol\\PROTOCOL_FREEZE.json",
    "freeze_revision": 4,
    "frozen_at_local": "2026-09-21T10:16:21+0800",
    "source_tree_frozen": "a9f0697f3fbe86a48235e0abd3822ff10a775cad96dc6a888f894af715d89e57",
    "source_tree_recomputed": "a9f0697f3fbe86a48235e0abd3822ff10a775cad96dc6a888f894af715d89e57",
    "source_tree_match": true,
    "decision": "GO_FORMAL",
    "note": "The freeze record is READ, never rewritten, and a mismatch is reported as found. A source-tree mismatch is a stopped gate only if it also breaks analysis_spec_match or data_manifest_match.",
    "freeze_keys": [
      "analysis_role_revision",
      "analysis_spec_hash_frozen",
      "analysis_spec_hash_recomputed",
      "analysis_spec_match",
      "artifact",
      "checked_at_local",
      "data_manifest_hash_expected",
      "data_manifest_hash_recomputed",
      "data_manifest_match",
      "decision",
      "freeze_file",
      "freeze_file_sha256",
      "freeze_revision",
      "frozen_at_local",
      "gates",
      "mechanism_B_role",
      "note",
      "per_file_sha256",
      "primary_pooled_behavioral_metric",
      "runner",
      "source_tree_frozen",
      "source_tree_match",
      "source_tree_recomputed"
    ],
    "report_keys": [
      "artifact",
      "behavior_summary",
      "elapsed_seconds",
      "experiment",
      "freeze",
      "history_rows",
      "manuscript_export_enabled",
      "mechanism_B_role",
      "mechanisms",
      "orders",
      "phase",
      "primary",
      "primary_pooled_behavioral_mechanisms",
      "probe_cells",
      "probe_statistics",
      "protocol_scale",
      "recomputation",
      "recovery",
      "resources",
      "seeds",
      "stationary_control",
      "stopping_rule",
      "units",
      "writing_authorized"
    ],
    "report_protocol_scale": true,
    "report_writing_authorized": false,
    "report_seeds": [
      81001,
      81002,
      81003,
      81004,
      81005
    ]
  }
}
```

## What is not in this package

| excluded | size | why |
|---|---|---|
| `*/results/formal_matrix/checkpoints/` | E3 6.9 GB, E4 15.9 GB | trained weights (100 .pt files, ~284 MB each); not needed to write |
| `e3_av2_v1/results/formal_matrix/units/*.csv` | 516 MB | per-episode rows behind E3's tables |
| `e3_av2_v1/results/formal_matrix/raw_predictions/` | 251 MB | raw prediction dumps |
| `e3_av2_v1/../data/` | 110 MB | the Argoverse2 subset used for E3 |
| `e4_long_wm_v1/../runs/` | 3.1 GB | development run outputs |
| `.tmp/`, `.pttmp/`, `.pytest_cache/`, `__pycache__/` | ~24 MB | scratch |
| `results/formal_matrix_invalidated_by_source_revision/` | 2.4 GB | a superseded attempt |
| `results/formal_smoke*/`, `preformal*/`, `dev*/` | ~0.6 GB | plumbing checks and earlier phases |

Everything excluded is still on the machine that produced it; ask and it can be added.

## Reading the ledger quickly

```powershell
Get-Content project/.research/DECISIONS.jsonl | ForEach-Object {
  $e = $_ | ConvertFrom-Json; "$($e.at)  $($e.decision)" }
```
