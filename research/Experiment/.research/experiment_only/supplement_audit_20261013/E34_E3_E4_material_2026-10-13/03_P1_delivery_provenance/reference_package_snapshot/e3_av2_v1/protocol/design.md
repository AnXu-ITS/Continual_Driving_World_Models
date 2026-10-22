# E3_AV2_v1 implementation contract

This file is an **implementation index**, not a protocol and not a results
document. The authoritative design is
`E3_Argoverse2_Continual_Prediction_Protocol.md` (E3-AV2-DESIGN-v1.0); where this
file and the protocol disagree, the protocol wins and the code is wrong.

Status: `DESIGN_NOT_FROZEN`. `writing_authorized = false`; every entry point
calls `src.config.guard_writing_disabled()` and fails closed if the manuscript
switch is ever turned on.

## 1. Module map

| Protocol | Module | Executable contract |
|---|---|---|
| §14 config draft | `src/config.py` | Frozen dataclasses resolved from YAML (`load_config`), `TensorSpec`, `ExperimentConfig.hash()` (the `protocol_hash` on every row) |
| §5.1 coordinates | `src/geometry.py` | `world_to_local` / `local_to_world` (exact rigid inverse), velocity rotation, frozen heading fallback |
| §2.3 inventory | `src/inventory.py` | One row per discovered parquet file, controlled `exclusion_reason`, `scenario_inventory.parquet` + `inventory.json` |
| §3, §4 splits | `src/splits.py` | `assign_provenance_groups`, `select_cities`, `build_splits`, `assert_no_role_leakage`, `audit_cross_role_duplicates`, `stage_sequence` |
| §4.3, §5.1, §5.2, §7.1 | `src/dataset.py` | Eligibility, 24 actor slots, 64x20 map polylines, the eight billed arrays, `history_view` / `labels_view` |
| §5.3 model | `src/model.py` | `E3PredictionModel` (+ `to_torch_batch`, `MODEL_INPUT_KEYS`) |
| §6, §7 replay | `src/replay.py` | `ReplayBuffer` (FIFO / Reservoir), `select_minibatch`, checkpoint/restore, audit |
| §6 training | `src/train.py` | `pretrain_m0`, `fork_methods`, `run_order`, `rollout_loss`, `return_snapshot_schedule` |
| §8, §12 evaluation | `src/evaluate.py` | `EvaluationContext`, `evaluate_samples`, the scenario metric row schema |
| §8.1 metrics | `src/metrics.py` | ADE/FDE/1 s/3 s primitives, constant-velocity baseline, invalid classification |
| §8.2-§8.4, §9 | `src/statistics.py` | City/order/seed means, paired effect, forgetting, AULC, 10,000-resample crossed bootstrap (RNG 91301) |
| dev fixtures | `src/synthetic.py` | AV2-shaped parquet + map fixtures in the published layouts |
| --- | `scripts/` | `build_inventory.py`, `build_splits.py`, `run_development.py` |

## 2. Frozen numbers and where they are computed

| Quantity | Value | Source of truth in code |
|---|---|---|
| History / origin / future | 50 / index 49 / 60 at 10 Hz | `config.HISTORY_STEPS`, `ORIGIN_INDEX`, `FUTURE_STEPS`; `DatasetConfig.__post_init__` rejects any other window |
| Slot arrays | 8 arrays, dtypes float32/bool/uint8 | `TensorSpec.shapes` / `.dtypes` |
| Slot bytes | computed from the real buffers (`88,064` for the protocol layout) | `TensorSpec.slot_nbytes()` |
| Replay capacity | `budget // slot_nbytes` (`1,135` at 100,000,000 B) | `TensorSpec.capacity_slots`, `ReplayBuffer.__init__` |
| Effective batch | 32 = 16 current + 16 buffer (protocol profile) | `LearningConfig.__post_init__` |
| Model widths | hidden 128, map pool 128, 4 heads, 2 attention layers, single mode | `ModelConfig.__post_init__` rejects other values |
| Parameter count | measured, reported per run | `E3PredictionModel.n_parameters()` (dev build: 1,015,170) |
| Seeds / bootstrap | dev 71101-71102, preformal 71201, formal 71001-71005; 10,000 resamples, RNG 91301 | `LearningConfig`, `AnalysisConfig` |

Nothing in `src/` hardcodes 88,064 or 1,135; those literals appear only in tests,
where they document the protocol's own arithmetic.

## 3. The three boundaries the tests defend

1. **Time authority.** A replay slot keeps all 110 steps because it is a complete
   preprocessed sample, but `history_view()` slices `:50` and `E3PredictionModel.forward()`
   raises if it is handed more than 50 steps. Perturbing future labels leaves the
   model input and the focal hidden state bitwise identical
   (`tests/test_time_authority.py`). The rollout advances neighbours with its own
   predictions (`tests/test_future_neighbor.py`).
2. **Identity is not input.** `scenario_id`, `city_name`, `split`, `stage` and any
   arrival bookkeeping live in `Sample.meta`; `model_inputs()` filters a batch down
   to the seven tensor keys before the network sees it.
3. **Bounded memory is real memory.** A slot stores arrays plus five bookkeeping
   fields; `raw_path` is dropped on insert, so an evicted scenario cannot be
   fetched back through the training API, and the billed bytes come from the
   arrays' own `nbytes` (`tests/test_replay.py`).

## 4. Entry points

```powershell
$py = "C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe"

# 1. inventory every scenario file (nothing is silently skipped)
& $py scripts/build_inventory.py --root C:\E34_data\av2_motion --out data

# 2. research roles, provenance groups, leak audit
& $py scripts/build_splits.py --out data            # protocol targets
& $py scripts/build_splits.py --dev-scale --allow-partial   # small structural pass

# 3. development-scale end-to-end (synthetic fixtures need no AV2 archive)
& $py scripts/run_development.py --synthetic --updates 2
& $py scripts/run_development.py --real --seed 71101

# 4. tests
& $py -m pytest
```

`run_development.py` always writes `protocol_scale=false` and, in synthetic mode,
a `synthetic_warning`; its numbers are implementation evidence and must never be
reported as E3 results.

## 5. Outputs

```text
data/inventory/{scenario_inventory.parquet,inventory.json}
data/splits/{split_manifest.parquet,domains.json,split_report.json}
results/dev/development_run.json     resolved config, start hashes, replay audit, aggregates
results/dev/train_report.json        stages, checkpoints, return curve
results/dev/tables/scenario_metrics.csv   §12 scenario rows
```

`domains.json` carries the `D1..D4` assignment, both learning orders with their
five stages and the provenance/duplicate-audit disclosure. The scenario metric
CSV carries the §12 schema so every aggregate in a report can be rebuilt from
scenario-level rows alone.

## 6. Known implementation limits

See `protocol/implementation_notes.md` for the full list. The three that matter
most for interpretation:

* Every result produced so far comes from **synthetic fixtures**; no real AV2
  archive exists on this machine yet.
* Actor history is compacted to its valid subsequence, so a mid-history gap
  loses its absolute timing (the 6-element state vector is fixed by §5.1).
* Provenance groups fall back to salted hash buckets when the release carries no
  usable slice/log identifier; the manifest records this and
  `recording_disjointness_verified` stays `false`.
