# E3_AV2_v1 implementation notes: resolved ambiguities and unverified items

Scope: technical notes for the E3 implementation. No results, no prose for
publication. `writing_authorized = false`.

Every entry below is either

* **R** — a detail the protocol leaves open, with the choice this code makes, or
* **U** — something that could **not** be verified on this machine.

---

## A. Data layout and format

**R-A1 | Map file association.** The MF parquet schema carries no log id; the
only candidate keys are the optional `map_id` / `slice_id` columns (protocol
§2.3, R3) plus `scenario_id`. Resolution order in `MapStore`: `map_id` →
`slice_id` → `scenario_id`, each tried as a companion file next to the parquet
(`<dir>/log_map_archive_<key>.json`, `<dir>/<key>.json`) and then through
configured search roots (`<root>/maps`, `<root>/map`). The companion fast path
covers the published archive layout without scanning 250k directories.

**R-A2 | Published on-disk layout (verified externally, not against local
bytes).** Listing `s3://argoverse/datasets/av2/archive/motion-forecasting/2.0.0/`
shows per-scenario directories:
`<split>/<scenario_id>/scenario_<scenario_id>.parquet` **and**
`<split>/<scenario_id>/log_map_archive_<scenario_id>.json`, i.e. the map is
stored with the scenario and is *not* inside the `tars/motion-forecasting/*.tar`
archives (that prefix contains only `motion-forecasting`, `sensor`, `tbv`).
`src/synthetic.py` writes both this layout and the flat `<split>/*.parquet` +
`<split>/map/` layout named in the task brief, and `discover_scenarios` handles
both.

**R-A3 | Missing map.** Protocol §5.2 forbids silently substituting a map. A
scenario without a resolved map is excluded with `map_missing` and counted. A
`allow_shared_fallback_map` option exists for a deliberate single-map probe; it
defaults to `False` and its use is stamped into `Sample.meta["map_source"]`.

**R-A4 | Track category encoding.** The official parquet stores
`object_category` as the *integer* value of `TrackCategory`
(`FOCAL_TRACK = 3`). The fixture writer emits integers, and
`tests/test_dataset.py` round-trips a fixture through the installed official
loader (`load_argoverse_scenario_parquet`) to keep that claim honest. The map
fixture is likewise round-tripped through `ArgoverseStaticMap.from_json`.

**R-A5 | `observed` flag semantics.** Protocol §3.3 requires verifying the
window against the real timestamps and `observed` flags. This code defines
*validity* as "a finite state row exists at that timestep" (the official
docstring: states exist "for each timestep where the track object had a valid
observation"), and uses `observed` for the observation/future split. With
`strict_observed_segment = True` (default) a scenario whose focal has
`observed = True` anywhere in `t ≥ 50` is excluded as
`observed_segment_anomaly` rather than silently re-windowed.

**U-A6.** Whether released files actually contain 110 timesteps per track with
`observed` set only for `t < 50`. If the release omitted future states entirely,
every scenario would be excluded as `insufficient_future_labels`; the inventory
reports that count loudly, so the failure would be visible rather than silent —
but it is unverified until the archive is extracted.

**U-A7.** Whether `map_id` / `slice_id` exist in the released parquet at all, and
whether map contents are unique per scenario or shared per log. This changes
`provenance_group_source` (see R-C2) and cannot be decided from documentation.

**U-A8.** City coverage, vehicle-focal eligibility yield, and therefore the
actual four-city selection. `select_cities` is rule-based and records its
decision table; the numbers are unknown.

---

## B. Tensors, geometry and the model

**R-B1 | Validity vs presence.** Zero-filled states are always accompanied by a
mask; a zero coordinate is never read as "object absent". Eligibility requires
`n_valid_history ≥ 10`, a valid point at the origin, and — because protocol §8.1
forbids substituting the last visible step for the 6 s FDE — **all 60 future
labels** (`require_full_future = True`).

**R-B2 | Actor slot ordering.** Slots 1..23 are the neighbours present at the
origin, sorted by distance at `t = 49` ascending, capped at 100 m, ties broken by
`track_id`. The identifier is used only to make the order deterministic; it is
never a network input.

**R-B3 | History compaction.** `pack_padded_sequence` is fed each actor's *valid
subsequence in time order*, so neither slot padding nor invalid timesteps can
change the encoded state. Consequence: a mid-history gap loses its absolute
timing, because the state vector is fixed at 6 components by §5.1 and no Δt
feature is available. Feeding zeros for gaps was rejected: zero position means
the focal origin, which §5.1 explicitly warns against.

**R-B4 | Missing heading.** Order: state heading at the origin if finite →
bearing of the last two valid history positions (walking back over a stationary
pair) → `0.0`. Implemented in `geometry.resolve_start_heading`; the chosen
source is recorded per sample as `stats["heading_source"]`.

**R-B5 | Lane geometry.** A lane segment contributes its **centerline**: both
boundaries are deduplicated, resampled to 20 points by arclength, and averaged
over the jointly valid grid. A pedestrian crossing contributes `edge1`. Nearest
selection uses the minimum **point-to-segment** distance from the origin, with a
deterministic tie-break on position inside the (sorted) map file, and no distance
cap by default.

**R-B6 | Tangents.** Central differences on the resampled polyline, normalised;
`(0, 0)` for a single-point or degenerate polyline (documented in
`dataset._unit_tangents`).

**R-B7 | Velocity integration.** `v[t+1] = v[t] + Δv[t]`, `p[t+1] = p[t] + v[t+1]·dt`
(semi-implicit Euler). Training and evaluation share it via
`ModelConfig.position_increment_uses_v_next`; `tests/test_model.py` pins the
identity `p[t+1] - p[t] == v[t+1]·dt`.

**R-B8 | "Velocity consistency" term.** Interpreted as a *supervised* term
against the ground-truth velocity (weight 0.1, masked to valid labels). A
self-consistency term between the produced velocity and the finite difference of
the produced positions would be identically zero under R-B7, so it could not be
what §5.4 means. Position and velocity terms are reported separately.

**R-B9 | Loss scaling.** Fixed physical scales (50 m position, 15 m/s velocity),
not statistics estimated from later cities (§5.1). The same
`NormalizationConfig` object, with a recorded hash, is shared by all four
methods; `run_order` raises if the fork hashes diverge.

**R-B10 | Parameter count.** The dev build has **1,015,170** trainable
parameters, reported by `n_parameters()` on every run. The protocol's design
band is ~1-5M; the count sits just inside it. The widths (hidden 128, 4 heads)
are fixed by §5.3, so no parameters were invented to fill the band — §5.3
explicitly forbids padding for memory's sake.

**U-B11.** Learnability, gradient stability and step time at the protocol scale
(1,000 updates × 32 scenes × 60-step rollout) are unmeasured; only micro-scale
runs (batch 4, 1-2 updates per stage) were executed, on CPU. `device` defaults to
`"cpu"` and **no CUDA path has been exercised by this code** even though the
interpreter reports CUDA availability.

**U-B12.** Whether a 60-step free rollout fits the intended GPU memory at
effective batch 32 is untested; `microbatch_size` (default 8) is the intended
knob and gradient accumulation preserves the effective batch by weighting each
microbatch with its real scene count.

---

## C. Splits, provenance and leakage

**R-C1 | Roles are not `official_split`.** Both fields are carried separately;
role/pool assignment happens inside `official_split == "train"` (development and
formal training) and inside `official_split == "val"` (the frozen panel). The
official test split is never inventoried (`build_inventory.py` refuses `test`).

**R-C2 | Provenance grouping.** `auto` order: usable `slice_id` → map content
SHA256, but only when it *clusters* (more than one group, no group covering >50 %
of rows, ≥25 % of rows sharing content with a sibling) → salted `scenario_id`
hash bucket (256 per city). When the fallback is used the manifest records
`provenance_group_source = hash_bucket` and
`recording_disjointness_verified = false`; the report states that cross-scenario
raw-recording independence is **not** claimed.

**R-C3 | Whole-group assignment.** Roles are filled group by group in a
deterministic salted-hash order; a group is never split, so achieved sizes may
exceed the target and are reported as achieved counts. A group whose members span
cities is pinned to its majority city first, and the off-city members stay
visible as `unused` with `exclusion_reason = group_city_reassigned`.

**R-C4 | Duplicate audit requires byte identity.** A cross-role duplicate is
removed only when `raw_sha256` matches (plus scenario metadata). A metadata-only
collision (city, timestamps, focal id) is a *report-only* counter: in some
releases those fields collide across genuinely different scenarios, and a false
positive here would silently delete a large part of a split. With
`build_inventory.py --no-hash` the audit reports
`mode = skipped_missing_raw_sha256` instead of claiming it ran.

**R-C5 | Leak guard.** `assert_no_role_leakage` fails closed on a scenario or a
provenance group appearing in two `(role, pool)` buckets. It caught a real
fixture bug (duplicate `scenario_id` between the train and val fixtures) during
development.

**R-C6 | City selection.** Counts and metadata only; a `ADE_m` column planted in
the inventory does not change the selection (`tests/test_splits.py`). A shrunken
development scale must relax the protocol floors *explicitly* (`min_eval_per_city`,
`min_train_pool_per_city`), and `build_splits.py` exits non-zero when fewer than
four cities qualify instead of quietly reporting a smaller city set.

---

## D. Replay, updates and accounting

**R-D1 | FIFO keeps arrival order.** Slots are stored in arrival order and the
front is evicted, so the next eviction removes the next-oldest complete scenario.
(A first implementation replaced slot 0 in place, which silently made the second
victim the *newest* scenario; the corrected behaviour is pinned by
`test_fifo_keeps_arrival_order_so_the_next_victim_is_the_next_oldest`.)

**R-D2 | Reservoir counting.** Textbook Algorithm R over *distinct* arrivals:
`seen_count` increments on first acceptance only. Re-offering a live scenario,
re-sampling it, or restoring a checkpoint never increments it; the set of counted
ids is checkpointed with the buffer. A scenario that was counted, evicted, and
offered again is accepted but not counted twice (protocol §6, handoff §5.2).

**R-D3 | Nothing points back to disk.** A slot stores the eight arrays plus
`scenario_id`, `city_name`, `provenance_group_id`, `arrival_index`,
`focal_track_id`, `focal_type`, `aux_count`. `raw_path` and hashes are dropped on
insert, and a test asserts the serialized buffer never contains the raw path.

**R-D4 | First-city cache initialisation.** At fork, both replay methods are
seeded from the *same* first-city core pool in the same arrival order; the
checkpoint records that content hash. The first city is therefore already in the
cache when stage 1 begins, matching §6.

**R-D5 | FIFO semantics at formal scale (flagged, not resolved).** With capacity
1,135 slots and a 4,000-scenario stage pool, ingesting the whole current pool
before training replaces the cache entirely, so FIFO-vs-Reservoir is
"recent coverage vs full-history coverage", not a subtle sampling difference
(handoff §5.2). The code records per-stage `replay_before`/`replay_after` audits
(city counts, evictions, seen_count, content hash) so the claim can be checked
from the run report; at the synthetic development scale the cache never fills and
**eviction is therefore unexercised in end-to-end runs** (it is unit-tested
directly).

**R-D6 | Return snapshots.** `return_snapshot_schedule(U) = (0, U/4, U/2, 3U/4, U)`,
which is exactly the protocol's `0, 250, 500, 750, 1000` at `U = 1000` and keeps
the same proportions for a different `U` (§6.2). Update 0 is the M3 model itself.
`Frozen` has no return-stage update, so its curve contains only update 0.

**R-D7 | Scale profiles.** The frozen composition (32 = 16 + 16) is enforced in
the `protocol` profile. `unit_test_micro` / `development_micro` shrink the batch
proportionally for mechanics tests and smoke runs, and the profile name travels
with every produced record. Numbers from a micro profile are never E3 results.

**R-D8 | Invalid handling.** A non-finite prediction produces
`invalid_reason = nonfinite_prediction` with `NaN` metrics; it is excluded from
city means but counted by `invalid_counts`, never interpolated and never used to
shrink the ADE denominator silently. `fde()` raises if the endpoint label is
missing rather than substituting the last visible step.

---

## E. Statistics

**R-E1 | `statistics.py` provenance.** The module was present in the tree when
this implementation started (written by the coordinating agent) and was kept
rather than duplicated. Two changes were made: (i) the per-city provenance-group
draw is now hoisted out of the order loop, because protocol §9.1.3 requires the
same group draw for a city across orders, methods, seeds and checkpoints;
(ii) an adapter section was appended (`rows_to_scenario_errors`,
`city_order_seed_means`, `paired_effect_from_rows`, `bootstrap_from_rows`,
`forgetting_table`, `aulc`) so the estimator consumes the §12 metric rows the
evaluator emits, and so the per-order old-city sets (O1: D1,D2,D3; O2: D4,D3,D2)
are handled explicitly instead of being averaged together.

**R-E2 | Same-method contrast is exactly zero** and row shuffling does not change
any estimate; both are pinned by tests. Missing pairs raise `PairingError`.

**R-E3 | Weighting.** Old city → order → seed, within a seed; city estimates stay
scene-equal-weight (a group with more scenarios dominates the city mean, verified
by hand). The two orders are fixed conditions and are never resampled.

**U-E4.** The bootstrap's finite-sample behaviour on real group sizes (how many
groups per city the 256-bucket fallback produces, and whether the panel is large
enough for the interval to be informative) is untested; everything so far uses
hand-built rows or synthetic fixtures.

---

## F. Environment and process

**R-F1 | Interpreter.** `environments/e34-py312/Scripts/python.exe`
(Python 3.12.7, torch 2.6.0+cu124, numpy 1.26.4). Its stdlib resolves to the
base Anaconda installation because it is a virtual environment; the base
environment was not modified and no packages were installed or upgraded.

**R-F2 | `DataLoader` workers.** `LearningConfig.num_workers` defaults to `0`:
the machine report records that named-pipe errors break worker processes in this
sandbox. The dataset is a plain sequence, so `num_workers=0` is the supported
path.

**R-F3 | Multiprocessing guards.** Every script has an
`if __name__ == "__main__":` guard and calls `multiprocessing.freeze_support()`.

**R-F4 | Development-only.** The formal matrix (5 seeds × 2 orders × 4 methods)
was **not** run, the protocol was not frozen, and no results file claims
otherwise. `results/dev/development_run.json` carries `protocol_scale: false`.

**R-F5 | Writing protection.** `guard_writing_disabled` reads
`continual_driving_extensions/.research/WORKFLOW_CONTROL.json` and raises if
`writing_authorized` or `manuscript_export_enabled` is true; the experiment
package has no manuscript output path.

---

## G. Summary of what is NOT verified

1. Any property of the real Argoverse 2 archive: the 110-step layout, the
   `observed` segmentation, the presence of `map_id`/`slice_id`, map uniqueness,
   city coverage, and the resulting four-city selection.
2. Anything at protocol scale: learnability, step time, memory, the 1,000-update
   schedule, whether the 100 MB budget actually evicts, and whether the formal
   panel sizes exist.
3. Anything on GPU; all executed runs were CPU.
4. Whether the model is *good* in any sense. Only mechanics, invariants and the
   absence of obvious implementation errors were checked.
5. Whether the map-conditioned branch is *useful*: a dependency check confirms
   the map changes the output, but no shuffle ablation was run (protocol §5.5
   keeps that as a development diagnostic, not a formal condition).
