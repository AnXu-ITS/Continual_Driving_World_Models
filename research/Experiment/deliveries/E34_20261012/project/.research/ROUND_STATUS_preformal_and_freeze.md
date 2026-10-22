# E3/E4 round status — preformal and protocol freeze

Written while the E3 preformal trace and the E4 development chain are running.
This file records **what has been frozen, what has been found, and what is still
in flight**. It is a status artifact, not a result: no number here may be cited
as an E3 or E4 finding.

Standing guard rails (unchanged, verified): `writing_authorized=false`,
`manuscript_export_enabled=false`, `mode=experiments_only`,
`stop_after_experiments=true`, `max_concurrent_training_units=1`.

---

## 1. Frozen this round

### 1.1 E3 main cities — `protocol/city_selection.json`

**PIT / MIA / ATX / DTW**, frozen before any preformal or formal model
performance comparison existed. `scripts/freeze_city_selection.py` refuses to run
if a scored report already exists under `results/`.

| field | value |
|---|---|
| selected | PIT, MIA, ATX, DTW |
| reserved external domains (excluded but eligible) | PAO, WDC |
| `formal_training:core` / `:return` per city | 4038/4104, 4043/4152, 4078/4001, 4051/4055 |
| `formal_evaluation` per city | 1001, 1018, 1005, 1006 |
| `preformal_dev` per city | 145, 168, 160, 67 |
| split manifest sha256 | `5800a3b4…d71eb` |
| inventory sha256 | `6f50da31…366368` |

The record explicitly does **not** claim that these four are the best, the most
different, or the most representative of the six. PAO and WDC clear every gate
and are registered as reserved external domains; the main experiment may not add
them later on the basis of results.

### 1.2 E4 replay payload — real bytes, not derived fields

`runs/dev_chain/replay_payload.json` (verdict **PASS**). Collected 113,600 real
transitions and 3,233 real segments, then fed them through the three buffers.

| quantity | measured |
|---|---|
| segment slot payload | 2,033 B (max == min == the theoretical slot exactly) |
| segments per transition | 0.02846 |
| projected segments per protocol chain | 11,384 |
| projected array payload per chain | 23.1 MB vs the 4 MB budget |
| capacity slots | 1,967 |
| reservoir | 1,967 slots, 3,998,911 B, 297 evictions, 969 replacements |
| fifo (DualMemory short component) | 1,967 slots, 3,998,911 B, 1,266 evictions |
| dual | short 491 + long 1,475 slots, 3,996,878 B, within the combined budget |
| full-length vs short segments | 1,821 full / 1,412 short (padding is billed, so both cost 2,033 B) |

**The budget is observed to bind, not merely projected to.** Every buffer's
incremental ledger equals its recomputation from real `nbytes`. The earlier
"~11,667–12,000 segments" extrapolation is now superseded by a measured 11,384.

### 1.3 E4 A/B/C/D development feasibility — `runs/dev_chain/feasibility_audit.json`

Verdict **PASS** on the SUMO backend with a **unified, unrelaxed** safety layer
(`lane_change_mode=256`, `setSpeed` with the uniform clip).

| mechanism | steps | merged | collisions | safety-override steps | final trail gap | final lead gap |
|---|---|---|---|---|---|---|
| A | 52 | yes (t=51) | 0 | 2 (3.8%) | 16.68 m | 13.55 m |
| B | 150 | no (timeout) | 0 | 0 | −8.36 m | 36.36 m |
| C | 53 | yes (t=52) | 0 | 2 (3.8%) | 17.44 m | 12.60 m |
| D | 50 | yes (t=49) | 0 | 2 (4.0%) | 16.62 m | 19.64 m |

Recorded interpretation: the 2 safety-override steps per mechanism are **execution
constraints** — SUMO's lane-change collision avoidance acting while merging into a
lane whose lead gap is closing, with a max residual of 5.6 m/s². They are not
world-model forgetting and not a plasticity effect.

B does not merge within the budget under the *same* program and the *same* safety
layer. That is a **mechanism property** (B has `yield_gain = 0`, so the trailing
vehicle never yields), not an execution constraint, and it is recorded so the
formal A–D comparison cannot later be described as if all arms merged.

Two rejected approaches are recorded in the artifact because they were both
tempting and both wrong:

* a fixed open-loop action program drove the ego into a ~2 m gap under A/B/C,
  where the safety layer overrode every step — that measures the program, not the
  mechanism, and it would have produced the false finding "A/B/C are infeasible"
  and an invitation to relax the safety contract;
* a jerk-limited PD controller could not brake (the limiter also limited
  deceleration) and rear-ended the lead vehicle.

### 1.4 E4 single canonical AULC/bootstrap implementation

`src/statistics.py` is now the **only** implementation. The duplicate that lived
in `src/evaluate.py` is gone; that module keeps delegating compatibility names
and a test asserts the statistical block contains no `np.argsort`,
`np.percentile` or `np.random.default_rng`.

Behaviour change, recorded rather than hidden: the old duplicate silently sorted
a non-monotonic update grid; the canonical version rejects it. `PairingError`
now inherits `KeyError` as well as `ValueError` so older callers that guarded a
lookup with `except KeyError` keep working.

`tests/test_statistics_crosscheck.py` locks: hand-computed AULC, identical curves
→ exactly zero paired difference, input-order permutation invariance, pair-ID
mismatch rejection (including a duplicate cell and a mismatched row pair set),
seed pairing, and bit-for-bit RNG reproducibility (compared on the resample draws
themselves, not on percentiles which can coincide by chance).

### 1.5 E4 development drive made structured and resumable

`src/stream.py` gained an explicit `A20` stationary schedule and
`sequence_for(order, max_blocks=…)`; `stream()` asserts its own block count so a
truncated schedule can never be mistaken for a full order.

`MethodRunner.state_dict()` / `from_state_dict()` now capture the **complete**
learner state — weights, optimizer moments, all three RNG streams, CBP adapter
state and the full memory contents — so a checkpoint restores without re-ingesting
or re-counting anything.

---

## 2. Defects found and fixed in this round (all with regression tests)

| # | severity | symptom | cause | fix |
|---|---|---|---|---|
| D-1 | high | GPU training of the RSSM died on the first reparameterised sample | `MethodRunner.train_rng` was a CPU `torch.Generator` paired with CUDA tensors | generator built on the model's device |
| D-2 | high | CBP failed on the first valid update under CUDA | adapter EMA/utility/age and `reset_rng` were created on the CPU | all built on the tracked layer's device |
| D-3 | high | the 20-block chain died at its first checkpoint | `_memory_state` assumed one `_rng`; `DualMemory` has none (its resampling RNG is in the long sub-buffer) | per-sub-buffer state; round-trip test for every arm with memory |
| D-4 | medium | `DualMemory.recompute_payload_bytes()` silently returned 0 | base implementation sums `self.segments`, which DualMemory does not have | explicit override; the ledger-vs-recompute check now actually checks |
| D-5 | high | restoring a checkpoint on CUDA failed with `TypeError: RNG state must be a torch.ByteTensor` (twice: the training generator, then the CBP reset generator) | PyTorch requires **CPU** `uint8` state even for a CUDA generator, and the CUDA state is 16 bytes while the CPU state is 5056, so a flat list loses the length | length-prefixed byte state; always rebuilt on the CPU; both round-trips verified on CPU and CUDA |
| D-6 | high | resuming a checkpointed model on CUDA failed with `Expected all tensors to be on the same device … cuda:0 and cpu` | `load_state_dict` copies into the existing parameters **and buffers** in place, so `obs_mean`/`obs_scale` stayed on the CPU | `_state_to_device()` moves every tensor entry onto the model's device before loading |
| D-7 | medium | `rho` was frozen at the **larger** value on the strength of a single favourable criterion | the first decision rule only counted criteria that favoured `rho=1e-4`, so its clearly worse probe AULC and final probe error were never charged against it | symmetric attribution across all five pre-declared criteria plus a plasticity veto, applied to the **same measured numbers** by `scripts/redecide_rho.py`; the previous rule and outcome stay in the record |
| D-8 | low (test env) | 30+ tests per extension failed at fixture *setup* with `PermissionError [WinError 5]` | pytest's temp-dir teardown cannot scan/delete under this sandbox, and `tempfile.mkdtemp` directories cannot be written into | both `tests/conftest.py` provide workspace-local `tmp_path`/`tmp_path_factory`; no test logic changed |
| D-9 | high | the CBP arm's checkpoint did not restore to its own state hash (found by the O1 development chain's restore check) | `_restore_cbp` restored the counters but dropped the **replacement event history**, which `state_hash()` hashes | `CBPAdapter.restore_checkpoint()` restores config, enabled flag, EMA, utility, age, credit, counters, events and RNG together; the adapter must reproduce its own checkpoint exactly |
| D-10 | high | the probe matrix could not load a **CUDA** checkpoint into a CPU-configured runner (`Expected either a CPUGeneratorImplStateLegacy of size 5048 or a CPUGeneratorImplState of size 5056 but found the input RNG state size to be 16`) | a generator's state size depends on its device (5056 B CPU, 16 B CUDA), so a checkpoint that does not record the device cannot be restored onto a different one; the same held for the CBP reset generator | checkpoints record the generator device; the generator is rebuilt on the recorded device, and legacy bare byte lists are read by their own length |
| D-11 | low | the stationary `A20` control was rejected by the schedule guard ("each mechanism must appear exactly 5 times") | the balance check is correct for the main orders but wrong for a deliberately stationary control | `assert_schedule_valid(..., require_balanced=...)`, defaulted from the schedule itself; the main orders are still enforced as balanced |

**Process lesson, recorded because it cost real time.** Every one of D-1 … D-6 is a
device-portability defect that the existing suite could not see, because the whole
suite ran on the CPU while the chain ran on CUDA. The first version of the
development driver was also launched on the CPU. The chain then had to be
re-launched four times, each time discovering the next device problem only after
several block-minutes of SUMO. A one-block GPU smoke run before the first 20-block
launch would have surfaced all six in a few minutes.

Suites after the fixes: **E3 178 passed**, **E4 146 passed**.

---

## 2b. CBP `rho` decision (development, Pdev only)

`runs/dev_chain/rho_decision.json`. `Pdev` is a **development-only** probe
mechanism; `P1`, `P2` and every formal probe were never touched, and the task
refuses to run if asked for them.

Measured, at a maturity of 50 updates (see the override note below) over 400
development updates, with the identical independent `Pdev` adaptation set and
panel for both candidates:

| criterion | `rho=1e-5` | `rho=1e-4` | verdict for `1e-4` |
|---|---|---|---|
| probe AULC (m) | **0.733** | 1.019 | unfavourable |
| final probe error (m) | **0.745** | 1.227 | unfavourable |
| absolute improvement (m) | **+0.330** | −0.406 | (the larger rho's curve gets *worse* during adaptation) |
| retention on seen mechanisms (m) | 1.284 | **1.026** | favourable |
| reset fraction | **0.0025** (1 reset) | 0.0425 (17 resets) | unfavourable |
| mean update cost (s) | 0.390 | 0.389 | indistinguishable |

**Frozen: `rho = 1e-5`.** Three of the five pre-declared criteria favour it, the
plasticity veto applies, and it is also the conservative value the instruction
names as the default when the two are not clearly separated in a favourable
direction.

**Maturity override, recorded not hidden.** The protocol maturity is 500 updates,
and a development stream of this size never reaches 500 valid updates per unit, so
CBP would make exactly zero replacements and `rho` could not be compared at all.
The comparison therefore runs with `maturity_updates = 50`. This is a **stress
setting**, not a proposal to change the frozen value: if `rho` shows no advantage
under the more aggressive setting, it certainly shows none under the protocol
value.

---

## 3. Completed this round

### 3.1 E3 preformal — `results/preformal/preformal_report.json`, overall **PASS**

Reduced real run, seed 71201, both orders, four methods, 100 pretrain + 50 updates
per stage, evaluation panel = the 540 `preformal_dev` scenarios (PIT 145, MIA 168,
ATX 160, DTW 67).

| check | result |
|---|---|
| role disjointness | PASS — 537 provenance groups, 0 crossing; preformal vs formal-eval group overlap 0, vs formal-training 0, scenario overlap 0 |
| formal panel touched by a model | **0 rows**; used only for manifest/provenance/hash/sample-count validation |
| `Frozen` unchanged | PASS in both orders (1 distinct hash across all checkpoints, updates counter 0) |
| four arms share one M0 | PASS in both orders (1 distinct weight hash, 1 distinct optimizer hash) |
| FIFO vs Reservoir history | PASS in both orders — different content, equal `seen_count`, different city mixture |
| ADE/FDE from raw predictions | PASS — 21,600 rows recomputed, 0 mismatches, max abs difference 0.0 m |
| city/order/seed aggregation | PASS — 288 cells, max abs delta vs protocol means 0.0, paired effect computable |
| checkpoint restore | PASS — pre- and post-update state hashes identical after 3 replayed updates |
| resources | 936 MiB peak VRAM reserved, 4.9 GiB peak RSS, 31 min per order, 83 min total |

The FIFO/Reservoir divergence is the concrete form of the protocol's own warning:
at M3 FIFO holds **only the current city** (DTW 1135/1135 slots, 15,075 evictions)
while Reservoir holds a **four-city mixture** (PIT 265 / MIA 313 / ATX 280 / DTW
277, 3,057 evictions). With 4,000 scenarios per city and 1,135 slots, the contrast
is recent-vs-full-history coverage, not subtle sampling.

Learnability (recorded, **not** a result and **not** a gate): Sequential ADE over
the 540-scenario panel falls from 5.119 (M0) to 4.320 (M4) in the forward order and
from 4.907 to 4.655 in the reverse order.

One-seed caveat recorded in the artifacts: with a single seed the seed axis cannot
vary, so the crossed bootstrap interval collapses onto the point estimate. The
check verifies the estimator's arithmetic, not an interval width.

### 3.2 E4 development chain — `runs/dev_chain/development_chain.json`, **PASS**

20 blocks × 2,000 transitions per order, updates every 100 transitions with 5
updates per trigger, 2,000 valid optimizer updates per updating arm, checkpoint
every 5 blocks.

| item | O1 | O2 | A20 stationary |
|---|---|---|---|
| transitions | 40,000 | 40,000 | 40,000 (all mechanism A) |
| valid updates per arm | 2,000 | 2,000 | 2,000 |
| `Frozen` unchanged | yes | yes | yes |
| checkpoint restore | FAIL for the CBP arm only | **PASS, all four arms** | **PASS, all four arms** |
| collector cutoffs / segments flagged | 20 / 20 | 19 / 19 | — |
| train seconds | 2,874 | 2,785 | 2,658 |
| peak VRAM reserved | 2.32 GiB | 2.32 GiB | — |
| checkpoint payload | 265.5 MiB | 265.6 MiB | — |

The O1 restore failure is what found the CBP event-history defect (D-9); it is
recorded rather than re-run away, because the check did its job. O2 and A20 pass
all four arms, and a direct round-trip test now covers every arm.

DualMemory stays inside the shared 4 MB budget across every block of both orders:
maximum utilisation 0.8305 (O1) and 0.8340 (O2), with the two sub-buffers billed
separately and the shared total never exceeded.

Probe matrix (`runs/dev_chain/probe_matrix.json`, PASS): 32 curves over
`{O1, O2} × {Sequential, Reservoir, DualMemory, ReservoirCBP} × {5, 10, 15, 20}`
on the independent `Pdev` set (600 real transitions, exact budget, own RNG stream).
Every curve is reported with `E(0)`, `E(U)` and the absolute improvement alongside
the AULC, as the protocol requires.

Recorded limitation: **age 0 is absent** from the matrix, because the
checkpoint-recovery step advances the newest checkpoint (age 20) before the matrix
runs and no age-0 file survives. `D_m = C_20 - C_0` therefore cannot be formed from
this development matrix; it needs a run that preserves the age-0 checkpoint. This
is stated in the artifact instead of being worked around.

### 3.3 Freeze records

* `e3_av2_v1/protocol/PROTOCOL_FREEZE.json` — **GO_FORMAL**
  protocol hash, source-tree hash, data-manifest hashes (split manifest, inventory,
  city selection), analysis-spec hash, fixed seeds `71001…71005`, both orders, the
  stopping rule, preformal PASS, resource PASS, no formal exposure.
* `e4_long_wm_v1/protocol/PROTOCOL_FREEZE.json` — **GO_FORMAL**
  protocol hash, source-tree hash, data-manifest hashes (regime registry, manifest
  schema), analysis-spec hash, `cbp_config` with the frozen `rho = 1e-5`, fixed
  seeds `81001…81005`, orders `O1/O2`, the A20 control, the stopping rule, chain +
  stationary + rho PASS, resource PASS, no formal exposure.

Both records carry the same post-freeze change-control list: after the formal
matrix starts, data, cities, mechanisms, model, update counts, buffer, probe, rho,
metrics, bootstrap and seed count may not change. Repartitioning the evaluation
panel and adding reserved external domains are forbidden outright.

### 3.4 Terminal state

`.research/TERMINAL_STATE.json` — `current_phase = WAITING_FOR_USER_OPTIMIZATION`,
`writing_authorized = false`, `manuscript_export_enabled = false`,
`formal_matrix_started = false`, guard rails verified. **The formal matrix was not
started**, and nothing runs automatically from here.

---

## 4. The one resource number the user should look at first

`GO_FORMAL` is recorded for E4, but the measured projection is the dominant risk:

> one optimizer update costs **1.437 s** at the development scale, and the cost is
> **flat in batch size from 8 to 128 segments** — it is wall-clock-bound on the
> per-timestep launch sequence of the 50-step recurrent pass, not FLOP-bound, so a
> larger batch buys nothing. At the protocol budget of 10,000 updates per arm and
> four updating arms, one chain projects to **≈ 4.0 h**, and the protocol matrix is
> **≈ 44 h** of serial wall clock for the 10 `(seed, order)` chains plus the A20
> control, before the probe matrix.

That is a *measured* projection from real runs, not an assumption, and it is the
reason the freeze record carries the number rather than a promise. It is recorded
as a resource fact; it is not a reason to change any protocol constant, and no
constant was changed.

---

## 5. What was NOT done, deliberately

* The formal matrix was not started for either extension.
* No prose was written; `writing_authorized` stayed false throughout.
* The formal evaluation panel was never scored: it was read only for the four
  permitted validation passes, and the preformal report records
  `formal_panel_rows_touched_by_model: 0`.
* No protocol constant, seed, order, metric or bootstrap setting was changed after
  any result was visible.
* The four-city choice was not revisited, and the two reserved external domains
  were not added.
