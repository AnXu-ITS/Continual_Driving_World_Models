# E5-B / E5-C — SUMO driving environment: status and evidence

**Date:** 2026-10-07  **Scope:** the driving domain of the E5 design document
(sections 6, 8, 11, 12). No experiment has been run.

---

## What exists now

`H:\E5\driving\e5_sumo_env.py` — a closed-loop SUMO driving environment that
implements the section 6.2 interface end to end:

```
observable traffic state
  -> semantic BEV (5 x 128 x 128) + ego state
  -> [fixed encoder]           <- not yet built
  -> [action-conditioned predictor]  <- not yet built
  -> [fixed readout / planner]       <- not yet built
```

Design constraints honoured, and *why* each matters:

| Section | Constraint | How it is honoured |
|---|---|---|
| 6.1 | Use SUMO, control the interaction mechanism, real action consequences | TraCI closed loop; ego speed set-point integrated by SUMO's Krauss model |
| 6.2 | BEV is the *idealised state-derived semantic BEV* | Built from simulator state the ego may observe. **Not** camera perception and not described as such anywhere |
| 6.2 | 128x128, ego-centred local frame, ego state, observed neighbours, lane geometry, **no hidden mechanism labels** | 5 semantic channels; neighbours filtered to same/adjacent lane within 60 m; the S label is never an input |
| 6.3 | action must be a real executable control; future target only from actual execution | Acceleration command -> speed set-point; the observed next state is the only target |
| 8 | S changes **only** neighbour interaction response | `NeighbourStyle` holds the only differing knobs (headway `tau`, late-yield delay). Road, `vType` dynamics and the observation interface are byte-identical between N and S |
| 8 | N_return uses **new** initial states and draws | `initial_state_spec` is keyed on `(spec_id, episode_seed)` and never reuses another episode's spec |
| 14 | do not hide time cost; synchronous only | simulator paused between decisions; timing reported below is explicitly a *synchronous simulated* cycle |

### BEV channels

| ch | content |
|---|---|
| 0 | ego footprint + short forward occupancy wedge |
| 1 | observed neighbouring vehicles, intensity = relative closing speed |
| 2 | lane markings |
| 3 | drivable area |
| 4 | ego occupancy history (last 8 frames) |

### The S shift

`shift_style()` vs `base_style()`: headway `tau` 1.0 -> 0.6, and
`yield_delay_steps` 0 -> 6 with `late_yield=True`, which makes following vehicles
hold speed instead of slowing when closing on a slower leader. The ego's initial
gap to its leader is also tightened under S (22-55 m -> 12-26 m) so the same
mechanism produces a measurable response. **Measured effect: +19.3 m of ego
distance over a 30 s episode, consistent across seeds.**

---

## Smoke test results

`H:\E5\driving\test_sumo_env.py`, log at `H:\E5\logs\`:

| Check | Result |
|---|---|
| Episode runs to completion | 60/60 steps, `completed=1.0` |
| BEV shape / dtype | `(5, 128, 128)` float32, values within [0,1] |
| All BEV channels populated | ego 22 px, lane 512 px, drivable 1152 px, history 15 px |
| **Neighbours observable** | **61 of 61 frames**, mean 29.3 px/frame |
| Determinism | same `(spec, seed)` -> identical (distance 852.727 twice) |
| Fresh draws | seed 7 = 852.7 m vs seed 8 = 884.6 m, differ |
| S != N | N 877.9 m vs S 897.2 m, delta +19.3 m |
| Throughput | ~30-250 steps/s (SUMO start-up dominates short runs) |
| Collisions | 0 |

---

## Three real bugs found by measuring, not assuming

Each of these would have silently poisoned the driving experiment.

**1. The ego completed its route and vanished mid-episode.**
First version used a 1200 m road. The ego covers ~1800 m in 60 s, so it reached
the end, SUMO removed it, and `getPosition("ego")` raised `TraCIException`.
*Fix:* road lengthened to 6000 m so no vehicle can traverse it in one episode,
plus a population-stability guard that re-inserts a vehicle only if it was present
last step and is gone now.

**2. A flood of `The vehicle 'nbX' to add already exists` errors.**
The guard originally probed every configured id every step. SUMO reports a
vehicle as *absent* for one step while it is queued for insertion, so the guard
kept re-adding live vehicles. *Fix:* diff the present-set against the previous
step instead of probing.

**3. The ego observed an EMPTY road for the whole episode (`neighbours = 0 px`).**
Two causes, and the first diagnosis was wrong:
   * The *test* sampled the BEV only at the final step, by which time the
     neighbours had driven apart — so the test was partly at fault.
   * But underneath it was a real modelling defect: neighbours were scattered
     +-220 m and the ego drives ~900 m, so even at 60 steps there was little
     interaction. And with 120 steps, speed differences of a few m/s pushed every
     neighbour outside the 60 m BEV window.
   * *Fix:* neighbours are now placed as a deliberate **leader** just ahead
     (slower than the ego, forcing a response), a **follower** just behind, plus
     ambient traffic; the episode was shortened to 60 steps (30 s); the test now
     measures visibility across all frames.

The method note matters more than the bug: a world model cannot learn interaction
dynamics from an empty road, and "the BEV has the right shape" would have passed
while the experiment was meaningless.

---

## Section 21 steps 5-8: ALL DONE and verified

---

## World model (section 6.3 / 6.4) — built and verified

`H:\E5\driving\e5_world_model.py` + `train_base_wm.py`

```
o_t --[FROZEN encoder]--> z_t (16 tokens x 64)
z_t, a_t --[ADAPTABLE predictor]--> z_hat_{t+1}
z_hat --[FROZEN readout]--> (gap, rel_speed, ego_speed, ego_accel)
      --[FIXED planner]--> first executable acceleration command
```

| Component | Params | Adaptable? |
|---|---|---|
| encoder | 45,584 | **never** (`requires_grad` all False, `eval()` forced) |
| predictor | 224,576 | **23.26%** — `transformer.layers[-1]` + `transformer.norm` only |
| readout | 131,716 | **never** after base training (`freeze()`) |

The predictor deliberately mirrors AdaJEPA's `predictor.transformer.{layers,norm}`
layout, so the E5 predictor-only definition transfers from E5-A unchanged.

### Step 5-6: base learnability — PASS

```
windows: 912   latent (3, 16, 64)
epoch 0: pred MSE 0.084036   readout MSE 558.595007
epoch 3: pred MSE 0.014248   readout MSE 102.888323
-> prediction MSE reduced 83.0%
-> latent per-dim std 0.1517   (no representation collapse)
-> ||F(z,-4.5)-F(z,0)|| = 4.73   ||F(z,0)-F(z,2.6)|| = 2.66
   ||F(z,-4.5)-F(z,2.6)|| = 3.64  against ||F(z,0)|| = 7.45
```

**A real bug was found and fixed here.** With a single shared optimizer on
`loss_pred + loss_read`, the predictor loss went **UP** over training
(1.137 -> 2.305 -> 1.999). The readout starts with an MSE in the hundreds (it
regresses metres and m/s) while the predictor's latent MSE is ~1, so the readout
gradient dominated. Separate optimizers, with the readout trained on a
**detached** prediction, fixed it (0.084 -> 0.014) and also stop the readout from
bending the predictor's representation to ease its own regression — which would
have quietly defeated the section 10.3 decision-utility chain.

### Step 7-8: E/P lifecycle — PASS

Sequence N -> S -> N_return, 4 episodes per block, fixed independent audit panels
(no gradient updates), retention measured **after S and before any N_return**.

| Method | R_N(pred) before->after S | audit(N) after N_return | adapt calls |
|---|---|---|---|
| **F** Frozen | +0.000000 (pred and geo) | 0.011378 (unchanged) | 0 |
| **E** Episodic | **+0.000000** — bit-identical to F | 0.011378 (= before S) | 684 |
| **P** Persistent | **-0.001034** | 0.010234 | 684 |

Reading this honestly:

* **E's reset provably works.** After the full N+S+N_return sequence E's audit
  numbers are *exactly* F's. An imperfect `reset()` could not produce that.
* **The E/P difference is about the return, not about forgetting.** P's R_N is
  *negative* — its N-prediction error at the post-S checkpoint is slightly
  BETTER than before S, so "P forgot N" is not what the numbers say. What differs
  is the endpoint after N_return (P 0.010234 vs E 0.011378): E returns to the base
  model by construction, P carries accumulated S experience into N_return.
* **Neither direction may be claimed as an effect at this scale.** 4 episodes per
  block is a plumbing check, not a measurement.
* **E and P share an identical lifecycle** (same optimizer class, steps and lr;
  same adapted tensor count; encoder adapted by neither). That is the section-20
  "Continualization" gate, and it passes.

### Decision utility (section 10.3) — measured, reported as a chain

24 probes, `M^hold` (frozen base) vs `M^update` (after S adaptation):

```
delta_pred   (latent)   : +0.002592
delta_readout(geometry) :  0.403495
delta_plan   (cost)     : -11.595531   selection changed in 100% of probes
delta_execute(first cmd):  1.352860    command changed in  83% of probes
```

**Reported separately on purpose, and it is not a success story.** The latent
prediction difference is *positive*, i.e. the adapted model is worse on this S
panel, while readout and planner differ substantially. Adaptation demonstrably
propagates all the way to the executable command — which is what section 10.3
asks for — but at this scale that is **not** evidence of improvement. Section 11's
warning applies directly: a change at one level is not evidence for the next.

---

## Honest boundary

- **No E5 experiment has been run.** Infrastructure, a smoke test, and
  plumbing-scale verification (4 episodes/block).
- The 4-episode blocks are **plumbing checks, not measurements.** Section 12.2
  proposes 5 seed bundles x 3 blocks x 20 episodes; that scale must be frozen
  after a variance measurement, and nothing here is an effect size.
- The shift magnitude (+19.3 m) is a *behavioural* difference, not an adaptation
  result.
- The environment is synchronous. Per section 14 any latency measured here is a
  *synchronous simulated* plan-act-adapt cycle and must never be reported as a
  real-time vehicle capability.
- Section 5.3-style parity with the AdaJEPA authors is an **E5-A** obligation and
  remains unperformed; E5-B has no upstream checkpoint to be at parity with.

- **No E5 experiment has been run.** This is infrastructure plus a smoke test.
- The shift magnitude (+19.3 m) is a *behavioural* difference, not an
  adaptation result. It says the S scenario is genuinely different, nothing more.
- The environment is synchronous. Per design section 14, any latency measured
  here is a *synchronous simulated* plan-act-adapt cycle and must never be
  reported as a real-time vehicle capability.
- Design section 12.2's 5 seed bundles x 3 blocks x 20 episodes = 900 deployment
  episodes remain a *proposal*; the scale must be frozen after a variance
  measurement, not assumed.
