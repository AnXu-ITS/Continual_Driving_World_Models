# E5 Final Technical Handoff

**Final status:** `E5 = ARCHIVED_FOR_PAPER_WRITING`, `E5_v2 = NO_GO_FORMAL`,
`STOPPED_AT_GATE_B`, `writing_authorized = false`.

This document is the technical narrative a reader needs before touching any number. It records
what was built, what was measured, what the result is at its true strength, and exactly why the
second development round stopped.

---

## 1. The scientific question that was actually asked

E5 asks three nested questions:

| ID | Question |
|---|---|
| RQ5.1 | Does an adaptation mechanism developed for a **robot** world model transfer to a **driving** world model? |
| RQ5.2 | Does adaptation **persist** across episode boundaries, and does it survive a distribution shift and a return to the original condition? |
| RQ5.3 | Does an adaptation update reach a **fixed decision interface** and change the executed action? |

Three methods differ in **one thing only** — parameter persistence:

| Method | Adaptation | Persistence |
|---|---|---|
| **F** (Frozen) | none | — |
| **E** (Episodic) | one gradient step per decision | reset at every episode boundary |
| **P** (Persistent) | one gradient step per decision | carried across episodes |

The learning sequence per bundle is **N → S → N_return**: 12 deployment episodes in the base
condition, then the interaction shift, then a return. The bundle — not the episode, the
planning candidate, or the latent patch — is the independent statistical unit.

---

## 2. E5 v1: what was run and what came out

**Scale:** 23 bundles, 69 cells (23 bundles × 3 methods), 2484 deployment episodes, 94,392
adaptation gradient steps, seed window `700000 + 1000*b`.

### 2.1 The primary endpoint is undetermined

`R_N_pred` is the return-block latent-prediction error. The paired contrast is **P − E**:

| Quantity | Value |
|---|---|
| Mean | **+0.003917** |
| Bootstrap 95% (10,000 replicates, seed 20261008) | **[−0.000433, +0.008394]** |
| Per-bundle signs | **+15 / −8** |
| Spans zero | **yes** |

**This is the result.** It is reported as **direction undetermined**.

Four readings are **forbidden** by the analysis specification: no effect, equivalent,
persistent improvement, persistent harm. The interval contains zero *and* the bundle-level
signs are mixed; those are different facts from "the effect is zero", and the recorded
`sign_flips = true` makes the instability explicit.

### 2.2 The procedural control is exact

**E − F is exactly 0.000000** on all four quantities (mean and interval). This is by
construction: F never adapts, so its parameters never move. Its value is as a **harness
check** — it demonstrates that the comparison machinery is wired correctly — not as a
scientific finding.

### 2.3 Condition 1: a real but narrow gain, on the old implementation

An online paired prediction probe, measured *during* the S block:

| Quantity | Value |
|---|---|
| E delta vs frozen reference | **−0.008056** |
| Bootstrap 95% | **[−0.009478, −0.006651]** |
| Bundles negative | **23 / 23** |
| F delta vs frozen reference | **+0.000000** |

This supports **one** claim: episodic adaptation improves the **latent prediction probe**, on
the **v1 implementation**. It does **not** support a driving-benefit claim. The file itself
records `cross_arm_controlled = false`, and the control measurement shows why: mean absolute
action difference **1.6578 m/s²**, with **0 of 276** episodes taking identical actions. The
arms are not doing the same thing, so the cross-arm numbers are labelled **uncontrolled**.

### 2.4 The S shift is composite, and must be described as such

N and S differ in **both** the neighbour interaction response and, as originally written, the
initial-state distribution. A 2×2 cross measurement decomposed the shift into an initial-state
component (+0.90 / +0.13 m) and a response component (−0.16 / −0.93 m), totalling −0.03 m.

**Consequence:** absolute N − S differences must **not** be attributed to the response
mechanism alone. This fact is what motivated the v2 decoupling work in §4.1.

### 2.5 Safety: a guard rail that never fired

The independent contract uses `GAP_MIN = 8.0 m` and `TTC_MIN = 1.5 s`. Over **207 cells**, it
flagged **2**. Both were investigated:

| Cell | Recorded | After the −5.0 m bumper correction | Verdict |
|---|---|---|---|
| P, bundle 9, block N, ep 9, step 3 | 7.930 → | **2.930 m** | below threshold |
| P, bundle 20, block S, ep 11, step 23 | 2.699 → | **−2.301 m** | **physically impossible → artefact** |
| P, bundle 20, block S, ep 11, step 24 | 7.949 → | **2.949 m** | the only clean reading |

At most **one** of these is trustworthy. The TTC clause never triggered in any episode. The
original records and the 2/207 denominator are preserved unaltered.

**The safety channel was never exercised.** Across **4341 observations** the true bumper
clearance never fell below **13.17 m**, while the planner's gap penalty activates only below
**3 m**. The term was identically zero in every observed state. A null safety result here is
therefore **uninformative**, not reassuring.

### 2.6 Resource profiling

Post-formal, on the frozen protocol, single process, CUDA synchronised, 6 episodes per block:

| Method | Cycle per step (s) | Ratio to the 0.5 s control period |
|---|---|---|
| F | 22.47 | 0.0449 |
| E | 26.60 | 0.0532 |
| P | 25.62 | 0.0512 |

Peak VRAM 151.3 MB, peak RSS 1593.1 MB. The recorded label is explicit: **"synchronous
simulated plan-act-adapt — NOT a real-time vehicle claim."** Section 14 permits nothing
stronger.

---

## 3. E5 v1: the defects that were found and fixed

The formal matrix ran, and then the harness was audited. The audit found real defects. Their
disposition matters for how the results may be cited.

### 3.1 Geometry defects

| ID | Defect | Magnitude |
|---|---|---|
| **G1** | No leader **identity continuity** | false closing speeds up to **77.6 m/s**; 100% cured by carrying identity |
| **G2** | Centre-to-centre returned as **bumper clearance** | overstatement of **exactly 5.000 m** (min = mean = max) |
| **G3** | Sentinel `60.0` for "no leader" | disagreed with actual leader presence on **55.7%** of steps |

G2's `exactly 5.000 m`, with minimum equal to mean equal to maximum, is the signature of a
constant offset rather than noise — which is how the defect was identified.

**Decisive scope determination (Case B, bounded):** `BEVRenderer.render()` never reads the
gap (it uses ego `x`/`y`/heading, lane offsets and neighbour `x, y, rel_speed`), and
`egocentric_geometry` has only two production call sites, both merely appending to a buffer.
Therefore **`R_N_pred` — the primary endpoint, in latent space — is unaffected**, while
`R_N_geo` and the contract readings are affected. This is why the primary result survives the
geometry defects and `R_N_geo` does not.

### 3.2 The planner wiring defect — the origin of the E5 v2 round

`FixedPlanner.plan` scored `predictor(z, a)` with `a[:, -1] == a_hist[-1]` — an action that had
**already been executed** — while charging the candidate's own first action `cands[:, 0]` and
returning `cands[best, 0]`.

**Measured consequence:** the first-step readout was constant across all 32 candidates to
1.91e-06; varying `a_hist[-1]` instead moved it (`−4.5 → 26.607`, `0.0 → 24.976`,
`+2.6 → 25.836`). The candidate's action never entered its own prediction.

**Separation after the fix:** on a real SUMO trajectory, v1 gives `|Δgap| = 0.00000000` while
v2 gives `|Δgap| = 2.59501648`.

---

## 4. E5 v2: the bounded development round

E5 v2 was an independent revision built to fix the alignment defect and the geometry semantics
**without touching v1**. It was never formally run.

### 4.1 What was fixed and verified

| Item | Result |
|---|---|
| Action–prediction temporal alignment | **22/22 checks PASS** across all six required test classes |
| Geometry schema | 4 named targets + observation mask; `None` for missing instead of a sentinel |
| Bumper clearance | centre-minus-bumper offset **exactly 5.0000** across all collections |
| Leader identity | 15 / 68 identity changes handled; closing speed formed only within one identity |
| Masked training loss | backward compatibility **proven**: all-ones mask gives `max|dw| = 0.000e+00` |
| N/S initial-state decoupling | identical initial states, max difference **0.00e+00** |

### 4.2 Bounded development tests — all eight passed

| # | Test | Key result |
|---|---|---|
| 1 | Frozen base solvability | **686.1 m**, 22.8–23.0 m/s, stall fraction **0.000**, 0 collisions |
| 2 | AdaJEPA changes the predictor | **14** tensors move, **0** encoder tensors, reset residue **0.000e+00** |
| 3 | E/P lifecycle | F **0**, E **114**, P **114** adapt calls; E residual **0.000e+00** vs P **4.944e-02** |
| 4 | Readout accuracy and response | held-out error: gap 43.61 m, rel speed 0.897, speed **0.875**, accel 0.174 |
| 5 | Update reaches the task term | task-term movement **0.580535** vs candidate range **0.018392** |
| 6 | post-S retention ordering | R_N = +0.000387 measurable, ordering explicit in code |
| 7 | Execution–prediction interface | 120 commands, all finite, one geometry step per action |
| 8 | Resource cost | 120 steps / 5.47 s → **45.60 ms/step** |

### 4.3 One result was reversed during development

At the 24-episode checkpoint the three methods executed **bit-identical commands**, and that was
briefly reported as "the pathway does not reach behaviour". **That conclusion was wrong** and
was retracted. Its cause was an undertrained readout (24 episodes, braking-side speed response
non-monotonic).

After retraining on 96 episodes with a held-out set:

| Quantity | 24 episodes | 96 episodes (held out) |
|---|---|---|
| `ego_speed_ms` error | 2.607 | **0.875** |
| `bumper_gap_m` error | 46.95 | 43.61 |
| braking-side speed slope | **−0.19502** | **+0.01991** |
| mild slope | −0.05959 | +0.04683 |
| accel-side slope | +0.28331 | +0.07996 |

**All three regions are now positive**, so the earlier label-correction attempt (which did
**not** fix the sign) and the data-quantity fix (which **did**) are cleanly separated: the
non-monotonicity was a **data-quantity** problem, not a label problem.

At the design adaptation strength (1 step, lr 5e-4), **P − E divergence = 0.001972 ≠ 0**, and it
grows about 30× with dose (16 steps at lr 5e-3 gives E−F 0.059167, P−E 0.035500). The
**pathway is intact**; E−F = 0 is expected because E resets at each boundary.

### 4.4 Low speed: the two mechanisms were separated

The v1 audit found P stalling in **39.1%** of episodes against F 0.0% and E 1.0%, and proposed
action-smoothing penalties as the maintainer. That account was incomplete. A bounded
press-probe diagnostic (**identical press for every method**, no scenario change) produced:

| Method | Entered low speed | **Recovered** |
|---|---|---|
| F | 67% | **0%** |
| E | 67% | **0%** |
| P | 67% | **0%** |

**M_STICK is generic.** The inability to leave low speed belongs to the controller and cost, not
to any method. Separately, the **spontaneous** entry rate in v2 is **0% for all three**
(min speed 22.64–23.81 m/s, spread 0.000).

**Combined reading, with its limit:** v1's stall is **not reproducible in v2**, and the v1
planner defect is the most economical explanation. But v1 and v2 differ in **more than one
respect** (alignment, candidate set, geometry labels, readout training quantity), so the
alignment **cannot be isolated** as the sole cause. This is an explanation, not an isolated
causal claim.

### 4.5 A2: the near-field profile, and why it failed

The safety term being dormant was traced to the scenario, so a bounded **Near-field Interaction
Profile** was developed: an explicit `initial_lead_gap` (8–24 m) shared **identically** by both
mechanisms, plus a longer same-lane platoon.

Two defects in the first attempt were caught by a construction check and fixed:

| Defect | Symptom | Fix |
|---|---|---|
| Platoon spacing **multiplied** instead of accumulated | **overlapping vehicles**, minimum clearance **−4.888 m** | place each vehicle ahead of the *previous* one |
| Seed included `spec_id` | N and S drew **different grids** (16.533 vs 15.930) | layout-independent key when a profile declares a layout |

After the fix, the construction check **PASSED**: identical initial states (mean **16.067** for
both), no overlap, minimum clearance **3.061 m**, smallest initial gap **8.1 m** — above the
8.0 m contract threshold, so no initial state is itself a violation.

**But coverage still failed**, measured with fixed policies independent of F/E/P:

| Quantity | Archived | Near-field profile |
|---|---|---|
| Minimum clearance | 13.17 m | **15.43 m** |
| Below 20 m | ≈0 | **6 / 1380 steps (0.43%)** |
| **Below the 8 m contract threshold** | 0 | **0** |
| **Below the 3 m planner knee** | 0 | **0** |
| Median clearance | ~80 m | **122.67 m** |

**Root cause, three layers:** (1) the close initial state does not persist; (2) episode
distance (~790–836 m) vastly exceeds platoon length (~60 m), so the ego drives past it; and
(3) most fundamentally, **a safe car-following controller maintains a large headway by
construction** — IDM's steady-state spacing is ≈ `s0 + vT` ≈ **49 m** at this task's speed.
Sustained sub-8 m clearance would imply collision risk and cannot exist as a *sustainable*
state under physically credible control. Making the safety term continuously active would
require placing the ego permanently in a braking transient, i.e. deliberately creating danger,
which the instruction forbade. **A2 was abandoned on this basis.**

### 4.6 The final gates and the stop

Under the A1 ruling — accept the limitation, keep the N/S decoupling fix, narrow RQ5.3 — three
implementation-validity gates were run. **Two conditions were joined by "or"; the second failed.**

**Gate A — PASS.** With an **exogenous, identical ego action sequence** (so any difference is
attributable to the neighbour response):

| Candidate | Identical initial states | S mechanism engaged | Max position divergence |
|---|---|---|---|
| **shared_nearfield** | **True** (diff **0.00e+00**) | **243** | **103.12 m** |
| archived | **False** (diff 311 m) | 225 | 334.38 m |

The archived distribution genuinely does **not** share initial states, confirming the coupling
was real. `shared_nearfield` was selected on **task feasibility and mechanism coverage**, not on
any F/E/P outcome.

**Gate B — FAIL.** Two candidate actions were fixed **by name before measuring**:
`a_low = −1.0`, `a_high = +1.0`.

| Quantity | Result |
|---|---|
| Alignment holds (candidate reaches its own prediction) | **160 / 160** |
| Predicted-speed response to the ±1.0 action change | **+0.01043 m/s** (range −0.049…+0.056) |
| Cost votes | **a_low 160, a_high 0** |
| Winner flips from one predictor update | **0 / 160** |
| Realized `a_high` | **0** |
| Cost margin before / after the update | 0.906163 / **0.936978** |

The update **does** move the task term (the margin changes), but **never** flips the winner.

**Root cause, quantified:** the speed channel's action sensitivity is **0.010 m/s** for a
2.0 m/s² command difference, while the action penalties scale at ≈**1.8**
(`w_accel·a² + w_jerk·(a−a_prev)²`) and the task-term difference is ≈**0.03**. The sensitivity
is **about two orders of magnitude below** the penalty scale, so the task term cannot decide the
command. A planner-design defect was also found and fixed along the way: all 32 v1 candidates
were random sequences, giving almost no resolution near the operating point, which pinned the
selected command to a single candidate.

**One bug in the gate test itself was caught and fixed:** the first version called `tr.reset()`
immediately after `finetune`, so the "after" measurement compared the unadapted model with
itself — visible as a **literally identical** cost margin (0.905438 before *and* after).

**Therefore:** `STOPPED_AT_GATE_B / NO_GO_FORMAL`, under the pre-registered stopping rule.

---

## 5. RQ5.3 as finally narrowed

Per the A1 ruling, RQ5.3 is restricted to:

> Can a robot-derived predictor adaptation update, **through a fixed driving planning
> interface**, affect **speed prediction, the speed-tracking cost, and an executable action**?

E5 v2 answers: **the first two yes, the third no.** The following are **not** claimed:
near-field gap prediction is validated; collision avoidance; TTC safety; safety-aware planning.

The planner's `gap_knee = 3.0` and `gap_penalty = 40.0` are **unchanged**, and it is recorded
that this cost term is **inert** over the development coverage. `GAP_MIN = 8.0` and
`TTC_MIN = 1.5` are **independent contract thresholds** and must not be confused with the
planner's knee. `R_N_geo` and the safety contract are **restricted diagnostics** and do not
enter the main scientific conclusions.

---

## 6. What a reader should take away

1. The primary v1 endpoint is **undetermined**, and that is the honest result.
2. There **is** a real, narrow, formal gain at the **latent prediction layer** under episodic
   adaptation — on the **old implementation**.
3. The **safety** side of the study is **uninformative**, because the safety term never fired
   and provably could not have under a physically credible controller.
4. The v1 **planner** contained a genuine action–prediction misalignment, now fixed and
   verified; the v1 stall was most likely produced by it.
5. The v2 decision interface **cannot be moved by the prediction update** at the design
   adaptation strength — a **negative** result about the interface, established with a
   pre-registered test and a quantified mechanism.
6. **Nothing here generalises** beyond one simulated merging task with a fixed, hand-designed
   planner. Confidence intervals are reported as measured, with the bundle as the unit.

---

## 7. Where each statement comes from

| Statement | Source in this package |
|---|---|
| Primary endpoint values | `02_.../Independent_Recomputation/independent_recomputation.json` |
| Condition 1 | `02_.../Statistical_Analysis/check1_formal.json` |
| Guard rail | `02_.../Statistical_Analysis/contract_guardrail_investigation.json` |
| Latency | `02_.../Resource_Profiling/latency_breakdown.json` |
| Geometry defects, Case B | `04_.../Geometry_and_Stall_Audit/TECHNICAL-AUDIT-geometry-and-stall.md` |
| All v2 measurements | `03_E5_v2_Development/` and `Development_Log/E5-v2-DEVELOPMENT-LOG.md` |
| Allowed interpretations | `08_.../Claims_Evidence_Matrix.md` |
| Retractions | `08_.../Limitations_and_Invalidated_Claims.md` |
