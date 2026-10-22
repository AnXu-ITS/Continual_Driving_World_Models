# E5 Research Questions

**Status.** E5 is `ARCHIVED_FOR_PAPER_WRITING`; E5 v2 is `NO_GO_FORMAL`.
`writing_authorized = false`.

This file states the questions as they were actually asked, and records what the study was and
was not able to answer. Read it with `08_Literature_and_Limitations/Claims_Evidence_Matrix.md`.

---

## RQ5.1 — Transferability

> Does an adaptation mechanism developed for a **robot** world model transfer to an
> **autonomous-driving** world model?

**Design.** A source-domain encoder and predictor are reused; the driving task supplies the
observation and action interface and the learning sequence.

**What was established.** The mechanism transfers **operationally**: the closed-loop
self-supervised update runs in the driving loop (23 bundles, 2484 deployment episodes, 94,392
adaptation gradient steps), the predictor-only boundary holds (52,240 of 224,576 predictor
parameters adaptable, 23.26%; encoder untouched; `reset()` residue `0.000e+00`), and an update
demonstrably changes the predictor.

**What was NOT established.** A **benefit** from the transfer. The recorded source-domain
adaptation values across three episodes were **−242.5% / +40.4% / +88.9%** (mean −13.6%), which
is explicitly **not** evidence of a benefit.

**Status:** mechanism transfers; benefit **not** shown.

---

## RQ5.2 — Continualizability

> Does adaptation **persist** across episode boundaries, and does it **survive a distribution
> shift** and a **return** to the original condition?

**Design.** Three methods differing only in parameter persistence — F Frozen, E Episodic
(reset at each boundary), P Persistent — over an **N → S → N_return** schedule, 12 episodes per
block.

**What was established.**

| Finding | Value |
|---|---|
| E and P take identical numbers of adaptation steps | **114 / 114** per cell set — the comparison is fair |
| E ends a block at base weights exactly | residual **0.000e+00** |
| P ends a block away from base weights | residual **4.944e-02** |
| The S-block shift is **composite** | initial-state +0.90 / +0.13 m; response −0.16 / −0.93 m; total −0.03 m |

**Primary endpoint, `R_N_pred` P − E:** mean **+0.003917**, bootstrap 95%
**[−0.000433, +0.008394]**, per-bundle **+15 / −8**, `sign_flips = true`.

**Result: DIRECTION UNDETERMINED.** Four readings are forbidden by the analysis specification:
no effect, equivalent, persistent improvement, persistent harm.

**Secondary, `return_N_pred` P − E:** mean **−0.001951**, interval **[−0.005249, +0.001142]**,
signs **+8 / −15** — a negative point estimate, not support for improved retention.

**Narrow formal gain.** The Condition 1 online paired probe shows **E delta vs frozen reference
= −0.008056**, interval **[−0.009478, −0.006651]**, negative in **23/23** bundles, F delta
**+0.000000**. This supports a gain at the **latent prediction layer**, on the **old
implementation** — and nothing about driving.

**Status:** persistence is **implemented and verified**; its **effect direction is
undetermined**; a narrow latent-prediction gain **is** established.

---

## RQ5.3 — Decision utility

> Does an adaptation update reach a **fixed decision interface** and change the executed
> action?

**As finally narrowed by the A1 ruling** (this is the operative wording):

> Can a robot-derived predictor adaptation update, through a fixed driving planning interface,
> affect **speed prediction**, the **speed-tracking cost**, and an **executable action**?

**Explicitly NOT claimed:** validated near-field gap prediction; collision avoidance; TTC
safety; safety-aware planning.

### What was established

| Link in the chain | Result |
|---|---|
| Update changes the predictor | **yes** — 14 tensors move |
| Update changes the planner's task term | **yes** — movement **0.580535** against a candidate range of **0.018392** |
| Update changes the **selected executable action** | **NO** |

**Gate B, predeclared test** with `a_low = −1.0` and `a_high = +1.0`:

| Measurement | Result |
|---|---|
| Alignment holds (candidate reaches its own prediction) | **160 / 160** |
| Predicted-speed response to the ±1.0 action change | **+0.01043 m/s** |
| `a_low` / `a_high` wins | **160 / 0** |
| Winner flips from one predictor update | **0 / 160** |
| Realized `a_high` | **0** |
| Cost margin before / after the update | 0.9061627 / 0.9369780 |

**Mechanism:** the speed channel's action sensitivity is **0.010 m/s** for a 2.0 m/s² command
difference, while the action penalties scale at **≈1.8** and the task-term difference is
**≈0.03** — about **two orders of magnitude** too small to decide the command.

**Status: RQ5.3 cannot be established on this interface.** `STOPPED_AT_GATE_B /
NO_GO_FORMAL`.

### Why the safety dimension is separately uninformative

The planner's gap penalty (`gap_knee = 3.0 m`) was **identically zero in every observed state**:
across **4341 observations plus a 360-step independent scan**, true bumper clearance never fell
below **13.17 m**. A bounded near-field profile raised coverage but still produced **0**
observations below the 8 m contract threshold and **0** below the 3 m knee, because a safe
car-following controller maintains a large headway by construction (IDM steady state
≈ `s0 + vT` ≈ **49 m** here).

`GAP_MIN = 8.0` and `TTC_MIN = 1.5` are **independent contract thresholds**; they must not be
confused with the planner's `gap_knee = 3.0`. `R_N_geo` and the safety contract are
**restricted diagnostics** and do not enter the main conclusions.

---

## Cross-cutting

| Question | Answer |
|---|---|
| Is persistent test-time adaptation novel here? | **No** — prior art in JEPA-TTT (§3.3; Table A5 persistent 0.7292 vs reset 0.2890) |
| Are decision-aligned latent world models novel here? | **No** — D-JEPA |
| What is E5's narrowest defensible contribution? | **Return-and-retention after N → S → N_return**, plus a measured **negative** result about whether a generic update reaches a fixed interface |
| Does anything here generalise beyond the task? | **No** — one simulated merging task, one fixed hand-designed planner, BEV renders only |

## Level discipline (§11)

A change at one level of the decision-utility chain is **not** evidence for the next. In
particular, Gate A's PASS is a **design-validity** result — it shows the two mechanisms are
separable from identical starting states — and says nothing about method quality. Likewise
RQ5.1's operational transfer says nothing about benefit, and RQ5.2's verified persistence says
nothing about direction.
