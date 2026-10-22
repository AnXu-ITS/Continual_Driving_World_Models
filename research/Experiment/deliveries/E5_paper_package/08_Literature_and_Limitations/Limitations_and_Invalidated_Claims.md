# Limitations and Invalidated Claims

**Why this file exists.** During E5 several conclusions were proposed, measured, and then
**retracted or narrowed**. Others were never supportable in the first place. If any of them
reappears in writing, it will be wrong. This file records each one, the evidence that killed it,
and what replaced it.

Keep this beside `Claims_Evidence_Matrix.md`. The matrix says what may be claimed; this file
says what may **not**.

---

## 1. Retracted during the work

### R1. "The readout speed response has the wrong sign — a readout/label defect"

- **Status:** **RETRACTED.**
- **Where it still appears:** `03_E5_v2_Development/Geometry_and_Planner_Fixes/readout_action_response.json`
  carries the verdict string `"readout speed response has the WRONG sign - readout/label defect"`.
  **The file is original evidence and was deliberately not edited.** Do not quote its verdict.
- **Why it was wrong:** the response is **non-monotonic**, not wrong-signed. A blanket wrong-sign
  claim was an over-reading of a sweep that had a minimum at `a = +0.064`.
- **What the data actually show:** local slopes were braking **−0.34373**, mild **−0.27378**,
  accel **+0.32689**, with the minimum at `a = +0.064` (25.0149 m/s). The developing side
  behaves sensibly; the braking side does not.
- **What replaced it:** a recorded pair of lists in `readout_local_slope.json` —
  `supported_claims` and `unsupported_claims` — which explicitly forbids "a blanket wrong-sign
  claim for the speed response".
- **Final disposition:** the braking-side sign was **resolved** by training on 4× data
  (−0.19502 → **+0.01991**), so this is now a closed issue rather than an open defect.

### R2. "The geometry label error caused the non-monotonic speed response"

- **Status:** **REFUTED by measurement, then superseded.**
- **Why it was wrong:** the readout was **retrained on corrected v2 geometry labels** and the
  braking-side slope **remained negative** (−0.19502). If labels had been the cause, retraining
  on correct labels would have fixed it.
- **What replaced it:** the cause was **data quantity**. With 96 episodes instead of 24, all
  three regions became positive (+0.01991 / +0.04683 / +0.07996).
- **Lesson worth keeping:** the label correction and the data-quantity fix are cleanly
  separated by this sequence, which is why the retraining had to be run twice.

### R3. "The action penalties reward ever-harder braking"

- **Status:** **REFUTED by data.**
- **Why it was wrong:** at the extremes, harder braking costs **more**, not less:
  `a = −1.0` → 2.433, `a = −4.5` → 12.623.
- **What replaced it:** the stall is maintained by the penalty landscape around the **zero**
  command, not by a runaway incentive toward maximum braking.

### R4. "F, E and P execute bit-identical commands, so adaptation never reaches behaviour"

- **Status:** **RETRACTED.**
- **Why it was wrong:** the measurement was made with an **undertrained 24-episode readout**
  whose speed response was still non-monotonic. The conclusion was a property of that
  checkpoint, not of the architecture.
- **What replaced it:** with the corrected checkpoint, at the **design adaptation strength**,
  **P − E divergence = 0.001972 ≠ 0**, growing about **30×** with dose. The pathway is
  **intact**; E−F = 0 is expected because E resets at each episode boundary.
- **Important:** this retraction concerns *whether adaptation reaches behaviour*. The
  **separate** Gate B failure — that the task term cannot change the *selected executable
  action* — **stands** and is a different claim.

### R5. "P's stall is maintained by a P-specific action-smoothing trap"

- **Status:** **CORRECTED / NARROWED.**
- **Why it was wrong:** the trap is **not** P-specific. Under an identical press, recovery was
  **0% for F, E and P alike**, and v2's spontaneous low-speed entry rate is **0% for all three**.
- **What replaced it:** **M_STICK is generic** (a property of the controller and cost), so P's
  higher v1 stall rate would have to be explained by **M_ENTER** — and in v2 no method enters
  low speed at all.
- **Limit on the replacement:** v1's stall is not reproducible in v2, and the v1 planner defect
  is the most economical explanation, **but v1 and v2 differ in more than one respect**, so the
  alignment **cannot be isolated** as the sole cause.

### R6. "A single braking press is enough to place the ego in the low-speed region"

- **Status:** **WRONG AS DESIGNED.**
- **Why:** one −4.5 m/s² step over 0.5 s removes only ≈2.25 m/s, so all three methods stayed at
  21.9–25.2 m/s and the diagnostic could not separate the mechanisms. It was correctly reported
  as **inconclusive** rather than spun, then redesigned with a sustained press.

---

## 2. Claims that were never supportable

| Claim | Why it fails |
|---|---|
| **The sub-8 m clearance "violations" show a safety problem.** | At most **one** of the three readings is trustworthy. `2.699 → −2.301 m` is **physically impossible** and is an artefact. The TTC clause never triggered. |
| **A null safety result means the methods are equally safe.** | The contract **never had a chance to fire**: true clearance never fell below **13.17 m** over 4341 observations while the penalty activates below **3 m**. Uninformative, not reassuring. |
| **`R_N_geo` is a validated geometric result.** | The v1 geometric labels are known-defective (constant 5.000 m offset; sentinel confusion on 55.7% of steps; 77.6 m/s false closing speeds). Report at most as a **restricted diagnostic**. |
| **P improves retention.** | `return_N_pred` P−E = **−0.001951**, interval **[−0.005249, +0.001142]**, signs **+8 / −15**. The point estimate is *negative*. |
| **The primary endpoint shows no effect.** | The interval spans zero *and* the bundle signs are mixed (+15 / −8). That is **undetermined**, a different statement, and one of the four explicitly forbidden readings. |
| **Cross-arm Condition 1 numbers support a driving benefit.** | `cross_arm_controlled = false`; mean abs action difference **1.6578 m/s²**; **0 / 276** episodes took identical actions. |
| **The method is real-time capable.** | Cycle per step is **22.5–26.6 s** against a 0.5 s control period. Section 14 permits only the synchronous simulated claim. |
| **Persistent test-time adaptation for world models is E5's novelty.** | It is prior art in JEPA-TTT (its §3.3; Table A5 persistent **0.7292** vs reset **0.2890**). |
| **Decision-aligned latent world models are E5's novelty.** | D-JEPA is exactly that. E5 did **not** train for decision alignment. |
| **Robot world-model algorithms generally transfer to driving.** | One predictor-only variant, one simulated merging task, an untrained planner. No basis for generalisation. |
| **The robot→driving transfer is demonstrated.** | Source-domain adaptation value across 3 episodes was **−242.5% / +40.4% / +88.9%** (mean −13.6%), recorded explicitly as *not* evidence of benefit. |
| **E5 v2 produced formal results.** | E5 v2 was **never formally run**. It has no 23-bundle matrix. It is `DEVELOPMENT_ONLY`. |
| **Gate B FAIL means persistent adaptation is ineffective.** | Gate B is a statement about the **decision interface** (speed sensitivity 0.01043 m/s vs penalty scale ≈1.8), not about adaptation's value. |

---

## 3. Known limitations that are not retractions

These are real properties of the study, to be stated in a limitations section:

1. **The safety channel is inert by construction.** Under physically credible car-following,
   sustained sub-8 m clearance cannot exist as a steady state (IDM headway ≈ `s0 + vT` ≈ 49 m
   here). The planner's gap penalty therefore cannot be exercised in this task. Demonstrated
   directly: the near-field profile reached 15.43 m minimum, with **0** observations below 8 m.
2. **The S shift is composite.** N and S differed in **both** interaction response and
   initial-state distribution in v1. The v2 decoupling fixes this but was never formally run.
3. **The v2 planner interface is action-penalty dominated.** Ratio ≈ **2 orders of magnitude**.
   A deterministic 31-level candidate grid fixed a genuine resolution defect but did not change
   this.
4. **`bumper_gap_m` regression is mean-reverting.** Held-out error 43.61 m, **worse** than a
   constant predictor's 34.78 m and much worse than a speed-binned predictor's 27.34 m.
   Predictions compress to 92–107 m while labels span 18–323 m — the expected consequence of
   squared-error training on a heavy-tailed target. It does not affect the decision, because
   the planner's gap term is inert.
5. **The readout has no near-field sensitivity.** It predicted below 80 m on **0 / 878** held-out
   observations while **442** were truly below 80 m.
6. **One simulated task, one modality.** SUMO merging, 224×224 RGB BEV renders. No CARLA, no
   real vehicle, no point clouds, no other interaction mechanisms.
7. **Planner adaptation strength is small by design.** One gradient step per decision,
   last transformer layer only, 52,240 of 224,576 predictor parameters (23.26%).
8. **PointMaze data are low-information.** Agent ≈50 of 50,176 px, ~330–384 px change per
   100-frame trajectory (~0.7%): a real constraint on any E5-A claim.
9. **No score-level parity check was performed** between the source and driving domains
   (§5.2 did not require it; §5.3 recorded as not performed).
10. **A change at one level of the decision-utility chain is not evidence for the next**
    (§11). Gate A's PASS is a design-validity result and says nothing about method quality.

---

## 4. How to use this file

- If a sentence you are about to write matches a row in §1 or §2, **stop**.
- If it matches §3, it may be written **as a limitation**, with the stated magnitude.
- Old erroneous artefacts were **not deleted or edited**. Where a file's stored verdict is
  wrong (notably `readout_action_response.json`), the file is present unaltered and the
  correction is recorded here. Cite the correction, not the stored verdict.
- Never let an older result overwrite the newer scientific interpretation: the newest
  interpretation is in `Claims_Evidence_Matrix.md` and `E5_FINAL_HANDOFF.md`.
