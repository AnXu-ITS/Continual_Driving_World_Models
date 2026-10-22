# E5 Analysis Specification (preformal-2)

Status: **sample size now MEASURED; one scale choice remains.**
Required item of design section 15 ("analysis spec").
Machine-readable identity: `FREEZE-MANIFEST.json` → `analysis_spec`.
Measurement: `100-variance-v2.py` on the corrected harness, raw data `/opt/e5/runs/pilot2/`.

---

## 1. Independent statistical unit

**The seed bundle.** Fixed by section 13, which explicitly forbids treating any of the
following as an independent training replicate:

> episode; planning candidate; checkpoint; state; latent patch

Consequence that is easy to get wrong: 900 deployment episodes are **not** 900
independent samples. With 5 bundles the effective n is 5, and every interval reflects
that. This document therefore always reports the full per-bundle vector alongside any
summary, as section 13 requires.

---

## 2. Primary effects

Exactly three, matching section 13:

| # | Effect | Definition |
|---|---|---|
| 1 | **E − F on S** | transferability: does episodic adaptation help under the shift |
| 2 | **P − E on S** | does persisting the update change in-shift behaviour |
| 3 | **P − E on post-S N retention audit** | what persistence costs the original domain |

Each is a **paired bundle effect**: for bundle *b*, take the same quantity under both
methods and subtract. Pairing is not a refinement — episode-level distance sd is 68–73 m
against a bundle-mean spread of 22–41 m, so unpaired comparison would bury the effect in
episode noise.

---

## 3. Metrics, and which is primary

**Primary: `R_N_pred`** — the latent prediction MSE on the fixed N audit panel.
It is what E5's mechanism acts on directly, it is comparable across domains, and it does
not depend on the readout's regression accuracy.

**Secondary: `R_N_geo`** — geometric readout error on the same panel. Section 10.3
requires the decision chain to be traced separately; this must never substitute for the
primary. It is markedly noisier (bundle-level sd an order of magnitude larger relative
to its mean) and is reported for completeness only.

Both are computed on the **fixed independent audit panels** under `torch.no_grad()` with
no call to `finetune`, so the audit cannot contaminate what it measures (§10.2).

---

## 4. The three evaluation streams stay separate

Section 10 forbids merging these. Reported as three blocks, never aggregated:

1. **Online adaptation-stream performance** — the deployment episodes themselves.
   Descriptive only; §12 says these are online data and must not be presented as
   held-out evaluation.
2. **Frozen independent audit** — the N and S panels, no gradient updates. This is
   where the retention quantity lives.
3. **Decision-utility chain** — `Δpred → Δreadout → Δplan → Δexecute`, four separate
   numbers. Section 11 is explicit that a change at one level is not evidence for the
   next.

---

## 5. Retention measurement placement

`R_N = audit_N(after S) − audit_N(before S)`, taken **before any N_return update**.
Section 9 requires this ordering, because measuring retention after N_return would let
"it relearned N quickly" masquerade as retention.

---

## 6. Statistics

| Item | Value |
|---|---|
| Bundle effects | paired, per bundle, **all values always reported** |
| Interval | 10,000-sample **paired bootstrap** over bundles |
| RNG | `numpy.random.default_rng(seed=20261008)` — **fixed**, recorded in the freeze manifest |
| Bundle table | full table always printed, never only the summary |
| Multiple comparisons | 3 pre-registered primary effects; no correction, and no additional effects explored as confirmatory |

No p-value is reported as a headline. With this many bundles a significance claim would
be statistically meaningless, and §12.2 forbids running until significance.

---

## 7. Sample size — MEASURED on the corrected harness

From `100-variance-v2.py`, 5 bundles × 3 methods × 12 episodes/block, planner in the loop:

**Effect 3 (P − E on `R_N_pred`):**

```
values = [-0.002498, -0.004381, -0.001153, +0.001562, -0.004978]
mean   = -0.002290    sd = 0.002635    |mean|/sd = 0.869
95% CI half-width at n=5: +/-0.003271        <-- SPANS ZERO
SIGN FLIPS ACROSS BUNDLES
```

**Effect 2 (P − E on S transfer):**

```
values = [-0.002187, -0.006656, -0.001171, +0.001644, -0.005460]
mean   = -0.002766    sd = 0.003344    |mean|/sd = 0.827     SIGN FLIPS
```

**Effect 1 (E − F):** exactly `0.000000` in all five bundles, for both metrics and all
three blocks.

**Bundles required for a target 95% half-width:**

| target | `R_N_pred` (effect 3) | S transfer (effect 2) |
|---|---|---|
| within 100% of \|mean\| | 8 | 9 |
| within 50% of \|mean\| | **21** | 23 |
| within 25% of \|mean\| | 82 | 90 |

### Reading

The proposed **5 bundles cannot establish even the direction** of effect 3 or effect 2.
A sign flip across bundles means the point estimate is not a stable quantity at this n,
whatever its magnitude.

This is a large improvement on the earlier (void) estimate, which had implied 404
bundles for the same relative precision. The corrected harness has roughly **20× better
signal-to-noise**, because the earlier measurement was inflated by the seed-collapse
defect and by the planner being absent from the loop.

**Choice required (user decision):**

* **(a)** n ≈ 21–23 bundles → intervals within 50% of the effect;
* **(b)** keep n = 5 and reframe the claims as explicitly **descriptive/mechanistic**,
  reporting the full bundle table and declining interval-based inference;
* **(c)** reduce variance further (denser platoon, longer blocks) and re-measure.

Section 13 already anticipates (b): "with five bundles the interval precision is limited,
the individual bundle values must be reported."

---

## 8. Effect 1 is exactly zero — and that is a finding, not a failure

`E − F = 0.000000` in all five bundles, all metrics, all blocks.

This is **predicted by the design**, not evidence that adaptation does nothing. E resets
the predictor to the base weights at every episode boundary (§7), so on a *frozen audit
panel* taken at a block boundary its readout equals F's by construction. The measurement
confirms the reset is exact — which is exactly what the E-arm is supposed to demonstrate.

It is also why effect 2 (P − E) rather than effect 1 carries the continualization signal:
only P's state survives a block boundary, so only P can differ from the reset baseline on
a boundary audit. Effect 1 remains in the pre-registered set because a *non-zero* E − F
would indicate the reset is leaking, which is the failure mode it guards against.

Any report must therefore present effect 1 as a **correctness check**, not as a null
result about adaptation.

---

## 9. The safety contract is currently inert — recorded, not hidden

Across all 45 method × block × bundle cells, the contract failure rate is **0.000**.
The planner-driven ego keeps a minimum same-lane gap of 41–47 m against a threshold of
8 m, so it never approaches a violation.

Earlier measurements on the same scenario showed that the *fixed* IDM controller under
S reaches 11.72 m — within 50% of the threshold — so the contract is not structurally
unreachable; this particular planner is simply conservative, most likely because its cost
function carries an explicit gap penalty.

**Consequence for the analysis.** The contract is retained as a *guard rail* — it would
catch a degraded method — but it may **not** be used as a primary outcome metric, because
it currently has no variance to explain. The audit metrics of §3 remain the operative
ones. If the user wants the contract to carry inferential weight, the levers are the
thresholds, the platoon density, or the planner's gap penalty, and they must be fixed
**before** formal execution rather than after seeing results.

---

## 10. Boundary conditions

* Section 11: a change at one level of the decision-utility chain is never evidence for
  the next.
* Section 14: all measured latencies are **synchronous simulated plan–act–adapt**; never
  real-time vehicle claims.
* The E5-A small-dot limitation (agent ≈50 of 50,176 px) must travel with any E5-A claim.
* PointMaze-Medium renders are bit-exact (replay `maxdev = 0.000e+00`), so frame/state
  pairing is not a source of uncertainty.
