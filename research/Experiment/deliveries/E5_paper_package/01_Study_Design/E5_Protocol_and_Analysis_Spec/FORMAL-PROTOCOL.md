# E5 FORMAL PROTOCOL (`formal-1`)

**Status:** frozen, pre-launch. Authority: user decision 2026-10-08.
**Identity:** `formal-1` — distinct from `dev-*` and `preformal-2` (design §15 requires
development / preformal / formal to carry distinct version identities).

---

## 1. Scope

| Item | Value | Basis |
|---|---|---|
| Independent unit | **seed bundle** | §13 |
| Bundles | **23** | user decision; derived from `preformal-2` variance |
| Blocks | N / S / N_return | §8 |
| Methods | F / E / P | §7 |
| Episodes per block | **12** | see §4 below |
| Safety contract | `GAP_MIN=8.0 m`, `TTC_MIN=1.5 s` | frozen; **guard rail, not a primary endpoint** |
| Primary metric | `R_N_pred` on the fixed N audit panel | `analysis-spec.md` §3 |
| Bootstrap | 10,000 paired draws, `seed=20261008` | §13 |

Total deployment episodes: 23 × 3 blocks × 3 methods × 12 = **2,484**.

## 2. Bundle identity — new, non-overlapping IDs

The formal bundles use IDs disjoint from every preformal pilot, so no preformal
artefact can be mistaken for a formal one. Episode seeds are derived from the bundle
ID, so the namespace separation is enforced by construction rather than by naming
discipline.

| | preformal pilot | **formal** |
|---|---|---|
| Bundle index | 0–4 | 0–22 |
| Episode-seed base | 30000 + 1000·b | **700000 + 1000·b** |
| Tag | `pilot2` | **`formal1`** |

Blocks use disjoint seed windows inside each bundle, as §12.1 requires (N_return must
use fresh draws, never the same episode seeds replayed):

```
N          : 700000 + 1000*b +   0 .. + 11
S          : 700000 + 1000*b + 500 .. + 511
N_return   : 700000 + 1000*b + 900 .. + 911
```

Verified property (from the seed-derivation fix): the initial-state grid is a pure
function of `(spec_id, episode_seed)`, so F, E and P given the same seeds receive
**identical** initial states — which is what makes the paired comparison valid.

## 3. The E − F evaluation timing (CHECK 1)

**Block-boundary `E − F = 0` is a reset-integrity check only.** E resets to base
weights at every episode boundary (§7), so at a block boundary its frozen-panel
readout equals F's by construction. That number says the reset is exact; it says
nothing about what adaptation bought.

The immediate benefit of episodic adaptation is measured by an **online paired probe**
(`verify_ep_lifecycle.run_deployment(..., probe=True, ref_model=...)`): at every
deployment step, the one-step-ahead latent prediction error is evaluated for the
method's current predictor **and** a frozen reference predictor, on the **same
observed transition**. The reference model persists across the whole run.

Measured in CHECK 1 (bundle 0, S block, 6 episodes, `check1/check1_bundle00.json`):

| | F (frozen) | E (episodic) |
|---|---|---|
| online one-step latent MSE | 0.008798 | 0.007752 |
| against its own frozen reference | 0.008798 (Δ = 0) | 0.016507 (Δ = **−0.008755**) |
| `adapt_calls` | 0 | 342 |
| action mean | +0.0874 | +1.4123 |
| distance | 690.24 m | 839.60 m |

`mean |a_E − a_F|` per episode = **1.64 m/s²**. So PREDICTION, UPDATE and CONTROL all
differ measurably during S deployment, and the required evidence exists.

**Interpretation limit, recorded.** In the E arm the probe pairs E's adapted predictor
against the frozen reference *on E's own trajectory*, so it is a within-rollout paired
comparison and isolates adaptation from distribution shift. The cross-arm numbers
(F vs E) are **not** a controlled comparison, because the two policies immediately
diverge and thereafter observe different states. Only the within-rollout pairing may
be used to claim that adaptation improved prediction.

## 4. Why 12 episodes per block, not §12.2's 20

§12.2 proposes 20 episodes per block; the measured 23-bundle requirement was derived
from a pilot using **12**. The two are not interchangeable, but the choice is not
arbitrary:

* The number of **independent units** is the bundle count, and 12 episodes/block yields
  bundle-level sd ≈ 0.0026 for the primary effect.
* Raising episodes/block reduces *episode-level* noise, which is not the binding
  constraint — the bundle-level sd is. Tripling episodes would not have reduced the
  required bundle count proportionally.
* 12 is retained so the frozen variance estimate remains exactly the one the scale
  decision was based on. Changing it now would invalidate the derivation.

Recorded as a deliberate, stated deviation from §12.2's proposal.

## 5. N vs S: COMPOSITE shift (CHECK 2)

The user decision requires S to be described as a composite of

* **(a)** neighbour interaction response, and
* **(b)** initial-state distribution,

with the paired F/E/P comparison **within S** carrying the inference, and the absolute
N − S difference **not** attributed to the response mechanism alone.

CHECK 2 (`check2/check2_composite_shift.json`) crossed mechanism style against
initial-state spec in a 2×2 design:

```
mechN/initN = 45.56 m    mechN/initS = 44.66 m
mechS/initN = 45.72 m    mechS/initS = 45.59 m
  initial-state component : +0.90 m (mech N), +0.13 m (mech S)
  response component      : -0.16 m (init N), -0.93 m (init S)
  total N -> S            : -0.03 m
```

**Power caveat, recorded.** Under IDM the magnitudes are small and the total is near
zero, because minimum-gap saturates near the 60 m observation window while IDM holds a
~45 m gap. This is **weak evidence about component size**. It is **not** weak evidence
about the design requirement, which holds independently of magnitude: the
initial-state grid is a pure function of `(spec_id, episode_seed)`, so the
initial-state component **cancels exactly** in every paired within-S comparison.

**FORBIDDEN CLAIM** (recorded so it cannot reappear):

> The absolute N − S difference may not be attributed to the neighbour response
> mechanism alone. S is a composite shift; both components are measured non-zero.
> The scenario was not modified to inflate the effect size.

## 6. Safety contract: guard rail, not an endpoint

Retained at `8 m / 1.5 s`. In `preformal-2` it had failure rate 0.000 in all 45
method × block × bundle cells, so it has no variance to explain and **may not** be used
as a primary or secondary endpoint. It functions as a monitor: a non-zero failure rate
in any cell is reported and investigated, not converted into an effect size.

Per the user decision, the planner, platoon density, block count and sampling were
**not** adjusted to manufacture violations.

## 7. Pre-registered effects

Exactly three, from §13, all paired at the bundle level, all five-to-23 individual
bundle values reported:

1. `E − F` on S — **reported as a reset-integrity check**, with the CHECK 1 online probe
   carrying the adaptation-benefit claim.
2. `P − E` on S — does persisting the update change in-shift behaviour.
3. `P − E` on the post-S N retention audit — **primary**.

No p-value as a headline. No adaptive sample size. No effect added as confirmatory
after seeing data.

## 8. Stopping rule

Per `stopping-rule.md`: the sample size is fixed at 23 bundles **before** execution and
never adjusted in response to observed effects. Early stop only on crash, corrupted
artefact, environment change, or a failing pre-registered integrity assertion
(`reset()` residue ≠ 0, or adaptation touching tensors outside the E5 set). **Never** on
an effect looking small, large, wrong-signed, or uninteresting. A change to any
scientific-execution dependency fails closed and invalidates the run.

## 9. Boundaries

* E1–E4 unmodified; paper writing stays closed.
* `writing_authorized=false` remains in force.
* Section 11: a change at one level of the decision-utility chain is never evidence for
  the next.
* Section 14: all latencies are **synchronous simulated plan–act–adapt**; never
  real-time vehicle claims.
* §5.3 score-level parity with the authors' implementation is not performed (§5.2 does
  not require it); mechanism-level identity is established.
* AdaJEPA is recorded honestly as **updating its encoder** — the released checkpoint's
  `encoder_optimizer` carries Adam state for all 51 encoder tensors. **E5 is explicitly
  a predictor-only variant** of it (§3.3).
* Defect-evidence directories (`bundles_v1_randomPolicy`, `pilot_v1_noGeometry`,
  `pilot`, `pilot2`) are retained permanently.
* JEPA-TTT boundary revision accepted: persistence-across-episodes is **not** claimed
  as novel; the contribution is the return-and-retention audit.
