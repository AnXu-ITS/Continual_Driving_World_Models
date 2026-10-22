# E5 — Harness defects found by the pre-formal verification

**Date:** 2026-10-08 (round 2)  **Status: all 7 defects CLOSED and verified.**

This document exists because the pre-formal checks were run *before* committing to a
scale. Doing so surfaced seven defects, each of which would have invalidated the
experiment. Every one belongs to the same species: **the harness looked right, ran
without error, and measured the wrong thing.** None of them was visible to "it ran and
produced numbers".

---

## Summary

| # | Defect | Status |
|---|---|---|
| 1 | §6.1 safety contract never implemented → no failure mode | **CLOSED** |
| 2 | World model never reached the actuators → F/E/P bit-identical | **CLOSED** |
| 3 | Base model trained on exogenous RANDOM policy → planner worse than random | **CLOSED** |
| 4 | No vehicle ever placed in the ego's lane → contract vacuous | **CLOSED** |
| 5 | Seed derivation collapsed all episodes onto ONE grid | **CLOSED** |
| 6 | Car-following task still too thin (6.7% active) | **CLOSED** |
| 7 | Safety contract counted adjacent-lane vehicles → false violations | **CLOSED** |

---

## Defect 1 — the §6.1 safety contract was never implemented — CLOSED

**Symptom.** Completion rate 1.000 and collision rate 0.000 for F, E and P identically
across 108 episodes each. No deployment metric could separate the methods.

**Cause.** §6.1 lists "设置固定安全合同" as a reason for using SUMO. It had not been
implemented, so the task had no failure mode.

**Fix.** `e5_safety_contract.py`: `GAP_MIN = 8.0 m` (same-lane leader),
`TTC_MIN = 1.5 s` while closing.

**Why it did not invalidate the frozen M0 hashes.** A safety contract is a property of
the *executed trajectory*, not a reward and not a control input — it is evaluated
offline from recorded geometry. No environment code, observation interface or scenario
parameter changed. Had the fix instead added a reward or an in-run trigger, every M0
checkpoint would have needed retraining.

---

## Defect 2 — the world model never reached the actuators — CLOSED

**Symptom.** Re-analysing the pilot under the contract showed F, E and P producing
**bit-identical** contract failure rates in every block and bundle.

**Cause.** The deployment loop applied an exogenous random policy
(`a = rs.uniform(-2.0, 1.5)`) that was *identical for all three methods*. Adaptation
changed the world model's weights, but the world model's predictions never chose an
action, so the trajectory was method-invariant by construction. RQ5.3 was unanswerable:
without the planner in the loop, `Δexecute` was identically zero.

**Fix.** Wired §6.4 end to end: frozen encoder → adaptable predictor rolls out
candidates → frozen readout → fixed cost → execute the first action of the best
candidate. Verified the policy now changes behaviour (mean_action −0.346 → +0.396,
std 0.975 → 0.167).

---

## Defect 3 — base model trained on an incompetent policy — CLOSED

**Symptom.** With the planner wired in, the planner-driven ego performed **worse than
random**: `mean_min_gap` 0.13 m vs 1.12 m.

**Cause.** `collect()` used `policy="mixed"` = `rs.uniform(-2.0, 1.5)`. The base world
model was therefore fitted only on the dynamics induced by *random* control, and a
predictor that has never seen coherent following behaviour cannot rank candidate action
sequences usefully.

**Why §21 step 6 did not catch it.** That step asks to verify base *learnability* —
loss decreasing, no collapse, action-conditioned. All three held (prediction MSE −83%,
latent std 0.1517, action-conditioning deltas 2.66–4.73 against a norm of 7.45).
Learnability was verified; **competence was not**, and those are different properties.
The safety contract is what exposed the difference.

**Fix.** `e5_policies.py` adds `IDMPolicy` (standard IDM car-following) and
`GapKeepingPolicy`, both **fixed functions of observable state** that never consult the
world model, the method, the bundle or the block — otherwise the base training set would
depend on what is being measured. `RandomPolicy` is retained as the control condition,
because it is the evidence for this defect.

**Verification (n=30 episodes per cell):**

| mechanism | planner min gap | random min gap | planner better |
|---|---|---|---|
| N | **47.21 m** | 41.05 m | yes |
| S | **44.48 m** | 42.39 m | yes |

The ordering is restored in both mechanisms. Defect **CLOSED**.

**A side effect worth recording.** Retraining on competent data improved learnability as
well — prediction MSE reduction went from −76% under random data to **−89%**
(0.072832 → 0.008010), because coherent following behaviour is more learnable than
random control. The defect had been suppressing measurable quality, not merely realism.

---

## Defect 4 — no vehicle was ever placed in the ego's lane — CLOSED

**Symptom.** Under a competent controller the ego had a same-lane leader for **0.0%** of
steps.

**Cause.**

```python
other_lanes = [l for l in range(self.sc.n_lanes) if l != self.sc.ego_lane]
lane = int(rs.choice(other_lanes))     # EVERY neighbour
```

Every neighbour was drawn from the *other* lanes. Two consequences:

1. The §6.1 contract is a car-following constraint on the **same-lane** leader, so with
   no same-lane leader it was vacuously satisfied.
2. `lead_gap` — which **is** the S-vs-N shift, tightening from 22–55 m to 12–26 m — was
   being applied to an adjacent-lane car. The shift therefore did not change the ego's
   following task, which is what §8 requires it to change.

**Fix.** Explicit same-lane placement. Verified: 0.0% → 6.7–8.9% (then see defect 6).

---

## Defect 5 — every episode shared one initial-state grid — CLOSED

The most serious defect found, because it corrupted the *statistics* rather than
producing an obviously wrong number.

**Symptom.** `initial_state_spec` produced a **bit-identical vehicle grid** for episode
seeds 20000, 20001, …, 20100. Six seeds, one grid.

**Root cause.**

```python
seed = int.from_bytes(key.encode(), "little") % (2 ** 31)
```

Three facts combine:

1. The key `"N|20000"` is pure **ASCII**, so every byte has bit 7 clear — the integer is
   a multiple of 256.
2. The last **two** ASCII digits occupy the low **2 bytes**.
3. `2**31` is divisible by 256.

So for any `d < 65536`: `(x + d) mod 2**31 == (x mod 2**31) + d`. Only the digits *above*
the last two affected the seed. Consecutive `episode_seed` values differ only inside
those low bytes, so all collapsed to `808614990`. Even `20100` collided.

**Why it mattered.**

| Requirement | Before |
|---|---|
| §8: N_return uses new initial states and new draws | **violated** — one grid for every block |
| §12.2: fresh paired initial-state list per block | **violated** |
| §13: bundle is the independent unit; episodes are not replicates | **silently corrupted** |

The pilot's "12 episodes per block" counted **repeats of a single initial condition** as
independent episodes — pseudo-replication. It would have inflated every apparent sample
size while making bundle-level variance look smaller than it is. The earlier variance
numbers were therefore not merely stale but **optimistic**.

**Fix and verification.**

```python
seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF
```

| mechanism | episodes | distinct rng_seeds | distinct grids | ego span |
|---|---|---|---|---|
| N | 41 | **41** | **41** | 466.7 m |
| S | 41 | **41** | **41** | 484.3 m |

The `& 0x7FFFFFFF` mask is required because SUMO parses `--seed` as a **signed** 32-bit
integer and rejects the raw digest (`'3644328839' is not a valid integer`). Masking is
safe *here*, unlike the original modulo: the value is already well mixed, so clearing its
top bit maps two distinct hashes onto one seed with probability ~2⁻³¹, instead of
systematically discarding the digits that carried the variation.

---

## Defect 6 — the car-following task was still too thin — CLOSED

**Symptom.** After defect 4, the gap clause was active for only **6.7%** of steps and no
policy came near `GAP_MIN`.

**Cause.** The leader was placed only 22–55 m ahead while the ego covers ~75 m per
episode, so it was either passed or drifted beyond the 60 m BEV window (measured:
`gap == 60.00` for the majority of steps).

**Fix.** A two-vehicle same-lane **platoon**: `nb0` at `lead_gap` (the S shift proper),
`nb1` speed-matched 35–45 m behind it so at least one same-lane vehicle stays inside the
observation window. The platoon is left free to disperse — the environment's interaction
mechanism acts on it as on any other vehicle, so its motion is emergent, not scripted.

**Verification.**

| mechanism | policy | active steps | min gap |
|---|---|---|---|
| N | IDM | **14.8%** | 15.69 m |
| N | random | 20.2% | 17.23 m |
| S | IDM | **18.0%** | **11.72 m** |
| S | random | 9.4% | 16.07 m |

Roughly doubled, and the S condition now brings the minimum gap to 11.72 m — within
50% of the 8 m threshold, so a degraded controller can plausibly reach a violation. The
task now has headroom for the contract to discriminate.

---

## Defect 7 — the contract counted adjacent-lane vehicles — CLOSED

**Symptom.** IDM "violated" the contract on every episode with a minimum gap of 2.76 m,
which contradicts IDM's design (steady-state gap ≈ 49 m).

**Cause.** The clearance function took the nearest leader in the same **or an adjacent**
lane. A step-by-step trace showed the reported gap collapsing 31.78 m → 3.02 m in one
step while the closing rate stayed **positive** (+6.54 m/s, i.e. pulling away) — which is
impossible for a genuine car-following constraint. The cause was ordinary **overtaking**:
the ego in lane 1 passing a slower vehicle in lane 0, 3.2 m away laterally.

**Fix.** The contract applies to same-lane leaders only. `egocentric_geometry` now
returns the same-lane pair in columns 0–1 and the adjacent-lane pair as `lat_gap` /
`lat_speed` in columns 4–5 — observed, but excluded from the longitudinal contract. The
readout was widened to predict all six columns so its output can be compared against
recorded geometry without column bookkeeping (the planner indexes columns absolutely,
so appending is safe).

**A claim withdrawn.** An earlier version of this contract reported "failure rate 0.000
for mild random, 1.000 for brake-hard" and I described it as discriminating. That
conclusion was an **artefact of defect 7** — the "violations" were overtaking manoeuvres.
With the lane scope corrected, the honest position is that the contract does not
currently produce violations under any tested policy, and its discriminating power
rests on the headroom measured in defect 6 (S minimum gap 11.72 m against a threshold of
8.0 m) rather than on a demonstrated violation.

---

## Effect on the frozen artefacts

| Artefact | Effect |
|---|---|
| Five M0 hashes | **REGENERATED** — geometry went 4 → 6 columns, scenario gained a same-lane platoon, seed derivation changed |
| Scenario hash | **REGENERATED** |
| Audit panels | **REGENERATED** |
| Safety contract thresholds | concept unchanged; activation rate re-established at 14.8–20.2% |
| Variance measurement | **INVALID, and was optimistic** because of defect 5 |
| Source checkpoint / source trees | unaffected |

Nothing was retrained on a broken scenario beyond the pilot, so no substantial compute
was wasted — which is precisely what the preformal stage exists for.

---

## Remaining open work before formal execution

1. **Re-run the variance pilot** on the corrected harness (seed fix, platoon, planner
   wired in, competent base). The previous estimate is void and was optimistic.
2. **Decide the safety-contract activation target.** 14.8–20.2% is workable but modest;
   if the user wants the contract to bind more tightly, the thresholds or the platoon
   density are the levers, and they must be fixed *now* rather than after seeing results.
3. Then close `analysis-spec.md` and `stopping-rule.md`, regenerate the freeze manifest,
   and declare `formal-1`.
