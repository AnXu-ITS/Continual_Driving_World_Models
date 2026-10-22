# E5 — Structural audit (pre-retrain)

**Date:** 2026-10-08  **Status:** 5 defects found, 3 fixed and verified, 2 open.

Four defects had already been found by running things. Rather than fix-and-discover
repeatedly, this audits the design document's remaining structural requirements **as a
set**, before paying for a retrain — because a retrain on top of an unstable scenario
would be wasted, and because defect 4 had already invalidated the earlier variance
measurement.

Audit runner: `93-structural-audit.py`. Ground-truth checks of the audit's own
findings: `94-verify-audit-findings.py`, `95-diag-seed-derivation.py`.

---

## Summary

| # | Audit | Verdict |
|---|---|---|
| 1 | §8: S changes only neighbour interaction response | **PASS** (audit was over-strict; see below) |
| 2 | Is there a sustained car-following task? | **FAIL — contract near-vacuous** |
| 3 | Does S produce a measurable behavioural response? | **PASS** (+26.31 m gap difference) |
| 4 | §10.2: are the audit panels usable? | **PASS** |
| 5 | §12.2 / §8: are episode draws independent? | **FAIL → FIXED and verified** |

---

## Defect 5 — every episode shared one initial-state grid — **FIXED, verified**

This is the most serious defect found so far, because it silently corrupted the
*statistics* rather than producing an obviously wrong number.

### Symptom

`initial_state_spec` produced a **bit-identical vehicle grid** for episode seeds
20000, 20001, …, 20100. Six seeds tested, one grid. Extending to 20000–20029: all
identical.

### Root cause

```python
key  = "{}|{}".format(spec_id, int(episode_seed))
seed = int.from_bytes(key.encode(), "little") % (2 ** 31)
```

Three facts combine:

1. The key `"N|20000"` is pure **ASCII**, so every byte has bit 7 clear. The resulting
   integer is therefore a multiple of 256.
2. The last **two** ASCII digits occupy the low **2 bytes**.
3. `2**31` is divisible by 256.

So for any delta `d < 65536`:

```
(x + d) mod 2**31 == (x mod 2**31) + d
```

Only the digits *above* the last two affected the seed. Consecutive `episode_seed`
values differ only inside those low bytes, so they all collapsed to one value
(`808614990` for every seed from 20000 to 20299). Even `20100` collided.

### Why it mattered

| Requirement | Status before the fix |
|---|---|
| §8: N_return uses **new** initial states and **new** episode draws | **violated** — every block used the same grid |
| §12.2: a fresh paired initial-state list per block | **violated** |
| §13: bundle is the independent unit, episodes are not replicates | **silently corrupted** |

The pilot's "12 episodes per block" counted **repeats of a single initial condition**
as independent episodes. That is pseudo-replication, and it would have inflated every
apparent sample size while making the bundle-level variance look smaller than it is.
The earlier variance numbers are therefore not merely stale — they were optimistic.

### Fix

```python
seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little")
```

Full-width mixing, no modular cancellation, stable across Python versions and runs.

### Verification (`96-verify-seed-fix.py`)

| mechanism | episodes | distinct rng_seeds | distinct grids | ego position span |
|---|---|---|---|---|
| N | 41 | **41** | **41** | 466.7 m |
| S | 41 | **41** | **41** | 484.3 m |

---

## Audit 1 — the audit itself was over-strict — **PASS**

It reported FAIL because it demanded that all five style fields differ. §8 requires
only that the shift is **confined to neighbour interaction response**, so unchanged
fields are *expected*. Measured:

| field | N | S | |
|---|---|---|---|
| `tau` | 1.0 | 0.6 | differs |
| `yield_delay_steps` | 0 | 6 | differs |
| `late_yield` | False | True | differs |
| `speed_factor` | 1.0 | 1.0 | same (correct — a vType-dynamics field) |
| `speed_dev` | 0.1 | 0.1 | same (correct) |

Geometry and capacity (`n_lanes`, `road_length`, `speed_limit`, `ego_lane`,
`n_neighbours`, `min_neighbours`) are **identical across N and S**, and the
observation interface is shared. So §8 holds: S changes only the neighbour response,
and the S-vs-N difference in `lead_gap` is a genuine change to the ego's following
task (confirmed by audit 3: **+26.31 m** gap difference, 14/14 episodes with contact
in both conditions, hardest deceleration −4.50 in S vs −1.80 in N).

---

## Defect 4 (recap) — no vehicle in the ego's lane — **FIXED, but insufficient**

`initial_state_spec` drew **every** neighbour from `other_lanes`:

```python
other_lanes = [l for l in range(self.sc.n_lanes) if l != self.sc.ego_lane]
lane = int(rs.choice(other_lanes))
```

So the ego never had a same-lane leader, and `lead_gap` — which *is* the S-vs-N shift —
was applied to an adjacent-lane car. Two consequences: the §6.1 safety contract
(a car-following constraint on the same-lane leader) was vacuous, and the S shift did
not change the following task.

Fixed by explicitly placing `nb0` in the ego's lane. **Result: 0.0% → 6.7–8.9% of
steps with a same-lane leader.** Better, but still far short of a usable
car-following task.

---

## Defect 6 — the car-following task is still too thin — **OPEN**

Measured activation rate of the safety contract's gap clause:

| mechanism | policy | steps with a same-lane leader | min gap | leader contacts / episode |
|---|---|---|---|---|
| N | IDM | **6.7%** | 46.02 m | 1.0 |
| N | random | 8.6% | 37.03 m | 0.9 |
| S | IDM | **8.3%** | 19.72 m | 1.0 |
| S | random | 8.9% | 36.14 m | 0.8 |

No policy reaches a gap below `GAP_MIN = 8.0 m`, so the contract **cannot be
violated** and cannot discriminate. A car-following constraint that is active for
under 9% of steps is not a task.

**Why.** The leader is placed only 22–55 m ahead (12–26 m under S) while the ego
travels ~75 m per episode. The ego either passes the leader or follows it out of the
60 m observation window (measured: `gap = 60.00` for the majority of steps).

**Note the deliberate correction here.** An earlier version of this contract reported
"failure rate 0.000 for mild random, 1.000 for brake-hard" and I described it as
discriminating. That conclusion was an **artefact** of the contract wrongly also
counting adjacent-lane vehicles: the "violations" it found were ordinary overtaking
manoeuvres. With the lane scope corrected, the honest status is that the contract
currently does not discriminate at all. The earlier claim is withdrawn.

---

## Effect on the frozen artefacts

| Artefact | Effect |
|---|---|
| Five M0 hashes | **INVALID** — geometry vector changed (4 → 6 columns), scenario changed (same-lane leader added), seed derivation changed |
| Scenario hash | **INVALID** — must be regenerated |
| Audit panels | **INVALID** — regenerated on the new scenario |
| Safety contract thresholds | concept unchanged; activation rate must be re-established |
| Variance measurement | **INVALID, and was optimistic** due to the seed collapse |
| Source checkpoint / source trees | unaffected |

Nothing was retrained on the broken scenario, so no compute was wasted beyond the
pilot — which is precisely what the preformal stage is for.

---

## What must hold before the next retrain

1. Defect 6 closed: the same-lane leader must persist. Candidate approach — place a
   small platoon of same-lane leaders at staggered, speed-matched offsets so a
   follower is always inside the 60 m window, and let the S style tighten the
   time-headway target rather than just the initial placement gap.
2. `93-structural-audit.py` re-run to PASS on audits 2 and 5 with the new scenario.
3. Only then retrain the five M0 bundles on competent-policy data (defect 3), and
   re-measure variance (the previous estimate was optimistic).
