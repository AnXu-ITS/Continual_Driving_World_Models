# E5 Stopping Rule (preformal-2)

Status: **runnable; depends only on the scale choice in `analysis-spec.md` §7.**
Required item of design section 15 ("stopping rule").

---

## 1. Principle

The sample size is **fixed before formal execution begins** and never adjusted in
response to observed effects. Design section 12.2 states this directly:

> the actual scale must be frozen after development cost and a variance measurement,
> not run until significant

The variance measurement has now been done on the corrected harness. What remains is the
user's choice of scale — a design decision, not a data-dependent one.

## 2. What may stop a run early

Permitted, and only these:

| Trigger | Action |
|---|---|
| Process crash, OOM, or simulator failure | abort the affected job, record, restart from the last completed block |
| Corrupted or incomplete artefact (a checkpoint or panel failing its hash check) | abort; the run is invalid, **not partially valid** |
| Any scientific-execution dependency changing mid-run (repo commit, environment version, scenario hash, audit panel) | **fail closed**: stop, record, do not mix |
| A pre-registered integrity assertion failing (`reset()` residue ≠ 0, or adaptation touching tensors outside the E5 set) | abort |

## 3. What may NOT stop a run early

* an effect looking small, large, wrong-signed, or uninteresting;
* an interval being wide;
* any temptation to add episodes until a threshold is crossed.

There is **no** interim significance check and **no** adaptive sample size. If the frozen
n proves insufficient, that is reported as an inconclusive result — an acceptable and
informative outcome, not a failure to be engineered around.

## 4. Fail-closed rule

Design section 15 requires that any change to a scientific-execution dependency after the
formal freeze invalidates the run rather than silently altering it:

> if any scientific execution dependency changes after formal: fail closed; seeds from
> different source revisions are never mixed

Operationally:

* every run records the `FREEZE-MANIFEST.json` hash it was launched under;
* a run whose manifest hash does not match the formal freeze is a **development** run and
  may not be pooled with formal results;
* bundles are never split across source revisions.

## 5. Version identity

| Stage | Identity | Status |
|---|---|---|
| Development | `dev-*` | environment build, renderer, harness construction — complete |
| Preformal | **`preformal-2`** | corrected harness measured; scale choice pending |
| Formal | `formal-1` | **not created** |

## 6. Measured basis for the scale decision

From `100-variance-v2.py`, 5 bundles × 3 methods × 12 episodes/block, planner in the loop.

**Construction checks — these must hold, and they do:**

```
F: max |R_N(pred)| over bundles = 0.000e+00   OK
E: max |R_N(pred)| over bundles = 0.000e+00   OK
```

E reproducing F **exactly** after a full N→S→N_return sequence is strong evidence that
the episodic reset is implemented correctly; an imperfect reset would leave a residue
here. (See `analysis-spec.md` §8 for why this zero is expected rather than a null result.)

**Effect 3 (P − E, post-S N retention audit, `R_N_pred`):**

```
values = [-0.002498, -0.004381, -0.001153, +0.001562, -0.004978]
mean = -0.002290   sd = 0.002635   |mean|/sd = 0.869
95% CI half-width at n=5: +/-0.003271     SPANS ZERO; SIGN FLIPS
```

**Effect 2 (P − E on S transfer):**

```
values = [-0.002187, -0.006656, -0.001171, +0.001644, -0.005460]
mean = -0.002766   sd = 0.003344   |mean|/sd = 0.827     SIGN FLIPS
```

**Bundles required for a target 95% half-width:**

| target | effect 3 | effect 2 |
|---|---|---|
| within 100% of \|mean\| | 8 | 9 |
| within 50% of \|mean\| | **21** | 23 |
| within 25% of \|mean\| | 82 | 90 |

**Safety contract:** failure rate 0.000 in all 45 method × block × bundle cells. Retained
as a guard rail, **not** usable as a primary metric (see `analysis-spec.md` §9).

## 7. Conditions before `formal-1` may be declared

1. **Scale choice** (`analysis-spec.md` §7): (a) n ≈ 21–23 bundles; (b) keep n = 5 with an
   explicitly descriptive claim; or (c) reduce variance and re-measure.
2. **Safety-contract decision**: retain as an inert guard rail, or adjust thresholds /
   platoon density / planner gap penalty so it carries inferential weight. Either is
   acceptable; it must be written down **before** the formal run.
3. **Freeze manifest regenerated** at `formal-1` with the final scenario, M0 hashes, audit
   panels and this rule.
4. **One re-check** of the JEPA-TTT paper for a newer version. The current arXiv listing
   has only v1 (2026-09-30), and this is a workshop paper whose limitations paragraph
   publicly signposts E5's gap; a v2 could narrow it.

Until all four are closed, no formal run may be launched, and any run performed is a
development run that must not be pooled with formal results.
