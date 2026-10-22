# E5 final status summary

**Prepared in response to the checklist's §三C**, which noted that `.research/STATE.json` files
still carry `DEVELOPMENT` markers while formal completion and acceptance records show
completion — and asked for a final status summary that **preserves the history without using old
STATE labels to overturn existing formal artefacts**.

This document does exactly that: it states the final status, names the evidence, and keeps the
development-phase labels as part of the record rather than editing them away.

---

## 1. Final status

| Field | Value |
|---|---|
| Project state | **`ARCHIVED_FOR_PAPER_WRITING`** |
| E5 v1 | **Complete, frozen, unchanged** |
| E5 v2 | **`DEVELOPMENT_ONLY`**, **`NO_GO_FORMAL`** |
| E5 v2 formal matrix | **Not authorized, not run** |
| `writing_authorized` | **`false`** |
| E1–E4 | **Never modified by any E5 work** |
| Prior project state retained | `WAITING_FOR_USER_OPTIMIZATION` and the E3 charter_v1 extension history remain on record |

## 2. E5 v1 — completed and accepted

| Property | Value |
|---|---|
| Design | 23 bundles × 3 methods (F/E/P) = **69 cells** |
| Schedule | N → S → N_return, 12 episodes per block |
| Deployment episodes | **2484** |
| Adaptation gradient steps | **94,392** |
| Statistical unit | the **bundle** (§13); episodes, candidates, checkpoints and latent patches are forbidden as replicates |
| Protocol identity | **`formal-1`**, recorded in all 69 cells |
| Shared base checkpoint | `96cc03d6a8979db476bf9311be23524a4938cc9eb124ceda6991151f2071c693` |

**Primary endpoint, `R_N_pred` (P − E):** mean **+0.0039173884003463645**, bootstrap 95%
**[−0.00043289394183691754, +0.008394304637761744]**, per-bundle **+15 / −8**,
`sign_flips = true` → **direction undetermined**.

**Narrow formal gain:** Condition 1 online paired probe, E delta vs frozen reference
**−0.008056**, interval **[−0.009478, −0.006651]**, negative in **23/23** bundles; F delta
**+0.000000**. Supports a **latent-prediction-layer** gain on the **v1 implementation** only.

## 3. E5 v2 — terminated by rule, not by failure to complete

| Gate | Question | Result |
|---|---|---|
| **A** | Matched N/S initial conditions: is the neighbour response change observable? | **PASS** — identical initial states (diff `0.00e+00`), S mechanism engaged **243** times vs N **0**, max neighbour divergence **103.12 m** |
| **B** | Can the speed task term change an **executable** first action? | **FAIL** — `a_low` won **160/160**, winner flips **0/160**, speed sensitivity **0.01043 m/s** against an action-penalty scale of ≈**1.8** |
| **C** | Speed-prediction learnability vs a persistence baseline | **not reached** — Gate B had already failed |

The user-specified stop condition joined "N/S not distinguishable" **or** "no credible
executable action interface" with an **or**. The second holds, so the work stopped as instructed
and **no further optimisation proposal was made**.

**This is a rule-terminated branch, not an incomplete one.** It must not be reported as a v2
formal completion, nor automatically restarted as a consequence of review.

## 4. On the `DEVELOPMENT` markers

The checklist observed that E3/E4 `.research/STATE.json` still carries `DEVELOPMENT` while
formal completion and acceptance show completion. The same class of label mismatch affects E5:

| Record | Label | What it actually documents |
|---|---|---|
| `FREEZE-MANIFEST.json` (×2) | **preformal-2** | The pre-formal planning stage |
| `integrity-manifest.txt` | **DEVELOPMENT** | The development-phase integrity snapshot |
| All **69** cell JSONs | **`protocol: "formal-1"`** | The executed formal run |
| Source archive `e5_v1_source` | created **after** the analysis | A **post-hoc** frozen snapshot, not a pre-freeze one |

**Resolution.** These are **different artefacts from different phases**, not contradictions. The
development-phase labels are **accurate for what they describe** and were therefore **left
unaltered**. The formal-1 identity is established from the **executed artefacts themselves**
(69/69 cells), which is a stronger and independently checkable basis than a planning-stage
manifest would have been.

**No old STATE label was used to overturn an existing formal artefact, and no old artefact was
relabelled to manufacture consistency.**

## 5. What the evidence does and does not support

| Statement | Supported? |
|---|---|
| E1/E2 completed and accepted | **Yes** (per the checklist's own verification) |
| E3, E4 branches have formal completion and PASS records | **Yes** (remote records) |
| E5 v1's 23-bundle formal results are complete and recomputable | **Yes** |
| E5 v2 ended at Gate B under the stopping rule | **Yes** |
| **"E1–E5 every original aim was formally validated"** | **NO** |
| **E5 driving decision utility** | **NO** — Gate B failed |
| **E5 safety utility** | **NO** — the safety term was provably inert (clearance never below 13.17 m over 4341 observations; penalty activates below 3 m) |

**Usable phrasing:** *"the executed branches are complete or terminated by rule."*
**Unusable phrasing:** *"E1–E5 were all formally validated."*

## 6. Constraints in force

- No new experiment, no new training, no formal matrix, no seed additions.
- No change to the frozen protocol, thresholds, cost weights, or statistical conventions.
- No original artefact edited; the two handoff corrections are prose-only.
- `GAP_MIN = 8.0` and `TTC_MIN = 1.5` are **independent contract thresholds**, distinct from the
  planner's `gap_knee = 3.0`.
- `writing_authorized = false`. This is a technical status record, **not** a writing licence.
