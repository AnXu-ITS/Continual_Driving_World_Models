# NO_GO_FORMAL Record

**Decision.** `E5_v2 = NO_GO_FORMAL`. The new 23-bundle E5 v2 formal matrix was **not**
authorized and **was not run**. This file records the decision, the rule that produced it, and
the evidence that triggered it, so the decision can be audited rather than taken on trust.

---

## 1. The decision, and where it came from

Three gates were defined in advance by the user as the condition for proceeding to a formal
protocol. The stop condition was written with **"or"**:

> If, under a shared initial distribution, the N/S response change is **not distinguishable**,
> **or** the speed prediction and the planning task term **cannot form a credible executable
> action interface**, stop immediately and do not add further optimisation proposals.

| Gate | Question | Result |
|---|---|---|
| **A** | Under matched N/S initial conditions, does the intended neighbour response mechanism produce a real, observable change? | **PASS** |
| **B** | Is the action temporal alignment correct, and can the speed prediction and speed task term change the candidate ranking **and at least one predeclared executable first action** — not merely a candidate ID? | **FAIL** |
| **C** | Does speed prediction show basic learnability on an independent development panel, against a simple speed-persistence baseline? | **not reached** |

Because the two conditions are joined by **"or"** and Gate B failed, the stop condition was
met. **Gate C was therefore not run**, and no further optimisation proposal was made — as the
instruction required.

---

## 2. Gate A — PASS

Evidence: `03_E5_v2_Development/Gate_A_PASS/gate_a_mechanism.json`

Method: the ego followed an **exogenous, identical action sequence** (±0.4 alternating in
blocks) for both mechanisms, so any divergence is attributable to the neighbour response and
not to the ego.

| Candidate distribution | Identical initial states | S mechanism engaged | Max position divergence | Max speed divergence |
|---|---|---|---|---|
| **shared_nearfield** | **True** (max diff **0.00e+00**) | **243** | **103.12 m** | **8.86 m/s** |
| archived (historical) | **False** (max diff 3.11e+02) | 225 | 334.38 m | 8.05 m/s |

Two findings:

1. The historical rule **did not** share initial states between N and S — the coupling was real,
   not hypothetical. This is the defect the v2 decoupling fixed.
2. Under the shared distribution, the S mechanism engages **243 times** while N engages **0**
   (N has no late-yield branch at all, by design), and the resulting neighbour trajectories
   diverge substantially.

The shared distribution was chosen on **task feasibility and mechanism coverage**, not on any
F/E/P outcome.

---

## 3. Gate B — FAIL

Evidence: `03_E5_v2_Development/Gate_B_FAIL/gate_b_planner.json`

Method: two candidate actions were **fixed by name before measurement** — `a_low = −1.0`,
`a_high = +1.0`, both inside the executable range and held constant over the horizon.

| Measurement | Result |
|---|---|
| Alignment holds: the candidate's action reaches its own prediction | **160 / 160 states** |
| Predicted speed response to the ±1.0 m/s² action difference | mean **+0.01043 m/s** (sd 0.02311, range −0.04936…+0.05579) |
| States won by `a_low` / `a_high` | **160 / 0** |
| Winner flips caused by a single predictor update | **0 / 160** |
| Realized commands equal to the predeclared actions | `a_low` ×160, `a_high` ×**0** |
| Mean cost margin **before** the update | **0.9061627** |
| Mean cost margin **after** the update | **0.9369780** |

### 3.1 The mechanism, quantified

The update **does** move the planner's task term — the margin changes from 0.906 to 0.937. So
the pathway is not broken. It simply cannot decide:

| Quantity | Scale |
|---|---|
| Speed-channel sensitivity to a 2.0 m/s² command difference | **0.010 m/s** |
| Action penalty scale (`w_accel·a² + w_jerk·(a−a_prev)²`) | **≈1.8** |
| Task-term difference between the two candidates | **≈0.03** |

The sensitivity is **about two orders of magnitude below** the penalty scale, so the selection
is decided by the action penalties and the task term only breaks ties.

### 3.2 A defect in the gate test itself, caught and fixed

The first version of the gate called `tr.reset()` immediately after `finetune`, restoring the
weights before the "after" measurement. It therefore compared the **unadapted model with
itself**. The symptom was a **literally identical** cost margin before and after (0.905438 in
both). The test was corrected to let the adaptation persist within the episode, exactly as the
P lifecycle does, with the checkpoint restored at each episode start so episodes stay
independent. Reported above are the **corrected** numbers.

### 3.3 A genuine planner defect found on the way

The v1 candidate set was `rs.uniform(accel_low, accel_high, size=(K, horizon))` for **all 32**
candidates, with only indices 0–2 overwritten. Every other candidate was a random 8-step
sequence, so the set had almost no resolution near the operating point, and the selected
command was pinned to a single candidate (command standard deviation **0.0000** across a whole
episode). A deterministic 31-level constant-command grid over the **same** action range fixed
the resolution; the range, weights, horizon, knee and thresholds were all left untouched. This
is recorded as an **implementation fix**, not effect tuning, and it did not change the Gate B
outcome.

---

## 4. What this decision does and does not mean

**It means:**

- the v2 decision interface cannot be moved by the adaptation update at the design strength;
- therefore **RQ5.3 cannot be established** on this interface, and no decision-utility claim
  may be made from E5 v2;
- the 23-bundle v2 matrix would have been spent measuring a chain with a broken final link.

**It does NOT mean:**

- that persistent adaptation is ineffective — Gate B is a statement about the **interface**,
  not about adaptation's value;
- that the alignment fix failed — it passed 22/22 checks and separated v1 from v2 decisively
  (`|Δgap| = 0.00000000` vs `2.59501648` on a real SUMO trajectory);
- that E5 v1's formal results are affected — they are a separate, frozen, 23-bundle matrix, and
  nothing in this development round modified them.

---

## 5. Final status

| Item | Status |
|---|---|
| E5 v1 formal matrix | **Complete, frozen, unchanged** |
| E5 v1 primary endpoint | **Direction undetermined** |
| E5 v2 | **DEVELOPMENT_ONLY**, `NO_GO_FORMAL` |
| E5 v2 formal matrix | **Not authorized, not run** |
| E5 | `ARCHIVED_FOR_PAPER_WRITING` |
| `writing_authorized` | **false** |
| E1–E4 | **Never modified** |

No new experiment, no new training, and no new formal run was performed after this decision. The
package containing this file is a copy-and-document operation only.
