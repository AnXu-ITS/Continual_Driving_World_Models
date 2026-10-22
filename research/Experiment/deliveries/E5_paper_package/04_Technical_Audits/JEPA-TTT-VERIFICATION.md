# JEPA-TTT — full-text verification for E5 design section 2.4

**Date:** 2026-10-08
**Purpose:** discharge the mandatory pre-freeze obligation in the E5 design document
section 2.4 — verify at full-text level whether JEPA-TTT has already done *cyclic
old-domain return / retention*.
**Source of record (authoritative):** `H:\E5\downloads\papers\JEPA-TTT_2610.00722.pdf`
(32 pages; `arXiv:2610.00722v1 [cs.LG] 30 Sep 2026`).
**Method:** complete full-text read of all 32 pages including every appendix (A1–A7),
plus systematic keyword sweeps (search log in §9). No E5 experiment was run.
**Corroborating (non-authoritative) sources:** arXiv abstract page and the project page
`https://jepa-ttt.github.io/`, both of which agree with the PDF. arXiv lists **only v1**
(submitted 30 Sep 2026), so the local PDF is the current and only version.

---

## 0. Bottom line (read this first)

**Option (b).** JEPA-TTT covers *persistent test-time training under a single fixed
dynamics shift*, but it does **not** do cyclic return or old-domain retention. It says so
itself, in one of the most explicit disclaimers of this kind that a paper can make:

> "**Continual adaptation and catastrophic forgetting.** We do not study sequences of
> dynamics changes or a return to the training dynamics after adaptation. Persistent
> predictor updates may degrade predictions for previously learned dynamics, including the
> training dynamics. Our experiments therefore do not measure retention, forward/backward
> transfer, or catastrophic forgetting in continual learning settings."
> — Section 6 (Limitations), p. 13

**E5's retention-audit contribution stands.** Two consequences the parent agent must act on:

1. **E5 must NOT claim "persistent / continual adaptation across episodes" as novel.**
   JEPA-TTT already does exactly that (predictor + optimizer state + replay buffer all
   carried across episode boundaries, §3.3 p. 5), and it already has a matched
   persistence-vs-reset ablation proving persistence is what makes it work (Table A5,
   §A6.1 p. 29: mean best 0.7292 vs 0.2890). E5's "continualizing" step is, as a *step*,
   prior art. E5's novelty lives **only** in the return + retention audit.
2. **The gap is real but now publicly signposted.** The authors name E5's exact experiment
   as something they did not do. That is the strongest possible citation for E5's
   motivation, and also a standing risk that the same authors run it next.

Domain separation is clean as well: JEPA-TTT contains **no autonomous-driving domain at all**
(§4 below).

---

## 1. What JEPA-TTT does at test time

**Answer.** It performs **persistent (continual) self-supervised test-time training of the
latent dynamics predictor** of a pretrained action-conditioned JEPA world model. The unit of
adaptation is the **episode inside a single fixed shift**, and — critically — the model
state **does carry across episode boundaries**, explicitly and by construction. The stream
is *not* a task sequence: one deployment = 500 episodes of one task under one fixed shift.

**Evidence — the persistence equation (§3.3, "JEPA-TTT: Persistent Self-Supervised
Test-Time Training", p. 5):**

> "JEPA-TTT retains learned dynamics across test-time episodes. The predictor parameters,
> optimizer state, and online training buffer all persist across episode boundaries. Let
> θ_{e,t}, ν_{e,t}, and Q_{e,t} denote these states at interaction index t of episode e,
> where t = 0 is the state before the first interaction. If episode e ends with predictor
> state θ_{e,T_e}, optimizer state ν_{e,T_e}, and buffer Q_{e,T_e}, episode e + 1 begins
> from exactly these states: (θ_{e+1,0}, ν_{e+1,0}, Q_{e+1,0}) = (θ_{e,T_e}, ν_{e,T_e}, Q_{e,T_e})."

Note *three* things persist, not one: parameters **and** optimizer state **and** the replay
buffer. This is a stronger form of persistence than "warm-start the weights each episode".

**Evidence — update budget (§3.3, p. 6):**

> "We perform at most one AdamW update at each replanning step when a complete minibatch
> is available."

So it is one small step per replanning step, but the step is drawn from a buffer that spans
all previous episodes — that is the whole trick.

**Evidence — figure caption (Figure 2, p. 3):** "The adapted predictor is retained across
episodes." Algorithm 1 (p. 7) initialises once, outside the episode loop:
"1 Initialize once: θ ← θ_0, replay buffer Q ← ∅  2 for each replanning step in test episodes:".

**Evidence — the test-time protocol (§4.1, p. 8):**

> "Test-time protocol. Each JEPA-TTT deployment consists of 500 episodes under one fixed set
> of test-time dynamics. At episodes 0, 50, ..., 500, we evaluate the current model on the
> same fixed set of 100 held-out episodes."

**Summary of the unit:** episodes → 500 per deployment; tasks → one task per deployment;
stream → a stream *of episodes within one fixed shift*, never a stream of changing shifts.
This distinction is the crux of question 3.

---

## 2. Does it handle dynamics shift, and by what mechanism

**Answer.** Yes — dynamics shift is the paper's entire problem setting. The mechanism is
**dense experience replay over a growing cross-episode buffer**, plus **freezing the encoder
and reward head** so that only the dynamics model moves. There is **no** regularisation
toward the pretrained parameters, **no** parameter isolation / task-specific sub-networks,
and **no** rehearsal of source-domain (original-dynamics) data. "Replay" here means replay of
*post-shift online data only* — it is not a forgetting-mitigation device in the continual-
learning sense, and the paper never claims it is.

**Evidence — the mechanism, stated three times:**

> "JEPA-TTT uses dense replay, which forms prediction windows at every temporal offset,
> retains them in a growing buffer, and samples minibatches from that buffer for predictor
> updates." — Abstract, p. 1

> "Experience replay reuses online interaction data [Lin, 1992]. Reactor extends prioritized
> experience replay to overlapping sequences [Gruslys et al., 2017]. JEPA-TTT uses dense
> replay to train from accumulated online experience. It forms prediction windows at every
> valid temporal offset, retains them in a growing buffer, and uniformly samples minibatches
> for predictor updates." — §3.4 "Dense Replay", p. 6

> "5 Add all new dense windows to Q  6 if a scheduled full minibatch is available:
> 7 Sample B uniformly from Q  8 Update θ using L_TTT(θ, B)" — Algorithm 1, p. 7

**Evidence — what is frozen and why (§3.2, p. 5):**

> "Both the visual encoder E_φ and the fitted reward head R_{ω⋆} remain frozen throughout test
> time. Freezing the encoder gives the test-time training objective a stable representation
> space, while freezing the reward head keeps the planning objective fixed as the dynamics
> predictor changes. Keeping the reward head fixed separates adaptation of environment
> dynamics from adaptation of the task objective."

**The self-supervised objective is a plain latent MSE with stop-gradient (Eq. 4, §3.3, p. 6):**

> "L_TTT(θ, B) = ... ‖ẑ_{w,j+1}(θ) − sg(z_{w,j+1})‖²₂ ... Here, sg denotes the stop-gradient
> operator. Because E_φ is frozen, the target representation remains fixed and test-time
> training updates only θ."

**What is *absent*, and I looked for it explicitly:** no EWC / L2-to-pretrained / KL
regulariser; no parameter isolation, masking, or per-task heads; no source-domain replay
buffer; no gradient projection. A sweep for `regularis|regulariz|EWC|elastic|prior|isolation|
mask|LoRA` returned only unrelated hits (the "LeJEPA/SIGReg" *pretraining* objective, and
LoRA in the AdaJEPA *baseline*, not in JEPA-TTT). The only stabiliser in the test-time loss
is the stop-gradient, whose stated job is target stability, not retention of old dynamics.

**Ablation that isolates the mechanism** — the paper's own controlled comparisons (§4.4,
p. 12; Table 1, p. 12) separate three factors in sequence: additional optimisation (sparse vs
compute-matched sparse), temporal coverage (compute-matched sparse vs dense stream), and
replay (dense stream vs dense replay). Dense replay has the highest aggregate mean best score
(0.678) and AUC (0.571). Replay's marginal contribution over the dense stream is small
(0.678 vs 0.671 best; 0.571 vs 0.548 AUC) — the paper reports this honestly.

---

## 3. THE CRITICAL QUESTION — does it do cyclic return?

### Answer: **No. Definitively no, and the authors say so explicitly.**

There is **no** experiment with a return-to-original phase, **no** forgetting/retention/
backward-transfer measurement, and **no** "revisit / recurring / round-trip / A→B→A"
protocol anywhere in the 32 pages. This is not an inference from silence: the paper states
the omission as a named limitation.

**The decisive quote — Section 6 (Limitations), p. 13, subsection "Continual adaptation and
catastrophic forgetting":**

> "We do not study sequences of dynamics changes or a return to the training dynamics after
> adaptation. Persistent predictor updates may degrade predictions for previously learned
> dynamics, including the training dynamics. Our experiments therefore do not measure
> retention, forward/backward transfer, or catastrophic forgetting in continual learning
> settings."

Three further statements close the same door from the problem-setting and protocol sides:

> "We study finite-horizon control after **a single change** in transition dynamics that
> remains fixed throughout test time." — §3.1 "Problem Setting", p. 4 (emphasis added)

> "**Scope of dynamics shifts.** We study a single dynamics change that remains fixed
> throughout test time. The visual observation mapping, task score, action interface, and
> episode horizon do not change." — §6 (Limitations), p. 13

> "Each JEPA-TTT deployment consists of 500 episodes under **one fixed set** of test-time
> dynamics." — §4.1, p. 8 (emphasis added)

**Why retention is not merely unmeasured but structurally unmeasurable in their setup:** all
evaluation, including the held-out suite, is under the *shifted* dynamics.

> "we report five-block autoregressive latent MSE on fixed trajectories collected under the
> test-time dynamics." — §4.1 "Metrics", p. 9

> "Within each row of Table A4, trajectories are collected once under the test-time dynamics
> and then reused unchanged for the frozen JEPA world model and the adapted model." — §A5.1, p. 25

So the adapted model is *never* queried on original-dynamics data.

### 3a. The nearest neighbours, examined so they cannot be mistaken for a return

I checked every candidate that a keyword search turns up. None is a cyclic return.

1. **§A6.2 "Continued Training under the Training Dynamics" (p. 29; Table A6 p. 30) — a
   no-shift control, not a return.**
   > "We run dense replay for 500 episodes under the unchanged training dynamics as a
   > no-shift control. Across the four tasks, the best score averages 0.679 for the frozen
   > JEPA world model and 0.691 after continued training. Mean AUC is 0.679 for the frozen
   > JEPA world model and 0.676 after continued training. These changes are small and
   > inconsistent across tasks, so continued training under the training dynamics provides
   > no consistent benefit."

   The model never leaves the original dynamics, so there is no *return*. It is S→S, not
   N→S→N_return. It is worth flagging one incidental number: on Reacher, continued training
   under the training dynamics *reduces* held-out best score from 0.9995 to 0.9520 (Table A6)
   — i.e. persistent adaptation can cost original-domain performance even when it *is* the
   original domain. That is suggestive colour, **not** a retention audit, and E5 must not
   present it as one.

2. **§A5.1 "Matched MSE under the training dynamics is 0.10458 for PushT, 0.11622 for
   Two-Room, 1.27430 for Reacher, and 0.02131 for OGBench-Cube." (p. 26).** This is the one
   place where original-dynamics numbers sit next to post-adaptation numbers. It is **not** a
   retention measurement: these are single reference values with no ± spread and no
   before/after pair, whereas the adapted table entries (Table A4) are means ± sd over the
   three adapted models *under the test-time dynamics*. There is **no** adapted-model MSE
   under the training dynamics, hence no retention delta. I flag it only because it is the
   closest the paper comes, and a careless reader could misread it. The paper does not
   explicitly label these values as frozen-model values — see the ambiguity note in §8.

3. **"Delayed cyclic actuation" (OGB-Cube) is NOT a cyclic protocol.** It is the name of one
   dynamics shift: a one-step command delay plus a fixed cross-axis routing
   (§A2.4, Eq. A11, p. 21). The word "cyclic" refers to the action-axis permutation. A
   keyword sweep for `cycl` hits nothing but this shift name. Do not let this trip a
   literature-search filter.

4. **§A6.1 "Matched Persistence Control" (p. 29; Table A5) — persistence vs episodic reset,
   all within the shifted domain.** This is JEPA-TTT's strongest "persistence matters"
   result and it is entirely in-shift:
   > "The persistent variant carries the adapted predictor and optimizer state across
   > episodes. The reset variant restores the pretrained predictor and reinitializes the
   > optimizer at every episode boundary."

   Mean best 0.7292 (persistent) vs 0.2890 (reset); mean AUC 0.6367 vs 0.2726. It proves
   persistence *helps adaptation*; it says nothing about what persistence *costs the original
   domain*. That tension is precisely E5's audit.

5. **Corroboration from the project page** (non-authoritative, but agrees): "**Scope.** The
   study evaluates a single persistent dynamics shift. Simultaneous visual or reward changes,
   sequences of dynamics changes, and forgetting of previously learned dynamics remain
   outside the evaluation." and "Each deployment has one dynamics change that remains fixed
   for 500 test-time episodes."

### 3b. What I searched for

Full log in §9. In brief: I swept the entire extracted text (32 pages, 67,454 characters)
for `retention`, `forget`, `catastroph`, `backward transfer`, `forward transfer`,
`revisit`, `recur`, `round-trip`, `cycl`, `return to`, `A→B→A`, `rehearsal`, `replay`,
`old domain`, `source domain`, `A/B/A`, `switch`, `sequence of`. The only hits of
consequence are the Limitations disclaimer itself and the "delayed cyclic actuation" shift
name. I also read all 32 pages linearly, so the finding does not rest on grep alone.

---

## 4. Evaluation domains — is driving among them?

**Answer: No autonomous driving. Yes, robot-origin continuous control (simulated), including
a robot-arm manipulation task.** The four environments are:

| Environment | What it is | Source |
|---|---|---|
| PushT | 2D planar pushing of a T-shaped block to a target | §4.1 p. 8; Florence et al. 2022 / Chi et al. 2025 |
| Two-Room | 2D navigation between two rooms through a doorway | §4.1 p. 8; Sobal et al. 2025b; §A2.2 p. 20 |
| Reacher | 2-link arm reaching a joint configuration, DeepMind Control Suite | §4.1 p. 8; Tassa et al. 2018; §A2.3 p. 21 |
| OGBench-Cube | UR5e robot arm, 3-D Cartesian reach to a hover point above a cube | §4.1 p. 8; Park et al. 2025; §A2.4 p. 21 |

> "We evaluate four diverse continuous-control environments: PushT [Florence et al., 2022;
> Chi et al., 2025], Two-Room [Sobal et al., 2025b], Reacher from the DeepMind Control Suite
> [Tassa et al., 2018], and OGBench-Cube [Park et al., 2025]. All four were also used in
> LeWorldModel [Maes et al., 2026]." — §4.1, p. 8

The robot-origin claim is concrete for OGBench-Cube:

> "We retain the OGBench-Cube simulator, UR5e robot, camera, table, and physical red cube, and
> use a three-dimensional reach task." — §A2.4, p. 21

**No driving:** a case-insensitive sweep for `driv|autonomous|vehicle|nuscenes|carla|steering|
self-driving` over the full text returned exactly two hits, both in titles of *cited*
references — LeCun 2022 ("A path towards autonomous machine intelligence") and Feng et al.
2026 ("Wam-ttt: Steering world-action models..."). There is no driving simulator, dataset,
or metric anywhere in the paper. So: **robot manipulation/control yes; autonomous driving
no.** E5's robot→AD transfer axis is untouched by this paper.

Observation type: 224×224 RGB, ViT-Tiny encoder with 14×14 patches, 192-dim latents,
frame skip K = 5, context C = 3 keyframes (§A1.1 p. 18).

---

## 5. What the predictor adaptation actually changes — vs AdaJEPA

**Answer: the *whole* predictor plus the action encoder and prediction projection. The encoder
is frozen. This is much broader than AdaJEPA's last-block update.**

> "The trainable predictor parameters θ include the action encoder, autoregressive predictor,
> and prediction projection." — §3.2, p. 4

> "Both the visual encoder E_φ and the fitted reward head R_{ω⋆} remain frozen throughout test
> time." — §3.2, p. 5

The predictor itself is not a small head — it is a six-layer transformer:

> "The autoregressive predictor has six transformer layers, 16 attention heads of dimension
> 64, hidden dimension 192, MLP dimension 2048, and dropout 0.1." — §A1.1, p. 18

Table A1 ("Shared test-time planning and training settings", p. 19) states it unambiguously:

| Table A1 row | Value |
|---|---|
| Trainable components | action encoder, predictor, prediction projection |
| Frozen components | image encoder, latent projector, reward head, decoder |
| Test-time optimizer | AdamW, LR 5×10⁻⁵, WD 10⁻³ |
| Test-time batch size | 64 |
| Update rate | at most 1 update per replan |
| Test-time interaction horizon | 500 episodes under the test-time dynamics |
| Trainable-module mode | evaluation mode; normalization statistics remain fixed |

So: **all six predictor transformer layers, not the last layer.** Note also that BatchNorm /
normalisation statistics are held fixed (Table A1), which matters for E5 if it mirrors this
setting.

### AdaJEPA comparison (E5's stated claim: one gradient step, predictor last transformer layer + final norm, encoder frozen)

JEPA-TTT's own baseline description (§A3 "Baseline Details → AdaJEPA", pp. 21–22):

> "Each episode restores the pretrained parameters and clears the history of the five most
> recent executed action segments. Every replanning step initializes a new Adam optimizer and
> performs one update. All adaptation is discarded at the end of the episode. The predictor
> learning rate is 5×10⁻⁴ and the encoder-head rate, when adapted, is 10⁻⁵, without weight
> decay or gradient clipping. We evaluate adaptation on the last layer of the predictor,
> either with a frozen encoder head (pred-last+enc-frozen) or with the default trainable
> projection head (pred-last+enc-last)."

Checked against the local AdaJEPA PDF (`AdaJEPA_2606.32026.pdf`): its default is "updating
only the final layers of the visual encoder and predictor, while keeping all other parameters
frozen. Each update consists of a single gradient step using the same learning rates as
training... We maintain a replay buffer containing the 5 most recent samples" (§3.2, p. 5 of
that paper), and "each episode starts from the same pretrained model and maintains its own
copy and buffer throughout the episode" (same page). AdaJEPA's appendix confirms the
architecture wording behind E5's claim: "The predictor is a ViT-style module, consisting of a
stack of transformer blocks followed by a final LayerNorm" (p. 15), and "simple selected-layer
updates, such as adapting the first or last predictor block together with the last encoder
stage, are already strong across settings" (p. 9).

**Precision note for E5's design doc:** E5's parenthetical is accurate as *the predictor last
block + final LayerNorm*, but AdaJEPA's **default** also adapts the **last encoder stage**;
"encoder frozen" describes its `pred-last+enc-frozen` variant, which JEPA-TTT evaluates as an
ablation (Table A3, p. 25 — difference between variants is only 0.0017 mean). If E5 wants to
write "encoder frozen" it should name the variant, not "AdaJEPA" simpliciter.

**The three-way contrast, precisely:**

| | AdaJEPA (default) | JEPA-TTT |
|---|---|---|
| Gradient step budget | 1 per replanning step | ≤1 per replanning step (identical) |
| Adapted parameters | final layers of encoder + predictor (last block + final LayerNorm) | **entire** predictor (6 transformer layers) + action encoder + prediction projection |
| Encoder | last stage trainable by default | frozen |
| Buffer | ~5 most recent transitions, **within-episode** | growing dense-window buffer, **across all episodes** |
| Optimizer state | fresh Adam every replanning step; discarded each episode | persists across episodes |
| Episode boundary | full reset to pretrained | **no reset** (θ, ν, Q all carried) |

The step budget is the *same*. The difference is scope of parameters, persistence, and buffer
horizon — which is exactly why persistence can plausibly cost something in JEPA-TTT's setting
and cannot in AdaJEPA's.

---

## 6. Does it report per-episode / per-task retention separately from aggregate performance?

**Answer: No. There is no retention metric of any kind, per-episode or otherwise.** Retention,
backward transfer, and forgetting are explicitly disclaimed as unmeasured (§6, p. 13, quoted
in full in §3 above).

What *is* reported:

- **Metrics (§4.1, p. 9):** "We report the best held-out planning score (best score), defined
  as the maximum three-run mean across evaluations at episodes 50, 100, ..., 500. We also
  report the normalized area under the held-out planning-score curve, averaged over three runs
  (mean AUC)." Plus five-block autoregressive latent MSE (§4.3, p. 11). None of these is a
  retention quantity; all are performance-under-the-shift quantities.
- **Aggregate + per-shift breakdown:** aggregate means are reported ("Mean Best 0.678",
  "AUC 0.571", Table A2 p. 23) *alongside* per-shift values for all eight shifts (Tables 1,
  A2, A4, A5, A8). So the paper does separate per-*shift/per-task* results from aggregate —
  but every one of those numbers is *shifted-domain* performance, which is not retention.
- **Held-out hygiene (§A1.2, p. 20):** "Held-out evaluation uses a separate fixed seed suite
  that is disjoint from all deployment runs, and evaluation trajectories never enter the
  online buffer." Good practice, but again all held-out suites are under the same fixed shift.
- **Evolution over episodes** is reported as learning curves (Figures 6, A1, A4) — this is
  *acquisition* within one shift, not retention across shifts.

So a reader of JEPA-TTT cannot tell, from the paper, whether 500 episodes of persistent
adaptation on shift S leaves the model able to plan on the original dynamics N. The paper
declines to ask. **E5's design requirement — per-episode and per-task retention reported
separately from aggregate performance — is not satisfied, or even attempted, by JEPA-TTT.**

---

## 7. Bottom line for E5's novelty

**Option (b) is the true one.**

> **JEPA-TTT covers persistent test-time training under a single fixed shift but does NOT do
> cyclic return or old-domain retention, so E5's retention-audit contribution stands.**

**Specific evidence:**

1. **It does persistence, and claims it.** §3.3 p. 5: "(θ_{e+1,0}, ν_{e+1,0}, Q_{e+1,0}) =
   (θ_{e,T_e}, ν_{e,T_e}, Q_{e,T_e})". Title, abstract, and project page all lead with
   "Persistent". Ablation Table A5 p. 29 quantifies the benefit (mean best 0.7292 vs 0.2890
   for episodic reset).
2. **It does not do cyclic return.** §3.1 p. 4: "a single change in transition dynamics that
   remains fixed throughout test time." §4.1 p. 8: "500 episodes under one fixed set of
   test-time dynamics." §6 p. 13: "a single dynamics change that remains fixed throughout test
   time."
3. **It explicitly names E5's experiment as absent.** §6 p. 13: "We do not study sequences of
   dynamics changes or **a return to the training dynamics after adaptation**. Persistent
   predictor updates may degrade predictions for previously learned dynamics, including the
   training dynamics. Our experiments therefore **do not measure retention, forward/backward
   transfer, or catastrophic forgetting** in continual learning settings."
4. **Retention is structurally unmeasurable in its protocol**, because every evaluation —
   including all held-out suites — is under the shifted dynamics (§4.1 p. 9; §A5.1 p. 25).
5. **No driving domain**, so E5's robot→AD transfer axis is untouched (§4 above).

**Honest narrowing this forces on E5 (do not skip this):**

- E5 may **not** claim "we make test-time adaptation persistent across episodes" or "we carry
  adaptation state across episodes" as a contribution. That is JEPA-TTT's headline result and
  it is already ablated.
- E5 may **not** claim "we are the first to adapt a JEPA world model at test time" — AdaJEPA
  (episodic) and JEPA-TTT (persistent) both precede it, and JEPA-TTT already evaluates
  AdaJEPA as a baseline under an identical reward-head-free planner.
- E5's defensible, unclaimed core is narrower and sharper: **what persistent adaptation costs
  the original domain once the environment returns to it** — i.e. the N→S→N_return retention
  audit itself, plus (separately) the robot→AD transfer. The paper's own limitation paragraph
  is the ideal citation for the gap, and JEPA-TTT's within-shift persistence ablation (Table
  A5) is the ideal citation for why the question is non-trivial: persistence is what makes
  in-shift adaptation work, so it is exactly the design choice most likely to cause
  forgetting.
- **Risk to log:** the gap is explicitly signposted by the authors as a limitation of a
  workshop paper. It is plausible they (or others) close it in a follow-up. E5's design
  section 2.4 should be re-checked against new arXiv versions before freeze — I confirmed
  only **v1** exists as of this reading.

---

## 8. Confidence and caveats

**What I am sure of (high confidence):**

- JEPA-TTT performs persistent cross-episode test-time training of the latent dynamics
  predictor, carrying parameters, optimizer state, *and* the replay buffer across episode
  boundaries. This is stated in the title, abstract, §3.3 (with an explicit update equation),
  Algorithm 1, Figure 2, and the project page — five independent confirmations.
- JEPA-TTT does **not** perform cyclic return, and reports **no** retention, backward-transfer,
  or forgetting measurement. This is not merely absent; it is disclaimed by name in §6 p. 13,
  and corroborated by §3.1 p. 4, §4.1 p. 8, §6 p. 13 (Scope), and the project page's "Scope"
  block.
- The trainable set is the full predictor + action encoder + prediction projection, encoder
  frozen (Table A1 p. 19, §3.2 p. 4–5). The predictor is six transformer layers (§A1.1 p. 18).
- No autonomous-driving domain appears anywhere in the paper.
- The local PDF is arXiv v1 and is the only version on arXiv.

**What I am less sure of / where the paper is ambiguous:**

- **One genuine ambiguity, flagged rather than resolved:** in §A5.1 p. 26 the sentence
  "Matched MSE under the training dynamics is 0.10458 for PushT, 0.11622 for Two-Room,
  1.27430 for Reacher, and 0.02131 for OGBench-Cube" does not state whether these are
  frozen-model or adapted-model values. The absence of ± spread and the word "Matched"
  strongly imply frozen-model reference values, and no adapted-under-training-dynamics MSE is
  reported anywhere, so **either reading leaves the conclusion unchanged**: this is not a
  retention measurement and there is no before/after pair to compute a retention delta from.
  I could not find a sentence that settles the label explicitly.
- **Quote fidelity.** All quotes come from pypdf text extraction of the local PDF. I
  normalised obvious extraction artefacts (e.g. "T est-Time" → "Test-Time", "JEPA-TTTuses" →
  "JEPA-TTT uses", ligature "ﬁ" → "fi"), collapsed hard line breaks, and transcribed math
  symbols into ASCII/Unicode equivalents. Wording, sentence boundaries, and section/page
  attributions are unaltered. If a quote is load-bearing for the frozen design document,
  re-verify it visually against the PDF page cited.
- **Page numbers** refer to the PDF page, which coincides with the printed footer page number
  throughout (verified for pp. 4, 5, 6, 8, 9, 13, 19, 21, 25, 26, 29).
- **Figures were read as captions only.** pypdf returns text, not vector graphics. If a
  return-phase result existed *only* as a figure panel with no caption or text mention — which
  would be extraordinary — I would have missed it. Every figure caption (Figs 1–7, A1–A4) was
  read and none concerns retention or return. I consider this a negligible risk.

**What I could not check:**

- The paper's **code release** (if any). The project page advertises only Paper / Results /
  Citation — no code link — so there is no repository to inspect for an unrun or unlogged
  return experiment. If a repo appears later, it should be checked; a script implementing an
  N→S→N protocol would matter even if unpublished.
- **Supplementary/workshop camera-ready material** beyond the 32-page PDF. The paper is
  accepted to the NeurIPS 2026 Workshop on World Models in Physical AI; workshop proceedings
  were not checked separately. The arXiv v1 PDF is the authoritative artifact per the task
  rules, and the project page agrees with it on scope.
- I did **not** read the other four E5 papers (AdaJEPA, D-JEPA, AD-L-JEPA, AD-E2E-JEPA) at
  full-text level. I extracted and spot-checked AdaJEPA only, to validate E5's parenthetical
  characterisation of its adaptation setting. If E5's section 2.4 obligation extends to those
  papers for cyclic-return novelty, that verification is **still outstanding**.

---

## 9. Search log (reproducibility)

Extraction: `H:\E5\scripts\80-extract-pdf.py` (pypdf 6.19.0 in `/opt/e5/envs/ts`), driven
under WSL Ubuntu 22.04; tool probe `H:\E5\scripts\80-check-tools.sh`. `pdftotext` was not
available and no PDF library was preinstalled; pypdf was installed into the conda env.

Extracted artefacts (working files, not deliverables):
`H:\E5\env-profile\_jepa-ttt-fulltext.txt` (32 pages, 67,454 chars),
`H:\E5\env-profile\_adajepa-fulltext.txt` (19 pages, 54,325 chars).

| Sweep (case-insensitive, full text) | Result |
|---|---|
| `retention\|forget\|catastroph\|backward transfer\|forward transfer\|retain` | Only §6 p. 13 disclaimer ("do not measure retention, forward/backward transfer, or catastrophic forgetting"); all other hits are the unrelated word "retain/retained" about buffers and parameters |
| `revisit\|recur\|round-trip\|cycl\|return to\|A→B→A\|back to the` | Only the "delayed cyclic actuation" shift name (§A2.4) and "a return to the training dynamics after adaptation" in the §6 disclaimer; two hits in reference titles |
| `driv\|autonomous\|vehicle\|nuscenes\|carla\|steering\|self-driving` | 2 hits, both in cited reference titles (LeCun 2022; Feng et al. 2026). No driving domain |
| `robot\|manipul\|arm\|ur5\|gripper` | OGBench-Cube UR5e arm (§A2.4 p. 21); Reacher; plus reference titles |
| `training dynamics\|train dynamics\|Ptrain` | 17 hits, all enumerated and classified: problem setting, reward-head fitting, §6 disclaimer, offline collection, §A6.2 no-shift control, §A6.3 frozen-model diagnostics, §A5.1 reference MSE. **None** is a post-adaptation original-domain evaluation |
| `regularis\|regulariz\|EWC\|elastic\|isolation\|mask\|LoRA` | No retention-oriented regulariser in JEPA-TTT (LeJEPA/SIGReg is pretraining; LoRA is in the AdaJEPA baseline) |
| `rehearsal\|old domain\|source domain\|A/B/A\|switch\|sequence of` | Nothing beyond the §6 disclaimer |

Plus a complete linear read of all 32 pages.

---

## 10. Verdict against E5 design section 2.4

| Question | Verdict |
|---|---|
| Has JEPA-TTT already systematically done cyclic old-domain return / retention? | **NO** |
| Does JEPA-TTT already do persistent test-time training across episodes? | **YES** — E5 must not claim this as novel |
| Does JEPA-TTT measure old-domain performance after adaptation at all? | **NO** — and it says so by name |
| Is JEPA-TTT's evaluation domain autonomous driving? | **NO** |
| Is E5's retention-audit contribution still available? | **YES** — option (b) confirmed |
| Obligation under design section 2.4 | **Discharged.** Recorded finding: gap is real; E5's novelty must be narrowed to the return/retention audit and the robot→AD transfer, and must concede persistence-across-episodes to JEPA-TTT |
