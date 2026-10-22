# Literature and Method Mapping

**Provenance.** Every title and author list below was read from the **document information
dictionary of the PDF carried in this package** (`/Title`, `/Author`), not from memory. The
arXiv identifiers are taken from the filenames under which the papers were saved. No entry was
invented, and nothing here required a new literature search.

**PDFs included:** `08_Literature_and_Limitations/Related_Papers/` (5 files, ~31 MB).
Extracted full text for the two load-bearing papers is in `Source_Texts/`.

**A caution about the dates.** Several identifiers are 2026-dated (`2606.*`, `2609.*`,
`2610.*`). They are recorded exactly as saved. The PDFs are included so that any citation can
be checked directly against the source rather than against this table.

---

## 1. AdaJEPA — the primary implementation source

| Field | Value |
|---|---|
| Title | *AdaJEPA: An Adaptive Latent World Model* |
| Authors | Ying Wang; Oumayma Bounou; Yann LeCun; Mengye Ren |
| Affiliation (from the PDF) | New York University; AMI Labs |
| Identifier | `arXiv:2606.32026v1 [cs.LG]` (30 Jun 2026, per the PDF footer) |
| Project page | `https://agenticlearning.ai/adajepa` |
| In package | `Related_Papers/AdaJEPA_2606.32026.pdf`; full text `Source_Texts/_adajepa-fulltext.txt` |

**Method idea as stated in the paper.** A latent world model that adapts at test time
*inside the MPC loop*: plan and execute the first action chunk, use the observed next-state
transition as a self-supervised adaptation signal, replan with the updated model. The paper
reports improving planning success with as few as one gradient step per MPC replanning step.

**What E5 actually implements.** `AdaptTrainer` follows the closed-loop self-supervised
update: one gradient step per decision, from the observed transition, with no expert
demonstrations. The deployment loop pairs `z_hist=[z_0]`, `a_hist=[]`, executes `a_0`,
observes `o_1`, and then pairs `a_0` with `z_1` — matching the paper's own stated contract that
each token carries the action embedding **for its own frame**.

**What E5 does NOT reproduce.** The paper's headline setting is goal-reaching control with
MPC over a learned objective. E5 uses a **fixed, hand-designed** cost over a
**readout-derived** geometry vector, in a traffic task with no goal image and no learned
value function. E5 is therefore a transfer of the *adaptation mechanism*, not of the paper's
planning formulation.

**Novelty overlap.** The closed-loop test-time adaptation mechanism is **theirs**. E5's
contribution cannot be the mechanism itself.

**One deliberate divergence, established by measurement.** The released
`encoder_optimizer` carries Adam state for all 51 encoder tensors, i.e. the reference
implementation updates the **encoder** too. E5 is an explicitly **predictor-only** variant
(`finetune_encoder=False`). Measured: 52,240 of 224,576 predictor parameters are adaptable
(23.26%), 0 encoder tensors move, and `reset()` restores the predictor with residue
`0.000e+00`. See `04_Technical_Audits/JEPA-TTT-VERIFICATION.md`.

---

## 2. JEPA-TTT — the closest prior art on persistence

| Field | Value |
|---|---|
| Title | *JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts* |
| Authors | Zheyuan Zhang; Suyu Ye; Nakul Agarwal; Hossein Nourkhiz Mahjoub; Ehsan Moradi Pari; Daniel Khashabi; Tianmin Shu; Vaishnav Tadiparthi |
| Affiliation (from the PDF) | Honda Research Institute USA; Johns Hopkins University |
| Identifier | `arXiv:2610.00722` (from the saved filename) |
| Project page | `jepa-ttt.github.io` |
| In package | `Related_Papers/JEPA-TTT_2610.00722.pdf`; full text `Source_Texts/_jepa-ttt-fulltext.txt` |

**Method idea as stated in the paper.** Adapts the latent dynamics **predictor** of a
pretrained action-conditioned JEPA world model throughout test time; self-supervised updates
**accumulate across episodes** while the visual encoder and reward head stay fixed. Uses
**dense replay**: prediction windows at every temporal offset, retained in a growing buffer and
minibatched. Reports reducing autoregressive latent prediction error by 83% on average and
improving planning by 153% over a frozen model after 500 test-time episodes.

**What E5 actually implements.** The predictor-only boundary, and the *contrast* between
resetting and not resetting across episode boundaries (E5's E and P arms). E5 does **not**
implement dense replay — it uses no long-term replay buffer, which the recorded
`latency_breakdown.json` states explicitly (`buffer_size = "no long-term replay buffer"`).

**What E5 does NOT reproduce.** The dense-replay buffer and the eight-dynamics-shift
evaluation protocol.

**Novelty overlap — this is the important limitation.** Persistence of adaptation across
episodes **is prior art in this paper**: its §3.3 carry-over equation, and Table A5 reporting
persistent **0.7292** versus reset **0.2890**. E5's contribution therefore **narrows** to:

1. **return-and-retention** after an N → S → N_return schedule (the prior art reports
   adaptation under a shift, not behaviour after returning to the original condition);
2. **robot → autonomous-driving** transfer rather than within-domain shift;
3. a **traffic** task with a fixed, hand-designed cost rather than continuous-control goals.

Any claim that "persistent test-time adaptation for world models" is itself novel would be
**wrong** and is forbidden by `Claims_Evidence_Matrix.md`.

---

## 3. D-JEPA — decision-aligned latent world model

| Field | Value |
|---|---|
| Title | *D-JEPA: A Decision-Aligned Latent World Model* |
| Authors | Shuaijun Liu; Chengyu Wu; Qifu Wen; Feiyang You; Chenglong Zhang; Shuyang Hao; Xi Lin; Ningxin Su |
| Identifier | `arXiv:2609.24749` (from the saved filename) |
| In package | `Related_Papers/D-JEPA_2609.24749.pdf` |

**Method idea (from the paper's own figure captions).** A **decision-aligned** latent world
model: scale-free ordinal evidence feeds a relational operator; temporal transport combines
source ranks, an inferred relational rank, a gate state and a normalised difference between
same-action model futures before residual addition. Candidate identities remain unchanged, and
the terminal realisation sets a root-mean-square radius.

**In package relevance to E5.** D-JEPA is the **direct prior art for E5's RQ5.3**, which asks
whether a prediction update changes a *decision* rather than only a prediction error. D-JEPA
attacks that alignment by **training the model to be decision-aligned**.

**What E5 does NOT do.** E5 does **not** train for decision alignment. It keeps a fixed cost
and measures whether an unprompted prediction update propagates to the choice. E5's Gate B
**FAIL** is therefore evidence about the *interface*, not a contradiction of D-JEPA: the
aligned-model route is exactly the direction E5 did not take.

**Novelty overlap.** "Aligning the world model with the decision" is theirs. E5's angle is the
diagnostic question of whether a *generic* adaptation update reaches a *fixed* interface — a
weaker and partly negative contribution.

---

## 4. AD-L-JEPA — LiDAR representation learning

| Field | Value |
|---|---|
| Title | *Self-Supervised Representation Learning with Joint Embedding Predictive Architecture for Automotive LiDAR Object Detection* |
| Authors | Haoran Zhu; Zhenyuan Dong; Kristi Topollai; Beiyao Sha; Anna Choromanska |
| Identifier | `arXiv:2501.04969` (from the saved filename) |
| Created | 2025-07-31 (from the PDF `/CreationDate`) |
| In package | `Related_Papers/AD-L-JEPA_2501.04969.pdf` |

**Role for E5.** Autonomous-driving representation learning with a JEPA objective: evidence
that JEPA-style self-supervision is applied in the driving domain, and background for why E5
does not need to pretrain its own encoder — E5 instead reuses a source-domain encoder and
adapts only the predictor.

**What E5 does NOT reproduce.** The LiDAR modality, the detection task, and the pretraining
pipeline. E5's observations are 224×224 RGB BEV renders, not point clouds.

---

## 5. AD-E2E-JEPA — end-to-end driving JEPA

| Field | Value |
|---|---|
| Title | *AD-E2E-JEPA: A Joint-Embedding Predictive Architecture For End-to-End Autonomous Driving* |
| Authors | Haoran Zhu; Wancong Zhang; Yann LeCun; Anna Choromanska |
| Identifier | `arXiv:2609.34085` (from the saved filename) |
| In package | `Related_Papers/AD-E2E-JEPA_2609.34085.pdf` |

**Role for E5.** The end-to-end driving JEPA reference point: JEPA world-action modelling
applied to autonomous driving as a whole, as opposed to E5's narrow probe of whether an
adaptation update reaches a fixed planning interface.

**What E5 does NOT reproduce.** End-to-end driving (perception through control), the scale of
the driving dataset, or any real-vehicle or CARLA evaluation. E5 is confined to a SUMO
merging task; expanding to CARLA was explicitly out of scope for this development round.

---

## 6. Cross-cutting novelty limits

Stated plainly so that writing does not overclaim:

| Aspect | Status |
|---|---|
| Closed-loop test-time adaptation inside MPC | AdaJEPA — prior art |
| Predictor-only adaptation with a frozen encoder | AdaJEPA and JEPA-TTT — prior art |
| Persistence of adaptation across episodes | JEPA-TTT §3.3 and Table A5 — prior art |
| Decision-aligned latent world models | D-JEPA — prior art |
| JEPA for driving representation / end-to-end driving | AD-L-JEPA, AD-E2E-JEPA — prior art |
| **Return-and-retention after N → S → N_return** | E5's narrow, and only, candidate contribution |
| Robot → AD transfer of the adaptation mechanism | E5, but measured only within one simulated task |
| Whether a *generic* update reaches a *fixed* interface | E5's diagnostic angle; result is partly **negative** (Gate B FAIL) |

## 7. Citation hygiene

- Do not cite any paper here for a claim it does not make; check the PDF.
- The two 2026-dated JEPA papers and D-JEPA are the load-bearing ones for novelty. Cite their
  own sections rather than this summary.
- `AdaJEPA_2606.32026.pdf` is the implementation source; cite its MPC-loop description for the
  adaptation mechanism, not for E5's task.
- Author lists are reproduced from the PDFs; if a camera-ready version differs, the PDF in this
  package is the record of what was actually consulted.
