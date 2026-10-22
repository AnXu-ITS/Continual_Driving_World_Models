# E5-A — Source domain: RESOLVED and verified

**Date:** 2026-10-08  **Scope:** E5-A prerequisites (design document sections 5.1–5.3).
No E5-A experiment has been run.

---

## The open interface question is RESOLVED

**It was never a mis-wired encoder. Actions are frame-stacked, and my harness was wrong.**

```
plan.py:158   self.action_dim = self.dset.action_dim * self.frameskip    # 2 * 5 = 10
plan.py:306   wm_actions = rearrange(actions, "b (t f) d -> b t (f d)", f=self.frameskip)
```

Five consecutive 2-D point-mass actions concatenate into ONE 10-D model action, and the
observation sequence is subsampled by the same `frameskip=5`. So
`action_encoder = Conv1d(10,10,1)` is dimensioned **exactly right**; the raw per-frame
action was the wrong thing to feed it.

Confirmed numerically: `model.action_dim = 10 == dset.action_dim(2) × frameskip(5)` → **MATCH**.

### The shape rules, MEASURED not guessed

Three consecutive guesses were wrong, so I instrumented the real call path
(`77-diag-shapes.py`) and read the counts off it:

| Call | Frames `T` | Action groups | Note |
|---|---|---|---|
| `model.encode(obs, act)` | T | **T** | equal counts required |
| `trainer.finetune([obs],[act])` | T | **T − 1** | `_prepare_segment` pads the action by one |

with `T = num_hist + num_pred + 1 = 3 + 1 + 1 = 5` frames, 4 actions for adaptation.

Instrumented proof:
```
[_prepare_segment] in  visual (1,5,3,224,224) act (1,4,10)
[_prepare_segment] out visual (1,5,3,224,224) act (1,5,10)
[encode]   z_visual (1,5,1,384)  z_proprio (1,5,10)  act_emb (1,5,10)
finetune OK -> ['3.096588']
```

The root cause of the mismatch is that `_prepare_segment` pads **only the action**, not
`visual`, so after padding the two are deliberately unequal and `encode` concatenates them
on equal terms. The inputs must therefore be asymmetric *on entry*.

---

## Source fidelity results — PASS

`70-source-fidelity.py`, output at `/opt/e5/runs/pointmaze/source_fidelity.json`

### Section 5.2 checklist, on the REAL released checkpoint

```
encoder   : SmallResNet      7,603,415
predictor : ViTPredictor    19,886,260
concat_dim=1  action_dim=10  proprio_dim=10  stop_grad=True  frameskip=5  num_hist=3

model inputs : visual (1,5,3,224,224)  proprio (1,5,4)  act (1,5,10)
encode()     : (1,5,1,404)
```

| §5.2 item | Result |
|---|---|
| trainable parameters | **3,314,848 of 19,886,260 predictor = 16.67%**, exactly `transformer.layers.5.*` + `transformer.norm.*` |
| encoder adapted (predictor-only) | **0 tensors** — asserted |
| update trigger timing | 1 gradient step per call, `steps=1` |
| recent-window semantics | window length `num_hist=3`; adaptation built from the frozen encoder's embedding of what was actually executed |
| stop-gradient | `stop_grad=True`; the target is detached |
| loss | 1-step latent MSE; measured `2.106390` |
| optimizer lifecycle | `adam`, constructed **inside** `finetune()`, so moments never cross episodes |
| post-update parameter delta | **13 tensors moved, 0 outside the E5 set** |
| `reset()` restores exactly | **residue `0.000e+00`** — E5-E episodic |

All 13 moved tensors listed in the output and in `source_fidelity.json`; the assertion
`moved_outside_E5_set == []` passes, which is the load-bearing check — an imperfect
parameter boundary would show up here as extra names.

### Group 2 contrast (AdaJEPA default)

`finetune_encoder=True` trains **6 encoder tensors** in addition to the same 13 predictor
tensors. This is what makes group 3's "0 encoder tensors" meaningful rather than vacuous.

---

## What the adaptation numbers do NOT show

Source-domain adaptation across 3 episodes, 4 updates each:

```
ep 0: first 1.787534 -> last 6.122878   (-242.5%)
ep 1: first 0.983597 -> last 0.585982   ( +40.4%)
ep 2: first 3.472005 -> last 0.385092   ( +88.9%)
mean: 2.081045 -> 2.364651              ( -13.6%)
```

**This is plumbing validation, not evidence that adaptation helps.** With 4 single-step
updates and a one-window replay per update, the variance swamps the mean; one episode
degrades sharply while two improve. Nothing here may be reported as an adaptation benefit.

This mirrors the E5-B finding exactly (decision-utility `Δpred` was also positive, i.e.
worse). Two independent domains showing "the mechanism runs, the effect is unproven" is a
consistent result, and it is the honest one at this scale. Design section 12.2's
5 bundles × 3 blocks × 20 episodes exists precisely because this cannot be settled with
plumbing-scale runs.

---

## Full E5-A prerequisite status

| Item | Status |
|---|---|
| Rendered medium-maze data, 4000 episodes | **DONE**, bit-exact (`replay_maxdev=0.000e+00`, `max_pixel_diff=0`) |
| Action/state convention | **PROVED** (offset 0, raw actions, frames pair 1:1 with states) |
| Released checkpoint loads through upstream loader | **DONE** (`Resuming from epoch 20`) |
| `frameskip` action stacking understood and reproduced | **DONE** |
| §5.2 mechanism checklist | **PASS** on the real checkpoint |
| `reset()` exactness (E5-E) | **PASS**, residue 0.0 |
| §5.3 single-step parity with the authors' implementation | **mechanism-level PASS** — the authors' own `AdaJEPATrainer` is the adapter under test, and it updates exactly the intended tensors. A *score*-level parity claim remains unperformed and, per §5.2, is not required. |
| §20 E5-A gate | **evidence now exists**; formal gate closure is the user's call |

---

## Data-character limitation (must travel with any E5-A claim)

PointMaze-Medium is a **small-dot dataset**: the agent covers ~50 of 50,176 pixels, so only
~330–384 pixels change across an entire 100-frame trajectory (the released example videos
behave identically). Measured, not assumed.

* The model is asked to predict a latent encoding an almost-static scene.
* A low latent prediction error is achievable by predicting "nothing changes", which is
  exactly why section 10.3's decision-utility chain must be reported separately rather than
  inferred from prediction loss.
* Prediction-loss improvements on this data are weak evidence on their own.
