# E5 — Can it run? Evidence-based readiness assessment

**Date:** 2026-10-07  **Scope:** readiness only. No E5 experiment has been run.

This document answers "我的 E5 实验可以运行了吗" with measured evidence per component
rather than an impression. Every claim below was produced by a script in
`H:\E5\scripts\` during this session.

---

## Short answer

| Domain | Status |
|---|---|
| **E5-B / E5-C (driving: SUMO N→S→N_return)** | **Runnable.** Simulator, GPU, planner stack, statistics stack all verified. Nothing external is missing. |
| **E5-A (robot PointMaze-Medium source fidelity)** | **Almost.** Environment now fully runs and renders; the AdaJEPA checkpoint loads. Two items remain, both implementation, no longer installation. |

So: **the driving half can start now; the source half needs a renderer written
first.**

---

## What was verified, with the command that verified it

### 1. Platform — PASS
`28-readiness-probe.sh`, `10-acceptance-test.sh`
- Python 3.9.23, torch 2.3.0+cu121, `torch.cuda.is_available() == True`
- RTX 4090, sm_89, 24 GB
- SUMO 1.27.1 headless + TraCI closed loop (ego driven 5.1 → 193.2 m)

### 2. AdaJEPA source imports — PASS
`28-readiness-probe.sh`
```
planning.adajepa  planning.adajepa_mpc  planning.mpc  planning.gd  planning.cem
models.visual_world_model  models.vit  models.vqvae  models.dino  env
```
All import.

### 3. Released checkpoint — PASS
`28-readiness-probe.sh`, `23-load-real-adajepa.py`
- `mediummaze_dynamics_shift` loads via the repo's own `plan.load_model`
  (`Resuming from epoch 20`)
- encoder `SmallResNet` (7,603,415), predictor `ViTPredictor` (19,886,260)
- E5 predictor-only set = `transformer.layers.5.* + transformer.norm.*`
  = 13 tensors / 3,314,848 params (16.67%)

### 4. PointMaze-Medium environment — PASS (this was the hard one)
`41-verify-pointmaze.sh`
```
reset() -> dict
   obs[visual]  shape=(4,) dtype=float32
   obs[proprio] shape=(4,) dtype=float32
action_space: Box(-1.0, 1.0, (2,), float32)
stepped 20x, reward sum=0.0000
SUCCESS: POINTMAZE-MEDIUM ENV FULLY RUNS
env.render(rgb_array) -> (500, 500, 3)
```

Getting here required clearing **four** separate blockers, each of which had to be
diagnosed from a real error rather than assumed:

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | `import env` "succeeded" but `U_MAZE=MEDIUM_MAZE=None` | `env/__init__.py` wraps the maze import in try/except, so failure is a *warning* | looked past the import to the warning |
| 2 | `No module named 'mujoco_py'` | `env/pointmaze/maze_model.py` imports `gym.envs.mujoco.mujoco_env` and `d4rl.offline_env` | installed `mujoco-py==2.1.2.14`, `d4rl==1.1`, `decord==0.6.0` |
| 3 | mujoco-py `CompileError` (gcc) | `GL/osmesa.h` absent — WSL has no NVIDIA GL driver | `apt install libosmesa6-dev libgl1-mesa-dev libglew-dev patchelf` |
| 4 | mujoco-py `CompileError` again (Cython) | `cymj.pyx:92 Cannot assign type 'void (const char *) except * nogil' to 'void (*)(const char *) noexcept nogil'` — Cython ≥3 requires `noexcept`; mujoco-py declares only `cython>=0.27` so pip upgrades Cython to 3.x | `--no-deps --no-build-isolation` with `cython==0.29.36` pinned, built in an isolated venv first, then into `ts` |

Rendering also works: `MjRenderContextOffscreen` + `sim.render(224,224)` returned
`(224, 224, 3)`.

---

## What is still missing (two items, both implementation)

### M1 — Frames for the medium-maze data
`point_maze_medium_states.zip` ships **states only** (`(4000, 100, 4)`), exactly as
upstream warns. The model consumes 224×224 frames.

**But this is now cheap, not blocked.** `env.render()` already returns frames and
mujoco_py offscreen rendering is proven. The renderer is: reset the env to each
recorded state, render, save. Upstream even ships 10 example mp4s in
`examples/` showing the intended output.

### M2 — Action-vector mapping
- `proprio_encoder` first conv = `Conv1d(4, 10, 1)` → eats the raw 4-D state ✓
- `action_encoder` first conv = `Conv1d(10, 10, 1)` → expects **10** channels, but
  the raw point-mass action is **2-D** (`Box(-1,1,(2,))`)

So something maps 2-D actions to the encoder's 10-D input. Not yet located.
Deliberately recorded as unresolved rather than shape-guessed — two earlier
guesses (2-ch proprio, 2-ch action) were both wrong and cost debug cycles.

---

## Why the driving half is genuinely ready

E5-B/E5-C need no external dataset and no renderer: the semantic BEV is generated
from simulator state (design doc §6.2, *idealized state-derived semantic BEV*).
SUMO 1.27.1, TraCI, torch, and the §13 bootstrap stack are all verified. Design doc
§21 steps 5–8 (build the compact SUMO action-conditioned JEPA WM, verify base
learnability, verify fixed readout/planner, verify E/P lifecycle) can begin.

---

## Honest boundary

- `writing_authorized=false` unchanged; E1–E4 untouched.
- **No formal E5 run has started.** §20's stop/go gate still applies.
- §5.3 single-step parity has **not** been performed. What exists is: checkpoint
  loads, the adapted tensor set is confirmed, and the forward/adapt path connects.
  That is *not* parity, and must not be reported as such.
- Section-15 freeze list still open: M0 hashes, N/S/N_return scenario hashes,
  audit panel hashes, analysis spec + bootstrap seed, stopping rule.
- Design doc §2.4's JEPA-TTT full-text verification is still outstanding.
