# E5 — External Artifact Sources (checkpoints, data, weights)

Purpose: a single place recording **where every external artifact E5 needs comes
from**, whether it is reachable from this host, and the exact identifier to freeze
in the §15 integrity manifest once obtained.

Status legend: `REACHABLE` · `BLOCKED` · `UNVERIFIED` · `OBTAINED`

---

## 1. AdaJEPA — the E5 source algorithm

Paper: *AdaJEPA: An Adaptive Latent World Model*, Wang, Bounou, LeCun, Ren,
arXiv:2606.32026 (submitted 2026-06-30).

| Artifact | Identifier | Host | Status |
|---|---|---|---|
| Code | `github.com/agentic-learning-ai-lab/adajepa` @ `51d8665b7978824bd218decab9e05ddb6eb1f47b` | GitHub (git clone works) | **OBTAINED** |
| Paper PDF | arXiv:2606.32026 | arxiv.org | **OBTAINED** (`H:\E5\downloads\papers\AdaJEPA_2606.32026.pdf`) |
| Paper website | `https://agenticlearning.ai/adajepa/` | agenticlearning.ai | REACHABLE |
| **Checkpoints + eval data** | Drive folder `11IVDIrVDU6W47txR_ku1RkhRUj9F4ybs` | **Google Drive** | **BLOCKED** |
| **Medium-maze data (separate)** | Drive folder `1qbPO9MK7LwX2GBQq-fP_xXoy82wYlkde` | **Google Drive** | **BLOCKED** |

Upstream README instructs: *"put them in `checkpoints/` and `data/` at the repo
root."* Checkpoint dirs named by the README: `pushobj_shape_shift`,
`pusht_visual_shift`, `mediummaze_dynamics_shift`, `diversemaze_layout_shift`.
Eval data dirs: `pushobj_eval/val_{T,L,Z,+,I,small_tee,square}`, `point_maze_medium`,
`diverse_maze`.

**E5-A needs only `mediummaze_dynamics_shift` + `point_maze_medium`.** The other
three families (PushObj shape shift, PushT visual shift, diverse-maze layout shift)
are *explicitly out of E5 scope* — the design document §5.1 forbids adding PushT,
arms, RoboTwin, physical robots or multiple visual perturbations.

---

## 2. temporal-straightening — AdaJEPA's own base

AdaJEPA is built on this; the world models themselves are trained here.

| Artifact | Identifier | Host | Status |
|---|---|---|---|
| Code | `github.com/agentic-learning-ai-lab/temporal-straightening` @ `2c3c7666a69a730042590d548c6731259c4183ac` | GitHub | **OBTAINED** |
| Reproduced checkpoints (2026-09-10) | Drive folder `1A2LzRY3BcXvM-vjafqyZy2BC3s_185br` | **Google Drive** | **BLOCKED** |
| Medium maze data (states only) | Drive file `1GjOsWUnCSa84ybti17aruMoUFR7DA_tG` | **Google Drive** | **BLOCKED** |

Note from upstream: *"Due to storage limit, we only upload states and you will need
to render them locally."* Rendering locally is plausible here — `env/pointmaze/`
rebuilds the MJCF and the host has both `dm_control` and, on the Windows side,
working MuJoCo tooling.

Training recipe (needed if option 1 of `BLOCKERS.md` B1 is taken):

```bash
# conf/train.yaml: frameskip=5, num_hist=3, frozen DINOv2-patch backbone,
# stop-grad by default (vc-reg also available)
python train.py --config-name train.yaml env=point_maze_medium
# variants: encoder=dino | dino_channel | dino_global | scratch_resnet[_spatial|_gem]
#           training.straighten=False | cos1e-1 | cos1e-2 | aggcos1e-1
```

---

## 3. DINO-WM — the dataset lineage

| Artifact | Identifier | Host | Status |
|---|---|---|---|
| Code | `github.com/gaoyuezhou/dino_wm` @ `0a9492fa12044b852ae9e001cc74604b79c8bb0c` | GitHub | **OBTAINED** |
| Datasets | `https://osf.io/bmw48/` (view-only token `a56a296ce3b24cceaf408383a175ce28`) | **OSF** | **REACHABLE — not yet downloaded** |

Bundle contents per the README: `deformable/{granular,rope}`, `point_maze`,
`pusht_noise`, `wall_single`. **E5 needs only `point_maze` (medium).**

⚠ Before downloading: list the OSF project to confirm whether a *medium* maze is
present or only umaze, and to get the total size — H: has 834 GB free and should
not be filled with unused domains. See `BLOCKERS.md` B3.

---

## 4. DINOv2 backbone weights

| Artifact | Identifier | Host | Status |
|---|---|---|---|
| `dinov2_vits14` (used by `conf/encoder/dino.yaml`) | `facebookresearch/dinov2` via `torch.hub` | github.com + dl.fbaipublicfiles.com | **UNVERIFIED** (likely blocked, see `BLOCKERS.md` B2) |
| Same weights, HF mirror | `facebook/dinov2-small` | `hf-mirror.com` | **REACHABLE** (metadata verified) |
| Alternate weights | `facebook/dinov2-base`, `facebook/dinov2-large` | `hf-mirror.com` | REACHABLE |

Third-party DINO-WM checkpoints exist on `hf-mirror.com` (e.g. `Ityl/Dino-WM`,
`bubbleseller/dino_wm_ckpt`, `knightnemo/nanowm-b2-dino-wm-point-maze-30k`) but they
are **not** upstream artifacts. Use only as a last-resort curiosity, never as the
E5-A source model, and never present them as official.

---

## 5. E5-B / E5-C — driving domain (SUMO)

| Artifact | Identifier | Host | Status |
|---|---|---|---|
| SUMO | `eclipse-sumo` wheel on PyPI (≥1.20.0) | TUNA PyPI mirror | **OBTAINED via pip** |
| SUMO releases | `sumo.dlr.de/releases/` | sumo.dlr.de | REACHABLE |

SUMO needs **no** Google Drive, **no** Hugging Face and **no** external dataset:
the N / S / N_return scenarios are authored configurations and the semantic BEV is
generated from simulator state (E5 §6.2, *"idealized state-derived semantic BEV"*).
This is why the driving half of E5 is unblocked while the source half is not.

---

## 6. Related-work papers (all obtained)

| Paper | arXiv | File |
|---|---|---|
| AdaJEPA | 2606.32026 | `AdaJEPA_2606.32026.pdf` |
| JEPA-TTT | 2610.00722 | `JEPA-TTT_2610.00722.pdf` |
| D-JEPA | 2609.24749 | `D-JEPA_2609.24749.pdf` |
| AD-L-JEPA | 2501.04969 | `AD-L-JEPA_2501.04969.pdf` |
| AD-E2E-JEPA | 2609.34085 | `AD-E2E-JEPA_2609.34085.pdf` |

Stored at `H:\E5\downloads\papers\`; SHA256 values are in
`H:\E5\env-profile\integrity-manifest.txt`.

Related code also cloned for method-boundary verification:

| Repo | Commit | Why |
|---|---|---|
| `NEBULIS-Lab/D-JEPA` | `dd9fae42b6f6477df5e017feea58e6b20905a3fe` | E5 §2.3 closest-neighbour analysis |
| `vladisai/PLDM` | `1bd7e564ecd961205bc18b23067b19e9ca24ac90` | multi-layout maze data generation follow-up |

`JEPA-TTT` publishes a project site (`jepa-ttt.github.io`) but no repository was
located; E5 §2.4's required *"full-text verification that JEPA-TTT has not already
systematically done cyclic old-domain return / retention"* remains an **open
obligation** (design document §2.4: *"正式冻结前必须完成这一核验"*).

---

## 7. What to record the moment an artifact is obtained

For `CHECKPOINT-SOURCES.md` to satisfy §15, every obtained file needs:

```
artifact_name, source_url_or_id, retrieval_date, size_bytes, sha256
```

Write them into `H:\E5\env-profile\integrity-manifest.txt` §3, and re-run
`H:\E5\scripts\07-integrity-manifest.sh`.
