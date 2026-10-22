# E5 Environment — Design Decisions & Deviations

**Scope:** environment construction only. This file records *why* the environment
is shaped the way it is, and every place it departs from the upstream AdaJEPA
release. It is an input to the E5 §15 integrity protocol and to the §20 stop/go
gate; it is **not** a protocol freeze.

**Design document:** `E5_Continualized_Robot_to_Driving_WM_Design_v2.md` (v2.0,
2026-10-06, status: research design proposal, `writing_authorized=false`).

---

## 1. What was detected on this machine

| Item | Finding |
|---|---|
| OS | Windows 11 Pro, build 26200 |
| CPU | Intel i7-13700KF, 16 cores / 24 threads |
| RAM | 63.8 GB |
| GPU | NVIDIA RTX 4090 24 GB, driver 610.88, sm_89 — idle, 23.3 GB VRAM free |
| Windows hypervisor | already present (`HypervisorPresent=True`) |
| WSL | 2.3.24.0, kernel 5.15.153.1-2, WSLg 1.0.65 — **working, but zero distros installed** |
| Hyper-V | `vmms`, `vmcompute`, `HvHost`, `hns` all running, but this session is **non-elevated** → `Get-VM` returns access denied |
| VMware Workstation | 16.2.4 already installed at `D:\ROS2\DATA`, NAT service running |
| VirtualBox / Docker / Podman / QEMU / Vagrant | not installed |
| Host Python | `D:\Anaconda` 3.11.9, torch 2.7.1+cu118 already validates the 4090 on Windows |

### Storage (measured, not nominal)

| Drive | Disk | Type | Sequential write (measured) |
|---|---|---|---|
| H: | ST6000DM003 6 TB | SATA **HDD** | **107 MB/s** |
| F: | WD1003FZEX 1 TB | SATA **HDD** | 115 MB/s |
| C:/D:/E: | Samsung 990 PRO 2 TB | **NVMe SSD** | **2121 MB/s** |

This 19.8× gap is the single most consequential environment fact. H: is the right
place for bulk archives; it is the wrong place for a training loop or a SUMO
closed loop.

---

## 2. Platform choice

**Chosen: a new WSL2 Ubuntu 22.04 distro, `E5-Ubuntu2204`.**

Why, against the alternatives:

- **Hyper-V** — ruled out. Enabling/managing it needs elevation, which this
  session does not have, and the approval policy is `never`.
- **VMware Workstation** — already present, but a full VM would need VMware Tools,
  a guest NVIDIA driver, and GPU passthrough work, plus several GB of vmdk on the
  same disks. Kept as a fallback, not used.
- **WSL2** — verified working *before* committing: imported a throwaway Alpine
  rootfs, confirmed `/dev/dxg`, `/dev/dri/renderD128` and `/usr/lib/wsl/lib/libcuda.so`
  are all present, then removed it. No admin rights required (`wsl --import`
  succeeded as a normal user). Matches the Linux + CUDA environment the AdaJEPA /
  temporal-straightening / DINO-WM stack documents.

Verified in the final distro: `/dev/dxg` (10,127), `/dev/dri/renderD128`,
23 entries in `/usr/lib/wsl/lib`, `libcuda.so.1` and `libnvidia-ml.so.1` resolved
by `ldconfig`.

> **Never install a Linux NVIDIA kernel driver inside WSL2.** The Windows driver is
> paravirtualised. This is recorded in `03-wsl-bootstrap.sh` so nobody re-learns it.

---

## 3. Storage layout decision

The user's principle is "everything lands on H:". H: is a 6 TB HDD. Applying the
principle literally would put the WSL `ext4.vhdx` and every conda environment on a
107 MB/s spinning disk, and the E5 workload is exactly the I/O-bound case that
suffers most (JEPA training epochs + SUMO/TraCI closed loop).

**Agreed split:**

| Content | Location | Rationale |
|---|---|---|
| Distro `ext4.vhdx` (the "VM system") | `E:\E5\wsl\ubuntu2204\` — NVMe | 20× faster; user approved |
| All conda envs, package cache, run dirs | `/opt/e5/*` on the distro ext4, i.e. **physically also on E: NVMe** | same reason |
| Downloads, scripts, logs, archives, papers, profile | `H:\E5\*` — HDD | bulk, write-once, read-rarely |
| `/mnt/e/E5/{toolchain,envs,code,runs}` | symlinks → `/opt/e5/*` | Windows-visible convenience without paying the 9P cost |

Net effect: every download the user asked to place on H: **is** on H:, while
everything executed is on NVMe.

---

## 4. The ext4 lesson (root cause of a real failure)

The first build attempt failed. Sequence of events, kept because it is a genuine
trap:

1. Miniforge was installed to `/mnt/e/E5/toolchain/miniforge3` (NTFS via 9P).
2. `mamba create -p /mnt/e/E5/envs/ts -f environment.yaml` resolved correctly and
   began linking, then aborted:

```
error    libmamba Unexpected error while linking package 'ncurses':
         filesystem error: cannot copy symlink: Invalid argument
critical libmamba Transaction cancelled while linking package 'ncurses'
         All changes from this transaction have been rolled back.
CaseInsensitiveFileSystemError('... Cannot extract package to a case-insensitive
         file system. Your install destination does not differentiate between
         upper and lowercase characters ...')
```

**Diagnosis:** NTFS is case-insensitive, and `ncurses` ships both symlinks
(`share/terminfo/N/NCR260VT300WPP`) and filenames that differ only in case. libmamba
extracts packages into `pkgs_dirs` and links into the env prefix; both were on NTFS.
This is not a permissions problem and not a mirror problem — it is a filesystem
semantics problem, and it cannot be fixed by retrying.

**Fix:** move the entire conda tree onto the distro's ext4 (`/opt/e5`). Implemented
as `phase_relayout` in `05-e5-env-setup.sh`, which also deletes the corrupt NTFS
package cache and creates the `/mnt/e/E5` symlinks.

**Generalisation for E5:** anything using symlinks, hardlinks or case-sensitive
filenames must not be built under `/mnt/*`. This includes conda envs, `pip install -e`,
and any dataset with per-frame files that differ only in case.

---

## 5. `environment.yaml` deviations

Upstream file: `adajepa/environment.yaml` @ `51d8665b…`,
sha256 `e702fad71d2e861b618443a2dc5181c9ebaa209ad425d612c4e95bba28ec80bc`.

Derived spec: `H:\E5\scripts\environment-e5.yaml`,
sha256 `3cd8065d53ed8c471b9b99c348999cfff2d76af7910b57cc86f8f19b531fde0e`.

| # | Change | Reason |
|---|---|---|
| 1 | **Dropped** `mujoco-py==2.1.2.14`, `robosuite`, `robomimic`, `bddl`, `d4rl`, `pybullet`, `labmaze`, `dm-env`, `decord`, `moviepy`, `egl-probe`, `pycocotools`, `tensorflow*` (10 pkgs), `tf-keras`, `keras`, `orbax-checkpoint`, `tensorstore`, `tensorflow-datasets/-graphics/-text/-probability`, `tensorflow-hub/-metadata` | E5-A only needs PointMaze-Medium via `dm_control`. Upstream pins **both** `mujoco==3.2.7` and `mujoco-py==2.1.2.14`; `mujoco-py` is the deprecated MuJoCo 2.1 binding and conflicts with `mujoco>=3`. The repo README: *"MuJoCo is only needed for the maze environments."* TensorFlow is not on the AdaJEPA planning path. |
| 2 | Exact conda **build strings** → version-level pins | 2024-06 build strings are the first thing to break against a mirror and add no scientific meaning. Version-level pins preserve behaviour. |
| 3 | `torch`/`torchvision`/`triton` from the **PyTorch cu121 index** | Upstream's pip list contains `nvidia-cuda-*-cu12` runtime packages, i.e. the CUDA build, but plain PyPI `torch==2.3.0` is the CPU wheel. cu121 is the reliable way to get a CUDA-enabled 2.3.0 for sm_89. |
| 4 | **Added** `eclipse-sumo`, `gymnasium`, `stable-baselines3`, `pandas`, `seaborn`, `statsmodels`, `tabulate`, `pytest`, `pytest-timeout` | E5-B/E5-C driving domain needs a simulator; §13 needs paired bootstrap; §15 wants test tooling. |
| 5 | Python kept at **3.9** | The repository code targets it (upstream pins 3.9.19; the solver resolved 3.9.23). Do not bump without re-verifying AdaJEPA imports. |
| 6 | `numpy` pinned `<2` (1.26.4) | Upstream pin; torch 2.3 predates NumPy 2. |

Residual components dropped without replacement are recorded here deliberately so
that if a later E5 stage needs PushT/PushObj or offline RL data, the omission is
visible rather than mysterious.

---

## 6. Network / mirror decisions

This host sits behind a network where several hosts are unreachable. Every choice
below was verified by an actual request, not assumed.

| Host | Result | Consequence |
|---|---|---|
| `pypi.org` | reachable | usable as extra index |
| `mirrors.tuna.tsinghua.edu.cn` | reachable, fast | apt, conda, pip, Ubuntu WSL rootfs, Miniforge installer |
| `github.com` HTTPS HEAD | times out — **but `git ls-remote`/`git clone` works** | clone directly; no proxy needed for git |
| `raw.githubusercontent.com` | blocked | `ghfast.top` / `gh-proxy.com` work for raw files |
| `codeload.github.com` | blocked (403 even via proxy) | use `git clone`, not zipball |
| `arxiv.org` | reachable | all 5 E5 papers archived |
| **`drive.google.com`** | **blocked (timeout)** | **AdaJEPA released checkpoints + eval data unobtainable** → see `BLOCKERS.md` |
| `huggingface.co` | blocked | `hf-mirror.com` works — needed for DINOv2 backbone weights (`models/dino.py` uses `torch.hub.load("facebookresearch/dinov2", …)`) |
| `osf.io` | reachable | DINO-WM datasets (the `DATASET_DIR` source) are reachable |
| `sumo.dlr.de` | reachable | SUMO releases |

**Package mirrors configured** (all inside the distro, all reproducible):
apt → TUNA jammy; pip → `/etc/pip.conf` index = TUNA; conda → `~/.condarc` with
`conda-forge` via `mirrors.tuna.tsinghua.edu.cn/anaconda/cloud`.

---

## 7. Resource sizing

`.wslconfig` (`H:\E5\scripts\.wslconfig`, installed to `%USERPROFILE%\.wslconfig`):

- `memory=40GB` of 64 GB — the E5 driving WM is deliberately small
  (semantic BEV 128×128, compact predictor), and SUMO/TraCI is CPU-bound.
- `processors=16` of 24 — reserves 8 threads for Windows.
- `swap=16GB`, `autoMemoryReclaim=gradual`, `sparseVhd=true`.
- **`appendWindowsPath=false` is per-distro** (`/etc/wsl.conf`), **not** a valid
  `.wslconfig` key. WSL 2.3.24 rejects the *entire* file if you put it there —
  this was hit and fixed. Documented in the file so it is not repeated.

Verified after reload: `nproc=16`, `Mem: 39 GB total`.

---

## 8. E5 design ↔ AdaJEPA code mapping (offline verification, no execution)

Read from the pinned source at `51d8665b…`:

`planning/adajepa.py` — `AdaJEPATrainer`:

| Constructor flag | Value for E5 | Effect |
|---|---|---|
| `finetune_encoder` | `False` | **E5 §3.3 "predictor-only"** — encoder never adapted |
| `last_layer_only` | `True` | adaptation restricted to `predictor.transformer.layers[-1]` + `transformer.norm` |
| `steps` | 1 | one gradient step per MPC iteration |
| `optimizer_name` | `"adam"` | `torch.optim.Adam` recreated inside `finetune()` |

`conf/adajepa_plan_gd_maze.yaml` pins the paper setting:

```
planner.adapt.lr: 5e-4          planner.adapt.steps: 1
planner.adapt.optimizer: adam   planner.adapt.finetune_every: 1
planner.adapt.replay_buffer: recent5
planner.adapt.finetune_encoder: true      -> set False for E5 predictor-only
planner.adapt.encoder_lr: 1e-5
planner.adapt.last_layer_only: true
planner.adapt.encoder_last_layer_only: true
max_iter: 20                    n_taken_actions: 5
```

These match the E5 design document §3.3 and §7 exactly. Two consequences worth
stating early, because they are load-bearing for §20:

1. **E5-E (episodic)** maps to `AdaJEPATrainer.reset()`, which restores the
   snapshot taken at `__init__` — parameter restoration, not re-instantiation.
2. **E5-P (persistent)** reuses the model across episodes; the design requires
   *"optimizer recreated with Adam moments discarded"*. In the pinned code the
   optimizer is constructed **inside** `finetune()`, so a fresh Adam every call is
   the upstream behaviour already — E and P stay optimizer-identical for free.
   This should still be asserted by a test, not just read from source.

---

## 9. The CRLF integrity failure (root cause of the second real failure)

After the ext4 relayout, the manifest reported **every** repository as
`worktree_dirty: YES`:

```
adajepa                183 files changed, 248993 insertions(+), 248993 deletions(-)
temporal-straightening 172 files changed, 247399 insertions(+), 247399 deletions(-)
dino_wm                164 files changed, 245965 insertions(+), 245965 deletions(-)
PLDM                   135 files changed,  21231 insertions(+),  21231 deletions(-)
D-JEPA                 270 files changed,  29141 insertions(+),  29141 deletions(-)
```

**Diagnosis:** insertions exactly equal deletions, file for file. That is the
signature of a line-ending rewrite, not a content edit. The first clones were made
from Windows PowerShell, where Git for Windows defaults to `core.autocrlf=true`, so
every text file was written with CRLF although the repository blobs use LF.

**Why this matters more than it looks:** design doc §15 requires freezing the
*source tree hash*. A content hash taken over a CRLF-rewritten tree is **not** the
upstream tree hash, and a formal run could not be reproduced from it. It is also
exactly the class of silent contamination the E5 integrity protocol exists to catch
— and it would have been invisible if the manifest had only recorded the commit SHA.

**Fix** (`08-provision-sources.sh`): set `core.autocrlf=false`, `core.eol=lf`,
`core.filemode=false` globally, then re-provision every tree inside Linux. The
script no longer takes the check on trust — it hashes **every tracked file** and
compares against the blob recorded in the index (`git rev-parse HEAD:<path>` vs
`git hash-object <worktree path>`).

**Verified:** all five repositories now report `worktree_dirty: no`, and
`byte_exact: yes (every tracked file hashes to its blob)` is asserted per repo in
`integrity-manifest.txt`.

**Generalisation:** any artifact whose identity is a content hash must be
provisioned on the platform that will consume it, with line-ending translation
disabled. Cloning on Windows and copying bytes elsewhere preserves the damage.

---

## 10. DINOv2 revision pin (declared deviation)

**Problem.** `adajepa/models/dino.py:121` calls
`torch.hub.load("facebookresearch/dinov2", name)` with **no `ref`**, so it resolves
the repository's default branch at run time. That branch is no longer Python-3.9
parseable:

```
dinov2/layers/attention.py:58
    self, init_attn_std: float | None = None, ...      # PEP 604, needs >=3.10
->  TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'
```

Introduced by commit `12592a9` ("dino.txt inference code (#528)", 2025-06-11).
DINOv2's own `setup.py` still declares `REQUIRES_PYTHON = ">=3.9.0"`, while
AdaJEPA pins `python=3.9`. **Upstream packaging inconsistency, not caused here.**

**Why it matters even though the released maze checkpoints are not DINOv2-encoded.**
`adajepa/plan.py:536`, inside `load_ckpt()`, constructs a `DinoV2Encoder`
**unconditionally** — before it overwrites `result["encoder"]` with the checkpoint's
own SmallResNet. So every run through the official `plan.py` entry point hits this,
regardless of which encoder the checkpoint actually carries.

**Decision.** Pin DINOv2 to the last Python-3.9-clean revision, which is `12592a9`'s
parent:

```
b48308a394a04ccb9c4dd3a1f0a4daa1ce0579b8   2025-06-11   "Update lint.yaml (#529)"
tree hash 2bd8173b7407031c5882bcd95180019a195c2da2
```

Verified: `dinov2_vits14`, 22,056,576 params, `x_norm_patchtokens` shape
`(1, 256, 384)` at 224 px, runs on the 4090, freezable for predictor-only adaptation.

**No upstream file is modified.** The pin is realised by placing the checkout where
`torch.hub` looks (`$TORCH_HOME/hub/facebookresearch_dinov2_main`); hub skips
downloading when that directory exists. This keeps §15's source tree hash valid —
patching `dino.py` or `plan.py` would have invalidated it.

**Residual, not eliminable.** The released AdaJEPA checkpoints hide the encoder
(`.gitignore` excludes `data/` and `checkpoints/`), so **the revision the authors
actually used cannot be recovered**. This is a declared deviation, not a silent
substitution, and it should be stated wherever encoder provenance matters.

**Trap worth recording.** `torch.hub` reads `TORCH_HOME` at **import** time. Setting
it after `import torch` silently sends hub to `~/.cache`, where it downloads the
broken default branch. This was hit once and cost a debug cycle.

---

## 11. Not done, and deliberately so

- **No formal E5 run.** The design document's own §21 step 17 ends at
  `WAITING_FOR_USER_OPTIMIZATION`; §20 lists the gates. Nothing here authorises
  scientific execution.
- **No E1–E4 changes.** Read-only, per the document's constraint line.
- **`writing_authorized=false` untouched.**
- **No fourth main method**, no algorithm novelty claimed.
- **DINOv2 weights not yet fetched** — `torch.hub.load("facebookresearch/dinov2")`
  needs `github.com` at runtime, which is blocked for HTTPS fetches. The fix is to
  pre-seed the torch hub cache or switch `models/dino.py` to a local checkpoint
  loaded from `hf-mirror.com`. Tracked in `BLOCKERS.md`.
