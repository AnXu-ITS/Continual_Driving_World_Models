# E5 Setup — Blockers and Open Risks

Recorded during environment construction on 2026-10-07.
Nothing here is a scientific result.

> ## UPDATE — later the same session: the VPN changed the picture
>
> A VPN became available during this session. Two changes were required to
> exploit it, and both are now in place:
>
> 1. **`networkingMode=mirrored`** in `.wslconfig`. The VPN client
>    (`0dcloudCore`) exposes its HTTP proxy on `127.0.0.1:17891` **only**, and
>    in the default NAT mode the guest cannot reach the host's loopback. Verified
>    under NAT: `127.0.0.1`, `172.23.16.1`, `10.255.255.254` and the LAN address
>    `192.168.10.111` all refused the connection from inside the distro. Under
>    mirrored networking the guest shares the host's interfaces, so
>    `127.0.0.1:17891` inside WSL *is* the host proxy.
> 2. **Explicit proxy configuration** for every tool
>    (`14-proxy-setup.sh` + `proxy.env`). Measured from the guest: DIRECT
>    `drive.google.com` and `huggingface.co` fail with code 000 even with the VPN
>    up, while the proxy returns 302 and 200. So the proxy is not optional.
>
> **Result: B1, B2 and B3 are all resolved.** Status per item below.
>
> The lesson worth keeping: "the network is blocked" was **not** a property of
> the machine, it was a property of the configuration at the time. It was
> recorded together with its evidence, so when the situation changed it was
> immediately clear which items to re-test rather than re-derive.

---

## ~~B1 — AdaJEPA released checkpoints unreachable (Google Drive blocked)~~ → RESOLVED

**Was: high severity. Would have hit the E5-A "Source Fidelity Check" and the
section-20 gate "source checkpoint ID/hash".** Evidence at the time:

```
HEAD https://drive.google.com                 -> timeout
HEAD https://drive.usercontent.google.com     -> timeout
HEAD https://docs.google.com                  -> timeout
```

**Now reachable through the proxy.** The folder was enumerated and every artifact
the README promises is present:

```
diversemaze_layout_shift.zip     mediummaze_dynamics_shift.zip
pushobj_shape_shift.zip          pusht_visual_shift.zip
diverse_maze.zip                 pushobj_eval.zip
```

Downloaded to `/opt/e5/data/adajepa/adajepa_release` (ext4 on the E: NVMe, not
`/mnt/*` — checkpoints are read on every adaptation step).

The E5-A source checkpoint is **`mediummaze_dynamics_shift`**. The other three
families are out of E5 scope — section 5.1 forbids adding PushT, arms, RoboTwin,
physical robots or multiple visual perturbations. Do not let their presence pull
the experiment wider.

**Remaining follow-up:** record SHA256 for every downloaded file into
`integrity-manifest.txt` section 3, which finally satisfies section 15's
"source checkpoint ID/hash" requirement.

---

## ~~B2 — DINOv2 weights unfetchable by the code's own path~~ → RESOLVED (pinned revision; real upstream bug found)

The proxy makes `github.com` and `dl.fbaipublicfiles.com` reachable, but a
**second, unrelated defect** surfaced that has nothing to do with the network:

```
models/dino.py:121   torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
dinov2/layers/attention.py:58
    self, init_attn_std: float | None = None, ...
->  TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'
```

The call passes **no `ref`**, so it resolves DINOv2's default branch at run time.
That branch moved to PEP 604 unions in commit `12592a9` ("dino.txt inference code
(#528)", 2025-06-11), which **Python 3.9 cannot parse** — while AdaJEPA pins
`python=3.9` and DINOv2's own `setup.py` still declares
`REQUIRES_PYTHON = ">=3.9.0"`. An upstream packaging inconsistency, not something
this environment caused.

**Resolution:** pinned to the last Python-3.9-clean revision, `12592a9`'s parent:

```
b48308a394a04ccb9c4dd3a1f0a4daa1ce0579b8   2025-06-11   "Update lint.yaml (#529)"
```

Verified end to end (`19-pin-dinov2.sh`):

```
LOADED dinov2_vits14  params=22,056,576  num_features=384  patch_size=14
patch tokens shape    : (1, 256, 384)   expect (1, 256, 384) for 224px ViT-S/14
on GPU (batch 2)      : (2, 256, 384) torch.float32
frozen for predictor-only adaptation: yes
RESULT: PINNED DINOv2 WORKS
```

Pin recorded at `/opt/e5/cache/torch/DINOV2-PIN.txt`, tree hash
`2bd8173b7407031c5882bcd95180019a195c2da2`.

**Cannot be fully eliminated:** the released AdaJEPA checkpoints hide the encoder
(`.gitignore` excludes `data/` and `checkpoints/`), so the exact DINOv2 revision
the authors used is **not recoverable**. This is a **declared deviation**, not a
silent substitution.

**Remaining work:** upstream calls `torch.hub.load` with no path, so it will still
resolve the broken default branch at runtime. Needs either a Hydra resolver or a
small local-path wrapper. Prefer the wrapper — it leaves upstream files untouched,
which matters for source integrity.

---

## ~~B3 — PointMaze-Medium data missing from the downloaded bundle~~ → RESOLVED

The OSF `point_maze.zip` really is the **umaze** release (2001 episodes, no medium
subset) — that finding stands.

But the AdaJEPA medium-maze Drive folder contains exactly what E5-A needs:

```
point_maze_medium_states.zip
```

matching temporal-straightening's note that medium-maze data is distributed as
**states only** and *"you will need to render them locally"*. Downloaded to
`/opt/e5/data/adajepa/adajepa_mediummaze`.

**Consequence to plan for:** E5-A needs a **local rendering step** to turn those
states into the observations PointMaze-Medium training and evaluation expect.
That is a real implementation task, not a download.

---

## B4 — `C:` is nearly full; no elevation available

**Severity: low, but plan around it.** `C:` free space moved from 36.9 GB to
**25.2 GB** over this session (WSL swap plus ordinary activity). The workflow has
no admin rights and the approval policy is `never`, so nothing may depend on a UAC
prompt — which is precisely why the WSL2-import path was chosen.

**Action:** watch `C:`. If it drops below ~10 GB, reduce `swap` in `.wslconfig`
(it lives on `C:` by default) or relocate it with `swapFile=`.

---

## B5 — `H:` is a 6 TB HDD at 86% full

**Severity: low now, real later.** 107 MB/s measured. All ML checkpoints went to
`/opt/e5/data` on the E: NVMe instead; `H:\E5` stays an archive. Two rules:

1. **Run outputs** → ext4 (`/opt/e5/runs`), then archive chosen artifacts to
   `H:\E5\archive`.
2. Never let a training loop's data path cross `/mnt/h`.

---

## B6 — WSL2 CUDA caveats

**Severity: low, but it will bite later if forgotten.**

- `/usr/lib/wsl/lib` provides `libcuda.so` but **not** `nvcc`/CUPTI. PyTorch works;
  CUDA compilation and profiler tooling do not, by default.
- **Never install a Linux NVIDIA driver inside WSL2** — it breaks passthrough.
- `libcuda.so` in WSL2 is a *stub* over `/dev/dxg`. Do not describe WSL2 timings as
  bare-metal timings; the section-14 / section-19 "non-real-time prototype" framing
  stands.

---

## B7 — Numba / llvmlite pins against Python 3.9

**Severity: low.** Upstream pins; numba is not on AdaJEPA's planning path. If pip
resolution ever conflicts, drop numba before touching the Python version.

---

## B8 — NEW: the proxy is a runtime dependency that can move

**Severity: low, but it must not fail silently.**

The VPN client picks its listening port at runtime. Every tool in the distro is
configured against a hard-coded `http://127.0.0.1:17891`. If the VPN restarts on a
different port, downloads fail with confusing TLS/connection errors rather than
anything that says "proxy".

**Mitigations in place:**

- `H:\E5\scripts\proxy.env` — single source of truth for the port, sourced by every
  download script.
- `H:\E5\scripts\12-proxy-probe.sh` — re-discovers the live port and demonstrates
  real egress through it.
- `H:\E5\scripts\14-proxy-setup.sh` — re-applies configuration everywhere.

**Recovery procedure when downloads suddenly break:**

```bash
wsl -d E5-Ubuntu2204 -- bash /mnt/h/E5/scripts/12-proxy-probe.sh   # find the port
# update E5_PROXY in H:\E5\scripts\proxy.env if it moved
wsl -d E5-Ubuntu2204 -- bash /mnt/h/E5/scripts/14-proxy-setup.sh   # re-apply
```

**NO_PROXY** is set to loopback plus RFC1918 deliberately: without it, TraCI's
localhost socket, tensorboard, jupyter and `torch.distributed` traffic would be
dragged through the VPN proxy and fail.

---

## Summary table

| ID | Blocker | Hits | Status |
|---|---|---|---|
| B1 | Google Drive unreachable | E5-A fidelity, section-15 source ckpt hash | **RESOLVED** — proxy + mirrored networking; artifacts downloaded |
| B2 | DINOv2 `torch.hub` | E5-A encoder | **RESOLVED** — pinned `b48308a3`; upstream py3.10 bug documented |
| B3 | PointMaze-Medium data | E5-A data | **RESOLVED** — `point_maze_medium_states.zip` found |
| B4 | `C:` nearly full (25.2 GB), no elevation | whole host | open, managed |
| B5 | `H:` slow + 86% full | E5-B/E5-C artifacts | open, managed by policy |
| B6 | WSL2 CUDA stubs, no nvcc | later CUDA tooling | documented |
| B7 | numba/llvmlite pins | env resolution | open, minor |
| B8 | proxy port can move | all downloads | **NEW** — `proxy.env` + probe script |

### Still genuinely open

| ID | Item | Why it matters |
|---|---|---|
| O1 | E5-A needs a **local renderer** for medium-maze states | a download is not the same as usable data |
| O2 | **DINOv2 revision used by the authors is unknowable** | encoder is excluded from the released checkpoints; declared deviation |
| O3 | JEPA-TTT full-text check (design doc section 2.4) | the document requires it before freeze; pure literature work |
| O4 | Section-15 freeze list | M0 hashes, scenario hashes, audit panels, analysis spec, stopping rule |
