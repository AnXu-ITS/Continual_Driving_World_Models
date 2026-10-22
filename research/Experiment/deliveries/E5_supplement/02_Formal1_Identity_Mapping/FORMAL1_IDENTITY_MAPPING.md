# E5 formal-1 identity mapping

**Answer to the checklist's §三B.** The checklist asked for a formal-1 identity mapping and
noted that the two `FREEZE-MANIFEST.json` files identify **preformal-2** while
`integrity-manifest.txt` identifies **DEVELOPMENT**, so none of them can serve as formal-1's
machine-readable frozen identity.

**That is correct about those files.** But formal-1's identity is **not missing**: it is
recorded *inside every cell artefact*, which makes it independently verifiable per cell.

---

## 1. Identity is recorded in all 69 cells

Verified directly across every cell JSON in `results/formal1`:

| Check | Result |
|---|---|
| Cell JSONs found | **69** (= 23 bundles × 3 methods) |
| Cells recording `protocol` | **69 / 69** |
| Distinct `protocol` values | **exactly one: `"formal-1"`** |
| Cells recording `base_sha256_prefix` | **69 / 69** |
| Distinct `base_sha256_prefix` values | **exactly one: `96cc03d6a8979db4`** |
| Distinct `tag` values | **exactly one: `"formal1"`** |
| Cells missing either identity field | **0** |

A representative cell header, verbatim:

```json
{
  "tag": "formal1",
  "protocol": "formal-1",
  "method": "E",
  "bundle": 0,
  "base_ckpt": "/opt/e5/runs/bundles/bundle0/wm_base.pt",
  "base_sha256_prefix": "96cc03d6a8979db4"
}
```

## 2. The recorded identity matches the artefact on disk

| Item | Value |
|---|---|
| Shared base checkpoint | `/opt/e5/runs/bundles/bundle0/wm_base.pt` |
| Full SHA256 | `96cc03d6a8979db476bf9311be23524a4938cc9eb124ceda6991151f2071c693` |
| Recorded prefix in all 69 cells | `96cc03d6a8979db4` |
| **Agreement** | **exact match** |

## 3. The audit panels are shared, which is why only one copy matters

Both panels are **byte-identical across all five bundle directories**, proven by hashing every
copy:

| Panel | SHA256 | Copies |
|---|---|---|
| `audit_panel.npz` | `afa9d79862100ec559b4cc2ac2e7db3cd1ebdaa5d1822d92c60cf7dc562f046d` | all of bundle0–bundle4 |
| `audit_panel_S.npz` | `a555f767e3bb51a57d8e1cead204c878b4fa3c5c5b79ddfb809d4f9d568780be` | all of bundle0–bundle4 |

The runner states their status explicitly: *"FIXED audit panels, shared by every cell."* They
are rebuilt deterministically once per process from fixed seeds:

```python
panel_N = collect("N", 4, seed0=90000, policy="idm")
panel_S = collect("S", 4, seed0=91000, policy="idm")
```

**Consequence for the transfer question.** The checklist's §四3 asked for "all 23 groups' base
checkpoint and audit panel SHA256" and noted that the package contains only bundle0–4. That
framing assumes 23 distinct checkpoints. **There are not 23.** There is **one** shared base
checkpoint (with `bundle0`'s being the load-bearing one, pinned as
`BASE_CKPT` and described in-source as *"FIXED for all formal"*) and **two** shared panels.
Those three files are **already inside the main package**, at
`02_E5_v1_Formal_Results/Raw_Metrics/bundles/bundle0/`, with matching hashes.

So there is **no missing weight required for either statistical recomputation or forward
evaluation of the primary metric.** The `bundle1`–`bundle4` checkpoint copies differ from each
other (they are not the formal base and are not read by the formal runner); they are indexed in
`03_Asset_Index/asset_hash_index.json` for completeness but are not needed.

## 4. Protocol and analysis hashes

| Document | SHA256 |
|---|---|
| `FORMAL-PROTOCOL.md` | `9a66c1c20dd1a3f5eca1db21aafd2695eaf6c358ab3fa3cfc781effcd7716ea1` |
| `analysis-spec.md` | `3e7661cb9e8fc2f762c1134629f1e20553090fce88c4299d6ec1c1f6042398f2` |
| `stopping-rule.md` | `44768e707695f010aacb97b94705e887d64972bda1c589a8fcdf57ba17636dd0` |

## 5. Execution source hashes

Taken from the read-only v1 archive `05_Source_Code/E5_v1_Frozen_Source/`:

| Source file | SHA256 |
|---|---|
| `103-formal-runner.py` | `5c0b35ba9f21dd8550dd95c8bf436edebd7c4eb62ef20fbfe387196abc943f29` |
| `104-launch-formal.sh` | `d2d6178bad70169e1e4d59a40ba389aa00c6e357b3d11acc0a9bbd31e662cc70` |
| `105-independent-recompute.py` | `063b1ec83c10f606225d91fc6cad98ed2347e8cbebdbbaf7b486ecd171eae04b` |
| `110-latency-instrumentation.py` | `dcd5e73cb59c2a39728aa2304bf815d91a3018406d902d47fac08d145d89f165` |

## 6. What genuinely IS missing, stated plainly

**Historical gap, now recorded rather than back-filled.**

| Item | Status |
|---|---|
| Pre-execution source snapshot taken at formal-1 start | **DOES NOT EXIST.** The v1 source archive was created **after** the analysis (as its own archiver script `140-archive-v1-source.sh` records), so it is a post-hoc snapshot, not a pre-freeze one. |
| Formal-1 launch log | **Not preserved** as a separate artefact. The launcher `104-launch-formal.sh` is preserved, and its header identifies the run as formal-1, but no timestamped start record survives. |
| Pre-freeze identity manifest for formal-1 | **DOES NOT EXIST.** The two `FREEZE-MANIFEST.json` files are **preformal-2**; `integrity-manifest.txt` is **DEVELOPMENT**. |
| Per-cell identity | **PRESENT** in all 69 cells, and self-verifying against the checkpoint hash. |

**This is recorded as "historical gap; provenance now reconstructed from the artefacts."** No
pre-execution freeze time was invented, and the old manifests were **not** relabelled or
overwritten to manufacture consistency. The reconstruction chain is:

```
69 cell JSONs  --(protocol="formal-1", base_sha256_prefix)-->  wm_base.pt (96cc03d6a8979db4)
               --(pinned by)-->  103-formal-runner.py  (BASE_CKPT, "FIXED for all formal")
               --(launched by)--> 104-launch-formal.sh  ("E5 FORMAL MATRIX LAUNCHER (formal-1)")
```

Every link is hash-checkable from the delivered files.

## 7. Reproducing this verification

```bat
python 02_Formal1_Identity_Mapping/verify_formal1_identity.py
```

It re-reads the 69 cell JSONs from the main package and checks the protocol value, the base
prefix, and the three shared-file hashes.
