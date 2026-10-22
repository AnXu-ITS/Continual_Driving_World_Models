# Correction 2 — what `R_N_pred` actually is

**The error.** `E5_FINAL_HANDOFF.md` described `R_N_pred` as "the return-block latent-prediction
error". That is wrong. The phrase "return-block" belongs to a *different* quantity.

## Evidence, from the execution source

`05_Source_Code/Analysis_Scripts/103-formal-runner.py` (archived as `103-formal-runner.py`)
records six panel evaluations per cell and then defines the four quantities explicitly:

```python
rec["R_N_pred"]      = pN1 - pN0      # PRIMARY (post-S retention, pre-N_return)
rec["R_N_geo"]       = gN1 - gN0
rec["transfer_S_pred"] = pS1 - pS0
rec["return_N_pred"] = pN2 - pN1
```

with the panel values stored as:

```python
"N_before": pN0, "N_after_S": pN1, "N_after_R": pN2,
"S_before": pS0, "S_after_S": pS1, "S_after_R": pS2,
"geo_N_before": gN0, "geo_N_after_S": gN1, "geo_N_after_R": gN2,
"geo_S_before": gS0, "geo_S_after_S": gS1, "geo_S_after_R": gS2,
```

The independent recomputation uses exactly the same definitions
(`105-independent-recompute.py`):

```python
r_n_pred = a["N_after_S"] - a["N_before"]
r_n_geo  = a["geo_N_after_S"] - a["geo_N_before"]
transfer = a["S_after_S"] - a["S_before"]
ret      = a["N_after_R"] - a["N_after_S"]
```

## The four quantities, correctly stated

Let `pN0`, `pN1`, `pN2` be the error of the **fixed N audit panel** measured at three points:
before the S block, after the S block, and after the N_return block.

| Quantity | Formula | Meaning |
|---|---|---|
| **`R_N_pred`** | **`pN1 − pN0`** | **PRIMARY.** Change in N-panel error across the S block, measured **before** N_return — i.e. *post-S retention*, the persistence of an S-induced change carried back into the base condition. |
| `return_N_pred` | `pN2 − pN1` | **A different quantity**: change in N-panel error across the N_return block itself. |
| `transfer_S_pred` | `pS1 − pS0` | Change measured on the **S** panel across the S block. |
| `R_N_geo` | `gN1 − gN0` | The same contrast as `R_N_pred` but on the **geometric** readout panel. |

The audit panel is **fixed**, not re-drawn: `103-formal-runner.py` states "PRIMARY metric :
R_N_pred on the fixed N audit panel, paired at bundle level", collects the panels once per
process from fixed seeds (`panel_N = collect("N", 4, seed0=90000, ...)`,
`panel_S = collect("S", 4, seed0=91000, ...)`), and evaluates the same panels repeatedly.

## Why the distinction matters for writing

- **Do not** call `R_N_pred` a "return-block" error. The return block has its **own** quantity,
  `return_N_pred`, whose result is different: P−E mean **−0.001951**,
  interval **[−0.005249, +0.001142]**, signs **+8 / −15**.
- The primary endpoint is a **retention-before-return** contrast. Describing it as a
  return-block result would conflate two recorded quantities with opposite point-estimate
  signs (+0.003917 vs −0.001951) and would be a factual error about which number was measured.
- The primary result is unchanged by this correction:
  **P−E mean +0.0039173884003463645, bootstrap 95% [−0.00043289394183691754,
  +0.008394304637761744], per-bundle +15 / −8, direction undetermined.**

## Scope

- Correction to the **handoff prose only**. No artefact was modified; all 69 cell JSONs and
  `independent_recomputation.json` retain their recorded hashes.
- Established by reading the existing execution and recomputation sources. **No new experiment.**
