# Correction 1 — the resource table's time unit

**The error.** `E5_FINAL_HANDOFF.md` §2.6 presented the per-step cycle times as **seconds**:

> | Method | Cycle per step (s) | Ratio to the 0.5 s control period |
> | F | 22.47 | 0.0449 |
> | E | 26.60 | 0.0532 |
> | P | 25.62 | 0.0512 |

**The unit is milliseconds, not seconds.** The values are correct; the header was wrong by a
factor of 1000.

## Evidence, from the instrumentation source

`05_Source_Code/Analysis_Scripts/110-latency-instrumentation.py` (archived as
`110-latency-instrumentation.py`) reads the per-step timings from a field literally named
`timing_ms`:

```python
vals = [e["timing_ms"][k] for e in rr if e.get("timing_ms") and e["timing_ms"].get(k) is not None]
```

prints them labelled in milliseconds:

```python
print(f"  {m} b{b}: cycle/step={agg['cycle_per_step']:.2f} ms  ")
print("\n--- summary by method (ms per decision step) ---")
```

and computes the ratio against a control period it defines in milliseconds:

```python
dt_ms = 500.0     # DT = 0.5 s from the environment
c = summary[m]["cycle_per_step"]["mean"]
summary[m]["cycle_vs_dt_ratio"] = c / dt_ms
```

The ratio itself confirms the unit independently: `26.598218 / 500.0 = 0.053196` reproduces
the recorded `cycle_vs_dt_ratio` of **0.0531964** for E exactly. Had the numerator been in
seconds, the ratio would have been ~0.0532 only if the denominator were 500 **seconds**, which
contradicts the environment's `DT = 0.5 s` stated in the same comment.

## The corrected table

| Method | Cycle per step (ms) | Ratio to the 500 ms control period |
|---|---|---|
| F | **22.47** | 0.0449 |
| E | **26.60** | 0.0532 |
| P | **25.62** | 0.0512 |

**What changes scientifically: nothing except the unit.** The conclusion is unchanged and in
fact strengthened — a cycle of ~22–27 **ms** against a 500 ms control period means the loop
uses about **4.5–5.3%** of the period, rather than the nonsensical 2200–2660% implied by
reading the numbers as seconds.

## Scope and provenance

- The correction is to the **handoff document only**. `latency_breakdown.json` is unaltered
  and was already correct; only its presentation in prose was wrong.
- The original package's SHA256 records are unaffected: only prose changed, and the original
  artefact retains its recorded hash
  `4b3d026ebf3ef2fb`.
- The latency claim remains **supplemental post-formal profiling** with its recorded scope:
  three bundles, CUDA synchronised, single process, synchronous simulated plan-act-adapt —
  **not** a real-time vehicle claim.
- No new experiment was run to establish this. It is a documentation correction derived from
  the existing artefact and the existing source.
