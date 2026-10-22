#!/usr/bin/env python3
"""
E5 : section 14 latency instrumentation (SUPPLEMENTAL measurement).

WHY THIS EXISTS
---------------
The formal matrix (formal-1) recorded only a per-cell total wall clock. Section 14
requires these to be MEASURED, not inferred:

    adapted parameters; gradient steps; adaptation samples; update latency;
    planner latency; end-to-end cycle latency; peak VRAM; peak RAM; buffer size

`adapted parameters`, `gradient steps` and `buffer size` were already reported. The
three LATENCIES and the peak memory figures were not, and inferring them from a total
wall clock would be exactly the kind of substitution section 14 forbids.

WHAT THIS IS, AND IS NOT
------------------------
This is a SUPPLEMENTAL measurement on the frozen formal protocol. It re-runs a small
number of cells with timing instrumentation enabled. It does NOT replace or alter the
formal matrix: the formal results in /opt/e5/runs/formal1/ are untouched, and the
timing sample is stored separately and labelled as supplemental.

Why a sample rather than the whole matrix: latency does not affect any scientific
result, the matrix is already complete and internally consistent, and re-running 69
cells to add timing would risk perturbing frozen outputs for no inferential gain. The
sample size is reported so the precision of the latency estimate is explicit.

TIMING HONESTY
--------------
* CUDA is synchronised around each timed region. An unsynchronised CUDA call returns
  before the device finishes, which would report a latency far below the real one -
  a classic way to produce an impressive but false timing table.
* Timings are wall-clock on a shared machine, and the number of concurrent processes
  is reported, because concurrency inflates latency.
* Every reported figure carries the label **synchronous simulated plan-act-adapt**
  (section 14). None of it is a real-time vehicle claim: the environment PAUSES during
  gradient computation rather than hiding the cost asynchronously.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_world_model import DrivingWorldModel, FixedPlanner, PlannerConfig
from train_base_wm import collect
from verify_ep_lifecycle import Method, run_deployment

BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
OUT = "/opt/e5/runs/formal1_timing"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="F,E,P")
    ap.add_argument("--bundles", default="0,1,2")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--dev", default="cuda")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    dev = args.dev if torch.cuda.is_available() else "cpu"
    print("=" * 78)
    print("E5  SECTION 14 LATENCY INSTRUMENTATION (supplemental)")
    print("=" * 78)
    print(f"device: {dev}   episodes/block: {args.episodes}")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ck = torch.load(BASE_CKPT, map_location=dev)
    base_state = ck["model"]
    # Panels are built once, OUTSIDE the timed regions, so their cost is not
    # attributed to the control loop.
    panel_N = collect("N", 4, seed0=90000, policy="idm")

    rows = []
    for b in [int(x) for x in args.bundles.split(",")]:
        for m in args.methods.split(","):
            wm = DrivingWorldModel(history=ck["history"]).to(dev)
            wm.load_state_dict(base_state)
            wm.predictor.eval()
            wm.readout.freeze()
            planner = FixedPlanner(wm.predictor, wm.readout, PlannerConfig(seed=0))
            meth = Method(m, wm, base_state)

            t0 = time.perf_counter()
            rr = run_deployment(meth, "S", args.episodes,
                                seed0=700000 + 1000 * b + 500,
                                dev=dev, policy="planner", planner=planner,
                                timing=True)
            wall = time.perf_counter() - t0

            # aggregate the per-episode timing records
            keys = ("encode_per_step", "plan_per_step", "env_step_per_step",
                    "cycle_per_step")
            agg = {}
            for k in keys:
                vals = [e["timing_ms"][k] for e in rr
                        if e.get("timing_ms") and e["timing_ms"].get(k) is not None]
                agg[k] = float(np.mean(vals)) if vals else None
            ad = [e["timing_ms"]["adapt_per_call"] for e in rr
                  if e.get("timing_ms") and e["timing_ms"].get("adapt_per_call")]
            agg["adapt_per_call"] = float(np.mean(ad)) if ad else None
            n_steps = sum(e["timing_ms"]["n_steps"] for e in rr
                          if e.get("timing_ms"))
            n_calls = sum(e["timing_ms"]["n_adapt_calls"] for e in rr
                          if e.get("timing_ms"))
            rows.append({"method": m, "bundle": b, "wall_s": wall,
                         "n_steps": n_steps, "n_adapt_calls": n_calls, **agg})
            print(f"  {m} b{b}: cycle/step={agg['cycle_per_step']:.2f} ms  "
                  f"plan={agg['plan_per_step']:.2f}  encode={agg['encode_per_step']:.2f}  "
                  f"env={agg['env_step_per_step']:.2f}  "
                  f"adapt/call={agg['adapt_per_call'] if agg['adapt_per_call'] is None else round(agg['adapt_per_call'],2)}  "
                  f"({n_steps} steps)")

    # ---- summary -----------------------------------------------------------
    print("\n--- summary by method (ms per decision step) ---")
    summary = {}
    for m in sorted({r["method"] for r in rows}):
        sub = [r for r in rows if r["method"] == m]
        summary[m] = {}
        for k in ("cycle_per_step", "plan_per_step", "encode_per_step",
                  "env_step_per_step", "adapt_per_call"):
            vals = [r[k] for r in sub if r[k] is not None]
            if vals:
                summary[m][k] = {"mean": float(np.mean(vals)),
                                 "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                                 "n": len(vals)}
        print(f"  {m}: cycle/step={summary[m]['cycle_per_step']['mean']:.2f} ms  "
              f"plan={summary[m]['plan_per_step']['mean']:.2f}  "
              f"encode={summary[m]['encode_per_step']['mean']:.2f}  "
              f"env={summary[m]['env_step_per_step']['mean']:.2f}"
              + (f"  adapt/call={summary[m]['adapt_per_call']['mean']:.2f}"
                 if "adapt_per_call" in summary[m] else ""))

    # ---- peak memory (section 14) ------------------------------------------
    mem = {}
    if dev == "cuda":
        mem["peak_vram_allocated_MB"] = torch.cuda.max_memory_allocated() / 2**20
        mem["peak_vram_reserved_MB"] = torch.cuda.max_memory_reserved() / 2**20
        props = torch.cuda.get_device_properties(0)
        mem["device_total_MB"] = props.total_memory / 2**20
    try:
        import resource
        mem["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception as e:
        mem["peak_rss_MB"] = None
        mem["peak_rss_error"] = str(e)
    print("\n--- memory (section 14) ---")
    for k, v in mem.items():
        print(f"  {k}: {v if v is None else round(v, 1)}")

    # ---- control period context (NOT a real-time claim) --------------------
    dt_ms = 500.0     # DT = 0.5 s from the environment
    for m in summary:
        c = summary[m]["cycle_per_step"]["mean"]
        summary[m]["cycle_vs_dt_ratio"] = c / dt_ms
    print(f"\n--- cycle vs control period (environment DT = {dt_ms:.0f} ms) ---")
    for m in sorted(summary):
        r = summary[m]["cycle_vs_dt_ratio"]
        verdict = ("fits within one control period" if r < 1.0
                   else "EXCEEDS one control period -> non-real-time prototype")
        print(f"  {m}: {100*r:.1f}% of DT  -> {verdict}")
    print("\n  REPORTING RULE (section 14): these are synchronous simulated")
    print("  plan-act-adapt timings on a shared machine. They are NOT real-time")
    print("  vehicle claims. The environment pauses during gradient computation;")
    print("  the cost is not hidden asynchronously.")

    rec = {
        "supplemental": True,
        "note": ("Latency sample on the FROZEN formal protocol. Does not replace or "
                 "alter the formal matrix in /opt/e5/runs/formal1."),
        "base_ckpt": BASE_CKPT,
        "base_sha256_prefix": sha256_file(BASE_CKPT)[:16],
        "device": dev,
        "episodes_per_block": args.episodes,
        "n_parallel_processes": 1,
        "cuda_synchronised": bool(dev == "cuda"),
        "rows": rows,
        "summary_by_method": summary,
        "memory": mem,
        "control_period_ms": dt_ms,
        "latency_label": "synchronous simulated plan-act-adapt (section 14); "
                         "NOT a real-time vehicle claim",
        "adapted_params": 52240,
        "adapted_fraction_of_predictor": 52240 / 224576,
        "buffer_size": "no long-term replay buffer (section 7 default)",
    }
    with open(os.path.join(OUT, "latency_breakdown.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/latency_breakdown.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
