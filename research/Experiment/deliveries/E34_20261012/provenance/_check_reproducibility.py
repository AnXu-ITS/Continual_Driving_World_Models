"""Read-only reproducibility spot-check for the cells that ran while the GPU was shared.

The question it answers
-----------------------
On 2026-10-08 two intervals (00:14-11:00 and ~22:00-10-09 11:00) had another project's CARLA
suite on the same GPU, which inflated those cells' *wall-clock* times.  Timings are not endpoint
metrics, but the cells produced in those windows also produced **rows** (history E_gap and the
closed-loop behavioural record).  Does the contention change the numbers?

Why it should not: those evaluations are forward passes of a trained model over panels that are
built from fixed seed material (`build_history_panel(seed, ...)`, `build_closed_loop_inits(seed,
...)`), so they do not read the clock.  Why it is worth checking anyway: memory pressure could in
principle change a library's kernel selection, and this project does not accept "should" as
evidence.

What it does: loads the frozen driver, rebuilds the panels exactly as the driver does, re-scores
the requested cells with the card idle, and compares every recorded number bit-for-bit.  It writes
only to ``.research/reproducibility_check.json`` -- the delivered package is not touched.

Usage::

    python -X utf8 .probe/_check_reproducibility.py --history            # cheap, minutes
    python -X utf8 .probe/_check_reproducibility.py --closed-loop        # one panel cell, ~40 min
    python -X utf8 .probe/_check_reproducibility.py --history --closed-loop
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Sti\Desktop\E34")
E4 = ROOT / "continual_driving_extensions" / "extensions" / "e4_long_wm_v1"
OUT = E4 / "results" / "formal_matrix"
RECORD = ROOT / ".research" / "reproducibility_check.json"
LOG = ROOT / ".research" / "reproducibility_check.log"

# cells whose rows were produced inside a shared-GPU window (from the driver log timeline)
CONTENDED = [
    ("O2", 81005, "DualMemoryInspired", 12),
    ("O2", 81005, "ReservoirCBPInspired", 12),
    ("A20", 81005, "DualMemoryInspired", 4),
    ("A20", 81005, "ReservoirCBPInspired", 12),
]
CLOSED_LOOP_TARGET = ("A20", 81005, "DualMemoryInspired", 4)   # 4 586 s while shared


def say(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_driver():
    path = E4 / "scripts" / "run_formal.py"
    spec = importlib.util.spec_from_file_location("_e4_run_formal", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_e4_run_formal"] = module
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_model(driver, order: str, seed: int, age: int, method: str, device: str):
    tag = f"{order}_{seed}"
    path = driver.checkpoint_path(OUT / "checkpoints", tag, age)
    full = driver.load_state(path, method, device)
    model = driver.build_model(driver.ModelConfig(), None).to(device)
    mover = getattr(driver, "_state_to_device", None)
    model.load_state_dict(mover(full["model"], device) if mover else full["model"])
    model.eval()
    return model, str(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--closed-loop", action="store_true")
    args = ap.parse_args(argv)
    if not args.history and not args.closed_loop:
        args.history = args.closed_loop = True

    driver = load_driver()
    defaults = driver.parse_args([])
    panel_episodes = int(defaults.panel_episodes)
    cl_inits = int(defaults.closed_loop_inits)
    cl_steps = int(defaults.closed_loop_max_steps)
    say(f"driver defaults: panel_episodes={panel_episodes} closed_loop_inits={cl_inits} "
        f"closed_loop_max_steps={cl_steps}")

    hist_rows = {(int(r["seed"]), str(r["order"]), str(r["method"]), int(r["age"])): r
                 for r in (read_json(OUT / "history_eval.json") or [])}
    beh_rows = {(int(r["seed"]), str(r["order"]), str(r["method"]), int(r["age"])): r
                for r in (read_json(OUT / "behavior_eval.json") or [])}

    results: Dict[str, Any] = {"artifact": "reproducibility spot-check", "not_a_result": True,
                               "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                               "why": "cells produced while another project shared the GPU were "
                                      "re-scored on an idle card and compared bit-for-bit",
                               "history": [], "closed_loop": []}

    seeds_needed = sorted({seed for _o, seed, _m, _a in CONTENDED})
    panels = {seed: driver.build_history_panel(seed, panel_episodes) for seed in seeds_needed}
    say("panels built: " + ", ".join(f"{s}:{len(p)} origins" for s, p in panels.items()))

    if args.history:
        for order, seed, method, age in CONTENDED:
            recorded = hist_rows.get((seed, order, method, age))
            if recorded is None:
                say(f"history ({order}_{seed} {method} age {age}): no recorded row; skipped")
                continue
            model, path = load_model(driver, order, seed, age, method, args.device)
            t0 = time.time()
            pred = driver.evaluate_prediction(model, panels[seed], args.device)
            seconds = time.time() - t0
            same = (float(pred["E_gap"]) == float(recorded["E_gap"])
                    and {k: float(v) for k, v in pred["per_mechanism"].items()}
                    == {k: float(v) for k, v in recorded["per_mechanism"].items()})
            results["history"].append({
                "cell": f"{order}_{seed}/{method}/age{age}",
                "recorded_E_gap": float(recorded["E_gap"]),
                "rescored_E_gap": float(pred["E_gap"]),
                "abs_diff": abs(float(pred["E_gap"]) - float(recorded["E_gap"])),
                "bit_identical": bool(same), "seconds": round(seconds, 1),
                "checkpoint": path,
            })
            say(f"history ({order}_{seed} {method} age {age}): recorded={recorded['E_gap']!r} "
                f"rescored={pred['E_gap']!r} identical={same} ({seconds:.1f}s)")
            del model
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    if args.closed_loop:
        order, seed, method, age = CLOSED_LOOP_TARGET
        recorded = beh_rows.get((seed, order, method, age))
        if recorded is None:
            say("closed-loop target has no recorded row; skipped")
        else:
            inits = driver.build_closed_loop_inits(seed, cl_inits)
            say(f"closed-loop inits: {sum(len(v) for v in inits.values())} "
                f"(this cell took {recorded.get('closed_loop_seconds')} s while shared)")
            model, path = load_model(driver, order, seed, age, method, args.device)
            t0 = time.time()
            beh = driver.run_closed_loop(model, inits, args.device, cl_steps,
                                         driver.ModelConfig(), int(seed), use_planner=True)
            seconds = time.time() - t0
            keys = ("per_mechanism", "primary_pooled", "pooled_all_mechanisms_mixture",
                    "mechanism_B_separate", "controller")
            diffs = {}
            for key in keys:
                diffs[key] = (json.dumps(beh.get(key), sort_keys=True)
                              == json.dumps(recorded.get(key), sort_keys=True))
            results["closed_loop"].append({
                "cell": f"{order}_{seed}/{method}/age{age}",
                "recorded_seconds": recorded.get("closed_loop_seconds"),
                "rescored_seconds": round(seconds, 1),
                "field_identical": diffs,
                "all_identical": all(diffs.values()),
                "recorded_primary_pooled": recorded.get("primary_pooled"),
                "rescored_primary_pooled": beh.get("primary_pooled"),
                "checkpoint": path,
            })
            say(f"closed-loop ({order}_{seed} {method} age {age}): fields identical={diffs} "
                f"({seconds:.1f}s)")

    hist_ok = all(r["bit_identical"] for r in results["history"]) if results["history"] else None
    cl_ok = all(r["all_identical"] for r in results["closed_loop"]) if results["closed_loop"] else None

    # Merge with the previous record instead of overwriting it: a --closed-loop run used to blank
    # the history verdict (and the reverse), which would have shipped a half-empty evidence file.
    previous = read_json(RECORD) or {}
    merged = dict(previous)
    merged.update({"artifact": results["artifact"], "not_a_result": True,
                   "at": results["at"], "why": results["why"]})
    if results["history"]:
        merged["history"] = results["history"]
    if results["closed_loop"]:
        merged["closed_loop"] = results["closed_loop"]
    merged_hist = (all(r["bit_identical"] for r in merged.get("history", []))
                   if merged.get("history") else None)
    merged_cl = (all(r["all_identical"] for r in merged.get("closed_loop", []))
                 if merged.get("closed_loop") else None)
    merged["verdict"] = {"history_bit_identical": merged_hist,
                         "closed_loop_identical": merged_cl,
                         "runs": previous.get("verdict", {}).get("runs", 0) + 1}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(merged, indent=2, ensure_ascii=False, default=str),
                      encoding="utf-8")
    say(f"verdict: {merged['verdict']}  -> {RECORD}")
    return 0 if (merged_hist is not False and merged_cl is not False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
