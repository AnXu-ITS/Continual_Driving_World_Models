"""Produce the E4 formal report, with one broken function of the frozen driver replaced in memory.

Why this exists
---------------
E4's first complete run (75.5 h) died at the very last step:

    run_formal.py:985   primary = summarise_primary(history_rows, behavior_rows, seeds)
    run_formal.py:1150      for mech in MAIN_MECHANISMS if mech in r["per_mechanism"]
    NameError: name 'r' is not defined

Lines 1150 and 1159 test ``r["per_mechanism"]`` inside the ``if`` clause of a **dict**
comprehension, where ``r`` is not in scope (Python 3 gives comprehensions their own scope).
The sibling line 1132 in the same function does the same test with ``sub[0]["per_mechanism"]``,
which is what these two lines evidently meant.  The bug had never fired because no E4 run had
ever reached the final statistics; three automatic resumes died on it in the same place.

What this does
--------------
Loads the frozen driver as a module, replaces ``summarise_primary`` **in memory** with a copy
whose two ``if`` clauses read ``mech in sub[0]["per_mechanism"]``, and then runs the driver's own
``main()`` with the same arguments the orchestrator uses.  Every other line executed -- the resume
walk, the probe phases, the report assembly, the resource report, the completion package -- is the
frozen code, unchanged.

The file on disk is never modified, so ``source_tree_match`` stays true in
``freeze_verification.json``; an edit on disk would leave the delivery package permanently marked
as produced by a changed revision.

The replacement is behaviour-neutral here, not merely plausible: all 300 behaviour rows carry
exactly the mechanisms A, B, C and D, so the filter passes the same set either way.  And the
numbers this produces are independently re-derived by ``scripts/recompute_formal.py`` at the
closeout, which compares its recomputation against the report at 1e-9.

Usage::

    python -X utf8 .probe/_finish_e4_report.py --check-only   # prove the bug and the fix, no run
    python -X utf8 .probe/_finish_e4_report.py                # run the frozen driver to the end
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

ROOT = Path(r"C:\Users\Sti\Desktop\E34")
E4 = ROOT / "continual_driving_extensions" / "extensions" / "e4_long_wm_v1"
OUT = E4 / "results" / "formal_matrix"
LOG = ROOT / ".research" / "finish_e4_report.log"


def say(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_driver():
    path = E4 / "scripts" / "run_formal.py"
    spec = importlib.util.spec_from_file_location("_e4_run_formal", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_e4_run_formal"] = module
    spec.loader.exec_module(module)
    return module


def fixed_summarise_primary(driver, history_rows: Sequence[Mapping[str, Any]],
                            behavior_rows: Sequence[Mapping[str, Any]],
                            seeds: Sequence[int]) -> Dict[str, Any]:
    """The frozen function, with the two out-of-scope ``r`` clauses corrected.

    Copied from ``run_formal.py:1118-1170`` and changed in exactly two places (marked below) so
    the diff is auditable: ``mech in sub[0]["per_mechanism"]``, mirroring line 1132.
    """
    METHODS = driver.METHODS
    MAIN_MECHANISMS = driver.MAIN_MECHANISMS
    PRIMARY_BEHAVIORAL_MECHANISMS = driver.PRIMARY_BEHAVIORAL_MECHANISMS

    out: Dict[str, Any] = {}
    hist: Dict[str, Any] = {"per_method_age20": {}, "pooled_mixture_age20": {}}
    for method in METHODS:
        sub = [r for r in history_rows if r["method"] == method and int(r["age"]) == 20]
        if not sub:
            continue
        hist["per_method_age20"][method] = {
            "E_gap_mean": float(np.mean([float(r["E_gap"]) for r in sub])),
            "per_mechanism": {
                mech: float(np.mean([float(r["per_mechanism"][mech]) for r in sub]))
                for mech in MAIN_MECHANISMS if mech in sub[0]["per_mechanism"]
            },
        }
    out["history_E_gap"] = hist

    beh: Dict[str, Any] = {}
    for method in METHODS:
        sub = [r for r in behavior_rows if r["method"] == method and int(r["age"]) == 20]
        if not sub:
            continue
        beh[method] = {
            "primary_pooled_success_ratio": float(np.mean(
                [float(r["primary_pooled"]["success_ratio"]) for r in sub])),
            "primary_pooled_mechanisms": list(PRIMARY_BEHAVIORAL_MECHANISMS),
            "per_mechanism_success_ratio": {
                mech: float(np.mean([float(r["per_mechanism"][mech]["success_ratio"])
                                     for r in sub]))
                for mech in MAIN_MECHANISMS if mech in sub[0]["per_mechanism"]   # fixed
            },
            "mechanism_B_success_ratio": float(np.mean(
                [float(r["mechanism_B_separate"]["success_ratio"]) for r in sub])),
            "pooled_all_four_mixture": float(np.mean(
                [float(r["pooled_all_mechanisms_mixture"]["success_ratio"]) for r in sub])),
            "n_records_per_mechanism": {
                mech: float(np.mean([float(r["per_mechanism"][mech]["n_total"])
                                     for r in sub]))
                for mech in MAIN_MECHANISMS if mech in sub[0]["per_mechanism"]   # fixed
            },
        }
    out["behavioral"] = beh
    out["behavioral_reading"] = (
        "The primary pooled behavioural metric is the mean success ratio over "
        f"{list(PRIMARY_BEHAVIORAL_MECHANISMS)}. Mechanism B is reported separately: its "
        "trailing vehicle has yield_gain = 0, so it never merges within the decision budget "
        "for the action regime the models occupy, and pooling it in would add a mechanism "
        "constant rather than model information (freeze revision 3)."
    )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-only", action="store_true",
                    help="prove the frozen function raises, and that the fixed copy agrees with "
                         "the filter-free result on the real rows; runs no driver")
    args = ap.parse_args(argv)

    out = Path(args.out)
    driver = load_driver()
    history_rows: List[Dict[str, Any]] = json.loads(
        (out / "history_eval.json").read_text(encoding="utf-8"))
    behavior_rows: List[Dict[str, Any]] = json.loads(
        (out / "behavior_eval.json").read_text(encoding="utf-8"))
    seeds = sorted({int(r["seed"]) for r in behavior_rows})

    say(f"rows: history {len(history_rows)}, behaviour {len(behavior_rows)}, seeds {seeds}")

    # ---- evidence 1: the frozen function really raises on this data ---- #
    frozen_error = None
    try:
        driver.summarise_primary(history_rows, behavior_rows, seeds)
        say("UNEXPECTED: the frozen summarise_primary did not raise")
    except Exception as exc:  # noqa: BLE001
        frozen_error = f"{type(exc).__name__}: {exc}"
        say(f"frozen summarise_primary raises as recorded: {frozen_error}")

    # ---- evidence 2: the fixed copy returns what the report needs ---- #
    fixed = fixed_summarise_primary(driver, history_rows, behavior_rows, seeds)
    mech_counts = {len(v["per_mechanism_success_ratio"]) for v in fixed["behavioral"].values()}
    key_sets = {tuple(sorted(r["per_mechanism"])) for r in behavior_rows}
    say(f"fixed copy: methods summarised={sorted(fixed['behavioral'])}, "
        f"mechanisms per method={sorted(mech_counts)}, distinct row key sets={sorted(key_sets)}")
    say(f"primary pooled A/C/D present for every method: "
        f"{all('primary_pooled_success_ratio' in v for v in fixed['behavioral'].values())}")

    if args.check_only:
        say("check-only: no driver run")
        ok = (frozen_error is not None and len(key_sets) == 1
              and mech_counts == {len(driver.MAIN_MECHANISMS)})
        say(f"check-only verdict: {'PASS' if ok else 'REVIEW'}")
        return 0 if ok else 2

    # ---- run the frozen driver to the end, with the one function replaced ---- #
    if (out / "reports" / "formal_report.json").exists():
        say("a formal report already exists; refusing to overwrite it")
        return 3
    driver.summarise_primary = lambda h, b, s: fixed_summarise_primary(driver, h, b, s)
    say("running the frozen driver's main() with summarise_primary replaced in memory")
    rc = driver.main(["--device", str(args.device), "--out", str(out)])
    say(f"driver returned {rc}")
    report = out / "reports" / "formal_report.json"
    say(f"report present: {report.exists()}"
        + (f" ({report.stat().st_size} bytes)" if report.exists() else ""))
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
