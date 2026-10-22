"""E4 package acceptance: verify the formal delivery is complete and consistent.

An exit code of 0 from the driver is explicitly not acceptance.  This validates the
artifacts themselves, including the two analysis-role rules this experiment was
re-frozen over:

* the closed-loop behavioural panel must carry **per-mechanism denominators**, and
* mechanism **B must never appear inside the primary pooled number**
  (freeze revision 4).

Usage::

    python scripts/validate_package.py --out results/formal_matrix
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MECHANISMS = ("A", "B", "C", "D")
PRIMARY_BEHAVIORAL = ("A", "C", "D")

REQUIRED = (
    "freeze_verification.json",
    "completion_manifest.json",
    "artifact_hashes.json",
    "run_attempt_index.json",
    "history_eval.json",
    "behavior_eval.json",
    "reports/formal_report.json",
    "reports/probe_statistics.json",
    "reports/primary_summary.json",
    "reports/resource_report.json",
    "tables/history_e_gap.csv",
    "tables/probe_curves.csv",
    "tables/probe_aulc_decomposition.csv",
    "tables/closed_loop_behavior.csv",
    "figures/fig1_history_e_gap_per_mechanism.png",
    "figures/fig2_probe_curves.png",
    "figures/fig3_probe_aulc_decomposition.png",
    "figures/fig4_closed_loop_behavior.png",
)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _nonempty(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _classify(out: Path, rel: str) -> str:
    """"missing" vs "empty" are different findings, so they are reported apart."""
    path = out / rel
    if not path.exists():
        return "missing"
    return "empty" if path.stat().st_size == 0 else "ok"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E4 delivery package validation")
    ap.add_argument("--out", default=str(ROOT / "results" / "formal_matrix"))
    args = ap.parse_args(argv)
    out = Path(args.out)

    problems: List[str] = []
    notes: List[str] = []
    checks: Dict[str, Any] = {}

    missing = [rel for rel in REQUIRED if _classify(out, rel) == "missing"]
    empty = [rel for rel in REQUIRED if _classify(out, rel) == "empty"]
    checks["deliverables"] = {"required": list(REQUIRED), "missing": missing,
                              "empty": empty}
    problems.extend(f"missing deliverable: {rel}" for rel in missing)
    problems.extend(f"deliverable present but empty: {rel}" for rel in empty)

    report = _read_json(out / "reports" / "formal_report.json")
    checks["formal_report_present"] = report is not None
    if report is None:
        problems.append("no formal report: the matrix has not completed")

    # ---- units: 20 blocks each, four updating arms, stationarity control ----
    units = sorted((out / "units").glob("*.json"))
    failed = sorted((out / "units").glob("*.FAILED.json"))
    unit_summary: Dict[str, Any] = {}
    for path in units:
        if path.name.endswith(".FAILED.json"):
            continue
        blob = _read_json(path) or {}
        unit_summary[path.stem] = {
            "n_blocks": blob.get("n_blocks"),
            "transitions_per_block": blob.get("transitions_per_block"),
            "updates_per_method": blob.get("updates_per_method"),
            "frozen_never_changed": blob.get("frozen_never_changed"),
            "checkpoint_ages": blob.get("checkpoint_ages"),
        }
    checks["units"] = unit_summary
    checks["failed_units"] = [p.name for p in failed]
    if not unit_summary:
        problems.append("no completed unit records")
    expected_units = int((report or {}).get("seeds", []) and len((report or {})["seeds"]) or 0) * 3
    if unit_summary and expected_units and len(unit_summary) != expected_units:
        notes.append(f"{len(unit_summary)} units recorded, {expected_units} expected "
                     f"(seeds x {{O1, O2, A20}})")
    for name, info in unit_summary.items():
        if info.get("frozen_never_changed") is False:
            problems.append(f"{name}: the Frozen arm changed")

    ckpts = sorted((out / "checkpoints").rglob("age*.pt"))
    checks["checkpoint_files"] = len(ckpts)
    if not ckpts:
        problems.append("no learner checkpoints found")

    # ---- analysis-role assertions (the reason for revision 4) ----
    behavior = _read_json(out / "behavior_eval.json") or []
    checks["behavior_cells"] = len(behavior)
    b_in_primary = [r for r in behavior
                    if "B" in (r.get("primary_pooled_mechanisms") or [])]
    missing_denoms = [r for r in behavior
                      if not all(m in (r.get("per_mechanism") or {}) for m in MECHANISMS)]
    checks["mechanism_B_inside_primary_pool"] = bool(b_in_primary)
    checks["cells_missing_per_mechanism_denominators"] = len(missing_denoms)
    checks["primary_pool_mechanisms_declared"] = sorted(
        {tuple(r.get("primary_pooled_mechanisms") or []) for r in behavior})
    if b_in_primary:
        problems.append("mechanism B appears inside the primary pooled behavioural metric")
    if behavior and missing_denoms:
        problems.append(f"{len(missing_denoms)} behavioural cells lack per-mechanism "
                        f"denominators")
    if behavior and sorted({tuple(r.get("primary_pooled_mechanisms") or [])
                            for r in behavior}) != [tuple(PRIMARY_BEHAVIORAL)]:
        problems.append("the primary pooled behavioural panel is not exactly A/C/D")
    if not behavior:
        notes.append("no closed-loop behavioural rows yet")

    history = _read_json(out / "history_eval.json") or []
    no_per_mechanism = [r for r in history
                        if not all(m in (r.get("per_mechanism") or {}) for m in MECHANISMS)]
    checks["history_cells"] = len(history)
    checks["history_cells_missing_per_mechanism"] = len(no_per_mechanism)
    if no_per_mechanism:
        problems.append("history E_gap rows are missing the per-mechanism decomposition")

    # ---- probe grid ----
    stats = _read_json(out / "reports" / "probe_statistics.json") or {}
    curves = stats.get("curves") or []
    checks["probe_curves"] = len(curves)
    off_grid = [c for c in curves if not c.get("grid_matches_frozen", True)]
    checks["probe_curves_off_the_frozen_grid"] = len(off_grid)
    if off_grid:
        problems.append(f"{len(off_grid)} probe curves do not sit on the frozen update grid")

    # ---- recomputation and freeze ----
    recompute = _read_json(out / "reports" / "independent_recomputation.json")
    checks["independent_recomputation_present"] = recompute is not None
    if recompute is None:
        notes.append("independent recomputation has not been run yet")
    else:
        checks["independent_recomputation_verdict"] = recompute.get("verdict")
        if recompute.get("verdict") != "PASS":
            problems.append("independent recomputation did not pass")
        checks["recompute_mechanism_B_inside_primary_pool"] = (
            recompute.get("behavior") or {}).get("mechanism_B_inside_primary_pool")
        if (recompute.get("behavior") or {}).get("mechanism_B_inside_primary_pool"):
            problems.append("the recomputation found B inside the primary pooled metric")
        checks["recompute_role_assertion"] = (recompute.get("checks") or {}).get(
            "mechanism_B_inside_primary_pool")

    freeze = _read_json(out / "freeze_verification.json")
    if freeze is None:
        problems.append("freeze verification record missing")
    else:
        checks["analysis_spec_match"] = freeze.get("analysis_spec_match")
        checks["data_manifest_match"] = freeze.get("data_manifest_match")
        checks["source_tree_match"] = freeze.get("source_tree_match")
        checks["freeze_revision"] = freeze.get("freeze_revision")
        checks["runner_sha256"] = (freeze.get("runner") or {}).get("sha256")
        for key in ("analysis_spec_match", "data_manifest_match"):
            if freeze.get(key) is not True:
                problems.append(f"freeze verification failed: {key}")

    checks["writing_authorized_false"] = not bool((report or {}).get("writing_authorized"))
    if (report or {}).get("writing_authorized"):
        problems.append("the formal report has writing_authorized=true")

    verdict = "PASS" if not problems else ("INCOMPLETE" if report is None else "FAIL")
    payload = {
        "artifact": "E4 package validation",
        "phase": "formal",
        "writing_authorized": False,
        "out_dir": str(out),
        "checks": checks,
        "problems": problems,
        "notes": notes,
        "verdict": verdict,
        "acceptance_note": ("an exit code of 0 from the driver is not acceptance; this record "
                            "is what the package is judged by, including the mechanism-B "
                            "analysis-role assertion"),
    }
    path = out / "PACKAGE_VALIDATION_FORMAL.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False),
                    encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("verdict", "problems", "notes")},
                     indent=2, ensure_ascii=False))
    print("wrote", path)
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
