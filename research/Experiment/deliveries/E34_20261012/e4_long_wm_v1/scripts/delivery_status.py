"""E4 delivery readiness: what exists, what is still owed, and what blocks it.

Same purpose as the E3 index: list the artifacts the delivery contract expects,
distinguish present from owed, and attribute every owed item to a cause so a missing
file cannot be mistaken for a passing check.  It also reports anything on disk the
index does not know about, and — specific to this experiment — whether the
mechanism-B analysis role is visible in the behavioural artifacts that exist so far.

Usage::

    python scripts/delivery_status.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

EXT = Path(__file__).resolve().parents[1]
if str(EXT) not in sys.path:
    sys.path.insert(0, str(EXT))

OUT = EXT / "results" / "formal_matrix"

EXPECTED: Tuple[Tuple[str, str, str], ...] = (
    ("freeze_verification.json", "scripts/run_formal.py", "run start"),
    ("units/<unit>.json", "scripts/run_formal.py", "each chain"),
    ("checkpoints/<unit>/age<k>.pt", "scripts/run_formal.py", "each chain"),
    ("history_eval.json", "scripts/run_formal.py", "each chain"),
    ("behavior_eval.json", "scripts/run_formal.py", "each chain"),
    ("probe_seed_<seed>.json", "scripts/run_formal.py", "each seed's probe matrix"),
    ("probe_stats_seed_<seed>.json", "scripts/run_formal.py", "each seed's probe matrix"),
    ("reports/formal_report.json", "scripts/run_formal.py", "all chains and probes"),
    ("reports/probe_statistics.json", "scripts/run_formal.py", "all chains and probes"),
    ("reports/primary_summary.json", "scripts/run_formal.py", "all chains and probes"),
    ("reports/resource_report.json", "scripts/run_formal.py", "all chains and probes"),
    ("completion_manifest.json", "scripts/run_formal.py", "all chains and probes"),
    ("artifact_hashes.json", "scripts/run_formal.py", "all chains and probes"),
    ("run_attempt_index.json", "scripts/run_formal.py", "all chains and probes"),
    ("reports/independent_recomputation.json", "scripts/recompute_formal.py", "formal report"),
    ("PACKAGE_VALIDATION_FORMAL.json", "scripts/validate_package.py", "all of the above"),
    ("tables_and_figures.json", "scripts/make_figures.py", "formal report"),
    ("tables/history_e_gap.csv", "scripts/make_figures.py", "history rows"),
    ("tables/probe_curves.csv", "scripts/make_figures.py", "probe rows"),
    ("tables/probe_aulc_decomposition.csv", "scripts/make_figures.py", "probe rows"),
    ("tables/closed_loop_behavior.csv", "scripts/make_figures.py", "behaviour rows"),
    ("tables/stationary_control.csv", "scripts/make_figures.py", "A20 rows"),
    ("tables/cost_accounting.csv", "scripts/make_figures.py", "formal report"),
    ("figures/fig1_history_e_gap_per_mechanism.png", "scripts/make_figures.py", "history rows"),
    ("figures/fig2_probe_curves.png", "scripts/make_figures.py", "probe rows"),
    ("figures/fig3_probe_aulc_decomposition.png", "scripts/make_figures.py", "probe rows"),
    ("figures/fig4_closed_loop_behavior.png", "scripts/make_figures.py", "behaviour rows"),
    ("figures/fig5_stationary_control.png", "scripts/make_figures.py", "A20 rows"),
    ("figures/fig6_cost_accounting.png", "scripts/make_figures.py", "formal report"),
    ("../RESULTS_FORMAL.md", "written by hand from the records", "all chains"),
    ("../EXPERIMENT_HANDOFF_FORMAL.md", "written by hand from the records", "all chains"),
)

GLOBS: Dict[str, str] = {
    "units/<unit>.json": "units/*.json",
    "checkpoints/<unit>/age<k>.pt": "checkpoints/**/age*.pt",
    "probe_seed_<seed>.json": "probe_seed_*.json",
    "probe_stats_seed_<seed>.json": "probe_stats_seed_*.json",
}


def status(rel: str) -> Dict[str, Any]:
    if rel in GLOBS:
        hits = [h for h in sorted(OUT.glob(GLOBS[rel]))
                if not h.name.endswith(".FAILED.json")]
        return {"present": len(hits) > 0, "count": len(hits),
                "examples": [h.name for h in hits[:3]]}
    path = (OUT / rel).resolve()
    if path.exists():
        return {"present": True, "count": 1, "bytes": path.stat().st_size}
    return {"present": False, "count": 0}


def role_check() -> Dict[str, Any]:
    """Is the mechanism-B analysis role visible in whatever behaviour rows exist?"""
    path = OUT / "behavior_eval.json"
    if not path.exists():
        return {"available": False}
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}
    if not rows:
        return {"available": False, "rows": 0}
    declared = sorted({tuple(r.get("primary_pooled_mechanisms") or []) for r in rows})
    return {
        "available": True,
        "rows": len(rows),
        "primary_pooled_mechanisms_declared": [list(d) for d in declared],
        "mechanism_B_inside_primary_pool": any("B" in (d or []) for d in declared),
        "rows_missing_per_mechanism_denominators": sum(
            1 for r in rows
            if not all(m in (r.get("per_mechanism") or {}) for m in ("A", "B", "C", "D"))),
    }


def main() -> int:
    rows: List[Dict[str, Any]] = []
    for rel, producer, blocker in EXPECTED:
        rows.append({"artifact": rel, "produced_by": producer, "blocked_by": blocker,
                     **status(rel)})
    present = [r for r in rows if r["present"]]
    owed = [r for r in rows if not r["present"]]
    units = [u for u in sorted((OUT / "units").glob("*.json"))
             if not u.name.endswith(".FAILED.json")] if (OUT / "units").exists() else []
    failed = sorted((OUT / "units").glob("*.FAILED.json")) if (OUT / "units").exists() else []

    expected_names = {r["artifact"].split("/")[-1] for r in rows}
    unexpected: List[str] = []
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        # Normalise to forward slashes first: the expected paths in this file use /,
        # while pathlib on Windows yields \, which turned every prefix filter into a
        # no-op and reported the run's own artifacts as unexpected.
        rel = path.relative_to(OUT).as_posix()
        if path.name in expected_names or path.name in ("run.log", "run.pid",
                                                        "PLUMBING_SMOKE.json",
                                                        "PACKAGE_VALIDATION_FORMAL.json",
                                                        "delivery_status.json"):
            continue
        if rel.startswith(("checkpoints/", "probe_seed_", "probe_stats_seed_")):
            continue
        unexpected.append(rel)

    payload = {
        "artifact": "E4 delivery readiness index",
        # An operational index, not an experimental result: the freeze protocol's
        # no-exposure scan reads "phase": "formal" as a leaked result.
        "phase": "formal_operational",
        "not_a_result": True,
        "writing_authorized": False,
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "out_dir": str(OUT),
        "summary": {
            "expected_artifacts": len(rows),
            "present": len(present),
            "owed": len(owed),
            "units_completed": len(units),
            "units_expected": 15,
            "failed_unit_records": [f.name for f in failed],
            "blocked_by": sorted({r["blocked_by"] for r in owed}) if owed else [],
            "package_validation_present": (OUT / "PACKAGE_VALIDATION_FORMAL.json").exists(),
            "unexpected_artifacts": unexpected,
        },
        "analysis_role_check": role_check(),
        "artifacts": rows,
        "reading": (
            "15 units = 5 seeds x {O1, O2, A20}. An owed artifact is not a failure: most "
            "are produced at chain boundaries or after the last chain. The role check is "
            "the one item that must never be merely 'owed': if behaviour rows exist, B must "
            "not be inside the primary pooled number."
        ),
    }
    path = OUT / "delivery_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print("role check:", json.dumps(payload["analysis_role_check"], ensure_ascii=False))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
