"""E3 delivery readiness: what exists, what is still owed, and what blocks it.

The delivery contract lists the artifacts each experiment must produce. This indexes
them per extension, distinguishes "present" from "owed", and — the useful part —
attributes each owed artifact to a cause, so a missing file is never mistaken for a
forgotten one or for a passing check.

It is regenerable: run it again after the matrix advances and the counts move.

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
OUT = EXT / "results" / "formal_matrix"

#: (relative path, produced by, blocking condition)
EXPECTED: Tuple[Tuple[str, str, str], ...] = (
    ("freeze_verification.json", "scripts/run_formal.py", "run start"),
    ("formal_panel_gate.json", "scripts/run_formal.py", "run start"),
    ("audit_in_flight.json", "scripts/audit_run_in_flight.py", "run in flight"),
    ("throughput_accounting.json", "measured while the run advances", "unit 1 training"),
    ("units/<order>_seed<seed>.json", "scripts/run_formal.py", "each unit's evaluation"),
    ("units/<order>_seed<seed>.csv", "scripts/run_formal.py", "each unit's evaluation"),
    ("checkpoints/<unit>/<label>.npz", "scripts/run_formal.py", "each unit's training"),
    ("raw_predictions/<unit>/*.npz", "scripts/run_formal.py", "each unit's evaluation"),
    ("tables/stage_city_ade_fde.csv", "scripts/run_formal.py", "all units"),
    ("tables/forgetting.csv", "scripts/run_formal.py", "all units"),
    ("reports/formal_report.json", "scripts/run_formal.py", "all units"),
    ("reports/primary_contrast.json", "scripts/run_formal.py", "all units"),
    ("reports/resource_report.json", "scripts/run_formal.py", "all units"),
    ("completion_manifest.json", "scripts/run_formal.py", "all units"),
    ("artifact_hashes.json", "scripts/run_formal.py", "all units"),
    ("run_attempt_index.json", "scripts/run_formal.py", "all units"),
    ("reports/independent_recomputation.json", "scripts/recompute_formal.py", "formal report"),
    ("PACKAGE_VALIDATION_FORMAL.json", "scripts/validate_package.py", "all of them"),
    # make_figures.py writes this next to the report it derives from; the index used to
    # look for it at the root, which reported a finished delivery as "owed".
    ("reports/tables_and_figures.json", "scripts/make_figures.py", "formal report"),
    # The runtime source-identity record is an operational artifact of the run, not a
    # result; listing it stops the index from calling it unexpected.
    ("source_identity.json", "scripts/run_formal_with_identity.py", "run start"),
    ("figures/fig1_stage_city_ade.png", "scripts/make_figures.py", "formal report"),
    ("figures/fig2_retention_vs_adaptation.png", "scripts/make_figures.py", "formal report"),
    ("figures/fig3_return_curve.png", "scripts/make_figures.py", "formal report"),
    ("../RESULTS_FORMAL.md", "written by hand from the records", "all units"),
    ("../EXPERIMENT_HANDOFF_FORMAL.md", "written by hand from the records", "all units"),
)

GLOBS: Dict[str, str] = {
    "units/<order>_seed<seed>.json": "units/*.json",
    "units/<order>_seed<seed>.csv": "units/*.csv",
    "checkpoints/<unit>/<label>.npz": "checkpoints/**/*.npz",
    "raw_predictions/<unit>/*.npz": "raw_predictions/**/*.npz",
}


def status(rel: str) -> Dict[str, Any]:
    if rel in GLOBS:
        hits = sorted(OUT.glob(GLOBS[rel]))
        hits = [h for h in hits if not h.name.endswith(".FAILED.json")]
        return {"present": len(hits) > 0, "count": len(hits),
                "examples": [str(h.relative_to(OUT)) for h in hits[:3]]}
    path = (OUT / rel).resolve()
    if path.exists():
        return {"present": True, "count": 1, "bytes": path.stat().st_size}
    return {"present": False, "count": 0}


def main() -> int:
    rows: List[Dict[str, Any]] = []
    for rel, producer, blocker in EXPECTED:
        st = status(rel)
        rows.append({"artifact": rel, "produced_by": producer,
                     "blocked_by": blocker, **st})
    present = [r for r in rows if r["present"]]
    owed = [r for r in rows if not r["present"]]

    # unit-level progress
    units = sorted((OUT / "units").glob("*.json")) if (OUT / "units").exists() else []
    units = [u for u in units if not u.name.endswith(".FAILED.json")]
    remaining_unit_blocker = None
    if owed:
        remaining_unit_blocker = sorted({r["blocked_by"] for r in owed})

    # Anything on disk that the index does not know about is reported rather than
    # ignored: an untracked artifact is exactly how a check quietly stops covering
    # what it claims to cover.
    expected_names = {r["artifact"].split("/")[-1] for r in rows}
    unexpected: List[str] = []
    for path in sorted(OUT.rglob("*")):
        if not path.is_file():
            continue
        # Normalise to forward slashes before any prefix test: this file's own expected
        # paths are written with "/", while pathlib on Windows yields "\\", so every
        # prefix check silently failed and all unit/checkpoint artifacts were reported
        # as unexpected. A separator mismatch turning a filter into a no-op is exactly
        # the failure this index exists to catch.
        rel = path.relative_to(OUT).as_posix()
        name = path.name
        if name in expected_names or name.endswith(".tmp"):
            continue
        if name == "run.log" or name == "run.pid" or name == "PLUMBING_SMOKE.json":
            continue
        if name == "PACKAGE_VALIDATION_FORMAL.json":
            continue  # produced by validate_package.py, tracked below by inspection
        if name == "delivery_status.json":
            continue  # this index's own output
        if rel.startswith(("checkpoints/", "raw_predictions/", "units/", "figures/",
                           "tables/", "reports/")):
            continue
        unexpected.append(rel)

    payload = {
        "artifact": "E3 delivery readiness index",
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
            "units_expected": 10,
            "blocked_by": remaining_unit_blocker,
            "package_validation_present": (OUT / "PACKAGE_VALIDATION_FORMAL.json").exists(),
            "unexpected_artifacts": unexpected,
        },
        "artifacts": rows,
        "reading": (
            "An owed artifact is not a failure: most are produced by the run at unit "
            "boundaries or after the last unit. What matters is that each owed item is "
            "attributed to a cause, so a missing file cannot be mistaken for a passing "
            "check. Regenerate this index after the matrix advances."
        ),
    }
    path = OUT / "delivery_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print("owed:", [r["artifact"] for r in owed])
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
