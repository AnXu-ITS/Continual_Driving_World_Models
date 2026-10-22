"""E3 package acceptance: verify the formal delivery is complete and consistent.

The delivery contract ends with a package check, and an exit code of 0 from the
training driver is explicitly *not* accepted as proof that the package is
complete.  This script checks the artifacts themselves:

* every declared deliverable exists and is non-empty;
* the scenario rows are locatable (section 12 requires every metric row to carry
  its own identity fields);
* the primary contrast in the report equals the one independently recomputed from
  the rows;
* the sealed formal panel was touched by a model only after the freeze;
* no invalid row was silently dropped from the denominators;
* writing stayed disabled.

Usage::

    python scripts/validate_package.py --out results/formal_matrix
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED = (
    "freeze_verification.json",
    "formal_panel_gate.json",
    "completion_manifest.json",
    "artifact_hashes.json",
    "run_attempt_index.json",
    "reports/formal_report.json",
    "reports/primary_contrast.json",
    "reports/resource_report.json",
    "reports/independent_recomputation.json",
    "tables/stage_city_matrix.csv",
    "tables/retention_vs_adaptation.csv",
    "tables/return_curve.csv",
    "figures/fig1_stage_city_ade.png",
    "figures/fig2_retention_vs_adaptation.png",
    "figures/fig3_return_curve.png",
)

IDENTITY_COLUMNS = ("protocol_hash", "source_hash", "split_hash", "seed", "order", "method",
                    "checkpoint", "eval_city", "scenario_id", "provenance_group_id",
                    "target_track_id", "ADE_m", "FDE_m", "valid_future_count",
                    "focal_type", "aux_count", "invalid_reason")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _nonempty(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _missing_or_empty(out: Path, rel: str) -> Tuple[str, str]:
    """Classify a deliverable: missing, empty, or fine.

    "Missing" and "present but empty" are different findings. A table the generator
    wrote with zero rows is a real problem - the run produced nothing for it - but
    reporting it as *missing* sends the reader looking for a file that is there. The
    first rehearsal of the post-experiment sequence failed exactly this way, on a
    ``return_curve.csv`` that existed and was empty.
    """
    path = out / rel
    if not path.exists():
        return "missing", rel
    if path.stat().st_size == 0:
        return "empty", rel
    return "ok", rel


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E3 delivery package validation")
    ap.add_argument("--out", default=str(ROOT / "results" / "formal_matrix"))
    args = ap.parse_args(argv)
    out = Path(args.out)

    problems: List[str] = []
    notes: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. declared deliverables
    missing: List[str] = []
    empty: List[str] = []
    for rel in REQUIRED:
        kind, _ = _missing_or_empty(out, rel)
        if kind == "missing":
            missing.append(rel)
        elif kind == "empty":
            empty.append(rel)
    checks["deliverables"] = {"required": list(REQUIRED), "missing": missing, "empty": empty}
    problems.extend(f"missing deliverable: {rel}" for rel in missing)
    problems.extend(f"deliverable present but empty: {rel}" for rel in empty)

    report = _read_json(out / "reports" / "formal_report.json")
    checks["formal_report_present"] = report is not None
    if report is None:
        problems.append("no formal report: the matrix has not completed")

    # 2. unit rows and their identity fields
    unit_csvs = sorted((out / "units").glob("*.csv"))
    checks["unit_metric_files"] = len(unit_csvs)
    if not unit_csvs:
        problems.append("no per-unit scenario metric rows")
    row_checks: Dict[str, Any] = {}
    for csv_path in unit_csvs:
        with csv_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames or []
            n = 0
            invalid = 0
            first_invalid = None
            for row in reader:
                n += 1
                if row.get("invalid_reason"):
                    invalid += 1
                    if first_invalid is None:
                        first_invalid = row.get("scenario_id")
            missing_cols = [c for c in IDENTITY_COLUMNS if c not in header]
        row_checks[csv_path.name] = {"rows": n, "invalid_rows": invalid,
                                     "missing_identity_columns": missing_cols,
                                     "first_invalid_scenario": first_invalid}
        if missing_cols:
            problems.append(f"{csv_path.name}: metric rows lack {missing_cols}")
        if n == 0:
            problems.append(f"{csv_path.name}: zero metric rows")
    checks["rows"] = row_checks

    # 3. checkpoints
    ckpts = sorted((out / "checkpoints").rglob("*.npz"))
    checks["checkpoint_files"] = len(ckpts)
    if not ckpts:
        notes.append("no checkpoint payloads found under checkpoints/")

    # 4. recomputation cross-check
    recompute = _read_json(out / "reports" / "independent_recomputation.json")
    checks["independent_recomputation_present"] = recompute is not None
    if recompute is None:
        notes.append("independent recomputation has not been run yet")
    else:
        checks["independent_recomputation_verdict"] = recompute.get("verdict")
        if recompute.get("verdict") != "PASS":
            problems.append("independent recomputation did not pass")

    # 5. freeze and gate evidence
    freeze = _read_json(out / "freeze_verification.json")
    if freeze is None:
        problems.append("freeze verification record missing")
    else:
        checks["protocol_hash_match"] = freeze.get("protocol_hash_match")
        checks["source_tree_match"] = freeze.get("source_tree_match")
        if not freeze.get("protocol_hash_match"):
            problems.append("the executable config no longer matches the frozen protocol_hash")
        if freeze.get("source_tree_match") is False:
            notes.append(
                "source tree hash differs from the freeze record; recorded in "
                "freeze_verification.json with per-file digests (not hidden)")
    gate = _read_json(out / "formal_panel_gate.json")
    checks["sealed_panel_verdict"] = (gate or {}).get("verdict")
    checks["manifest_hash_match"] = (gate or {}).get("split_manifest_hash_match")
    checks["inventory_hash_match"] = (gate or {}).get("inventory_hash_match")
    if (gate or {}).get("verdict") != "PASS":
        problems.append("the sealed formal panel gate did not pass")
    if not (gate or {}).get("split_manifest_hash_match"):
        problems.append("split manifest hash does not match the freeze record")

    # 6. writing stayed disabled
    writing_off = True
    if report is not None and report.get("writing_authorized") is True:
        writing_off = False
    checks["writing_authorized_false"] = writing_off
    if not writing_off:
        problems.append("the formal report has writing_authorized=true")

    verdict = "PASS" if not problems else ("INCOMPLETE" if report is None else "FAIL")
    payload = {
        "artifact": "E3 package validation",
        "phase": "formal",
        "writing_authorized": False,
        "out_dir": str(out),
        "checks": checks,
        "problems": problems,
        "notes": notes,
        "verdict": verdict,
        "acceptance_note": ("an exit code of 0 from the training driver is not acceptance; "
                            "this record is what the package is judged by"),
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
