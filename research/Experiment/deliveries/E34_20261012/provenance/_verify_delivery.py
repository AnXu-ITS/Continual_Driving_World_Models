"""Verify the E4 delivery package end to end (read-only).

Run after the closeout: checks the probe matrices, the report's key fields, the independent
recomputation verdict, the package validation, the completion manifest and the figures.

Usage::

    python -X utf8 .probe/_verify_delivery.py
"""

from __future__ import annotations

import json
from pathlib import Path

E4 = (Path(r"C:\Users\Sti\Desktop\E34") / "continual_driving_extensions" / "extensions"
      / "e4_long_wm_v1" / "results" / "formal_matrix")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    print("=== 1) probe matrices (expect 60 cells / 600 rows per seed) ===")
    total_cells = 0
    per_seed = {}
    for path in sorted(E4.glob("probe_seed_*.json")):
        blob = read(path) or {}
        rows = blob.get("rows", [])
        cells = {(r["order"], r["method"], r["age"]) for r in rows}
        total_cells += len(cells)
        per_seed[path.stem] = {"rows": len(rows), "cells": len(cells),
                               "n_cells": blob.get("n_cells"),
                               "has_recovery_block": "recovery" in blob}
        print(f"  {path.name}: rows={len(rows)} cells={len(cells)} "
              f"n_cells={blob.get('n_cells')} recovery={'recovery' in blob}")
    print(f"  total cells: {total_cells}")

    print("\n=== 2) report fields ===")
    report = read(E4 / "reports" / "formal_report.json") or {}
    freeze = report.get("freeze") or {}
    stats = report.get("probe_statistics") or {}
    print(f"  protocol_scale={report.get('protocol_scale')} "
          f"writing_authorized={report.get('writing_authorized')}")
    print(f"  freeze.source_tree_match={freeze.get('source_tree_match')} "
          f"analysis_spec_match={freeze.get('analysis_spec_match')} "
          f"data_manifest_match={freeze.get('data_manifest_match')}")
    print(f"  probe_cells={len(report.get('probe_cells') or [])} "
          f"D_m entries={len(stats.get('age_differences') or [])}")
    print(f"  delta_P={json.dumps(stats.get('delta_P'), ensure_ascii=False)[:200]}")
    recovery = (report.get("recovery") or {}).get("per_seed") or {}
    print(f"  recovery.per_seed={json.dumps(recovery, ensure_ascii=False)[:500]}")

    print("\n=== 3) independent recomputation ===")
    recomp = read(E4 / "reports" / "independent_recomputation.json") or {}
    print(f"  verdict={recomp.get('verdict')}")
    print(f"  checks={json.dumps(recomp.get('checks'), ensure_ascii=False)[:400]}")

    print("\n=== 4) package validation ===")
    validation = read(E4 / "PACKAGE_VALIDATION_FORMAL.json") or {}
    print(f"  verdict={validation.get('verdict')} problems={validation.get('problems')}")
    print(f"  checks={json.dumps(validation.get('checks'), ensure_ascii=False)[:500]}")

    print("\n=== 5) completion manifest ===")
    manifest = read(E4 / "completion_manifest.json") or {}
    print(f"  probe_cells={manifest.get('probe_cells')} n_artifacts={manifest.get('n_artifacts')} "
          f"units={len(manifest.get('units') or [])}")

    print("\n=== 6) figures and tables ===")
    for name in ("figures", "tables"):
        folder = E4 / name
        print(f"  {name}: {sorted(p.name for p in folder.glob('*')) if folder.exists() else 'missing'}")

    print("\n=== 7) summary ===")
    ok = (total_cells == 300
          and len(report.get("probe_cells") or []) == 300
          and freeze.get("source_tree_match") is True
          and report.get("protocol_scale") is True
          and recomp.get("verdict") == "PASS"
          and validation.get("verdict") == "PASS")
    print(f"  delivery verification: {'PASS' if ok else 'REVIEW'}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
