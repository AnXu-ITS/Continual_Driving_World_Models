"""Final completion check for the stated objective deliverables.

The objective asks for five things:
  1. runnable E3 and E4 pipelines
  2. unit tests
  3. data inventory
  4. development evidence
  5. technical handoff documents
and it explicitly forbids starting the formal matrix before a protocol freeze.

This script verifies each deliverable exists and is non-trivial, then prints a verdict. It
does not decide scientific adequacy; it confirms the artifacts are present and internally
consistent.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

BASE = Path(r"C:\Users\Sti\Desktop\E34")
EXT = BASE / "continual_driving_extensions" / "extensions"
PY = BASE / "environments" / "e34-py312" / "Scripts" / "python.exe"
DATA = Path(r"C:\E34_data")


def check(label: str, ok: bool, detail: str = "") -> dict:
    print(f"  {'OK  ' if ok else 'FAIL'} {label}" + (f"  [{detail}]" if detail else ""))
    return {"label": label, "ok": bool(ok), "detail": detail}


def main() -> int:
    results = []

    print("=== 1. runnable pipelines ===")
    for name in ("e3_av2_v1", "e4_long_wm_v1"):
        root = EXT / name
        srcs = sorted((root / "src").glob("*.py"))
        scripts = sorted((root / "scripts").glob("*.py"))
        results.append(check(f"{name}: src modules", len(srcs) >= 8, f"{len(srcs)} modules"))
        results.append(check(f"{name}: entry-point scripts", len(scripts) >= 2,
                             f"{len(scripts)} scripts"))

    print()
    print("=== 2. unit tests ===")
    for name in ("e3_av2_v1", "e4_long_wm_v1"):
        root = EXT / name
        tests = sorted((root / "tests").glob("test_*.py"))
        results.append(check(f"{name}: test files", len(tests) >= 8, f"{len(tests)} files"))
        try:
            p = subprocess.run([str(PY), "-m", "pytest", "tests", "--collect-only", "-q",
                                "--no-header", "-p", "no:cacheprovider"],
                               cwd=root, capture_output=True, text=True, timeout=900)
            n = 0
            out = (p.stdout or "") + (p.stderr or "")
            for line in out.splitlines():
                # two formats appear across the two trees; handle both
                #   "path/to/test_x.py: 12"      (per-file listing)
                #   "131 tests collected in 1.46s"
                if "tests collected" in line:
                    head = line.strip().split()[0]
                    if head.isdigit():
                        n = max(n, int(head))
                elif ":" in line:
                    tail = line.rsplit(":", 1)[-1].strip()
                    if tail.isdigit():
                        n += int(tail)
            results.append(check(f"{name}: tests collected", n > 0, f"{n} tests"))
        except Exception as exc:  # noqa: BLE001
            results.append(check(f"{name}: tests collected", False, str(exc)[:60]))

    print()
    print("=== 3. data inventory ===")
    for label, p in (
        ("raw archives present", DATA / "av2_motion" / "train"),
        ("raw val present", DATA / "av2_motion" / "val"),
        ("full inventory (structural)", EXT / "e3_av2_v1" / "data" / "inventory_full" /
         "inventory" / "scenario_inventory.parquet"),
        ("content-hashed inventory", EXT / "e3_av2_v1" / "data" / "inventory_hashed" /
         "inventory" / "scenario_inventory.parquet"),
        ("formal split manifest", EXT / "e3_av2_v1" / "data" / "splits_formal" / "splits" /
         "split_manifest.parquet"),
        ("formal split validation", EXT / "e3_av2_v1" / "protocol" /
         "formal_split_validation.json"),
        ("duplicate audit (content)", EXT / "e3_av2_v1" / "protocol" /
         "duplicate_audit_content.json"),
    ):
        results.append(check(label, p.exists()))

    print()
    print("=== 4. development evidence ===")
    for label, p in (
        ("E3 real-data dev run", EXT / "e3_av2_v1" / "results" / "dev_real" /
         "development_run.json"),
        ("E3 real-data validation records", EXT / "e3_av2_v1" / "protocol" /
         "real_data_checks.json"),
        ("E3 time-authority evidence", EXT / "e3_av2_v1" / "protocol" /
         "real_leakage_test.json"),
        ("E3 padding evidence", EXT / "e3_av2_v1" / "protocol" / "padding_real_check.json"),
        ("E3 baseline scale evidence", EXT / "e3_av2_v1" / "protocol" /
         "baseline_scale_real.json"),
        ("E4 SUMO dev chain", EXT / "e4_long_wm_v1" / "results" / "dev_sumo"),
        ("E4 SUMO probe run", EXT / "e4_long_wm_v1" / "runs" / "dev_probes_sumo" /
         "probe_summary.json"),
        ("E4 regime registry", EXT / "e4_long_wm_v1" / "protocol" / "regime_registry.json"),
        ("E4 corrected execution audit", EXT / "e4_long_wm_v1" / "protocol" /
         "execution_audit_corrected.json"),
        ("E4 decisions log", EXT / "e4_long_wm_v1" / ".research" / "DECISIONS.jsonl"),
        ("E3 decisions log", EXT / "e3_av2_v1" / ".research" / "DECISIONS.jsonl"),
    ):
        results.append(check(label, p.exists()))

    print()
    print("=== 5. technical handoff documents ===")
    for name in ("e3_av2_v1", "e4_long_wm_v1"):
        root = EXT / name
        for f in ("RESULTS.md", "EXPERIMENT_HANDOFF.md", "PACKAGE_VALIDATION.json"):
            results.append(check(f"{name}: {f}", (root / "results" / f).exists()))

    print()
    print("=== guard rails still in force ===")
    wc = json.loads((BASE / "continual_driving_extensions" / ".research" /
                     "WORKFLOW_CONTROL.json").read_text(encoding="utf-8"))
    results.append(check("writing_authorized is false", wc["writing_authorized"] is False))
    results.append(check("manuscript_export_enabled is false",
                         wc["manuscript_export_enabled"] is False))
    results.append(check("max_concurrent_training_units == 1",
                         wc["max_concurrent_training_units"] == 1))
    for name in ("e3_av2_v1", "e4_long_wm_v1"):
        st = json.loads((EXT / name / ".research" / "STATE.json").read_text(encoding="utf-8"))
        results.append(check(f"{name}: protocol not frozen",
                             st.get("protocol_frozen", False) is False
                             or st.get("design_status") == "DESIGN_NOT_FROZEN"))
        results.append(check(f"{name}: formal matrix not run",
                             st.get("formal_matrix_run", False) is False))

    n_ok = sum(1 for r in results if r["ok"])
    print()
    print(f"=== {n_ok}/{len(results)} checks passed ===")
    failed = [r for r in results if not r["ok"]]
    if failed:
        print("FAILED:")
        for r in failed:
            print("  -", r["label"], r["detail"])
    verdict = "ALL OBJECTIVE DELIVERABLES PRESENT" if not failed else "GAPS REMAIN"
    print("VERDICT:", verdict)

    out = BASE / ".research" / "objective_completion_check.json"
    out.write_text(json.dumps({
        "checked_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_checks": len(results), "n_passed": n_ok,
        "verdict": verdict, "checks": results,
        "scope_note": ("Confirms the five stated deliverables exist and that the standing "
                       "guard rails hold. It does NOT assert scientific adequacy, and the "
                       "formal matrix is deliberately out of scope because the objective "
                       "forbids starting it before a protocol freeze."),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE", out)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
