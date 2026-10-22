"""Generate PACKAGE_VALIDATION.json for an extension.

Records what exists, what has been verified, what is explicitly NOT verified, and the
SHA256 of every source/test/protocol artifact so a recipient can detect silent drift.

This is a technical validation record, not a scientific result and not a manuscript.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

SKIP_DIRS = {"__pycache__", ".pytest_cache", "runs", "data", "results", "__pycache__"}
TRACK_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".txt", ".ini",
                  ".xml", ".cfg", ".ps1"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(root: Path) -> dict:
    files = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() not in TRACK_SUFFIXES:
            continue
        if p.name in ("PACKAGE_VALIDATION.json",):
            continue
        try:
            files[str(rel).replace("\\", "/")] = sha256_file(p)
        except OSError:
            pass
    return files


def run_tests(root: Path, interpreter: str) -> dict:
    try:
        proc = subprocess.run([interpreter, "-m", "pytest", "tests", "-q", "--no-header",
                               "--tb=no", "-p", "no:cacheprovider"],
                              cwd=root, capture_output=True, text=True, timeout=3600)
        out = (proc.stdout or "") + (proc.stderr or "")
        tail = [ln.strip() for ln in out.splitlines()
                if "passed" in ln or "failed" in ln or "error" in ln.lower()]
        return {"returncode": proc.returncode, "summary": tail[-1] if tail else None}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--extension", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--interpreter", required=True)
    ap.add_argument("--verified", default="", help="newline separated verified claims")
    ap.add_argument("--not-verified", default="", help="newline separated gaps")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    files = collect(root)
    tests = run_tests(root, args.interpreter)

    payload = {
        "extension": args.extension,
        "protocol": args.protocol,
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stage": "DEVELOPMENT_NOT_FROZEN",
        "writing_authorized": False,
        "manuscript_export_enabled": False,
        "formal_matrix_run": False,
        "protocol_frozen": False,
        "n_tracked_artifacts": len(files),
        "tests": tests,
        "verified": [s for s in args.verified.split("\n") if s.strip()],
        "not_verified": [s for s in args.not_verified.split("\n") if s.strip()],
        "artifact_hashes": files,
        "note": ("Hashes cover source, tests, protocol records and documents only; runs/, "
                 "data/ and results/ are excluded because they are regenerable and can be "
                 "large. This file is a technical validation record, not a scientific result."),
    }
    out = root / "results" / "PACKAGE_VALIDATION.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {out}")
    print(f"  tracked artifacts : {len(files)}")
    print(f"  tests             : {tests.get('summary')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
