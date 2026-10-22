"""Run the E3 fresh preformal under a runtime-verified source revision.

Why a wrapper
-------------
The frozen ``scripts/run_preformal.py`` records plenty about *what it did* (config hash,
seed, split hash, panel gate) but nothing about *which source revision did it*.  That gap
is what made the previous PASS unusable for a re-frozen source: a PASS that cannot name
its revision cannot discharge a gate whose whole subject is which revision ran.

Editing ``run_preformal.py`` to add the field would move the source hash again, so the
binding is done here instead, from outside:

1. hash the canonical source tree **before** anything starts;
2. compare it with ``--expected-source-hash`` and **fail closed** on a mismatch;
3. run the frozen preformal unchanged, as a subprocess;
4. hash the tree again **after** it finishes;
5. require ``start == end == expected``; if the source moved during the run the preformal
   is marked INVALID and its result is refused for gate purposes;
6. write a provenance record carrying every field the contract asks for.

The preformal keeps its own reduced schedule profile
(``update_schedule_version = preformal-reduced-v1``), which is why its config hash differs
from the formal ``protocol_hash``; that is recorded rather than smoothed over.

Usage::

    python scripts/run_preformal_with_provenance.py \
        --expected-source-hash <64 hex> --out results/preformal_unified_source
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "protocol"))

from canonical_source_files import all_hashed_files  # noqa: E402

PY = Path(r"C:\Users\Sti\Desktop\E34\environments\e34-py312\Scripts\python.exe")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def tree_hash(files: List[str]) -> Dict[str, Any]:
    """Same scheme as freeze_protocol.source_hash: path bytes then file digest bytes."""
    h = hashlib.sha256()
    per_file: Dict[str, str] = {}
    present: List[str] = []
    for rel in files:
        path = ROOT / rel
        if not path.exists():
            per_file[rel] = "MISSING"
            continue
        digest = sha256_file(path)
        per_file[rel] = digest
        h.update(rel.encode("utf-8"))
        h.update(bytes.fromhex(digest))
        present.append(rel)
    return {"files": present, "per_file_sha256": per_file,
            "source_tree_sha256": h.hexdigest()}


def json_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity_gate(expect_source_hash: str = "") -> Dict[str, Any]:
    """Assert H_preformal == H_freeze == H_current_runtime_source before a formal start.

    Fail closed and save the evidence: a mismatch stops the formal queue and is never
    "fixed until it passes". Every quantity the contract names is checked here, from the
    artifacts themselves rather than from a summary.
    """
    files = list(all_hashed_files())
    live = tree_hash(files)
    freeze_path = ROOT / "protocol" / "PROTOCOL_FREEZE.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8")) if freeze_path.exists() else {}
    h_freeze = (freeze.get("source_hash") or {}).get("source_tree_sha256")
    h_live = live["source_tree_sha256"]

    # the preformal provenance of the current attempt, if one has been run
    prov_path = ROOT / "results" / "preformal_unified_source" / "source_identity.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    h_preformal = prov.get("actual_source_hash_at_end")

    city_sel_path = ROOT / "protocol" / "city_selection.json"
    city_sel = json.loads(city_sel_path.read_text(encoding="utf-8")) if city_sel_path.exists() else {}
    split_path = ROOT / "data" / "splits_formal" / "splits" / "split_manifest.parquet"
    inv_path = (ROOT / "data" / "inventory_hashed" / "inventory"
                / "scenario_inventory.parquet")
    dm = freeze.get("data_manifest_hash") or {}

    checks: Dict[str, Any] = {
        "expected_source_hash_supplied": bool(expect_source_hash),
        "h_preformal": h_preformal,
        "h_freeze": h_freeze,
        "h_live": h_live,
        "h_preformal_equals_h_freeze": bool(h_preformal) and h_preformal == h_freeze,
        "h_preformal_equals_h_live": bool(h_preformal) and h_preformal == h_live,
        "h_freeze_equals_h_live": bool(h_freeze) and h_freeze == h_live,
        "h_live_equals_expected": (not expect_source_hash) or h_live == expect_source_hash,
        "analysis_spec_hash_freeze": freeze.get("analysis_spec_hash"),
        "split_manifest_sha256_freeze": dm.get("split_manifest_sha256"),
        "split_manifest_sha256_live": sha256_file(split_path) if split_path.exists() else None,
        "inventory_sha256_freeze": dm.get("inventory_sha256"),
        "inventory_sha256_live": sha256_file(inv_path) if inv_path.exists() else None,
        "city_selection_sha256_freeze": dm.get("city_selection_sha256"),
        "city_selection_sha256_live": sha256_file(city_sel_path) if city_sel_path.exists() else None,
        "selected_cities": city_sel.get("selected_cities"),
        "reserved_external_domains": city_sel.get("reserved_external_domains"),
        "seeds_freeze": (freeze.get("fixed_seeds") or {}).get("formal"),
        "orders_freeze": freeze.get("fixed_orders"),
        "methods_freeze": freeze.get("fixed_methods"),
        "decision": freeze.get("decision"),
    }
    checks["split_manifest_match"] = (
        checks["split_manifest_sha256_freeze"] == checks["split_manifest_sha256_live"])
    checks["inventory_match"] = (
        checks["inventory_sha256_freeze"] == checks["inventory_sha256_live"])
    checks["city_selection_match"] = (
        checks["city_selection_sha256_freeze"] == checks["city_selection_sha256_live"])
    checks["cities_are_the_frozen_four"] = checks["selected_cities"] == ["PIT", "MIA", "ATX", "DTW"]
    checks["reserved_domains_untouched"] = checks["reserved_external_domains"] == ["PAO", "WDC"]

    # no formal result may exist before GO_FORMAL
    formal_units = ROOT / "results" / "formal_matrix" / "units"
    checks["fresh_formal_dir_absent"] = not (ROOT / "results" / "formal_matrix").exists()
    checks["no_formal_units"] = not (formal_units.exists() and any(formal_units.iterdir()))

    # the invalidated attempt must stay excluded
    archive = ROOT / "results" / "formal_matrix_invalidated_by_source_revision"
    checks["invalidated_attempt_preserved"] = (archive / "INVALIDATION.json").exists()

    required = ["h_preformal_equals_h_freeze", "h_preformal_equals_h_live",
                "h_freeze_equals_h_live", "h_live_equals_expected", "split_manifest_match",
                "inventory_match", "city_selection_match", "cities_are_the_frozen_four",
                "reserved_domains_untouched", "fresh_formal_dir_absent", "no_formal_units",
                "invalidated_attempt_preserved"]
    failures = [name for name in required if not checks.get(name)]
    result = {
        "artifact": "E3 preformal <-> freeze <-> formal identity gate",
        "phase": "formal_operational",
        "not_a_result": True,
        "writing_authorized": False,
        "checked_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checks": checks,
        "failures": failures,
        "verdict": "PASS" if not failures else "FAIL_CLOSED",
        "rule": ("H_preformal == H_freeze == H_current_runtime_source; any mismatch stops the "
                 "formal queue, keeps the evidence and requires a new canonical revision"),
    }
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E3 fresh preformal with source provenance")
    ap.add_argument("--expected-source-hash", default="",
                    help="the canonical source_tree_sha256 this run must be executed under")
    ap.add_argument("--identity-gate", action="store_true",
                    help="run only the preformal/freeze/formal identity gate and exit")
    ap.add_argument("--gate-out", default="", help="where to write the identity-gate record")
    ap.add_argument("--out", default=str(ROOT / "results" / "preformal_unified_source"))
    ap.add_argument("--split-root", default=str(ROOT / "data" / "splits_formal" / "splits"))
    ap.add_argument("--inventory",
                    default=str(ROOT / "data" / "inventory_hashed" / "inventory"
                                / "scenario_inventory.parquet"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=71201)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = list(all_hashed_files())

    if args.identity_gate:
        gate = identity_gate(args.expected_source_hash)
        gate_path = Path(args.gate_out) if args.gate_out else (out_dir / "identity_gate.json")
        gate_path.parent.mkdir(parents=True, exist_ok=True)
        gate_path.write_text(json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"verdict": gate["verdict"], "failures": gate["failures"],
                          "h_preformal": gate["checks"]["h_preformal"],
                          "h_freeze": gate["checks"]["h_freeze"],
                          "h_live": gate["checks"]["h_live"]}, indent=2))
        print("wrote", gate_path)
        return 0 if gate["verdict"] == "PASS" else 5

    if not args.expected_source_hash:
        raise SystemExit("--expected-source-hash is required unless --identity-gate is used")

    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    start = tree_hash(files)
    print(f"[provenance] expected source hash : {args.expected_source_hash}")
    print(f"[provenance] actual at start       : {start['source_tree_sha256']}")
    if start["source_tree_sha256"] != args.expected_source_hash:
        record = {
            "status": "REFUSED_SOURCE_MISMATCH_AT_START",
            "expected_source_hash": args.expected_source_hash,
            "actual_source_hash_at_start": start["source_tree_sha256"],
            "per_file_sha256": start["per_file_sha256"],
            "started_at_local": started_at,
            "consequence": ("the preformal was not started: running it under a source other "
                            "than the canonical one would produce evidence that cannot be "
                            "bound to the revision"),
            "not_a_result": True,
        }
        (out_dir / "source_identity.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[provenance] REFUSED: source hash mismatch at start; nothing was run")
        return 3

    # the frozen preformal, invoked unchanged
    cmd = [str(PY), "-u", str(ROOT / "scripts" / "run_preformal.py"),
           "--split-root", args.split_root, "--inventory", args.inventory,
           "--out", str(out_dir / "preformal"), "--device", args.device,
           "--seed", str(args.seed)]
    print("[provenance] launching the frozen preformal:", " ".join(cmd[2:]), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    seconds = time.time() - t0
    print(f"[provenance] preformal exit code {proc.returncode} after {seconds:.0f}s", flush=True)

    finished_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    end = tree_hash(files)
    report_path = out_dir / "preformal" / "preformal_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    gate_path = out_dir / "preformal" / "formal_panel_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.exists() else {}

    identity_ok = (start["source_tree_sha256"] == end["source_tree_sha256"]
                   == args.expected_source_hash)
    provenance = {
        "artifact": "E3 fresh preformal source provenance",
        "phase": "preformal",
        "not_a_result": True,
        "writing_authorized": False,
        "expected_source_hash": args.expected_source_hash,
        "actual_source_hash_at_start": start["source_tree_sha256"],
        "actual_source_hash_at_end": end["source_tree_sha256"],
        "source_hash_stable_for_the_whole_run": start["source_tree_sha256"]
        == end["source_tree_sha256"],
        "source_identity_ok": identity_ok,
        "n_files_hashed": len(start["files"]),
        "per_file_sha256": start["per_file_sha256"],
        "source_manifest_hash": json_hash(start["per_file_sha256"]),
        "preformal_config_hash": report.get("config_hash"),
        "preformal_scale_profile": report.get("update_schedule_version"),
        "scale_profile_note": ("the preformal runs an explicitly reduced schedule profile, so "
                               "its config hash differs from the formal protocol_hash by "
                               "design; the scientific interface, model, data handling, "
                               "buffer semantics, evaluation and statistics are the same "
                               "modules the formal run uses, as the hashed file list shows"),
        "analysis_spec_hash": report.get("config_hash") and json_hash({
            k: report.get(k) for k in ("update_schedule_version",)}),
        "split_manifest_sha256": report.get("split_manifest_sha256"),
        "panel_gate_verdict": gate.get("verdict"),
        "preformal_overall_verdict": report.get("overall_verdict"),
        "preformal_exit_code": proc.returncode,
        "preformal_seconds": round(seconds, 1),
        "started_at_local": started_at,
        "finished_at_local": finished_at,
        "data_access": {
            "split_root": args.split_root,
            "inventory": args.inventory,
        },
        "verdict": "PASS" if (identity_ok and proc.returncode == 0
                              and report.get("overall_verdict") == "PASS") else "INVALID",
        "consequence_if_invalid": ("the preformal result is kept but must not be used for the "
                                   "freeze gate; a new canonical revision is required first"),
    }
    (out_dir / "source_identity.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: provenance[k] for k in
                      ("expected_source_hash", "actual_source_hash_at_start",
                       "actual_source_hash_at_end", "source_identity_ok",
                       "preformal_overall_verdict", "verdict")}, indent=2))
    print("wrote", out_dir / "source_identity.json")
    return 0 if provenance["verdict"] == "PASS" else 4


if __name__ == "__main__":
    raise SystemExit(main())
