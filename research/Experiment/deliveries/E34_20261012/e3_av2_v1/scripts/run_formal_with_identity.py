"""Run the E3 formal matrix under continuous runtime source-identity verification.

Why a wrapper rather than a guard inside the runner
---------------------------------------------------
The per-unit source check must live outside ``scripts/run_formal.py``. Adding it to the
runner changes that file's digest, which changes the canonical source hash, which
invalidates the preformal that was just run under the previous hash - the precise failure
mode that classified the previous attempt as a scientific execution dependency. Recording
a hash inside the very file being hashed is also circular. The wrapper avoids both: the
scientific execution files stay frozen, and the check surrounds them.

What it does
------------
* refuses to start unless the tree hashes to the frozen revision;
* launches the frozen runner unchanged, as a subprocess;
* polls the source tree hash while it runs (default every 60 s);
* on the first deviation it **kills the queue**, writes an evidence record naming the
  changed files, and leaves completed units in place - no revision mixing;
* writes a final identity record with the hash at start and at end.

Usage::

    python scripts/run_formal_with_identity.py --out results/formal_matrix
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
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
    h = hashlib.sha256()
    per: Dict[str, str] = {}
    for rel in files:
        path = ROOT / rel
        if not path.exists():
            per[rel] = "MISSING"
            continue
        digest = sha256_file(path)
        per[rel] = digest
        h.update(rel.encode("utf-8"))
        h.update(bytes.fromhex(digest))
    return {"per_file_sha256": per, "source_tree_sha256": h.hexdigest()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E3 formal matrix with continuous identity check")
    ap.add_argument("--out", default=str(ROOT / "results" / "formal_matrix"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--expected-source-hash", default="",
                    help="defaults to the hash recorded in the freeze record")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = list(all_hashed_files())

    freeze = json.loads((ROOT / "protocol" / "PROTOCOL_FREEZE.json").read_text(encoding="utf-8"))
    expected = args.expected_source_hash or freeze["source_hash"]["source_tree_sha256"]

    start = tree_hash(files)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if start["source_tree_sha256"] != expected:
        record = {
            "status": "REFUSED_SOURCE_MISMATCH_AT_START",
            "expected_source_hash": expected,
            "actual_source_hash_at_start": start["source_tree_sha256"],
            "per_file_sha256": start["per_file_sha256"],
            "started_at_local": started_at,
            "not_a_result": True,
        }
        (out_dir / "source_identity.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[identity] REFUSED: the tree does not hash to the frozen revision")
        return 3
    print(f"[identity] start hash matches the frozen revision: {expected[:16]}", flush=True)

    cmd = [str(PY), "-u", str(ROOT / "scripts" / "run_formal.py"),
           "--out", str(out_dir), "--device", args.device]
    print("[identity] launching:", " ".join(cmd[2:]), flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT))

    deviation: Dict[str, Any] = {}
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(int(args.poll_seconds)):
            current = tree_hash(files)
            if current["source_tree_sha256"] != expected:
                changed = {rel: {"expected": start["per_file_sha256"].get(rel),
                                 "actual": current["per_file_sha256"].get(rel)}
                           for rel in files
                           if current["per_file_sha256"].get(rel)
                           != start["per_file_sha256"].get(rel)}
                deviation.update({
                    "detected_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "expected_source_hash": expected,
                    "actual_source_hash": current["source_tree_sha256"],
                    "changed_files": changed,
                })
                print("[identity] SOURCE DEVIATION DETECTED - stopping the formal queue",
                      flush=True)
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    returncode = proc.wait()
    stop.set()
    watcher.join(timeout=5)

    end = tree_hash(files)
    finished_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    record = {
        "artifact": "E3 formal matrix source identity",
        "phase": "formal_operational",
        "not_a_result": True,
        "writing_authorized": False,
        "expected_source_hash": expected,
        "actual_source_hash_at_start": start["source_tree_sha256"],
        "actual_source_hash_at_end": end["source_tree_sha256"],
        "source_hash_stable_for_the_whole_run": start["source_tree_sha256"]
        == end["source_tree_sha256"],
        "n_files_in_scope": len(files),
        "runner_exit_code": returncode,
        "started_at_local": started_at,
        "finished_at_local": finished_at,
        "poll_seconds": int(args.poll_seconds),
        "deviation": deviation or None,
        "verdict": ("PASS" if (not deviation and start["source_tree_sha256"] == expected
                               == end["source_tree_sha256"] and returncode == 0)
                    else "STOPPED_SOURCE_DEVIATION" if deviation else "INCOMPLETE"),
        "consequence": ("a deviation stops the queue and preserves completed units; the "
                        "revision must be reconciled before any further unit runs, and no "
                        "unit from a different revision may be mixed in"),
    }
    (out_dir / "source_identity.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("verdict", "runner_exit_code",
                                             "source_hash_stable_for_the_whole_run",
                                             "deviation")}, indent=2)[:800])
    print("wrote", out_dir / "source_identity.json")
    return 0 if record["verdict"] == "PASS" else (5 if deviation else 4)


if __name__ == "__main__":
    raise SystemExit(main())
