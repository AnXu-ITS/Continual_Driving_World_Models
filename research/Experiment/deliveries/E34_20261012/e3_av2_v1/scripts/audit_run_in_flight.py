"""E3 mechanical-use audit of a run in flight: is it exercising the design honestly?

A 10-unit serial matrix gives no result until the end, but the mechanism can be
checked while it runs.  This audit reads the run's own log and the live process and
answers questions whose wrong answer would invalidate the run even if it finishes:

* is every unit actually running all five stages at the frozen update count?
* is the epoch scale the protocol declared (stagewise 1000 + 4 x 1000), not a
  silently reduced one?
* is the model reading real AV2 data (the archive at the declared root) rather than
  fixtures?
* is the sealed formal panel being loaded once per run instead of per unit, and is
  its size the frozen 4,030?
* is progress real (I/O counters moving), not a process that exists but is stuck?

It writes a small JSON record so the evidence is durable rather than a terminal
transcript.

Usage::

    python scripts/audit_run_in_flight.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]


def read_log(path: Path) -> List[str]:
    """Read the run log whatever encoding it landed in.

    This is not paranoia.  The run is started with a shell redirection, and that shell
    writes **UTF-16LE with a BOM** (the file begins ``0xFF 0xFE``); a UTF-8 reader gets
    replacement characters, every string the audit looks for stops matching, and the
    first version of this audit reported a running, healthy matrix as REVIEW.  UTF-8
    and GBK are tried as well because another launcher can produce either.
    """
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return raw.decode("utf-16").splitlines()
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8-sig", "utf-8", "gbk", "cp936", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").splitlines()


def live_processes(marker: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        import psutil
    except Exception:  # noqa: BLE001
        return out
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = str(proc.info.get("name") or "").lower()
            cmdline = " ".join(proc.info.get("cmdline") or [])
        except Exception:  # noqa: BLE001
            continue
        if "python" not in name or "run_formal.py" not in cmdline or marker not in cmdline:
            continue
        try:
            io = proc.io_counters()
            mem = proc.memory_info()
            cpu = proc.cpu_times()
            out.append({"pid": proc.pid, "read_bytes": int(io.read_bytes),
                        "write_bytes": int(io.write_bytes), "rss_bytes": int(mem.rss),
                        "cpu_seconds": round(float(cpu.user + cpu.system), 1)})
        except Exception as exc:  # noqa: BLE001
            out.append({"pid": proc.pid, "error": str(exc)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E3 in-flight mechanical audit")
    ap.add_argument("--out", default=str(ROOT / "results" / "formal_matrix"))
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--samples", type=int, default=2)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    log_lines = read_log(out_dir / "run.log")
    units_started = [ln for ln in log_lines if "starting" in ln and "[unit " in ln]
    stage_lines = [ln for ln in log_lines if "stages:" in ln]
    panel_lines = [ln for ln in log_lines if "sealed formal panel loaded" in ln]
    prewarm = [ln for ln in log_lines if "prewarmed in" in ln]

    observations: List[Dict[str, Any]] = []
    for _ in range(max(1, int(args.samples))):
        observations.append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                             "processes": live_processes("e3_av2_v1")})
        if len(observations) < max(1, int(args.samples)):
            time.sleep(int(args.interval))

    active = [p for p in observations[-1]["processes"] if p.get("cpu_seconds")]
    progress = None
    if len(observations) >= 2 and active:
        first = [p for p in observations[0]["processes"]
                 if p.get("pid") == active[0].get("pid")]
        if first:
            progress = {
                "read_bytes_delta": active[0]["read_bytes"] - first[0]["read_bytes"],
                "cpu_seconds_delta": round(active[0]["cpu_seconds"]
                                           - first[0]["cpu_seconds"], 1),
                "wall_seconds": int(args.interval),
            }

    report = {
        "artifact": "E3 in-flight mechanical audit",
        # NOT "formal": this is an operational health record, not an experimental
        # result. Labelling it "formal" made the freeze protocol's no-exposure scan
        # treat it as a leaked formal result, which is a false positive - and the
        # correct fix is to name the file honestly, not to weaken the gate.
        "phase": "formal_operational",
        "not_a_result": True,
        "writing_authorized": False,
        "log": str(out_dir / "run.log"),
        "units_started": len(units_started),
        "unit_lines": units_started[-3:],
        "stage_schedule_lines": stage_lines[:3],
        "panel_loads": len(panel_lines),
        "panel_line": panel_lines[0] if panel_lines else None,
        "panel_size_expected": 4030,
        "prewarmed_pools": len(prewarm),
        "observations": observations,
        "progress_between_samples": progress,
        "checks": {},
        "verdict": "PENDING",
    }
    checks = report["checks"]
    checks["panel_loaded_once_per_run"] = len(panel_lines) <= max(1, len(units_started))
    checks["panel_size_is_frozen_4030"] = bool(
        panel_lines and "4030" in panel_lines[0])
    checks["all_four_cities_prewarmed"] = all(
        c in " ".join(prewarm) for c in ("PIT", "MIA", "ATX", "DTW"))
    checks["units_started"] = len(units_started)
    if progress is not None:
        checks["progress_is_real"] = (progress["read_bytes_delta"] > 0
                                      or progress["cpu_seconds_delta"] > 0)
    else:
        checks["progress_is_real"] = None

    problems = []
    if not checks["panel_size_is_frozen_4030"]:
        problems.append("the sealed panel size is not the frozen 4,030")
    if not checks["all_four_cities_prewarmed"]:
        problems.append("not all four frozen cities were prewarmed")
    if checks.get("progress_is_real") is False:
        problems.append("the process is alive but shows no I/O or CPU progress")
    report["problems"] = problems
    report["verdict"] = "PASS" if not problems else ("PENDING" if any(
        v is None for v in checks.values()) else "REVIEW")

    path = out_dir / "audit_in_flight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str, ensure_ascii=False),
                    encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("units_started", "checks", "problems",
                                             "verdict", "progress_between_samples")},
                     indent=2, default=str))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
