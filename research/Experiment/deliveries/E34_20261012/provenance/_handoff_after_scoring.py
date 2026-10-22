"""Wait for the staged scoring to finish, then start the closeout runner.

The scoring (``_recover_probe_matrices.py --score-only``) and the report step are serial, so the
handoff matters: when the last batch lands, the runner must do

    finish step (report) -> generalised recovery (merge staged rows, repair statistics) -> closeout

without waiting for anyone to notice.  Written as a file rather than a one-liner so the process
filter cannot match its own command line -- a mistake that cost a driver run on 2026-10-06.

Usage::

    python -X utf8 .probe/_handoff_after_scoring.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(r"C:\Users\Sti\Desktop\E34")
PY = ROOT / "environments" / "e34-py312" / "Scripts" / "python.exe"
RUNNER = ROOT / ".probe" / "_pipeline_runner.py"
LOG = ROOT / ".research" / "handoff_after_scoring.log"


def say(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def scoring_processes() -> list:
    out = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmdline = " ".join(proc.info.get("cmdline") or [])
        except Exception:  # noqa: BLE001
            continue
        if "_recover_probe_matrices.py" not in cmdline or "score-only" not in cmdline:
            continue
        if "-c" in cmdline.split("python.exe")[-1][:4]:
            continue  # an inline -c helper, not the scoring job
        out.append(proc.pid)
    return out


def main() -> int:
    say("handoff watcher starting; waiting for the staged scoring to finish")
    waited = 0.0
    while True:
        live = scoring_processes()
        if not live:
            break
        if waited % 3600 < 300:
            say(f"scoring still running (pids {live}); {waited / 3600:.1f} h waited")
        time.sleep(300)
        waited += 300
    say(f"scoring finished after {waited / 3600:.1f} h of watching; starting the closeout runner")

    proc = subprocess.run([str(PY), "-u", str(RUNNER), "--poll-minutes", "10",
                           "--max-e4-restarts", "3"], cwd=str(ROOT))
    say(f"closeout runner exited with {proc.returncode}")
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
