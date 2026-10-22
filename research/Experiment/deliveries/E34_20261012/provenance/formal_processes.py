"""List formal-matrix processes without matching the probe itself.

The obvious one-liner filters on markers that also appear in the *probing* command
line, so it reports itself (and any wrapper quoting the same path) as a formal run.
A status check that miscounts the things it is checking is worse than useless on a
multi-day run, so the filter is spelled out here: a formal run is a python process
whose command line names ``run_formal.py`` as a *script argument* together with
``--device``, and which is not an inline ``-c`` program.

Usage::

    python .probe/formal_processes.py
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List


def formal_processes() -> List[Dict[str, Any]]:
    import psutil

    found: List[Dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = str(proc.info.get("name") or "").lower()
            argv = list(proc.info.get("cmdline") or [])
        except Exception:  # noqa: BLE001
            continue
        if "python" not in name:
            continue
        joined = " ".join(argv)
        # an inline program is a probe, not the run
        if "-c" in argv:
            continue
        if "run_formal.py" not in joined or "--device" not in joined:
            continue
        which = "e3_av2_v1" if "e3_av2_v1" in joined else (
            "e4_long_wm_v1" if "e4_long_wm_v1" in joined else "unknown")
        found.append({"pid": int(proc.info["pid"]), "experiment": which,
                      "argv": argv[:6]})
    return found


def main() -> int:
    rows = formal_processes()
    print(f"at {time.strftime('%Y-%m-%dT%H:%M:%S%z')}: {len(rows)} formal process(es)")
    for row in rows:
        print(f"  pid {row['pid']}  {row['experiment']}")
    if not rows:
        print("  (none: either the matrix finished, or it stopped and needs attention)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
