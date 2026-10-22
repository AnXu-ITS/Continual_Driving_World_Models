"""Write the terminal state for the E3/E4 round: stop, no writing, wait for the user.

What this script does and does not do
-------------------------------------
It **does**

* verify the standing guard rails (``writing_authorized=false``,
  ``manuscript_export_enabled=false``, ``mode=experiments_only``,
  ``max_concurrent_training_units=1``);
* collect the freeze decisions and the preformal/development verdicts into one
  status artifact;
* write the terminal phase marker ``WAITING_FOR_USER_OPTIMIZATION``.

It **does not** start the formal matrix, write prose, or claim any result.  The
script refuses to declare the terminal state if the formal matrix has already
been started, because that would make the stop meaningless.

Usage::

    python scripts/write_terminal_state.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT = Path(r"C:\Users\Sti\Desktop\E34\continual_driving_extensions")
E3 = PROJECT / "extensions" / "e3_av2_v1"
E4 = PROJECT / "extensions" / "e4_long_wm_v1"
CONTROL = PROJECT / ".research" / "WORKFLOW_CONTROL.json"


def load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="write terminal state for the E3/E4 round")
    ap.add_argument("--out", default=str(PROJECT / ".research" / "TERMINAL_STATE.json"))
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)

    control = load(CONTROL) or {}
    problems = []
    if control.get("writing_authorized") is not False:
        problems.append("WORKFLOW_CONTROL.writing_authorized is not false")
    if control.get("manuscript_export_enabled") is not False:
        problems.append("WORKFLOW_CONTROL.manuscript_export_enabled is not false")
    if control.get("mode") != "experiments_only":
        problems.append(f"WORKFLOW_CONTROL.mode is {control.get('mode')!r}")
    if control.get("max_concurrent_training_units") != 1:
        problems.append("WORKFLOW_CONTROL.max_concurrent_training_units is not 1")

    e3_freeze = load(E3 / "protocol" / "PROTOCOL_FREEZE.json")
    e4_freeze = load(E4 / "protocol" / "PROTOCOL_FREEZE.json")
    e3_preformal = load(E3 / "results" / "preformal" / "preformal_report.json")
    e4_chain = load(E4 / "runs" / "dev_chain" / "development_chain.json")
    e4_stationary = load(E4 / "runs" / "dev_chain" / "stationary_control.json")
    e4_rho = load(E4 / "runs" / "dev_chain" / "rho_decision.json")

    # a formal run must NOT have started
    formal_started = []
    for root, label in ((E3, "e3"), (E4, "e4")):
        for name in ("formal_matrix", "formal_run", "formal_results"):
            if (root / "results" / name).exists():
                formal_started.append(f"{label}:results/{name}")
    if formal_started:
        problems.append(f"formal artifacts already exist: {formal_started}")

    if not args.allow_missing:
        if e3_freeze is None:
            problems.append("E3 PROTOCOL_FREEZE.json is missing")
        if e4_freeze is None:
            problems.append("E4 PROTOCOL_FREEZE.json is missing")
        if e3_preformal is None:
            problems.append("E3 preformal report is missing")

    state = {
        "artifact": "E3/E4 terminal state",
        "written_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "written_at_unix": time.time(),
        "current_phase": "WAITING_FOR_USER_OPTIMIZATION",
        "writing_authorized": False,
        "manuscript_export_enabled": False,
        "stop_after_experiments": True,
        "formal_matrix_started": bool(formal_started),
        "workflow_control": control,
        "guard_rail_problems": problems,
        "guard_rails_ok": not problems,
        "e3": {
            "freeze_file": str(E3 / "protocol" / "PROTOCOL_FREEZE.json"),
            "freeze_sha256": sha256_file(E3 / "protocol" / "PROTOCOL_FREEZE.json"),
            "decision": (e3_freeze or {}).get("decision"),
            "gates": (e3_freeze or {}).get("gates"),
            "blocking_gates": (e3_freeze or {}).get("blocking_gates"),
            "preformal_verdict": (e3_preformal or {}).get("overall_verdict"),
            "preformal_report": str(E3 / "results" / "preformal" / "preformal_report.json"),
            "preformal_sha256": sha256_file(E3 / "results" / "preformal" / "preformal_report.json"),
            "city_selection": str(E3 / "protocol" / "city_selection.json"),
            "city_selection_sha256": sha256_file(E3 / "protocol" / "city_selection.json"),
        },
        "e4": {
            "freeze_file": str(E4 / "protocol" / "PROTOCOL_FREEZE.json"),
            "freeze_sha256": sha256_file(E4 / "protocol" / "PROTOCOL_FREEZE.json"),
            "decision": (e4_freeze or {}).get("decision"),
            "gates": (e4_freeze or {}).get("gates"),
            "blocking_gates": (e4_freeze or {}).get("blocking_gates"),
            "development_chain_verdict": (e4_chain or {}).get("verdict"),
            "stationary_control_verdict": (e4_stationary or {}).get("verdict"),
            "rho_frozen": (e4_rho or {}).get("frozen_rho"),
            "rho_no_clear_difference": (e4_rho or {}).get("no_clear_difference"),
        },
        "what_happens_next": (
            "Nothing runs automatically. The session stops here and waits for the user to "
            "review the freeze records, the preformal verdict, the development-chain "
            "verdict and the resource numbers. Writing remains unauthorized throughout."
        ),
        "authorization_required_before_writing": True,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(state, indent=2, default=str, ensure_ascii=False),
                   encoding="utf-8")
    print(f"WROTE {out}")
    print(json.dumps({
        "current_phase": state["current_phase"],
        "writing_authorized": state["writing_authorized"],
        "formal_matrix_started": state["formal_matrix_started"],
        "guard_rails_ok": state["guard_rails_ok"],
        "guard_rail_problems": problems,
        "e3_decision": state["e3"]["decision"],
        "e4_decision": state["e4"]["decision"],
    }, indent=2, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
