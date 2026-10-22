"""Summarise the E4 development run and verify it genuinely used the SUMO backend."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "dev_sumo"


def main() -> int:
    if not RUN.exists():
        print("no run file at", RUN)
        return 1
    d = json.loads(RUN.read_text(encoding="utf-8"))

    print("=== identity / provenance ===")
    for k in ("script", "protocol", "status", "backend", "seed", "writing_authorized",
              "protocol_frozen", "scale"):
        if k in d:
            print(f"  {k:22s} = {d[k]}")

    print()
    print("=== backend evidence (did it really drive SUMO?) ===")
    for k, v in d.items():
        kl = k.lower()
        if "sumo" in kl or "backend" in kl or "traci" in kl:
            print(f"  {k:28s} = {json.dumps(v)[:150] if not isinstance(v, str) else v[:150]}")

    print()
    print("=== correctness gates ===")
    for k in ("stream_ok", "rho0_same_path", "loss_decreased", "C_never_stronger_than_A",
              "C_yields_in_gate_window", "A_yields_in_gate_window", "identical_pairs",
              "replay_budget", "replay_slots"):
        if k in d:
            print(f"  {k:28s} = {d[k]}")

    print()
    print("=== all top-level keys ===")
    print(" ", sorted(d))

    # nested structures worth surfacing
    for k in ("regime_response_grid", "documented_design_flaw_reproduction",
              "regime_shared_prefix", "stream_audit", "replay_audit", "probe",
              "cbp", "resources"):
        if k in d:
            print()
            print(f"=== {k} ===")
            print(json.dumps(d[k], indent=2, ensure_ascii=False)[:1400])

    return 0


if __name__ == "__main__":
    sys.exit(main())
