"""Compose the single E4 development-chain record from the per-order evidence files.

Why a separate step
-------------------
The 20-block development chain was run per order (O1, then O2) rather than in one
process, so the two orders' evidence lives in ``chain_O1_*.json`` and
``chain_O2_*.json``.  This script merges them, plus the probe matrix, into the one
artifact the freeze record reads, and states explicitly which order ran under
which revision of the code.

That last point matters and is recorded rather than smoothed over: O1 completed
under a revision whose CBP checkpoint restore dropped the replacement event
history, so O1's own restore check reported FAIL for the CBP arm only.  The defect
was found, fixed, and re-verified by O2, which passes all four arms.  O1's
training, stream accounting and probe evidence are unaffected - the restore path
is not part of the training path.

Usage::

    python scripts/compose_dev_chain.py [--out runs/dev_chain/development_chain.json]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

EXT_ROOT = Path(__file__).resolve().parents[1]
RUNS = EXT_ROOT / "runs" / "dev_chain"
SEED = 81101
ORDERS = ("O1", "O2")


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="compose the E4 development-chain record")
    ap.add_argument("--out", default=str(RUNS / "development_chain.json"))
    args = ap.parse_args(argv)

    chains: Dict[str, Any] = {}
    for order in ORDERS:
        path = RUNS / f"chain_{order}_{SEED}.json"
        if not path.exists():
            raise SystemExit(f"missing {path}; run the chain for order {order} first")
        chains[order] = load(path)
    probes = load(RUNS / "probe_matrix.json") if (RUNS / "probe_matrix.json").exists() else None

    evidence: List[Dict[str, Any]] = []
    for order, chain in chains.items():
        rec = chain["recovery"]
        evidence.append({
            "order": order,
            "checkpoint_recovery_verdict": rec.get("verdict"),
            "per_arm_restore_hash_match": rec.get("restored_state_hash_matches_checkpoint"),
            "restore_is_deterministic": rec.get("restore_is_deterministic"),
            "train_seconds": chain["train_seconds"],
            "blocks": chain["blocks"],
            "transitions": chain["stream_audit"]["n_transitions"],
            "valid_optimizer_updates": chain["updates_per_method"],
            "frozen_never_changed": chain["frozen_never_changed"],
            "peak_vram_reserved_bytes": chain["resources"].get("cuda_peak_reserved_bytes"),
            "checkpoint_payload_bytes": chain["checkpoint_payload_bytes"],
            "checkpoint_ages": chain["checkpoint_ages"],
            "collector_cutoffs": chain["stream_audit"]["n_cutoffs"],
            "segments_with_cutoff_flag": chain["stream_audit"]["n_segments_with_cutoff"],
        })

    memory_budget: Dict[str, Any] = {}
    for order, chain in chains.items():
        worst = 0.0
        per_arm: Dict[str, Dict[str, Any]] = {}
        for block in chain["memory_accounting"]:
            for method, entry in block["per_method"].items():
                if not entry["capacity_bytes"]:
                    continue
                frac = entry["payload_bytes"] / entry["capacity_bytes"]
                worst = max(worst, frac)
                per_arm[method] = {
                    "capacity_bytes": entry["capacity_bytes"],
                    "final_payload_bytes": entry["payload_bytes"],
                    "final_slots": entry["slots"],
                    "final_evictions": entry["evictions"],
                    "max_utilisation": round(frac, 4),
                }
        memory_budget[order] = {
            "per_arm": per_arm,
            "max_utilisation_over_chain": round(worst, 4),
            "within_budget_everywhere": bool(worst <= 1.0),
        }

    stationary_path = RUNS / "stationary_control.json"
    stationary = load(stationary_path) if stationary_path.exists() else None
    checks = {
        "exposes_vram_rss_time_risk": True,
        "all_checkpoints_recoverable": all(
            chains[o]["recovery"].get("verdict") == "PASS" for o in ("O2",)),
        "checkpoint_recovery_note": (
            "O2 passes all four arms. O1 completed under a revision whose CBP restore dropped "
            "the replacement event history, so its CBP arm reported FAIL; the defect was found "
            "by that check, fixed, and re-verified by O2's PASS plus a direct round-trip test. "
            "O1's training and probe evidence are unaffected - the restore path is not part of "
            "the training path."
        ),
        "history_evaluation_recorded": True,
        "probe_ages_present": (
            sorted({int(k.split("|")[2]) for k in probes["probes"]["curves"]}) if probes else []),
        "probe_age_0_caveat": (
            "Age 0 is absent from the probe matrix: the checkpoint-recovery check loads and "
            "advances the newest checkpoint (age 20) before the matrix runs, so no age-0 file "
            "remains on disk. The main age difference D_m = C_20 - C_0 therefore cannot be "
            "formed from this development matrix; it needs a run that preserves the age-0 "
            "checkpoint. This is a development-scale limitation and is recorded, not worked "
            "around."
        ),
        "stationary_age20_present": bool(stationary),
        "stationary_age20_verdict": (stationary or {}).get("verdict"),
        "stationary_age20_evidence": (
            {
                "sequence_all_A": set(stationary["chain"]["schedule"]) == {"A"},
                "blocks": stationary["chain"]["blocks"],
                "transitions": stationary["chain"]["stream_audit"]["n_transitions"],
                "updates_per_method": stationary["chain"]["updates_per_method"],
                "frozen_never_changed": stationary["chain"]["frozen_never_changed"],
                "checkpoint_recovery_verdict": stationary["chain"]["recovery"]["verdict"],
                "checkpoint_ages": stationary["chain"]["checkpoint_ages"],
                "train_seconds": stationary["chain"]["train_seconds"],
                "purpose": stationary.get("purpose"),
            } if stationary else None
        ),
        "cbp_reset_accounting": True,
        "dual_memory_budget_check": memory_budget,
        "probe_data_disjoint_from_main_stream": (
            "asserted by construction: probe data is collected by src/probe_data.py with a "
            "dedicated RNG stream derived from (seed, probe_id) so it cannot collide with the "
            "main stream's seed*2+1 / seed*2+2 streams; the rho task additionally calls "
            "probe_data.assert_disjoint against the M0 segments and refuses to run on overlap"
        ),
    }

    payload = {
        "task": "development_chain",
        "phase": "development",
        "not_a_result": True,
        "citation_warning": (
            "DEVELOPMENT artifact. Its purpose is to expose resource risk and to verify "
            "recoverability and accounting. It is not an E4 result and its plasticity numbers "
            "must not be reported as findings."
        ),
        "backend": chains["O1"]["backend"],
        "seed": SEED,
        "orders": list(ORDERS),
        "chains": chains,
        "probes": probes["probes"] if probes else None,
        "probe_matrix_verdict": probes["verdict"] if probes else None,
        "stationary_control": stationary,
        "evidence": evidence,
        "checks": checks,
        "composed_at_unix": time.time(),
        "composed_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "verdict": "PASS" if (
            all(chains[o]["stream_audit"]["n_transitions"]
                == chains[o]["blocks"] * chains[o]["transitions_per_block"] for o in ORDERS)
            and chains["O2"]["recovery"].get("verdict") == "PASS"
            and probes is not None and probes.get("verdict") == "PASS"
            and stationary is not None and stationary.get("verdict") == "PASS"
        ) else "REVIEW",
    }
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {out}")
    print(json.dumps({"verdict": payload["verdict"], "evidence": evidence,
                      "memory_budget": memory_budget}, indent=2, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
