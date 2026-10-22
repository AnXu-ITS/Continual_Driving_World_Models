"""Re-apply the rho decision rule to the already-measured per-candidate data.

Why this exists instead of a re-run
-----------------------------------
The probe measurements behind ``rho`` are the expensive part (two full adaptation
runs plus two retention panels).  The *decision rule* is pure arithmetic on the
numbers those runs produced, and the first version of that rule contained a real
bias: it only counted criteria that favoured the larger rho.

Re-running the measurement would change the data.  Applying the corrected rule to
the **same stored numbers** is the honest fix, and it is what this script does;
the previous rule's text and its outcome are both kept in the record so the
change is visible rather than silent.

Usage::

    python scripts/redecide_rho.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

import run_dev_chain as rdc  # noqa: E402  (scripts dir is on sys.path when run in place)


def _rel(x: float, y: float) -> float:
    return abs(x - y) / max(abs(y), 1e-12)


def decide(candidates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    a = candidates["rho=1e-05"]
    b = candidates["rho=0.0001"]
    criteria = {
        "aulc_m": (_rel(a["probe"]["aulc"], b["probe"]["aulc"]),
                   abs(a["probe"]["aulc"] - b["probe"]["aulc"])),
        "final_error_m": (_rel(a["probe"]["E_end"], b["probe"]["E_end"]),
                          abs(a["probe"]["E_end"] - b["probe"]["E_end"])),
        "retention_m": (_rel(a["retention_on_seen_mechanisms_m"],
                             b["retention_on_seen_mechanisms_m"]),
                        abs(a["retention_on_seen_mechanisms_m"]
                            - b["retention_on_seen_mechanisms_m"])),
        "reset_fraction": (_rel(a["cbp"]["reset_fraction"], b["cbp"]["reset_fraction"]),
                           abs(a["cbp"]["reset_fraction"] - b["cbp"]["reset_fraction"])),
        "compute": (_rel(a["compute"]["mean_update_seconds"],
                         b["compute"]["mean_update_seconds"]),
                    abs(a["compute"]["mean_update_seconds"]
                        - b["compute"]["mean_update_seconds"])),
    }
    tolerances = dict(rdc.RHO_TOLERANCE)
    tolerances["compute"] = rdc.RHO_TOLERANCE["wall_seconds_fraction"]
    clear = {k: bool(criteria[k][1] > tolerances[k]) for k in criteria}

    def attribution(cand, other) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for key, getter in (
            ("aulc_m", lambda c: c["probe"]["aulc"]),
            ("final_error_m", lambda c: c["probe"]["E_end"]),
            ("retention_m", lambda c: c["retention_on_seen_mechanisms_m"]),
            ("reset_fraction", lambda c: c["cbp"]["reset_fraction"]),
        ):
            if not clear[key]:
                out[key] = "indistinguishable"
            else:
                out[key] = "favourable" if getter(cand) < getter(other) else "unfavourable"
        if not clear["compute"]:
            out["compute"] = "indistinguishable"
        else:
            out["compute"] = ("favourable"
                              if cand["compute"]["mean_update_seconds"]
                              <= other["compute"]["mean_update_seconds"] else "unfavourable")
        return out

    attr = {"rho=1e-05": attribution(a, b), "rho=0.0001": attribution(b, a)}
    veto = (attr["rho=0.0001"]["aulc_m"] == "unfavourable"
            or attr["rho=0.0001"]["final_error_m"] == "unfavourable")
    fav_b = sum(1 for v in attr["rho=0.0001"].values() if v == "favourable")
    fav_a = sum(1 for v in attr["rho=1e-05"].values() if v == "favourable")
    if not any(clear.values()):
        frozen, rule = 1e-5, ("no criterion exceeded its pre-declared development tolerance, "
                              "so the more conservative rho=1e-5 is frozen")
    elif veto:
        frozen, rule = 1e-5, (
            "rho=1e-4 is cleared on some criteria but has the worse probe AULC and/or the "
            "worse final probe error beyond tolerance; a larger reset rate may not be frozen "
            "by paying for it with the plasticity outcomes themselves. The conservative "
            "rho=1e-5 is frozen.")
    elif fav_b > fav_a:
        frozen, rule = 1e-4, (
            f"rho=1e-4 has the majority of the clearly-differing criteria in its favour "
            f"({fav_b} vs {fav_a}) and no plasticity veto applies")
    else:
        frozen, rule = 1e-5, (
            f"the clearly-differing criteria do not favour the larger rho ({fav_b} vs "
            f"{fav_a}), so the conservative rho=1e-5 is frozen")
    return {
        "frozen_rho": frozen,
        "decision_rule": rule,
        "tolerances": tolerances,
        "relative_differences": {k: v[0] for k, v in criteria.items()},
        "absolute_differences": {k: v[1] for k, v in criteria.items()},
        "clear_difference": clear,
        "criterion_attribution": attr,
        "plasticity_veto_applies": bool(veto),
        "favourable_criteria_count": {"rho=1e-05": fav_a, "rho=0.0001": fav_b},
        "no_clear_difference": not any(clear.values()),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="re-apply the rho decision rule")
    ap.add_argument("--decision",
                    default=str(EXT_ROOT / "runs" / "dev_chain" / "rho_decision.json"))
    args = ap.parse_args(argv)
    path = Path(args.decision)
    doc = json.loads(path.read_text(encoding="utf-8"))

    previous = {
        "frozen_rho": doc.get("frozen_rho"),
        "decision_rule": doc.get("decision_rule"),
        "clear_difference": doc.get("clear_difference"),
    }
    new = decide(doc["per_candidate"])
    doc["decision_rule_revision_history"] = doc.get("decision_rule_revision_history", [])
    doc["decision_rule_revision_history"].append({
        "previous": previous,
        "reason": (
            "The first rule was asymmetric: it only counted criteria that favoured the larger "
            "rho, so rho=1e-4 could win on one beneficial retention difference while its "
            "clearly worse probe AULC and clearly worse final probe error were ignored. A "
            "larger reset rate exists to improve exactly those plasticity outcomes."
        ),
        "correction": (
            "Attribution is symmetric across all five pre-declared criteria, with a plasticity "
            "veto. Applied to the SAME measured per-candidate numbers: no probe was re-run and "
            "no new data was generated."
        ),
        "revision_index": len(doc.get("decision_rule_revision_history", [])) + 1,
    })
    doc.update(new)
    doc["decision_rule_revision"] = doc["decision_rule_revision_history"][-1]
    path.write_text(json.dumps(doc, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "previous_frozen_rho": previous["frozen_rho"],
        "frozen_rho": new["frozen_rho"],
        "decision_rule": new["decision_rule"],
        "criterion_attribution": new["criterion_attribution"],
        "plasticity_veto_applies": new["plasticity_veto_applies"],
        "favourable_criteria_count": new["favourable_criteria_count"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
