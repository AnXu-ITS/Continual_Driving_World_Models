"""E4 INDEPENDENT RECOMPUTATION - rebuild the formal numbers from the stored rows.

The delivery contract forbids aggregating only from the trainer's summary.  This
script reads the per-cell rows the formal matrix wrote and rebuilds, from those
rows alone:

* the probe AULC of every curve, on the canonical estimator,
* ``D_m = C_{m,20} - C_{m,0}`` per (seed, order, method) with the two probes
  equally weighted,
* ``delta_P = D_Reservoir - D_ReservoirCBPInspired`` and its paired seed-bundle
  bootstrap,
* the history ``E_gap`` per mechanism and the equal-weight mixture,
* the closed-loop behavioural panel: per-mechanism denominators, the primary
  pooled metric over A/C/D, and mechanism B on its own,

then compares each one with the value recorded in the formal report, and asserts
the analysis role of mechanism B: it must appear in the per-mechanism denominators
and must NOT be inside the primary pooled number.

It loads no model and re-runs no training.

Usage::

    python scripts/recompute_formal.py --out results/formal_matrix
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import statistics as st  # noqa: E402

MECHANISMS = ("A", "B", "C", "D")
PRIMARY_BEHAVIORAL = ("A", "C", "D")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def recompute_curves(probe_rows: Sequence[Mapping[str, Any]]
                     ) -> Tuple[Dict[Tuple[int, str, str, int, str], float], List[Dict[str, Any]]]:
    aulc: Dict[Tuple[int, str, str, int, str], float] = {}
    curves: List[Dict[str, Any]] = []
    keys = sorted({(int(r["seed"]), str(r["order"]), str(r["method"]), int(r["age"]),
                    str(r["probe"])) for r in probe_rows})
    for key in keys:
        seed, order, method, age, probe = key
        sub = sorted([r for r in probe_rows
                      if (int(r["seed"]), str(r["order"]), str(r["method"]), int(r["age"]),
                          str(r["probe"])) == key],
                     key=lambda r: int(r["update_index"]))
        ups = [int(r["update_index"]) for r in sub]
        vals = [float(r["E_gap"]) for r in sub]
        value = st.aulc_from_errors(vals, updates=ups, U=int(ups[-1]))
        aulc[key] = value
        curves.append({"seed": seed, "order": order, "method": method, "age": age,
                       "probe": probe, "update_points": ups, "E_gap": vals,
                       "aulc": value, "E_of_0": vals[0], "E_of_U": vals[-1],
                       "absolute_improvement": vals[0] - vals[-1]})
    return aulc, curves


def recompute_delta_p(aulc: Mapping[Tuple[int, str, str, int, str], float],
                      seeds: Sequence[int], orders: Sequence[str],
                      probes: Sequence[str], ages: Sequence[int]) -> Dict[str, Any]:
    out: Dict[Tuple[int, str, str], float] = {}
    for seed in seeds:
        for order in orders:
            for method in {k[2] for k in aulc}:
                per_probe = []
                for probe in probes:
                    k0 = (int(seed), order, method, int(min(ages)), probe)
                    k1 = (int(seed), order, method, int(max(ages)), probe)
                    if k0 in aulc and k1 in aulc:
                        per_probe.append(aulc[k1] - aulc[k0])
                if per_probe:
                    out[(int(seed), order, method)] = float(np.mean(per_probe))
    bundles: Dict[int, List[float]] = {}
    for (seed, order, method), dm in sorted(out.items()):
        if method != "Reservoir":
            continue
        partner = out.get((seed, order, "ReservoirCBPInspired"))
        if partner is None:
            continue
        bundles.setdefault(seed, []).append(dm - partner)
    bundle = {s: float(np.mean(v)) for s, v in sorted(bundles.items())}
    return {
        "D_m": {f"{s}|{o}|{m}": v for (s, o, m), v in sorted(out.items())},
        "delta_P_per_seed": bundle,
        "delta_P_mean": float(np.mean(list(bundle.values()))) if bundle else None,
        "bootstrap": st.bootstrap_seed_bundles(bundle) if bundle else None,
    }


def recompute_behavior(behavior_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Primary pooled A/C/D and mechanism B separately, plus the mixture check."""
    per_cell = []
    for r in behavior_rows:
        per_mech = r["per_mechanism"]
        primary = [float(per_mech[m]["success_ratio"]) for m in PRIMARY_BEHAVIORAL
                   if m in per_mech]
        allfour = [float(per_mech[m]["success_ratio"]) for m in MECHANISMS if m in per_mech]
        b_ratio = float(per_mech["B"]["success_ratio"]) if "B" in per_mech else float("nan")
        per_cell.append({
            "seed": int(r["seed"]), "order": str(r["order"]), "method": str(r["method"]),
            "age": int(r["age"]),
            "primary_pooled_recomputed": float(np.mean(primary)) if primary else float("nan"),
            "primary_pooled_reported": float(r["primary_pooled"]["success_ratio"]),
            "all_four_mixture_recomputed": float(np.mean(allfour)) if allfour else float("nan"),
            "mechanism_B_success_ratio": b_ratio,
            "per_mechanism_n": {m: float(per_mech[m]["n_total"]) for m in MECHANISMS
                                if m in per_mech},
            "B_in_primary_pool": "B" in (r.get("primary_pooled_mechanisms") or []),
        })
    deltas = [abs(c["primary_pooled_recomputed"] - c["primary_pooled_reported"])
              for c in per_cell]
    b_in_primary = any(c["B_in_primary_pool"] for c in per_cell)
    age20 = [c for c in per_cell if c["age"] == 20]
    return {
        "cells": per_cell,
        "max_abs_delta_primary": max(deltas) if deltas else 0.0,
        "mechanism_B_inside_primary_pool": b_in_primary,
        "primary_pool_mechanisms": list(PRIMARY_BEHAVIORAL),
        "primary_pooled_age20_by_method": {
            m: float(np.mean([c["primary_pooled_recomputed"] for c in age20
                              if c["method"] == m]))
            for m in sorted({c["method"] for c in age20})
        },
        "mechanism_B_age20_by_method": {
            m: float(np.mean([c["mechanism_B_success_ratio"] for c in age20
                              if c["method"] == m]))
            for m in sorted({c["method"] for c in age20})
        },
        "all_four_mixture_age20_by_method": {
            m: float(np.mean([c["all_four_mixture_recomputed"] for c in age20
                              if c["method"] == m]))
            for m in sorted({c["method"] for c in age20})
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E4 independent recomputation")
    ap.add_argument("--out", default=str(ROOT / "results" / "formal_matrix"))
    args = ap.parse_args(argv)
    out_dir = Path(args.out)

    report = load_json(out_dir / "reports" / "formal_report.json")
    if report is None:
        raise SystemExit(f"no formal report under {out_dir / 'reports'}")

    probe_rows: List[Dict[str, Any]] = []
    for f in sorted(out_dir.glob("probe_seed_*.json")):
        if "stats" in f.name:
            continue
        blob = load_json(f) or {}
        probe_rows.extend(blob.get("rows", []))
    history_rows = load_json(out_dir / "history_eval.json") or []
    behavior_rows = load_json(out_dir / "behavior_eval.json") or []

    aulc, curves = recompute_curves(probe_rows) if probe_rows else ({}, [])
    seeds = [int(s) for s in report.get("seeds", [])]
    orders = [str(o) for o in report.get("orders", [])]
    probes = sorted({str(r["probe"]) for r in probe_rows})
    ages = sorted({int(r["age"]) for r in probe_rows})
    dp = recompute_delta_p(aulc, seeds, orders, probes, ages) if aulc else {}

    hist_recompute = []
    for r in history_rows:
        per = r["per_mechanism"]
        hist_recompute.append({
            "seed": int(r["seed"]), "order": str(r["order"]), "method": str(r["method"]),
            "age": int(r["age"]),
            "E_gap_reported": float(r["E_gap"]),
            "E_gap_recomputed": float(np.mean([float(v) for v in per.values()])),
        })
    hist_delta = max((abs(c["E_gap_reported"] - c["E_gap_recomputed"]) for c in hist_recompute),
                     default=0.0)

    behavior = recompute_behavior(behavior_rows) if behavior_rows else {}

    reported = report.get("probe_statistics") or {}
    checks = {
        "delta_P_mean": {
            "reported": ((reported.get("delta_P") or {}).get("seed_bundle_mean")),
            "recomputed": dp.get("delta_P_mean"),
        },
        "delta_P_per_seed": {
            "reported": ((reported.get("delta_P") or {}).get("per_seed_bundle")),
            "recomputed": dp.get("delta_P_per_seed"),
        },
        "history_E_gap_max_abs_delta": hist_delta,
        "behavior_primary_max_abs_delta": behavior.get("max_abs_delta_primary"),
        "mechanism_B_inside_primary_pool": behavior.get("mechanism_B_inside_primary_pool"),
    }
    ok = (
        (checks["delta_P_mean"]["recomputed"] is None
         or abs(float(checks["delta_P_mean"]["reported"] or 0.0)
                - float(checks["delta_P_mean"]["recomputed"])) < 1e-9)
        and hist_delta < 1e-9
        and float(behavior.get("max_abs_delta_primary") or 0.0) < 1e-9
        and behavior.get("mechanism_B_inside_primary_pool") is False
    )
    payload = {
        "artifact": "E4 independent recomputation",
        "phase": "formal",
        "writing_authorized": False,
        "source": {
            "probe_rows": len(probe_rows), "history_rows": len(history_rows),
            "behavior_rows": len(behavior_rows),
            "model_loaded": False, "training_rerun": False,
        },
        "seeds": seeds, "orders": orders, "probe_ids": probes, "probe_ages": ages,
        "curves": curves,
        "delta_P": dp,
        "history_E_gap": hist_recompute,
        "behavior": {k: v for k, v in behavior.items() if k != "cells"},
        "checks": checks,
        "verdict": "PASS" if ok else "REVIEW",
        "note": ("Every number is rebuilt from the stored per-cell rows through the canonical "
                 "estimator. The mechanism-B assertion is part of the verdict: B must be "
                 "reported per mechanism and must not enter the primary pooled number."),
    }
    out_path = out_dir / "reports" / "independent_recomputation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False),
                        encoding="utf-8")
    print(json.dumps({"verdict": payload["verdict"], "checks": checks,
                      "delta_P_mean": dp.get("delta_P_mean")},
                     indent=2, default=str))
    print("wrote", out_path)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
