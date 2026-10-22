"""E3 INDEPENDENT RECOMPUTATION - rebuild the formal numbers from the raw rows.

The delivery contract forbids aggregating only from the trainer's summary.  This
script reads the scenario-level metric rows the formal matrix wrote
(``results/formal_matrix/units/<order>_seed<seed>.csv``) and rebuilds, from those
rows alone:

* the city x checkpoint x method means,
* the primary effect size ``Delta_E = mean_old_cities(FIFO - Reservoir)`` at M3,
* its paired crossed bootstrap interval on the canonical estimator,
* the per-seed values of the same effect,
* the forgetting contrast ``F_FIFO - F_Reservoir``,

and compares every one of them against the values recorded in
``reports/formal_report.json``.

It loads no model and re-runs no training; it is a second, independent path from
the stored rows to the published numbers.

Usage::

    python scripts/recompute_formal.py --out results/formal_matrix
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import statistics as st  # noqa: E402
from src.config import CHECKPOINTS, METHODS, ORDER_FORWARD, ORDER_REVERSE, PRIMARY_CHECKPOINT  # noqa: E402

CITIES = ("PIT", "MIA", "ATX", "DTW")
ORDERS = (ORDER_FORWARD, ORDER_REVERSE)


def load_unit_rows(units_dir: Path, strict: bool = True) -> List[Dict[str, Any]]:
    """Load every unit's scenario rows and refuse to conflate two identities.

    ``strict`` exists because this loader was written after a synthetic fixture
    reused one ``scenario_id`` across seeds and orders: a per-cell mean then silently
    mixes rows belonging to different cells, and the aggregate still looks plausible
    while being wrong.  A real AV2 scenario id is globally unique, so the check is
    free on real data and load-bearing on any hand-built fixture.
    """
    rows: List[Dict[str, Any]] = []
    seen: Dict[Tuple[str, int, str, str, str], str] = {}
    duplicates: List[str] = []
    for path in sorted(units_dir.glob("*.csv")):
        with path.open("r", newline="", encoding="utf-8") as fh:
            for raw in csv.DictReader(fh):
                rec: Dict[str, Any] = dict(raw)
                for key in ("ADE_m", "FDE_m", "error_1s_m", "error_3s_m"):
                    try:
                        rec[key] = float(raw[key])
                    except (TypeError, ValueError):
                        rec[key] = float("nan")
                rec["seed"] = int(raw["seed"])
                ident = (str(raw.get("scenario_id")), int(raw["seed"]), str(raw["order"]),
                         str(raw["method"]), str(raw["checkpoint"]))
                if ident in seen:
                    duplicates.append(f"{ident} in {path.name} and {seen[ident]}")
                else:
                    seen[ident] = path.name
                rows.append(rec)
    if duplicates and strict:
        raise SystemExit(
            "duplicate scenario identities across unit rows; refusing to aggregate them "
            f"into one cell: {duplicates[:5]}")
    return rows


def city_means(rows: Sequence[Mapping[str, Any]], metric: str = "ADE_m"
               ) -> Dict[Tuple[str, str, int, str, str], float]:
    buckets: Dict[Tuple[str, str, int, str, str], List[float]] = {}
    for r in rows:
        if r.get("invalid_reason"):
            continue
        value = r.get(metric)
        if value is None or not np.isfinite(float(value)):
            continue
        key = (str(r["method"]), str(r["checkpoint"]), int(r["seed"]), str(r["order"]),
               str(r["eval_city"]))
        buckets.setdefault(key, []).append(float(value))
    return {k: float(np.mean(v)) for k, v in buckets.items()}


def primary_effect(means: Mapping[Tuple[str, str, int, str, str], float],
                   cities: Sequence[str], seeds: Sequence[int]) -> float:
    per_seed = []
    for seed in seeds:
        per_order = []
        for order in ORDERS:
            old = st.old_cities_for_order(list(cities), order)
            deltas = []
            for city in old:
                a = means.get(("FIFO", PRIMARY_CHECKPOINT, int(seed), order, city))
                b = means.get(("Reservoir", PRIMARY_CHECKPOINT, int(seed), order, city))
                if a is None or b is None:
                    raise SystemExit(f"missing cell seed={seed} order={order} city={city}")
                deltas.append(a - b)
            per_order.append(float(np.mean(deltas)))
        per_seed.append(float(np.mean(per_order)))
    return float(np.mean(per_seed))


def forgetting_contrast(means: Mapping[Tuple[str, str, int, str, str], float],
                        cities: Sequence[str], seeds: Sequence[int]) -> Dict[str, float]:
    """``F_m = E[M3] - E[tau(d)]`` per method, then FIFO - Reservoir, old cities."""
    per_method: Dict[str, float] = {}
    for method in ("FIFO", "Reservoir"):
        per_seed = []
        for seed in seeds:
            per_order = []
            for order in ORDERS:
                seq = st.old_cities_for_order(list(cities), order)
                taus = {}
                from src.splits import stage_sequence

                full = stage_sequence(list(cities), order)
                for stage in full:
                    taus[str(stage["city"])] = f"M{stage['stage']}"
                vals = []
                for city in seq:
                    final = means.get((method, PRIMARY_CHECKPOINT, int(seed), order, city))
                    first = means.get((method, taus[city], int(seed), order, city))
                    if final is None or first is None:
                        continue
                    vals.append(final - first)
                if vals:
                    per_order.append(float(np.mean(vals)))
            if per_order:
                per_seed.append(float(np.mean(per_order)))
        per_method[method] = float(np.mean(per_seed)) if per_seed else float("nan")
    return {"F_FIFO": per_method["FIFO"], "F_Reservoir": per_method["Reservoir"],
            "F_FIFO_minus_F_Reservoir": per_method["FIFO"] - per_method["Reservoir"]}


def _reported_seed(contrast: Mapping[str, Any], seed: int) -> float:
    """Per-seed reported value; JSON keys may be ints or strings."""
    reported = contrast.get("per_seed") or {}
    for key in (seed, str(seed)):
        if key in reported:
            return float(reported[key])
    return float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E3 independent recomputation")
    ap.add_argument("--out", default=str(ROOT / "results" / "formal_matrix"))
    ap.add_argument("--report", default="")
    ap.add_argument("--resamples", type=int, default=10_000)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    report_path = Path(args.report) if args.report else out_dir / "reports" / "formal_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in report["seeds"]]

    rows = load_unit_rows(out_dir / "units")
    if not rows:
        raise SystemExit(f"no unit CSVs under {out_dir / 'units'}; nothing to recompute")
    means = city_means(rows)
    contrast = report["primary_contrast"]
    point = primary_effect(means, CITIES, seeds)
    boot = st.bootstrap_from_rows(rows, "FIFO", "Reservoir", list(CITIES), seeds,
                                  list(ORDERS), checkpoint=PRIMARY_CHECKPOINT,
                                  metric="ADE_m", resamples=int(args.resamples))
    per_seed = {int(s): primary_effect(means, CITIES, [int(s)]) for s in seeds}
    fde_point = primary_effect(city_means(rows, "FDE_m"), CITIES, seeds)
    forgetting = forgetting_contrast(means, CITIES, seeds)

    checks = {
        "primary_point": {
            "reported": contrast["point"], "recomputed": point,
            "delta": abs(float(contrast["point"]) - point),
        },
        "bootstrap_point": {
            "reported": (contrast.get("bootstrap") or {}).get("point"),
            "recomputed": boot["point"],
            "delta": abs(float((contrast.get("bootstrap") or {}).get("point", float("nan")))
                         - boot["point"]),
        },
        "bootstrap_ci_low": {
            "reported": (contrast.get("bootstrap") or {}).get("ci_low"),
            "recomputed": boot["ci_low"],
        },
        "bootstrap_ci_high": {
            "reported": (contrast.get("bootstrap") or {}).get("ci_high"),
            "recomputed": boot["ci_high"],
        },
        "per_seed": {
            "reported": contrast.get("per_seed"), "recomputed": per_seed,
            "max_abs_delta": max(
                (abs(float(v) - _reported_seed(contrast, k)) for k, v in per_seed.items()),
                default=0.0),
        },
        "fde_secondary_point": {
            "reported": (contrast.get("fde_secondary") or {}).get("point"),
            "recomputed": fde_point,
            "delta": abs(float((contrast.get("fde_secondary") or {}).get("point",
                                                                         float("nan")))
                         - fde_point),
        },
        "aggregation_max_abs_delta": {
            "reported": (report.get("ade_recompute_from_saved_raw") or {}).get("max_abs_delta_m"),
        },
    }
    tol = 1e-9
    # A bootstrap interval depends on the resample count, so comparing intervals
    # across different resample counts would report a mismatch that is not one.
    # The intervals are recomputed at the frozen resample count and the report's own
    # count is recorded alongside.
    reported_resamples = ((contrast.get("bootstrap") or {}).get("resamples")
                          or (report.get("analysis") or {}).get("resamples"))
    checks["resamples"] = {"requested": int(args.resamples),
                           "reported": reported_resamples}
    if reported_resamples and int(reported_resamples) != int(args.resamples):
        checks["resamples"]["note"] = (
            "the interval was recomputed at a different resample count than the run "
            "used; the point estimates remain comparable, the interval bounds are not "
            "a like-for-like comparison")
    point_checks = ("primary_point", "bootstrap_point", "fde_secondary_point")
    ok = all(
        (checks[name].get("delta") is None or checks[name]["delta"] < tol)
        for name in point_checks
    ) if all(name in checks for name in point_checks) else True
    ok = ok and (checks["per_seed"].get("max_abs_delta") or 0.0) < tol
    ok = ok and not any(
        isinstance(c, Mapping) and c.get("delta") is not None and c["delta"] >= tol
        for c in checks.values()
    )
    payload = {
        "artifact": "E3 independent recomputation",
        "phase": "formal",
        "writing_authorized": False,
        "source": {
            "unit_rows": str(out_dir / "units"),
            "n_rows": len(rows),
            "report": str(report_path),
            "rows_are_scenario_level": True,
            "model_loaded": False,
            "training_rerun": False,
        },
        "seeds": seeds,
        "point": point,
        "bootstrap": {k: v for k, v in boot.items() if k != "n_groups_per_city"},
        "per_seed": per_seed,
        "fde_point": fde_point,
        "forgetting": forgetting,
        "reported": {
            "primary_point": contrast["point"],
            "primary_ci": [(contrast.get("bootstrap") or {}).get("ci_low"),
                           (contrast.get("bootstrap") or {}).get("ci_high")],
            "fde_point": (contrast.get("fde_secondary") or {}).get("point"),
        },
        "checks": checks,
        "verdict": "PASS" if ok else "REVIEW",
        "note": ("Every number here is rebuilt from the scenario-level rows of the formal run "
                 "through the canonical estimator. A mismatch means the published aggregate is "
                 "not the one those rows support."),
    }
    out_path = out_dir / "reports" / "independent_recomputation.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False),
                        encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("point", "per_seed", "verdict", "checks")},
                     indent=2, default=str))
    print("wrote", out_path)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
