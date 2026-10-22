"""E3 technical deliverables: the three declared figure groups and the tables.

Protocol section 16 fixes exactly three figure groups for the technical delivery,
and forbids any paper text:

1. the stage x city ADE/FDE matrix,
2. the paired effect of old-domain retention against new-domain adaptation,
3. the return curve and the replay-source exposure.

This script draws those three groups from the rows the formal matrix wrote and
writes the matching CSV tables.  It produces no prose and no Discussion.

Usage::

    python scripts/make_figures.py --out results/formal_matrix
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

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import (CHECKPOINTS, METHODS, ORDER_FORWARD, ORDER_REVERSE,  # noqa: E402
                        PRIMARY_CHECKPOINT, RETURN_SNAPSHOT_UPDATES)
from src.splits import stage_sequence  # noqa: E402

CITIES = ("PIT", "MIA", "ATX", "DTW")
ORDERS = (ORDER_FORWARD, ORDER_REVERSE)
ORDER_SHORT = {ORDER_FORWARD: "O1", ORDER_REVERSE: "O2"}
METHOD_COLORS = {"Frozen": "#444444", "Sequential": "#1f77b4", "FIFO": "#d62728",
                 "Reservoir": "#2ca02c"}


def load_rows(units_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(units_dir.glob("*.csv")):
        with path.open("r", newline="", encoding="utf-8") as fh:
            for raw in csv.DictReader(fh):
                rec = dict(raw)
                for key in ("ADE_m", "FDE_m"):
                    try:
                        rec[key] = float(raw[key])
                    except (TypeError, ValueError):
                        rec[key] = float("nan")
                rec["seed"] = int(raw["seed"])
                rows.append(rec)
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


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for row in rows for k in row})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# --------------------------------------------------------------------------- #
# figure 1: stage x city matrix
# --------------------------------------------------------------------------- #
def stage_city_matrix(means, seeds,
                      out_dir: Path) -> Dict[str, Any]:
    """The stage x city matrix over EVERY checkpoint the run evaluated.

    The formal run writes the five protocol checkpoints **and** the five return-stage
    snapshots (RET0/250/500/750/1000, protocol section 6.2). An earlier version of this
    generator iterated only over ``CHECKPOINTS``, so the return snapshots silently
    vanished from the matrix - the figure looked complete while covering 10 of the 21
    evaluated checkpoints. Nothing in the output would have revealed the omission, so
    the label set is now derived from the rows themselves and the covered labels are
    reported back.
    """
    present = sorted({str(cp) for (_, cp, _, _, _) in means})
    ordered = [cp for cp in CHECKPOINTS if cp in present]
    ordered += sorted((cp for cp in present if cp not in CHECKPOINTS),
                      key=lambda cp: (int(cp[3:]) if cp.startswith("RET") and cp[3:].isdigit()
                                      else 10 ** 6, cp))
    rows: List[Dict[str, Any]] = []
    for order in ORDERS:
        seq = stage_sequence(list(CITIES), order)
        own = {str(s["city"]): f"M{s['stage']}" for s in seq}
        for method in METHODS:
            for city in CITIES:
                for cp in ordered:
                    vals = [means.get((method, cp, int(s), order, city)) for s in seeds]
                    vals = [v for v in vals if v is not None]
                    if not vals:
                        continue
                    rows.append({"order": ORDER_SHORT[order], "method": method, "city": city,
                                 "checkpoint": cp, "own_stage_checkpoint": own[city],
                                 "is_own_stage": cp == own[city],
                                 "is_return_snapshot": cp.startswith("RET"),
                                 "ADE_m_mean": float(np.mean(vals)), "n_seeds": len(vals)})
    write_csv(out_dir / "tables" / "stage_city_matrix.csv", rows)

    protocol_labels = [cp for cp in ordered if not cp.startswith("RET")]
    return_labels = [cp for cp in ordered if cp.startswith("RET")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    for ax, order in zip(axes, ORDERS):
        sub = [r for r in rows if r["order"] == ORDER_SHORT[order]]
        for method in METHODS:
            per_cp = []
            for cp in protocol_labels:
                vals = [r["ADE_m_mean"] for r in sub if r["method"] == method
                        and r["checkpoint"] == cp]
                per_cp.append(float(np.mean(vals)) if vals else float("nan"))
            ax.plot(protocol_labels, per_cp, marker="o", label=method,
                    color=METHOD_COLORS.get(method))
            ret_vals = []
            for cp in return_labels:
                vals = [r["ADE_m_mean"] for r in sub if r["method"] == method
                        and r["checkpoint"] == cp]
                ret_vals.append(float(np.mean(vals)) if vals else float("nan"))
            if return_labels and any(v == v for v in ret_vals):
                ax.plot(return_labels, ret_vals, marker="s", linestyle="--",
                        color=METHOD_COLORS.get(method), alpha=0.8)
        ax.set_title(f"{ORDER_SHORT[order]}: mean focal ADE over the four cities")
        ax.set_ylabel("ADE (m)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("checkpoint (dashed = return-stage snapshots)")
    fig.tight_layout()
    path = out_dir / "figures" / "fig1_stage_city_ade.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {"figure": str(path), "table": str(out_dir / "tables" / "stage_city_matrix.csv"),
            "n_rows": len(rows),
            "checkpoints_covered": ordered,
            "protocol_checkpoints": protocol_labels,
            "return_snapshots": return_labels,
            "n_checkpoints_covered": len(ordered)}


# --------------------------------------------------------------------------- #
# figure 2: retention vs adaptation
# --------------------------------------------------------------------------- #
def figure_retention_adaptation(rows, means, seeds, out_dir: Path) -> Dict[str, Any]:
    table: List[Dict[str, Any]] = []
    for order in ORDERS:
        seq = stage_sequence(list(CITIES), order)
        tau = {str(s["city"]): f"M{s['stage']}" for s in seq}
        old = [str(s["city"]) for s in seq[:3]]
        for seed in seeds:
            for method in METHODS:
                deltas = []
                for city in old:
                    final = means.get((method, PRIMARY_CHECKPOINT, int(seed), order, city))
                    first = means.get((method, tau[city], int(seed), order, city))
                    if final is None or first is None:
                        continue
                    deltas.append(final - first)
                if deltas:
                    table.append({"order": ORDER_SHORT[order], "seed": int(seed),
                                  "method": method, "old_cities": "|".join(old),
                                  "F_ADE_m": float(np.mean(deltas)), "n_cities": len(deltas)})
    write_csv(out_dir / "tables" / "retention_vs_adaptation.csv", table)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.18
    groups = [f"{ORDER_SHORT[o]}" for o in ORDERS]
    handles = []
    for i, method in enumerate(METHODS):
        vals = []
        errs = []
        for order in ORDERS:
            sub = [r["F_ADE_m"] for r in table
                   if r["method"] == method and r["order"] == ORDER_SHORT[order]]
            vals.append(float(np.mean(sub)) if sub else float("nan"))
            errs.append(float(np.std(sub, ddof=1)) if len(sub) > 1 else 0.0)
        x = np.arange(len(groups)) + (i - 1.5) * width
        bars = ax.bar(x, vals, width, yerr=errs, capsize=3, label=method,
                      color=METHOD_COLORS.get(method))
        handles.append(bars)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel("F = E[M3] - E[first learned]  (m)")
    ax.set_title("Retention loss on the old-city set (positive = worse than first learned)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / "figures" / "fig2_retention_vs_adaptation.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {"figure": str(path),
            "table": str(out_dir / "tables" / "retention_vs_adaptation.csv"),
            "n_rows": len(table)}


# --------------------------------------------------------------------------- #
# figure 3: return curve and replay exposure
# --------------------------------------------------------------------------- #
def figure_return_curve(rows, out_dir: Path) -> Dict[str, Any]:
    curve_rows: List[Dict[str, Any]] = []
    for order in ORDERS:
        seq = stage_sequence(list(CITIES), order)
        return_city = str(seq[-1]["city"])
        for snapshot in RETURN_SNAPSHOT_UPDATES:
            label = f"RET{snapshot}"
            for method in METHODS:
                vals = [float(r["ADE_m"]) for r in rows
                        if r["order"] == order and r["checkpoint"] == label
                        and r["method"] == method and r["eval_city"] == return_city
                        and not r.get("invalid_reason")]
                if vals:
                    curve_rows.append({"order": ORDER_SHORT[order],
                                       "updates_in_return_stage": snapshot,
                                       "method": method, "eval_city": return_city,
                                       "ADE_m_mean": float(np.mean(vals)), "n": len(vals)})
    write_csv(out_dir / "tables" / "return_curve.csv", curve_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, order in zip(axes, ORDERS):
        sub = [r for r in curve_rows if r["order"] == ORDER_SHORT[order]]
        for method in METHODS:
            pts = sorted([r for r in sub if r["method"] == method],
                         key=lambda r: r["updates_in_return_stage"])
            if not pts:
                continue
            ax.plot([p["updates_in_return_stage"] for p in pts],
                    [p["ADE_m_mean"] for p in pts], marker="o", label=method,
                    color=METHOD_COLORS.get(method))
        ax.set_title(f"{ORDER_SHORT[order]}: return stage on {return_city}")
        ax.set_xlabel("updates in the return stage")
        ax.set_ylabel("focal ADE (m)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / "figures" / "fig3_return_curve.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {"figure": str(path), "table": str(out_dir / "tables" / "return_curve.csv"),
            "n_rows": len(curve_rows), "return_cities": {
                ORDER_SHORT[o]: str(stage_sequence(list(CITIES), o)[-1]["city"])
                for o in ORDERS}}


def figure_replay_exposure(unit_results, out_dir: Path) -> Dict[str, Any]:
    table: List[Dict[str, Any]] = []
    for unit in unit_results:
        tag = unit.get("unit")
        for method, audit in (unit.get("replay_audit") or {}).items():
            table.append({
                "unit": tag, "method": method,
                "seen_count": audit.get("seen_count"),
                "content_hash": audit.get("content_hash"),
                "evictions": audit.get("evictions"),
                "replacements": audit.get("replacements"),
                "slots": audit.get("slots") or audit.get("n_slots"),
                "payload_bytes": audit.get("payload_bytes"),
                "capacity_bytes": audit.get("capacity_bytes"),
            })
    write_csv(out_dir / "tables" / "replay_exposure.csv", table)
    if not table:
        return {"table": str(out_dir / "tables" / "replay_exposure.csv"), "n_rows": 0,
                "figure": None, "note": "no replay audit rows were written by the run"}
    return {"table": str(out_dir / "tables" / "replay_exposure.csv"), "n_rows": len(table),
            "figure": None,
            "note": ("replay exposure is reported as a table, not a figure: the protocol asks "
                     "for the actual read counts and evictions, which a bar chart would only "
                     "coarsen")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E3 deliverable figures and tables")
    ap.add_argument("--out", default=str(ROOT / "results" / "formal_matrix"))
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    report_path = out_dir / "reports" / "formal_report.json"
    if not report_path.exists():
        raise SystemExit(f"no formal report at {report_path}; nothing to plot")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = load_rows(out_dir / "units")
    if not rows:
        raise SystemExit("no unit metric rows found")
    seeds = [int(s) for s in report["seeds"]]
    means = city_means(rows)
    out = {
        "artifact": "E3 deliverable tables and figures",
        "phase": "formal",
        "writing_authorized": False,
        "not_a_manuscript_section": True,
        "source_rows": len(rows),
        "seeds": seeds,
        "figure_1": stage_city_matrix(means, seeds, out_dir),
        "figure_2": figure_retention_adaptation(rows, means, seeds, out_dir),
        "figure_3": figure_return_curve(rows, out_dir),
        "replay_exposure": figure_replay_exposure(report.get("units") or [], out_dir),
    }
    (out_dir / "reports" / "tables_and_figures.json").write_text(
        json.dumps(out, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
