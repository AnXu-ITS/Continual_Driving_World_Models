"""E4 technical deliverables: the declared figure groups and the tables.

Section 19 of the protocol fixes the technical output set:

* long-horizon ``E_gap`` / success matrix - history ability and current adaptation,
* the standard-probe learning curves per method and age,
* the start/end/AULC decomposition,
* the R-vs-C 与 D-vs-R paired comparison,
* the stationary control,
* cost and maintenance accounting.

Two analysis-role rules are enforced here, not merely documented:

* ``E_gap`` is plotted **per mechanism** (section 8.3 forbids mixing two different
  driving-state sets into one column); a pooled line may only appear next to them
  and is labelled a mixture.
* the closed-loop behavioural panel reports **per-mechanism denominators**, with
  the primary pooled metric over A/C/D and mechanism B on its own axis.  B is
  never folded into the primary pooled number (freeze revision 4).

No prose, no Discussion.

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

MECHANISMS = ("A", "B", "C", "D")
PRIMARY_BEHAVIORAL = ("A", "C", "D")
METHODS = ("Frozen", "Sequential", "Reservoir", "DualMemoryInspired", "ReservoirCBPInspired")
METHOD_COLORS = {"Frozen": "#444444", "Sequential": "#1f77b4", "Reservoir": "#2ca02c",
                 "DualMemoryInspired": "#9467bd", "ReservoirCBPInspired": "#d62728"}
BEHAVIOR_COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "D": "#d62728"}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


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


def _fig(out_dir: Path, name: str, fig) -> str:
    path = out_dir / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------- #
# figure 1: history E_gap per mechanism over training age
# --------------------------------------------------------------------------- #
def figure_history(history_rows, out_dir: Path) -> Dict[str, Any]:
    table: List[Dict[str, Any]] = []
    ages = sorted({int(r["age"]) for r in history_rows})
    for method in METHODS:
        for age in ages:
            sub = [r for r in history_rows if r["method"] == method and int(r["age"]) == age]
            if not sub:
                continue
            per_mech = {m: float(np.mean([float(r["per_mechanism"][m]) for r in sub
                                          if m in r["per_mechanism"]]))
                        for m in MECHANISMS if sub and m in sub[0]["per_mechanism"]}
            table.append({"method": method, "age": age,
                          "E_gap_mixture_all_mechanisms": float(np.mean(
                              [float(r["E_gap"]) for r in sub])),
                          **{f"E_gap_{m}": per_mech.get(m, float("nan"))
                             for m in MECHANISMS},
                          "n": len(sub)})
    write_csv(out_dir / "tables" / "history_e_gap.csv", table)

    fig, axes = plt.subplots(1, len(MECHANISMS) + 1, figsize=(4 * (len(MECHANISMS) + 1), 3.8),
                             sharey=True)
    for ax, mech in zip(axes, MECHANISMS):
        for method in METHODS:
            pts = sorted([r for r in table if r["method"] == method],
                         key=lambda r: r["age"])
            if not pts:
                continue
            ax.plot([p["age"] for p in pts], [p[f"E_gap_{mech}"] for p in pts],
                    marker="o", label=method, color=METHOD_COLORS.get(method))
        ax.set_title(f"mechanism {mech}")
        ax.set_xlabel("training age (blocks)")
        ax.grid(alpha=0.3)
    ax = axes[-1]
    for method in METHODS:
        pts = sorted([r for r in table if r["method"] == method], key=lambda r: r["age"])
        if not pts:
            continue
        ax.plot([p["age"] for p in pts], [p["E_gap_mixture_all_mechanisms"] for p in pts],
                marker="o", linestyle="--", label=method, color=METHOD_COLORS.get(method))
    ax.set_title("mixture over A/B/C/D (labelled mixture)")
    ax.set_xlabel("training age (blocks)")
    ax.grid(alpha=0.3)
    axes[0].set_ylabel("E_gap (m)")
    axes[0].legend(fontsize=7)
    return {"figure": _fig(out_dir, "fig1_history_e_gap_per_mechanism.png", fig),
            "table": str(out_dir / "tables" / "history_e_gap.csv"), "n_rows": len(table),
            "note": ("one panel per mechanism, because section 8.3 forbids mixing two "
                     "driving-state sets into one column; the dashed panel is the mixture and "
                     "is labelled as such")}


# --------------------------------------------------------------------------- #
# figure 2: standard probe curves
# --------------------------------------------------------------------------- #
def figure_probe_curves(probe_stats, out_dir: Path) -> Dict[str, Any]:
    curves = (probe_stats or {}).get("curves") or []
    table: List[Dict[str, Any]] = []
    for c in curves:
        table.append({"seed": c["seed"], "order": c["order"], "method": c["method"],
                      "age": c["age"], "probe": c["probe"],
                      "E_of_0": c["E_of_0"], "E_of_U": c["E_of_U"],
                      "absolute_improvement": c["absolute_improvement"], "aulc": c["aulc"],
                      "curve_reused": c.get("curve_reused")})
    write_csv(out_dir / "tables" / "probe_curves.csv", table)
    if not table:
        return {"figure": None, "table": str(out_dir / "tables" / "probe_curves.csv"),
                "n_rows": 0, "note": "no probe curves available"}

    probes = sorted({c["probe"] for c in curves})
    fig, axes = plt.subplots(len(probes), 1, figsize=(7.5, 3.6 * len(probes)), squeeze=False)
    for ax, probe in zip(axes[:, 0], probes):
        for method in METHODS:
            for age in sorted({c["age"] for c in curves if c["probe"] == probe}):
                pts = sorted([c for c in curves
                              if c["probe"] == probe and c["method"] == method
                              and int(c["age"]) == int(age)],
                             key=lambda c: c["update_points"][0])
                if not pts:
                    continue
                xs = pts[0]["update_points"]
                ys = [float(np.mean([p["E_gap"][i] for p in pts])) for i in range(len(xs))]
                ax.plot(xs, ys, marker=".", color=METHOD_COLORS.get(method),
                        alpha=0.35 + 0.13 * (int(age) / max(1, max(
                            c["age"] for c in curves if c["probe"] == probe))),
                        label=f"{method} age{age}")
        ax.set_title(f"standard probe {probe}: E_gap over adaptation updates")
        ax.set_xlabel("probe adaptation updates (u)")
        ax.set_ylabel("E_gap (m)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
    return {"figure": _fig(out_dir, "fig2_probe_curves.png", fig),
            "table": str(out_dir / "tables" / "probe_curves.csv"), "n_rows": len(table)}


# --------------------------------------------------------------------------- #
# figure 3: AULC start/end decomposition and DltaP
# --------------------------------------------------------------------------- #
def figure_probe_decomposition(probe_stats, out_dir: Path) -> Dict[str, Any]:
    curves = (probe_stats or {}).get("curves") or []
    ages = sorted({int(c["age"]) for c in curves})
    table: List[Dict[str, Any]] = []
    for method in METHODS:
        for age in ages:
            sub = [c for c in curves if c["method"] == method and int(c["age"]) == age]
            if not sub:
                continue
            table.append({"method": method, "age": age,
                          "aulc_mean": float(np.mean([c["aulc"] for c in sub])),
                          "E0_mean": float(np.mean([c["E_of_0"] for c in sub])),
                          "EU_mean": float(np.mean([c["E_of_U"] for c in sub])),
                          "absolute_improvement_mean": float(np.mean(
                              [c["absolute_improvement"] for c in sub])),
                          "n_curves": len(sub)})
    write_csv(out_dir / "tables" / "probe_aulc_decomposition.csv", table)
    if not table:
        return {"figure": None, "table": str(out_dir / "tables" / "probe_aulc_decomposition.csv"),
                "n_rows": 0, "note": "no probe curves available"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for method in METHODS:
        pts = sorted([r for r in table if r["method"] == method], key=lambda r: r["age"])
        if not pts:
            continue
        ax.plot([p["age"] for p in pts], [p["aulc_mean"] for p in pts], marker="o",
                label=method, color=METHOD_COLORS.get(method))
    ax.set_title("C = normalised trapezoidal AULC of the probe curve")
    ax.set_xlabel("training age (blocks)")
    ax.set_ylabel("AULC (m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    width = 0.35
    for i, method in enumerate(("Reservoir", "ReservoirCBPInspired")):
        pts = sorted([r for r in table if r["method"] == method], key=lambda r: r["age"])
        if not pts:
            continue
        xs = np.arange(len(pts)) + (i - 0.5) * width
        ax.bar(xs, [p["absolute_improvement_mean"] for p in pts], width, label=method,
               color=METHOD_COLORS.get(method))
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(ages)))
    ax.set_xticklabels([f"age{a}" for a in ages])
    ax.set_title("absolute improvement E(0) - E(U)")
    ax.set_ylabel("m")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)
    return {"figure": _fig(out_dir, "fig3_probe_aulc_decomposition.png", fig),
            "table": str(out_dir / "tables" / "probe_aulc_decomposition.csv"),
            "n_rows": len(table),
            "note": ("AULC is never reported alone: E(0), E(U) and the absolute improvement "
                     "travel with it, as section 9.5 requires")}


# --------------------------------------------------------------------------- #
# figure 4: closed-loop behavioural panel with B separate
# --------------------------------------------------------------------------- #
def figure_behavior(behavior_rows, out_dir: Path) -> Dict[str, Any]:
    table: List[Dict[str, Any]] = []
    for r in behavior_rows:
        per = r["per_mechanism"]
        row = {"seed": r["seed"], "order": r["order"], "method": r["method"], "age": r["age"],
               "primary_pooled_ACD": float(r["primary_pooled"]["success_ratio"]),
               "primary_pooled_mechanisms": "|".join(r.get("primary_pooled_mechanisms") or []),
               "mixture_all_four": float(r["pooled_all_mechanisms_mixture"]["success_ratio"]),
               "controller": r.get("controller"),
               "reused": r.get("closed_loop_reused_from_identical_state")}
        for m in MECHANISMS:
            if m in per:
                row[f"success_{m}"] = float(per[m]["success_ratio"])
                row[f"n_{m}"] = float(per[m]["n_total"])
                row[f"timeout_{m}"] = float(per[m]["n_timeout"])
                row[f"collision_{m}"] = float(per[m]["n_collision"])
                row[f"tailgate_{m}"] = float(per[m]["n_tailgate"])
        table.append(row)
    write_csv(out_dir / "tables" / "closed_loop_behavior.csv", table)
    if not table:
        return {"figure": None, "table": str(out_dir / "tables" / "closed_loop_behavior.csv"),
                "n_rows": 0, "note": "no closed-loop rows available"}

    ages = sorted({int(r["age"]) for r in behavior_rows})
    age20 = [r for r in behavior_rows if int(r["age"]) == max(ages)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    width = 0.18
    for i, m in enumerate(MECHANISMS):
        vals, errs = [], []
        for method in METHODS:
            sub = [float(r["per_mechanism"][m]["success_ratio"]) for r in age20
                   if r["method"] == method and m in r["per_mechanism"]]
            vals.append(float(np.mean(sub)) if sub else float("nan"))
            errs.append(float(np.std(sub, ddof=1)) if len(sub) > 1 else 0.0)
        xs = np.arange(len(METHODS)) + (i - 1.5) * width
        ax.bar(xs, vals, width, yerr=errs, capsize=2, label=f"{m}", color=BEHAVIOR_COLORS[m])
    xs = np.arange(len(METHODS))
    primary = []
    for method in METHODS:
        sub = [float(r["primary_pooled"]["success_ratio"]) for r in age20
               if r["method"] == method]
        primary.append(float(np.mean(sub)) if sub else float("nan"))
    ax.plot(xs, primary, "k^--", label="primary pooled A/C/D", markersize=6)
    ax.set_xticks(xs)
    ax.set_xticklabels(METHODS, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("merge success ratio")
    ax.set_title(f"closed-loop behaviour at age {max(ages)}, per mechanism")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)

    ax = axes[1]
    for method in METHODS:
        pts = sorted([r for r in behavior_rows if r["method"] == method],
                     key=lambda r: int(r["age"]))
        if not pts:
            continue
        by_age: Dict[int, List[float]] = {}
        for r in pts:
            by_age.setdefault(int(r["age"]), []).append(float(r["primary_pooled"]["success_ratio"]))
        ax.plot(sorted(by_age), [float(np.mean(by_age[a])) for a in sorted(by_age)],
                marker="o", label=method, color=METHOD_COLORS.get(method))
    ax.set_xlabel("training age (blocks)")
    ax.set_ylabel("primary pooled A/C/D success ratio")
    ax.set_title("primary pooled behavioural metric (B excluded by design)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    return {"figure": _fig(out_dir, "fig4_closed_loop_behavior.png", fig),
            "table": str(out_dir / "tables" / "closed_loop_behavior.csv"), "n_rows": len(table),
            "mechanism_B_inside_primary_pool": any(
                "B" in (r.get("primary_pooled_mechanisms") or []) for r in behavior_rows),
            "note": ("B is drawn as its own bar and never enters the black primary line; the "
                     "table carries every per-mechanism denominator (timeout, collision, "
                     "tailgate) that section 8.3 requires")}


# --------------------------------------------------------------------------- #
# figure 5: stationary control and maintenance cost
# --------------------------------------------------------------------------- #
def figure_stationary(history_rows, out_dir: Path) -> Dict[str, Any]:
    stationary = [r for r in history_rows if str(r["order"]).upper().startswith("A20")]
    if not stationary:
        return {"figure": None, "table": None, "n_rows": 0,
                "note": "the A20 stationary control rows are not present in this run"}
    table: List[Dict[str, Any]] = []
    for method in METHODS:
        for age in sorted({int(r["age"]) for r in stationary}):
            sub = [r for r in stationary if r["method"] == method and int(r["age"]) == age]
            if not sub:
                continue
            table.append({"method": method, "age": age,
                          "E_gap": float(np.mean([float(r["E_gap"]) for r in sub])),
                          **{f"E_gap_{m}": float(np.mean([float(r["per_mechanism"][m])
                                                          for r in sub if m in r["per_mechanism"]]))
                             for m in MECHANISMS},
                          "n": len(sub)})
    write_csv(out_dir / "tables" / "stationary_control.csv", table)
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in METHODS:
        pts = sorted([r for r in table if r["method"] == method], key=lambda r: r["age"])
        if not pts:
            continue
        ax.plot([p["age"] for p in pts], [p["E_gap"] for p in pts], marker="o",
                label=method, color=METHOD_COLORS.get(method))
    ax.set_xlabel("training age (blocks), all-A schedule")
    ax.set_ylabel("E_gap (m, mixture over A/B/C/D)")
    ax.set_title("A20 stationary control: training age without mechanism change")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    return {"figure": _fig(out_dir, "fig5_stationary_control.png", fig),
            "table": str(out_dir / "tables" / "stationary_control.csv"), "n_rows": len(table),
            "purpose": ("separates 'training age' from 'continual non-stationarity'; it is a "
                        "diagnostic, never a fifth method")}


def figure_cost(report, out_dir: Path) -> Dict[str, Any]:
    resources = report.get("resources") or {}
    table = [{"unit": u, "train_seconds": resources.get("train_seconds_per_unit", {}).get(u),
              "collect_seconds": resources.get("collect_seconds_per_unit", {}).get(u)}
             for u in sorted(set(list((resources.get("train_seconds_per_unit") or {}).keys())
                                 + list((resources.get("collect_seconds_per_unit") or {}).keys())))]
    write_csv(out_dir / "tables" / "cost_accounting.csv", table)
    if not table:
        return {"figure": None, "table": str(out_dir / "tables" / "cost_accounting.csv"),
                "n_rows": 0}
    fig, ax = plt.subplots(figsize=(max(8, 0.45 * len(table)), 4))
    xs = np.arange(len(table))
    ax.bar(xs - 0.2, [t["collect_seconds"] or 0 for t in table], 0.4, label="collection")
    ax.bar(xs + 0.2, [t["train_seconds"] or 0 for t in table], 0.4, label="training")
    ax.set_xticks(xs)
    ax.set_xticklabels([t["unit"] for t in table], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("seconds")
    ax.set_title("measured cost per unit (SUMO collection and GPU training are separated)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    return {"figure": _fig(out_dir, "fig6_cost_accounting.png", fig),
            "table": str(out_dir / "tables" / "cost_accounting.csv"), "n_rows": len(table)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E4 deliverable figures and tables")
    ap.add_argument("--out", default=str(ROOT / "results" / "formal_matrix"))
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    report = load_json(out_dir / "reports" / "formal_report.json")
    if report is None:
        raise SystemExit(f"no formal report under {out_dir / 'reports'}; nothing to plot")
    history_rows = load_json(out_dir / "history_eval.json") or []
    behavior_rows = load_json(out_dir / "behavior_eval.json") or []
    probe_stats = report.get("probe_statistics") or load_json(
        out_dir / "reports" / "probe_statistics.json") or {}

    out = {
        "artifact": "E4 deliverable tables and figures",
        "phase": "formal",
        "writing_authorized": False,
        "not_a_manuscript_section": True,
        "history_cells": len(history_rows),
        "behavior_cells": len(behavior_rows),
        "probe_curves": len(probe_stats.get("curves") or []),
        "figure_history": figure_history(history_rows, out_dir),
        "figure_probe_curves": figure_probe_curves(probe_stats, out_dir),
        "figure_probe_decomposition": figure_probe_decomposition(probe_stats, out_dir),
        "figure_behavior": figure_behavior(behavior_rows, out_dir),
        "figure_stationary": figure_stationary(history_rows, out_dir),
        "figure_cost": figure_cost(report, out_dir),
        "role_assertions": {
            "primary_pooled_behavioral_mechanisms": list(PRIMARY_BEHAVIORAL),
            "mechanism_B_reported_separately": True,
            "mechanism_B_inside_primary_pool": any(
                "B" in (r.get("primary_pooled_mechanisms") or []) for r in behavior_rows),
            "prediction_E_gap_plotted_per_mechanism": True,
        },
    }
    (out_dir / "reports" / "tables_and_figures.json").write_text(
        json.dumps(out, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
