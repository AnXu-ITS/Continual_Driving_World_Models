"""Contract tests for the E3 formal delivery scripts.

The properties under test are the ones the delivery depends on:

* the independent recomputation reproduces the published primary effect from the
  scenario rows alone, and reports REVIEW when a row is altered;
* the rows carry the identity fields protocol section 12 requires, so a metric row
  can be located unambiguously;
* the package validator is INCOMPLETE without a report and FAILs on a broken gate,
  never silently passing.

Everything runs on synthetic rows in a workspace-local temp directory; no model,
no AV2 archive and no training is touched.
"""
from __future__ import annotations

import csv
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

EXT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = EXT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from src.config import (CHECKPOINTS, METHODS, ORDER_FORWARD, ORDER_REVERSE,  # noqa: E402
                        PRIMARY_CHECKPOINT, RETURN_SNAPSHOT_UPDATES)
from src.splits import stage_sequence  # noqa: E402

CITIES = ("PIT", "MIA", "ATX", "DTW")
ORDERS = (ORDER_FORWARD, ORDER_REVERSE)
SEEDS = (71001, 71002)
COLUMNS = ("protocol_hash", "source_hash", "split_hash", "seed", "order", "method",
           "checkpoint", "eval_city", "scenario_id", "provenance_group_id",
           "target_track_id", "ADE_m", "FDE_m", "error_1s_m", "error_3s_m",
           "valid_future_count", "focal_type", "aux_count", "aux_rmse", "invalid_reason")


def _import(name: str):
    return importlib.import_module(name)


def _rows() -> List[Dict[str, Any]]:
    """A complete, plausible synthetic matrix: every (method, checkpoint, city) cell."""
    rng = np.random.default_rng(3)
    rows: List[Dict[str, Any]] = []
    for seed in SEEDS:
        for order in ORDERS:
            seq = stage_sequence(list(CITIES), order)
            own = {str(s["city"]): f"M{s['stage']}" for s in seq}
            for method in METHODS:
                bias = {"Frozen": 0.6, "Sequential": -0.1, "FIFO": 0.05,
                        "Reservoir": 0.0}[method]
                for city in CITIES:
                    for cp in CHECKPOINTS:
                        learned = int(cp[1:]) >= int(own[city][1:])
                        base = 3.0 + bias + (0.0 if learned else 3.0)
                        for scenario in range(3):
                            ade = float(base + rng.normal(0, 0.2))
                            rows.append({
                                "protocol_hash": "0de8f206", "source_hash": "s",
                                "split_hash": "ff646676", "seed": seed, "order": order,
                                "method": method, "checkpoint": cp, "eval_city": city,
                                "scenario_id": f"{seed}-{order[:1]}-{city}-{cp}-{scenario}",
                                # A provenance group belongs to the SCENARIO SET, not to a
                                # seed, an order or a method: the crossed bootstrap keeps
                                # one group draw per city and reuses it across every seed,
                                # order, method and checkpoint. A fixture whose groups vary
                                # by seed or order makes that reuse impossible and the
                                # bootstrap fails - which is exactly what it did first.
                                "provenance_group_id": f"g{city}{scenario}",
                                "target_track_id": "t", "ADE_m": ade,
                                "FDE_m": ade * 2.5, "error_1s_m": ade / 6,
                                "error_3s_m": ade / 2, "valid_future_count": 60,
                                "focal_type": "vehicle", "aux_count": 4,
                                "aux_rmse": ade, "invalid_reason": "",
                            })
    return rows


def _write_units(root: Path, rows: List[Dict[str, Any]]) -> Path:
    units = root / "units"
    units.mkdir(parents=True, exist_ok=True)
    by_unit: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_unit.setdefault(f"{r['order']}_seed{r['seed']}", []).append(r)
    for unit, unit_rows in by_unit.items():
        with (units / f"{unit}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(COLUMNS))
            writer.writeheader()
            for r in unit_rows:
                writer.writerow(r)
    return root


def _report_from_rows(rows: List[Dict[str, Any]], resamples: int = 200) -> Dict[str, Any]:
    """Build the report the same way the driver does, from the same rows.

    ``resamples`` is explicit so a test can recompute at the same count: the
    interval depends on how many resamples were drawn, and comparing intervals
    across different counts would report a mismatch that is not one.
    """
    st = importlib.import_module("src.statistics")
    point = st.paired_effect_from_rows(rows, "FIFO", "Reservoir", list(CITIES),
                                       list(SEEDS), list(ORDERS),
                                       checkpoint=PRIMARY_CHECKPOINT, metric="ADE_m")
    boot = st.bootstrap_from_rows(rows, "FIFO", "Reservoir", list(CITIES), list(SEEDS),
                                  list(ORDERS), checkpoint=PRIMARY_CHECKPOINT,
                                  metric="ADE_m", resamples=int(resamples))
    fde = st.paired_effect_from_rows(rows, "FIFO", "Reservoir", list(CITIES),
                                     list(SEEDS), list(ORDERS),
                                     checkpoint=PRIMARY_CHECKPOINT, metric="FDE_m")
    perseed = {int(s): st.paired_effect_from_rows(rows, "FIFO", "Reservoir", list(CITIES),
                                                  [int(s)], list(ORDERS),
                                                  checkpoint=PRIMARY_CHECKPOINT,
                                                  metric="ADE_m") for s in SEEDS}
    return {
        "artifact": "E3 formal matrix report", "phase": "formal",
        "seeds": list(SEEDS), "orders": list(ORDERS), "writing_authorized": False,
        "primary_contrast": {
            "point": point,
            "per_seed": perseed,
            "bootstrap": {"point": boot["point"], "ci_low": boot["ci_low"],
                          "ci_high": boot["ci_high"], "resamples": int(resamples)},
            "fde_secondary": {"point": fde},
        },
    }


def _prepare(root: Path, rows: List[Dict[str, Any]], report_rows: List[Dict[str, Any]] | None = None,
             resamples: int = 200) -> Path:
    """Write the stored rows; the report may be built from a *different* row set.

    That is how the altered-row test works: the report records the honest numbers,
    the stored rows are then a corrupted version of them, and the recomputation has
    to notice. No file surgery is involved, so the test cannot pass because a
    rewrite silently failed.
    """
    _write_units(root, rows)
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "formal_report.json").write_text(
        json.dumps(_report_from_rows(report_rows if report_rows is not None else rows,
                                     resamples=resamples)), encoding="utf-8")
    (root / "freeze_verification.json").write_text(json.dumps({
        "protocol_hash_match": True, "source_tree_match": True,
    }), encoding="utf-8")
    (root / "formal_panel_gate.json").write_text(json.dumps({
        "verdict": "PASS", "split_manifest_hash_match": True,
        "inventory_hash_match": True,
    }), encoding="utf-8")
    return root


# --------------------------------------------------------------------------- #
# recomputation
# --------------------------------------------------------------------------- #
def test_recompute_reproduces_the_published_effect(tmp_path):
    rows = _rows()
    out = _prepare(tmp_path / "ok", rows)
    recompute = _import("recompute_formal")
    assert recompute.main(["--out", str(out), "--resamples", "200"]) == 0
    payload = json.loads((out / "reports" / "independent_recomputation.json")
                         .read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["source"]["model_loaded"] is False
    assert payload["source"]["training_rerun"] is False
    assert payload["checks"]["primary_point"]["delta"] == pytest.approx(0.0, abs=1e-12)
    assert payload["checks"]["bootstrap_point"]["delta"] == pytest.approx(0.0, abs=1e-12)
    # the effect is FIFO - Reservoir, and the fixture makes FIFO worse
    assert payload["point"] > 0


def test_recompute_reports_review_when_a_row_is_altered(tmp_path):
    honest = _rows()
    # Corrupt a row the published number actually depends on. The primary effect is
    # FIFO - Reservoir at M3 over the OLD cities, so altering a row of another method
    # or checkpoint would leave the headline number untouched and the test would be
    # vacuous - the same trap the statistics contract test fell into once already.
    order = ORDER_FORWARD
    old_city = str(stage_sequence(list(CITIES), order)[0]["city"])
    target = [r for r in honest if r["order"] == order and r["seed"] == SEEDS[0]
              and r["method"] == "FIFO" and r["checkpoint"] == PRIMARY_CHECKPOINT
              and r["eval_city"] == old_city]
    assert target, "fixture must contain the primary-contrast cell"
    # A scenario_id is unique per checkpoint in this fixture, so altering "the same
    # scenario" means every checkpoint's row for that scenario in that unit; matching
    # on one exact id would touch nothing and the test would pass vacuously.
    marker = f"-{old_city}-M3-"
    stored = []
    touched = 0
    for r in honest:
        if (r["order"] == order and r["seed"] == SEEDS[0] and r["method"] == "FIFO"
                and marker in r["scenario_id"]):
            r = dict(r)
            r["ADE_m"] = float(r["ADE_m"]) + 5.0
            touched += 1
        stored.append(r)
    assert touched, "the alteration must actually touch stored rows"

    out = _prepare(tmp_path / "bad", stored, report_rows=honest)
    recompute = _import("recompute_formal")
    assert recompute.main(["--out", str(out), "--resamples", "200"]) == 2
    payload = json.loads((out / "reports" / "independent_recomputation.json")
                         .read_text(encoding="utf-8"))
    assert payload["verdict"] == "REVIEW"
    assert payload["checks"]["primary_point"]["delta"] > 0


def test_recompute_refuses_an_empty_directory(tmp_path):
    out = tmp_path / "empty"
    (out / "units").mkdir(parents=True)
    (out / "reports").mkdir(parents=True)
    (out / "reports" / "formal_report.json").write_text(
        json.dumps({"seeds": list(SEEDS), "orders": list(ORDERS)}), encoding="utf-8")
    recompute = _import("recompute_formal")
    with pytest.raises(SystemExit):
        recompute.main(["--out", str(out)])


# --------------------------------------------------------------------------- #
# package validation
# --------------------------------------------------------------------------- #
def _add_deliverables(out: Path) -> None:
    """Write the non-report deliverables the package validator requires.

    ``reports/independent_recomputation.json`` is deliberately absent: the
    recomputation produces it, and a placeholder written afterwards would erase a
    real verdict (which is exactly how an earlier version of this fixture made the
    validator report "independent recomputation did not pass").
    """
    for rel in ("reports/primary_contrast.json", "reports/resource_report.json",
                "completion_manifest.json", "artifact_hashes.json",
                "run_attempt_index.json",
                "tables/stage_city_matrix.csv", "tables/retention_vs_adaptation.csv",
                "tables/return_curve.csv",
                "figures/fig1_stage_city_ade.png",
                "figures/fig2_retention_vs_adaptation.png",
                "figures/fig3_return_curve.png"):
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if rel.endswith(".json") else "x", encoding="utf-8")


def test_package_validation_passes_on_a_complete_package(tmp_path):
    rows = _rows()
    out = _prepare(tmp_path / "pkg", rows, resamples=10_000)
    # deliverables first: the recomputation writes the verdict file, so writing the
    # placeholders afterwards would erase the verdict it just produced
    _add_deliverables(out)
    recompute = _import("recompute_formal")
    recompute.main(["--out", str(out)])  # the frozen resample count
    validator = _import("validate_package")
    assert validator.main(["--out", str(out)]) == 0
    payload = json.loads((out / "PACKAGE_VALIDATION_FORMAL.json").read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["checks"]["sealed_panel_verdict"] == "PASS"
    assert payload["checks"]["writing_authorized_false"] is True


def test_package_validation_fails_on_a_broken_manifest_hash(tmp_path):
    rows = _rows()
    out = _prepare(tmp_path / "pkg_bad", rows, resamples=10_000)
    _add_deliverables(out)
    recompute = _import("recompute_formal")
    recompute.main(["--out", str(out)])
    gate = json.loads((out / "formal_panel_gate.json").read_text(encoding="utf-8"))
    gate["split_manifest_hash_match"] = False
    (out / "formal_panel_gate.json").write_text(json.dumps(gate), encoding="utf-8")
    validator = _import("validate_package")
    assert validator.main(["--out", str(out)]) == 2
    payload = json.loads((out / "PACKAGE_VALIDATION_FORMAL.json").read_text(encoding="utf-8"))
    assert payload["verdict"] == "FAIL"
    assert any("split manifest hash" in p for p in payload["problems"])


def test_package_validation_requires_row_identity_columns(tmp_path):
    rows = _rows()
    out = _prepare(tmp_path / "pkg_cols", rows, resamples=10_000)
    _add_deliverables(out)
    recompute = _import("recompute_formal")
    recompute.main(["--out", str(out)])
    path = sorted((out / "units").glob("*.csv"))[0]
    lines = path.read_text(encoding="utf-8").splitlines()
    header = [c for c in lines[0].split(",") if c != "provenance_group_id"]
    rebuilt = [",".join(header)]
    for line in lines[1:]:
        parts = line.split(",")
        rebuilt.append(",".join(p for p, name in zip(parts, lines[0].split(","))
                                if name != "provenance_group_id"))
    path.write_text("\n".join(rebuilt) + "\n", encoding="utf-8")
    validator = _import("validate_package")
    assert validator.main(["--out", str(out)]) == 2
    payload = json.loads((out / "PACKAGE_VALIDATION_FORMAL.json").read_text(encoding="utf-8"))
    assert any("lack" in p for p in payload["problems"])


def test_package_validation_reports_incomplete_without_a_report(tmp_path):
    out = tmp_path / "empty"
    out.mkdir()
    validator = _import("validate_package")
    assert validator.main(["--out", str(out)]) == 2
    payload = json.loads((out / "PACKAGE_VALIDATION_FORMAL.json").read_text(encoding="utf-8"))
    assert payload["verdict"] == "INCOMPLETE"
    assert any("no formal report" in p for p in payload["problems"])


def _formal_scale_rows() -> List[Dict[str, Any]]:
    """Rows carrying the FULL formal checkpoint structure, including RET snapshots.

    The smaller fixture only writes M0..M4, but the formal run also writes the five
    return-stage snapshots (RET0/250/500/750/1000). The delivery generator has to cope
    with that structure, and nothing else in the suite exercises it.
    """
    base = _rows()
    labels = [f"RET{u}" for u in RETURN_SNAPSHOT_UPDATES]
    extra: List[Dict[str, Any]] = []
    import random

    rng = random.Random(11)
    for r in base:
        for label in labels:
            q = dict(r)
            q["checkpoint"] = label
            q["scenario_id"] = f"{r['scenario_id']}-{label}"
            q["ADE_m"] = float(r["ADE_m"]) + rng.uniform(-0.2, 0.2)
            q["FDE_m"] = q["ADE_m"] * 2.5
            extra.append(q)
    return base + extra


def test_figures_handle_the_full_formal_checkpoint_structure(tmp_path):
    rows = _formal_scale_rows()
    out = _prepare(tmp_path / "scale", rows, resamples=200)
    figures = _import("make_figures")
    assert figures.main(["--out", str(out)]) == 0
    payload = json.loads((out / "reports" / "tables_and_figures.json")
                         .read_text(encoding="utf-8"))
    # 2 orders x 4 methods x 4 cities x (5 checkpoints + 5 return snapshots)
    assert payload["figure_1"]["n_rows"] == 2 * 4 * 4 * 10
    # the return curve must use the frozen five update points, not a subset
    curve = list(csv.DictReader((out / "tables" / "return_curve.csv")
                                .open(encoding="utf-8")))
    points = sorted({int(r["updates_in_return_stage"]) for r in curve})
    assert points == sorted(RETURN_SNAPSHOT_UPDATES)
    assert payload["figure_3"]["return_cities"] == {"O1": "PIT", "O2": "DTW"}
    for name in ("fig1_stage_city_ade.png", "fig2_retention_vs_adaptation.png",
                 "fig3_return_curve.png"):
        assert (out / "figures" / name).stat().st_size > 0


def test_figures_refuse_to_run_without_a_report(tmp_path):
    out = tmp_path / "noreport"
    out.mkdir()
    figures = _import("make_figures")
    with pytest.raises(SystemExit):
        figures.main(["--out", str(out)])


# --------------------------------------------------------------------------- #
# the stage x city matrix must cover every evaluated checkpoint
# --------------------------------------------------------------------------- #
def _formal_rows_module():
    import importlib.util

    ext = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_formal_ext",
                                                  ext / "scripts" / "run_formal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage_city_rows_include_the_return_snapshots():
    """A return snapshot is a full checkpoint and belongs in the stage x city matrix.

    This asserts an invariant that has now been broken twice in this code base - once in
    the E4 figure generator and once here - because both walked a module-level
    ``CHECKPOINTS`` constant instead of the checkpoints the run actually evaluated. On a
    real unit the broken version emitted 20 rows out of 40 and silently dropped every
    RET0/250/500/750/1000 snapshot. The test pins the invariant so the next rewrite of
    this function cannot reintroduce it quietly.
    """
    rf = _formal_rows_module()
    rows = _formal_scale_rows()          # carries M0..M4 and the five RET snapshots
    out = rf.stage_city_rows(rows, list(CITIES), list(ORDERS))
    labels = {r["checkpoint"] for r in out}
    for cp in CHECKPOINTS:
        assert cp in labels, f"protocol checkpoint {cp} missing from the matrix"
    for update in RETURN_SNAPSHOT_UPDATES:
        assert f"RET{update}" in labels, f"return snapshot RET{update} was dropped"
    assert sum(1 for r in out if r["is_return_snapshot"]) > 0
    # and the same data through the figure generator must agree on coverage.
    # city_means keys are (method, checkpoint, seed, order, city): the checkpoint is
    # index 1, not 3. Asking for the wrong slot compared checkpoints against order names
    # and made the assertion fail for a reason that was entirely my own indexing error.
    means = _import("make_figures").city_means(rows)
    keys = sorted({k[1] for k in means})
    assert set(keys) == labels, "the table and the figure disagree on which checkpoints exist"
