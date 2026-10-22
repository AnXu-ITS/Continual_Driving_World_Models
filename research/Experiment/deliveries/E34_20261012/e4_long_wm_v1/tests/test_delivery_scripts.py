"""Contract tests for the E4 formal delivery scripts.

These lock the properties that the delivery actually depends on:

* the independent recomputation reproduces the reported probe statistics and the
  history ``E_gap`` mixture from the stored rows, and **fails** when it cannot;
* the analysis role of mechanism B is enforced, not merely documented: a package
  whose behavioural panel puts B inside the primary pooled number must be
  rejected, both by the recomputation verdict and by the package validator;
* the figure/table generator refuses to invent output when no formal report exists.

Everything runs on synthetic rows in a workspace-local temp directory; no real
run, model or SUMO process is touched.
"""
from __future__ import annotations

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

MECHANISMS = ("A", "B", "C", "D")
PRIMARY_BEHAVIORAL = ("A", "C", "D")
METHODS = ("Frozen", "Sequential", "Reservoir", "DualMemoryInspired", "ReservoirCBPInspired")
PROBE_AGES = (0, 4, 8, 12, 20)
PROBE_UPDATES = (0, 50, 100, 250, 500)


def _import(name: str):
    return importlib.import_module(name)


# --------------------------------------------------------------------------- #
# synthetic rows
# --------------------------------------------------------------------------- #
def _probe_rows(seed: int = 81001, order: str = "O1") -> List[Dict[str, Any]]:
    """Probe rows on the frozen grid, with a known CBP advantage."""
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(0)
    for method in METHODS:
        for age in PROBE_AGES:
            for probe in ("P1", "P2"):
                base = 2.0 + (0.05 if method == "ReservoirCBPInspired" else 0.0) * age
                for u in PROBE_UPDATES:
                    rows.append({
                        "seed": seed, "order": order, "method": method, "age": age,
                        "probe": probe, "update_index": u,
                        "E_gap": float(base + 0.002 * u + rng.normal(0, 1e-6)),
                    })
    return rows


def _behavior_rows(seed: int = 81001, order: str = "O1",
                   b_in_primary: bool = False) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method in METHODS:
        for age in PROBE_AGES:
            per = {}
            for m in MECHANISMS:
                ratio = 0.0 if m == "B" else 0.5
                per[m] = {"n_total": 40.0, "n_merged": 40.0 * ratio,
                          "success_ratio": ratio, "n_timeout": 40.0 * (1 - ratio),
                          "n_collision": 0.0, "n_tailgate": 0.0,
                          "n_abnormal_removal": 0.0, "n_command_constrained": 0.0,
                          "n_collector_cutoff": 0.0, "n_normal_arrival": 0.0}
            primary = [per[m]["success_ratio"] for m in PRIMARY_BEHAVIORAL]
            declared = (["A", "B", "C", "D"] if b_in_primary
                        else list(PRIMARY_BEHAVIORAL))
            rows.append({
                "seed": seed, "order": order, "method": method, "age": age,
                "state_hash": f"{method}-{age}",
                "closed_loop_reused_from_identical_state": False,
                "closed_loop_seconds": 12.0,
                "per_mechanism": per,
                "primary_pooled": {"success_ratio": float(np.mean(primary)),
                                   "n_total": 120.0},
                "pooled_all_mechanisms_mixture": {
                    "success_ratio": float(np.mean([per[m]["success_ratio"]
                                                    for m in MECHANISMS])),
                    "n_total": 160.0},
                "primary_pooled_mechanisms": declared,
                "mechanism_B_separate": per["B"],
                "controller": "frozen_planner",
            })
    return rows


def _history_rows(seed: int = 81001, order: str = "O1") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method in METHODS:
        for age in PROBE_AGES:
            per = {m: 1.0 + 0.1 * i for i, m in enumerate(MECHANISMS)}
            rows.append({"seed": seed, "order": order, "method": method, "age": age,
                         "E_gap": float(np.mean(list(per.values()))),
                         "per_mechanism": per})
    return rows


def _write_result_dir(root: Path, b_in_primary: bool = False,
                      corrupt_history: bool = False,
                      extra_orders: tuple = ()) -> Path:
    (root / "reports").mkdir(parents=True, exist_ok=True)
    probe_rows = _probe_rows()
    behavior = _behavior_rows(b_in_primary=b_in_primary)
    history = _history_rows()
    for order in extra_orders:
        behavior.extend(_behavior_rows(order=order, b_in_primary=b_in_primary))
        history.extend(_history_rows(order=order))
    if corrupt_history:
        history[0]["E_gap"] = float(history[0]["E_gap"]) + 1.0

    recompute = _import("recompute_formal")
    aulc, curves = recompute.recompute_curves(probe_rows)
    dp = recompute.recompute_delta_p(aulc, [81001], ["O1"], ["P1", "P2"],
                                     list(PROBE_AGES))
    report = {
        "artifact": "E4 formal matrix report",
        "phase": "formal",
        "seeds": [81001], "orders": ["O1"],
        "writing_authorized": False,
        "probe_statistics": {
            "curves": curves,
            "delta_P": {"per_seed_bundle": dp["delta_P_per_seed"],
                        "seed_bundle_mean": dp["delta_P_mean"],
                        "bootstrap": dp["bootstrap"]},
        },
    }
    (root / "reports" / "formal_report.json").write_text(
        json.dumps(report, default=str), encoding="utf-8")
    (root / "behavior_eval.json").write_text(json.dumps(behavior), encoding="utf-8")
    (root / "history_eval.json").write_text(json.dumps(history), encoding="utf-8")
    (root / "probe_seed_81001.json").write_text(
        json.dumps({"rows": probe_rows}), encoding="utf-8")
    return root


# --------------------------------------------------------------------------- #
# recomputation
# --------------------------------------------------------------------------- #
def test_recompute_passes_on_a_consistent_package(tmp_path):
    out = _write_result_dir(tmp_path / "ok")
    recompute = _import("recompute_formal")
    rc = recompute.main(["--out", str(out)])
    assert rc == 0
    payload = json.loads((out / "reports" / "independent_recomputation.json")
                         .read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["source"]["model_loaded"] is False
    assert payload["source"]["training_rerun"] is False
    assert payload["checks"]["history_E_gap_max_abs_delta"] == pytest.approx(0.0)
    assert payload["behavior"]["mechanism_B_inside_primary_pool"] is False


def test_recompute_reports_review_when_history_mixture_is_wrong(tmp_path):
    out = _write_result_dir(tmp_path / "bad", corrupt_history=True)
    recompute = _import("recompute_formal")
    assert recompute.main(["--out", str(out)]) == 2
    payload = json.loads((out / "reports" / "independent_recomputation.json")
                         .read_text(encoding="utf-8"))
    assert payload["verdict"] == "REVIEW"


def test_recompute_primary_pool_is_ACD_and_excludes_B(tmp_path):
    out = _write_result_dir(tmp_path / "acd")
    recompute = _import("recompute_formal")
    recompute.main(["--out", str(out)])
    payload = json.loads((out / "reports" / "independent_recomputation.json")
                         .read_text(encoding="utf-8"))
    assert payload["behavior"]["primary_pool_mechanisms"] == list(PRIMARY_BEHAVIORAL)
    # B is zero by construction in the fixture, so an A/B/C/D pool would be lower.
    for method, value in payload["behavior"]["primary_pooled_age20_by_method"].items():
        assert value == pytest.approx(0.5)
    assert all(v == pytest.approx(0.0)
               for v in payload["behavior"]["mechanism_B_age20_by_method"].values())


def test_recompute_flags_B_inside_the_primary_pool(tmp_path):
    out = _write_result_dir(tmp_path / "smuggled", b_in_primary=True)
    recompute = _import("recompute_formal")
    assert recompute.main(["--out", str(out)]) == 2
    payload = json.loads((out / "reports" / "independent_recomputation.json")
                         .read_text(encoding="utf-8"))
    assert payload["behavior"]["mechanism_B_inside_primary_pool"] is True
    assert payload["checks"]["mechanism_B_inside_primary_pool"] is True
    assert payload["verdict"] == "REVIEW"


# --------------------------------------------------------------------------- #
# package validation
# --------------------------------------------------------------------------- #
def _full_package(root: Path, b_in_primary: bool = False) -> Path:
    out = _write_result_dir(root, b_in_primary=b_in_primary)
    (out / "tables").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "units").mkdir(exist_ok=True)
    (out / "checkpoints" / "O1_81001").mkdir(parents=True, exist_ok=True)
    recompute = _import("recompute_formal")
    recompute.main(["--out", str(out)])
    for rel in ("completion_manifest.json", "artifact_hashes.json",
                "run_attempt_index.json"):
        (out / rel).write_text("{}", encoding="utf-8")
    for rel in ("reports/probe_statistics.json", "reports/primary_summary.json",
                "reports/resource_report.json"):
        (out / rel).write_text(json.dumps({"curves": []}), encoding="utf-8")
    (out / "freeze_verification.json").write_text(json.dumps({
        "analysis_spec_match": True, "data_manifest_match": True,
        "source_tree_match": True, "freeze_revision": 4,
        "runner": {"sha256": "deadbeef"},
    }), encoding="utf-8")
    for rel in ("tables/history_e_gap.csv", "tables/probe_curves.csv",
                "tables/probe_aulc_decomposition.csv", "tables/closed_loop_behavior.csv",
                "figures/fig1_history_e_gap_per_mechanism.png",
                "figures/fig2_probe_curves.png",
                "figures/fig3_probe_aulc_decomposition.png",
                "figures/fig4_closed_loop_behavior.png",
                "checkpoints/O1_81001/age20.pt"):
        (out / rel).write_text("x", encoding="utf-8")
    (out / "units" / "O1_81001.json").write_text(json.dumps({
        "unit": "O1_81001", "n_blocks": 20, "transitions_per_block": 20000,
        "updates_per_method": {"Reservoir": 10000}, "frozen_never_changed": True,
        "checkpoint_ages": [0, 4, 8, 12, 20],
    }), encoding="utf-8")
    return out


def test_package_validation_accepts_a_complete_package(tmp_path):
    out = _full_package(tmp_path / "pkg")
    validator = _import("validate_package")
    assert validator.main(["--out", str(out)]) == 0
    payload = json.loads((out / "PACKAGE_VALIDATION_FORMAL.json").read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["checks"]["mechanism_B_inside_primary_pool"] is False


def test_package_validation_rejects_B_in_the_primary_pool(tmp_path):
    out = _full_package(tmp_path / "pkg_bad", b_in_primary=True)
    validator = _import("validate_package")
    assert validator.main(["--out", str(out)]) == 2
    payload = json.loads((out / "PACKAGE_VALIDATION_FORMAL.json").read_text(encoding="utf-8"))
    assert payload["verdict"] == "FAIL"
    assert any("mechanism B appears inside the primary pooled" in p
               for p in payload["problems"])
    assert any("not exactly A/C/D" in p for p in payload["problems"])


def test_package_validation_reports_incomplete_without_a_report(tmp_path):
    out = tmp_path / "empty"
    out.mkdir()
    validator = _import("validate_package")
    assert validator.main(["--out", str(out)]) == 2
    payload = json.loads((out / "PACKAGE_VALIDATION_FORMAL.json").read_text(encoding="utf-8"))
    assert payload["verdict"] == "INCOMPLETE"
    assert any("no formal report" in p for p in payload["problems"])


def test_figures_handle_the_full_formal_structure(tmp_path):
    """The generator must cover what the run actually produces, not a subset.

    A sibling defect on the E3 side is the reason this test exists: a generator that
    iterated a module constant silently dropped the return-stage checkpoints, and the
    output looked complete. Here the checks are that all five behavioural ages reach
    the figures, all five frozen probe update points reach the curves, and the A20
    stationary control gets its own figure.
    """
    out = _write_result_dir(tmp_path / "scale", b_in_primary=False,
                             extra_orders=("A20",))
    (out / "reports").mkdir(parents=True, exist_ok=True)
    curves = []
    for seed in (81001, 81002):
        for order in ("O1", "O2", "A20"):
            for method in METHODS:
                for age in PROBE_AGES:
                    for probe in ("P1", "P2"):
                        vals = [2.0 + 0.01 * i + 0.002 * u for i, u in enumerate(PROBE_UPDATES)]
                        curves.append({"seed": seed, "order": order, "method": method,
                                       "age": age, "probe": probe,
                                       "update_points": list(PROBE_UPDATES), "E_gap": vals,
                                       "E_of_0": vals[0], "E_of_U": vals[-1],
                                       "absolute_improvement": vals[0] - vals[-1],
                                       "aulc": float(np.mean(vals)), "curve_reused": False,
                                       "grid_matches_frozen": True})
    report = {
        "seeds": [81001, 81002], "orders": ["O1", "O2"],
        "probe_statistics": {"curves": curves},
        "resources": {"train_seconds_per_unit": {"O1_81001": 3600.0},
                      "collect_seconds_per_unit": {"O1_81001": 900.0}},
        "recomputation": {"verdict": "PASS"}, "writing_authorized": False,
    }
    (out / "reports" / "formal_report.json").write_text(json.dumps(report), encoding="utf-8")

    figures = _import("make_figures")
    assert figures.main(["--out", str(out)]) == 0
    payload = json.loads((out / "reports" / "tables_and_figures.json")
                         .read_text(encoding="utf-8"))
    assert payload["probe_curves"] == len(curves)
    assert payload["figure_probe_curves"]["n_rows"] == len(curves)
    assert payload["figure_behavior"]["mechanism_B_inside_primary_pool"] is False
    assert payload["role_assertions"]["mechanism_B_inside_primary_pool"] is False
    assert payload["role_assertions"]["primary_pooled_behavioral_mechanisms"] == ["A", "C", "D"]
    # the stationary control must produce its own figure rather than being skipped
    assert payload["figure_stationary"]["figure"] is not None
    assert payload["figure_stationary"]["n_rows"] > 0
    for name in ("fig1_history_e_gap_per_mechanism.png", "fig2_probe_curves.png",
                 "fig3_probe_aulc_decomposition.png", "fig4_closed_loop_behavior.png",
                 "fig5_stationary_control.png", "fig6_cost_accounting.png"):
        assert (out / "figures" / name).stat().st_size > 0, name


def test_figures_refuse_to_run_without_a_report(tmp_path):
    out = tmp_path / "noreport"
    out.mkdir()
    figures = _import("make_figures")
    with pytest.raises(SystemExit):
        figures.main(["--out", str(out)])

# --------------------------------------------------------------------------- #
# the no-exposure gate
# --------------------------------------------------------------------------- #
def _freeze_module():
    import importlib.util

    ext = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "freeze_protocol_ext", ext / "scripts" / "freeze_protocol.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_exposure_scan_flags_a_real_leaked_result(tmp_path):
    """A result-shaped file in a normal location must still fail the gate."""
    fp = _freeze_module()
    root = tmp_path / "ext"
    (root / "results" / "formal_matrix" / "reports").mkdir(parents=True)
    (root / "results" / "formal_matrix" / "reports" / "formal_report.json").write_text(
        json.dumps({"phase": "formal", "primary": 0.1}), encoding="utf-8")
    scan = fp.scan_for_formal_results(root)
    assert scan["clean"] is False
    assert any("formal_report.json" in f for f in scan["formal_result_files"])


def test_no_exposure_scan_ignores_scratch_and_operational_records(tmp_path):
    """Test scratch and labelled operational records must NOT fail the gate.

    Both halves matter. Without the scratch rule the suites' own fixtures make the
    extensions report hundreds of leaked results (they contain phase: formal and live
    under the workspace-local temp root); without the not_a_result rule any status
    index does the same. This test pins both, so neither a suite that grows nor a new
    index can break the freeze gate by accident.
    """
    fp = _freeze_module()
    root = tmp_path / "ext"
    scratch = root / ".tmp" / "test-1" / "pkg"
    scratch.mkdir(parents=True)
    (scratch / "formal_report.json").write_text(json.dumps({"phase": "formal"}),
                                                 encoding="utf-8")
    (root / "results" / "formal_matrix").mkdir(parents=True)
    (root / "results" / "formal_matrix" / "delivery_status.json").write_text(
        json.dumps({"phase": "formal_operational", "not_a_result": True}),
        encoding="utf-8")
    scan = fp.scan_for_formal_results(root)
    assert scan["clean"] is True, scan["formal_result_files"]
    assert scan["scratch_json_files_skipped"] >= 1
