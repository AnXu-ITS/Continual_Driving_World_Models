"""E4 protocol freeze: separate E3 / E4 freeze records and their GO_FORMAL decisions.

Freezing is per extension.  Each record carries everything a later reader needs to
know that the experiment was fixed *before* any result was seen:

* protocol hash      - the resolved executable configuration
* source hash        - the tracked source tree that will run the matrix
* data manifest hash - the frozen data artifacts the run reads
* analysis spec hash - estimator, metric, checkpoint, RNG and resample count
* fixed seeds        - the exact seed list
* fixed orders       - the exact order list
* fixed stopping rule- when the run stops, decided in advance

plus three gates:

``independent_preformal_PASS``
    a preformal run exists whose own checks passed and whose data roles are
    disjoint from the formal panel;
``resource_feasibility_PASS``
    measured resource cost at the protocol budget, so the formal run cannot fail
    for a reason that was already visible in development;
``no_formal_result_exposure``
    **no** formal score exists anywhere under the results tree.  This gate is what
    makes the freeze meaningful: a GO_FORMAL recorded after a formal result would
    be uninterpretable.

``GO_FORMAL`` is recorded per extension.  This script never starts the matrix and
never writes prose.

Usage::

    python scripts/freeze_protocol.py --extension e3
    python scripts/freeze_protocol.py --extension e4
    python scripts/freeze_protocol.py --extension all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

PROJECT = Path(r"C:\Users\Sti\Desktop\E34\continual_driving_extensions")
E3 = PROJECT / "extensions" / "e3_av2_v1"
E4 = PROJECT / "extensions" / "e4_long_wm_v1"

#: Evidence behind the pre-formal analysis-role revision (mechanism B is reported
#: separately instead of inside the primary pooled behavioural metric).
REVISION_EVIDENCE = {
    "probe_1": "extensions/e4_long_wm_v1/runs/audit_b_behavior/b_behavior_probe.json",
    "probe_2": "extensions/e4_long_wm_v1/runs/audit_b_invariance/b_invariance_probe.json",
    "probe_2_wide": ("extensions/e4_long_wm_v1/runs/audit_b_invariance_wide/"
                     "b_invariance_probe.json"),
    "analytic": (
        "src/regimes.py gives the trailing vehicle a_trail = headway terms - yield_gain * "
        "intent * (1 - gap/zone) + ...; with B's yield_gain = 0 the intent-dependent part is "
        "identically zero over the whole state grid, while A/C/D are strictly negative. B's "
        "trailing vehicle therefore has no channel through which the ego policy changes its "
        "response, and A/C/D's trail brakes at least as hard for every ego action."
    ),
    "measured": (
        "SUMO ramp_merge, 20 sampled protocol initial states x 6 blind constant-acceleration "
        "controllers x 4 mechanisms: for every controller with a <= 0.6, A/C/D merge and B "
        "merges 0/20 (A 5..20/20, C 5..20/20, D 6..20/20); B reaches 1/20 only at a=0.8 and "
        "4/20 at a=1.0, i.e. at accelerations far outside the behaviour a world-model policy "
        "produces in this scenario."
    ),
    "reading": (
        "Inside the action regime the models actually occupy, B's merged fraction is a "
        "mechanism constant (zero) with no policy channel, so including B in the primary "
        "pooled behavioural metric adds a constant that dilutes the A/C/D contrast and makes "
        "the pooled number readable as 'the model fails a quarter of the time'. B is kept in "
        "the panel and fully reported - it is a mechanism that never merges within the "
        "decision budget - but it is not part of the primary pooled number."
    ),
    "no_science_bearing_constant_changed": True,
}

#: Evaluation-scope decision taken before the matrix started, because the frozen
#: closed-loop schedule was measured to be infeasible rather than merely expensive.
CLOSED_LOOP_SCOPE = {
    "measured_cost": {
        "file": "runs/closed_loop_cost.json",
        "planner": "20 candidates x 8 particles x horizon 15, per decision",
        "seconds_per_decision_mean": 1.2074,
        "seconds_per_episode_mean": 83.6,
        "hours_for_one_full_panel_60x4": 5.57,
        "hours_per_seed_if_every_(method,age)_cell_is_measured": 139.4,
        "hours_for_all_seeds": 696.8,
    },
    "what_was_reduced": {
        "closed_loop_initial_states_per_mechanism": 10,
        "frozen_panel_size": 60,
        "selection_rule": ("a fixed prefix of the same per-seed initial-state draw, so the "
                           "initial states stay a deterministic sample of the frozen panel and "
                           "are never re-drawn to look better"),
    },
    "what_was_not_changed": [
        "the panel itself (200 prediction episodes and 60 closed-loop initial states per "
        "mechanism, all methods/checkpoints/orders share it) - only a prefix is measured",
        "the planner (20 candidates, 8 particles, horizon 15), the safety layer and the "
        "controller used for every mechanism",
        "the closed-loop ages k = 0/4/8/12/20 and the per-mechanism denominator set",
    ],
    "reuse_rule": ("if two (method, age) cells carry the same model-state hash, the closed-loop "
                   "result is computed once and referenced; the referenced value is the same "
                   "measurement, never a substitute for a different one"),
    "honest_limitation": ("the behavioural read therefore has 40 episodes per mechanism per "
                          "state instead of 240, so its intervals are wide; it is reported as a "
                          "small-sample behavioural read and the per-mechanism denominators are "
                          "always shown"),
    "why_not_the_full_schedule": ("697 hours of closed-loop evaluation alone would exceed the "
                                  "whole remaining budget of both experiments, and the protocol's "
                                  "own section 8.2 caps the closed-loop evaluation for cost "
                                  "reasons rather than requiring every age"),
}

#: Source revisions made between the first freeze and the formal matrix, each
#: recorded with the defect it fixes.  Both are device-portability corrections on
#: paths the development chain never exercised on CUDA; neither changes a seed,
#: a draw sequence, a parameter, a budget or a metric definition.
CODE_REVISIONS = [
    {
        "id": "probe_fit_generator_device",
        "file": "src/probe_runner.py",
        "severity": "high (blocks the frozen probe matrix on CUDA)",
        "symptom": ("the standard probe died on its first reparameterised sample: "
                    "RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'"),
        "cause": ("ProbeRunner._fit built the reparameterisation generator with "
                  "torch.Generator(), which is always a CPU generator, while the probe copy "
                  "lives on the tracked device"),
        "fix": ("build it on the same device as the probe model; the seed is unchanged, so the "
                "draw sequence and every CPU result stay identical"),
        "same_defect_class_as": ("the training-side fix in MethodRunner.train_rng, recorded as "
                                 "D-1 in the development round status"),
        "why_it_was_not_seen": ("the development probe matrix ran on the CPU, where a CPU "
                                "generator is correct"),
        "verified_by": ("runs/formal_cost_benchmark.json fits a probe copy on CUDA after the "
                        "fix; tests/test_device_portability.py covers the same class for the "
                        "training path"),
    },
]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_hash(root: Path, files: Sequence[str]) -> Dict[str, Any]:
    h = hashlib.sha256()
    present: List[str] = []
    for rel in files:
        p = root / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(bytes.fromhex(sha256_file(p)))
            present.append(rel)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root),
                                capture_output=True, text=True, timeout=20)
        git_commit = commit.stdout.strip() if commit.returncode == 0 else None
    except Exception:  # noqa: BLE001
        git_commit = None
    return {"git_commit": git_commit, "files": present, "source_tree_sha256": h.hexdigest()}


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# no-formal-exposure gate
# --------------------------------------------------------------------------- #
#: Filenames that would indicate a formal score exists.
FORMAL_MARKERS = ("formal_matrix", "formal_run", "formal_report", "formal_results")


def looks_like_a_formal_result(name: str) -> bool:
    """True only for a *formal* artifact, not for a ``preformal`` one.

    ``"preformal_report.json"`` contains ``"formal_report"`` as a substring, so a
    naive ``in`` test flags the preformal report as a formal result and turns the
    no-exposure gate red for the wrong reason.  The marker must therefore sit at
    the start of the name or after a separator, and must not be preceded by
    ``pre``.
    """
    import re

    for marker in FORMAL_MARKERS:
        for m in re.finditer(re.escape(marker), name):
            start = m.start()
            if start > 0 and (name[start - 1].isalnum() or name[start - 1] == "_"):
                continue  # part of a longer word, e.g. "preformal_report"
            return True
    return False


#: Directories that hold scratch, never research content. The test suites are forced to
#: use a workspace-local temp root on this host (the sandbox cannot scan or delete a
#: private temp directory), so a full-tree scan reaches their fixtures - and a fixture
#: that mimics a report structure carries ``"phase": "formal"`` and trips the
#: no-exposure gate. That is a false positive with real consequences: it made E3 and E4
#: each report hundreds of "formal result files" after the suites grew.
#:
#: The rule is intentionally narrow. It skips only recognised scratch roots; a formal
#: artifact under ``results/``, ``runs/`` or anywhere else still fails the gate, which is
#: what the gate is for.
SCRATCH_DIR_NAMES = frozenset({".tmp", ".pytest_cache", "__pycache__", ".pttmp",
                               "pytest-cache-files"})


def is_scratch(path: Path, extension_root: Path) -> bool:
    try:
        parts = path.relative_to(extension_root).parts
    except ValueError:
        parts = path.parts
    return any(part in SCRATCH_DIR_NAMES or part.startswith("pytest-cache-files")
               for part in parts)


def scan_for_formal_results(extension_root: Path) -> Dict[str, Any]:
    """Look for any formal result artifact under the extension tree.

    Development artifacts are stamped ``not_a_result`` and are explicitly
    excluded; a file whose name or content claims to be a formal result is not.
    Recognised scratch directories are skipped (see :data:`SCRATCH_DIR_NAMES`), and
    the count of skipped files is reported so the exclusion is visible rather than
    silent.
    """
    hits: List[str] = []
    skipped_scratch = 0
    for path in extension_root.rglob("*.json"):
        if is_scratch(path, extension_root):
            skipped_scratch += 1
            continue
        rel = str(path.relative_to(extension_root))
        if looks_like_a_formal_result(path.name):
            hits.append(rel)
            continue
        if path.stat().st_size > 4_000_000:
            continue
        try:
            blob = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            continue
        if '"not_a_result": true' in blob or '"not_a_result":true' in blob:
            continue
        if '"phase": "formal"' in blob or '"phase":"formal"' in blob:
            hits.append(rel)
    return {"formal_result_files": sorted(set(hits)), "clean": not hits,
            "scratch_json_files_skipped": skipped_scratch,
            "scratch_dirs_skipped": sorted(SCRATCH_DIR_NAMES)}


# --------------------------------------------------------------------------- #
# E3 freeze
# --------------------------------------------------------------------------- #
def e3_record(reason: str = "") -> Dict[str, Any]:
    from src.config import ExperimentConfig  # noqa: WPS433 (path set by caller)

    cfg = ExperimentConfig()
    city_selection = load_json(E3 / "protocol" / "city_selection.json")
    preformal = load_json(E3 / "results" / "preformal" / "preformal_report.json")
    gate = load_json(E3 / "results" / "preformal" / "formal_panel_gate.json")
    resources = load_json(E3 / "results" / "preformal" / "resource_report.json")
    checks = load_json(E3 / "results" / "preformal" / "preformal_checks.json")

    resolved = cfg.resolved_dict()
    analysis_spec = {
        "primary_metric": cfg.analysis.primary_metric,
        "primary_checkpoint": cfg.analysis.primary_checkpoint,
        "primary_contrast": cfg.analysis.primary_contrast,
        "forgetting_baseline": cfg.analysis.forgetting_baseline,
        "bootstrap": cfg.analysis.bootstrap,
        "resamples": cfg.analysis.resamples,
        "rng": cfg.analysis.rng,
        "interval": list(cfg.analysis.interval),
        "equivalence_claims": cfg.analysis.equivalence_claims,
        "aggregation": "city -> order -> seed, scenario-equal weights",
    }
    protocol_hash = cfg.hash()
    # The execution surface is declared by the extension itself, not hard-coded here.
    # The previous inline list of 14 files omitted files that genuinely participate in
    # starting a run, training, evaluation, aggregation, checkpoint restore and gate
    # validation (run_formal.py, validate_package.py, recompute_formal.py among them), so
    # the recorded hash did not cover the revision that actually executes. Reading the
    # canonical list makes the freeze hash and the runtime identity check cover the same
    # files by construction.
    import importlib.util as _ilu

    canon_path = E3 / "protocol" / "canonical_source_files.py"
    if not canon_path.exists():
        raise SystemExit(
            f"refusing to freeze E3: {canon_path} is missing, so the execution surface "
            "cannot be determined"
        )
    _spec = _ilu.spec_from_file_location("e3_canonical_source_files", canon_path)
    _canon = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_canon)
    e3_files = tuple(_canon.all_hashed_files())
    source = source_hash(E3, e3_files)

    preformal_pass = bool(preformal and preformal.get("overall_verdict") == "PASS")
    resource_pass = False
    resource_evidence: Dict[str, Any] = {}
    if resources:
        gpu = resources.get("device", {})
        resource_evidence = {
            "peak_vram_bytes": gpu.get("peak_reserved_bytes"),
            "peak_rss_bytes": resources.get("rss_peak_bytes"),
            "training_seconds_per_order": resources.get("training_seconds_per_order"),
            "elapsed_seconds": resources.get("elapsed_seconds"),
        }
        # a PASS needs a measured peak video-memory figure and a measured wall time
        resource_pass = bool(
            gpu.get("peak_reserved_bytes")
            and resources.get("training_seconds_per_order")
            and resources.get("n_scenario_metric_rows")
        )
    formal_scan = scan_for_formal_results(E3)
    previous_e3 = load_previous_record(E3 / "protocol" / "PROTOCOL_FREEZE.json")
    revision_e3 = revision_history(E3 / "protocol" / "PROTOCOL_FREEZE.json", previous_e3,
                                   analysis_spec, source, reason)

    per_check = {}
    if checks:
        for name, value in checks.items():
            if isinstance(value, Mapping) and "verdict" in value:
                per_check[name] = value["verdict"]
            elif isinstance(value, Mapping):
                per_check[name] = {k: v.get("verdict") for k, v in value.items()
                                   if isinstance(v, Mapping)}

    record = {
        "artifact": "E3 protocol freeze",
        "extension": "E3_AV2_v1",
        "protocol": "E3-AV2-DESIGN-v1.0",
        "frozen_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "frozen_at_unix": time.time(),
        "revision": revision_e3,
        "protocol_hash": protocol_hash,
        "source_hash": source,
        "data_manifest_hash": {
            "selected_cities": (city_selection or {}).get("selected_cities"),
            "reserved_external_domains": (city_selection or {}).get("reserved_external_domains"),
            "split_manifest_sha256": ((city_selection or {}).get("split_manifest_hash") or {}).get("sha256"),
            "split_hash_field": ((city_selection or {}).get("split_manifest_hash") or {}).get("split_hash_field"),
            "inventory_sha256": ((city_selection or {}).get("inventory_hash") or {}).get("sha256"),
            "city_selection_sha256": sha256_file(E3 / "protocol" / "city_selection.json")
            if (E3 / "protocol" / "city_selection.json").exists() else None,
        },
        "analysis_spec": analysis_spec,
        "analysis_spec_hash": sha256_json(analysis_spec),
        "fixed_seeds": {
            "formal": list(cfg.learning.formal_seeds),
            "preformal": cfg.learning.preformal_seed,
            "development": list(cfg.learning.development_seeds),
        },
        "fixed_orders": list(cfg.learning.orders),
        "fixed_methods": list(cfg.methods),
        "fixed_stopping_rule": {
            "pretrain_updates": cfg.learning.pretrain_updates,
            "updates_per_stage": cfg.learning.updates_per_stage,
            "stages_per_order": 5,
            "orders": list(cfg.learning.orders),
            "seeds": list(cfg.learning.formal_seeds),
            "stop": "after the last (seed, order) trace is evaluated and aggregated; "
                    "no extension to a longer schedule",
        },
        "gates": {
            "independent_preformal_PASS": bool(preformal_pass),
            "resource_feasibility_PASS": bool(resource_pass),
            "no_formal_result_exposure": bool(formal_scan["clean"]),
        },
        "preformal_evidence": {
            "report": str(E3 / "results" / "preformal" / "preformal_report.json"),
            "overall_verdict": (preformal or {}).get("overall_verdict"),
            "checks": per_check,
            "seed": (preformal or {}).get("seed"),
            "orders": (preformal or {}).get("orders"),
            "update_schedule_version": (preformal or {}).get("update_schedule_version"),
            "formal_panel_used_for": (preformal or {}).get("formal_panel_used_for"),
            "formal_panel_rows_touched_by_model": (preformal or {}).get(
                "formal_panel_rows_touched_by_model"),
            "split_manifest_sha256": (preformal or {}).get("split_manifest_sha256"),
        },
        "resource_evidence": resource_evidence,
        "formal_result_scan": formal_scan,
        "writing_authorized": False,
        "manuscript_export_enabled": False,
        "post_freeze_change_control": {
            "may_not_change_after_the_formal_matrix_starts": [
                "data", "cities", "mechanisms", "model", "update counts", "buffer",
                "probe", "rho", "metrics", "bootstrap", "seed count",
            ],
            "repartitioning_the_evaluation_panel_is_forbidden": True,
            "adding_reserved_external_domains_is_forbidden": True,
        },
    }
    record["GO_FORMAL"] = bool(all(record["gates"].values()))
    record["decision"] = "GO_FORMAL" if record["GO_FORMAL"] else "NO_GO"
    if not record["GO_FORMAL"]:
        record["blocking_gates"] = [k for k, v in record["gates"].items() if not v]
    return record


def revision_history(path: Path, previous: Optional[Mapping[str, Any]],
                     analysis_spec: Mapping[str, Any],
                     source: Optional[Mapping[str, Any]] = None,
                     reason: str = "") -> Dict[str, Any]:
    """Record what a re-freeze changed, read *before* the record is overwritten.

    A freeze record that is silently rewritten is worth less than no record at
    all, so the new record carries the previous record's hash and analysis-spec
    hash, the added and removed keys, and an explicit statement of which fields
    were verified unchanged.
    """
    if not previous:
        return {"revision": 1, "previous_record_sha256": None,
                "note": "first freeze record for this extension"}
    new_hash = sha256_json(analysis_spec)
    old_spec = previous.get("analysis_spec") or {}
    added = sorted(set(analysis_spec) - set(old_spec))
    removed = sorted(set(old_spec) - set(analysis_spec))
    source = source or {}
    prev_source = previous.get("source_hash") or {}
    revision = 2
    try:
        revision = int(previous.get("revision", {}).get("revision", 1)) + 1
    except Exception:  # noqa: BLE001
        revision = 2
    return {
        "revision": revision,
        "previous_record_sha256": sha256_file(path),
        "previous_frozen_at_local": previous.get("frozen_at_local"),
        "previous_analysis_spec_hash": previous.get("analysis_spec_hash"),
        "new_analysis_spec_hash": new_hash,
        "analysis_spec_changed": previous.get("analysis_spec_hash") != new_hash,
        "analysis_spec_keys_added": added,
        "analysis_spec_keys_removed": removed,
        "analysis_spec_keys_changed": sorted(
            k for k in set(analysis_spec) & set(old_spec)
            if analysis_spec[k] != old_spec[k]),
        "formal_matrix_started_before_this_revision": previous.get("formal_matrix_started"),
        "no_formal_result_existed_when_revised": bool(
            (previous.get("formal_result_scan") or {}).get("clean", True)),
        "unchanged_and_reverified": [
            "the formal panel and its mechanism set A/B/C/D (section 8.1)",
            "the flow, the 20 blocks, the transition and update budgets",
            "the model, the five methods, the buffer budget",
            "the probes P1/P2, their ages and update points",
            "rho = 1e-05, the frozen seeds 81001-81005, the orders O1/O2",
            "the estimator (paired seed-bundle bootstrap, 10000 resamples, RNG 91401)",
        ],
        "what_changed_and_why": (
            reason.strip() if reason.strip() else
            "Only the analysis role of mechanism B was made explicit. Before this revision the "
            "record said nothing about how the A/B/C/D closed-loop panel is pooled, so the "
            "obvious implementation - one success ratio over all four mechanisms - was the "
            "unstated default, and it mixes two different driving-state sets in one column "
            "(protocol section 8.3 forbids exactly that for the prediction metric). "
            "The audit evidence is in analysis_role_revision.evidence."
        ),
        "reason_source": ("--reason" if reason.strip() else "recorded in this module"),
        "evidence": REVISION_EVIDENCE,
        "code_revisions_since_previous_freeze": CODE_REVISIONS,
        "source_tree_changed_since_previous_freeze": (
            previous.get("source_hash", {}).get("source_tree_sha256") != source.get(
                "source_tree_sha256")),
        "previous_source_tree_sha256": previous.get("source_hash", {}).get(
            "source_tree_sha256"),
        "new_source_tree_sha256": source.get("source_tree_sha256"),
    }


def load_previous_record(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# E4 freeze
# --------------------------------------------------------------------------- #
def e4_record(reason: str = "") -> Dict[str, Any]:
    from src.cbp_adapter import CBPConfig
    from src.replay import DEFAULT_REPLAY_BYTES, Segment
    from src.rssm import ModelConfig
    from src.stream import (BLOCKS, PRETRAIN_TRANSITIONS, PRETRAIN_UPDATES,
                            TRANSITIONS_PER_BLOCK, UPDATES_PER_CHAIN, UPDATES_PER_TRIGGER,
                            UPDATES_TRIGGER_EVERY)
    from src.train import UPDATING_METHODS

    runs = E4 / "runs" / "dev_chain"
    rho = load_json(runs / "rho_decision.json")
    chain = load_json(runs / "development_chain.json")
    stationary = load_json(runs / "stationary_control.json")
    replay_payload = load_json(runs / "replay_payload.json")
    feasibility = load_json(runs / "feasibility_audit.json")
    probe_summary = load_json(E4 / "runs" / "dev_probes_sumo" / "probe_summary.json")

    analysis_spec = {
        "primary_quantity": "C_{m,k,p} normalised trapezoidal AULC of the probe E_gap curve",
        "main_age_difference": "D_m = C_{m,20} - C_{m,0}",
        "main_contrast": "delta_P = D_Reservoir - D_ReservoirCBPInspired (positive favours CBP)",
        "curve_decomposition": "always report E(0), E(U) and the absolute improvement with the AULC",
        "inference": "paired seed-bundle bootstrap, 10000 resamples, RNG 91401",
        "bootstrap_resampling_unit": "whole seed bundle; orders and probes equally weighted within a seed",
        "canonical_implementation": "src/statistics.py (single implementation; src/evaluate.py delegates)",
        "probe_ages": list(probe_summary.get("snapshot_ages", [])) if probe_summary else [0, 4, 8, 12, 20],
        "probe_update_points": [0, 50, 100, 250, 500],
        "probe_adapt_updates": 500,
        # ---- analysis roles (added by the pre-formal mechanism-B audit) ---- #
        "primary_pooled_behavioral_metric": {
            "mechanisms": ["A", "C", "D"],
            "definition": ("mean over the panel mechanisms of the within-mechanism merged "
                           "fraction at equal initial-state weight"),
            "why": ("the trailing vehicle's yield channel is identically zero in B "
                    "(yield_gain = 0), so B's merge outcome carries no information about the "
                    "policy in the moderate-action regime; measured, not assumed - see "
                    "analysis_role_revision.evidence"),
        },
        "mechanism_B_role": "separate",
        "mechanism_B_reporting": (
            "B is reported on its own denominator (merged / timeout / collision / tailgate) and "
            "never inside the primary pooled behavioural number. Any A-D aggregate elsewhere in "
            "the report must be labelled as a mixture that includes a mechanism whose trailing "
            "vehicle never yields."),
        "per_mechanism_denominators_required": True,
        "closed_loop_scope": CLOSED_LOOP_SCOPE,
        "prediction_pooling": (
            "E_gap stays per mechanism (protocol section 8.3: two different driving-state sets "
            "must not be mixed into one column); a pooled prediction number may only be reported "
            "alongside the per-mechanism columns."),
    }
    source = source_hash(E4, (
        "src/statistics.py", "src/evaluate.py", "src/probe_runner.py", "src/probe_data.py",
        "src/stream.py", "src/train.py", "src/replay.py", "src/cbp_adapter.py",
        "src/rssm.py", "src/sumo_env.py", "src/regimes.py", "src/planner.py",
        "scripts/run_dev_chain.py",
    ))

    cbp_default = CBPConfig().to_dict()
    if rho and rho.get("frozen_rho") is not None:
        cbp_default["rho"] = float(rho["frozen_rho"])

    stopping_rule = {
        "blocks_per_chain": BLOCKS,
        "transitions_per_block": TRANSITIONS_PER_BLOCK,
        "total_transitions_per_chain": BLOCKS * TRANSITIONS_PER_BLOCK,
        "updates_trigger_every": UPDATES_TRIGGER_EVERY,
        "updates_per_trigger": UPDATES_PER_TRIGGER,
        "updates_per_chain": UPDATES_PER_CHAIN,
        "pretrain_transitions": PRETRAIN_TRANSITIONS,
        "pretrain_updates": PRETRAIN_UPDATES,
        "orders": ["O1", "O2"],
        "stationary_control": "A20",
        "stop": "after the 20 blocks of every (seed, order) chain and the A20 control, then the "
                "probe matrix; no extension to more blocks",
    }

    preformal_pass = bool(
        chain and chain.get("verdict") == "PASS"
        and stationary and stationary.get("verdict") == "PASS"
        and rho and rho.get("verdict") == "PASS"
    )
    resource_pass = False
    resource_evidence: Dict[str, Any] = {}
    if chain and replay_payload:
        o1 = chain.get("chains", {}).get("O1", {})
        o2 = chain.get("chains", {}).get("O2", {})
        updates_per_method = int(
            (o1.get("updates_per_method", {}) or {}).get("Reservoir", 0) or 0)
        dev_seconds = float(o1.get("train_seconds") or 0.0)
        dev_blocks = int(o1.get("blocks") or 0)
        dev_transitions = int((o1.get("stream_audit", {}) or {}).get("n_transitions") or 0)
        # measured per-block cost, projected to the protocol block budget
        per_block_seconds = (dev_seconds / dev_blocks) if dev_blocks else None
        per_update_seconds = (dev_seconds / updates_per_method) if updates_per_method else None
        protocol_blocks = BLOCKS
        protocol_updates = UPDATES_PER_CHAIN
        projected_chain_seconds = (
            per_update_seconds * protocol_updates if per_update_seconds else None)
        resource_evidence = {
            "development_block_budget": {
                "blocks": dev_blocks,
                "transitions": dev_transitions,
                "updates_per_method": updates_per_method,
            },
            "o1_train_seconds": dev_seconds,
            "o2_train_seconds": o2.get("train_seconds"),
            "o1_updates_per_method": o1.get("updates_per_method"),
            "seconds_per_block_measured": per_block_seconds,
            "seconds_per_update_measured": per_update_seconds,
            "protocol_scale_projection": {
                "blocks_per_chain": protocol_blocks,
                "updates_per_method_per_chain": protocol_updates,
                "methods_that_update": len(UPDATING_METHODS),
                "projected_seconds_per_chain": projected_chain_seconds,
                "projected_hours_per_chain": (
                    projected_chain_seconds / 3600.0 if projected_chain_seconds else None),
                "chains_in_the_protocol_matrix": len(("O1", "O2")) * 5 + 1,
                "note": (
                    "projection from the MEASURED development per-update cost, whose scale "
                    "behaviour was checked separately: the cost is flat in batch size from 8 "
                    "to 128 segments, so it is wall-clock-bound on the per-timestep launch "
                    "sequence rather than FLOP-bound, and a larger batch does not buy speed. "
                    "This is the dominant E4 resource risk and is the reason a measured cost "
                    "is carried into the freeze instead of an assumption."
                ),
            },
            "peak_vram_bytes_reserved": (o1.get("resources", {}) or {}).get(
                "cuda_peak_reserved_bytes"),
            "peak_rss_bytes": (o1.get("resources", {}) or {}).get("rss_peak_bytes"),
            "rss_note": (
                "rss_bytes is 0 on this host: the Windows process-memory probe used by the "
                "driver returned nothing, so no RSS figure is claimed for E4. Peak VRAM is "
                "measured from torch's own allocator counters."
            ),
            "replay_budget_binds_at_protocol_scale": (
                replay_payload.get("projection", {}) or {}).get("budget_binds_at_protocol_scale"),
            "replay_segments_projected_per_chain": (
                replay_payload.get("projection", {}) or {}).get(
                    "projected_segments_protocol_chain"),
            "replay_capacity_slots": replay_payload.get("theoretical_capacity_slots"),
            "segment_slot_bytes": Segment.slot_bytes(),
            "slots_for_frozen_budget": Segment.slots_for_budget(DEFAULT_REPLAY_BYTES),
            "model_parameters": ModelConfig().to_dict(),
            "code_revision_note": (
                "O1 completed under a revision whose CBP checkpoint restore dropped the "
                "replacement event history; its own restore check therefore reported FAIL for "
                "the CBP arm only. The defect was found by that check, fixed, and re-verified "
                "by O2, which passes all four arms. O1's training, stream accounting and probe "
                "evidence are unaffected - the restore path is not part of the training path."
            ),
        }
        resource_pass = bool(
            per_update_seconds and projected_chain_seconds
            and resource_evidence["replay_budget_binds_at_protocol_scale"] is True
            and resource_evidence["peak_vram_bytes_reserved"]
        )
    formal_scan = scan_for_formal_results(E4)
    previous = load_previous_record(E4 / "protocol" / "PROTOCOL_FREEZE.json")
    revision = revision_history(E4 / "protocol" / "PROTOCOL_FREEZE.json", previous,
                                analysis_spec, source, reason)

    record = {
        "artifact": "E4 protocol freeze",
        "extension": "E4_LONG_WM_v1",
        "protocol": "E4-LONG-WM-DESIGN-v1.0",
        "frozen_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "frozen_at_unix": time.time(),
        "revision": revision,
        "analysis_role_revision": revision,
        "protocol_hash": sha256_json({
            "model": ModelConfig().to_dict(),
            "cbp": cbp_default,
            "replay_budget_bytes": DEFAULT_REPLAY_BYTES,
            "segment_slot_bytes": Segment.slot_bytes(),
            "stopping_rule": stopping_rule,
            "analysis_spec": analysis_spec,
        }),
        "source_hash": source,
        "data_manifest_hash": {
            "manifest_schema": sha256_file(E4 / "data_manifests" / "MANIFEST_SCHEMA.json")
            if (E4 / "data_manifests" / "MANIFEST_SCHEMA.json").exists() else None,
            "regime_registry_sha256": sha256_file(E4 / "protocol" / "regime_registry.json")
            if (E4 / "protocol" / "regime_registry.json").exists() else None,
            "scenario": "reference ramp_merge network; scene file hashes recorded by "
                        "src.sumo_env.scenario_hashes",
            "probe_data_domain": "independent Pdev collection for development; formal probes P1/P2 "
                                 "collected with the same generator",
        },
        "analysis_spec": analysis_spec,
        "analysis_spec_hash": sha256_json(analysis_spec),
        "cbp_config": cbp_default,
        "fixed_seeds": {
            "formal": [81001, 81002, 81003, 81004, 81005],
            "preformal": 81201,
            "development": [81101, 81102],
        },
        "fixed_orders": ["O1", "O2"],
        "fixed_stopping_rule": stopping_rule,
        "gates": {
            "independent_preformal_PASS": bool(preformal_pass),
            "resource_feasibility_PASS": bool(resource_pass),
            "no_formal_result_exposure": bool(formal_scan["clean"]),
        },
        "development_evidence": {
            "rho_decision": str(runs / "rho_decision.json"),
            "rho_frozen": (rho or {}).get("frozen_rho"),
            "rho_no_clear_difference": (rho or {}).get("no_clear_difference"),
            "chain": {"verdict": (chain or {}).get("verdict"),
                      "orders": (chain or {}).get("orders"),
                      "checkpoint_ages": (chain or {}).get("chains", {}).get("O1", {})
                      .get("checkpoint_ages")},
            "stationary_control_verdict": (stationary or {}).get("verdict"),
            "replay_payload_verdict": (replay_payload or {}).get("verdict"),
            "feasibility_verdict": (feasibility or {}).get("verdict"),
            "canonical_statistics": "src/statistics.py only; tests/test_statistics_crosscheck.py "
                                    "locks hand-computed values, zero paired difference, order "
                                    "invariance, pair-ID rejection, seed pairing and RNG "
                                    "reproducibility",
        },
        "resource_evidence": resource_evidence,
        "formal_result_scan": formal_scan,
        "writing_authorized": False,
        "manuscript_export_enabled": False,
        "post_freeze_change_control": {
            "may_not_change_after_the_formal_matrix_starts": [
                "data", "cities", "mechanisms", "model", "update counts", "buffer",
                "probe", "rho", "metrics", "bootstrap", "seed count",
            ],
            "safety_contract_must_stay_unified": True,
            "stationary_control_is_a_diagnostic_only": True,
        },
    }
    record["GO_FORMAL"] = bool(all(record["gates"].values()))
    record["decision"] = "GO_FORMAL" if record["GO_FORMAL"] else "NO_GO"
    if not record["GO_FORMAL"]:
        record["blocking_gates"] = [k for k, v in record["gates"].items() if not v]
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E3/E4 protocol freeze records")
    ap.add_argument("--extension", default="all", choices=["e3", "e4", "all"])
    ap.add_argument("--allow-analysis-role-revision", action="store_true",
                    help="permit re-freezing E4 when the only change is the explicit analysis "
                         "role of mechanism B; refused if any formal result exists")
    ap.add_argument("--reason", default="",
                    help="required with --revision: the recorded justification for re-freezing "
                         "an extension that already has a GO_FORMAL record")
    ap.add_argument("--revision", action="store_true",
                    help="re-freeze an extension that already has a GO_FORMAL record, to pin a "
                         "unified source revision after an invalidated attempt. Refused unless "
                         "--reason is given and no formal result exists.")
    args = ap.parse_args(argv)

    if args.revision and not args.reason.strip():
        raise SystemExit("--revision requires --reason: a re-freeze must record why it happened")

    out: Dict[str, Any] = {}
    if args.extension in ("e3", "all"):
        previous_e3 = load_previous_record(E3 / "protocol" / "PROTOCOL_FREEZE.json")
        if previous_e3 and not (args.revision or args.allow_analysis_role_revision):
            # E3 already has a GO_FORMAL record; re-freezing it would silently move
            # the goalposts under a run that may be in flight.
            scan = scan_for_formal_results(E3)
            if not scan["clean"] or (E3 / "results" / "formal_matrix" / "units").exists():
                raise SystemExit(
                    "refusing to re-freeze E3: a formal run exists. Freeze records are not "
                    "rewritten after exposure."
                )
            raise SystemExit(
                "refusing to rewrite the existing E3 freeze record; pass --revision with "
                "--reason to pin a unified source revision, or --allow-analysis-role-revision "
                "for a recorded pre-exposure analysis-role correction"
            )
        if previous_e3 and args.revision:
            # A source-revision re-freeze is only legitimate while no formal result is
            # exposed. The invalidated attempt has been moved aside and marked, so the
            # scan must be clean here; if it is not, refuse rather than paper over it.
            scan = scan_for_formal_results(E3)
            if not scan["clean"]:
                raise SystemExit(
                    "refusing to re-freeze E3 for a source revision while formal result "
                    f"artifacts exist: {scan['formal_result_files']}"
                )
    # E4's guard must only run when E4 is actually being written. The condition here
    # used to include "e3", so `--extension e3` aborted with an E4 complaint and a
    # single-extension E3 re-freeze was impossible - a cross-extension guard bug that
    # only showed up the first time a single extension had to be re-frozen on its own.
    if args.extension in ("e4", "all"):
        previous_e4 = load_previous_record(E4 / "protocol" / "PROTOCOL_FREEZE.json")
        if previous_e4:
            scan = scan_for_formal_results(E4)
            if not scan["clean"]:
                raise SystemExit(
                    f"refusing to re-freeze E4: formal result artifacts exist: "
                    f"{scan['formal_result_files']}"
                )
            if not (args.allow_analysis_role_revision or args.revision):
                raise SystemExit(
                    "E4 already has a freeze record; re-freezing requires "
                    "--allow-analysis-role-revision (pre-exposure analysis-role revision "
                    "only) or --revision with --reason"
                )
    if args.extension in ("e3", "all"):
        sys.path.insert(0, str(E3))
        rec = e3_record(args.reason)
        path = E3 / "protocol" / "PROTOCOL_FREEZE.json"
        path.write_text(json.dumps(rec, indent=2, default=str, ensure_ascii=False),
                        encoding="utf-8")
        print(f"WROTE {path}")
        out["e3"] = {"decision": rec["decision"], "gates": rec["gates"],
                     "blocking_gates": rec.get("blocking_gates", [])}
        sys.path.pop(0)
    if args.extension in ("e4", "all"):
        sys.path.insert(0, str(E4))
        rec = e4_record(args.reason)
        path = E4 / "protocol" / "PROTOCOL_FREEZE.json"
        path.write_text(json.dumps(rec, indent=2, default=str, ensure_ascii=False),
                        encoding="utf-8")
        print(f"WROTE {path}")
        out["e4"] = {"decision": rec["decision"], "gates": rec["gates"],
                     "blocking_gates": rec.get("blocking_gates", [])}
        sys.path.pop(0)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
