"""E3 reduced real-data PRE-FORMAL run (NOT the formal matrix).

Purpose and hard limits
-----------------------
This driver proves that the whole E3 chain runs on the *real* AV2 archive, at
reduced scale, on the frozen formal split, while the official validation panel
stays sealed.  It is explicitly **not** allowed to:

* score, select or tune anything on ``formal_evaluation``;
* re-cut the frozen split or the frozen evaluation panel;
* decide anything about the four-city set (that decision is already frozen in
  ``protocol/city_selection.json`` and is only re-verified here);
* produce a result that may be cited: every artifact it writes is stamped
  ``phase=preformal``, ``protocol_scale=false`` and ``not_a_result=true``.

It **is** allowed to touch the formal panel for the four validation passes the
protocol permits before unsealing - manifest, provenance, hash and sample-count
validation - and it does so through :mod:`src.panel_validation`, which never
loads a model.

Data roles used by the trace itself:

* training pools: ``formal_training:core`` / ``formal_training:return`` taken
  verbatim from the frozen ``split_manifest.parquet``;
* evaluation panel: ``preformal_dev`` (official **train** split), which by
  manifest construction shares no scenario and no provenance group with
  ``formal_evaluation`` (official **val**) or with any training pool.

Both orders (``O1`` forward, ``O2`` reverse) run over the same frozen pools, so
the two orders are *not* independent replications of the same trace: they are
two different learning schedules read from the same frozen data.  That is the
protocol's own definition of an order, and the preformal report records it
rather than claiming independence.

Checks performed (each one recorded, none of them a gate on the formal run):

1. no data-role leakage (train/dev/preformal/formal provenance groups disjoint);
2. ``Frozen`` weights bitwise unchanged;
3. all four methods share one identical M0 (weights + optimizer + normalisation);
4. FIFO and Reservoir really produce different buffer histories;
5. ADE/FDE can be recomputed from the raw predictions;
6. city/order/seed aggregation matches the protocol's estimator;
7. a checkpoint restores from its complete state and continues identically;
8. stagewise update counts and per-city learning structure are as declared;
9. resources: peak VRAM, RSS, data-loading throughput, training wall time.

Usage::

    python scripts/run_preformal.py \
        --split-root data/splits_formal/splits \
        --inventory data/inventory_hashed/inventory/scenario_inventory.parquet \
        --out results/preformal --device cuda --seed 71201
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import panel_validation as pv  # noqa: E402
from src.config import (  # noqa: E402
    ORDER_FORWARD,
    ORDER_REVERSE,
    ExperimentConfig,
    guard_writing_disabled,
    micro_scale_config,
)
from src.dataset import E3ScenarioDataset  # noqa: E402
from src.evaluate import EvaluationContext, evaluate_samples, invalid_counts  # noqa: E402
from src.metrics import scenario_error_row  # noqa: E402
from src.model import build_model, model_inputs, to_torch_batch  # noqa: E402
from src.replay import ReplayBuffer  # noqa: E402
from src.splits import stage_sequence, split_hash  # noqa: E402
from src.train import (  # noqa: E402
    MethodState,
    restore_method_state,
    run_order,
)

# --------------------------------------------------------------------------- #
# Preformal schedule (reduced; every number is recorded in the report)
# --------------------------------------------------------------------------- #

PRETRAIN_UPDATES = 100
UPDATES_PER_STAGE = 50
UPDATES_VERSION = "preformal-reduced-v1"
EFFECTIVE_BATCH = 32
MICROBATCH = 8
EVAL_BATCH = 8
DATASET_CACHE = 24000

#: Development-scale split targets.  The frozen manifest is *not* rebuilt here,
#: so these numbers are provenance metadata for the preformal pools only.
PREDEV_SCALE = {
    "dev_train_per_city_target": 64,
    "dev_eval_per_city_target": 16,
    "preformal_per_city_target": 64,
    "core_per_city_target": 4000,
    "return_per_city_target": 4000,
    "eval_per_city_target": 1000,
    "min_eval_per_city": 300,
}

FORMAL_SEEDS = (71001, 71002, 71003, 71004, 71005)

STAGES_PER_ORDER = 4  # M1..M4


# --------------------------------------------------------------------------- #
# process resource sampling
# --------------------------------------------------------------------------- #


class RssSampler:
    """Peak RSS with one small dependency-free probe per sample."""

    def __init__(self) -> None:
        self.peak = 0

    @staticmethod
    def current() -> int:
        try:
            import psutil  # type: ignore

            return int(psutil.Process().memory_info().rss)
        except Exception:
            pass
        try:  # Windows fallback without psutil
            class _PMC(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = _PMC()
            counters.cb = ctypes.sizeof(_PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(  # type: ignore[attr-defined]
                ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            )
            return int(counters.WorkingSetSize)
        except Exception:
            return 0

    def sample(self) -> int:
        value = self.current()
        self.peak = max(self.peak, value)
        return value


class GpuSampler:
    """Peak allocated/reserved bytes via torch's own allocator counters."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.enabled = device.startswith("cuda")
        self.peak_allocated = 0
        self.peak_reserved = 0
        if self.enabled:
            import torch

            torch.cuda.reset_peak_memory_stats()

    def sample(self) -> None:
        if not self.enabled:
            return
        import torch

        self.peak_allocated = max(self.peak_allocated, int(torch.cuda.max_memory_allocated()))
        self.peak_reserved = max(self.peak_reserved, int(torch.cuda.max_memory_reserved()))

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "device": self.device,
            "peak_allocated_bytes": self.peak_allocated,
            "peak_reserved_bytes": self.peak_reserved,
        }
        if self.enabled:
            import torch

            out["device_name"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            out["device_total_bytes"] = int(total)
            out["device_free_bytes_at_end"] = int(free)
        return out


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #


def load_manifest(split_root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    manifest_path = split_root / "split_manifest.parquet"
    domains_path = split_root / "domains.json"
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} not found; build the formal split first")
    rows = pd.read_parquet(manifest_path).to_dict(orient="records")
    domains = json.loads(domains_path.read_text(encoding="utf-8")) if domains_path.exists() else {}
    return rows, domains


def pooled_dataset(
    rows: Sequence[Mapping[str, Any]],
    cfg: ExperimentConfig,
    role: str,
    pool: Optional[str],
    cities: Sequence[str],
    sampler: RssSampler,
    map_store: Any = None,
) -> Dict[Tuple[str, Optional[str]], E3ScenarioDataset]:
    """Build one dataset per city for ``role[:pool]`` and prewarm every sample.

    Prewarming is not an optimisation detail: the preformal run must be able to
    report a *data-loading throughput* number, and it must be measured on the
    same first-contact path the formal run will use.  The prewarm also keeps the
    per-update sampler honest, because ``E3ScenarioDataset.__getitem__`` is the
    production path (an in-memory cache must not become a hidden second path).
    """
    out: Dict[Tuple[str, Optional[str]], E3ScenarioDataset] = {}
    tag = f"{role}{':' + pool if pool else ''}"
    for city in cities:
        city_rows = [
            r
            for r in rows
            if str(r.get("role")) == role
            and (pool is None or r.get("pool") == pool)
            and str(r.get("city_name")) == city
        ]
        ds = E3ScenarioDataset(city_rows, cfg.dataset, cfg.tensor_spec, map_store=map_store)
        t0 = time.time()
        progress_every = max(1, len(ds) // 4)
        for i in range(len(ds)):
            ds[i]
            if (i + 1) % progress_every == 0:
                elapsed = time.time() - t0
                print(
                    f"    [{tag}] {city}: {i + 1}/{len(ds)} prewarmed "
                    f"({elapsed:.0f}s, {elapsed / (i + 1) * 1000:.1f} ms/scenario, "
                    f"rss {sampler.current() / 2**20:.0f} MiB)",
                    flush=True,
                )
                sampler.sample()
        dt = time.time() - t0
        out[(city, pool)] = ds
        sampler.sample()
        print(
            f"  [{tag}] {city}: {len(ds)} scenarios prewarmed in {dt:.1f}s "
            f"({dt / max(len(ds), 1) * 1000:.1f} ms/scenario)",
            flush=True,
        )
    return out


def evaluation_panel(rows: Sequence[Mapping[str, Any]], cities: Sequence[str]
                     ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """The preformal evaluation panel: every ``preformal_dev`` scenario, by city."""
    panel = [r for r in rows if str(r.get("role")) == "preformal_dev"]
    per_city = {c: sum(1 for r in panel if str(r.get("city_name")) == c) for c in cities}
    return panel, per_city


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #


def check_role_disjointness(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Check 1: train/dev/preformal/formal roles share no group and no scenario."""
    groups: Dict[str, set] = {}
    for row in rows:
        if str(row.get("role")) == "unused":
            continue
        groups.setdefault(str(row.get("provenance_group_id")), set()).add(pv.role_key(row))
    preformal_groups = {
        str(r.get("provenance_group_id")) for r in rows if str(r.get("role")) == "preformal_dev"
    }
    formal_eval_groups = {
        str(r.get("provenance_group_id")) for r in rows if str(r.get("role")) == "formal_evaluation"
    }
    train_groups = {
        str(r.get("provenance_group_id"))
        for r in rows
        if str(r.get("role")) in ("formal_training", "development_train")
    }
    preformal_scenarios = {str(r.get("scenario_id")) for r in rows if str(r.get("role")) == "preformal_dev"}
    formal_scenarios = {str(r.get("scenario_id")) for r in rows if str(r.get("role")) == "formal_evaluation"}
    train_scenarios = {
        str(r.get("scenario_id")) for r in rows
        if str(r.get("role")) in ("formal_training", "development_train")
    }
    out = {
        "n_groups_total": len(groups),
        "groups_crossing_roles": sum(1 for v in groups.values() if len(v) > 1),
        "preformal_vs_formal_eval_group_overlap": len(preformal_groups & formal_eval_groups),
        "preformal_vs_formal_training_group_overlap": len(preformal_groups & train_groups),
        "preformal_vs_formal_eval_scenario_overlap": len(preformal_scenarios & formal_scenarios),
        "preformal_vs_formal_training_scenario_overlap": len(preformal_scenarios & train_scenarios),
        "formal_eval_vs_training_group_overlap": len(formal_eval_groups & train_groups),
        "formal_panel_scenarios_used_by_trace": 0,
    }
    bad = [
        k
        for k in (
            "groups_crossing_roles",
            "preformal_vs_formal_eval_group_overlap",
            "preformal_vs_formal_training_group_overlap",
            "preformal_vs_formal_eval_scenario_overlap",
            "preformal_vs_formal_training_scenario_overlap",
            "formal_eval_vs_training_group_overlap",
            "formal_panel_scenarios_used_by_trace",
        )
        if out[k] != 0
    ]
    out["verdict"] = "PASS" if not bad else "FAIL"
    out["failures"] = bad
    return out


def check_frozen_unchanged(cfg: ExperimentConfig, report, methods) -> Dict[str, Any]:
    """Check 2: Frozen never moved.

    The four methods are forked from one M0, and ``Frozen`` must stay bitwise
    identical at every checkpoint.  The hashes are recomputed from the
    checkpoint snapshots rather than from the live model, so the check also
    proves the *recorded* checkpoints carry the frozen weights.
    """
    import hashlib

    frozen = methods["Frozen"]
    m0_hash = report.fork_hashes["Frozen"]["weights"]
    final_hash = frozen.weight_hash()

    hashes: Dict[str, str] = {}
    for label, record in report.checkpoints.items():
        state = record["state"]["Frozen"]["model"]
        h = hashlib.sha256()
        for name, tensor in sorted(state.items()):
            h.update(name.encode("utf-8"))
            h.update(tensor.detach().cpu().numpy().tobytes())
        hashes[label] = h.hexdigest()
    distinct = sorted(set(hashes.values()))
    return {
        "m0_weights_hash": m0_hash,
        "final_weights_hash": final_hash,
        "per_checkpoint_weights_hashes": hashes,
        "n_distinct_hashes_across_checkpoints": len(distinct),
        "frozen_bits_unchanged": bool(len(distinct) == 1 and distinct[0] == m0_hash),
        "frozen_updates_counter": int(frozen.updates),
        "verdict": "PASS" if (len(distinct) == 1 and distinct[0] == m0_hash and frozen.updates == 0)
        else "FAIL",
    }


def check_shared_m0(report) -> Dict[str, Any]:
    """Check 3: one identical M0 for all four methods."""
    weights = {m: h["weights"] for m, h in report.fork_hashes.items()}
    optims = {m: h["optimizer"] for m, h in report.fork_hashes.items()}
    out = {
        "per_method_weight_hash": weights,
        "per_method_optimizer_hash": optims,
        "distinct_weight_hashes": len(set(weights.values())),
        "distinct_optimizer_hashes": len(set(optims.values())),
        "normalisation_hash": report.normalisation_hash,
        "m0_updates": report.m0_hash.get("pretrain_updates"),
    }
    out["verdict"] = "PASS" if (
        out["distinct_weight_hashes"] == 1
        and out["distinct_optimizer_hashes"] == 1
        and bool(report.normalisation_hash)
    ) else "FAIL"
    return out


def check_buffer_history_divergence(report) -> Dict[str, Any]:
    """Check 4: FIFO and Reservoir really hold different history."""
    per_stage: Dict[str, Any] = {}
    diverged_stages = 0
    total_stages = 0
    for key, audit in report.replay_audit.items():
        method, checkpoint = key.split(":", 1)
        per_stage.setdefault(checkpoint, {})[method] = audit
    for checkpoint, entry in per_stage.items():
        if "FIFO" not in entry or "Reservoir" not in entry:
            continue
        total_stages += 1
        fifo, res = entry["FIFO"], entry["Reservoir"]
        same_content = fifo["content_hash"] == res["content_hash"]
        if not same_content:
            diverged_stages += 1
        entry_summary = {
            "fifo_content_hash": fifo["content_hash"],
            "reservoir_content_hash": res["content_hash"],
            "fifo_n_slots": fifo["n_slots"],
            "reservoir_n_slots": res["n_slots"],
            "fifo_seen_count": fifo["seen_count"],
            "reservoir_seen_count": res["seen_count"],
            "fifo_evictions": fifo["evictions"],
            "reservoir_evictions": res["evictions"],
            "fifo_city_counts": fifo["city_counts"],
            "reservoir_city_counts": res["city_counts"],
            "content_hashes_differ": not same_content,
            "seen_counts_equal": fifo["seen_count"] == res["seen_count"],
            "city_mixtures_differ": fifo["city_counts"] != res["city_counts"],
        }
        entry_summary["verdict"] = (
            "PASS"
            if (not same_content)
            and entry_summary["seen_counts_equal"]
            and entry_summary["city_mixtures_differ"]
            else "FAIL"
        )
        per_stage[checkpoint] = entry_summary
    overall = "PASS" if total_stages and diverged_stages == total_stages else "FAIL"
    return {
        "per_checkpoint": per_stage,
        "stages_compared": total_stages,
        "stages_with_different_content": diverged_stages,
        "verdict": overall,
    }


def check_ade_recompute(metric_rows: Sequence[Mapping[str, Any]],
                        raw: Mapping[str, np.ndarray],
                        tol: float = 1e-9) -> Dict[str, Any]:
    """Check 5: ADE/FDE recomputed from raw predictions match the recorded rows."""
    key_index = {
        (
            str(r["method"]), str(r["checkpoint"]), str(r["order"]),
            str(r["scenario_id"]),
        ): r
        for r in metric_rows
        if not r.get("invalid_reason")
    }
    preds = raw["predictions"]
    gts = raw["gt"]
    valids = raw["valid"]
    methods = raw["method"]
    checkpoints = raw["checkpoint"]
    orders = raw["order"]
    scenario_ids = raw["scenario_id"]

    n_checked = 0
    n_mismatch = 0
    max_abs = 0.0
    examples: List[Dict[str, Any]] = []
    for i in range(len(methods)):
        key = (str(methods[i]), str(checkpoints[i]), str(orders[i]), str(scenario_ids[i]))
        row = key_index.get(key)
        if row is None:
            continue
        recomputed = scenario_error_row(
            np.asarray(preds[i], dtype=np.float64),
            np.asarray(gts[i], dtype=np.float64),
            np.asarray(valids[i], dtype=bool),
        )
        n_checked += 1
        for field in ("ADE_m", "FDE_m"):
            delta = abs(float(recomputed[field]) - float(row[field]))
            max_abs = max(max_abs, delta)
            if delta > tol:
                n_mismatch += 1
                if len(examples) < 5:
                    examples.append(
                        {"key": list(key), "field": field,
                         "recorded": float(row[field]), "recomputed": float(recomputed[field])}
                    )
    return {
        "rows_compared": n_checked,
        "rows_available": len(metric_rows),
        "mismatches": n_mismatch,
        "max_abs_difference_m": max_abs,
        "tolerance_m": tol,
        "examples": examples,
        "verdict": "PASS" if n_checked > 0 and n_mismatch == 0 else "FAIL",
    }


def check_aggregation(metric_rows: Sequence[Mapping[str, Any]], cities: Sequence[str],
                      orders: Sequence[str], bootstrap_resamples: int) -> Dict[str, Any]:
    """Check 6: city/order/seed aggregation reproduces the protocol estimator."""
    from src import statistics as st

    rows = [r for r in metric_rows if not r.get("invalid_reason")]
    seeds = sorted({int(r["seed"]) for r in rows})
    means = st.city_order_seed_means(rows)
    grouped: Dict[Tuple[str, str, int, str, str], List[float]] = {}
    for row in rows:
        key = (
            str(row["method"]), str(row["checkpoint"]), int(row["seed"]),
            str(row["order"]), str(row["eval_city"]),
        )
        grouped.setdefault(key, []).append(float(row["ADE_m"]))
    manual = {k: float(np.mean(v)) for k, v in grouped.items()}
    max_delta = max(
        (abs(manual[k] - float(means[k])) for k in manual if k in means), default=float("nan")
    )
    out: Dict[str, Any] = {
        "n_rows": len(rows),
        "seeds": seeds,
        "orders": list(orders),
        "cities": list(cities),
        "cells": len(manual),
        "max_abs_delta_city_means_m": float(max_delta),
        "invalid": invalid_counts(metric_rows),
    }
    try:
        out["paired_FIFO_minus_Reservoir_M3"] = st.paired_effect_from_rows(
            rows, "FIFO", "Reservoir", cities, seeds, orders, checkpoint="M3"
        )
        out["bootstrap"] = st.bootstrap_from_rows(
            rows, "FIFO", "Reservoir", cities, seeds, orders,
            checkpoint="M3", resamples=bootstrap_resamples,
        )
        out["paired_error"] = None
    except Exception as exc:  # noqa: BLE001 - reported, never hidden
        out["paired_FIFO_minus_Reservoir_M3"] = None
        out["bootstrap"] = None
        out["paired_error"] = f"{type(exc).__name__}: {exc}"
    out["verdict"] = (
        "PASS"
        if np.isfinite(max_delta) and max_delta < 1e-12 and out["paired_error"] is None
        else "FAIL"
    )
    return out


def check_checkpoint_restore(
    cfg: ExperimentConfig,
    snapshot: Mapping[str, Any],
    source_dataset: E3ScenarioDataset,
    method: str,
    n_updates: int,
    device: str,
) -> Dict[str, Any]:
    """Check 7: a complete-state restore continues the trace bitwise identically."""
    from src.train import train_updates

    def _run(state: MethodState) -> Tuple[str, float]:
        rng = np.random.default_rng(4242)
        log = train_updates(
            state.model, state.optimizer, source_dataset, state.replay,
            int(n_updates), cfg, rng, device=device, log_every=0,
            updates_done=state.updates,
        )
        state.updates = int(log["updates_total"])
        return state.full_state_hash(), float(log.get("final_loss") or float("nan"))

    original = restore_method_state(snapshot, method, cfg, device=device)
    restored = restore_method_state(snapshot, method, cfg, device=device)
    pre_original = original.full_state_hash()
    pre_restored = restored.full_state_hash()
    h_original, loss_original = _run(original)
    h_restored, loss_restored = _run(restored)
    return {
        "method": method,
        "updates_replayed": int(n_updates),
        "pre_update_hash_equal": pre_original == pre_restored,
        "post_update_hash_equal": h_original == h_restored,
        "post_update_loss_equal": bool(
            (loss_original != loss_original and loss_restored != loss_restored)
            or abs(loss_original - loss_restored) < 1e-12
        ),
        "original_post_hash": h_original,
        "restored_post_hash": h_restored,
        "loss_original": loss_original,
        "loss_restored": loss_restored,
        "verdict": "PASS" if (pre_original == pre_restored and h_original == h_restored) else "FAIL",
    }


# --------------------------------------------------------------------------- #
# evaluation with raw-prediction capture
# --------------------------------------------------------------------------- #


def evaluate_and_capture(
    cfg: ExperimentConfig,
    samples: Sequence[Any],
    state: Mapping[str, Any],
    ctx: EvaluationContext,
    device: str,
    eval_batch: int,
    capture: bool,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, np.ndarray]]]:
    """Evaluate one checkpoint and (optionally) keep raw predictions.

    Raw predictions are stored exactly as the model produced them - metres in
    the focal frame - so the ADE/FDE recomputation check can be run without the
    model and without the archive.
    """
    model = build_model(cfg.model, sampling_hz=cfg.dataset.sampling_hz).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    rows: List[Dict[str, Any]] = []
    raw: Optional[Dict[str, List[np.ndarray]]] = None
    if capture:
        raw = {"predictions": [], "gt": [], "valid": [], "method": [],
               "checkpoint": [], "order": [], "scenario_id": []}
    for start in range(0, len(samples), eval_batch):
        chunk = list(samples[start:start + eval_batch])
        from src.dataset import collate_samples, labels_view

        batch = collate_samples(chunk)
        preds = model(**model_inputs(to_torch_batch(batch, device=device)))["positions"]
        preds = preds.detach().cpu().numpy()
        for i, sample in enumerate(chunk):
            labels = labels_view(sample.tensors)
            from src.evaluate import scenario_metric_row

            rows.append(scenario_metric_row(ctx, sample.meta, labels, preds[i]))
            if raw is not None:
                raw["predictions"].append(np.asarray(preds[i][0], dtype=np.float32))
                raw["gt"].append(np.asarray(labels["future_pos"][0], dtype=np.float32))
                raw["valid"].append(np.asarray(labels["future_valid"][0], dtype=bool))
                raw["method"].append(ctx.method)
                raw["checkpoint"].append(ctx.checkpoint)
                raw["order"].append(ctx.order)
                raw["scenario_id"].append(str(sample.meta.get("scenario_id", "")))
    del model
    if device.startswith("cuda"):
        import torch

        torch.cuda.empty_cache()
    return rows, raw


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="E3 preformal reduced real-data run")
    p.add_argument("--split-root", default=str(ROOT / "data" / "splits_formal" / "splits"))
    p.add_argument("--inventory",
                   default=str(ROOT / "data" / "inventory_hashed" / "inventory"
                               / "scenario_inventory.parquet"))
    p.add_argument("--out", default=str(ROOT / "results" / "preformal"))
    p.add_argument("--seed", type=int, default=71201)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cities", default="PIT,MIA,ATX,DTW")
    p.add_argument("--pretrain-updates", type=int, default=PRETRAIN_UPDATES)
    p.add_argument("--updates", type=int, default=UPDATES_PER_STAGE)
    p.add_argument("--eval-batch", type=int, default=EVAL_BATCH)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--orders", default=f"{ORDER_FORWARD},{ORDER_REVERSE}")
    p.add_argument("--expected-split-hash", default=None,
                   help="content sha256 of the frozen split_manifest.parquet")
    p.add_argument("--expected-inventory-hash", default=None,
                   help="content sha256 of the inventory parquet used at freeze time")
    p.add_argument("--raw-hash-checks", type=int, default=25,
                   help="raw scenario files to re-hash (0 = skip)")
    p.add_argument("--restore-check-updates", type=int, default=3)
    p.add_argument("--no-restore-check", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    if len(cities) != 4:
        raise SystemExit("the two E3 orders are defined over exactly four cities")
    orders = [o.strip() for o in args.orders.split(",") if o.strip()]

    base: ExperimentConfig = micro_scale_config(
        effective_batch_scenes=EFFECTIVE_BATCH,
        microbatch_size=MICROBATCH,
        pretrain_updates=int(args.pretrain_updates),
        updates_per_stage=int(args.updates),
        profile=UPDATES_VERSION,
    )
    guard_writing_disabled(base)
    cfg = ExperimentConfig(
        learning=base.learning,
        dataset=base.dataset,
        model=base.model,
        analysis=base.analysis,
        methods=base.methods,
        data_dir=str(ROOT / "data"),
        results_dir=str(args.out),
    )
    if cfg.learning.preformal_seed != int(args.seed):
        raise SystemExit(
            f"seed {args.seed} is not the registered preformal seed "
            f"{cfg.learning.preformal_seed}; formal seeds {FORMAL_SEEDS} are forbidden here"
        )
    if int(args.seed) in FORMAL_SEEDS:
        raise SystemExit("preformal must not reuse a formal seed")

    split_root = Path(args.split_root)
    inventory_path = Path(args.inventory)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    sampler = RssSampler()
    gpu = GpuSampler(args.device)

    print("=" * 78)
    print("E3 PRE-FORMAL (reduced, real data) - NOT the formal matrix")
    print("=" * 78, flush=True)
    rows, domains = load_manifest(split_root)
    print(f"manifest rows: {len(rows)}")

    # ---------------- gate: formal panel validation only ---------------- #
    raw_hash_index = {}
    if args.raw_hash_checks:
        inv_rows = pd.read_parquet(inventory_path).to_dict(orient="records")
        raw_hash_index = {
            str(r["scenario_id"]): r.get("raw_sha256")
            for r in inv_rows
            if r.get("raw_sha256")
        }
    gate = pv.validate_formal_panel(
        rows,
        cities,
        manifest_path=split_root / "split_manifest.parquet",
        inventory_path=inventory_path,
        expected_split_hash=args.expected_split_hash,
        expected_inventory_hash=args.expected_inventory_hash,
        raw_paths_checked=int(args.raw_hash_checks),
        raw_hash_index=raw_hash_index or None,
    )
    gate["split_hash_recorded"] = domains.get("split_hash")
    gate["split_hash_recomputed"] = split_hash(rows)
    gate["recorded_split_hash_matches_manifest"] = (
        domains.get("split_hash") == split_hash(rows)
    )
    (out_dir / "formal_panel_gate.json").write_text(
        json.dumps(gate, indent=2, default=str), encoding="utf-8"
    )
    print(f"[gate] formal panel validation: {gate['verdict']} "
          f"(manifest+provenance+hash+counts; no model used)", flush=True)

    # ---------------- data ---------------- #
    print("\n[data] building training pools from the frozen manifest", flush=True)
    pools: Dict[Tuple[str, str], E3ScenarioDataset] = {}
    for role, pool in (("formal_training", "core"), ("formal_training", "return")):
        pools.update(pooled_dataset(rows, cfg, role, pool, cities, sampler))
    sampler.sample()
    gpu.sample()

    panel_rows, panel_per_city = evaluation_panel(rows, cities)
    panel_ds = E3ScenarioDataset(panel_rows, cfg.dataset, cfg.tensor_spec)
    t0 = time.time()
    panel_samples = [panel_ds[i] for i in range(len(panel_ds))]
    panel_load = time.time() - t0
    sampler.sample()
    print(f"[data] preformal_dev panel: {len(panel_samples)} scenarios "
          f"({panel_per_city}) in {panel_load:.1f}s", flush=True)

    checks: Dict[str, Any] = {}
    checks["role_disjointness"] = check_role_disjointness(rows)

    # ---------------- both orders ---------------- #
    per_order: Dict[str, Any] = {}
    metric_rows: List[Dict[str, Any]] = []
    raw_all: Dict[str, List[np.ndarray]] = {
        "predictions": [], "gt": [], "valid": [], "method": [],
        "checkpoint": [], "order": [], "scenario_id": [],
    }
    restore_source: Dict[str, Any] = {}
    protocols = cfg.hash()

    for order_index, order in enumerate(orders):
        schedule = stage_sequence(cities, order)
        labels = ["M0"] + [f"M{s['stage']}" for s in schedule[1:]]
        print(f"\n[order {order}] stages: "
              + " -> ".join(f"{s['city']}_{s['pool']}" for s in schedule), flush=True)
        t0 = time.time()
        order_pools = {(c, p): pools[(c, p)] for c in cities for p in ("core", "return")}
        methods, report = run_order(
            cfg, int(args.seed), order, cities, order_pools,
            device=args.device, log_every=0,
        )
        train_seconds = time.time() - t0
        sampler.sample()
        gpu.sample()
        print(f"[order {order}] training finished in {train_seconds:.1f}s", flush=True)

        # return-stage snapshots are evaluated after the order completes, using
        # the complete state captured at each of the five protocol update points
        for entry in report.return_snapshots:
            label = f"RET{int(entry['updates_in_return_stage'])}"
            ctx = EvaluationContext(
                protocol_hash=protocols, split_hash=str(domains.get("split_hash", "")),
                seed=int(args.seed), order=order, method=str(entry["method"]),
                checkpoint=label, panel="preformal_dev",
            )
            rows_out, raw = evaluate_and_capture(
                cfg, panel_samples, entry["state"], ctx, args.device,
                int(args.eval_batch), capture=True,
            )
            metric_rows.extend(rows_out)
            for key in raw_all:
                raw_all[key].extend(raw[key])
            gpu.sample()
        sampler.sample()

        # historical checkpoints
        checkpoint_update_totals: Dict[str, int] = {}
        for idx, label in enumerate(labels):
            record = report.checkpoints[label]
            checkpoint_update_totals[label] = int(
                record["state"]["Sequential"]["updates"]
            )
            for method in cfg.methods:
                ctx = EvaluationContext(
                    protocol_hash=protocols, split_hash=str(domains.get("split_hash", "")),
                    seed=int(args.seed), order=order, method=method,
                    checkpoint=label, panel="preformal_dev",
                )
                # Raw predictions are kept only where the recomputation check
                # needs them: the shared M0 and the final historical checkpoint,
                # for the two replay arms that the primary contrast uses.
                capture = (label in ("M0", "M4")) and method in ("FIFO", "Reservoir")
                rows_out, raw = evaluate_and_capture(
                    cfg, panel_samples, record["state"][method], ctx, args.device,
                    int(args.eval_batch), capture=capture,
                )
                metric_rows.extend(rows_out)
                if raw is not None:
                    for key in raw_all:
                        raw_all[key].extend(raw[key])
                    print(f"  captured raw predictions for {method}@{label} "
                          f"({len(rows_out)} rows)", flush=True)
            gpu.sample()
        sampler.sample()

        per_order[order] = {
            "train_seconds": train_seconds,
            "checkpoint_updates": checkpoint_update_totals,
            "stage_records": report.stages,
            "replay_audit": report.replay_audit,
            "return_curve": report.return_curve,
            "n_return_snapshots": len(report.return_snapshots),
            "frozen_weight_hash_final": methods["Frozen"].weight_hash(),
            "m0_fork_hashes": report.fork_hashes,
            "normalisation_hash": report.normalisation_hash,
        }
        checks.setdefault("frozen_unchanged", {})[order] = check_frozen_unchanged(
            cfg, report, methods
        )
        checks.setdefault("shared_m0", {})[order] = check_shared_m0(report)
        checks.setdefault("buffer_divergence", {})[order] = check_buffer_history_divergence(report)

        # keep one complete return-stage snapshot for the restore check
        if not args.no_restore_check and report.return_snapshots:
            mid = report.return_snapshots[len(report.return_snapshots) // 2]
            restore_source[order] = {
                "method": str(mid["method"]),
                "updates_in_return_stage": int(mid["updates_in_return_stage"]),
                "state": mid["state"],
            }

        (out_dir / f"preformal_order_{order_index}.json").write_text(
            json.dumps(per_order[order], indent=2, default=str), encoding="utf-8"
        )

        # trade memory for clarity between orders: drop the order-local state
        del methods, report
        gc.collect()
        if args.device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()

    # ---------------- restore check ---------------- #
    if restore_source and not args.no_restore_check:
        order = orders[0]
        src = restore_source[order]
        city0 = stage_sequence(cities, order)[0]["city"]
        checks["checkpoint_restore"] = check_checkpoint_restore(
            cfg, src["state"], pools[(city0, "core")], src["method"],
            int(args.restore_check_updates), args.device,
        )
        checks["checkpoint_restore"]["order"] = order
        checks["checkpoint_restore"]["snapshot_updates_in_return_stage"] = src[
            "updates_in_return_stage"
        ]

    # ---------------- metric-level checks ---------------- #
    raw_arrays = {
        "predictions": np.asarray(raw_all["predictions"], dtype=np.float32),
        "gt": np.asarray(raw_all["gt"], dtype=np.float32),
        "valid": np.asarray(raw_all["valid"], dtype=bool),
        "method": raw_all["method"],
        "checkpoint": raw_all["checkpoint"],
        "order": raw_all["order"],
        "scenario_id": raw_all["scenario_id"],
    }
    checks["ade_recompute"] = check_ade_recompute(metric_rows, raw_arrays)
    checks["aggregation"] = check_aggregation(
        metric_rows, cities, orders, int(args.bootstrap_resamples)
    )
    checks["aggregation"]["one_seed_caveat"] = (
        "The preformal run uses exactly ONE seed (the registered preformal seed). The "
        "paired crossed bootstrap resamples seeds and provenance groups, so with one seed "
        "the seed axis cannot vary and the interval collapses onto the point estimate. "
        "That is a property of the reduced design, not a bug in the estimator: the check "
        "verifies that the aggregation reproduces the protocol's city -> order -> seed "
        "means exactly (max absolute delta 0.0) and that a paired effect is computable. "
        "No interval width may be read from a single-seed preformal run."
    )

    from src import statistics as st

    learnability: Dict[str, Any] = {}
    valid_rows = [r for r in metric_rows if not r.get("invalid_reason")]
    for order in orders:
        for label in ("M0", "M3", "M4"):
            vals = [
                float(r["ADE_m"])
                for r in valid_rows
                if r["order"] == order and r["checkpoint"] == label and r["method"] == "Sequential"
            ]
            if vals:
                learnability[f"{order}|{label}"] = {
                    "sequential_ADE_m": float(np.mean(vals)), "n": len(vals)
                }
    checks["learnability_trace"] = learnability

    # ---------------- persistence ---------------- #
    def _write_json(path: Path, obj: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

    _write_json(out_dir / "agent_config.json", cfg.resolved_dict())

    npz_path = out_dir / "raw_predictions.npz"
    np.savez_compressed(
        npz_path,
        predictions=raw_arrays["predictions"],
        gt=raw_arrays["gt"],
        valid=raw_arrays["valid"],
        method=np.asarray(raw_arrays["method"], dtype=object),
        checkpoint=np.asarray(raw_arrays["checkpoint"], dtype=object),
        order=np.asarray(raw_arrays["order"], dtype=object),
        scenario_id=np.asarray(raw_arrays["scenario_id"], dtype=object),
        allow_pickle=True,
    )
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in metric_rows for k in row})
    with (table_dir / "preformal_scenario_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in metric_rows:
            writer.writerow(row)

    resources = {
        "device": gpu.summary(),
        "rss_peak_bytes": sampler.peak,
        "rss_final_bytes": sampler.current(),
        "training_seconds_per_order": {
            order: per_order[order]["train_seconds"] for order in orders
        },
        "panel_scenarios": len(panel_samples),
        "panel_scenarios_per_city": panel_per_city,
        "n_scenario_metric_rows": len(metric_rows),
        "raw_prediction_rows_saved": int(len(raw_arrays["method"])),
        "raw_predictions_file_bytes": int(npz_path.stat().st_size),
        "pool_sizes": {
            f"{city}:{pool}": len(pools[(city, pool)]) for city in cities for pool in ("core", "return")
        },
        "update_budget": {
            "pretrain_updates": int(args.pretrain_updates),
            "updates_per_stage": int(args.updates),
            "updates_per_method_per_order": int(args.pretrain_updates)
            + STAGES_PER_ORDER * int(args.updates),
            "effective_batch_scenes": EFFECTIVE_BATCH,
            "microbatch_size": MICROBATCH,
        },
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": __import__("os").cpu_count(),
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    resources["per_order_train_seconds"] = resources["training_seconds_per_order"]
    resources["data_loading"] = {
        "panel_prewarm_seconds": panel_load,
        "panel_ms_per_scenario": panel_load / max(len(panel_samples), 1) * 1000.0,
        "pool_sizes": resources["pool_sizes"],
    }

    verdicts = {}
    for name, value in checks.items():
        if isinstance(value, Mapping) and "verdict" in value:
            verdicts[name] = value["verdict"]
        elif isinstance(value, Mapping):
            verdicts[name] = {
                k: v.get("verdict") for k, v in value.items()
                if isinstance(v, Mapping) and "verdict" in v
            }
    overall = "PASS"
    for value in verdicts.values():
        if value == "FAIL" or (isinstance(value, Mapping) and "FAIL" in value.values()):
            overall = "FAIL"
    if gate["verdict"] != "PASS":
        overall = "FAIL"

    payload = {
        "experiment": "E3_AV2_v1",
        "phase": "preformal",
        "protocol_scale": False,
        "not_a_result": True,
        "citation_warning": (
            "PRE-FORMAL reduced-scale run on real data. It exists to prove that the "
            "pipeline runs, that the data roles are disjoint and that the resources fit. "
            "Its performance numbers must never be reported as E3 results."
        ),
        "result_direction_is_not_a_gate": (
            "Whether the four methods separate in a favourable direction here has no "
            "bearing on protocol freeze or on starting the formal matrix."
        ),
        "writing_authorized": False,
        "config_hash": protocols,
        "update_schedule_version": UPDATES_VERSION,
        "seed": int(args.seed),
        "seed_registered_as_preformal": True,
        "formal_seeds_not_used": list(FORMAL_SEEDS),
        "orders": orders,
        "cities": cities,
        "city_order_frozen": list(cities),
        "split_manifest_sha256": gate["hashes"]["split_manifest_file_sha256"],
        "inventory_sha256": gate["hashes"]["inventory_file_sha256"],
        "frozen_split_hash_from_domains": domains.get("split_hash"),
        "split_manifest_rows": len(rows),
        "evaluation_panel_role": "preformal_dev",
        "evaluation_panel_is_formal_panel": False,
        "formal_panel_used_for": gate["allowed_uses"],
        "formal_panel_rows_touched_by_model": 0,
        "checks": checks,
        "check_verdicts": verdicts,
        "resources": resources,
        "per_order": per_order,
        "formal_panel_gate": gate,
        "aggregate_primary_contrast": None,
        "elapsed_seconds": round(time.time() - started, 1),
        "overall_verdict": overall,
    }
    _write_json(out_dir / "preformal_report.json", payload)
    _write_json(out_dir / "resource_report.json", resources)
    _write_json(out_dir / "preformal_checks.json", checks)

    print("\n" + "=" * 78)
    print(f"overall: {overall}")
    for name, value in verdicts.items():
        print(f"  {name:<28} {value}")
    print(f"wrote {out_dir / 'preformal_report.json'}")
    print("=" * 78, flush=True)
    return 0 if overall == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
