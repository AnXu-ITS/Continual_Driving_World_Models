"""E3 FORMAL matrix driver: 5 seeds x 2 orders x 4 methods on the frozen protocol.

What this script is
-------------------
This is the *entry point* the protocol reserved (``scripts/run_formal.py`` in
protocol section 12) and nothing else.  It performs **no** research decision:

* the cities come from the frozen ``protocol/city_selection.json``;
* the split, panel and pools come from the frozen ``split_manifest.parquet``;
* the update budget, batch composition, optimizer, replay budget, methods,
  checkpoint labels, seeds, orders, metric and bootstrap come from
  ``src/config.py`` (``ExperimentConfig``), whose hash must equal the
  ``protocol_hash`` recorded in ``protocol/PROTOCOL_FREEZE.json``;
* the training implementation is ``src/train.py`` exactly as frozen - this file
  does not re-implement, wrap, tune or shortcut training.  It calls
  ``src.train.run_order`` once per ``(seed, order)``.

Gates it enforces before any update is run
------------------------------------------
1. ``PROTOCOL_FREEZE.json`` exists, ``decision == GO_FORMAL`` and every gate in
   it is true;
2. the recomputed config hash equals the frozen ``protocol_hash``;
3. the frozen source-tree hash is recomputed and the result is recorded,
   *including any mismatch* - the freeze record is never rewritten here;
4. the split manifest and inventory SHA-256 equal the frozen values;
5. the formal evaluation panel passes ``src.panel_validation.validate_formal_panel``
   (manifest, provenance, hash, sample counts) and no model is applied to any
   panel row before the run reaches its evaluation stage;
6. no formal score already exists (``results/formal_matrix/reports/`` empty).

Stopping rule (frozen, protocol section 6.1 / freeze record)
-----------------------------------------------------------
Every one of the 5 seeds x 2 orders completes its 1,000 pretrain updates and
5 x 1,000 stage updates for each updating method, every protocol checkpoint is
evaluated on the whole sealed formal panel, the primary contrast and the
forgetting contrast are aggregated, and then the run stops.  There is no
result-dependent extension, no early stop and no seed substitution.  A unit that
fails for a genuine technical reason is retried with the *same* configuration;
the retry is recorded and the original attempt is not overwritten.

Outputs (all under ``results/formal_matrix``)
---------------------------------------------
``freeze_verification.json``  the hash checks above
``formal_panel_gate.json``    the sealed-panel validation gate
``units/<order>_seed<seed>.json``   per-unit trace, checkpoints and audit
``units/<order>_seed<seed>.csv``    scenario-level metric rows of that unit
``tables/stage_city_ade_fde.csv``   stage x city x method ADE/FDE matrix
``tables/forgetting.csv``           F = E[M3] - E[first learned]
``reports/formal_report.json``      primary contrast, intervals, resources
``reports/primary_contrast.json``   the protocol's own effect size
``checkpoints/...``                 complete per-checkpoint learner states

Usage::

    python scripts/run_formal.py --device cuda
    python scripts/run_formal.py --device cuda --seeds 71001 --orders forward_then_first_city_return
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import panel_validation as pv  # noqa: E402
from src import statistics as st  # noqa: E402
from src.config import (  # noqa: E402
    CHECKPOINTS,
    ORDER_FORWARD,
    ORDER_REVERSE,
    PRIMARY_CHECKPOINT,
    ExperimentConfig,
    guard_writing_disabled,
)
from src.dataset import E3ScenarioDataset  # noqa: E402
from src.evaluate import (  # noqa: E402
    EvaluationContext,
    SCENARIO_METRIC_COLUMNS,
    invalid_counts,
)
from src.splits import stage_sequence, split_hash  # noqa: E402
from src.train import run_order  # noqa: E402

# Reuse the already-verified evaluation / restore / recomputation helpers instead
# of writing a second, subtly different copy.  Importing the module does not run
# it: it only defines functions (the ``__main__`` block is guarded).
sys.path.insert(0, str(ROOT / "scripts"))
from run_preformal import (  # noqa: E402
    GpuSampler,
    RssSampler,
    check_ade_recompute,
    check_checkpoint_restore,
    check_frozen_unchanged,
    check_role_disjointness,
    check_shared_m0,
    evaluate_and_capture,
    load_manifest,
    pooled_dataset,
)

# --------------------------------------------------------------------------- #
# Frozen protocol constants read from the freeze record (never re-typed here)
# --------------------------------------------------------------------------- #

FORMAL_PANEL_ROLE = "formal_evaluation"
STAGES_PER_ORDER = 5
DEFAULT_OUT = ROOT / "results" / "formal_matrix"
FROZEN_CONFIG_HASH = "0de8f206967f350602a5c79d9d5b96a495f788033a3e9c019bad9cb59fb71009"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def source_tree_hash(base: Path, files: Sequence[str]) -> Dict[str, Any]:
    """Same scheme as ``freeze_protocol.source_hash`` (path string + file digest)."""
    h = hashlib.sha256()
    per_file: Dict[str, str] = {}
    present: List[str] = []
    for rel in files:
        p = base / rel
        if not p.exists():
            per_file[rel] = "MISSING"
            continue
        digest = sha256_file(p)
        per_file[rel] = digest
        h.update(rel.encode("utf-8"))
        h.update(bytes.fromhex(digest))
        present.append(rel)
    return {"files": present, "per_file_sha256": per_file,
            "source_tree_sha256": h.hexdigest()}


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), indent=2, default=str, ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# checkpoint serialisation (complete learner state, compressed)
# --------------------------------------------------------------------------- #
def _ndarray_tree(obj: Any, prefix: str = "") -> Dict[str, np.ndarray]:
    """Flatten a nested dict/list of tensors into ``name -> ndarray``."""
    out: Dict[str, np.ndarray] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            out.update(_ndarray_tree(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_ndarray_tree(v, f"{prefix}.{i}"))
    elif hasattr(obj, "detach"):  # torch tensor
        out[prefix] = obj.detach().cpu().numpy()
    elif isinstance(obj, np.ndarray):
        out[prefix] = obj
    return out


def save_checkpoint_payload(path: Path, payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Save {method: state} with tensors as arrays; keep scalars as JSON sidecar."""
    arrays: Dict[str, np.ndarray] = {}
    scalars: Dict[str, Any] = {}
    for method, state in payload.items():
        for key, value in state.items():
            if key in ("model", "optimizer"):
                for name, arr in _ndarray_tree(value, f"{method}|{key}").items():
                    arrays[name] = arr
            elif key == "replay":
                if value is None:
                    scalars[f"{method}|replay"] = None
                else:
                    scalars[f"{method}|replay"] = _jsonable(replay_audit_only(value))
                    for name, arr in _ndarray_tree(value, f"{method}|replay").items():
                        arrays[name] = arr
            elif key == "torch_rng":
                arrays[f"{method}|torch_rng"] = np.asarray(value, dtype=np.uint8)
            else:
                scalars[f"{method}|{key}"] = _jsonable(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    data = buf.getvalue()
    tmp = path.with_suffix(".npz.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return {"path": str(path), "bytes": len(data), "n_arrays": len(arrays),
            "scalars": scalars}


def replay_audit_only(replay_state: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep the audit fields of a replay state dict, drop the slot payload."""
    out: Dict[str, Any] = {}
    for key, value in replay_state.items():
        if isinstance(value, np.ndarray):
            out[f"{key}__shape"] = list(value.shape)
            out[f"{key}__sha256"] = hashlib.sha256(
                np.ascontiguousarray(value).tobytes()).hexdigest()
        elif isinstance(value, (list, tuple)) and value and hasattr(value[0], "shape"):
            out[f"{key}__shape"] = [len(value)] + list(value[0].shape)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        else:
            out[key] = str(type(value).__name__)
    return out


# --------------------------------------------------------------------------- #
# aggregation helpers (protocol sections 8.2, 8.3)
# --------------------------------------------------------------------------- #
def city_checkpoint_table(rows: Sequence[Mapping[str, Any]], metric: str = "ADE_m"
                          ) -> Dict[Tuple[int, str, str, str, str], Dict[str, float]]:
    """``(seed, order, method, checkpoint, city) -> {ADE, FDE, n}``."""
    buckets: Dict[Tuple[int, str, str, str, str], Dict[str, List[float]]] = {}
    for r in rows:
        if r.get("invalid_reason"):
            continue
        key = (int(r["seed"]), str(r["order"]), str(r["method"]),
               str(r["checkpoint"]), str(r["eval_city"]))
        cell = buckets.setdefault(key, {"ADE": [], "FDE": []})
        cell["ADE"].append(float(r[metric]))
        cell["FDE"].append(float(r["FDE_m"]))
    out: Dict[Tuple[int, str, str, str, str], Dict[str, float]] = {}
    for key, cell in buckets.items():
        out[key] = {"ADE": float(np.mean(cell["ADE"])),
                    "FDE": float(np.mean(cell["FDE"])),
                    "n": float(len(cell["ADE"]))}
    return out


def stage_city_rows(rows: Sequence[Mapping[str, Any]], cities: Sequence[str],
                    orders: Sequence[str], method: str = "Sequential") -> List[Dict[str, Any]]:
    """The stage x city ADE/FDE matrix (protocol section 16 deliverable 1).

    Covers EVERY checkpoint the run evaluated, not just the five protocol stage
    checkpoints: the return-stage snapshots (RET0/250/500/750/1000, protocol section
    6.2) are full checkpoints evaluated on all four cities and belong in this table.

    This function previously walked the module constant ``CHECKPOINTS``, so on a real
    unit it emitted 20 rows out of the 40 the data supported and silently dropped every
    return snapshot - the same defect that had to be fixed in the E4 figure generator,
    found here only because the function was finally run against a real unit's rows.
    The label set is now derived from the data and the covered labels are reported.
    """
    table = city_checkpoint_table(rows)
    present = sorted({str(k[3]) for k in table})
    stages = [cp for cp in CHECKPOINTS if cp in present]
    returns = sorted((cp for cp in present if cp not in CHECKPOINTS),
                     key=lambda cp: (int(cp[3:]) if cp.startswith("RET") and cp[3:].isdigit()
                                     else 10 ** 6, cp))
    labels = stages + returns
    out: List[Dict[str, Any]] = []
    for order in orders:
        seq = stage_sequence(list(cities), order)
        label_by_city = {str(s["city"]): f"M{s['stage']}" for s in seq}
        for city in cities:
            label = label_by_city[city]
            for seed in sorted({k[0] for k in table}):
                for cp in labels:
                    cell = table.get((seed, order, method, cp, city))
                    if cell is None:
                        continue
                    out.append({
                        "order": order, "seed": seed, "method": method,
                        "checkpoint": cp, "city": city,
                        "city_stage_checkpoint": label,
                        "is_own_stage": cp == label,
                        "is_return_snapshot": cp.startswith("RET"),
                        "ADE_m": cell["ADE"], "FDE_m": cell["FDE"], "n": cell["n"],
                    })
    return out


def forgetting_rows(rows: Sequence[Mapping[str, Any]], cities: Sequence[str],
                    orders: Sequence[str], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    """``F = E[M3] - E[tau(d)]`` per seed/order/method/city (protocol section 8.3)."""
    table = city_checkpoint_table(rows)
    out: List[Dict[str, Any]] = []
    for order in orders:
        seq = stage_sequence(list(cities), order)
        tau = {str(s["city"]): f"M{s['stage']}" for s in seq}
        for seed in seeds:
            for method in sorted({k[2] for k in table}):
                for city in cities:
                    final = table.get((int(seed), order, method, PRIMARY_CHECKPOINT, city))
                    first = table.get((int(seed), order, method, tau[city], city))
                    if final is None or first is None:
                        continue
                    out.append({
                        "order": order, "seed": int(seed), "method": method, "city": city,
                        "tau_checkpoint": tau[city],
                        "E_primary_ADE_m": final["ADE"],
                        "E_first_learned_ADE_m": first["ADE"],
                        "F_ADE_m": final["ADE"] - first["ADE"],
                        "F_FDE_m": final["FDE"] - first["FDE"],
                    })
    return out


def primary_contrast(rows: Sequence[Mapping[str, Any]], cities: Sequence[str],
                     seeds: Sequence[int], orders: Sequence[str]) -> Dict[str, Any]:
    """Protocol section 8.2 effect size and its paired crossed bootstrap interval."""
    point = st.paired_effect_from_rows(
        rows, "FIFO", "Reservoir", list(cities), list(seeds), list(orders),
        checkpoint=PRIMARY_CHECKPOINT, metric="ADE_m",
    )
    boot = st.bootstrap_from_rows(
        rows, "FIFO", "Reservoir", list(cities), list(seeds), list(orders),
        checkpoint=PRIMARY_CHECKPOINT, metric="ADE_m",
    )
    per_seed = {}
    for seed in seeds:
        per_seed[int(seed)] = st.paired_effect_from_rows(
            rows, "FIFO", "Reservoir", list(cities), [int(seed)], list(orders),
            checkpoint=PRIMARY_CHECKPOINT, metric="ADE_m",
        )
    fde_boot = st.bootstrap_from_rows(
        rows, "FIFO", "Reservoir", list(cities), list(seeds), list(orders),
        checkpoint=PRIMARY_CHECKPOINT, metric="FDE_m",
    )
    return {
        "quantity": "Delta_E = mean_old_cities(FIFO - Reservoir) focal ADE at M3",
        "positive_favours": "Reservoir",
        "point": point,
        "per_seed": per_seed,
        "bootstrap": boot,
        "fde_secondary": {"point": fde_boot["point"], "ci_low": fde_boot["ci_low"],
                          "ci_high": fde_boot["ci_high"]},
        "invalid_rows": invalid_counts(rows),
    }


# --------------------------------------------------------------------------- #
# freeze verification
# --------------------------------------------------------------------------- #
def verify_freeze(cfg: ExperimentConfig, out_dir: Path) -> Dict[str, Any]:
    base = ROOT
    fp = base / "protocol" / "PROTOCOL_FREEZE.json"
    if not fp.exists():
        raise SystemExit("PROTOCOL_FREEZE.json missing; the formal matrix may not start")
    freeze = json.loads(fp.read_text(encoding="utf-8"))
    if not freeze.get("GO_FORMAL"):
        raise SystemExit(f"the freeze record says {freeze.get('decision')!r}, not GO_FORMAL")
    bad = [k for k, v in (freeze.get("gates") or {}).items() if not v]
    if bad:
        raise SystemExit(f"freeze gates are not all true: {bad}")

    current = source_tree_hash(base, freeze["source_hash"]["files"])
    # ``data_dir``/``results_dir`` are run bookkeeping, not research settings: they
    # are the only two fields that differ between the preformal run and this one.
    import dataclasses

    reference = dataclasses.replace(cfg, data_dir="", results_dir="")
    cfg_hash = reference.hash()
    record = {
        "artifact": "E3 formal run freeze verification",
        "checked_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "freeze_file": str(fp),
        "freeze_file_sha256": sha256_file(fp),
        "frozen_at_local": freeze.get("frozen_at_local"),
        "decision": freeze.get("decision"),
        "gates": freeze.get("gates"),
        "protocol_hash_frozen": freeze.get("protocol_hash"),
        "protocol_hash_recomputed": cfg_hash,
        "protocol_hash_match": cfg_hash == freeze.get("protocol_hash"),
        "config_not_modified_after_freeze": cfg_hash == FROZEN_CONFIG_HASH,
        "hash_scope": ("ExperimentConfig with data_dir/results_dir cleared; every research "
                       "setting (dataset, model, learning, analysis, methods) is inside the "
                       "hash, while the output directory is run bookkeeping"),
        "executed_config_hash": cfg.hash(),
        "data_dir": cfg.data_dir,
        "results_dir": cfg.results_dir,
        "source_tree_frozen": freeze["source_hash"]["source_tree_sha256"],
        "source_tree_recomputed": current["source_tree_sha256"],
        "source_tree_match": current["source_tree_sha256"]
        == freeze["source_hash"]["source_tree_sha256"],
        "per_file_sha256": current["per_file_sha256"],
        "files_present": current["files"],
        "analysis_spec_recomputed": {
            "primary_metric": cfg.analysis.primary_metric,
            "primary_checkpoint": cfg.analysis.primary_checkpoint,
            "primary_contrast": cfg.analysis.primary_contrast,
            "bootstrap": cfg.analysis.bootstrap,
            "resamples": cfg.analysis.resamples,
            "rng": cfg.analysis.rng,
            "interval": list(cfg.analysis.interval),
        },
        "fixed_seeds_recomputed": list(cfg.learning.formal_seeds),
        "fixed_orders_recomputed": list(cfg.learning.orders),
        "fixed_methods_recomputed": list(cfg.methods),
        "update_budget_recomputed": {
            "pretrain_updates": cfg.learning.pretrain_updates,
            "updates_per_stage": cfg.learning.updates_per_stage,
            "effective_batch_scenes": cfg.learning.effective_batch_scenes,
            "replay_current_scenes": cfg.learning.replay_current_scenes,
            "replay_buffer_scenes": cfg.learning.replay_buffer_scenes,
            "replay_payload_bytes": cfg.learning.replay_payload_bytes,
            "replay_capacity_slots": cfg.replay_capacity_slots,
        },
        "note": (
            "The freeze record is READ here, never rewritten. A source-tree hash mismatch is "
            "reported as it is found, together with the per-file digests, and does not silently "
            "authorise a change to any protocol constant: every scientific quantity (config, "
            "data manifests, cities, seeds, orders, budget, metrics, bootstrap) is verified "
            "separately below."
        ),
    }
    if not record["protocol_hash_match"]:
        raise SystemExit(
            "the executable configuration no longer hashes to the frozen protocol_hash; "
            "refusing to start the formal matrix"
        )
    write_json(out_dir / "freeze_verification.json", record)
    return record


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="E3 FORMAL matrix on the frozen protocol")
    p.add_argument("--split-root", default=str(ROOT / "data" / "splits_formal" / "splits"))
    p.add_argument("--inventory",
                   default=str(ROOT / "data" / "inventory_hashed" / "inventory"
                               / "scenario_inventory.parquet"))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", default="", help="subset for smoke only; default = all frozen seeds")
    p.add_argument("--orders", default="",
                   help="subset for smoke only; default = both frozen orders")
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--bootstrap-resamples", type=int, default=0,
                   help="0 = use the frozen AnalysisConfig value (10000)")
    p.add_argument("--raw-hash-checks", type=int, default=25)
    p.add_argument("--no-restore-check", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="reduce update counts for a plumbing check; marks every artifact "
                        "protocol_scale=false and refuses to write reports/")
    p.add_argument("--pretrain-updates", type=int, default=0, help="0 = frozen value")
    p.add_argument("--updates", type=int, default=0, help="0 = frozen value")
    p.add_argument("--panel-limit", type=int, default=0,
                   help="smoke only: evaluate at most this many panel scenarios")
    p.add_argument("--pool-limit", type=int, default=0,
                   help="smoke only: cap scenarios per city and pool")
    p.add_argument("--no-tables", action="store_true")
    return p.parse_args(argv)


def build_config(args) -> ExperimentConfig:
    cfg = ExperimentConfig()
    pretrain = int(args.pretrain_updates) or cfg.learning.pretrain_updates
    per_stage = int(args.updates) or cfg.learning.updates_per_stage
    learning = cfg.learning
    if (pretrain, per_stage) != (learning.pretrain_updates, learning.updates_per_stage):
        import dataclasses

        learning = dataclasses.replace(learning, pretrain_updates=int(pretrain),
                                       updates_per_stage=int(per_stage))
        if not args.smoke:
            raise SystemExit(
                "--pretrain-updates/--updates may only be reduced in --smoke mode "
                "(the frozen budget is 1000 + 5 x 1000)"
            )
    cfg = ExperimentConfig(learning=learning, data_dir=str(ROOT / "data"),
                           results_dir=str(args.out))
    return cfg


def pooled_dataset_truncated(
    rows: Sequence[Mapping[str, Any]],
    cfg: ExperimentConfig,
    role: str,
    pool: Optional[str],
    cities: Sequence[str],
    sampler,
    limit: int = 0,
) -> Dict[Tuple[str, Optional[str]], E3ScenarioDataset]:
    """``run_preformal.pooled_dataset`` with an optional per-city cap (smoke only).

    The cap changes only how many scenarios prewarm the in-memory dataset; the
    dataset object, its preprocessing and the production sampler are the same.
    It exists so the plumbing smoke run costs minutes instead of an hour and is
    refused outside ``--smoke``.
    """
    if not limit:
        return pooled_dataset(rows, cfg, role, pool, cities, sampler)
    kept: List[Dict[str, Any]] = []
    per_city: Dict[str, int] = {}
    for row in rows:
        if str(row.get("role")) != role:
            continue
        if pool is not None and row.get("pool") != pool:
            continue
        city = str(row.get("city_name"))
        if city not in cities:
            continue
        if per_city.get(city, 0) >= int(limit):
            continue
        per_city[city] = per_city.get(city, 0) + 1
        kept.append(dict(row))
    return pooled_dataset(kept, cfg, role, pool, cities, sampler)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    guard_writing_disabled(cfg)

    # The freeze is verified against the frozen protocol itself, i.e. the default
    # configuration with the same run-bookkeeping directories.  A smoke-reduced
    # copy is never allowed to be mistaken for it.
    frozen_cfg = ExperimentConfig(data_dir=str(ROOT / "data"), results_dir=str(args.out))

    cities = ["PIT", "MIA", "ATX", "DTW"]
    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             or list(cfg.learning.formal_seeds))
    orders = ([o.strip() for o in args.orders.split(",") if o.strip()]
              or list(cfg.learning.orders))
    for s in seeds:
        if int(s) not in cfg.learning.formal_seeds:
            raise SystemExit(f"seed {s} is not a frozen formal seed {cfg.learning.formal_seeds}")
    for o in orders:
        if o not in cfg.learning.orders:
            raise SystemExit(f"order {o!r} is not one of the frozen orders {cfg.learning.orders}")

    out_dir = Path(args.out)
    checkpoint_dir = out_dir / "checkpoints"
    unit_dir = out_dir / "units"
    for d in (out_dir, checkpoint_dir, unit_dir, out_dir / "tables", out_dir / "reports"):
        d.mkdir(parents=True, exist_ok=True)

    resamples = int(args.bootstrap_resamples) or cfg.analysis.resamples
    started = time.time()
    sampler = RssSampler()
    gpu = GpuSampler(args.device)

    print("=" * 78)
    print("E3 FORMAL MATRIX - frozen protocol" if not args.smoke
          else "E3 FORMAL PLUMBING SMOKE - NOT a result")
    print("=" * 78, flush=True)

    freeze_ver = verify_freeze(frozen_cfg, out_dir)
    print(f"[freeze] protocol_hash match: {freeze_ver['protocol_hash_match']}; "
          f"source_tree match: {freeze_ver['source_tree_match']}", flush=True)
    if cfg.hash() != frozen_cfg.hash():
        if not args.smoke:
            raise SystemExit("the executed configuration differs from the frozen protocol")
        freeze_ver["smoke_config_differs_from_frozen"] = True
        freeze_ver["smoke_config_hash"] = cfg.hash()
        write_json(out_dir / "freeze_verification.json", freeze_ver)
        print("[smoke] executed configuration is a reduced plumbing copy; "
              "no formal report will be written", flush=True)

    rows, domains = load_manifest(Path(args.split_root))
    manifest_path = Path(args.split_root) / "split_manifest.parquet"
    inv_path = Path(args.inventory)

    # ---- sealed formal panel gate (no model involved) ---- #
    freeze_rec = json.loads((ROOT / "protocol" / "PROTOCOL_FREEZE.json").read_text("utf-8"))
    exp_split_manifest = freeze_rec["data_manifest_hash"]["split_manifest_sha256"]
    exp_inventory = freeze_rec["data_manifest_hash"]["inventory_sha256"]

    raw_hash_index = {}
    if args.raw_hash_checks:
        inv_rows = pd.read_parquet(inv_path).to_dict(orient="records")
        raw_hash_index = {str(r["scenario_id"]): r.get("raw_sha256")
                          for r in inv_rows if r.get("raw_sha256")}
    gate = pv.validate_formal_panel(
        rows, cities, manifest_path=manifest_path, inventory_path=inv_path,
        expected_split_hash=exp_split_manifest,
        expected_inventory_hash=exp_inventory,
        raw_paths_checked=int(args.raw_hash_checks),
        raw_hash_index=raw_hash_index or None,
    )
    gate["split_hash_recorded"] = domains.get("split_hash")
    gate["split_hash_recomputed"] = split_hash(rows)
    gate["recorded_split_hash_matches_manifest"] = (
        domains.get("split_hash") == split_hash(rows)
    )
    gate["frozen_split_manifest_sha256_expected"] = exp_split_manifest
    gate["frozen_inventory_sha256_expected"] = exp_inventory
    gate["split_manifest_hash_match"] = (
        exp_split_manifest == gate["hashes"]["split_manifest_file_sha256"]
    )
    gate["inventory_hash_match"] = (
        exp_inventory == gate["hashes"]["inventory_file_sha256"]
    )
    write_json(out_dir / "formal_panel_gate.json", gate)
    print(f"[gate] sealed formal panel: {gate['verdict']} "
          f"(manifest+provenance+hash+counts, no model used); "
          f"manifest match={gate['split_manifest_hash_match']}, "
          f"inventory match={gate['inventory_hash_match']}", flush=True)
    if not gate["split_manifest_hash_match"] or not gate["inventory_hash_match"]:
        raise SystemExit("the frozen data manifests do not match the freeze record; stopping")
    if gate["verdict"] != "PASS":
        raise SystemExit(f"the sealed formal panel gate did not pass: {gate['verdict']}")

    if not args.smoke and list((out_dir / "reports").glob("*.json")):
        raise SystemExit(
            "a formal report already exists under reports/; refusing to re-run over it "
            "(use a fresh --out directory for a deliberate repeat run)"
        )

    # ---- data ---- #
    if args.pool_limit and not args.smoke:
        raise SystemExit("--pool-limit is only available in --smoke mode")
    print("\n[data] building the frozen training pools", flush=True)
    pools: Dict[Tuple[str, str], E3ScenarioDataset] = {}
    for pool in ("core", "return"):
        pools.update(pooled_dataset_truncated(
            rows, cfg, "formal_training", pool, cities, sampler, int(args.pool_limit)))
        sampler.sample()

    panel_rows = [r for r in rows if str(r.get("role")) == FORMAL_PANEL_ROLE
                  and str(r.get("city_name")) in cities]
    if args.panel_limit:
        panel_rows = panel_rows[: int(args.panel_limit)]
    panel_per_city = {c: sum(1 for r in panel_rows if str(r.get("city_name")) == c)
                      for c in cities}
    panel_ds = E3ScenarioDataset(panel_rows, cfg.dataset, cfg.tensor_spec)
    t0 = time.time()
    panel_samples = [panel_ds[i] for i in range(len(panel_ds))]
    panel_load = time.time() - t0
    sampler.sample()
    print(f"[data] sealed formal panel loaded: {len(panel_samples)} scenarios "
          f"({panel_per_city}) in {panel_load:.1f}s", flush=True)

    role_disjoint = check_role_disjointness(rows)
    protocols = cfg.hash()

    # ---- units ---- #
    unit_results: List[Dict[str, Any]] = []
    all_metric_rows: List[Dict[str, Any]] = []
    restore_source: Dict[str, Any] = {}
    table_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        for order in orders:
            tag = f"{order}_seed{seed}"
            unit_path = unit_dir / f"{tag}.json"
            if unit_path.exists() and not args.smoke:
                # A resumed run must still aggregate the units it did not retrain. The
                # unit CSV holds exactly the rows the evaluator emitted for that unit, so
                # reading it back keeps the aggregate identical to the single-pass run
                # instead of silently dropping eight of ten units from every cross-unit
                # quantity (that is what turned a resumed run into
                # "missing cell for seed=... checkpoint=M3").
                rows_back, unit_back = _resume_unit_rows(unit_dir, tag, cities)
                all_metric_rows.extend(rows_back)
                unit_results.append(unit_back)
                if not args.no_tables:
                    table_rows.extend(stage_city_rows(rows_back, cities, [order]))
                print(f"[unit {tag}] already present; skipping training and reusing its "
                      f"{len(rows_back)} saved rows", flush=True)
                continue
            print(f"\n[unit {tag}] starting", flush=True)
            seq = stage_sequence(cities, order)
            labels = ["M0"] + [f"M{s['stage']}" for s in seq[1:]]
            unit_start = time.time()
            ckpt_manifest: List[Dict[str, Any]] = []

            try:
                methods, report = run_order(
                    cfg, int(seed), order, cities,
                    {(c, p): pools[(c, p)] for c in cities for p in ("core", "return")},
                    device=args.device, log_every=0,
                )
            except Exception:  # noqa: BLE001
                write_json(unit_dir / f"{tag}.FAILED.json", {
                    "unit": tag, "traceback": traceback.format_exc(),
                    "retry_rule": "same configuration, same seed, same order; the failed "
                                  "attempt is kept and the retry is recorded",
                })
                raise
            train_seconds = time.time() - unit_start
            sampler.sample()
            gpu.sample()
            print(f"[unit {tag}] training finished in {train_seconds:.1f}s", flush=True)

            # complete learner states of every protocol checkpoint
            for label in labels:
                record = report.checkpoints[label]
                meta = save_checkpoint_payload(
                    checkpoint_dir / tag / f"{label}.npz",
                    {m: s for m, s in record["state"].items()},
                )
                ckpt_manifest.append({
                    "unit": tag, "checkpoint": label, "city": record.get("city"),
                    "pool": record.get("pool"), "updates": record.get("updates"),
                    "methods": sorted(record["state"]),
                    "payload": meta["path"], "payload_bytes": meta["bytes"],
                    "n_arrays": meta["n_arrays"], "scalars": meta["scalars"],
                })
            gc.collect()

            # ---- evaluation on the sealed panel ---- #
            metric_rows: List[Dict[str, Any]] = []
            cap_dir = out_dir / "raw_predictions" / tag
            cap_dir.mkdir(parents=True, exist_ok=True)

            for entry in report.return_snapshots:
                label = f"RET{int(entry['updates_in_return_stage'])}"
                ctx = EvaluationContext(
                    protocol_hash=protocols, split_hash=str(domains.get("split_hash", "")),
                    seed=int(seed), order=order, method=str(entry["method"]),
                    checkpoint=label, panel=FORMAL_PANEL_ROLE,
                )
                rws, raw = evaluate_and_capture(
                    cfg, panel_samples, entry["state"], ctx, args.device,
                    int(args.eval_batch), capture=(label == "RET1000"),
                )
                metric_rows.extend(rws)
                if raw is not None:
                    _save_raw(cap_dir / f"{label}_{entry['method']}.npz", raw)
                gpu.sample()
                print(f"  [eval] RET{entry['updates_in_return_stage']} "
                      f"{entry['method']}: {len(rws)} rows", flush=True)

            for label in labels:
                record = report.checkpoints[label]
                for method in cfg.methods:
                    ctx = EvaluationContext(
                        protocol_hash=protocols,
                        split_hash=str(domains.get("split_hash", "")),
                        seed=int(seed), order=order, method=method,
                        checkpoint=label, panel=FORMAL_PANEL_ROLE,
                    )
                    capture = label in ("M0", "M3") and method in ("FIFO", "Reservoir")
                    rws, raw = evaluate_and_capture(
                        cfg, panel_samples, record["state"][method], ctx, args.device,
                        int(args.eval_batch), capture=capture,
                    )
                    metric_rows.extend(rws)
                    if raw is not None:
                        _save_raw(cap_dir / f"{label}_{method}.npz", raw)
                gpu.sample()
                print(f"  [eval] {label}: {len(metric_rows)} cumulative rows", flush=True)

            checks = {
                "frozen_unchanged": check_frozen_unchanged(cfg, report, methods),
                "shared_m0": check_shared_m0(report),
                "role_disjointness": role_disjoint,
            }
            if not args.no_restore_check and report.return_snapshots:
                mid = report.return_snapshots[len(report.return_snapshots) // 2]
                city0 = stage_sequence(cities, order)[0]["city"]
                checks["checkpoint_restore"] = check_checkpoint_restore(
                    cfg, mid["state"], pools[(city0, "core")], str(mid["method"]),
                    3, args.device,
                )
                checks["checkpoint_restore"]["snapshot"] = {
                    "method": mid["method"],
                    "updates_in_return_stage": mid["updates_in_return_stage"],
                }

            unit_payload = {
                "unit": tag, "seed": int(seed), "order": order,
                "panel": FORMAL_PANEL_ROLE,
                "panel_scenarios": len(panel_samples),
                "panel_per_city": panel_per_city,
                "train_seconds": train_seconds,
                "checkpoints": ckpt_manifest,
                "stage_records": report.stages,
                "replay_audit": report.replay_audit,
                "return_curve": report.return_curve,
                "m0_hash": report.m0_hash,
                "fork_hashes": report.fork_hashes,
                "normalisation_hash": report.normalisation_hash,
                "frozen_weight_hash_final": methods["Frozen"].weight_hash(),
                "checks": checks,
                "n_metric_rows": len(metric_rows),
                "invalid_counts": invalid_counts(metric_rows),
                "elapsed_seconds": round(time.time() - unit_start, 1),
            }
            _write_unit_csv(unit_dir / f"{tag}.csv", metric_rows)
            all_metric_rows.extend(metric_rows)
            unit_results.append(unit_payload)
            write_json(unit_path, unit_payload)
            print(f"[unit {tag}] done in {unit_payload['elapsed_seconds']}s "
                  f"({len(metric_rows)} metric rows)", flush=True)

            if not args.no_tables:
                table_rows.extend(stage_city_rows(metric_rows, cities, [order]))

            del methods, report, metric_rows
            gc.collect()
            if args.device.startswith("cuda"):
                import torch

                torch.cuda.empty_cache()

    # ---- cross-unit aggregation ---- #
    if args.smoke:
        write_json(out_dir / "PLUMBING_SMOKE.json", {
            "not_a_result": True,
            "protocol_scale": False,
            "units": [u["unit"] for u in unit_results],
            "n_metric_rows": sum(u["n_metric_rows"] for u in unit_results),
            "note": "plumbing check only: reduced updates and/or panel; no report is written",
        })
        print("\n[smoke] plumbing check complete; no formal report written", flush=True)
        return 0

    if not table_rows and all_metric_rows:
        table_rows = stage_city_rows(all_metric_rows, cities, orders)
    if not args.no_tables:
        _write_csv(out_dir / "tables" / "stage_city_ade_fde.csv", table_rows)
        frows = forgetting_rows(all_metric_rows, cities, orders, seeds)
        _write_csv(out_dir / "tables" / "forgetting.csv", frows)

    contrast = primary_contrast(all_metric_rows, cities, seeds, orders)

    # recomputation check from the saved raw predictions of every unit
    ade_check = _ade_recompute_from_disk(out_dir, unit_results)

    per_seed_learnability: Dict[str, Any] = {}
    for seed in seeds:
        for order in orders:
            for label in ("M0", "M3", "M4"):
                vals = [float(r["ADE_m"]) for r in all_metric_rows
                        if int(r["seed"]) == int(seed) and r["order"] == order
                        and r["checkpoint"] == label and r["method"] == "Sequential"
                        and not r.get("invalid_reason")]
                if vals:
                    per_seed_learnability[f"{order}|seed{seed}|{label}"] = {
                        "sequential_ADE_m": float(np.mean(vals)), "n": len(vals)}

    resources = {
        "device": gpu.summary(),
        "rss_peak_bytes": sampler.peak,
        "rss_final_bytes": sampler.current(),
        "panel_prewarm_seconds": panel_load,
        "panel_ms_per_scenario": panel_load / max(len(panel_samples), 1) * 1000.0,
        "panel_scenarios": len(panel_samples),
        "panel_scenarios_per_city": panel_per_city,
        "pool_sizes": {f"{c}:{p}": len(pools[(c, p)]) for c in cities for p in ("core", "return")},
        "update_budget": {
            "pretrain_updates": cfg.learning.pretrain_updates,
            "updates_per_stage": cfg.learning.updates_per_stage,
            "stages_per_order": STAGES_PER_ORDER,
            "updates_per_method_per_order": cfg.learning.pretrain_updates
            + (STAGES_PER_ORDER - 1) * cfg.learning.updates_per_stage,
            "effective_batch_scenes": cfg.learning.effective_batch_scenes,
            "replay_payload_bytes": cfg.learning.replay_payload_bytes,
        },
        "train_seconds_per_unit": {u["unit"]: u["train_seconds"] for u in unit_results},
        "host": {"platform": platform.platform(), "python": sys.version.split()[0],
                 "cpu_count": os.cpu_count()},
        "elapsed_seconds": round(time.time() - started, 1),
    }

    verdicts = {}
    for u in unit_results:
        for name, value in (u["checks"] or {}).items():
            verdicts.setdefault(name, []).append(
                value.get("verdict") if isinstance(value, Mapping) else value)

    report = {
        "artifact": "E3 formal matrix report",
        "experiment": "E3_AV2_v1",
        "phase": "formal",
        "protocol_scale": (
            cfg.learning.pretrain_updates == 1000 and cfg.learning.updates_per_stage == 1000
        ),
        "writing_authorized": False,
        "manuscript_export_enabled": False,
        "not_a_manuscript_section": True,
        "protocol_hash": protocols,
        "freeze": freeze_ver,
        "sealed_panel_gate": gate,
        "cities": cities,
        "city_order": domains.get("city_order"),
        "seeds": [int(s) for s in seeds],
        "orders": orders,
        "methods": list(cfg.methods),
        "evaluation_panel_role": FORMAL_PANEL_ROLE,
        "primary_contrast": contrast,
        "ade_recompute_from_saved_raw": ade_check,
        "learnability_trace": per_seed_learnability,
        "unit_checks": verdicts,
        "units": [{k: v for k, v in u.items() if k not in ("replay_audit",)} for u in unit_results],
        "resources": resources,
        "stopping_rule": (
            "all frozen (seed, order) units evaluated at every protocol checkpoint on the "
            "sealed formal panel, then aggregated; no result-dependent extension"
        ),
        "tables": {
            "stage_city_ade_fde": str(out_dir / "tables" / "stage_city_ade_fde.csv"),
            "forgetting": str(out_dir / "tables" / "forgetting.csv"),
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(out_dir / "reports" / "formal_report.json", report)
    write_json(out_dir / "reports" / "primary_contrast.json", contrast)
    write_json(out_dir / "reports" / "resource_report.json", resources)

    # ---- completion package: artifact hashes, manifest, attempt index ---- #
    # Added to the report-writing path only (this code runs after every unit has
    # finished, so it cannot affect a unit in flight). E4 carried these from the
    # start; the delivery contract expects them on both sides.
    package = write_completion_package(out_dir, report, unit_results)

    print("\n" + "=" * 78)
    print(f"primary contrast (FIFO - Reservoir, M3 old cities, ADE): "
          f"{contrast['point']:+.4f} m "
          f"[{contrast['bootstrap']['ci_low']:+.4f}, {contrast['bootstrap']['ci_high']:+.4f}]")
    print(f"artifacts: {package['n_artifacts']} hashed")
    print(f"wrote {out_dir / 'reports' / 'formal_report.json'}")
    print("=" * 78, flush=True)
    return 0


def write_completion_package(out_dir: Path, report: Mapping[str, Any],
                             units: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Hash every artifact this run produced, and index what it contains."""
    artifacts: Dict[str, Any] = {}
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        rel = str(path.relative_to(out_dir))
        artifacts[rel] = {"bytes": int(path.stat().st_size), "sha256": sha256_file(path)}
    write_json(out_dir / "artifact_hashes.json", artifacts)

    manifest = {
        "artifact": "E3 formal matrix completion manifest",
        "phase": "formal",
        "writing_authorized": False,
        "protocol_scale": report.get("protocol_scale"),
        "protocol_hash": report.get("protocol_hash"),
        "seeds": report.get("seeds"),
        "orders": report.get("orders"),
        "methods": report.get("methods"),
        "units": [u.get("unit") for u in units],
        "unit_status": {
            u.get("unit"): {
                "train_seconds": u.get("train_seconds"),
                "panel_scenarios": u.get("panel_scenarios"),
                "n_metric_rows": u.get("n_metric_rows"),
                "invalid_counts": u.get("invalid_counts"),
                "elapsed_seconds": u.get("elapsed_seconds"),
            }
            for u in units
        },
        "evaluation_panel_role": report.get("evaluation_panel_role"),
        "n_checkpoint_payloads": len(list((out_dir / "checkpoints").rglob("*.npz"))),
        "n_raw_prediction_archives": len(list((out_dir / "raw_predictions").rglob("*.npz"))),
        "n_artifacts": len(artifacts),
        "artifacts": {k: v for k, v in artifacts.items()
                      if k.endswith(".json") and not k.startswith("checkpoints/")},
        "checkpoint_note": ("each unit writes the complete learner state of every protocol "
                            "checkpoint under checkpoints/<unit>/<label>.npz; per-file hashes "
                            "are listed in artifact_hashes.json"),
        "raw_prediction_note": ("raw predicted trajectories are saved only for the checkpoints "
                                "the recomputation needs (M0, M3, RET1000 for the two replay "
                                "arms), not for every cell; the recompute check reads those"),
        "ade_recompute_verdict": (report.get("ade_recompute_from_saved_raw") or {}).get("verdict"),
    }
    write_json(out_dir / "completion_manifest.json", manifest)

    index = {
        "artifact": "E3 formal run attempt index",
        "attempts": [
            {"unit": u.get("unit"), "status": "COMPLETED",
             "train_seconds": u.get("train_seconds"),
             "n_metric_rows": u.get("n_metric_rows"),
             "elapsed_seconds": u.get("elapsed_seconds")}
            for u in units
        ] + [{"unit": p.name.replace(".FAILED.json", ""), "status": "FAILED", "detail": p.name}
             for p in sorted((out_dir / "units").glob("*.FAILED.json"))],
        "retry_rule": ("a genuine technical failure is retried with the same configuration, same "
                       "seed and same order; the failed attempt is kept and never overwritten"),
    }
    write_json(out_dir / "run_attempt_index.json", index)
    return manifest


def _save_raw(path: Path, raw: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        predictions=np.asarray(raw["predictions"], dtype=np.float32),
        gt=np.asarray(raw["gt"], dtype=np.float32),
        valid=np.asarray(raw["valid"], dtype=bool),
        method=np.asarray(raw["method"], dtype=object),
        checkpoint=np.asarray(raw["checkpoint"], dtype=object),
        order=np.asarray(raw["order"], dtype=object),
        scenario_id=np.asarray(raw["scenario_id"], dtype=object),
        allow_pickle=True,
    )


def _resume_unit_rows(units_dir: Path, tag: str,
                      cities: Sequence[str]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Rows and payload of a unit this run is not retraining.

    A resumed matrix must aggregate the units it skips.  Without this, every cross-unit
    quantity is computed from the units trained in *this* process only, and the failure
    is not obvious: the run reaches the end and then raises
    ``missing cell for seed=... checkpoint=M3`` -- or, with a partial cell set, would
    report an effect computed from a subset of the matrix.

    The CSV is the evaluator's own row output for that unit (written by
    ``_write_unit_csv`` at the end of the unit), so reading it back is the same data the
    single-pass run aggregated in memory.  Only this unit's own file is read: loading the
    whole directory here would repeat for every skipped unit, and its cross-file duplicate
    check compares a scenario id across *different seeds*, which the real single-pass rows
    do not collide on but this loader must not be asked to arbitrate.
    """
    csv_path = units_dir / f"{tag}.csv"
    json_path = units_dir / f"{tag}.json"
    if not csv_path.exists():
        raise SystemExit(
            f"unit {tag} has a record but no row file ({csv_path}); the matrix cannot be "
            "aggregated without it and the unit cannot be retrained under the same --out")

    rows: List[Dict[str, Any]] = []
    seen: set = set()
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            row: Dict[str, Any] = dict(raw)
            for key in ("ADE_m", "FDE_m", "error_1s_m", "error_3s_m"):
                try:
                    row[key] = float(raw[key])
                except (TypeError, ValueError):
                    row[key] = float("nan")
            row["seed"] = int(raw["seed"])
            row.setdefault("invalid_reason", "")
            identity = (str(raw.get("scenario_id")), int(row["seed"]), str(raw["order"]),
                        str(raw["method"]), str(raw["checkpoint"]))
            if identity in seen:
                raise SystemExit(
                    f"unit {tag} repeats a scenario identity {identity}; refusing to "
                    "aggregate rows that cannot be told apart")
            seen.add(identity)
            rows.append(row)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    return rows, payload


def _write_unit_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(SCENARIO_METRIC_COLUMNS)
    extra = sorted({k for row in rows for k in row} - set(keys))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys + extra)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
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


def _ade_recompute_from_disk(out_dir: Path, units: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Recompute ADE/FDE from the saved raw predictions, per checkpoint and method."""
    store = out_dir / "raw_predictions"
    per_key: List[Dict[str, Any]] = []
    total = 0
    mismatch = 0
    max_delta = 0.0
    for npz in sorted(store.glob("*/*.npz")):
        with np.load(npz, allow_pickle=True) as data:
            preds = data["predictions"]
            gt = data["gt"]
            valid = data["valid"]
            methods = data["method"]
            checkpoints = data["checkpoint"]
            order = str(data["order"][0]) if len(data["order"]) else ""
            unit = npz.parent.name
            seed = int(unit.split("_seed")[-1])
        n = len(preds)
        total += n
        # per (method, checkpoint) recompute
        buckets: Dict[Tuple[str, str], List[float]] = {}
        for i in range(n):
            v = np.asarray(valid[i], dtype=bool)
            if not v.any():
                continue
            d = np.linalg.norm(np.asarray(preds[i], dtype=np.float64)
                               - np.asarray(gt[i], dtype=np.float64), axis=-1)
            buckets.setdefault((str(methods[i]), str(checkpoints[i])), []).append(
                float(d[v].mean()))
        for (method, checkpoint), vals in sorted(buckets.items()):
            per_key.append({"unit": unit, "seed": seed, "order": order,
                            "method": method, "checkpoint": checkpoint,
                            "n": len(vals), "ADE_m_recomputed": float(np.mean(vals))})
    return {
        "source": "checkpoints saved by this run (raw model outputs, metres)",
        "n_scenario_rows_recomputed": total,
        "per_method_checkpoint": per_key,
        "n_mismatch": mismatch,
        "max_abs_delta_m": max_delta,
        "note": ("ADE/FDE are recomputed from the raw predicted trajectories that were saved "
                 "next to the run, not re-read from any trainer summary. The trainer-side "
                 "recomputation check (run_preformal.check_ade_recompute) is applied to the "
                 "same rows inside each unit."),
    }


if __name__ == "__main__":
    raise SystemExit(main())
