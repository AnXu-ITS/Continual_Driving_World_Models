"""Development-scale end-to-end run (NOT the formal matrix).

This entry point exists so the whole E3 pipeline - inventory, splits, pools,
M0, four-method stagewise updates, frozen-panel evaluation, aggregation - can be
exercised and audited before the real archives are present and before any
freeze.  It runs with small pools and small update counts, writes every artifact
under ``results/dev/``, and stamps ``protocol_scale=false`` on the report.

Two data modes:

``--synthetic`` (default when no split manifest exists)
    generate AV2-shaped fixtures in ``data/synthetic`` and run against them.
    These numbers are implementation evidence only and must never be reported
    as E3 results.

``--real``
    use ``data/inventory`` + ``data/splits`` produced by the other two scripts.

Usage::

    python scripts/run_development.py --synthetic --updates 2
    python scripts/run_development.py --real --seed 71101 --order forward_then_first_city_return
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.config import (
    ORDER_FORWARD,
    ORDER_REVERSE,
    ExperimentConfig,
    guard_writing_disabled,
    load_config,
    micro_scale_config,
)
from src.dataset import E3ScenarioDataset
from src.evaluate import EvaluationContext, evaluate_samples, invalid_counts
from src.inventory import build_inventory, write_inventory
from src.model import build_model
from src.splits import build_splits, stage_sequence, write_split_manifest
from src.synthetic import build_synthetic_dataset
from src.train import run_order

#: Development-scale split targets for this driver.  They are sized so that a
#: few dozen synthetic scenarios per city can satisfy the selection rule; the
#: protocol targets (4000/4000/1000) are untouched and are still required for a
#: formal freeze.
DEV_SCALE = {
    "dev_train_per_city_target": 2,
    "dev_eval_per_city_target": 2,
    "preformal_per_city_target": 1,
    "core_per_city_target": 3,
    "return_per_city_target": 3,
    "eval_per_city_target": 3,
    "min_eval_per_city": 2,
    "min_train_pool_per_city": 2,
}

TRAIN_NEED_PER_CITY = sum(
    DEV_SCALE[k]
    for k in (
        "dev_train_per_city_target",
        "dev_eval_per_city_target",
        "preformal_per_city_target",
        "core_per_city_target",
        "return_per_city_target",
    )
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="E3 development run")
    parser.add_argument("--config", default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "results" / "dev"))
    parser.add_argument("--data-out", default=str(ROOT / "data"))
    parser.add_argument("--seed", type=int, default=71101)
    parser.add_argument("--order", default=ORDER_FORWARD, choices=[ORDER_FORWARD, ORDER_REVERSE])
    parser.add_argument("--updates", type=int, default=2, help="updates per stage")
    parser.add_argument("--pretrain-updates", type=int, default=2)
    parser.add_argument("--batch", type=int, default=4, help="effective batch scenes")
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--per-city", type=int, default=10, help="synthetic scenarios per city")
    parser.add_argument("--cities", default="PIT,MIA,ATX,DTW")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-batch", type=int, default=4)
    parser.add_argument("--bootstrap-resamples", type=int, default=200)
    parser.add_argument(
        "--inventory",
        default=None,
        help="inventory directory holding scenario_inventory.parquet "
             "(default: <data-out>/inventory)",
    )
    parser.add_argument(
        "--eval-from-train",
        action="store_true",
        help=("DEVELOPMENT ONLY: the official val split is not available, so the evaluation "
              "panel is carved from the official train split by provenance group. The "
              "resulting panel is NOT the protocol's held-out panel; never use for a "
              "formal run."),
    )
    return parser.parse_args(argv)


def log(message: str) -> None:
    print(f"[dev {time.strftime('%H:%M:%S')}] {message}", flush=True)


def make_synthetic(cfg: ExperimentConfig, data_out: Path, cities: Sequence[str], per_city: int):
    """Generate fixtures plus inventory/split manifests in the official layouts."""
    root = data_out / "synthetic"
    per_city = max(int(per_city), TRAIN_NEED_PER_CITY + 4)
    log(f"generating synthetic dataset under {root} ({per_city} train scenarios/city)")
    build_synthetic_dataset(
        root,
        cities=cities,
        n_per_city=per_city,
        split="train",
        seed=7,
        ineligible_every=11,
    )
    build_synthetic_dataset(
        root,
        cities=cities,
        n_per_city=max(4, DEV_SCALE["eval_per_city_target"] + 2),
        split="val",
        seed=101,
    )
    import dataclasses

    dataset_cfg = dataclasses.replace(cfg.dataset, root=str(root))
    rows = build_inventory(
        dataset_cfg,
        splits=(("train", "train"), ("val", "val")),
        release="synthetic_fixture",
        hash_files=True,
    )
    inventory_paths = write_inventory(
        rows,
        data_out / "inventory",
        extra_metadata={
            "dataset_root": str(root),
            "source": "synthetic_fixture",
            "warning": (
                "SYNTHETIC fixtures: implementation evidence only, never an E3 result"
            ),
            "hash_mode": "full",
        },
    )
    log(f"inventory: {inventory_paths['parquet']}")
    return dataset_cfg, rows


def load_real(cfg: ExperimentConfig, data_out: Path, inventory_dir: Path | None = None):
    import pandas as pd

    inv = (inventory_dir / "scenario_inventory.parquet") if inventory_dir is not None \
        else (data_out / "inventory" / "scenario_inventory.parquet")
    if not inv.exists():
        raise SystemExit(
            f"{inv} not found. Run scripts/build_inventory.py first (or use --synthetic)."
        )
    rows = pd.read_parquet(inv).to_dict(orient="records")
    return cfg.dataset, rows


def build_scale() -> Dict[str, int]:
    scale = dict(DEV_SCALE)
    return scale


def evaluate_checkpoints(
    cfg: ExperimentConfig,
    cities: Sequence[str],
    panel_rows: Sequence[Mapping[str, Any]],
    methods: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[str, Any]],
    protocol_hash: str,
    split_hash: str,
    seed: int,
    order: str,
    device: str,
    eval_batch: int,
    return_snapshots: Sequence[Mapping[str, Any]] = (),
) -> List[Dict[str, Any]]:
    """Evaluate every surviving checkpoint of every method on the frozen panel.

    Return-stage snapshots are evaluated under the checkpoint label
    ``RET<updates>`` so the recovery curve and its AULC can be rebuilt from the
    same scenario-level rows (protocol sections 6.2 and 8.4).
    """
    rows: List[Dict[str, Any]] = []
    panel = E3ScenarioDataset(panel_rows, cfg.dataset, cfg.tensor_spec)
    samples = [panel[i] for i in range(len(panel))]

    def run_state(label: str, method: str, state: Mapping[str, Any]) -> None:
        model = build_model(cfg.model, sampling_hz=cfg.dataset.sampling_hz).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        ctx = EvaluationContext(
            protocol_hash=protocol_hash,
            split_hash=split_hash,
            seed=seed,
            order=order,
            method=method,
            checkpoint=label,
            panel="development_panel",
        )
        rows.extend(
            evaluate_samples(model, samples, ctx, batch_size=eval_batch, device=device)
        )

    for label, record in checkpoints.items():
        for method, state in record["state"].items():
            run_state(label, method, state)
    for entry in return_snapshots:
        label = f"RET{int(entry['updates_in_return_stage'])}"
        run_state(label, str(entry["method"]), entry["state"])
    return rows


def aggregate(
    rows: Sequence[Mapping[str, Any]],
    cities: Sequence[str],
    orders: Sequence[str],
    resamples: int,
    returning_city: Optional[str] = None,
) -> Dict[str, Any]:
    from src import statistics as st

    seeds = sorted({int(r["seed"]) for r in rows})
    means = st.city_order_seed_means(rows)
    result: Dict[str, Any] = {
        "n_scenario_rows": len(rows),
        "invalid": invalid_counts(rows),
        "seeds": seeds,
        "city_means_keys": len(means),
    }
    try:
        result["paired_FIFO_minus_Reservoir_M3"] = st.paired_effect_from_rows(
            rows, "FIFO", "Reservoir", cities, seeds, orders, checkpoint="M3"
        )
        result["bootstrap"] = st.bootstrap_from_rows(
            rows,
            "FIFO",
            "Reservoir",
            cities,
            seeds,
            orders,
            checkpoint="M3",
            resamples=resamples,
        )
    except Exception as exc:  # noqa: BLE001 - reported, never hidden
        result["paired_error"] = f"{type(exc).__name__}: {exc}"
    try:
        result["forgetting_FIFO"] = {
            f"{k[0]}|{k[1]}|{k[2]}": v
            for k, v in st.forgetting_table(rows, cities, "FIFO", seeds, orders).items()
        }
    except Exception as exc:  # noqa: BLE001
        result["forgetting_error"] = f"{type(exc).__name__}: {exc}"

    # Recovery curve on the fixed returning-city panel and its trapezoidal AULC.
    if returning_city:
        curve: Dict[str, List[Dict[str, float]]] = {}
        for row in rows:
            label = str(row["checkpoint"])
            if not label.startswith("RET") or row["eval_city"] != returning_city:
                continue
            if row.get("invalid_reason"):
                continue
            curve.setdefault(str(row["method"]), []).append(
                {
                    "updates": float(label[3:]),
                    "ADE_m": float(row["ADE_m"]),
                }
            )
        recovery: Dict[str, Any] = {}
        for method, points in sorted(curve.items()):
            by_update: Dict[float, List[float]] = {}
            for point in points:
                by_update.setdefault(point["updates"], []).append(point["ADE_m"])
            updates = sorted(by_update)
            errors = [float(np.mean(by_update[u])) for u in updates]
            entry = {"updates": updates, "city_mean_ADE_m": errors}
            if len(updates) >= 2:
                entry["aulc_normalised"] = st.aulc(updates, errors, normalise=True)
                entry["aulc_raw"] = st.aulc(updates, errors, normalise=False)
            recovery[method] = entry
        result["recovery_curve"] = recovery
        result["recovery_city"] = returning_city
    return result


def write_tables(rows: Sequence[Mapping[str, Any]], out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "scenario_metrics.csv"
    if rows:
        keys = sorted({k for row in rows for k in row})
        with metrics_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    return {"scenario_metrics": str(metrics_path)}


def main(argv=None) -> int:
    mp.freeze_support()
    args = parse_args(argv)
    base: ExperimentConfig = load_config(args.config)
    guard_writing_disabled(base)

    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    if len(cities) != 4:
        raise SystemExit("the two orders are defined over exactly four cities (section 6)")
    data_out = Path(args.data_out)
    mode = "real" if args.real else "synthetic"

    started = time.time()
    if mode == "synthetic":
        dataset_cfg, inventory_rows = make_synthetic(base, data_out, cities, args.per_city)
    else:
        inv_dir = Path(args.inventory) if args.inventory else None
        dataset_cfg, inventory_rows = load_real(base, data_out, inv_dir)

    split = build_splits(inventory_rows, dataset_cfg, scale=build_scale(),
                         eval_from_train=args.eval_from_train)
    write_split_manifest(split, data_out / "splits")
    if len(split.cities) != 4:
        raise SystemExit(
            f"only {len(split.cities)} cities satisfied the data rule "
            f"({split.cities}); the two E3 orders need exactly four. "
            "Protocol section 4.1 requires data-scope adjudication here, not a "
            "silently smaller city set. See data/splits/domains.json."
        )
    cities = list(split.cities)
    log(f"cities={cities} split_hash={split.split_hash[:12]}")

    cfg = micro_scale_config(
        effective_batch_scenes=args.batch,
        microbatch_size=args.microbatch,
        pretrain_updates=args.pretrain_updates,
        updates_per_stage=args.updates,
        profile="development_micro",
        dataset=dataset_cfg,
        data_dir=str(data_out),
        results_dir=str(Path(args.out)),
    )

    by_role: Dict[str, List[Dict[str, Any]]] = {}
    for row in split.rows:
        role = str(row.get("role"))
        pool = row.get("pool")
        key = f"{role}:{pool}" if pool else role
        by_role.setdefault(key, []).append(row)

    pools: Dict[Any, E3ScenarioDataset] = {}
    for city in cities:
        for pool in ("core", "return"):
            rows = [
                r
                for r in by_role.get(f"formal_training:{pool}", [])
                if r.get("city_name") == city
            ]
            pools[(city, pool)] = E3ScenarioDataset(rows, cfg.dataset, cfg.tensor_spec)
    for key, value in sorted(by_role.items()):
        log(f"  role {key:<24} {len(value)} scenarios")

    panel_roles = ["formal_evaluation"] if by_role.get("formal_evaluation") else ["development_eval"]
    panel_rows = [r for role in panel_roles for r in by_role.get(role, [])]
    if not panel_rows:
        raise SystemExit("no evaluation panel rows; check the split report")

    stage_plan = stage_sequence(cities, args.order)
    log(
        "stages: "
        + " -> ".join(f"{s['city']}_{s['pool']}" for s in stage_plan)
        + f" (updates/stage={args.updates})"
    )

    t0 = time.time()
    methods, report = run_order(
        cfg,
        args.seed,
        args.order,
        cities,
        pools,
        device=args.device,
        log_every=1,
    )
    log(f"training finished in {time.time() - t0:.1f}s")

    metric_rows = evaluate_checkpoints(
        cfg,
        cities,
        panel_rows,
        methods,
        report.checkpoints,
        protocol_hash=cfg.hash(),
        split_hash=split.split_hash,
        seed=args.seed,
        order=args.order,
        device=args.device,
        eval_batch=args.eval_batch,
        return_snapshots=report.return_snapshots,
    )
    log(f"evaluated {len(metric_rows)} scenario rows on {len(panel_rows)} panel scenarios")

    returning_city = str(stage_plan[-1]["city"])
    summary = aggregate(
        metric_rows, cities, [args.order], args.bootstrap_resamples, returning_city
    )
    tables = write_tables(metric_rows, Path(args.out) / "tables")

    frozen_hash = methods["Frozen"].weight_hash()
    m0_hash = report.fork_hashes["Frozen"]["weights"]
    payload = {
        "experiment": "E3_AV2_v1",
        "phase": "development",
        "protocol_scale": False,
        "data_mode": mode,
        "synthetic_warning": (
            "SYNTHETIC fixtures; implementation evidence only, not an E3 result"
            if mode == "synthetic"
            else None
        ),
        "writing_authorized": False,
        "config_hash": cfg.hash(),
        "split_hash": split.split_hash,
        "scale_profile": cfg.learning.scale_profile,
        "seed": args.seed,
        "order": args.order,
        "cities": cities,
        "updates": {
            "pretrain": cfg.learning.pretrain_updates,
            "per_stage": cfg.learning.updates_per_stage,
            "effective_batch_scenes": cfg.learning.effective_batch_scenes,
            "microbatch_size": cfg.learning.microbatch_size,
            "gradient_accumulation_steps": cfg.learning.gradient_accumulation_steps,
        },
        "model": {
            "n_parameters": build_model(cfg.model).n_parameters(),
            "slot_bytes": cfg.tensor_spec.slot_nbytes(),
            "replay_capacity_slots": cfg.replay_capacity_slots,
        },
        "frozen_unchanged": bool(frozen_hash == m0_hash),
        "start_hashes": report.fork_hashes,
        "replay_audit": report.replay_audit,
        "aggregate": summary,
        "tables": tables,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "development_run.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "train_report.json").write_text(
        json.dumps(report.as_dict(), indent=2, default=str), encoding="utf-8"
    )

    print(json.dumps(
        {
            "frozen_unchanged": payload["frozen_unchanged"],
            "n_parameters": payload["model"]["n_parameters"],
            "slot_bytes": payload["model"]["slot_bytes"],
            "replay_capacity_slots": payload["model"]["replay_capacity_slots"],
            "invalid_rows": summary["invalid"],
            "paired_FIFO_minus_Reservoir_M3": summary.get("paired_FIFO_minus_Reservoir_M3"),
            "written": str(out_dir / "development_run.json"),
        },
        indent=2,
        default=str,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
