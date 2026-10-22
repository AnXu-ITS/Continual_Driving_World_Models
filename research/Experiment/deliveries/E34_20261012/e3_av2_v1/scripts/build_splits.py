"""Build the research split manifest (protocol sections 3, 4).

Reads ``data/inventory/scenario_inventory.parquet`` and writes
``data/splits/split_manifest.parquet`` plus ``data/splits/domains.json``.

Development-scale runs pass ``--dev-scale`` (or explicit target overrides) to
shrink the per-city targets; the rules and the leak guards stay identical, and
the achieved sizes are recorded so a shrunken run cannot masquerade as the
formal-scale manifest.

Usage::

    python scripts/build_splits.py --dev-scale
    python scripts/build_splits.py --core 4000 --return 4000 --eval 1000
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ExperimentConfig, guard_writing_disabled, load_config
from src.inventory import read_inventory
from src.splits import build_splits, write_split_manifest

#: Development-scale targets.  These are deliberately small so the whole
#: pipeline can be exercised without the 57 GB archive; they are NOT the
#: protocol targets (4000/4000/1000), and a shrunken manifest can never be
#: mistaken for a frozen one because the scale is written into the report.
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="E3 split manifest")
    parser.add_argument("--config", default=None)
    parser.add_argument("--inventory", default=str(ROOT / "data" / "inventory"))
    parser.add_argument("--out", default=str(ROOT / "data"))
    parser.add_argument("--dev-scale", action="store_true")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="do not fail when fewer than n_cities qualify (development only)",
    )
    parser.add_argument(
        "--eval-from-train",
        action="store_true",
        help=("DEVELOPMENT ONLY: draw the evaluation panel from the official train split "
              "because the official val split is not available yet. The resulting panel is "
              "NOT the protocol's held-out panel and the manifest records that. Never use "
              "this for a formal run."),
    )
    parser.add_argument("--core", type=int, default=None)
    parser.add_argument("--return", dest="return_", type=int, default=None)
    parser.add_argument("--eval", dest="eval_", type=int, default=None)
    parser.add_argument("--dev-train", type=int, default=None)
    parser.add_argument("--dev-eval", type=int, default=None)
    parser.add_argument("--preformal", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    mp.freeze_support()
    args = parse_args(argv)
    cfg: ExperimentConfig = load_config(args.config)
    guard_writing_disabled(cfg)

    rows = read_inventory(Path(args.inventory) / "scenario_inventory.parquet")
    scale = dict(DEV_SCALE) if args.dev_scale else {}
    if args.core is not None:
        scale["core_per_city_target"] = args.core
    if args.return_ is not None:
        scale["return_per_city_target"] = args.return_
    if args.eval_ is not None:
        scale["eval_per_city_target"] = args.eval_
    if args.dev_train is not None:
        scale["dev_train_per_city_target"] = args.dev_train
    if args.dev_eval is not None:
        scale["dev_eval_per_city_target"] = args.dev_eval
    if args.preformal is not None:
        scale["preformal_per_city_target"] = args.preformal
    if scale and "min_eval_per_city" not in scale:
        # A shrunken run must relax the protocol floors explicitly.
        scale["min_eval_per_city"] = max(1, scale.get("eval_per_city_target", 1) // 4)
        scale["min_train_pool_per_city"] = max(
            1, scale.get("core_per_city_target", 1) // 4
        )

    result = build_splits(rows, cfg.dataset, scale=scale,
                          eval_from_train=args.eval_from_train)
    paths = write_split_manifest(result, Path(args.out) / "splits")

    report = dict(result.report)
    report["cities"] = result.cities
    report["split_hash"] = result.split_hash
    report["scale_relaxed"] = bool(scale)
    report["protocol_floors"] = {
        "eval_per_city_target": cfg.dataset.eval_per_city_target,
        "min_eval_per_city": cfg.dataset.min_eval_per_city,
        "core_per_city_target": cfg.dataset.core_per_city_target,
        "return_per_city_target": cfg.dataset.return_per_city_target,
        "note": (
            "a shrunken scale is a development convenience; the formal freeze "
            "requires the protocol targets and floors"
        ),
    }
    if not result.cities:
        report["blocking_condition"] = (
            "no city satisfied the selection rule; protocol section 4.1 requires "
            "data-scope adjudication instead of silent substitution"
        )
    (Path(args.out) / "splits" / "split_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )

    counts: dict = {}
    for row in result.rows:
        key = f"{row.get('role')}:{row.get('pool')}" if row.get("pool") else str(row.get("role"))
        counts[key] = counts.get(key, 0) + 1
    print(f"cities              : {result.cities}")
    print(f"split hash          : {result.split_hash}")
    print(f"role/pool counts    : {counts}")
    print(f"provenance source   : {report.get('provenance_group_source')}")
    print(f"duplicate audit     : {report.get('duplicate_audit')}")
    print(f"written             : {paths['parquet']}")
    print(f"                      {paths['domains']}")
    if len(result.cities) < cfg.dataset.n_cities:
        print(
            f"STOP: only {len(result.cities)} of {cfg.dataset.n_cities} cities "
            "satisfied the section 4.1 data rule. Protocol section 4.1 requires "
            "data-scope adjudication; this is not a valid split manifest for the "
            "two four-city orders. See split_report.json.",
            flush=True,
        )
        if not args.allow_partial:
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
