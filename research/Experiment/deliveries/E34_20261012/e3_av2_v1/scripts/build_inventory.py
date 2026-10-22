"""Build the E3 scenario inventory (protocol section 2.3).

Development entry point.  It never trains and never touches the official test
split.  Every discovered parquet file becomes one inventory row, including the
files that fail eligibility, with a controlled ``exclusion_reason``.

Usage::

    python scripts/build_inventory.py --root C:\\E34_data\\av2_motion --limit 200
    python scripts/build_inventory.py --no-hash --split train

``--no-hash`` skips the per-file SHA256 (raw and map) so a quick structural pass
does not read the whole archive; the hash mode is recorded in ``inventory.json``
so a manifest can never claim hashes it does not have.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DatasetConfig, ExperimentConfig, guard_writing_disabled, load_config
from src.inventory import build_inventory, discover_scenarios, write_inventory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="E3 AV2 scenario inventory")
    parser.add_argument("--config", default=None, help="resolved YAML config")
    parser.add_argument("--root", default=None, help="AV2 motion root override")
    parser.add_argument("--out", default=str(ROOT / "data"), help="output directory")
    parser.add_argument("--split", default="train,val", help="comma separated split dirs")
    parser.add_argument("--limit", type=int, default=None, help="max files per split")
    parser.add_argument("--release", default=None, help="source release label")
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="skip raw/map SHA256 (structural pass only; recorded in inventory.json)",
    )
    parser.add_argument("--progress-every", type=int, default=500)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    mp.freeze_support()
    args = parse_args(argv)
    cfg: ExperimentConfig = load_config(args.config)
    guard_writing_disabled(cfg)
    dataset_cfg: DatasetConfig = cfg.dataset
    if args.root:
        import dataclasses

        dataset_cfg = dataclasses.replace(dataset_cfg, root=args.root)

    split_pairs = []
    for name in [s.strip() for s in args.split.split(",") if s.strip()]:
        official = "train" if name == "train" else ("val" if name == "val" else name)
        if name == "test":
            raise SystemExit("E3 never inventories the official test split (section 3.1)")
        split_pairs.append((name, official))

    started = time.time()

    def progress(done: int, total: int) -> None:
        print(f"  ... {done} files inventoried ({time.time() - started:.0f}s)", flush=True)

    rows = build_inventory(
        dataset_cfg,
        splits=split_pairs,
        limit_per_split=args.limit,
        release=args.release or "av2_motion_forecasting",
        hash_files=not args.no_hash,
        progress_every=args.progress_every,
        on_progress=progress,
    )

    out_dir = Path(args.out) / "inventory"
    paths = write_inventory(
        rows,
        out_dir,
        extra_metadata={
            "dataset_root": dataset_cfg.root,
            "splits": [list(p) for p in split_pairs],
            "limit_per_split": args.limit,
            "hash_mode": "none" if args.no_hash else "full",
            "config_hash": cfg.hash(),
            "elapsed_seconds": round(time.time() - started, 1),
            "writing_authorized": False,
            "phase": "development",
        },
    )
    summary = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    print(f"inventory rows      : {summary['n_files']}")
    print(f"eligible            : {summary['n_eligible']}")
    print(f"eligible by city    : {summary['eligible_by_city']}")
    print(f"exclusion reasons   : {summary['exclusion_counts']}")
    print(f"written             : {paths['parquet']}")
    print(f"                      {paths['json']}")
    if summary["n_files"] == 0:
        print(
            "NOTE: no scenario files found. The AV2 archives are downloaded and "
            "extracted by a separate process; this is not an error of the code.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
