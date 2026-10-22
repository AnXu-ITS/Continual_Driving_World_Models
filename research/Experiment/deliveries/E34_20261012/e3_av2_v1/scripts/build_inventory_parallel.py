"""Sharded parallel driver for the E3 scenario inventory.

Why this exists
---------------
The single-process scan measured about 2.4 h for 224,896 scenarios (about 27 ms each, roughly
70% parquet reading and 30% map JSON parsing, with eligibility under 1%). The work is
embarrassingly parallel per scenario.

This wrapper does not modify `src/inventory.py` or `scripts/build_inventory.py`. It calls the
production per-file `inventory_row` directly, shards the file list by a stable hash of the
scenario id, runs the shards in worker processes, and merges the rows with the same
`write_inventory` writer the serial path uses, so the output schema is identical.

Usage::

    python scripts/build_inventory_parallel.py --workers 6 \
        --root C:\\E34_data\\av2_motion --split train,val \
        --out data/inventory_full --no-hash
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DatasetConfig, ExperimentConfig, guard_writing_disabled, load_config  # noqa: E402
from src.inventory import (  # noqa: E402
    MapStore,
    discover_scenarios,
    inventory_row,
    write_inventory,
)


def _shard_of(path: Path, n_shards: int) -> int:
    """Stable shard from the scenario directory/file stem, not the whole path."""
    key = path.parent.name or path.stem
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big") % n_shards


def _worker(payload):
    (paths, official_split, root, release, hash_files, search_roots, fallback) = payload
    cfg = DatasetConfig(root=root, map_search_roots=tuple(search_roots),
                        shared_fallback_map_path=fallback,
                        allow_shared_fallback_map=fallback is not None)
    store = MapStore(search_roots=list(search_roots), fallback_map_path=fallback,
                     cache_size=256)
    out = []
    for p in paths:
        out.append(inventory_row(p, official_split, cfg, store,
                                 release=release, hash_files=hash_files))
    return out


def main() -> int:
    mp.freeze_support()
    ap = argparse.ArgumentParser(description="E3 inventory, sharded parallel")
    ap.add_argument("--config", default=None)
    ap.add_argument("--root", default=r"C:\E34_data\av2_motion")
    ap.add_argument("--split", default="train,val")
    ap.add_argument("--out", default=str(ROOT / "data" / "inventory_full"))
    ap.add_argument("--shards", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--release", default="av2_motion_forecasting")
    ap.add_argument("--no-hash", action="store_true")
    ap.add_argument("--progress-every", type=int, default=20000)
    args = ap.parse_args()

    cfg: ExperimentConfig = load_config(args.config)
    guard_writing_disabled(cfg)
    dataset_cfg: DatasetConfig = cfg.dataset
    if args.root:
        import dataclasses
        dataset_cfg = dataclasses.replace(dataset_cfg, root=args.root)

    search_roots = list(dataset_cfg.map_search_roots) or [
        str(Path(args.root) / "maps"), str(Path(args.root) / "map")]
    fallback = dataset_cfg.shared_fallback_map_path \
        if dataset_cfg.allow_shared_fallback_map else None

    started = time.time()
    jobs = []
    for name in [s.strip() for s in args.split.split(",") if s.strip()]:
        if name == "test":
            raise SystemExit("E3 never inventories the official test split (section 3.1)")
        files = discover_scenarios(Path(args.root) / name, limit=args.limit)
        print(f"{name}: {len(files):,} scenario files discovered", flush=True)
        for shard in range(args.shards):
            mine = [p for p in files if _shard_of(p, args.shards) == shard]
            if mine:
                jobs.append((mine, name, args.root, args.release,
                             not args.no_hash, search_roots, fallback))

    print(f"shards with work: {len(jobs)}; workers: {args.workers}", flush=True)

    rows = []
    done_files = 0
    with mp.Pool(processes=args.workers) as pool:
        for part in pool.imap_unordered(_worker, jobs):
            rows.extend(part)
            done_files += len(part)
            if args.progress_every and done_files % args.progress_every < len(part):
                el = time.time() - started
                print(f"  ... {done_files:,} rows ({el:.0f}s, "
                      f"{done_files/max(el,1):.1f} files/s)", flush=True)

    out_dir = Path(args.out) / "inventory"
    paths = write_inventory(
        rows, out_dir,
        extra_metadata={
            "dataset_root": args.root,
            "splits": args.split,
            "limit_per_split": args.limit,
            "hash_mode": "none" if args.no_hash else "full",
            "config_hash": cfg.hash(),
            "elapsed_seconds": round(time.time() - started, 1),
            "writing_authorized": False,
            "phase": "development",
            "driver": "scripts/build_inventory_parallel.py",
            "shards": args.shards,
            "workers": args.workers,
        },
    )
    summary = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    el = time.time() - started
    print()
    print(f"inventory rows      : {summary['n_files']:,}")
    print(f"eligible            : {summary['n_eligible']:,}")
    print(f"eligible by city    : {summary['eligible_by_city']}")
    print(f"exclusion reasons   : {summary['exclusion_counts']}")
    print(f"elapsed             : {el:.0f}s ({el/60:.1f} min)")
    print(f"written             : {paths['parquet']}")
    print(f"                      {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
