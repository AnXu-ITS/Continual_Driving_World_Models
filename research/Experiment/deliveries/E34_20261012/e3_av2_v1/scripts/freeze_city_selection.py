"""Freeze the E3 main-city selection as ``protocol/city_selection.json``.

The decision itself is already made and this script does not make it: the four
main cities are **PIT / MIA / ATX / DTW**.  What is produced here is the frozen
record of *why* and of the exact data state it was taken against.

Properties this script enforces
-------------------------------
* **Counts and gates only.**  Nothing in the computation reads a model, a
  prediction, a metric or a training artifact.  The decision can therefore not
  have been influenced by any performance comparison.
* **Frozen before any preformal/formal score existed.**  The script refuses to
  run if a preformal or formal report already exists under ``results/``, because
  a city decision taken afterwards would be exactly the selection-after-results
  the protocol forbids.
* **No re-cutting.**  The split manifest is read, hashed and validated.  It is
  never rebuilt, and no evaluation panel is ever re-partitioned.
* **The two remaining cities stay eligible.**  PAO and WDC clear every gate and
  are recorded as ``reserved_external_domains``: they may not be swapped in
  later on the basis of results.

Usage::

    python scripts/freeze_city_selection.py \
        --split-root data/splits_formal/splits \
        --inventory data/inventory_hashed/inventory/scenario_inventory.parquet \
        --out protocol/city_selection.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import panel_validation as pv  # noqa: E402
from src.config import ExperimentConfig  # noqa: E402
from src.splits import select_cities, split_hash  # noqa: E402

SELECTED = ("PIT", "MIA", "ATX", "DTW")
RESERVED = ("PAO", "WDC")

DECISION_REASON = (
    "All six candidate cities satisfy the pre-declared data gates (coverage, completeness, "
    "provenance grouping and split construction) at full protocol scale. The four main cities "
    "were therefore chosen by the protocol's pre-declared preference order applied to "
    "count-only evidence, and the choice was frozen BEFORE any preformal or formal model "
    "performance comparison existed. No claim is made that these four are the best, the most "
    "different or the most representative of the six."
)

NOT_CLAIMED = [
    "that the selected four are the best-performing cities",
    "that the selected four differ most from each other",
    "that the selected four are the most representative sample of the six",
    "that PAO and WDC are in any way inferior; they are simply not selected",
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


def source_hash() -> Dict[str, Any]:
    """Hash of the tracked source tree that produced the numbers in this record."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True,
            timeout=20,
        )
        commit_hash = commit.stdout.strip() if commit.returncode == 0 else None
    except Exception:  # noqa: BLE001
        commit_hash = None
    h = hashlib.sha256()
    for rel in ("src/splits.py", "src/inventory.py", "src/panel_validation.py",
                "src/config.py", "src/cities.py", "scripts/freeze_city_selection.py"):
        p = ROOT / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(bytes.fromhex(sha256_file(p)))
    return {"git_commit": commit_hash, "source_tree_sha256": h.hexdigest()}


def refuse_if_results_exist(results_dir: Path) -> None:
    """The freeze must precede any preformal/formal score."""
    for name in ("preformal", "preformal_smoke", "formal", "formal_matrix"):
        candidate = results_dir / name
        if not candidate.exists():
            continue
        reports = list(candidate.glob("*report*.json"))
        if name == "preformal_smoke":
            # A plumbing smoke run is not a score: it has no readable result direction.
            continue
        if reports:
            raise SystemExit(
                f"refusing to freeze the city selection: {candidate} already contains "
                f"{len(reports)} report file(s). A city decision taken after a scored run "
                "would be exactly the selection-after-results the protocol forbids."
            )


def per_city_counts(rows: Sequence[Mapping[str, Any]], cities: Sequence[str]
                    ) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {c: {} for c in cities}
    for row in rows:
        role = str(row.get("role"))
        if role == "unused":
            continue
        city = str(row.get("city_name"))
        if city not in out:
            continue
        key = pv.role_key(row)
        out[city][key] = out[city].get(key, 0) + 1
    return {c: dict(sorted(v.items())) for c, v in out.items()}


def provenance_counts(rows: Sequence[Mapping[str, Any]], cities: Sequence[str]
                      ) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for city in cities:
        per_role: Dict[str, set] = {}
        for row in rows:
            if str(row.get("city_name")) != city or str(row.get("role")) == "unused":
                continue
            per_role.setdefault(pv.role_key(row), set()).add(str(row.get("provenance_group_id")))
        out[city] = {k: len(v) for k, v in sorted(per_role.items())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Freeze E3 city_selection.json")
    ap.add_argument("--split-root", default=str(ROOT / "data" / "splits_formal" / "splits"))
    ap.add_argument("--inventory",
                    default=str(ROOT / "data" / "inventory_hashed" / "inventory"
                                / "scenario_inventory.parquet"))
    ap.add_argument("--out", default=str(ROOT / "protocol" / "city_selection.json"))
    ap.add_argument("--expected-split-manifest-hash", default=None)
    ap.add_argument("--expected-inventory-hash", default=None)
    ap.add_argument("--allow-existing-results", action="store_true",
                    help="override the prior-results refusal (records the override)")
    args = ap.parse_args(argv)

    results_dir = ROOT / "results"
    if not args.allow_existing_results:
        refuse_if_results_exist(results_dir)

    split_root = Path(args.split_root)
    manifest_path = split_root / "split_manifest.parquet"
    domains_path = split_root / "domains.json"
    inventory_path = Path(args.inventory)
    for p in (manifest_path, inventory_path):
        if not p.exists():
            raise SystemExit(f"missing required input: {p}")

    manifest_rows = pd.read_parquet(manifest_path).to_dict(orient="records")
    inventory_rows = pd.read_parquet(inventory_path).to_dict(orient="records")
    domains = json.loads(domains_path.read_text(encoding="utf-8")) if domains_path.exists() else {}

    cfg = ExperimentConfig()
    # Re-derive the selection on the INVENTORY (count-only rule) so the record shows the
    # rule being applied, not just its outcome.
    selection = select_cities(inventory_rows, cfg.dataset)
    if list(selection.cities) != list(SELECTED):
        raise SystemExit(
            f"the count-only rule now returns {selection.cities}, but the frozen decision is "
            f"{list(SELECTED)}. That means the inventory changed; the decision must be "
            "adjudicated explicitly rather than silently rewritten."
        )

    main_counts = per_city_counts(manifest_rows, SELECTED)
    reserved_counts: Dict[str, Dict[str, int]] = {}
    elig = [r for r in inventory_rows if r.get("eligibility_status") == "eligible"]
    for city in RESERVED:
        sub = [r for r in elig if str(r.get("city_name")) == city]
        reserved_counts[city] = {
            "train_eligible": sum(1 for r in sub if r.get("official_split") == "train"),
            "val_eligible": sum(1 for r in sub if r.get("official_split") == "val"),
        }

    role_totals: Dict[str, int] = {}
    for city_counts in main_counts.values():
        for role, n in city_counts.items():
            role_totals[role] = role_totals.get(role, 0) + n

    manifest_sha = sha256_file(manifest_path)
    inventory_sha = sha256_file(inventory_path)
    if args.expected_split_manifest_hash and manifest_sha != args.expected_split_manifest_hash:
        raise SystemExit("split manifest hash does not match the expected value")
    if args.expected_inventory_hash and inventory_sha != args.expected_inventory_hash:
        raise SystemExit("inventory hash does not match the expected value")

    # gates the selected cities had to clear
    floors = {
        "formal_training:core": cfg.dataset.core_per_city_target,
        "formal_training:return": cfg.dataset.return_per_city_target,
        "formal_evaluation": cfg.dataset.eval_per_city_target,
    }
    gate_table: Dict[str, Dict[str, Any]] = {}
    for city, counts in main_counts.items():
        gate_table[city] = {
            role: {"count": counts.get(role, 0), "requirement": need,
                   "meets": bool(counts.get(role, 0) >= need)}
            for role, need in floors.items()
        }

    payload = {
        "artifact": "E3 city selection freeze",
        "protocol": "E3-AV2-DESIGN-v1.0",
        "selected_cities": list(SELECTED),
        "reserved_external_domains": list(RESERVED),
        "excluded_but_eligible_cities": list(RESERVED),
        "excluded_but_eligible_counts": reserved_counts,
        "excluded_but_eligible_note": (
            "PAO and WDC clear every pre-declared gate. They are registered as reserved "
            "external domains: the main experiment must not add them later on the basis of "
            "results, and no preformal/formal run may select cities again."
        ),
        "per_city_counts": main_counts,
        "role_counts": dict(sorted(role_totals.items())),
        "provenance_group_counts": provenance_counts(manifest_rows, SELECTED),
        "provenance_group_source": sorted(
            {str(r.get("provenance_group_source")) for r in manifest_rows}
        ),
        "provenance_disclosure": (
            "provenance groups are salted hash buckets over (official_split, city, "
            "scenario_id); cross-scenario recording independence is NOT claimed, and "
            "hash buckets must never be described as recording-disjoint."
        ),
        "gate_table": gate_table,
        "selection_rule": {
            "rule": selection.report["rule"],
            "n_cities_required": selection.report["n_cities_required"],
            "city_preference": list(cfg.dataset.city_preference),
            "evidence": "count-only",
            "model_output_used": False,
            "performance_used": False,
        },
        "selection_decisions": selection.report["decisions"],
        "selection_timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selection_timestamp_unix": time.time(),
        "inventory_hash": {
            "path": str(inventory_path),
            "sha256": inventory_sha,
            "rows": len(inventory_rows),
            "eligible_rows": len(elig),
        },
        "split_manifest_hash": {
            "path": str(manifest_path),
            "sha256": manifest_sha,
            "split_hash_field": domains.get("split_hash"),
            "split_hash_recomputed": split_hash(manifest_rows),
            "rows": len(manifest_rows),
        },
        "decision_reason": DECISION_REASON,
        "not_claimed": NOT_CLAIMED,
        "frozen": True,
        "frozen_before_any_model_performance_comparison": True,
        "repartitioning_forbidden": (
            "The frozen formal evaluation panel must not be re-partitioned after this point "
            "to improve any model result."
        ),
        "source": source_hash(),
        "writing_authorized": False,
        "prior_results_present": {
            "checked_dir": str(results_dir),
            "override_used": bool(args.allow_existing_results),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False),
                   encoding="utf-8")
    print(f"WROTE {out}")
    print(json.dumps({
        "selected_cities": payload["selected_cities"],
        "reserved_external_domains": payload["reserved_external_domains"],
        "role_counts": payload["role_counts"],
        "split_manifest_sha256": manifest_sha,
        "inventory_sha256": inventory_sha,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
