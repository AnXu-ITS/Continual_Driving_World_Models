"""Content-level duplicate audit on the hashed inventory.

The earlier split ran with `--no-hash`, so the duplicate audit was metadata-only (a
fingerprint of timestamp/city/focal-id) and advisory: it reported 41,114 metadata-only
collision groups without being able to confirm any of them.

Now that raw_sha256 and map_sha256 exist for all 224,896 scenarios, this runs the real
check:

  * byte-identical raw files (same raw_sha256) -> genuine duplicates
  * whether any duplicate set spans the official train and val splits
  * whether any duplicate set would span a training role and the evaluation role
  * how many maps are shared, since the map is not a scenario identifier
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "data" / "inventory_hashed" / "inventory" / "scenario_inventory.parquet"
MAN = ROOT / "data" / "splits_formal" / "splits" / "split_manifest.parquet"
OUT = ROOT / "protocol" / "duplicate_audit_content.json"


def main() -> int:
    if not INV.exists():
        print("hashed inventory missing:", INV)
        return 1
    df = pd.read_parquet(INV)
    print(f"inventory rows: {len(df):,}")
    for col in ("raw_sha256", "map_sha256"):
        n = int(df[col].notna().sum()) if col in df.columns else -1
        print(f"  {col}: {n:,} non-null")

    hashed = df[df["raw_sha256"].notna()].copy()
    print(f"rows with a raw hash: {len(hashed):,}")
    if hashed.empty:
        print("no content hashes present")
        return 1

    # duplicate raw content
    g = hashed.groupby("raw_sha256")["scenario_id"].apply(list)
    dup = g[g.map(len) > 1]
    n_dup_groups = len(dup)
    n_dup_rows = int(sum(len(v) for v in dup))
    print()
    print(f"=== byte-identical raw groups: {n_dup_groups:,} "
          f"covering {n_dup_rows:,} scenarios ===")

    # do any span train/val?
    by_hash = hashed.groupby("raw_sha256")
    span_split = []
    for h in dup.index:
        splits = set(by_hash.get_group(h)["official_split"])
        if len(splits) > 1:
            span_split.append(h)
    print(f"duplicate groups spanning official train and val: {len(span_split):,}")

    # cross-reference with the formal split roles
    cross_role = 0
    cross_role_examples = []
    if MAN.exists():
        man = pd.read_parquet(MAN)
        key = man[["scenario_id", "role", "pool"]].copy()
        key["role_key"] = [
            f"{r.role}:{r.pool}" if isinstance(r.pool, str) and r.pool else str(r.role)
            for r in key.itertuples()
        ]
        merged = hashed[["scenario_id", "raw_sha256"]].merge(key, on="scenario_id", how="left")
        mg = merged.groupby("raw_sha256")["role_key"].apply(lambda s: set(s.dropna()))
        for h in dup.index:
            roles = mg.get(h, set())
            assigned = {r for r in roles if r != "unused"}
            if len(assigned) > 1:
                cross_role += 1
                if len(cross_role_examples) < 5:
                    cross_role_examples.append({"raw_sha256": h, "roles": sorted(assigned)})
        print(f"duplicate groups spanning >1 assigned role: {cross_role:,}")
        if cross_role_examples:
            print("  examples:")
            for e in cross_role_examples:
                print(f"    {e['raw_sha256'][:16]} -> {e['roles']}")

    # maps
    maps = hashed[hashed["map_sha256"].notna()]
    mg2 = maps.groupby("map_sha256")["scenario_id"].apply(len)
    shared_maps = mg2[mg2 > 1]
    print()
    print(f"=== maps: {len(mg2):,} distinct hashes; "
          f"{len(shared_maps):,} shared by more than one scenario ===")
    if len(shared_maps):
        print(f"  max scenarios sharing one map: {int(shared_maps.max())}")
        print(f"  scenarios on a shared map    : {int(shared_maps.sum()):,}")

    report = {
        "script": "scripts/audit_duplicates_content.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "inventory_rows": len(df),
        "rows_with_raw_hash": len(hashed),
        "byte_identical_raw_groups": n_dup_groups,
        "scenarios_in_duplicate_groups": n_dup_rows,
        "duplicate_groups_spanning_train_and_val": len(span_split),
        "duplicate_groups_spanning_multiple_assigned_roles": cross_role,
        "cross_role_examples": cross_role_examples,
        "distinct_maps": int(len(mg2)),
        "maps_shared_by_multiple_scenarios": int(len(shared_maps)),
        "max_scenarios_per_shared_map": int(shared_maps.max()) if len(shared_maps) else 1,
        "conclusion": (
            "See the printed verdict. Byte-identical duplicates are reported, never silently "
            "removed; the rule remains to keep the evaluation-side member and record the "
            "before/after counts."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    if n_dup_groups == 0:
        print("VERDICT: NO byte-identical duplicates exist in the real corpus")
    elif cross_role == 0 and not span_split:
        print("VERDICT: duplicates exist but NONE cross official splits or roles")
    else:
        print("VERDICT: duplicates DO cross roles or splits and must be adjudicated")
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
