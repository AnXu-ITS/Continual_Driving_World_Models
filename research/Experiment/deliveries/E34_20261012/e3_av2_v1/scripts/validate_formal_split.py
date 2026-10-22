"""Validate the formal split against the protocol's per-city requirements.

Checks the built split manifest against protocol section 4.2 rather than against the
summary lines printed during the build, so an accounting mistake cannot hide behind a
friendly log message.

Required per city (protocol defaults):
  development_train >= 1,000 ; development_eval >= 250 ; preformal_dev >= 64
  formal_training core >= 4,000 ; formal_training return >= 4,000
  formal_evaluation >= 1,000 (floor 300)
plus: no scenario in two roles, no provenance group crossing roles, and the evaluation
panel drawn only from the official val split.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "data" / "splits_formal" / "splits" / "split_manifest.parquet"
DOM = ROOT / "data" / "splits_formal" / "splits" / "domains.json"
OUT = ROOT / "protocol" / "formal_split_validation.json"

REQ = {
    "development_train": 1000,
    "development_eval": 250,
    "preformal_dev": 64,
    "formal_training:core": 4000,
    "formal_training:return": 4000,
    "formal_evaluation": 1000,
}


def main() -> int:
    if not MAN.exists():
        print("no manifest at", MAN)
        return 1
    df = pd.read_parquet(MAN)
    print(f"manifest rows: {len(df):,}")
    print(f"columns: {list(df.columns)}")
    dom = json.loads(DOM.read_text(encoding="utf-8")) if DOM.exists() else {}
    cities = dom.get("cities") or dom.get("city_order") or []
    print(f"cities: {cities}")
    print()

    # role key
    def role_key(r):
        pool = r.get("pool")
        if pool is None or (isinstance(pool, float) and pd.isna(pool)):
            return str(r["role"])
        return f"{r['role']}:{pool}"

    df = df.copy()
    df["role_key"] = [role_key(r) for r in df.to_dict(orient="records")]

    print("=== per-city counts vs requirement ===")
    ok_all = True
    results = {}
    for city in cities:
        sub = df[df["city_name"] == city]
        counts = Counter(sub["role_key"])
        results[city] = {}
        print(f"--- {city}")
        for role, need in REQ.items():
            got = int(counts.get(role, 0))
            ok = got >= need
            ok_all &= ok
            results[city][role] = {"got": got, "need": need, "ok": bool(ok)}
            print(f"    {role:26s} {got:6d} / {need:6d}  {'OK' if ok else 'SHORT'}")

    print()
    print("=== structural invariants ===")
    checks = {}

    # 1. a scenario appears in exactly one role/pool
    per_scen = df.groupby("scenario_id")["role_key"].nunique()
    dupes = int((per_scen > 1).sum())
    checks["scenarios_in_multiple_roles"] = dupes
    print(f"  scenarios appearing in >1 role : {dupes}  {'OK' if dupes == 0 else 'FAIL'}")

    # 2. no provenance group may span the training side and the evaluation side, and no
    #    group may span two DIFFERENT assigned roles. `unused` is NOT a role: an
    #    unassigned scenario legitimately keeps its provenance group and may share it with
    #    an assigned one. Counting `unused` as a role would report 472 false positives.
    df["_bucket"] = [
        "unused" if r == "unused"
        else ("evaluation" if r.startswith("formal_evaluation") else "training")
        for r in df["role_key"]
    ]
    assigned = df[df["_bucket"] != "unused"]
    b = assigned.groupby("provenance_group_id")["_bucket"].nunique()
    cross_train_eval = int((b > 1).sum())
    r2 = assigned.groupby("provenance_group_id")["role_key"].nunique()
    cross_two_roles = int((r2 > 1).sum())
    checks["groups_spanning_training_and_evaluation"] = cross_train_eval
    checks["groups_spanning_two_assigned_roles"] = cross_two_roles
    checks["groups_pairing_assigned_with_unused"] = int(
        (df.groupby("provenance_group_id")["_bucket"].nunique() > 1).sum() - cross_train_eval)
    print(f"  groups spanning training & evaluation: {cross_train_eval}  "
          f"{'OK' if cross_train_eval == 0 else 'FAIL'}")
    print(f"  groups spanning two assigned roles   : {cross_two_roles}  "
          f"{'OK' if cross_two_roles == 0 else 'FAIL'}")
    print(f"  groups pairing assigned with unused  : "
          f"{checks['groups_pairing_assigned_with_unused']}  (expected, not a violation)")

    # 3. the evaluation panel comes only from the official val split
    ev = df[df["role_key"] == "formal_evaluation"]
    ev_splits = Counter(ev["official_split"])
    checks["formal_evaluation_official_split"] = dict(ev_splits)
    val_only = set(ev_splits) <= {"val"}
    print(f"  formal_evaluation from official splits: {dict(ev_splits)}  "
          f"{'OK' if val_only else 'FAIL'}")

    # 4. training pools come only from the official train split
    tr = df[df["role_key"].isin(["formal_training:core", "formal_training:return",
                                 "development_train", "preformal_dev"])]
    tr_splits = Counter(tr["official_split"])
    checks["training_pools_official_split"] = dict(tr_splits)
    train_only = set(tr_splits) <= {"train"}
    print(f"  training pools from official splits   : {dict(tr_splits)}  "
          f"{'OK' if train_only else 'FAIL'}")

    # 5. the official test split is untouched
    checks["official_test_rows"] = int((df["official_split"] == "test").sum())
    print(f"  official test rows in manifest        : {checks['official_test_rows']}  "
          f"{'OK' if checks['official_test_rows'] == 0 else 'FAIL'}")

    print()
    print("=== distinct provenance groups per city (bootstrap unit) ===")
    for city in cities:
        sub = df[(df["city_name"] == city) & (df["role_key"] == "formal_evaluation")]
        n_groups = sub["provenance_group_id"].nunique()
        print(f"  {city}: evaluation panel groups = {n_groups} "
              f"(scenarios {len(sub)})")

    verdict = (ok_all and dupes == 0 and cross_train_eval == 0 and cross_two_roles == 0
               and val_only and train_only and checks["official_test_rows"] == 0)
    print()
    print("VERDICT:", "FORMAL SPLIT SATISFIES THE PROTOCOL REQUIREMENTS"
          if verdict else "REQUIREMENTS NOT MET")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "script": "scripts/validate_formal_split.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "manifest_rows": len(df),
        "cities": cities,
        "requirements": REQ,
        "per_city": results,
        "structural_checks": checks,
        "verdict": "PASS" if verdict else "FAIL",
        "note": ("Validation of the built manifest. This is not a protocol freeze and not a "
                 "formal result."),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE", OUT)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
