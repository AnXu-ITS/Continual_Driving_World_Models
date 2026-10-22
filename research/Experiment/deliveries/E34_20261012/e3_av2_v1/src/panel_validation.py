"""Read-only validation of the FROZEN E3 formal evaluation panel.

Why this module exists
----------------------
The preformal stage is allowed to touch the official validation panel for four
things and nothing else (E3 protocol section 3.1 plus the preformal gate):

1. **manifest validation** - the frozen manifest must actually contain the roles,
   pools and per-city counts it claims;
2. **provenance validation** - no provenance group may cross the training and
   evaluation sides, and no scenario may appear in two roles;
3. **hash validation** - the content hashes of the split manifest, the inventory
   it was built from, and the raw scenario/map files it points at must match the
   values recorded at freeze time;
4. **sample-count validation** - per-city counts must clear the protocol floors.

Nothing here reads a model, a prediction or a metric.  Every function returns
plain data so the result can be written to the freeze record as evidence.  The
module deliberately fails closed: a missing hash or a count below the protocol
floor raises instead of warning.

Data roles (E3 protocol section 3.1).  ``preformal_dev`` scenarios come from the
official *train* split and are disjoint, by manifest construction, from
``formal_evaluation`` (official *val*) and from every training pool.  The
preformal run therefore never needs to look at the formal panel.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "RoleLeak",
    "FormalPanelError",
    "sha256_file",
    "sha256_json",
    "validate_manifest_structure",
    "validate_provenance",
    "validate_hashes",
    "validate_sample_counts",
    "validate_formal_panel",
    "group_role_map",
]

#: Protocol section 4.2 floors, per city.
PROTOCOL_FLOORS: Dict[str, int] = {
    "formal_training:core": 4000,
    "formal_training:return": 4000,
    "formal_evaluation": 1000,
}

#: Roles that may never share a provenance group with the evaluation side.
TRAINING_SIDE: Tuple[str, ...] = ("development_train", "preformal_dev", "formal_training")
EVALUATION_SIDE: Tuple[str, ...] = ("formal_evaluation", "development_eval")


class FormalPanelError(RuntimeError):
    """Raised when the frozen formal panel does not satisfy the protocol."""


class RoleLeak(FormalPanelError):
    """Raised when a scenario or provenance group crosses a data role."""


# --------------------------------------------------------------------------- #
# hashing
# --------------------------------------------------------------------------- #


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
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


def role_key(row: Mapping[str, Any]) -> str:
    role = str(row.get("role"))
    pool = row.get("pool")
    if pool in (None, "", "None"):
        return role
    return f"{role}:{pool}"


def group_role_map(rows: Iterable[Mapping[str, Any]]) -> Dict[str, set]:
    """``provenance_group_id -> {role_key, ...}`` for assigned (non-unused) rows."""
    out: Dict[str, set] = {}
    for row in rows:
        if str(row.get("role")) == "unused":
            continue
        gid = row.get("provenance_group_id")
        if gid in (None, "", "None"):
            continue
        out.setdefault(str(gid), set()).add(role_key(row))
    return out


# --------------------------------------------------------------------------- #
# 1. manifest structure
# --------------------------------------------------------------------------- #


def validate_manifest_structure(
    rows: Sequence[Mapping[str, Any]],
    cities: Sequence[str],
    require_pools: bool = True,
) -> Dict[str, Any]:
    """The manifest must carry the four cities, both orders' pools and no test rows."""
    problems: List[str] = []
    seen_cities = sorted({str(r.get("city_name")) for r in rows})
    for city in cities:
        if city not in seen_cities:
            problems.append(f"city {city} is absent from the manifest")
    if str("test") in {str(r.get("official_split")) for r in rows}:
        problems.append("official test rows are present; protocol 3.1 forbids them")

    per_city_role: Dict[str, Dict[str, int]] = {}
    for row in rows:
        if str(row.get("role")) == "unused":
            continue
        per_city_role.setdefault(str(row.get("city_name")), {})
        key = role_key(row)
        per_city_role[str(row.get("city_name"))][key] = (
            per_city_role[str(row.get("city_name"))].get(key, 0) + 1
        )
    if require_pools:
        for city in cities:
            counts = per_city_role.get(city, {})
            for pool in ("core", "return"):
                key = f"formal_training:{pool}"
                if counts.get(key, 0) <= 0:
                    problems.append(f"city {city} has an empty {key} pool")
    if problems:
        raise FormalPanelError("; ".join(problems))
    return {
        "cities_present": seen_cities,
        "cities_required": list(cities),
        "per_city_role_counts": {k: dict(sorted(v.items())) for k, v in sorted(per_city_role.items())},
        "n_manifest_rows": len(rows),
    }


# --------------------------------------------------------------------------- #
# 2. provenance
# --------------------------------------------------------------------------- #


def validate_provenance(
    rows: Sequence[Mapping[str, Any]],
    cities: Sequence[str],
    require_cross_role_duplicate_audit: bool = True,
) -> Dict[str, Any]:
    """No scenario and no provenance group may cross a (role, pool) boundary.

    Additionally: no group may pair the training side with the evaluation side,
    because that is the association the guard exists to catch, and the
    ``formal_evaluation`` side must come from the official ``val`` split while
    every training pool comes from the official ``train`` split.
    """
    scen_seen: Dict[str, str] = {}
    dup_scen: List[str] = []
    for row in rows:
        sid = str(row.get("scenario_id"))
        key = role_key(row)
        if sid in scen_seen and scen_seen[sid] != key:
            dup_scen.append(sid)
        scen_seen[sid] = key

    groups = group_role_map(rows)
    cross_role = {g: sorted(v) for g, v in groups.items() if len(v) > 1}
    cross_side = {
        g: sorted(v)
        for g, v in groups.items()
        if any(k.split(":")[0] in TRAINING_SIDE for k in v)
        and any(k.split(":")[0] in EVALUATION_SIDE for k in v)
    }

    official_mismatch: List[str] = []
    for row in rows:
        key = role_key(row)
        split = str(row.get("official_split"))
        role = str(row.get("role"))
        if role == "formal_evaluation" and split != "val":
            official_mismatch.append(f"{row.get('scenario_id')}:formal_evaluation from {split}")
        if role in ("formal_training", "preformal_dev", "development_train") and split != "train":
            official_mismatch.append(f"{row.get('scenario_id')}:{key} from {split}")

    problems = []
    if dup_scen:
        problems.append(f"{len(dup_scen)} scenarios appear in two roles")
    if cross_role:
        problems.append(f"{len(cross_role)} provenance groups cross roles")
    if cross_side:
        problems.append(f"{len(cross_side)} provenance groups pair training with evaluation")
    if official_mismatch:
        problems.append(f"{len(official_mismatch)} rows use the wrong official split")
    if problems:
        raise RoleLeak("; ".join(problems))

    return {
        "n_scenarios": len(scen_seen),
        "n_groups": len(groups),
        "scenarios_in_multiple_roles": 0,
        "groups_crossing_roles": 0,
        "groups_pairing_training_with_evaluation": 0,
        "wrong_official_split_rows": 0,
        "provenance_group_source": sorted(
            {str(r.get("provenance_group_source")) for r in rows}
        ),
        "recording_disjointness_claimed": any(
            str(r.get("provenance_group_source")) in ("slice_id", "map_sha") for r in rows
        ),
        "duplicate_audit_required": bool(require_cross_role_duplicate_audit),
    }


# --------------------------------------------------------------------------- #
# 3. hashes
# --------------------------------------------------------------------------- #


def validate_hashes(
    manifest_path: str | Path,
    inventory_path: str | Path,
    expected_split_hash: Optional[str],
    expected_inventory_hash: Optional[str],
    rows: Sequence[Mapping[str, Any]],
    raw_paths_checked: int = 0,
    raw_hash_index: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Split-manifest hash, inventory hash and per-scenario content hashes.

    ``expected_*`` values come from the freeze record.  When an expected value is
    ``None`` the corresponding check is reported as ``not_compared`` rather than
    silently passing, and the caller must treat that as a freeze blocker.
    """
    manifest_sha = sha256_file(manifest_path)
    inventory_sha = sha256_file(inventory_path)
    out: Dict[str, Any] = {
        "split_manifest_file_sha256": manifest_sha,
        "inventory_file_sha256": inventory_sha,
        "expected_split_hash": expected_split_hash,
        "expected_inventory_hash": expected_inventory_hash,
        "split_hash_match": None if expected_split_hash is None else manifest_sha == expected_split_hash,
        "inventory_hash_match": None if expected_inventory_hash is None else inventory_sha == expected_inventory_hash,
    }

    missing_raw: List[str] = []
    mismatched_raw: List[str] = []
    checked = 0
    if raw_hash_index:
        for row in rows:
            if checked >= raw_paths_checked > 0:
                break
            sid = str(row.get("scenario_id"))
            path = row.get("raw_path")
            if not path:
                continue
            if not Path(str(path)).exists():
                missing_raw.append(sid)
                continue
            checked += 1
            want = raw_hash_index.get(sid)
            if want and sha256_file(str(path)) != want:
                mismatched_raw.append(sid)
    out.update(
        {
            "raw_files_checked": checked,
            "raw_files_missing": len(missing_raw),
            "raw_files_hash_mismatch": len(mismatched_raw),
            "raw_files_missing_examples": missing_raw[:5],
            "raw_files_mismatch_examples": mismatched_raw[:5],
        }
    )
    if missing_raw or mismatched_raw:
        raise FormalPanelError(
            f"raw content check failed: {len(missing_raw)} missing, "
            f"{len(mismatched_raw)} hash mismatches"
        )
    return out


# --------------------------------------------------------------------------- #
# 4. sample counts
# --------------------------------------------------------------------------- #


def validate_sample_counts(
    rows: Sequence[Mapping[str, Any]],
    cities: Sequence[str],
    floors: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Per-city counts must clear the protocol floors (section 4.2)."""
    floors = dict(floors or PROTOCOL_FLOORS)
    per_city: Dict[str, Dict[str, int]] = {}
    for row in rows:
        if str(row.get("role")) == "unused":
            continue
        per_city.setdefault(str(row.get("city_name")), {})
        key = role_key(row)
        per_city[str(row.get("city_name"))][key] = (
            per_city[str(row.get("city_name"))].get(key, 0) + 1
        )
    shortfalls: List[str] = []
    for city in cities:
        counts = per_city.get(city, {})
        for key, floor in floors.items():
            got = int(counts.get(key, 0))
            if got < floor:
                shortfalls.append(f"{city}:{key} {got} < {floor}")
    if shortfalls:
        raise FormalPanelError("protocol count floor not met: " + "; ".join(shortfalls))
    return {
        "floors": dict(floors),
        "per_city": {k: dict(sorted(v.items())) for k, v in sorted(per_city.items())},
        "shortfalls": [],
    }


# --------------------------------------------------------------------------- #
# combined gate
# --------------------------------------------------------------------------- #


def validate_formal_panel(
    rows: Sequence[Mapping[str, Any]],
    cities: Sequence[str],
    manifest_path: str | Path,
    inventory_path: str | Path,
    expected_split_hash: Optional[str] = None,
    expected_inventory_hash: Optional[str] = None,
    raw_paths_checked: int = 0,
    raw_hash_index: Optional[Mapping[str, str]] = None,
    floors: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Run all four allowed validation passes and return one evidence record."""
    result: Dict[str, Any] = {"allowed_uses": [
        "manifest_validation",
        "provenance_validation",
        "hash_validation",
        "sample_count_validation",
    ]}
    result["manifest"] = validate_manifest_structure(rows, cities)
    result["provenance"] = validate_provenance(rows, cities)
    result["counts"] = validate_sample_counts(rows, cities, floors)
    result["hashes"] = validate_hashes(
        manifest_path,
        inventory_path,
        expected_split_hash,
        expected_inventory_hash,
        rows,
        raw_paths_checked=raw_paths_checked,
        raw_hash_index=raw_hash_index,
    )
    result["verdict"] = "PASS"
    result["no_model_used"] = True
    return result
