"""Research-role assignment, provenance grouping and leak guards.

Protocol sections 3 and 4.  Two fields are kept strictly separate:

``official_split``
    what the Argoverse release says (``train`` / ``val`` / ``test``).

``role`` / ``pool``
    what this experiment uses the scenario for.

Guarantees enforced here (and tested):

* one scenario belongs to exactly one ``(role, pool)``;
* one provenance group never crosses ``(role, pool)`` boundaries, so no
  associated recording can appear on both a training and an evaluation side;
* city selection uses metadata and counts only, never any model output;
* cross-role duplicate content keeps the evaluation side and removes the
  training/development member, recording both counts.

Provenance grouping is *not* asserted to be recording-disjoint ground truth.
Where the release carries no usable slice/log identifier the fallback is a
fixed salted hash of ``scenario_id``, and the manifest records
``provenance_group_source`` so the paper-side claim can stay honest
(protocol section 3.2 forbids calling hash buckets "recording-disjoint").
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .cities import normalize_city, parquet_name, try_normalize_city
from .config import POOLS, ROLES, DatasetConfig


class CitySelectionError(RuntimeError):
    """Raised when city selection cannot be performed meaningfully.

    In particular this fires when a configured city code matches no eligible row at all,
    which is the observable signature of a code-vs-parquet-name identity mismatch. That
    condition must not be reported as "no city qualifies", because the latter would be
    read as a data-availability finding.
    """

__all__ = [
    "SplitResult",
    "assign_provenance_groups",
    "select_cities",
    "build_splits",
    "audit_cross_role_duplicates",
    "assert_no_role_leakage",
    "split_hash",
    "write_split_manifest",
    "stage_sequence",
    "SPLIT_COLUMNS",
]

SPLIT_COLUMNS: Tuple[str, ...] = (
    "scenario_id",
    "city_name",
    "official_split",
    "role",
    "pool",
    "provenance_group_id",
    "provenance_group_source",
    "arrival_index",
    "eligibility_status",
    "exclusion_reason",
    "focal_track_id",
    "raw_path",
    "raw_sha256",
    "map_sha256",
    "content_fingerprint",
)

#: Roles ordered by precedence when a cross-role duplicate must be resolved.
_ROLE_PRECEDENCE: Tuple[str, ...] = (
    "formal_evaluation",
    "development_eval",
    "preformal_dev",
    "development_train",
    "formal_training",
    "unused",
)


def _hash_int(*parts: str) -> int:
    payload = "|".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _order_key(salt: str, scenario_id: str) -> str:
    return hashlib.sha256(f"{salt}|{scenario_id}".encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Provenance grouping
# --------------------------------------------------------------------------- #


def _usable(rows: Sequence[Mapping[str, Any]], column: str, min_coverage: float) -> bool:
    values = [r.get(column) for r in rows]
    if not values:
        return False
    non_null = [v for v in values if v not in (None, "", "None")]
    if len(non_null) < max(1, int(min_coverage * len(values))):
        return False
    # A constant placeholder is not an identifier (protocol section 3.2).
    return len({str(v) for v in non_null}) >= 2


def _map_sha_useful(rows: Sequence[Mapping[str, Any]]) -> Tuple[bool, Dict[str, Any]]:
    """Decide whether map content identity is informative provenance clustering.

    Same map content is only a *proxy* for "same source recording".  It is
    accepted when it actually clusters: more than one group exists, no single
    group swallows the majority of the scenarios, and a reasonable share of
    scenarios sit in a group with at least one sibling.  When every map file is
    unique the proxy degenerates to singleton groups and the fixed salted hash
    grouping is used instead, with the reason recorded.
    """
    usable = [r for r in rows if r.get("map_sha256")]
    counts: Dict[str, int] = {}
    for r in usable:
        counts[str(r["map_sha256"])] = counts.get(str(r["map_sha256"]), 0) + 1
    n_rows = len(usable)
    stats: Dict[str, Any] = {
        "rows_with_map_sha": n_rows,
        "n_map_sha_groups": len(counts),
    }
    if n_rows == 0 or len(counts) < 2:
        stats["map_sha_rejected_because"] = "fewer than two distinct map contents"
        return False, stats
    largest = max(counts.values())
    in_shared = sum(v for v in counts.values() if v >= 2)
    stats["largest_group_share"] = largest / n_rows
    stats["share_in_groups_of_two_or_more"] = in_shared / n_rows
    if largest / n_rows > 0.5:
        stats["map_sha_rejected_because"] = (
            "one map content covers more than half of the rows, so the grouping "
            "would collapse the role assignment"
        )
        return False, stats
    if in_shared / n_rows < 0.25:
        stats["map_sha_rejected_because"] = (
            "fewer than a quarter of the scenarios share map content with any "
            "sibling; the proxy is effectively a per-scenario key"
        )
        return False, stats
    return True, stats


def assign_provenance_groups(
    rows: Sequence[Mapping[str, Any]],
    cfg: DatasetConfig,
    min_coverage: float = 0.5,
) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    """Attach ``provenance_group_id`` and ``provenance_group_source`` to rows.

    Returns ``(rows, source, report)`` where ``source`` is one of
    ``slice_id`` | ``map_sha`` | ``hash_bucket``.
    """
    out = [dict(r) for r in rows]
    report: Dict[str, Any] = {}
    mode = cfg.group_mode
    source: Optional[str] = None

    if mode in ("auto", "slice_id") and _usable(out, "slice_id", min_coverage):
        source = "slice_id"
    elif mode in ("auto", "map_sha"):
        usable, sha_stats = _map_sha_useful(out)
        report["map_sha"] = sha_stats
        if usable:
            source = "map_sha"
        elif mode == "map_sha":
            source = "map_sha"
    if source is None:
        source = "hash_bucket"

    n_buckets = max(2, int(cfg.hash_group_count))
    for r in out:
        if source == "slice_id":
            gid = f"slice:{r.get('slice_id')}"
        elif source == "map_sha":
            gid = f"map:{r.get('map_sha256') or r.get('scenario_id')}"
        else:
            # The bucket key MUST include the official split. Hashing only
            # (city, scenario_id) makes a bucket span official train and official val,
            # which then crosses formal_training and formal_evaluation and trips the
            # role-leak guard -- correctly, because the official split is a hard
            # boundary: the val panel must never share an associated group with any
            # training pool. Confirmed on the full 224,896-scenario inventory, where
            # bucket:ATX:0185 crossed formal_training:core and formal_evaluation.
            bucket = _hash_int(cfg.split_salt, str(r.get("scenario_id"))) % n_buckets
            gid = (f"bucket:{r.get('official_split')}:{r.get('city_name')}:{bucket:04d}")
        r["provenance_group_id"] = gid
        r["provenance_group_source"] = source
    report["provenance_group_source"] = source
    report["n_groups"] = len({r["provenance_group_id"] for r in out})
    report["n_rows"] = len(out)
    return out, source, report


# --------------------------------------------------------------------------- #
# City selection (protocol section 4.1)
# --------------------------------------------------------------------------- #


@dataclass
class CitySelection:
    cities: List[str]
    report: Dict[str, Any]
    sufficient: bool

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.sufficient


def select_cities(
    rows: Sequence[Mapping[str, Any]],
    cfg: DatasetConfig,
    dev_train_target: Optional[int] = None,
    dev_eval_target: Optional[int] = None,
    preformal_target: Optional[int] = None,
    eval_target: Optional[int] = None,
    min_eval_per_city: Optional[int] = None,
    core_target: Optional[int] = None,
    return_target: Optional[int] = None,
    eval_from_train: bool = False,
) -> CitySelection:
    """Pick the first ``n_cities`` cities in preference order that qualify.

    Qualification uses metadata and counts only: enough train scenarios for two
    independent training pools plus the dev/preformal reservations, and enough
    evaluation scenarios for the frozen panel.  Model output is never an input.
    A shrunken development scale must pass ``min_eval_per_city`` explicitly so
    that relaxing the protocol floor is visible in the report.

    ``eval_from_train`` is a DEVELOPMENT-ONLY escape hatch for running before the official
    validation split has been downloaded. When set, the evaluation requirement is measured
    against the train-eligible count instead of the val count, and the report records that
    the evaluation panel is NOT the protocol's held-out panel. It must never be used for a
    formal run: protocol 3.1 requires the frozen panel to come from the official val split.
    """
    dev_train = dev_train_target if dev_train_target is not None else cfg.dev_train_per_city_target
    dev_eval = dev_eval_target if dev_eval_target is not None else cfg.dev_eval_per_city_target
    preformal = preformal_target if preformal_target is not None else cfg.preformal_per_city_target
    core = int(core_target) if core_target is not None else cfg.core_per_city_target
    ret = int(return_target) if return_target is not None else cfg.return_per_city_target
    eval_need = eval_target if eval_target is not None else cfg.eval_per_city_target
    eval_floor = (
        int(min_eval_per_city) if min_eval_per_city is not None else cfg.min_eval_per_city
    )

    eligible = [r for r in rows if r.get("eligibility_status") == "eligible"]
    counts: Dict[str, Dict[str, int]] = {}
    unmapped_city_values: Dict[str, int] = {}
    for r in eligible:
        raw_city = r.get("city_name")
        code = try_normalize_city(raw_city)
        if code is None:
            # A city value we cannot map would otherwise be counted under its raw string
            # and then never match city_preference, producing a silent zero. Record it.
            unmapped_city_values[str(raw_city)] = unmapped_city_values.get(str(raw_city), 0) + 1
            code = str(raw_city)
        entry = counts.setdefault(code, {"train": 0, "val": 0, "other": 0})
        split = str(r.get("official_split"))
        if split == "train":
            entry["train"] += 1
        elif split == "val":
            entry["val"] += 1
        else:
            entry["other"] += 1

    # Fail loudly if a configured code matches nothing at all while data exists: that is
    # the exact signature of a city-identity mismatch (code vs parquet name) and must not
    # be reported as "no city qualifies".
    if counts:
        unmatched = [c for c in cfg.city_preference if normalize_city(c) not in counts]
        if len(unmatched) == len(list(cfg.city_preference)):
            raise CitySelectionError(
                "no city_preference entry matched any eligible row; the configured codes "
                f"{list(cfg.city_preference)} do not appear as keys {sorted(counts)}. "
                "This usually means the data uses full city names while the config uses "
                "AV2 codes; normalise with src.cities before selection.")

    selected: List[str] = []
    decisions: List[Dict[str, Any]] = []
    for city in cfg.city_preference:
        code = normalize_city(city)
        entry = counts.get(code, {"train": 0, "val": 0, "other": 0})
        train_need = dev_train + dev_eval + preformal + core + ret
        # Development-only: when the official val split is not available yet, judge the
        # evaluation requirement on train-eligible count. The report states this.
        eval_available = entry["train"] if eval_from_train else entry["val"]
        eval_required = max(eval_floor, eval_need)
        if eval_from_train:
            # the panel and the training pools are drawn from the same split, so the
            # train pool must additionally cover the evaluation panel
            train_need += eval_required
        ok = (
            entry["train"] >= train_need
            and eval_available >= eval_required
        )
        decisions.append(
            {
                "city": code,
                "city_preference_entry": city,
                "parquet_name": parquet_name(code),
                "train_eligible": entry["train"],
                "val_eligible": entry["val"],
                "train_need": train_need,
                "val_need": eval_required,
                "eval_floor_used": eval_floor,
                "eval_source": "train" if eval_from_train else "official_val",
                "selected": bool(ok),
            }
        )
        if ok:
            selected.append(code)
        if len(selected) == cfg.n_cities:
            break

    sufficient = len(selected) == cfg.n_cities
    report = {
        "city_preference": list(cfg.city_preference),
        "n_cities_required": cfg.n_cities,
        "selected": selected,
        "counts": counts,
        "unmapped_city_values": unmapped_city_values,
        "decisions": decisions,
        "eval_source": "train" if eval_from_train else "official_val",
        "eval_source_warning": (
            "DEVELOPMENT ONLY: the evaluation requirement was judged against the official "
            "train split because the official val split is not available. The resulting "
            "panel is NOT the protocol's held-out panel and must not be used for a formal "
            "run (protocol 3.1)."
            if eval_from_train else None),
        "rule": (
            "metadata/count-only: train_eligible >= dev_train+dev_eval+preformal+"
            "core+return and eval_eligible >= max(min_eval_per_city, eval_target)"
        ),
        "sufficient": sufficient,
    }
    if not sufficient:
        report["blocking_condition"] = (
            "fewer than n_cities satisfied the minimum data rule; protocol "
            "section 4.1 requires stopping data-scope adjudication instead of "
            "silently reporting a smaller city set"
        )
    return CitySelection(cities=selected, report=report, sufficient=sufficient)


# --------------------------------------------------------------------------- #
# Content fingerprints and duplicate audit
# --------------------------------------------------------------------------- #


def content_fingerprint(row: Mapping[str, Any]) -> Optional[str]:
    """Fingerprint used for the duplicate audit (protocol section 3.2).

    Returns ``None`` when the manifest has no ``raw_sha256``.  The audit is only
    allowed to *remove* rows on byte-level content identity: a metadata-only key
    (city, timestamps, focal id) collides across genuinely different scenarios
    in some releases, and a false positive here would silently destroy a split.
    Rows without a hash are skipped by :func:`audit_cross_role_duplicates` and
    the skip is reported, so ``build_inventory.py --no-hash`` cannot claim a
    duplicate audit it did not perform.
    """
    raw = row.get("raw_sha256")
    if not raw:
        return None
    basis = "|".join(
        str(row.get(k))
        for k in ("start_timestamp", "end_timestamp", "city_name", "focal_track_id")
    )
    return hashlib.sha256(f"{basis}|{raw}".encode("utf-8")).hexdigest()


def metadata_fingerprint(row: Mapping[str, Any]) -> str:
    """Report-only key: never used to remove a row."""
    basis = "|".join(
        str(row.get(k))
        for k in ("start_timestamp", "end_timestamp", "city_name", "focal_track_id")
    )
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()


def audit_cross_role_duplicates(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Drop training-side members of a cross-role duplicate group.

    Protocol section 3.2: when a duplicated associated group is confirmed across
    splits, keep the evaluation side and remove the corresponding
    training/development member before freezing, recording the before/after
    counts.  The decision never depends on any method's predictions.
    """
    out = [dict(r) for r in rows]
    by_fp: Dict[str, List[int]] = {}
    hashed = 0
    for i, r in enumerate(out):
        fp = r.get("content_fingerprint")
        if not fp:
            continue
        hashed += 1
        by_fp.setdefault(str(fp), []).append(i)

    meta_groups: Dict[str, int] = {}
    for r in out:
        key = metadata_fingerprint(r)
        meta_groups[key] = meta_groups.get(key, 0) + 1
    metadata_collisions = sum(1 for v in meta_groups.values() if v > 1)

    removed = 0
    affected = 0
    for fp, idxs in sorted(by_fp.items()):
        if len(idxs) < 2:
            continue
        roles = {str(out[i].get("role")) for i in idxs}
        if len(roles) < 2:
            continue
        affected += 1
        keeper = min(
            idxs,
            key=lambda i: (
                _ROLE_PRECEDENCE.index(str(out[i].get("role")))
                if str(out[i].get("role")) in _ROLE_PRECEDENCE
                else len(_ROLE_PRECEDENCE),
                str(out[i].get("scenario_id")),
            ),
        )
        for i in idxs:
            if i == keeper:
                continue
            out[i]["role"] = "unused"
            out[i]["pool"] = None
            out[i]["exclusion_reason"] = "cross_role_duplicate"
            removed += 1
    report = {
        "mode": "raw_sha256" if hashed else "skipped_missing_raw_sha256",
        "rows_with_content_hash": hashed,
        "rows_without_content_hash": len(out) - hashed,
        "duplicate_groups_crossing_roles": affected,
        "rows_moved_to_unused": removed,
        "rows_before": len(rows),
        "rows_after": len(out),
        "metadata_only_collision_groups_report_only": metadata_collisions,
        "rule": "keep the evaluation-side member; never decided by model output",
        "note": (
            "duplicate removal requires byte-level content identity; a "
            "metadata-only collision is reported and never removes a row"
            if metadata_collisions and not removed
            else ""
        ),
    }
    return out, report


# --------------------------------------------------------------------------- #
# Split construction
# --------------------------------------------------------------------------- #


@dataclass
class SplitResult:
    rows: List[Dict[str, Any]]
    city_selection: Dict[str, Any]
    cities: List[str]
    report: Dict[str, Any]
    split_hash: str

    @property
    def eligible_rows(self) -> List[Dict[str, Any]]:
        return [r for r in self.rows if r.get("exclusion_reason") is None and r["role"] != "unused"]


def _assign_by_groups(
    candidates: Sequence[Dict[str, Any]],
    cfg: DatasetConfig,
    quotas: Sequence[Tuple[str, Optional[str], int]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fill ``(role, pool, quota)`` buckets with whole provenance groups.

    Groups are consumed in a fixed salted-hash order so the assignment is
    reproducible and independent of file ordering.  A group is never split, so
    the achieved size may differ from the quota; the achieved size is reported.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in candidates:
        groups.setdefault(str(r["provenance_group_id"]), []).append(r)
    order = sorted(
        groups,
        key=lambda gid: _order_key(cfg.split_salt, gid),
    )
    assigned: List[Dict[str, Any]] = []
    cursor = 0
    achieved: Dict[str, int] = {}
    for role, pool, quota in quotas:
        key = f"{role}:{pool}" if pool else role
        achieved[key] = 0
        while achieved[key] < quota and cursor < len(order):
            gid = order[cursor]
            cursor += 1
            members = groups[gid]
            if any(m.get("_assigned") for m in members):
                continue
            for m in members:
                m["_assigned"] = True
                m["role"] = role
                m["pool"] = pool
                assigned.append(m)
            achieved[key] += len(members)
    for gid in order[cursor:]:
        for m in groups[gid]:
            if not m.get("_assigned"):
                m["_assigned"] = True
                m["role"] = "unused"
                m["pool"] = None
                assigned.append(m)
    for m in candidates:
        if not m.get("_assigned"):
            m["_assigned"] = True
            m["role"] = "unused"
            m["pool"] = None
            assigned.append(m)
    return assigned, achieved


def build_splits(
    inventory_rows: Sequence[Mapping[str, Any]],
    cfg: DatasetConfig,
    scale: Optional[Mapping[str, int]] = None,
    eval_from_train: bool = False,
) -> SplitResult:
    """Build the full research split manifest.

    ``scale`` overrides the per-city targets (development-scale runs use small
    numbers); the *rules* stay identical.

    ``eval_from_train`` is DEVELOPMENT-ONLY: it lets a reduced run proceed before the
    official val split exists, by drawing the evaluation panel from the official train
    split. The manifest records that the panel is not the protocol's held-out panel.
    """
    scale = dict(scale or {})
    dev_train = int(scale.get("dev_train_per_city_target", cfg.dev_train_per_city_target))
    dev_eval = int(scale.get("dev_eval_per_city_target", cfg.dev_eval_per_city_target))
    preformal = int(scale.get("preformal_per_city_target", cfg.preformal_per_city_target))
    core = int(scale.get("core_per_city_target", cfg.core_per_city_target))
    ret = int(scale.get("return_per_city_target", cfg.return_per_city_target))
    eval_target = int(scale.get("eval_per_city_target", cfg.eval_per_city_target))
    min_eval_floor = scale.get("min_eval_per_city", cfg.min_eval_per_city)
    min_pool = int(scale.get("min_train_pool_per_city", cfg.min_train_pool_per_city))

    grouped, group_source, group_report = assign_provenance_groups(inventory_rows, cfg)
    for r in grouped:
        r["content_fingerprint"] = content_fingerprint(r)
        r["metadata_fingerprint"] = metadata_fingerprint(r)

    # A provenance group must be consumable as a unit.  A slice/map identifier
    # can in principle span cities, so each group is first pinned to one city
    # (majority, then lexicographic tie-break) and members living in another
    # city stay visible as ``unused`` instead of splitting the group.
    city_votes: Dict[str, Dict[str, int]] = {}
    for r in grouped:
        if r.get("eligibility_status") != "eligible":
            continue
        gid = str(r.get("provenance_group_id"))
        city = str(r.get("city_name"))
        city_votes.setdefault(gid, {})
        city_votes[gid][city] = city_votes[gid].get(city, 0) + 1
    group_city: Dict[str, str] = {
        gid: sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for gid, votes in city_votes.items()
    }
    reassigned = 0
    for r in grouped:
        gid = str(r.get("provenance_group_id"))
        if gid in group_city and str(r.get("city_name")) != group_city[gid]:
            r["_group_city_mismatch"] = True
            reassigned += 1

    selection = select_cities(
        grouped,
        cfg,
        dev_train_target=dev_train,
        dev_eval_target=dev_eval,
        preformal_target=preformal,
        eval_target=eval_target,
        min_eval_per_city=min_eval_floor,
        core_target=core,
        return_target=ret,
        eval_from_train=eval_from_train,
    )
    cities = selection.cities

    rows: List[Dict[str, Any]] = []
    per_city_report: Dict[str, Any] = {}
    for city in cities:
        city_rows = [
            r
            for r in grouped
            if r.get("city_name") == city and not r.get("_group_city_mismatch")
        ]
        train_pool: List[Dict[str, Any]] = [
            dict(r)
            for r in city_rows
            if r.get("eligibility_status") == "eligible" and r.get("official_split") == "train"
        ]
        val_pool: List[Dict[str, Any]] = [
            dict(r)
            for r in city_rows
            if r.get("eligibility_status") == "eligible" and r.get("official_split") == "val"
        ]
        eval_pool_source = "official_val"
        if eval_from_train:
            # DEVELOPMENT ONLY: carve the evaluation panel out of the train pool.
            # The unit is the PROVENANCE GROUP, not the scenario: a group must never span
            # roles (protocol 3.2), so whole groups are moved to the evaluation side and
            # removed from the training pool before training roles are assigned.
            eval_panel_size = max(int(min_eval_floor), eval_target)
            by_group: Dict[str, List[Dict[str, Any]]] = {}
            for r in train_pool:
                by_group.setdefault(str(r.get("provenance_group_id")), []).append(r)

            def _group_rank(gid: str) -> str:
                return hashlib.sha256(
                    f"{cfg.split_salt}|evalpanel|{gid}".encode()
                ).hexdigest()

            ordered_groups = sorted(by_group, key=lambda g: (_group_rank(g), g))
            chosen_groups: List[str] = []
            n_chosen = 0
            for g in ordered_groups:
                if n_chosen >= eval_panel_size:
                    break
                chosen_groups.append(g)
                n_chosen += len(by_group[g])
            if not chosen_groups:
                raise CitySelectionError(
                    f"city {city}: unable to carve a development evaluation panel from the "
                    "train pool (no provenance groups available)")

            chosen = set(chosen_groups)
            val_pool = [dict(r) for r in train_pool
                        if str(r.get("provenance_group_id")) in chosen]
            train_pool = [r for r in train_pool
                          if str(r.get("provenance_group_id")) not in chosen]
            eval_pool_source = "official_train_DEVELOPMENT_ONLY_by_group"

        train_assigned, train_achieved = _assign_by_groups(
            train_pool,
            cfg,
            (
                ("development_train", None, dev_train),
                ("development_eval", None, dev_eval),
                ("preformal_dev", None, preformal),
                ("formal_training", "core", core),
                ("formal_training", "return", ret),
            ),
        )
        val_assigned, val_achieved = _assign_by_groups(
            val_pool,
            cfg,
            (("formal_evaluation", None, eval_target),),
        )
        rows.extend(train_assigned)
        rows.extend(val_assigned)
        per_city_report[city] = {
            "train_eligible": len(train_pool),
            "val_eligible": len(val_pool),
            "eval_pool_source": eval_pool_source,
            "achieved": {**train_achieved, **val_achieved},
            "training_pool_floor": min_pool,
            "training_pool_adequate": bool(
                train_achieved.get("formal_training:core", 0) >= min_pool
                and train_achieved.get("formal_training:return", 0) >= min_pool
            ),
            "eval_panel_adequate": bool(
                val_achieved.get("formal_evaluation", 0)
                >= max(int(min_eval_floor), eval_target)
            ),
        }

    # Scenarios that never entered a city pool stay visible as ``unused``.
    assigned_ids = {r["scenario_id"] for r in rows}
    for r in grouped:
        if r["scenario_id"] not in assigned_ids:
            r = dict(r)
            r["role"] = "unused"
            r["pool"] = None
            if r.get("_group_city_mismatch"):
                r["exclusion_reason"] = "group_city_reassigned"
            rows.append(r)

    rows, duplicate_report = audit_cross_role_duplicates(rows)
    for r in rows:
        r.pop("_assigned", None)
        r.pop("_group_city_mismatch", None)
        r.pop("metadata_fingerprint", None)
        r["arrival_index"] = _hash_int(cfg.split_salt, "arrival", str(r.get("scenario_id")))
    rows.sort(key=lambda r: (str(r.get("city_name")), int(r.get("arrival_index") or 0)))

    assert_no_role_leakage(rows)

    report = {
        "scale": {
            "dev_train_per_city_target": dev_train,
            "dev_eval_per_city_target": dev_eval,
            "preformal_per_city_target": preformal,
            "core_per_city_target": core,
            "return_per_city_target": ret,
            "eval_per_city_target": eval_target,
            "min_eval_per_city": int(min_eval_floor),
            "min_train_pool_per_city": min_pool,
        },
        "provenance_grouping": group_report,
        "city_selection": selection.report,
        "per_city": per_city_report,
        "duplicate_audit": duplicate_report,
        "provenance_group_source": group_source,
        "rows_with_group_city_mismatch": reassigned,
        "recording_disjointness_verified": bool(group_source in ("slice_id", "map_sha")),
        "disclosure": (
            "provenance groups are derived from "
            f"{group_source}; cross-scenario raw-recording independence is NOT "
            "claimed unless a usable release identifier exists"
        ),
    }
    result = SplitResult(
        rows=rows,
        city_selection=selection.report,
        cities=cities,
        report=report,
        split_hash=split_hash(rows),
    )
    return result


# --------------------------------------------------------------------------- #
# Leak guards
# --------------------------------------------------------------------------- #


class SplitLeakError(RuntimeError):
    """Raised when a scenario or provenance group appears in two roles."""


def assert_no_role_leakage(rows: Sequence[Mapping[str, Any]]) -> None:
    """Fail closed if any scenario or group crosses a ``(role, pool)`` boundary."""
    scen_seen: Dict[str, str] = {}
    group_seen: Dict[str, str] = {}
    for r in rows:
        role = str(r.get("role"))
        pool = r.get("pool")
        key = f"{role}:{pool}" if pool else role
        sid = str(r.get("scenario_id"))
        if sid in scen_seen and scen_seen[sid] != key:
            raise SplitLeakError(
                f"scenario {sid} appears in both {scen_seen[sid]} and {key}"
            )
        scen_seen[sid] = key
        if role == "unused":
            continue
        gid = r.get("provenance_group_id")
        if gid is None:
            continue
        gid = str(gid)
        if gid in group_seen and group_seen[gid] != key:
            raise SplitLeakError(
                f"provenance group {gid} crosses {group_seen[gid]} and {key}; "
                "associated groups must stay inside one role"
            )
        group_seen[gid] = key


def split_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    """Stable hash of the (scenario, role, pool, group) assignment."""
    payload = sorted(
        f"{r.get('scenario_id')}|{r.get('role')}|{r.get('pool')}|{r.get('provenance_group_id')}"
        for r in rows
    )
    return hashlib.sha256("\n".join(payload).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Stage sequence and persistence
# --------------------------------------------------------------------------- #


def stage_sequence(cities: Sequence[str], order: str) -> List[Dict[str, Any]]:
    """The five stages of one learning order (protocol section 6).

    ``O1``: D1_core -> D2_core -> D3_core -> D4_core -> D1_return
    ``O2``: D4_core -> D3_core -> D2_core -> D1_core -> D4_return
    """
    from .config import ORDER_FORWARD, ORDER_REVERSE

    if len(cities) != 4:
        raise ValueError(
            f"E3 defines the two orders over exactly four cities, got {list(cities)}"
        )
    d1, d2, d3, d4 = cities
    if order == ORDER_FORWARD:
        seq = [(d1, "core"), (d2, "core"), (d3, "core"), (d4, "core"), (d1, "return")]
    elif order == ORDER_REVERSE:
        seq = [(d4, "core"), (d3, "core"), (d2, "core"), (d1, "core"), (d4, "return")]
    else:
        raise ValueError(f"unknown order {order!r}")
    return [
        {
            "stage": index,
            "city": city,
            "pool": pool,
            "checkpoint_after": f"M{index}",
            "is_return": pool == "return",
            "is_first_city": index == 0,
        }
        for index, (city, pool) in enumerate(seq)
    ]


def write_split_manifest(
    result: SplitResult, out_dir: str | Path
) -> Dict[str, str]:
    """Persist ``split_manifest.parquet`` and ``domains.json``."""
    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(result.rows, columns=list(SPLIT_COLUMNS))
    parquet_path = out / "split_manifest.parquet"
    df.to_parquet(parquet_path, index=False)

    domains = {
        "cities": result.cities,
        "city_order": result.cities,
        "D1": result.cities[0] if result.cities else None,
        "D2": result.cities[1] if len(result.cities) > 1 else None,
        "D3": result.cities[2] if len(result.cities) > 2 else None,
        "D4": result.cities[3] if len(result.cities) > 3 else None,
        "orders": {},
        "city_selection": result.city_selection,
        "split_hash": result.split_hash,
        "report": result.report,
        "columns": list(SPLIT_COLUMNS),
    }
    if len(result.cities) == 4:
        from .config import ORDERS

        for order in ORDERS:
            domains["orders"][order] = stage_sequence(result.cities, order)
    json_path = out / "domains.json"
    json_path.write_text(json.dumps(domains, indent=2, default=str), encoding="utf-8")
    return {"parquet": str(parquet_path), "domains": str(json_path)}


def read_split_manifest(path: str | Path) -> List[Dict[str, Any]]:
    import pandas as pd

    p = Path(path)
    if p.is_dir():
        p = p / "split_manifest.parquet"
    df = pd.read_parquet(p)
    return df.to_dict(orient="records")
