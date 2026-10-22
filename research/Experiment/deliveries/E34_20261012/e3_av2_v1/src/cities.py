"""Canonical AV2 city identity: protocol code <-> published parquet value.

The published Argoverse 2 motion-forecasting parquet stores the city as a full lowercase
name ("pittsburgh", "dearborn", ...), while the AV2 Python API, the official challenge and
the E3 protocol use three-letter codes ("PIT", "DTW", ...).

Verified 2026-09-20 against the real archive (see protocol/real_data_checks.json) and
against `av2.geometry.utm.CityName`, whose members are exactly:
    ATX, DTW, MIA, PAO, PIT, WDC

Note in particular that Detroit is `DTW`, never `DET`.  The protocol calls this out
explicitly, so the mapping is asserted in tests rather than assumed.

This module exists because the mismatch is silent by nature: a dict keyed by the parquet
value and looked up with a code simply misses, and a caller that treats a miss as "no
data" quietly reports that no city qualifies.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

#: Canonical code -> the value stored in the published parquet `city` column.
CODE_TO_PARQUET: Dict[str, str] = {
    "ATX": "austin",
    "DTW": "dearborn",          # NOT "detroit" and NOT "DET"
    "MIA": "miami",
    "PAO": "palo-alto",
    "PIT": "pittsburgh",
    "WDC": "washington-dc",
}

#: Reverse lookup, built once so the two directions cannot drift apart.
PARQUET_TO_CODE: Dict[str, str] = {v: k for k, v in CODE_TO_PARQUET.items()}

ALL_CODES = tuple(CODE_TO_PARQUET)

# Tolerated spellings that are not the canonical parquet value but are unambiguous.
_ALIASES: Dict[str, str] = {
    "detroit": "DTW",           # human-readable name for the DTW code
    "washington dc": "WDC",
    "washington_dc": "WDC",
    "palo alto": "PAO",
    "palo_alto": "PAO",
    "d.c.": "WDC",
    "dc": "WDC",
}


class UnknownCityError(ValueError):
    """Raised when a city value cannot be mapped to a canonical code."""


def normalize_city(value: object) -> str:
    """Map any observed city spelling to its canonical three-letter code.

    Accepts the parquet name, the code itself (any case), and the tolerated aliases.
    Raises rather than returning a sentinel, so a new or misspelled city cannot be
    silently dropped from a count.
    """
    if value is None:
        raise UnknownCityError("city value is None")
    s = str(value).strip()
    if not s:
        raise UnknownCityError("city value is empty")

    upper = s.upper().replace("_", "-")
    if upper in CODE_TO_PARQUET:
        return upper

    lower = s.lower()
    if lower in PARQUET_TO_CODE:
        return PARQUET_TO_CODE[lower]
    if lower in _ALIASES:
        return _ALIASES[lower]

    # normalise separators, then retry both tables
    compact = lower.replace("_", "-").replace(" ", "-")
    if compact in PARQUET_TO_CODE:
        return PARQUET_TO_CODE[compact]
    if compact in _ALIASES:
        return _ALIASES[compact]

    raise UnknownCityError(
        f"unrecognised city value {value!r}; known parquet names: "
        f"{sorted(PARQUET_TO_CODE)}; known codes: {sorted(CODE_TO_PARQUET)}")


def try_normalize_city(value: object) -> Optional[str]:
    """Like `normalize_city` but returns None instead of raising (for reporting)."""
    try:
        return normalize_city(value)
    except UnknownCityError:
        return None


def parquet_name(code: str) -> str:
    """Canonical code -> the exact parquet value; raises on an unknown code."""
    try:
        return CODE_TO_PARQUET[normalize_city(code)]
    except UnknownCityError as exc:
        raise UnknownCityError(f"no parquet name for city {code!r}") from exc


def codes_in_preference_order(preference: Iterable[str]) -> Dict[str, str]:
    """Map a preference list of codes to {code: parquet_name}, validating each entry.

    Used by city selection so a configured code that has no known parquet spelling fails
    loudly at selection time instead of silently matching nothing.
    """
    out: Dict[str, str] = {}
    for c in preference:
        code = normalize_city(c)
        out[code] = CODE_TO_PARQUET[code]
    return out


def unknown_cities(values: Iterable[object]) -> Dict[str, int]:
    """Return the unmapped raw values and their counts (for inventory reporting)."""
    from collections import Counter

    bad: Counter = Counter()
    for v in values:
        if try_normalize_city(v) is None:
            bad[str(v)] += 1
    return dict(bad)


if __name__ == "__main__":  # self-check
    assert normalize_city("pittsburgh") == "PIT"
    assert normalize_city("PIT") == "PIT"
    assert normalize_city("pit") == "PIT"
    assert normalize_city("dearborn") == "DTW"
    assert normalize_city("detroit") == "DTW"
    assert normalize_city("washington-dc") == "WDC"
    assert normalize_city("washington dc") == "WDC"
    assert normalize_city("palo-alto") == "PAO"
    assert normalize_city("austin") == "ATX"
    assert normalize_city("miami") == "MIA"
    assert parquet_name("PIT") == "pittsburgh"
    assert parquet_name("pit") == "pittsburgh"
    assert set(PARQUET_TO_CODE) == set(CODE_TO_PARQUET.values())
    assert "DET" not in CODE_TO_PARQUET, "Detroit is DTW, never DET"
    try:
        normalize_city("gotham")
    except UnknownCityError:
        pass
    else:
        raise AssertionError("unknown city must raise")
    print("city mapping self-check OK")
    print(f"  codes: {list(ALL_CODES)}")
    for code, name in CODE_TO_PARQUET.items():
        print(f"    {code} -> {name}")
