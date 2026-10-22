"""E3 statistics: paired crossed bootstrap over training seeds x provenance groups.

Protocol §9.1 fixes the procedure exactly:

  1. resample training seeds with replacement
  2. within each city, resample FIXED provenance groups with replacement, keeping whole
     groups
  3. the same group-sample indices for a city are reused across every seed, order,
     method and checkpoint
  4. all scenarios inside a drawn group are kept; the city estimate is the
     scenario-equal-weighted mean over the drawn groups
  5. effect sizes are rebuilt with the fixed old-city -> order -> seed weights

Required by handoff §8:
  * a same-method contrast must be exactly zero
  * shuffling paired IDs must not change the result
  * missing pairs must raise explicitly rather than being dropped
  * a small hand-computable example must be reproducible

Defaults: 10,000 resamples, RNG 91301.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

RESAMPLES_DEFAULT = 10_000
RNG_DEFAULT = 91301
PRIMARY_CHECKPOINT = "M3"
OLD_CITY_COUNT = 3  # at M3 the old-domain set is the first three cities of the order


class PairingError(ValueError):
    """Raised when paired inputs cannot be aligned unambiguously."""


@dataclass(frozen=True)
class ScenarioError:
    """One scenario-level error row (a unit that must never be silently dropped)."""
    seed: int
    order: str
    method: str
    checkpoint: str
    city: str
    group: str
    scenario_id: str
    value: float


# --------------------------------------------------------------------------------------
# indexing
# --------------------------------------------------------------------------------------
class ErrorTable:
    """Indexes scenario rows for fast repeated city-mean evaluation.

    Structure: values[seed][order][city][group] -> np.ndarray of scenario errors.
    """

    def __init__(self, rows: Sequence[ScenarioError]):
        table: dict = {}
        seen: set[tuple] = set()
        for r in rows:
            uniq = (r.seed, r.order, r.method, r.checkpoint, r.city, r.scenario_id)
            if uniq in seen:
                raise PairingError(f"duplicate scenario row for key {uniq}")
            seen.add(uniq)
            (table.setdefault(r.seed, {})
                   .setdefault(r.order, {})
                   .setdefault(r.city, {})
                   .setdefault(r.group, []).append(r.value))
        self.seeds = sorted(table)
        self.orders = sorted({r.order for r in rows})
        self.cities = sorted({r.city for r in rows})
        self.methods = sorted({r.method for r in rows})
        self.checkpoints = sorted({r.checkpoint for r in rows})
        self._t = {
            s: {o: {c: {g: np.asarray(v, dtype=np.float64)
                        for g, v in gd.items()}
                    for c, gd in od.items()}
                for o, od in sd.items()}
            for s, sd in table.items()
        }

    def city_mean(self, seed: int, order: str, city: str,
                  groups: Sequence[str]) -> float:
        """Scenario-equal-weighted mean over the drawn groups (whole groups kept)."""
        try:
            gmap = self._t[seed][order][city]
        except KeyError as exc:
            raise PairingError(
                f"no rows for seed={seed} order={order!r} city={city!r}") from exc
        total, n = 0.0, 0
        for g in groups:
            arr = gmap.get(g)
            if arr is None:
                raise PairingError(
                    f"missing seed={seed} order={order!r} city={city!r} group={g!r}")
            total += float(arr.sum())
            n += int(arr.size)
        if n == 0:
            raise PairingError(f"zero scenarios for seed={seed} order={order!r} "
                               f"city={city!r}")
        return total / n  # scenario-equal weighting falls out of summing values


def pair_up(rows_a: Sequence[ScenarioError], rows_b: Sequence[ScenarioError]) -> None:
    """Verify the two arms cover exactly the same scenarios (method aside)."""
    def pk(r: ScenarioError):
        return (r.seed, r.order, r.checkpoint, r.city, r.group, r.scenario_id)

    pa = {pk(r) for r in rows_a}
    pb = {pk(r) for r in rows_b}
    only_a, only_b = pa - pb, pb - pa
    if only_a or only_b:
        raise PairingError(
            f"unpaired scenarios: {len(only_a)} only in A, {len(only_b)} only in B; "
            f"missing pairs must be reported, not dropped")


# --------------------------------------------------------------------------------------
# main estimator
# --------------------------------------------------------------------------------------
def paired_crossed_bootstrap(
    rows_a: Sequence[ScenarioError],
    rows_b: Sequence[ScenarioError],
    *,
    cities: Sequence[str],
    group_pool: Mapping[str, Sequence[str]],
    orders: Sequence[str],
    resamples: int = RESAMPLES_DEFAULT,
    rng_seed: int = RNG_DEFAULT,
    alpha: float = 0.05,
) -> dict:
    """Effect = mean over orders, cities, seeds of (E_A - E_B).

    Seeds are resampled with replacement; provenance groups are resampled with
    replacement per city and the SAME draw is reused for every seed and order
    (protocol §9.1.3). Orders and cities are equally weighted fixed conditions.
    """
    if not rows_a or not rows_b:
        raise PairingError("both row sets must be non-empty")
    pair_up(rows_a, rows_b)

    ta, tb = ErrorTable(rows_a), ErrorTable(rows_b)
    seeds = ta.seeds
    if seeds != tb.seeds:
        raise PairingError("seed sets differ between the two arms")

    pools = {c: tuple(sorted(group_pool[c])) for c in cities}
    for c in cities:
        if not pools[c]:
            raise PairingError(f"empty group pool for city {c!r}")

    def effect(seed_draw: Sequence[int],
               group_draw: Mapping[tuple[str, str], Sequence[str]]) -> float:
        per_seed = []
        for s in seed_draw:
            per_order = []
            for o in orders:
                per_city = []
                for c in cities:
                    gs = group_draw[(o, c)]
                    per_city.append(ta.city_mean(s, o, c, gs)
                                    - tb.city_mean(s, o, c, gs))
                per_order.append(float(np.mean(per_city)))
            per_seed.append(float(np.mean(per_order)))
        return float(np.mean(per_seed))

    full_groups = {(o, c): pools[c] for o in orders for c in cities}
    point = effect(seeds, full_groups)

    rng = np.random.default_rng(rng_seed)
    draws = np.empty(resamples, dtype=np.float64)
    for i in range(resamples):
        sd = [seeds[j] for j in rng.integers(0, len(seeds), size=len(seeds))]
        # Protocol §9.1.3: the group draw is made once per city and reused for
        # every seed, order, method and checkpoint.  Drawing it inside the order
        # loop would give a city a different draw for O1 than for O2.
        per_city: dict[str, list[str]] = {}
        for c in cities:
            pool = pools[c]
            idx = rng.integers(0, len(pool), size=len(pool))
            per_city[c] = [pool[j] for j in idx]
        gd = {(o, c): per_city[c] for o in orders for c in cities}
        draws[i] = effect(sd, gd)

    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "resamples": resamples,
        "rng_seed": rng_seed,
        "alpha": alpha,
        "method": "paired_crossed_seed_x_provenance_group",
        "n_seeds": len(seeds),
        "cities": list(cities),
        "orders": list(orders),
    }


# --------------------------------------------------------------------------------------
# retention / learning quantities (protocol §8.3, §8.4)
# --------------------------------------------------------------------------------------
def forgetting(final_error: float, first_learned_error: float) -> float:
    """F = E(checkpoint) - E(first_learned). Positive means historical degradation."""
    return float(final_error) - float(first_learned_error)


def first_learned_checkpoint(order_index: int) -> str:
    """tau_o(d): checkpoint at which the city at position `order_index` was completed."""
    if order_index < 0:
        raise ValueError("order_index must be >= 0")
    return f"M{order_index}"


def old_city_set(ordered_cities: Sequence[str], checkpoint_index: int,
                 n_old: int = OLD_CITY_COUNT) -> list[str]:
    """Cities already learned before this checkpoint (protocol §8.2: at M3, the first 3)."""
    if checkpoint_index < 0 or checkpoint_index > len(ordered_cities):
        raise ValueError("checkpoint index out of range")
    return list(ordered_cities[:min(checkpoint_index, n_old)])


def trapezoid_aulc(updates: Sequence[float], values: Sequence[float]) -> float:
    """Trapezoidal area under an error-vs-updates curve, normalised by the update span.

    Implemented directly rather than via np.trapezoid, which only exists in numpy>=2;
    this environment is pinned to numpy 1.26.4.
    """
    u = np.asarray(updates, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if u.size != v.size or u.size < 2:
        raise ValueError("need >=2 matched points")
    if np.any(np.diff(u) <= 0):
        raise ValueError("update counts must be strictly increasing")
    du = np.diff(u)
    area = float(np.sum(0.5 * (v[:-1] + v[1:]) * du))
    return area / float(u[-1] - u[0])


# --------------------------------------------------------------------------------------
# self-checks (handoff §8)
# --------------------------------------------------------------------------------------
def _selftest() -> None:
    cities = ["D1", "D2", "D3"]
    orders = ["O1"]
    pool = {c: ["g1", "g2"] for c in cities}

    def mk(seed, city, group, scen, val, method="A"):
        return ScenarioError(seed, "O1", method, "M3", city, group, scen, val)

    rows = []
    for s in (1, 2):
        for c in cities:
            for gi, g in enumerate(pool[c]):
                for k in range(3):
                    rows.append(mk(s, c, g, f"{s}-{c}-{g}-{k}", 1.0 + 0.1 * gi))

    r = paired_crossed_bootstrap(rows, rows, cities=cities, group_pool=pool,
                                 orders=orders, resamples=200)
    assert abs(r["point"]) < 1e-12, r
    print("  same-method contrast is exactly zero             OK")

    r2 = paired_crossed_bootstrap(rows[::-1], rows[::-1], cities=cities,
                                  group_pool=pool, orders=orders, resamples=200)
    assert abs(r2["point"] - r["point"]) < 1e-12
    print("  paired-ID shuffle does not change the estimate  OK")

    b_rows = [mk(x.seed, x.city, x.group, x.scenario_id, x.value - 1.0, method="B")
              for x in rows]
    r3 = paired_crossed_bootstrap(rows, b_rows, cities=cities, group_pool=pool,
                                  orders=orders, resamples=500)
    assert abs(r3["point"] - 1.0) < 1e-12, r3
    assert abs(r3["ci_low"] - 1.0) < 1e-12 and abs(r3["ci_high"] - 1.0) < 1e-12
    print("  hand-computable +1.0 effect reproduced         OK")

    try:
        paired_crossed_bootstrap(rows, b_rows[:-1], cities=cities, group_pool=pool,
                                 orders=orders, resamples=10)
    except PairingError as exc:
        print(f"  missing pair raises explicitly                 OK ({str(exc)[:46]}...)")
    else:
        raise AssertionError("missing pair did not raise")

    # scenario-equal weighting: a group with more scenarios must dominate
    uneven = [
        ScenarioError(1, "O1", "A", "M3", "D1", "big", "b1", 10.0),
        ScenarioError(1, "O1", "A", "M3", "D1", "big", "b2", 10.0),
        ScenarioError(1, "O1", "A", "M3", "D1", "big", "b3", 10.0),
        ScenarioError(1, "O1", "A", "M3", "D1", "small", "s1", 0.0),
    ]
    t = ErrorTable(uneven)
    got = t.city_mean(1, "O1", "D1", ["big", "small"])
    assert abs(got - 7.5) < 1e-12, got  # (10+10+10+0)/4, not (10+0)/2
    print("  city mean is scenario-equal-weighted            OK")

    assert forgetting(2.0, 1.5) == 0.5
    assert first_learned_checkpoint(0) == "M0" and first_learned_checkpoint(3) == "M3"
    assert old_city_set(["D1", "D2", "D3", "D4"], 3) == ["D1", "D2", "D3"]
    assert old_city_set(["D1", "D2", "D3", "D4"], 1) == ["D1"]
    print("  forgetting / checkpoint / old-city helpers      OK")

    aulc = trapezoid_aulc([0, 250, 500, 750, 1000], [4.0, 4.0, 4.0, 4.0, 4.0])
    assert abs(aulc - 4.0) < 1e-12, aulc
    ramp = trapezoid_aulc([0, 1], [0.0, 2.0])
    assert abs(ramp - 1.0) < 1e-12, ramp
    print("  trapezoid AULC on hand-computable inputs        OK")


# --------------------------------------------------------------------------------------
# adapter for scenario-level metric rows (src/evaluate.py output)
# --------------------------------------------------------------------------------------
# The estimator above works on explicit ScenarioError records.  The evaluator emits
# dictionaries carrying the §12 scenario-metric schema, so the following helpers convert
# rows -> records and expose the quantities the development driver reports.  Rows with an
# invalid_reason or a non-finite metric are counted, never silently dropped (§9.2).

METRIC_DEFAULT = "ADE_m"


def rows_to_scenario_errors(rows: Sequence[Mapping], metric: str = METRIC_DEFAULT):
    """Convert §12 metric rows into ScenarioError records plus an invalid tally."""
    records: list[ScenarioError] = []
    invalid: dict[str, int] = {}
    for r in rows:
        reason = r.get("invalid_reason")
        value = r.get(metric)
        if reason or value is None or not np.isfinite(float(value)):
            key = str(reason or "nonfinite_metric")
            invalid[key] = invalid.get(key, 0) + 1
            continue
        records.append(
            ScenarioError(
                seed=int(r["seed"]),
                order=str(r["order"]),
                method=str(r["method"]),
                checkpoint=str(r["checkpoint"]),
                city=str(r["eval_city"]),
                group=str(r.get("provenance_group_id")),
                scenario_id=str(r["scenario_id"]),
                value=float(value),
            )
        )
    return records, invalid


def city_order_seed_means(rows: Sequence[Mapping], metric: str = METRIC_DEFAULT) -> dict:
    """``(method, checkpoint, seed, order, city) -> scenario-equal mean``."""
    buckets: dict[tuple, list[float]] = {}
    for r in rows:
        if r.get("invalid_reason"):
            continue
        value = r.get(metric)
        if value is None or not np.isfinite(float(value)):
            continue
        key = (
            str(r["method"]),
            str(r["checkpoint"]),
            int(r["seed"]),
            str(r["order"]),
            str(r["eval_city"]),
        )
        buckets.setdefault(key, []).append(float(value))
    return {k: float(np.mean(v)) for k, v in buckets.items()}


def old_cities_for_order(cities: Sequence[str], order: str) -> list[str]:
    """The first three cities of the order: the M3 old-domain set (§8.2)."""
    from .splits import stage_sequence

    seq = stage_sequence(list(cities), order)
    return [str(s["city"]) for s in seq[:3]]


def paired_effect_from_rows(
    rows: Sequence[Mapping],
    method_a: str,
    method_b: str,
    cities: Sequence[str],
    seeds: Sequence[int],
    orders: Sequence[str],
    checkpoint: str = PRIMARY_CHECKPOINT,
    metric: str = METRIC_DEFAULT,
) -> float:
    """Equal weight over old cities, then orders inside a seed, then seeds."""
    means = city_order_seed_means(rows, metric)
    per_seed = []
    for seed in seeds:
        per_order = []
        for order in orders:
            deltas = []
            for city in old_cities_for_order(cities, order):
                key_a = (method_a, str(checkpoint), int(seed), str(order), str(city))
                key_b = (method_b, str(checkpoint), int(seed), str(order), str(city))
                if key_a not in means or key_b not in means:
                    raise PairingError(
                        f"missing cell for seed={seed} order={order} city={city} "
                        f"checkpoint={checkpoint}: paired inputs must be complete"
                    )
                deltas.append(means[key_a] - means[key_b])
            per_order.append(float(np.mean(deltas)))
        per_seed.append(float(np.mean(per_order)))
    return float(np.mean(per_seed))


def bootstrap_from_rows(
    rows: Sequence[Mapping],
    method_a: str,
    method_b: str,
    cities: Sequence[str],
    seeds: Sequence[int],
    orders: Sequence[str],
    checkpoint: str = PRIMARY_CHECKPOINT,
    metric: str = METRIC_DEFAULT,
    resamples: int = RESAMPLES_DEFAULT,
    rng_seed: int = RNG_DEFAULT,
    alpha: float = 0.05,
) -> dict:
    """Protocol §9.1 interval rebuilt from §12 metric rows.

    Old-city sets differ per order (O1 keeps D1,D2,D3; O2 keeps D4,D3,D2), so the
    per-order city set is handled explicitly instead of being averaged together.
    """
    records, invalid = rows_to_scenario_errors(rows, metric)
    arm_a = [r for r in records if r.method == method_a and r.checkpoint == checkpoint]
    arm_b = [r for r in records if r.method == method_b and r.checkpoint == checkpoint]
    if not arm_a or not arm_b:
        raise PairingError("both arms must have rows at the requested checkpoint")
    pair_up(arm_a, arm_b)
    ta, tb = ErrorTable(arm_a), ErrorTable(arm_b)
    seed_list = sorted(int(s) for s in seeds)
    if ta.seeds != seed_list or tb.seeds != seed_list:
        raise PairingError("seed sets do not match the requested seed list")
    city_sets = {o: old_cities_for_order(cities, o) for o in orders}
    all_cities = sorted({c for cs in city_sets.values() for c in cs})
    pool = {
        c: sorted({r.group for r in arm_a if r.city == c} | {r.group for r in arm_b if r.city == c})
        for c in all_cities
    }
    for c in all_cities:
        if not pool[c]:
            raise PairingError(f"empty provenance-group pool for city {c!r}")

    def effect(seed_draw, group_draw) -> float:
        per_seed = []
        for s in seed_draw:
            per_order = []
            for o in orders:
                per_city = [
                    ta.city_mean(s, o, c, group_draw[(o, c)])
                    - tb.city_mean(s, o, c, group_draw[(o, c)])
                    for c in city_sets[o]
                ]
                per_order.append(float(np.mean(per_city)))
            per_seed.append(float(np.mean(per_order)))
        return float(np.mean(per_seed))

    point = effect(
        seed_list, {(o, c): pool[c] for o in orders for c in all_cities}
    )
    rng = np.random.default_rng(rng_seed)
    draws = np.empty(resamples, dtype=np.float64)
    for i in range(resamples):
        sd = [seed_list[j] for j in rng.integers(0, len(seed_list), size=len(seed_list))]
        per_city = {
            c: [pool[c][j] for j in rng.integers(0, len(pool[c]), size=len(pool[c]))]
            for c in all_cities
        }
        draws[i] = effect(sd, {(o, c): per_city[c] for o in orders for c in all_cities})
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "resamples": int(resamples),
        "rng_seed": int(rng_seed),
        "alpha": float(alpha),
        "method": "paired_crossed_seed_x_provenance_group",
        "method_a": method_a,
        "method_b": method_b,
        "checkpoint": str(checkpoint),
        "orders": list(orders),
        "old_cities_by_order": city_sets,
        "n_groups_per_city": {c: len(pool[c]) for c in all_cities},
        "invalid_rows": invalid,
        "weighting": "old_city_then_order_then_seed",
        "group_draw_shared_across_orders": True,
    }


def forgetting_table(
    rows: Sequence[Mapping],
    cities: Sequence[str],
    method: str,
    seeds: Sequence[int],
    orders: Sequence[str],
    checkpoint: str = PRIMARY_CHECKPOINT,
    metric: str = METRIC_DEFAULT,
) -> dict:
    """``F[s, o, d] = E[checkpoint] - E[tau_o(d)]`` with tau from the stage sequence."""
    from .splits import stage_sequence

    means = city_order_seed_means(rows, metric)
    out: dict[tuple, float] = {}
    for order in orders:
        tau: dict[str, str] = {}
        for stage in stage_sequence(list(cities), order):
            if stage["pool"] == "core":
                tau.setdefault(str(stage["city"]), str(stage["checkpoint_after"]))
        for seed in seeds:
            for city in cities:
                final = means.get((method, str(checkpoint), int(seed), order, city))
                first = means.get((method, tau[city], int(seed), order, city))
                if final is None or first is None:
                    raise PairingError(
                        f"forgetting needs both {checkpoint} and {tau[city]} for "
                        f"method={method} seed={seed} order={order} city={city}"
                    )
                out[(int(seed), order, city)] = float(final - first)
    return out


def aulc(updates: Sequence[float], values: Sequence[float], normalise: bool = True) -> float:
    """Trapezoidal AULC; ``normalise=False`` returns the raw area."""
    u = np.asarray(updates, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if u.size != v.size or u.size < 2:
        raise ValueError("need >=2 matched points")
    if np.any(np.diff(u) <= 0):
        raise ValueError("update counts must be strictly increasing")
    area = float(np.sum(0.5 * (v[:-1] + v[1:]) * np.diff(u)))
    if not normalise:
        return area
    return area / float(u[-1] - u[0])


if __name__ == "__main__":
    print("E3 statistics self-check")
    _selftest()
    print("ALL E3 STATISTICS CHECKS PASSED")
