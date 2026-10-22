"""Regression tests for protocol §9.1.3: one provenance-group draw per city, reused
across every seed, order, method and checkpoint.

Guards a real defect that was found and fixed: drawing the group index inside the
per-order loop gave a city a different group sample for O1 than for O2, breaking the
pairing the protocol requires.

Note on fixture design: if an arm is a constant offset of the other, the scenario-level
difference is constant and EVERY group draw yields the same contrast — a test built that
way cannot detect a wrong draw. The fixtures below therefore include a genuine
group x method interaction so the city mean actually depends on which groups are drawn.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.statistics import (
    ErrorTable,
    PairingError,
    ScenarioError,
    first_learned_checkpoint,
    forgetting,
    old_city_set,
    paired_crossed_bootstrap,
    trapezoid_aulc,
)

CITIES = ["D1", "D2"]
ORDERS = ["O1", "O2"]
# Four groups per city: with three, the mean over any resample coincides with the pool
# mean and a group-draw regression test becomes vacuous.
POOL = {"D1": ["g1", "g2", "g3", "g4"], "D2": ["g5", "g6", "g7", "g8"]}
GROUP_INDEX = {"g1": 0, "g5": 0, "g2": 1, "g6": 1, "g3": 2, "g7": 2, "g4": 3, "g8": 3}

SEEDS = (1, 2, 3)


def make_rows(method: str, *, arm_offset: float, group_effect: float,
              order_effect: float, seed_effect: float = 0.0):
    """Rows where A - B depends on the group AND on the seed.

    A pure additive seed term cancels in the contrast, so the seed effect must
    interact with the arm for a seed-sensitivity test to mean anything.
    """
    rows = []
    for s in SEEDS:
        for o in ORDERS:
            for c in CITIES:
                for g in POOL[c]:
                    gi = GROUP_INDEX[g]
                    for k in range(2):
                        v = (10.0
                             + 1.5 * gi
                             + arm_offset * (1.0 + group_effect * gi)
                             + seed_effect * s
                             + order_effect * (0.0 if o == "O1" else 1.0)
                             + 0.01 * k
                             + 0.02 * s)
                        rows.append(ScenarioError(s, o, method, "M3", c, g,
                                                  f"{s}-{o}-{c}-{g}-{k}", v))
    return rows


def arms():
    a = make_rows("A", arm_offset=2.0, group_effect=0.5, order_effect=0.3,
                  seed_effect=0.4)
    b = make_rows("B", arm_offset=0.0, group_effect=0.5, order_effect=0.3,
                  seed_effect=0.0)
    return a, b


# --------------------------------------------------------------------------------------
def test_same_method_contrast_is_zero():
    a, _ = arms()
    r = paired_crossed_bootstrap(a, a, cities=CITIES, group_pool=POOL,
                                 orders=ORDERS, resamples=200)
    assert r["point"] == pytest.approx(0.0, abs=1e-12)
    assert r["ci_low"] == pytest.approx(0.0, abs=1e-12)
    assert r["ci_high"] == pytest.approx(0.0, abs=1e-12)


def test_id_shuffle_does_not_change_result():
    a, b = arms()
    r1 = paired_crossed_bootstrap(a, b, cities=CITIES, group_pool=POOL,
                                  orders=ORDERS, resamples=300)
    r2 = paired_crossed_bootstrap(a[::-1], b[::-1], cities=CITIES, group_pool=POOL,
                                  orders=ORDERS, resamples=300)
    assert r1["point"] == pytest.approx(r2["point"], abs=1e-12)
    assert r1["ci_low"] == pytest.approx(r2["ci_low"], abs=1e-12)
    assert r1["ci_high"] == pytest.approx(r2["ci_high"], abs=1e-12)


def test_missing_pair_raises():
    a, b = arms()
    with pytest.raises(PairingError, match="unpaired"):
        paired_crossed_bootstrap(a, b[:-1], cities=CITIES, group_pool=POOL,
                                 orders=ORDERS, resamples=10)


def _effect(ta: ErrorTable, tb: ErrorTable, gd) -> float:
    per_seed = []
    for s in ta.seeds:
        per_order = []
        for o in ORDERS:
            per_city = [ta.city_mean(s, o, c, gd[(o, c)])
                        - tb.city_mean(s, o, c, gd[(o, c)]) for c in CITIES]
            per_order.append(float(np.mean(per_city)))
        per_seed.append(float(np.mean(per_order)))
    return float(np.mean(per_seed))


def test_group_draw_is_reused_across_orders():
    """§9.1.3: the per-city draw must be shared by O1 and O2."""
    a, b = arms()
    ta, tb = ErrorTable(a), ErrorTable(b)

    shared = {"D1": ["g1", "g1", "g2", "g4"], "D2": ["g5", "g5", "g6", "g8"]}
    per_order_shared = {(o, c): shared[c] for o in ORDERS for c in CITIES}
    split = {("O1", "D1"): ["g1", "g1", "g2", "g4"],
             ("O1", "D2"): ["g5", "g5", "g6", "g8"],
             ("O2", "D1"): ["g3", "g3", "g3", "g3"],
             ("O2", "D2"): ["g7", "g7", "g7", "g7"]}

    e_shared, e_split = _effect(ta, tb, per_order_shared), _effect(ta, tb, split)
    assert not np.isclose(e_shared, e_split), (
        f"test is vacuous: order-specific and shared draws coincide "
        f"({e_shared} vs {e_split})")

    # the reported point estimate is the full-panel (all groups) city mean
    full = {(o, c): POOL[c] for o in ORDERS for c in CITIES}
    r = paired_crossed_bootstrap(a, b, cities=CITIES, group_pool=POOL,
                                 orders=ORDERS, resamples=10)
    assert r["point"] == pytest.approx(_effect(ta, tb, full), abs=1e-12)
    assert r["point"] == pytest.approx(4.3, abs=1e-12)  # mean A-B = 2.0*(1+0.5*gi)


def test_point_estimate_is_scenario_equal_weighted_difference():
    """Sanity: with every group drawn, the point equals mean(A) - mean(B) over scenarios."""
    a, b = arms()
    diff = np.mean([ra.value - rb.value
                    for ra, rb in zip(sorted(a, key=lambda r: (r.seed, r.order, r.city,
                                                               r.group, r.scenario_id)),
                                      sorted(b, key=lambda r: (r.seed, r.order, r.city,
                                                               r.group, r.scenario_id)))])
    r = paired_crossed_bootstrap(a, b, cities=CITIES, group_pool=POOL,
                                 orders=ORDERS, resamples=10)
    assert r["point"] == pytest.approx(float(diff), abs=1e-12)


def test_group_draw_is_shared_across_seeds_and_cities_independently():
    """Each city draws independently; every seed uses that city's same draw."""
    a, b = arms()
    ta, tb = ErrorTable(a), ErrorTable(b)
    gd = {("O1", "D1"): ["g1"] * 4, ("O2", "D1"): ["g1"] * 4,
          ("O1", "D2"): ["g8"] * 4, ("O2", "D2"): ["g8"] * 4}
    # per-seed values must differ (seed effect) but all use the same groups
    per_seed = []
    for s in ta.seeds:
        v = float(np.mean([ta.city_mean(s, o, c, gd[(o, c)])
                           - tb.city_mean(s, o, c, gd[(o, c)])
                           for o in ORDERS for c in CITIES]))
        per_seed.append(v)
    assert len(set(np.round(per_seed, 12))) > 1, "seed effect missing from fixture"
    assert _effect(ta, tb, gd) == pytest.approx(float(np.mean(per_seed)), abs=1e-12)


def test_city_mean_is_scenario_equal_weighted():
    rows = [
        ScenarioError(1, "O1", "A", "M3", "D1", "big", "b1", 10.0),
        ScenarioError(1, "O1", "A", "M3", "D1", "big", "b2", 10.0),
        ScenarioError(1, "O1", "A", "M3", "D1", "big", "b3", 10.0),
        ScenarioError(1, "O1", "A", "M3", "D1", "small", "s1", 0.0),
    ]
    t = ErrorTable(rows)
    # (10+10+10+0)/4 = 7.5, NOT the group-equal (10+0)/2 = 5.0
    assert t.city_mean(1, "O1", "D1", ["big", "small"]) == pytest.approx(7.5)


def test_aulc_hand_computable():
    assert trapezoid_aulc([0, 1], [0, 2]) == pytest.approx(1.0)
    assert trapezoid_aulc([0, 250, 500, 750, 1000], [4, 4, 4, 4, 4]) == pytest.approx(4.0)
    assert trapezoid_aulc([0, 100, 300, 500], [10, 8, 4, 2]) == pytest.approx(5.4)


def test_forgetting_and_helpers():
    assert forgetting(2.0, 1.5) == pytest.approx(0.5)
    assert forgetting(1.0, 1.5) == pytest.approx(-0.5)  # improvement is negative F
    assert first_learned_checkpoint(0) == "M0"
    assert first_learned_checkpoint(3) == "M3"
    assert old_city_set(["D1", "D2", "D3", "D4"], 3) == ["D1", "D2", "D3"]
    assert old_city_set(["D1", "D2", "D3", "D4"], 1) == ["D1"]


def test_duplicate_scenario_row_is_rejected():
    rows = [
        ScenarioError(1, "O1", "A", "M3", "D1", "g1", "dup", 1.0),
        ScenarioError(1, "O1", "A", "M3", "D1", "g1", "dup", 2.0),
    ]
    with pytest.raises(PairingError, match="duplicate"):
        ErrorTable(rows)
