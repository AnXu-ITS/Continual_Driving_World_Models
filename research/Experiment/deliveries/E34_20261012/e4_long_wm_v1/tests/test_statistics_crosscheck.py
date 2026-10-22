"""Canonical statistics contract: exactly one AULC/bootstrap implementation.

Before the freeze, E4 carried **two** implementations of the probe AULC, the age
difference, delta_P and the paired seed-bundle bootstrap: one in
``src/statistics.py`` and one in ``src/evaluate.py``, kept in step only by this
file.  Two implementations mean the analysis version could be chosen after
seeing a formal result, which the protocol forbids.  The duplicate is gone:
``src/statistics.py`` is canonical and ``src/evaluate.py`` holds delegating
compatibility names.

This file now enforces, on the canonical implementation only:

* hand-computable AULC on a few built curves;
* identical curves give an **exactly zero** paired difference;
* permuting the input order cannot change any result;
* a mismatched pair-ID set raises instead of silently dropping or zero-filling;
* the bootstrap pairs by seed (one draw per seed bundle, both arms inside it);
* a fixed RNG seed reproduces the interval bit for bit;
* no second implementation is reachable.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from src import evaluate as ev
from src import statistics as st

UPDATES = (0, 50, 100, 250, 500)
AGES = (0, 4, 8, 12, 20)
SEEDS = (81001, 81002, 81003, 81004, 81005)
ORDERS = ("O1", "O2")
PROBES = ("P1", "P2")


# --------------------------------------------------------------------------- #
# 1. hand-computed
# --------------------------------------------------------------------------- #
def test_aulc_is_hand_computable_on_built_curves():
    # constant curve 4.0 over [0, 500] -> AULC 4.0
    assert st.probe_aulc(UPDATES, (4.0,) * 5) == pytest.approx(4.0)
    # linear ramp 0 -> 2 over [0, 1] -> mean 1
    assert st.trapezoid_aulc([0, 1], [0, 2]) == pytest.approx(1.0)
    # piecewise: (0,10) (100,8) (300,4) (500,2)
    #   100*(10+8)/2 = 900 ; 200*(8+4)/2 = 1200 ; 200*(4+2)/2 = 600 -> 2700/500
    assert st.probe_aulc([0, 100, 300, 500], [10, 8, 4, 2]) == pytest.approx(2700 / 500)
    # linear curve E(u) = a + b u integrates exactly with the trapezoid rule
    a, b = 3.0, 0.004
    errs = [a + b * u for u in UPDATES]
    assert st.aulc_from_errors(errs) == pytest.approx(a + b * 500 / 2)

    s = st.curve_summary([0.0, 1.0, 3.0, 3.0, 3.0])
    assert s["E_start"] == 0.0 and s["E_end"] == 3.0
    assert s["absolute_improvement"] == pytest.approx(-3.0)

    # an explicit U that is not the end of the grid is a unit error, not a choice
    with pytest.raises(ValueError):
        st.trapezoid_aulc([0, 10, 30], [1.0, 2.0, 5.0], U=100)
    # a non-monotonic grid is rejected rather than silently sorted
    with pytest.raises(ValueError):
        st.trapezoid_aulc([0, 100, 50], [1.0, 2.0, 3.0])


def test_age_difference_and_delta_p_sign_convention():
    assert st.age_difference(5.0, 4.0) == pytest.approx(1.0)
    assert st.delta_p(1.0, 0.4) == pytest.approx(0.6)
    assert st.delta_p(0.4, 1.0) < 0


# --------------------------------------------------------------------------- #
# 2. identical curves -> zero paired difference
# --------------------------------------------------------------------------- #
def _curves(offset: float = 0.0) -> dict:
    out = {}
    for s in SEEDS:
        for o in ORDERS:
            for p in PROBES:
                for age in AGES:
                    base = 4.0 + offset + (1.0 if age == 20 else 0.0)
                    out[(s, o, p, age)] = (base,) * len(UPDATES)
    return out


def test_identical_curves_give_exactly_zero_paired_difference():
    same = st.paired_difference_from_curves(_curves(), _curves(), resamples=500)
    assert st.is_zero(same["point"])
    assert st.is_zero(same["ci_low"]) and st.is_zero(same["ci_high"])
    assert all(st.is_zero(v) for v in same["per_seed"].values())
    assert all(st.is_zero(v) for v in same["per_pair"].values())


# --------------------------------------------------------------------------- #
# 3. input order permutation invariance
# --------------------------------------------------------------------------- #
def _records_and_rows():
    """A complete 5-seed probe grid: D_R = 1.0, D_C = 0.4 -> delta_P = 0.6 per seed."""
    recs = []
    rows = []
    for s in SEEDS:
        for method, base, late in (("Reservoir", 4.0, 5.0),
                                   ("ReservoirCBPInspired", 4.0, 4.4)):
            for o in ORDERS:
                for p in PROBES:
                    for age in AGES:
                        aulc = late if age == 20 else base
                        recs.append(st.ProbeRecord(seed=s, order=o, method=method, probe_id=p,
                                                   age=age, updates=UPDATES,
                                                   egap=(aulc,) * len(UPDATES),
                                                   main_checkpoint_hash=f"{s}-{method}-{age}"))
                        rows.append({"seed": s, "order": o, "probe": p, "method": method,
                                     "age": age, "aulc": aulc})
    return recs, rows


def test_input_order_permutation_invariance():
    recs, rows = _records_and_rows()
    perm = np.random.default_rng(7).permutation(len(rows))
    shuffled_rows = [rows[int(i)] for i in perm]
    shuffled_recs = [recs[int(i)] for i in perm]

    assert ev.delta_P_by_pair(rows) == ev.delta_P_by_pair(shuffled_rows)
    assert ev.paired_rows(rows) == ev.paired_rows(shuffled_rows)

    t1, t2 = st.ProbeTable(recs), st.ProbeTable(shuffled_recs)
    assert t1.seed_bundles("Reservoir", "ReservoirCBPInspired", PROBES, ORDERS) == \
        t2.seed_bundles("Reservoir", "ReservoirCBPInspired", PROBES, ORDERS)
    b1 = st.paired_seed_bundle_bootstrap(recs, method_a="Reservoir",
                                         method_b="ReservoirCBPInspired",
                                         probes=PROBES, orders=ORDERS, resamples=500)
    b2 = st.paired_seed_bundle_bootstrap(shuffled_recs, method_a="Reservoir",
                                         method_b="ReservoirCBPInspired",
                                         probes=PROBES, orders=ORDERS, resamples=500)
    assert (b1["point"], b1["ci_low"], b1["ci_high"]) == \
        (b2["point"], b2["ci_low"], b2["ci_high"])

    # curve dictionaries must also be order-insensitive
    c = _curves()
    perm_keys = list(c)
    np.random.default_rng(3).shuffle(perm_keys)
    reordered = {k: c[k] for k in perm_keys}
    same = st.paired_difference_from_curves(reordered, _curves(), resamples=200)
    assert st.is_zero(same["point"])


# --------------------------------------------------------------------------- #
# 4. pair-ID mismatch rejection
# --------------------------------------------------------------------------- #
def test_pair_id_mismatch_is_rejected_not_zero_filled():
    a = _curves()
    b = dict(a)
    b.pop((SEEDS[0], "O1", "P1", 20))
    with pytest.raises(st.PairingError):
        st.paired_difference_from_curves(a, b, resamples=10)
    # a missing cell inside one arm of the record grid must also raise
    recs, _rows = _records_and_rows()
    with pytest.raises(st.PairingError):
        st.paired_seed_bundle_bootstrap(recs[:-1], method_a="Reservoir",
                                        method_b="ReservoirCBPInspired",
                                        probes=PROBES, orders=ORDERS, resamples=10)
    # duplicate cells are refused rather than silently overwritten
    with pytest.raises(st.PairingError):
        st.ProbeTable(recs + [recs[0]])
    # a row-based pair set that differs between arms must raise too
    rows = [{"seed": 1, "order": "O1", "probe": "P1", "method": "Reservoir", "age": 0, "aulc": 4.0},
            {"seed": 1, "order": "O1", "probe": "P1", "method": "Reservoir", "age": 20, "aulc": 5.0},
            {"seed": 1, "order": "O1", "probe": "P2", "method": "Reservoir", "age": 0, "aulc": 4.0},
            {"seed": 1, "order": "O1", "probe": "P2", "method": "Reservoir", "age": 20, "aulc": 5.0},
            {"seed": 1, "order": "O1", "probe": "P1", "method": "ReservoirCBPInspired", "age": 0, "aulc": 4.0},
            {"seed": 1, "order": "O1", "probe": "P1", "method": "ReservoirCBPInspired", "age": 20, "aulc": 4.4}]
    with pytest.raises(st.PairingError):
        ev.delta_P_by_pair(rows)


def test_missing_pair_raises_keyerror_for_legacy_callers():
    """The old lenient path raised KeyError; the canonical error must still satisfy it."""
    recs, _rows = _records_and_rows()
    with pytest.raises(KeyError):
        st.ProbeTable(recs).aulc(SEEDS[0], "Reservoir", "O1", "P1", 7)


# --------------------------------------------------------------------------- #
# 5. seed pairing
# --------------------------------------------------------------------------- #
def test_bootstrap_pairs_by_seed_and_never_draws_arms_independently():
    """A seed whose two arms cancel exactly must stay at zero under resampling."""
    recs = []
    for s in SEEDS:
        for o in ORDERS:
            for p in PROBES:
                for age in AGES:
                    # D_R = D_C for every seed -> delta_P = 0 for every seed bundle
                    value = 4.0 + (1.0 if age == 20 else 0.0)
                    for method in ("Reservoir", "ReservoirCBPInspired"):
                        recs.append(st.ProbeRecord(s, o, method, p, age, UPDATES,
                                                   (value,) * len(UPDATES), "h"))
    out = st.paired_seed_bundle_bootstrap(recs, method_a="Reservoir",
                                          method_b="ReservoirCBPInspired",
                                          probes=PROBES, orders=ORDERS, resamples=800)
    assert st.is_zero(out["point"]) and st.is_zero(out["ci_low"]) and st.is_zero(out["ci_high"])
    assert len(out["per_seed"]) == len(SEEDS)

    # and a per-seed effect must be reproduced bundle by bundle
    recs2, _ = _records_and_rows()
    out2 = st.paired_seed_bundle_bootstrap(recs2, method_a="Reservoir",
                                           method_b="ReservoirCBPInspired",
                                           probes=PROBES, orders=ORDERS, resamples=300)
    assert out2["point"] == pytest.approx(0.6)
    assert all(v == pytest.approx(0.6) for v in out2["per_seed"].values())
    assert out2["ci_low"] == pytest.approx(0.6) and out2["ci_high"] == pytest.approx(0.6)


# --------------------------------------------------------------------------- #
# 6. fixed RNG reproducibility
# --------------------------------------------------------------------------- #
def test_fixed_rng_reproduces_the_interval():
    per_seed = {81001: 0.30, 81002: 0.10, 81003: 0.55, 81004: 0.20, 81005: 0.40}
    a = st.bootstrap_seed_bundles(per_seed, resamples=1000, rng_seed=91401)
    b = st.bootstrap_seed_bundles(dict(reversed(list(per_seed.items()))),
                                  resamples=1000, rng_seed=91401)
    assert a["ci_low"] == b["ci_low"] and a["ci_high"] == b["ci_high"]
    assert a["point"] == pytest.approx(b["point"])
    assert a["rng_seed"] == 91401 and a["resamples"] == 1000
    # same seed and same bundle set -> the resample draws are identical element-wise
    assert np.array_equal(a["draws"], b["draws"])
    # a different seed must produce different draws (percentiles can coincide by chance)
    c = st.bootstrap_seed_bundles(per_seed, resamples=1000, rng_seed=91402)
    assert not np.array_equal(a["draws"], c["draws"])
    # repeated calls with the same seed are bit-identical
    d = st.bootstrap_seed_bundles(per_seed, resamples=1000, rng_seed=91401)
    assert np.array_equal(a["draws"], d["draws"])


# --------------------------------------------------------------------------- #
# 7. exactly one implementation
# --------------------------------------------------------------------------- #
def test_no_second_implementation_is_reachable():
    """The duplicate must not come back: evaluate.py may only delegate.

    The statistical block of ``src/evaluate.py`` is located by its own heading and
    checked for the primitives a real second implementation would need.  (The
    rest of the file legitimately builds prediction panels with an RNG, so a
    whole-file text scan would be the wrong check.)
    """
    src_text = pathlib.Path(ev.__file__).read_text(encoding="utf-8")
    marker = "已统一到 src.statistics"
    assert marker in src_text, "the delegation banner is missing from src/evaluate.py"
    stat_block = src_text.split(marker, 1)[1]
    stat_block = stat_block.split("固定预测面板", 1)[0]
    for forbidden in ("np.argsort", "np.percentile", "np.random.default_rng", "np.trapz"):
        assert forbidden not in stat_block, (
            f"the statistical block of src/evaluate.py contains {forbidden!r}; the "
            "implementation must live only in src/statistics.py"
        )
    assert "from . import statistics as _stats" in stat_block
    # both modules expose the same objects for the shared names
    assert ev.trapezoid_aulc is st.trapezoid_aulc
    assert ev.aulc_from_errors is st.aulc_from_errors
    assert ev.curve_summary is st.curve_summary
    assert ev.age_difference is st.age_difference
    assert ev.delta_P is st.delta_p
    assert ev.probe_aulc is st.probe_aulc


def test_probe_runner_uses_the_canonical_aulc():
    from src import probe_runner as pr
    assert pr.aulc_from_errors is st.aulc_from_errors
