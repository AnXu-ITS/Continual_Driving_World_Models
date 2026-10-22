"""E4 statistics: THE canonical implementation of the probe AULC and the paired bootstrap.

Status of this module
---------------------
This file is the **single** implementation of every statistical quantity E4
reports.  Before the freeze there were two: this module and a second copy inside
:mod:`src.evaluate`.  Both are gone now - :mod:`src.evaluate` keeps only
deprecated names that delegate here, so no formal number can be produced by a
second code path (handoff section 8, and the freeze rule that the analysis
version must not be chosen after seeing results).

Canonical quantities (protocol sections 9.5, 9.6, 11.2)
------------------------------------------------------
``C_{m,k,p} = (1/U) * integral_0^U E(u) du``
    the normalised trapezoidal AULC of a probe ``E_gap`` curve, over the
    pre-declared update points ``u = 0, 50, 100, 250, 500``.
``D_m = C_{m,20} - C_{m,0}``
    the age difference; positive means the older model copes worse.
``delta_P = D_Reservoir - D_ReservoirCBP``
    the main contrast; positive favours the CBP-inspired variant.
``paired seed-bundle bootstrap``
    10,000 resamples, RNG 91401.  The resampling unit is the **whole seed
    bundle**; every order, probe, age and method inside a drawn bundle is kept,
    so the pairing survives.  Orders and probes are equally weighted *within* a
    seed; the 2 probes and the 20 blocks are **not** independent replicates.

Contract enforced here (each property has a test)
-------------------------------------------------
* hand-computable AULC / age difference / delta_P on small built curves;
* identical curves give an exactly zero paired difference;
* permuting the input order cannot change any result (everything is keyed and
  sorted by ID before aggregation);
* a mismatched pair ID set raises :class:`PairingError` instead of filling a
  zero - this is the error that would otherwise turn a missing cell into a
  spurious effect;
* the paired bootstrap keeps seed pairing: the same seed is drawn for both arms;
* a fixed RNG seed reproduces the interval bit for bit.

This is deliberately a different estimator from E3's crossed
seed x provenance-group design; one interpretation must never be reused for the
other (protocol section 11.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

RESAMPLES_DEFAULT = 10_000
RNG_DEFAULT = 91401
PROBE_UPDATES_DEFAULT: Tuple[int, ...] = (0, 50, 100, 250, 500)
PROBE_U: int = 500
PROBE_AGES_DEFAULT: Tuple[int, ...] = (0, 4, 8, 12, 20)
MAIN_AGE = 20
REFERENCE_AGE = 0

#: Tolerance for "exactly zero" comparisons on floats that went through a mean.
ZERO_TOL = 1e-12


class PairingError(ValueError, KeyError):
    """Raised when paired inputs cannot be aligned unambiguously.

    Inherits ``KeyError`` as well as ``ValueError`` on purpose.  A missing or
    mismatched pair is both a bad value and a missing key, and callers that
    already guarded a lookup with ``except KeyError`` must keep working now that
    the single canonical implementation raises one exception type everywhere -
    otherwise the older, lenient code path could look like the safer one.
    """


# --------------------------------------------------------------------------------------
# AULC (protocol section 9.5)
# --------------------------------------------------------------------------------------
def trapezoid_aulc(
    updates: Sequence[float],
    values: Sequence[float],
    normalise: bool = True,
    U: Optional[float] = None,
) -> float:
    """``(1/U) * integral_0^U E(u) du`` by the trapezoid rule.

    ``U`` defaults to the last update point, which is the protocol's ``U = 500``
    whenever the full scoring grid is supplied.  Passing an explicit ``U`` that
    does not match the grid is **rejected** rather than silently rescaling the
    curve: an AULC divided by the wrong horizon is a unit error, not a choice.

    The update grid must be strictly increasing.  The previous E4 copy sorted
    silently, which would have accepted a mis-zipped curve; that behaviour is
    gone.
    """
    u = np.asarray(updates, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if u.shape != v.shape:
        raise ValueError("updates and values must have the same shape")
    if u.size < 2:
        raise ValueError("need >=2 matched points")
    if np.any(np.diff(u) <= 0):
        raise ValueError("update counts must be strictly increasing")
    if U is None:
        horizon = float(u[-1])
    else:
        horizon = float(U)
        if abs(horizon - float(u[-1])) > 1e-9:
            raise ValueError(
                f"U={horizon} does not match the last update point {float(u[-1])}; "
                "the AULC horizon must be the end of the supplied grid"
            )
    if horizon <= 0:
        raise ValueError("U must be positive")
    area = float(np.sum(0.5 * (v[:-1] + v[1:]) * np.diff(u)))
    return area / horizon if normalise else area


def probe_aulc(curve_updates: Sequence[float], curve_egap: Sequence[float]) -> float:
    """``C_{m,k,p}``: limited-budget learning burden over the probe adaptation window."""
    return trapezoid_aulc(curve_updates, curve_egap, normalise=True)


def aulc_from_errors(
    errors: Sequence[float],
    updates: Sequence[int] = PROBE_UPDATES_DEFAULT,
    U: int = PROBE_U,
) -> float:
    """AULC of one probe curve given only its errors at the protocol scoring points."""
    if len(errors) != len(updates):
        raise ValueError(f"errors must have the same length as the scoring grid {tuple(updates)}")
    return trapezoid_aulc(updates, errors, normalise=True, U=U)


def curve_summary(
    errors: Sequence[float],
    updates: Sequence[int] = PROBE_UPDATES_DEFAULT,
    U: int = PROBE_U,
) -> Dict[str, float]:
    """Every curve is reported with ``E(0)``, ``E(U)``, the absolute improvement and the AULC.

    Protocol section 9.5 forbids reading the AULC alone: a curve can have a high
    AULC because it starts high (a harder starting point) or because it learns
    slowly (plasticity loss).  Those are different findings.
    """
    e = np.asarray(errors, dtype=np.float64)
    if e.size < 2:
        raise ValueError("need >=2 points")
    return {
        "E_start": float(e[0]),
        "E_end": float(e[-1]),
        "absolute_improvement": float(e[0] - e[-1]),
        "aulc": aulc_from_errors(e, updates, U),
        "n_points": int(e.size),
    }


def age_difference(c_age_k: float, c_age_0: float) -> float:
    """``D_m = C_{m,age} - C_{m,0}``.  Positive means the older model copes worse."""
    return float(c_age_k) - float(c_age_0)


def delta_p(d_reservoir: float, d_reservoir_cbp: float) -> float:
    """``delta_P = D_R - D_C``.  Positive favours the CBP-inspired variant."""
    return float(d_reservoir) - float(d_reservoir_cbp)


# --------------------------------------------------------------------------------------
# plasticity-curve decomposition (protocol section 9.6)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CurveDecomposition:
    start_error: float
    end_error: float
    absolute_improvement: float
    aulc: float

    @staticmethod
    def from_curve(updates: Sequence[float], egap: Sequence[float]) -> "CurveDecomposition":
        v = np.asarray(egap, dtype=np.float64)
        if v.size < 2:
            raise ValueError("need >=2 points")
        return CurveDecomposition(
            start_error=float(v[0]),
            end_error=float(v[-1]),
            absolute_improvement=float(v[0] - v[-1]),
            aulc=trapezoid_aulc(updates, v),
        )

    def verdict(self) -> str:
        """Protocol section 9.6: never collapse start-point and learning-gain differences."""
        if self.absolute_improvement <= 0:
            return "no_improvement_within_budget"
        return "improved_within_budget"


# --------------------------------------------------------------------------------------
# probe records and the canonical paired aggregation
# --------------------------------------------------------------------------------------
PAIR_KEYS: Tuple[str, ...] = ("seed", "order", "method", "probe", "age")


@dataclass(frozen=True)
class ProbeRecord:
    """One standard-probe adaptation result (protocol section 9.4, handoff section 6.5)."""

    seed: int
    order: str
    method: str
    probe_id: str
    age: int
    updates: Tuple[float, ...]
    egap: Tuple[float, ...]
    main_checkpoint_hash: str = ""

    @property
    def aulc(self) -> float:
        return probe_aulc(self.updates, self.egap)

    def key(self) -> Tuple[int, str, str, str, int]:
        return (int(self.seed), str(self.order), str(self.method), str(self.probe_id), int(self.age))


class ProbeTable:
    """Indexes probe records by ID and exposes the canonical aggregations.

    Duplicate cells and missing cells are both errors: a table that silently
    overwrote a duplicate would let a re-run replace a result.
    """

    def __init__(self, records: Sequence[ProbeRecord]):
        t: Dict[int, Dict[str, Dict[str, Dict[str, Dict[int, float]]]]] = {}
        seen: set = set()
        for r in records:
            key = r.key()
            if key in seen:
                raise PairingError(f"duplicate probe record for {key}")
            seen.add(key)
            (t.setdefault(int(r.seed), {})
              .setdefault(str(r.method), {})
              .setdefault(str(r.order), {})
              .setdefault(str(r.probe_id), {}))[int(r.age)] = r.aulc
        self._t = t
        self.seeds = sorted(t)

    # -- lookup ---------------------------------------------------------- #
    def aulc(self, seed: int, method: str, order: str, probe: str, age: int) -> float:
        try:
            return self._t[int(seed)][str(method)][str(order)][str(probe)][int(age)]
        except KeyError as exc:
            raise PairingError(
                f"missing probe record seed={seed} method={method} order={order!r} "
                f"probe={probe!r} age={age}"
            ) from exc

    def has(self, seed: int, method: str, order: str, probe: str, age: int) -> bool:
        try:
            self.aulc(seed, method, order, probe, age)
        except PairingError:
            return False
        return True

    def ages(self, seed: int, method: str, order: str, probe: str) -> List[int]:
        try:
            return sorted(self._t[int(seed)][str(method)][str(order)][str(probe)])
        except KeyError as exc:
            raise PairingError(
                f"missing probe cell seed={seed} method={method} order={order!r} probe={probe!r}"
            ) from exc

    # -- paired quantities ----------------------------------------------- #
    def d_m(self, seed: int, method: str, order: str, probe: str,
            age: int = MAIN_AGE, ref_age: int = REFERENCE_AGE) -> float:
        """``D_m`` for one ``(seed, method, order, probe)`` cell."""
        return age_difference(
            self.aulc(seed, method, order, probe, age),
            self.aulc(seed, method, order, probe, ref_age),
        )

    def require_grid(self, seeds: Iterable[int], methods: Iterable[str],
                     orders: Iterable[str], probes: Iterable[str],
                     ages: Sequence[int] = PROBE_AGES_DEFAULT) -> None:
        """Fail closed unless every requested ``(seed, method, order, probe, age)`` exists."""
        missing = []
        for s in seeds:
            for m in methods:
                for o in orders:
                    for p in probes:
                        for a in ages:
                            if not self.has(s, m, o, p, a):
                                missing.append((int(s), str(m), str(o), str(p), int(a)))
        if missing:
            shown = ", ".join(str(x) for x in missing[:5])
            raise PairingError(
                f"{len(missing)} probe cells are missing (e.g. {shown}); paired inputs "
                "must be complete and a missing cell must never be filled with zero"
            )

    def seed_delta_p(self, seed: int, method_a: str, method_b: str,
                     probes: Sequence[str], orders: Sequence[str],
                     age: int = MAIN_AGE, ref_age: int = REFERENCE_AGE) -> float:
        """``delta_P`` for one seed: orders and probes equally weighted within the seed."""
        per_probe = []
        for p in probes:
            per_order = [
                self.d_m(seed, method_a, o, p, age, ref_age)
                - self.d_m(seed, method_b, o, p, age, ref_age)
                for o in orders
            ]
            per_probe.append(float(np.mean(per_order)))
        return float(np.mean(per_probe))

    def seed_bundles(self, method_a: str, method_b: str, probes: Sequence[str],
                     orders: Sequence[str], age: int = MAIN_AGE,
                     ref_age: int = REFERENCE_AGE) -> Dict[int, float]:
        """``{seed: delta_P}`` - one number per seed bundle, ready for resampling."""
        return {
            int(s): self.seed_delta_p(s, method_a, method_b, probes, orders, age, ref_age)
            for s in self.seeds
        }


# --------------------------------------------------------------------------------------
# canonical paired seed-bundle bootstrap (protocol section 11.2)
# --------------------------------------------------------------------------------------
def bootstrap_seed_bundles(
    per_seed: Mapping[int, float],
    resamples: int = RESAMPLES_DEFAULT,
    rng_seed: int = RNG_DEFAULT,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Resample whole seed bundles and return the point estimate and percentile interval.

    This is the only resampling procedure E4 uses.  It is defined on
    ``{seed: value}``, so a caller cannot accidentally resample probes, blocks or
    individual origins instead of seed bundles.
    """
    seeds = sorted(int(s) for s in per_seed)
    if not seeds:
        raise PairingError("no seed bundles supplied")
    if int(resamples) <= 0:
        raise ValueError("resamples must be positive")
    vals = np.asarray([float(per_seed[s]) for s in seeds], dtype=np.float64)
    rng = np.random.default_rng(int(rng_seed))
    idx = rng.integers(0, len(seeds), size=(int(resamples), len(seeds)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "point": float(vals.mean()),
        "point_estimate": float(vals.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "per_seed": {int(s): float(v) for s, v in zip(seeds, vals)},
        "per_bundle": {int(s): float(v) for s, v in zip(seeds, vals)},
        "seeds": [int(s) for s in seeds],
        "n_seeds": len(seeds),
        "n_bundles": len(seeds),
        "n_bundles_resampled": len(seeds),
        "resamples": int(resamples),
        "rng_seed": int(rng_seed),
        "rng": int(rng_seed),
        "alpha": float(alpha),
        "method": "paired_seed_bundle",
        #: Per-resample means.  Exposed so a caller can prove reproducibility by
        #: comparing the draws themselves rather than their percentiles, which
        #: can coincide across different RNG seeds by chance.
        "draws": means.astype(np.float64),
    }


def paired_seed_bundle_bootstrap(
    records: Sequence[ProbeRecord],
    *,
    method_a: str,
    method_b: str,
    probes: Sequence[str],
    orders: Sequence[str],
    resamples: int = RESAMPLES_DEFAULT,
    rng_seed: int = RNG_DEFAULT,
    alpha: float = 0.05,
    age: int = MAIN_AGE,
    ref_age: int = REFERENCE_AGE,
) -> Dict[str, object]:
    """``delta_P = D_A - D_B`` with the canonical paired seed-bundle bootstrap.

    Requires a complete grid for both arms: every ``(seed, order, probe, age)``
    cell must be present.  The two arms are compared inside the same seed, so
    the seed is the pairing unit and also the resampling unit.
    """
    table = ProbeTable(records)
    if not table.seeds:
        raise PairingError("no probe records")
    table.require_grid(table.seeds, (method_a, method_b), orders, probes)
    per_seed = table.seed_bundles(method_a, method_b, probes, orders, age, ref_age)
    out = bootstrap_seed_bundles(per_seed, resamples=resamples, rng_seed=rng_seed, alpha=alpha)
    out.update(
        {
            "method_a": method_a,
            "method_b": method_b,
            "probes": list(probes),
            "orders": list(orders),
            "age": int(age),
            "reference_age": int(ref_age),
        }
    )
    return out


def paired_difference_from_curves(
    curves_a: Mapping[Tuple, Sequence[float]],
    curves_b: Mapping[Tuple, Sequence[float]],
    updates: Sequence[float] = PROBE_UPDATES_DEFAULT,
    resamples: int = RESAMPLES_DEFAULT,
    rng_seed: int = RNG_DEFAULT,
    key_fields: Sequence[str] = ("seed", "order", "probe", "age"),
    seed_field: str = "seed",
) -> Dict[str, object]:
    """Paired difference of two *curve* dictionaries, keyed by ID tuples.

    This is the general entry point used by the contract tests: it is defined on
    keys rather than on records, it rejects a mismatched key set, and it reduces
    to exactly zero when the two arms hold identical curves.

    ``curves_a[key]`` and ``curves_b[key]`` are the ``E_gap`` values at
    ``updates``; the key must contain every field named in ``key_fields``.
    """
    if set(curves_a) != set(curves_b):
        missing = sorted(set(curves_a) ^ set(curves_b))
        raise PairingError(
            f"pair-ID mismatch: {len(missing)} keys present in only one arm "
            f"(e.g. {missing[:3]}); paired inputs must be complete"
        )
    if not curves_a:
        raise PairingError("no paired curves supplied")
    index = {name: pos for pos, name in enumerate(key_fields)}
    for required in ("seed", "order", "probe", "age"):
        if required not in index:
            raise PairingError(f"key_fields must contain {required!r}")
    per_pair: Dict[Tuple, float] = {}
    for key in curves_a:
        a = probe_aulc(updates, curves_a[key])
        b = probe_aulc(updates, curves_b[key])
        per_pair[key] = a - b
    by_seed: Dict[int, List[float]] = {}
    for key, value in per_pair.items():
        by_seed.setdefault(int(key[index[seed_field]]), []).append(float(value))
    per_seed = {s: float(np.mean(v)) for s, v in by_seed.items()}
    out = bootstrap_seed_bundles(per_seed, resamples=resamples, rng_seed=rng_seed)
    out["per_pair"] = {key: float(v) for key, v in per_pair.items()}
    return out


# --------------------------------------------------------------------------------------
# retention (protocol section 8.4)
# --------------------------------------------------------------------------------------
def retention_drop(final_error: float, first_learned_error: float) -> float:
    """``F^E = E_{m,k,d} - E_{m,tau(d),d}``.  Positive means historical degradation."""
    return float(final_error) - float(first_learned_error)


def historical_mean(mechanism_errors: Mapping[str, float], seen: Sequence[str]) -> float:
    """Equal-weight mean over mechanisms the model has ALREADY seen (protocol section 8.4).

    Unseen mechanisms are forward generalisation, never "forgetting"; including
    them in an early-block average would be wrong.
    """
    vals = []
    for d in seen:
        if d not in mechanism_errors:
            raise PairingError(f"mechanism {d!r} missing from the error table")
        vals.append(float(mechanism_errors[d]))
    if not vals:
        raise PairingError("no seen mechanisms supplied")
    return float(np.mean(vals))


def is_zero(value: float, tol: float = ZERO_TOL) -> bool:
    """``True`` when a paired difference is exactly zero up to float noise."""
    return abs(float(value)) <= float(tol)


# --------------------------------------------------------------------------------------
# self-checks (handoff section 8)
# --------------------------------------------------------------------------------------
def _selftest() -> None:
    # hand-computable AULC: constant 4.0 over [0,500] -> 4.0
    assert abs(probe_aulc([0, 50, 100, 250, 500], [4, 4, 4, 4, 4]) - 4.0) < 1e-12
    # linear ramp 0 -> 2 over [0,1] -> mean 1
    assert abs(trapezoid_aulc([0, 1], [0, 2]) - 1.0) < 1e-12
    # hand-computable hybrid
    got = probe_aulc([0, 100, 300, 500], [10, 8, 4, 2])
    # segment areas: 100*(10+8)/2=900 ; 200*(8+4)/2=1200 ; 200*(4+2)/2=600 => 2700/500=5.4
    assert abs(got - 5.4) < 1e-12, got
    print("  hand-computable AULC values                     OK")

    assert abs(age_difference(5.0, 3.0) - 2.0) < 1e-12
    assert abs(delta_p(2.0, 1.0) - 1.0) < 1e-12
    print("  D_m and delta_P arithmetic                      OK")

    dec = CurveDecomposition.from_curve([0, 50, 100, 250, 500], [6, 5, 4, 3, 2])
    assert dec.start_error == 6 and dec.end_error == 2
    assert abs(dec.absolute_improvement - 4.0) < 1e-12
    print("  start/end/improvement decomposition             OK")

    # build a grid where delta_P is exactly 1.0 per seed for every order/probe
    recs = []
    for seed in (1, 2, 3):
        for order in ("O1", "O2"):
            for probe in ("P1", "P2"):
                for method, base in (("R", 4.0), ("C", 4.0)):
                    for age in PROBE_AGES_DEFAULT:
                        off = 1.0 if (method == "R" and age == 20) else 0.0
                        recs.append(ProbeRecord(seed, order, method, probe, age,
                                                (0, 50, 100, 250, 500), (base + off,) * 5,
                                                f"h{seed}"))
    res = paired_seed_bundle_bootstrap(recs, method_a="R", method_b="C",
                                       probes=["P1", "P2"], orders=["O1", "O2"],
                                       resamples=300)
    assert abs(res["point"] - 1.0) < 1e-12, res
    assert abs(res["ci_low"] - 1.0) < 1e-12 and abs(res["ci_high"] - 1.0) < 1e-12
    print("  hand-computable delta_P = +1.0 reproduced      OK")

    # same method against itself is exactly zero
    res0 = paired_seed_bundle_bootstrap(recs, method_a="R", method_b="R",
                                        probes=["P1", "P2"], orders=["O1", "O2"],
                                        resamples=100)
    assert is_zero(res0["point"])
    print("  same-method contrast is exactly zero           OK")

    # shuffling records must not change the result
    res_shuf = paired_seed_bundle_bootstrap(recs[::-1], method_a="R", method_b="C",
                                            probes=["P1", "P2"], orders=["O1", "O2"],
                                            resamples=300)
    assert abs(res_shuf["point"] - res["point"]) < 1e-12
    assert abs(res_shuf["ci_low"] - res["ci_low"]) < 1e-12
    assert abs(res_shuf["ci_high"] - res["ci_high"]) < 1e-12
    print("  record shuffle does not change results         OK")

    # missing age must raise
    try:
        paired_seed_bundle_bootstrap(recs[:-1], method_a="R", method_b="C",
                                     probes=["P1", "P2"], orders=["O1", "O2"],
                                     resamples=10)
    except PairingError as exc:
        print(f"  missing probe cell raises explicitly           OK ({str(exc)[:44]}...)")
    else:
        raise AssertionError("missing probe cell did not raise")

    # pair-ID mismatch must raise
    curves_a = {(1, "O1", "P1", 0): (4.0,) * 5, (1, "O1", "P1", 20): (4.0,) * 5}
    curves_b = {(1, "O1", "P1", 0): (4.0,) * 5}
    try:
        paired_difference_from_curves(curves_a, curves_b, resamples=10)
    except PairingError as exc:
        print(f"  pair-ID mismatch raises explicitly             OK ({str(exc)[:44]}...)")
    else:
        raise AssertionError("pair-ID mismatch did not raise")

    # identical curves give exactly zero
    same = paired_difference_from_curves(curves_a, dict(curves_a), resamples=50)
    assert is_zero(same["point"]), same
    assert is_zero(same["ci_low"]) and is_zero(same["ci_high"])
    print("  identical curves -> zero paired difference     OK")

    # orders and probes equally weighted within a seed
    recs2 = []
    for seed in (1,):
        for order in ("O1", "O2"):
            for probe in ("P1", "P2"):
                for method in ("R", "C"):
                    for age in PROBE_AGES_DEFAULT:
                        e = 0.0
                        if age == 20:
                            e = 2.0 if (method == "R" and order == "O1") else 0.0
                        recs2.append(ProbeRecord(seed, order, method, probe, age,
                                                 (0, 50, 100, 250, 500), (4.0 + e,) * 5, "h"))
    t = ProbeTable(recs2)
    v = t.seed_delta_p(1, "R", "C", ["P1", "P2"], ["O1", "O2"])
    assert abs(v - 1.0) < 1e-12, v  # mean(2.0, 0.0) = 1.0, not 2.0
    print("  orders/probes equally weighted within a seed    OK")

    # fixed RNG reproduces bit for bit
    b1 = bootstrap_seed_bundles({1: 0.1, 2: 0.2, 3: 0.3}, resamples=200, rng_seed=91401)
    b2 = bootstrap_seed_bundles({1: 0.1, 2: 0.2, 3: 0.3}, resamples=200, rng_seed=91401)
    assert b1["ci_low"] == b2["ci_low"] and b1["ci_high"] == b2["ci_high"]
    print("  fixed RNG reproduces the interval exactly      OK")

    assert abs(retention_drop(3.0, 2.0) - 1.0) < 1e-12
    assert abs(historical_mean({"A": 1.0, "B": 3.0}, ["A", "B"]) - 2.0) < 1e-12
    print("  retention helpers                               OK")


if __name__ == "__main__":
    print("E4 statistics self-check (canonical implementation)")
    _selftest()
    print("ALL E4 STATISTICS CHECKS PASSED")
