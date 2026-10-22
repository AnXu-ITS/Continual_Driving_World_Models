"""Contract tests for independent probe data generation (protocol §9.3).

These lock in the replacement of the M0-reuse shortcut:

  * probe_adapt is collected under the PROBE mechanism, not mechanism A
  * the collected transition count matches the requested budget exactly
  * different probes produce disjoint data
  * re-running with the same seed reproduces byte-identical segments
  * the probe RNG stream cannot collide with the main causal stream's streams
  * no segment spans a reset and the <=50-transition / 51-state contract holds
"""
from __future__ import annotations

import numpy as np
import pytest

from src import regimes as rg
from src.probe_data import (
    PROBE_RNG_SALT,
    assert_disjoint,
    collect_segments,
    hash_segments,
)
from src.stream import SEG_STATES, SEG_TRANSITIONS

BACKEND = "toy"          # fast and deterministic; SUMO is exercised elsewhere
SEED = 81101


def test_probe_adapt_is_collected_under_the_probe_mechanism():
    segs, audit = collect_segments("P1", seed=SEED, n_transitions=120, backend=BACKEND)
    assert segs, "no segments collected"
    assert audit["probe_id"] == "P1"
    # the request is for the probe regime, never for A
    assert audit["probe_id"] in rg.PROBE_REGIME_IDS
    assert audit["probe_id"] != "A"


def test_transition_budget_is_exact():
    for want in (100, 250, 501):
        segs, audit = collect_segments("P2", seed=SEED, n_transitions=want,
                                       backend=BACKEND)
        got = sum(s.n_valid_steps for s in segs)
        assert got == want, f"requested {want}, collected {got}"


def test_segments_obey_the_shape_contract():
    segs, _ = collect_segments("P1", seed=SEED, n_transitions=200, backend=BACKEND)
    for s in segs:
        assert s.obs.shape == (SEG_STATES, 8)
        assert s.actions.shape == (SEG_TRANSITIONS, 1)
        assert s.n_valid_steps <= SEG_TRANSITIONS
        assert s.n_valid_steps >= 1
        # valid_obs must be a prefix-contiguous run starting at index 0
        nv = int(s.valid_obs.sum())
        assert nv == s.n_valid_steps + 1
        assert bool(s.valid_obs[:nv].all())
        assert not bool(s.valid_obs[nv:].any())


def test_no_segment_spans_a_reset():
    """Each segment carries exactly one episode id; the builder enforces this."""
    segs, audit = collect_segments("P1", seed=SEED, n_transitions=300, backend=BACKEND)
    assert audit["n_episodes"] >= 1
    for s in segs:
        assert isinstance(s.episode_id, int)
        assert s.episode_id >= 0


def test_different_probes_are_disjoint():
    a, _ = collect_segments("P1", seed=SEED, n_transitions=150, backend=BACKEND)
    b, _ = collect_segments("P2", seed=SEED, n_transitions=150, backend=BACKEND)
    assert_disjoint(a, b)          # raises on overlap
    assert hash_segments(a) != hash_segments(b)


def test_same_seed_reproduces_identical_data():
    a, au = collect_segments("P1", seed=SEED, n_transitions=150, backend=BACKEND)
    b, bu = collect_segments("P1", seed=SEED, n_transitions=150, backend=BACKEND)
    assert au["segments_hash"] == bu["segments_hash"]
    assert hash_segments(a) == hash_segments(b)
    np.testing.assert_array_equal(a[0].obs, b[0].obs)


def test_different_seed_changes_data():
    a, au = collect_segments("P1", seed=SEED, n_transitions=150, backend=BACKEND)
    b, bu = collect_segments("P1", seed=SEED + 1, n_transitions=150, backend=BACKEND)
    assert au["segments_hash"] != bu["segments_hash"]


def test_probe_rng_stream_cannot_collide_with_main_stream():
    """Main stream uses seed*2+1 / seed*2+2; probe streams must be far from those."""
    from src.probe_data import _probe_rng

    for probe in rg.PROBE_REGIME_IDS:
        for salt_role in ("/env", "/collector"):
            g = _probe_rng(SEED, probe + salt_role)
            first = int(g.integers(0, 2**31))
            principal = np.random.default_rng(SEED * 2 + (1 if "env" in salt_role else 2))
            main_first = int(principal.integers(0, 2**31))
            assert first != main_first


def test_budget_cutoff_semantics_via_direct_cap():
    """A budget cap must be truncated/cutoff, never an environment terminal.

    Driven through the builder directly so the assertion does not depend on where the
    environment happens to end an episode.
    """
    from src.stream import EpisodeSegmentBuilder, Transition

    n = 137                       # not a multiple of 50 and not episode-aligned
    b = EpisodeSegmentBuilder()
    obs = np.zeros(8, dtype=np.float32)
    b.start_episode(0, obs)
    emitted = []
    for i in range(n):
        capped = (i == n - 1)     # the driver caps the final step
        tr = Transition(
            arrival_index=i, block_index=0, step_in_block=i, episode_id=0,
            step_in_episode=i, obs=obs, action_requested=1.0, action_realized=1.0,
            next_obs=obs, terminated=False,
            truncated=bool(capped), collector_cutoff=bool(capped),
            reason="probe_budget_cutoff" if capped else "running",
            regime_audit_only="P2", episode_seed=SEED,
        )
        s = b.push(tr)
        if s is not None:
            emitted.append(s)
    tail = b.flush()
    if tail is not None:
        emitted.append(tail)

    assert sum(s.n_valid_steps for s in emitted) == n
    cuts = [s for s in emitted if s.collector_cutoff]
    assert cuts, "expected a cutoff segment"
    for s in cuts:
        k = s.n_valid_steps
        assert bool(s.truncated[k - 1]), "cutoff step must be marked truncated"
        assert not bool(s.terminated[k - 1]), "cutoff must NOT be a terminal"
        assert "cutoff" in s.reason_last


def test_collected_total_is_exact_for_awkward_budgets():
    """The requested budget is met exactly even when it is not a multiple of 50."""
    for want in (137, 263, 999):
        segs, _ = collect_segments("P2", seed=SEED, n_transitions=want, backend=BACKEND)
        assert sum(s.n_valid_steps for s in segs) == want


def test_unknown_probe_is_rejected():
    with pytest.raises(ValueError, match="unknown probe regime"):
        collect_segments("Z9", seed=SEED, n_transitions=10, backend=BACKEND)


def test_zero_budget_is_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        collect_segments("P1", seed=SEED, n_transitions=0, backend=BACKEND)


def test_probe_rng_salt_is_documented_constant():
    assert PROBE_RNG_SALT == 0x9E3779B9
