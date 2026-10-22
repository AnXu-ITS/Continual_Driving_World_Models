"""Regression tests for two real defects found in the causal stream accounting.

Bug 1 - terminal data loss
    When a block budget is not a multiple of the update-trigger interval, the final
    partial buffer was never flushed into a packet, so already-released segments were
    silently dropped (e.g. 10 of 12 segments reached packets).

Bug 2 - cutoff mis-attribution
    `flush(cutoff=True)` flagged `_last_seg_ref` unconditionally. When the cutoff step
    filled a segment exactly, that segment was emitted normally and the flag landed on
    the WRONG segment: a normal full segment got marked as a cutoff while the segment
    actually containing the cutoff step was left unmarked.
"""
from __future__ import annotations

import pytest

from src.stream import CausalStream, sequence_for
from src.sumo_env import make_env

# block budgets and trigger intervals, chosen to include budgets that are NOT multiples
# of the trigger interval (the condition that exposed bug 1)
CONFIGS = [(50, 50), (150, 25), (200, 50), (75, 25), (120, 50), (97, 37), (333, 111)]


def _consume(tp: int, upt: int, blocks: int = 3, seed: int = 1):
    sched = sequence_for("O1")[:blocks]
    env = make_env("toy", regime=sched[0])
    try:
        st = CausalStream(env, sched, transitions_per_block=tp,
                          updates_trigger_every=upt, seed=seed, strict_budget=True)
        segs = []
        n_packets = 0
        for it in st:
            if it.packet is not None:
                segs.extend(it.packet.segments)
                n_packets += 1
                it.packet.expire()
        return segs, st.audit.to_dict(), n_packets
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass


@pytest.mark.parametrize("tp,upt", CONFIGS)
def test_every_released_segment_reaches_a_packet(tp, upt):
    """Bug 1 regression: no silently dropped segments at end of stream."""
    segs, audit, _ = _consume(tp, upt)
    assert len(segs) == audit["n_segments"], (
        f"block={tp} trigger={upt}: {len(segs)} segments reached packets but "
        f"{audit['n_segments']} were released")


@pytest.mark.parametrize("tp,upt", CONFIGS)
def test_every_cutoff_is_attributed_to_exactly_one_segment(tp, upt):
    """Bug 2 regression: cutoffs are not double-counted nor attached to full segments."""
    segs, audit, _ = _consume(tp, upt)
    flagged = [s for s in segs if s.collector_cutoff]
    assert len(flagged) == audit["n_cutoffs"], (
        f"block={tp} trigger={upt}: {len(flagged)} flagged segments vs "
        f"{audit['n_cutoffs']} cutoff events")
    assert len(flagged) == audit["n_segments_with_cutoff"]


@pytest.mark.parametrize("tp,upt", CONFIGS)
def test_cutoff_segments_are_truncated_not_terminated(tp, upt):
    """A block-budget cutoff is a collection truncation, never a task failure."""
    segs, _, _ = _consume(tp, upt)
    for s in segs:
        if not s.collector_cutoff:
            continue
        k = s.n_valid_steps
        assert bool(s.truncated[k - 1]), "cutoff step must be truncated"
        assert not bool(s.terminated[k - 1]), "cutoff must not be a terminal"
        assert "cutoff" in s.reason_last


@pytest.mark.parametrize("tp,upt", CONFIGS)
def test_no_normal_full_segment_is_flagged_as_cutoff(tp, upt):
    """Bug 2 core assertion: a full 50-step segment that ended mid-episode is normal."""
    segs, _, _ = _consume(tp, upt)
    for s in segs:
        if s.n_valid_steps == 50 and s.collector_cutoff:
            # a full segment may legitimately carry a cutoff ONLY if its very last step
            # is the cutoff step, which is marked by reason/truncation
            assert "cutoff" in s.reason_last, (
                "a full segment is flagged as cutoff but its last step is not a cutoff")


def test_final_partial_packet_is_marked():
    """The terminal flush marks itself so it is not counted as a standard window."""
    sched = sequence_for("O1")[:2]
    env = make_env("toy", regime=sched[0])
    try:
        st = CausalStream(env, sched, transitions_per_block=120,
                          updates_trigger_every=50, seed=1, strict_budget=True)
        partial = []
        for it in st:
            if it.packet is not None:
                if getattr(it.packet, "is_final_partial", False):
                    partial.append(it.packet.packet_index)
                it.packet.expire()
        assert partial, "expected a terminal partial packet for block=120 trigger=50"
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass


def test_formal_scale_ratio_is_exact():
    """At the formal ratio (20 triggers per block) no partial packet should appear."""
    sched = sequence_for("O1")[:1]
    env = make_env("toy", regime=sched[0])
    try:
        st = CausalStream(env, sched, transitions_per_block=200,
                          updates_trigger_every=10, seed=1, strict_budget=True)
        partials = 0
        for it in st:
            if it.packet is not None:
                if getattr(it.packet, "is_final_partial", False):
                    partials += 1
                it.packet.expire()
        # 200 / 10 = 20 exact triggers, so the stream ends exactly on a packet boundary
        assert partials == 0
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
