"""Arm <-> buffer ownership for the five protocol arms.

The five E4 arms are Frozen / Sequential / Reservoir / DualMemoryInspired /
ReservoirCBPInspired (protocol section 6.1).  ``FIFO`` exists only as
DualMemory's short-term component; it is deliberately not a standalone arm.

Why this file exists: the development chain's per-block budget audit prints one
payload figure per arm, and an arm whose buffer silently does not exist shows up
as a constant zero.  These tests pin the mapping so that cannot happen unnoticed,
and they check the accounting identities the per-arm budget audit relies on
(ledger bytes == recomputed bytes, never over budget).
"""

from __future__ import annotations

import pytest

from src.replay import DualMemory, FIFOBuffer, ReservoirBuffer
from src.rssm import ModelConfig, build_model
from src.train import METHOD_SPECS, METHODS, UPDATING_METHODS, MethodRunner

from util import batch_from, collect_segments

EXPECTED_BUFFER = {
    "Frozen": None,
    "Sequential": None,
    "Reservoir": ReservoirBuffer,
    "DualMemoryInspired": DualMemory,
    "ReservoirCBPInspired": ReservoirBuffer,
}


def _runner(method: str) -> MethodRunner:
    model = build_model(ModelConfig.small(), None, seed=0)
    return MethodRunner(method, model, seed=0)


def test_protocol_arms_are_exactly_the_five_declared_ones():
    assert tuple(METHODS) == ("Frozen", "Sequential", "Reservoir", "DualMemoryInspired",
                              "ReservoirCBPInspired")
    assert tuple(UPDATING_METHODS) == tuple(METHODS[1:])
    assert "FIFO" not in METHODS
    assert METHOD_SPECS["DualMemoryInspired"].n_memory == 16


def test_every_arm_has_the_declared_buffer_kind():
    for method, expected in EXPECTED_BUFFER.items():
        got = _runner(method).memory
        if expected is None:
            assert got is None, f"{method} must not have a training buffer"
        else:
            assert isinstance(got, expected), f"{method} has {type(got).__name__}"


def test_memory_arms_bill_bytes_and_stay_within_budget():
    segs, _stream, _env = collect_segments(order="O1", blocks=1,
                                           transitions_per_block=400, trigger=200, seed=1)
    assert segs
    billed = {}
    for method in UPDATING_METHODS:
        if METHOD_SPECS[method].n_memory == 0:
            continue
        r = _runner(method)
        for seg in segs:
            r.memory.admit(seg)
        assert r.memory.payload_bytes() > 0, f"{method} billed zero bytes"
        assert r.memory.payload_bytes() <= r.memory.capacity_bytes
        assert abs(r.memory.payload_bytes() - r.memory.recompute_payload_bytes()) <= 1
        billed[method] = r.memory.payload_bytes()
    # DualMemory holds two physical copies of a shared 4 MB budget, so it must bill
    # at least as much as the single-copy reservoir for the same admissions.
    assert billed["DualMemoryInspired"] >= billed["Reservoir"]


def test_state_dict_round_trip_for_every_arm_with_memory():
    """Checkpoint -> restore must preserve the full learner state, per arm.

    Regression: ``MethodRunner._memory_state`` assumed a single ``_rng`` on the
    buffer.  DualMemory has none (its resampling RNG lives in the long-term
    sub-buffer), so ``state_dict()`` raised ``AttributeError`` - and the full
    development chain died at its first checkpoint, i.e. only at a scale no unit
    test had reached.
    """
    segs, _stream, _env = collect_segments(order="O1", blocks=1,
                                           transitions_per_block=400, trigger=200, seed=3)
    assert segs
    for method in UPDATING_METHODS:
        if METHOD_SPECS[method].n_memory == 0:
            continue
        model = build_model(ModelConfig.small(), None, seed=0)
        r = MethodRunner(method, model, seed=0)
        for seg in segs:
            r.memory.admit(seg)
        batch = batch_from(segs[:4])
        r.train_step(batch)
        state = r.state_dict()
        assert state["memory"]["kind"]
        restored_model = build_model(ModelConfig.small(), None, seed=0)
        back = MethodRunner.from_state_dict(state, restored_model)
        assert back.state_hash() == r.state_hash(), f"{method} did not round-trip"
        assert back.memory.payload_bytes() == r.memory.payload_bytes()
        assert back.memory.audit().content_hash == r.memory.audit().content_hash


def test_fifo_component_and_reservoir_diverge_once_eviction_starts():
    """Below capacity the two policies hold the same *set*, so they only differ after eviction.

    This is the honest form of the check.  A first version compared the content
    hashes after 400 admissions into a 4 MB budget and failed - correctly: with
    1,967 slots and 400 segments nothing had been evicted, so both caches held
    every segment and the (order-insensitive) content hash matched.  The policies
    only diverge once capacity binds, which is exactly the condition the
    development chain's per-block budget audit has to reach.
    """
    budget = 19 * 2033  # 19 slots: forces eviction quickly on the toy backend
    segs, _stream, _env = collect_segments(order="O1", blocks=1,
                                           transitions_per_block=1800, trigger=900, seed=2)
    assert len(segs) > 19, f"need more segments than slots, got {len(segs)}"
    fifo = FIFOBuffer(budget)
    res = ReservoirBuffer(budget, seed=0)
    for seg in segs:
        fifo.admit(seg)
        res.admit(seg)
    assert fifo.payload_bytes() == res.payload_bytes()
    assert fifo.audit().evictions > 0 and res.audit().evictions > 0
    assert fifo.audit().content_hash != res.audit().content_hash, (
        "after eviction the FIFO and reservoir policies still hold identical caches, "
        "which would make DualMemory's two timescales vacuous"
    )
    """Below capacity the two policies hold the same *set*, so they only differ after eviction.

    This is the honest form of the check.  A first version compared the content
    hashes after 400 admissions into a 4 MB budget and failed - correctly: with
    1,967 slots and 400 segments nothing had been evicted, so both caches held
    every segment and the (order-insensitive) content hash matched.  The policies
    only diverge once capacity binds, which is exactly the condition the
    development chain's per-block budget audit has to reach.
    """
    budget = 19 * 2033  # 19 slots: forces eviction quickly on the toy backend
    segs, _stream, _env = collect_segments(order="O1", blocks=1,
                                           transitions_per_block=1800, trigger=900, seed=2)
    assert len(segs) > 19, f"need more segments than slots, got {len(segs)}"
    fifo = FIFOBuffer(budget)
    res = ReservoirBuffer(budget, seed=0)
    for seg in segs:
        fifo.admit(seg)
        res.admit(seg)
    assert fifo.payload_bytes() == res.payload_bytes()
    assert fifo.audit().evictions > 0 and res.audit().evictions > 0
    assert fifo.audit().content_hash != res.audit().content_hash, (
        "after eviction the FIFO and reservoir policies still hold identical caches, "
        "which would make DualMemory's two timescales vacuous"
    )
