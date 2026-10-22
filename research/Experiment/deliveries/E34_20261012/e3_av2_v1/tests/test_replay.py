"""Replay cache: real bytes, refusal, first-acceptance counting, eviction."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.config import default_tensor_spec
from src.dataset import Sample
from src.replay import (
    ReplayBudgetError,
    ReplayBuffer,
    ReplayLayoutError,
    select_minibatch,
)


def _sample(scenario_id: str, city: str = "PIT", fill: float = 0.0, spec=None) -> Sample:
    spec = spec or default_tensor_spec()
    tensors = spec.empty_slot()
    tensors["actor_states"][:] = fill
    tensors["actor_valid"][0, :50] = True
    return Sample(
        tensors=tensors,
        meta={
            "scenario_id": scenario_id,
            "city_name": city,
            "provenance_group_id": f"g-{city}",
            "focal_track_id": "focal",
            "raw_path": r"C:\secret\raw\scenario.parquet",
        },
    )


@pytest.fixture()
def spec():
    return default_tensor_spec()


def test_slot_size_and_capacity_come_from_real_buffers(spec):
    buf = ReplayBuffer(100_000_000, "fifo", spec)
    assert buf.slot_bytes == spec.slot_nbytes() == 88_064
    assert buf.capacity == 1_135
    assert buf.capacity_bytes == 100_000_000


def test_buffer_refuses_a_budget_smaller_than_one_slot(spec):
    with pytest.raises(ReplayBudgetError):
        ReplayBuffer(spec.slot_nbytes() - 1, "fifo", spec)


def test_buffer_refuses_a_sample_with_a_different_layout(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 4, "fifo", spec)
    bigger = default_tensor_spec(map_polylines=128)
    with pytest.raises(ReplayLayoutError):
        buf.add(_sample("x", spec=bigger))


def test_fifo_evicts_the_oldest_and_keeps_the_budget(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 2, "fifo", spec)
    assert buf.capacity == 2
    buf.add(_sample("a"))
    buf.add(_sample("b"))
    result = buf.add(_sample("c"))
    assert result.replaced and result.evicted_scenario_id == "a"
    assert buf.scenario_ids() == ["b", "c"]
    assert buf.billed_bytes <= buf.capacity_bytes
    assert buf.evictions == 1


def test_evicted_content_is_unrecoverable(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 1, "fifo", spec)
    buf.add(_sample("a", fill=1.0))
    buf.add(_sample("b", fill=2.0))
    assert "a" not in buf
    with pytest.raises(KeyError):
        buf.get("a")
    assert "a" not in buf.scenario_ids()
    # No stored slot carries a filesystem path back to the raw archive.
    for slot in buf.slots():
        assert "raw_path" not in slot.meta
    serialized = json.dumps(buf.state_dict(), default=str)
    assert "secret" not in serialized


def test_reservoir_counts_only_the_first_acceptance(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 2, "reservoir", spec, seed=0)
    first = buf.add(_sample("a"))
    again = buf.add(_sample("a"))
    assert first.accepted and first.counted
    assert not again.accepted and not again.counted
    assert buf.seen_count == 1
    assert buf.duplicate_offers == 1
    buf.add(_sample("b"))
    assert buf.seen_count == 2


def test_restore_does_not_recount(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 3, "fifo", spec, seed=3)
    for name in ("a", "b", "c"):
        buf.add(_sample(name))
    state = buf.state_dict()
    seen_before = buf.seen_count

    restored = ReplayBuffer(spec.slot_nbytes() * 3, "fifo", spec, seed=99)
    restored.load_state_dict(state)
    assert restored.seen_count == seen_before
    assert restored.scenario_ids() == buf.scenario_ids()
    assert restored.content_hash() == buf.content_hash()

    reoffer = restored.add(_sample("a"))
    assert not reoffer.counted
    assert restored.seen_count == seen_before

    # A scenario that was counted before and later evicted is still not re-counted.
    buf.add(_sample("d"))  # evicts "a"
    assert "a" not in buf
    assert buf.seen_count == seen_before + 1
    again = buf.add(_sample("a"))
    assert again.accepted and not again.counted
    assert buf.seen_count == seen_before + 1


def test_reservoir_keeps_a_bounded_uniform_sample(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 5, "reservoir", spec, seed=7)
    for i in range(200):
        buf.add(_sample(f"s{i:03d}"))
    assert len(buf) == 5
    assert buf.seen_count == 200
    assert len(set(buf.scenario_ids())) == 5
    # Algorithm R replaces slot j only when j <= k, so the number of
    # replacements is far below the number of arrivals.
    assert 0 < buf.evictions < 195
    assert buf.evicted_ids
    assert all(sid in {f"s{i:03d}" for i in range(200)} for sid in buf.evicted_ids)


def test_fifo_keeps_arrival_order_so_the_next_victim_is_the_next_oldest(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 2, "fifo", spec)
    for name in ("a", "b", "c", "d"):
        buf.add(_sample(name))
    assert buf.scenario_ids() == ["c", "d"]
    assert buf.evicted_ids == ["a", "b"]


def test_minibatch_is_built_from_complete_scenarios(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 4, "fifo", spec)
    current = [ _sample(f"c{i}", city="MIA") for i in range(6) ]
    for i in range(4):
        buf.add(_sample(f"b{i}", city="PIT"))
    rng = np.random.default_rng(0)
    picks = select_minibatch(current, buf, 8, 4, 4, rng)
    assert len(picks) == 8
    sources = [p.meta["source"] for p in picks]
    assert sources.count("current") == 4 and sources.count("buffer") == 4
    assert buf.source_counts == {"current": 4, "buffer": 4}
    for pick in picks:
        assert pick.tensors["actor_states"].shape == (24, 110, 6)


def test_minibatch_rejects_an_unbalanced_composition(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 2, "fifo", spec)
    buf.add(_sample("a"))
    with pytest.raises(ValueError):
        select_minibatch([_sample("c")], buf, 8, 8, 8, np.random.default_rng(0))


def test_audit_reports_evictions_cities_and_hash(spec):
    buf = ReplayBuffer(spec.slot_nbytes() * 2, "fifo", spec)
    buf.add(_sample("a", city="PIT"))
    buf.add(_sample("b", city="MIA"))
    buf.add(_sample("c", city="ATX"))
    audit = buf.audit()
    assert audit["evictions"] == 1
    assert audit["n_slots"] == 2
    assert audit["billed_bytes"] == 2 * spec.slot_nbytes()
    assert audit["city_counts"] == {"MIA": 1, "ATX": 1}
    assert len(audit["content_hash"]) == 64
