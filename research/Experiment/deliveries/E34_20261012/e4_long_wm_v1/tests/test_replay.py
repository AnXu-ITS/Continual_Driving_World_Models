"""回放：字节预算、双库双份计费、seen_count、packet 不是无界历史。"""
from __future__ import annotations

import numpy as np
import pytest

from src.replay import (DEFAULT_REPLAY_BYTES, DualMemory, FIFOBuffer, ReservoirBuffer, Segment,
                        segments_to_batch)
from src.stream import Packet

from util import collect_segments


def test_slot_bytes_computed_from_real_arrays():
    bd = Segment.payload_breakdown()
    assert bd == {"obs": 51 * 8 * 4, "actions": 50 * 1 * 4, "valid_obs": 51,
                  "valid_step": 50, "terminated": 50, "truncated": 50}
    assert Segment.slot_bytes() == 2033
    assert Segment.slots_for_budget(DEFAULT_REPLAY_BYTES) == 1967
    segs, _, _ = collect_segments(transitions_per_block=200, trigger=200, blocks=1)
    assert all(s.array_nbytes() == Segment.slot_bytes() for s in segs)


def test_reservoir_dedupes_and_counts_first_admissions_only():
    segs, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    buf = ReservoirBuffer(100_000, seed=0)
    for s in segs:
        assert buf.admit(s) is True
    n = buf._n_seen
    for s in segs:                     # 重复接纳同一片段不得增加 seen_count
        assert buf.admit(s) is False
    assert buf._n_seen == n
    a = buf.audit()
    assert a.duplicates_rejected == len(segs)
    assert a.payload_bytes <= a.capacity_bytes


def test_fifo_evicts_oldest_and_respects_bytes():
    segs, _, _ = collect_segments(transitions_per_block=600, trigger=200, blocks=1)
    cap = Segment.slot_bytes() * 4
    buf = FIFOBuffer(cap)
    for s in segs:
        buf.admit(s)
    assert buf.payload_bytes() <= cap
    assert len(buf) == 4
    assert buf.audit().evictions >= 1
    # 保留的是最后接纳的 4 个
    assert [s.admission_key() for s in buf.segments] == [s.admission_key() for s in segs[-4:]]


def test_dual_memory_budget_and_duplicate_charging():
    segs, _, _ = collect_segments(transitions_per_block=800, trigger=200, blocks=1)
    B = 200_000
    dm = DualMemory(B, 0.25, 0.75, seed=0)
    assert dm.short_bytes == 50_000 and dm.long_bytes == 150_000
    assert dm.short_bytes + dm.long_bytes == B
    for s in segs:
        dm.admit(s)
    assert dm.payload_bytes() <= B
    assert dm.short.payload_bytes() <= dm.short_bytes
    assert dm.long.payload_bytes() <= dm.long_bytes
    # 同一 admission_key 同时存在于两库 → 双份字节，且是**物理副本**（不是同一对象）
    keys_short = {s.admission_key(): s for s in dm.short.segments}
    keys_long = {s.admission_key(): s for s in dm.long.segments}
    both = set(keys_short) & set(keys_long)
    assert both, "开发规模下应有片段同时存在于两库"
    k = sorted(both)[0]
    assert keys_short[k] is not keys_long[k]
    assert keys_short[k].obs is not keys_long[k].obs
    assert not np.shares_memory(keys_short[k].obs, keys_long[k].obs)
    n_dup = len(both)
    assert dm.payload_bytes() == dm.short.payload_bytes() + dm.long.payload_bytes()
    assert dm.payload_bytes() >= n_dup * Segment.slot_bytes() * 2
    a = dm.audit()
    assert a.payload_bytes == dm.payload_bytes()
    assert a.slots == len(dm.short) + len(dm.long)


def test_dual_memory_sample_split_falls_back_to_current_when_empty():
    dm = DualMemory(20_000, seed=0)
    rng = np.random.default_rng(0)
    segs, meta = dm.sample_split(8, 8, rng)
    assert segs == [] and meta["fallback_to_current"] == 16
    segs2, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    for s in segs2:
        dm.admit(s)
    drawn, meta2 = dm.sample_split(8, 8, rng)
    assert len(drawn) == 16
    assert meta2["fallback_to_current"] == 0


def test_current_packet_never_becomes_unbounded_history():
    segs, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    pkt = Packet(packet_index=0, first_arrival_index=0, last_arrival_index=400, n_arrivals=400,
                 segments=list(segs), block_indices=[0])
    buf = ReservoirBuffer(10_000, seed=0)
    admitted = pkt.admit_all(buf)
    assert admitted == len(segs)
    pkt.expire()
    assert len(pkt) == 0 and pkt.expired
    with pytest.raises(RuntimeError):
        pkt.admit_all(buf)
    with pytest.raises(RuntimeError):
        pkt.draw_current(4, np.random.default_rng(0))
    # 记忆只持有被接纳片段，不持有 packet
    assert not hasattr(buf, "packet")
    assert len(buf) == len(segs[:buf.capacity_slots()])


def test_segment_rejects_invalid_masks():
    obs = np.zeros((51, 8), dtype=np.float32)
    act = np.zeros((50, 1), dtype=np.float32)
    good = Segment(obs=obs, actions=act, valid_obs=np.ones(51, bool),
                   valid_step=np.ones(50, bool), terminated=np.zeros(50, bool),
                   truncated=np.zeros(50, bool))
    assert good.n_valid_steps == 50 and good.burn_in() == 10
    # 全部 padding
    with pytest.raises(ValueError):
        Segment(obs=obs, actions=act, valid_obs=np.zeros(51, bool),
                valid_step=np.zeros(50, bool), terminated=np.zeros(50, bool),
                truncated=np.zeros(50, bool))
    # 中间空洞
    vs = np.zeros(50, bool)
    vs[:10] = True
    vs[20] = True
    with pytest.raises(ValueError):
        Segment(obs=obs, actions=act, valid_obs=np.ones(51, bool), valid_step=vs,
                terminated=np.zeros(50, bool), truncated=np.zeros(50, bool))


def test_short_tail_keeps_burnin_and_scores_at_least_one_step():
    segs, _, _ = collect_segments(transitions_per_block=400, trigger=200, blocks=1)
    shorts = [s for s in segs if s.n_valid_steps < 50]
    assert shorts, "开发流应产生不足 50 转移的短尾片段"
    for s in shorts:
        assert s.burn_in() == min(10, s.n_valid_steps - 1)
        assert int(s.scored_mask().sum()) == max(1, s.n_valid_steps - s.burn_in())
        batch = segments_to_batch([s])
        assert batch["obs"].shape == (1, 51, 8)
        assert int(batch["valid_step"].sum()) == s.n_valid_steps
