"""经验回放缓冲：FIFO 与 Reservoir（§7.6）。

公平性约束（修复）：
- FIFO 与 Reservoir 共享**同一字节预算**（不是 segment 计数），容量约束真实生效。
- 回放样本 = 含足够历史的固定长度轨迹片段；重叠片段与缓存计入存储。
- 每个缓冲维护完整审计账本：stream 位置、唯一/插入片段数、槽位、字节、淘汰/替换/拒绝、
  年龄分布、审计侧来源阶段分布、内容 hash。来源阶段标签只进审计日志，不进学习器或维护规则。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Segment:
    obs: np.ndarray    # (T+1, obs_dim)
    act: np.ndarray    # (T, act_dim)
    valid: Optional[np.ndarray] = None
    episode_id: str = ""
    origin_step: int = 0

    def __post_init__(self):
        if self.valid is None:
            self.valid = np.ones(len(self.act), dtype=np.bool_)
        self.valid = np.asarray(self.valid, dtype=np.bool_)
        if self.valid.shape != (len(self.act),) or len(self.obs) != len(self.act) + 1:
            raise ValueError("Invalid segment shape")
        if not self.valid.any() or np.any(np.diff(self.valid.astype(int)) > 0):
            raise ValueError("Mask must be a nonempty valid prefix followed by padding")

    def nbytes(self) -> int:
        return int(self.obs.nbytes) + int(self.act.nbytes) + int(self.valid.nbytes)

    def content_key(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.obs).tobytes())
        h.update(np.ascontiguousarray(self.act).tobytes())
        h.update(self.valid.tobytes())
        return h.hexdigest()


@dataclass
class BufferAudit:
    """缓冲审计账本（只读；不参与学习/维护规则）。"""
    stream_position: int = 0
    unique_segments_seen: int = 0
    inserted_segments: int = 0
    buffer_slots: int = 0
    buffer_payload_bytes: int = 0
    buffer_total_estimate_bytes: int = 0
    capacity_bytes: int = 0
    evictions: int = 0
    replacements: int = 0
    admissions_rejected: int = 0
    first_eviction_at: Optional[int] = None
    first_replacement_at: Optional[int] = None
    segment_ages: List[int] = field(default_factory=list)
    segment_age_distribution: Dict[str, int] = field(default_factory=dict)
    source_phase_distribution: Dict[str, int] = field(default_factory=dict)
    replay_draw_source_counts: Dict[str, int] = field(default_factory=dict)
    buffer_content_hash: str = ""

    def to_dict(self) -> dict:
        return {
            "stream_position": self.stream_position,
            "unique_segments_seen": self.unique_segments_seen,
            "inserted_segments": self.inserted_segments,
            "buffer_slots": self.buffer_slots,
            "buffer_payload_bytes": self.buffer_payload_bytes,
            "buffer_total_estimate_bytes": self.buffer_total_estimate_bytes,
            "capacity_bytes": self.capacity_bytes,
            "evictions": self.evictions,
            "replacements": self.replacements,
            "admissions_rejected": self.admissions_rejected,
            "first_eviction_at": self.first_eviction_at,
            "first_replacement_at": self.first_replacement_at,
            "segment_ages": self.segment_ages,
            "segment_age_distribution": self.segment_age_distribution,
            "source_phase_distribution": self.source_phase_distribution,
            "replay_draw_source_counts": self.replay_draw_source_counts,
            "buffer_content_hash": self.buffer_content_hash,
        }


class _BaseBuffer:
    def __init__(self, capacity_bytes: int):
        self.capacity_bytes = int(capacity_bytes)
        self.segments: List[Segment] = []
        self._pos: List[int] = []                    # 每个成员的插入 stream_position
        self._phases: List[Optional[str]] = []       # 审计侧来源阶段标签（不进学习器）
        self._n_seen = 0                             # 已处理 segment 总数
        self._seen_keys: set = set()
        self._evictions = 0
        self._replacements = 0
        self._rejected = 0
        self._first_eviction_at: Optional[int] = None
        self._first_replacement_at: Optional[int] = None
        self._draw_phase_counts: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.segments)

    def _payload_bytes(self) -> int:
        return sum(s.nbytes() for s in self.segments)

    def _content_hash(self) -> str:
        h = hashlib.sha256()
        for s in self.segments:
            h.update(s.content_key().encode("ascii"))
        return h.hexdigest()

    def _register(self, seg: Segment, phase: Optional[str]) -> str:
        if seg.nbytes() > self.capacity_bytes:
            raise ValueError("Replay budget cannot hold one segment including mask")
        self._n_seen += 1
        key = seg.content_key()
        self._seen_keys.add(key)
        return key

    def sample(self, batch_size: int, rng: np.random.Generator) -> List[Segment]:
        idx = rng.integers(0, len(self.segments), size=batch_size) if self.segments else []
        drawn = [self.segments[i] for i in idx]
        for i in idx:
            ph = self._phases[i]
            if ph is not None:
                self._draw_phase_counts[ph] = self._draw_phase_counts.get(ph, 0) + 1
        return drawn

    def audit(self, current_phase: Optional[str] = None) -> BufferAudit:
        ages = [max(0, self._n_seen - p) for p in self._pos]
        age_hist: Dict[str, int] = {}
        for a in ages:
            bucket = _age_bucket(a)
            age_hist[bucket] = age_hist.get(bucket, 0) + 1
        phase_hist: Dict[str, int] = {}
        for ph in self._phases:
            if ph is not None:
                phase_hist[ph] = phase_hist.get(ph, 0) + 1
        payload = self._payload_bytes()
        return BufferAudit(
            stream_position=self._n_seen,
            unique_segments_seen=len(self._seen_keys),
            inserted_segments=len(self.segments),
            buffer_slots=len(self.segments),
            buffer_payload_bytes=payload,
            buffer_total_estimate_bytes=payload + len(self.segments) * _PER_SEG_OVERHEAD,
            capacity_bytes=self.capacity_bytes,
            evictions=self._evictions,
            replacements=self._replacements,
            admissions_rejected=self._rejected,
            first_eviction_at=self._first_eviction_at,
            first_replacement_at=self._first_replacement_at,
            segment_ages=ages,
            segment_age_distribution=age_hist,
            source_phase_distribution=phase_hist,
            replay_draw_source_counts=dict(self._draw_phase_counts),
            buffer_content_hash=self._content_hash(),
        )


_PER_SEG_OVERHEAD = 64  # Python 对象 + 元数据每片段估计（仅审计估算，不参与维护规则）


def _age_bucket(age: int) -> str:
    for lo, hi in ((0, 0), (1, 10), (11, 100), (101, 1000), (1001, 10_000), (10_001, 10**9)):
        if lo <= age <= hi:
            return f"{lo}-{hi}"
    return ">1e9"


class FIFOBuffer(_BaseBuffer):
    """固定字节预算近期窗口：满则丢最旧。偏重当前机制。"""

    def add(self, seg: Segment, phase: Optional[str] = None) -> None:
        self._register(seg, phase)
        self.segments.append(seg)
        self._pos.append(self._n_seen)
        self._phases.append(phase)
        while len(self.segments) > 0 and self._payload_bytes() > self.capacity_bytes:
            self.segments.pop(0)
            self._pos.pop(0)
            self._phases.pop(0)
            self._evictions += 1
            if self._first_eviction_at is None:
                self._first_eviction_at = self._n_seen


class ReservoirBuffer(_BaseBuffer):
    """同字节预算蓄水池采样：等概率保留长期覆盖（跨任务均匀）。"""

    def __init__(self, capacity_bytes: int, seed: int = 0):
        super().__init__(capacity_bytes)
        self._rng = np.random.default_rng(seed)
        self._n_slots: Optional[int] = None

    def add(self, seg: Segment, phase: Optional[str] = None) -> None:
        if self._n_slots is None:
            self._segment_bytes = seg.nbytes()
            self._n_slots = self.capacity_bytes // seg.nbytes()
        if seg.nbytes() != self._segment_bytes:
            raise ValueError("Byte-budget reservoir requires equal-size segments")
        self._register(seg, phase)
        n = self._n_seen
        if len(self.segments) < self._n_slots:
            self.segments.append(seg)
            self._pos.append(n)
            self._phases.append(phase)
        else:
            j = int(self._rng.integers(0, n))
            if j < self._n_slots:
                self.segments[j] = seg
                self._pos[j] = n
                self._phases[j] = phase
                self._replacements += 1
                if self._first_replacement_at is None:
                    self._first_replacement_at = n
            else:
                self._rejected += 1


def make_buffer(kind: str, capacity_bytes: int, seed: int = 0) -> _BaseBuffer:
    if kind == "fifo":
        return FIFOBuffer(capacity_bytes)
    if kind == "reservoir":
        return ReservoirBuffer(capacity_bytes, seed=seed)
    if kind == "none":
        return _BaseBuffer(0)  # Sequential 不用回放；不加入无效数组
    raise ValueError(kind)


def to_batch(segs: List[Segment]) -> tuple[np.ndarray, np.ndarray]:
    obs = np.stack([s.obs for s in segs], axis=0)
    act = np.stack([s.act for s in segs], axis=0)
    return obs, act


def to_masked_batch(segs: List[Segment]):
    obs, act = to_batch(segs)
    return obs, act, np.stack([s.valid for s in segs])
