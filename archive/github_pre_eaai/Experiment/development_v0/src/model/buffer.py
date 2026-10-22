"""经验回放缓冲：FIFO 与 Reservoir（§7.6）。

公平性约束：
- 相同容量（segment 数，等价字节预算由 seq_len 固定）。
- 回放样本 = 含足够历史的固定长度轨迹片段；重叠片段与缓存计入存储。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class Segment:
    obs: np.ndarray    # (T+1, obs_dim)
    act: np.ndarray    # (T, act_dim)


class _BaseBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.segments: List[Segment] = []

    def __len__(self) -> int:
        return len(self.segments)

    def sample(self, batch_size: int, rng: np.random.Generator) -> List[Segment]:
        idx = rng.integers(0, len(self.segments), size=batch_size) if self.segments else []
        return [self.segments[i] for i in idx]


class FIFOBuffer(_BaseBuffer):
    """固定容量近期窗口：满则丢弃最旧。偏重当前机制。"""

    def add(self, seg: Segment) -> None:
        self.segments.append(seg)
        while len(self.segments) > self.capacity:
            self.segments.pop(0)


class ReservoirBuffer(_BaseBuffer):
    """蓄水池采样：等概率保留长期覆盖（跨任务均匀）。"""

    def __init__(self, capacity: int, seed: int = 0):
        super().__init__(capacity)
        self._rng = np.random.default_rng(seed)
        self._n_seen = 0

    def add(self, seg: Segment) -> None:
        self._n_seen += 1
        if len(self.segments) < self.capacity:
            self.segments.append(seg)
        else:
            j = self._rng.integers(0, self._n_seen)
            if j < self.capacity:
                self.segments[j] = seg


def make_buffer(kind: str, capacity: int, seed: int = 0) -> _BaseBuffer:
    if kind == "fifo":
        return FIFOBuffer(capacity)
    if kind == "reservoir":
        return ReservoirBuffer(capacity, seed=seed)
    if kind == "none":
        return _BaseBuffer(0)  # Sequential 不用回放；不加入无效数组
    raise ValueError(kind)


def to_batch(segs: List[Segment]) -> tuple[np.ndarray, np.ndarray]:
    obs = np.stack([s.obs for s in segs], axis=0)
    act = np.stack([s.act for s in segs], axis=0)
    return obs, act
