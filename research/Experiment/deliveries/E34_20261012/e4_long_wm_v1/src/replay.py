"""E4 有界回放：Reservoir / FIFO / DualMemory，全部按**真实数组载荷字节**计费。

协议 §7.1（E4-LONG-WM-DESIGN-v1.0）
----------------------------------
默认总预算 `B = 4,000,000 bytes` 指 replay **数组载荷**，不是每种 buffer 各 4 MB，
也不是整个进程内存 4 MB。每槽载荷（**由代码从真实 nbytes 计算，不硬编码**）：

    obs        [51, 8] float32      1,632 B
    actions    [50, 1] float32        200 B
    valid_obs  [51]    bool            51 B
    valid_step [50]    bool            50 B
    terminated [50]    bool            50 B
    truncated  [50]    bool            50 B
    ------------------------------------------
    每槽 array_payload                    2,033 B   →  4 MB ≈ 1,967 槽

短轨迹 padding 同样计费。元数据（episode_id / arrival index / cutoff 标志）与审计附加字节
另列，不计入 2,033 B 的载荷口径，但会在 `audit()` 里单独报告。

DualMemory（协议 §6.3）
----------------------
`B_short = 0.25 B`（近期 FIFO）、`B_long = 0.75 B`（长期 Reservoir），各自独立预算，
合计不超过 B。一个片段可以同时进入两库，**重复副本占双份字节**：本实现在第二个库里保存
数组的物理副本，因此"双份计费"是真实内存事实，而不是只记一笔账。

语义约束
--------
- `seen_count` 只在片段**首次被接纳**时 +1；重复抽样、checkpoint 恢复、模型切换都不再计数
  （去重键 = `(episode_id, first_arrival_index)`）。
- 空库 warm-up 时按预先规定回退到当前包，并记录回退次数；任务/机制边界**不重置** buffer。
- 训练 API 只能通过本模块的 buffer/packet 取数；不存在从磁盘归档恢复已淘汰历史的入口。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# 片段固定形状（协议 §4.3：每片段最多 50 个转移、含 51 个状态）
SEG_TRANSITIONS: int = 50
SEG_STATES: int = SEG_TRANSITIONS + 1     # 51
OBS_DIM: int = 8
ACT_DIM: int = 1
HISTORY_STEPS: int = 10                   # burn-in 上限

DEFAULT_REPLAY_BYTES: int = 4_000_000
DEFAULT_SHORT_FRACTION: float = 0.25
DEFAULT_LONG_FRACTION: float = 0.75


# --------------------------------------------------------------------------- #
# 片段
# --------------------------------------------------------------------------- #
@dataclass
class Segment:
    """episode 内、无跨 reset 拼接的定长片段（不足长度用 padding + mask 保留）。"""

    obs: np.ndarray            # (51, 8) float32
    actions: np.ndarray        # (50, 1) float32
    valid_obs: np.ndarray      # (51,) bool
    valid_step: np.ndarray     # (50,) bool
    terminated: np.ndarray     # (50,) bool
    truncated: np.ndarray      # (50,) bool
    # ---- 元数据（不计入 array payload，另列）----
    episode_id: int = -1
    first_arrival_index: int = -1
    collector_cutoff: bool = False     # 审计：该片段尾部由 block 预算截断关闭
    reason_last: str = "running"

    def __post_init__(self) -> None:
        self.obs = np.ascontiguousarray(self.obs, dtype=np.float32)
        self.actions = np.ascontiguousarray(self.actions, dtype=np.float32)
        self.valid_obs = np.ascontiguousarray(self.valid_obs, dtype=np.bool_)
        self.valid_step = np.ascontiguousarray(self.valid_step, dtype=np.bool_)
        self.terminated = np.ascontiguousarray(self.terminated, dtype=np.bool_)
        self.truncated = np.ascontiguousarray(self.truncated, dtype=np.bool_)
        if self.obs.shape != (SEG_STATES, OBS_DIM):
            raise ValueError(f"obs 形状必须是 {(SEG_STATES, OBS_DIM)}，收到 {self.obs.shape}")
        if self.actions.shape != (SEG_TRANSITIONS, ACT_DIM):
            raise ValueError(f"actions 形状必须是 {(SEG_TRANSITIONS, ACT_DIM)}，收到 {self.actions.shape}")
        for name in ("valid_obs", "valid_step", "terminated", "truncated"):
            got = getattr(self, name).shape
            want = (SEG_STATES,) if name == "valid_obs" else (SEG_TRANSITIONS,)
            if got != want:
                raise ValueError(f"{name} 形状必须是 {want}，收到 {got}")
        if not self.valid_step.any():
            raise ValueError("片段必须至少含 1 个有效转移")
        if np.any(np.diff(self.valid_step.astype(int)) > 0):
            raise ValueError("valid_step 必须是'有效前缀 + padding'，不得中间出现空洞")
        if np.any(self.valid_obs[1:] & ~self.valid_step):
            raise ValueError("valid_obs[1:] 必须被 valid_step 覆盖（不得出现无转移的状态）")
        if np.any(self.valid_step & ~self.valid_obs[:-1]):
            raise ValueError("valid_step 的起点状态必须有效")

    # ---- 字节 ----
    def array_nbytes(self) -> int:
        """真实数组载荷字节（协议 §7.1 口径）。"""
        return int(self.obs.nbytes + self.actions.nbytes + self.valid_obs.nbytes
                   + self.valid_step.nbytes + self.terminated.nbytes + self.truncated.nbytes)

    def nbytes(self) -> int:
        return self.array_nbytes()

    @staticmethod
    def payload_breakdown() -> Dict[str, int]:
        """由真实 dtype/shape 计算每槽载荷（不硬编码 2033）。"""
        return {
            "obs": int(np.zeros((SEG_STATES, OBS_DIM), dtype=np.float32).nbytes),
            "actions": int(np.zeros((SEG_TRANSITIONS, ACT_DIM), dtype=np.float32).nbytes),
            "valid_obs": int(np.zeros((SEG_STATES,), dtype=np.bool_).nbytes),
            "valid_step": int(np.zeros((SEG_TRANSITIONS,), dtype=np.bool_).nbytes),
            "terminated": int(np.zeros((SEG_TRANSITIONS,), dtype=np.bool_).nbytes),
            "truncated": int(np.zeros((SEG_TRANSITIONS,), dtype=np.bool_).nbytes),
        }

    @staticmethod
    def slot_bytes() -> int:
        return int(sum(Segment.payload_breakdown().values()))

    @staticmethod
    def slots_for_budget(budget_bytes: int) -> int:
        return int(budget_bytes) // int(Segment.slot_bytes())

    # ---- 语义 ----
    @property
    def n_valid_steps(self) -> int:
        return int(self.valid_step.sum())

    @property
    def n_valid_obs(self) -> int:
        return int(self.valid_obs.sum())

    def burn_in(self) -> int:
        """burn-in 步数 = min(HISTORY_STEPS, L-1)，保证至少 1 个有效转移。"""
        return int(min(HISTORY_STEPS, max(0, self.n_valid_steps - 1)))

    def scored_mask(self) -> np.ndarray:
        """参与损失的转移 mask：有效转移且已过 burn-in。"""
        b = self.burn_in()
        m = self.valid_step.copy()
        m[:b] = False
        return m

    def admission_key(self) -> Tuple[int, int]:
        return (int(self.episode_id), int(self.first_arrival_index))

    def content_key(self) -> str:
        h = hashlib.sha256()
        h.update(self.obs.tobytes())
        h.update(self.actions.tobytes())
        h.update(self.valid_obs.tobytes())
        h.update(self.valid_step.tobytes())
        h.update(self.terminated.tobytes())
        h.update(self.truncated.tobytes())
        return h.hexdigest()

    def copy(self) -> "Segment":
        """物理副本（DualMemory 双份计费要求真实复制）。"""
        return Segment(obs=self.obs.copy(), actions=self.actions.copy(),
                       valid_obs=self.valid_obs.copy(), valid_step=self.valid_step.copy(),
                       terminated=self.terminated.copy(), truncated=self.truncated.copy(),
                       episode_id=self.episode_id, first_arrival_index=self.first_arrival_index,
                       collector_cutoff=self.collector_cutoff, reason_last=self.reason_last)


def segments_to_batch(segs: Sequence[Segment]) -> Dict[str, np.ndarray]:
    """堆叠成训练 batch（B, 51/50, ...）。"""
    if not segs:
        raise ValueError("空 batch")
    return {
        "obs": np.stack([s.obs for s in segs], axis=0),
        "actions": np.stack([s.actions for s in segs], axis=0),
        "valid_obs": np.stack([s.valid_obs for s in segs], axis=0),
        "valid_step": np.stack([s.valid_step for s in segs], axis=0),
        "terminated": np.stack([s.terminated for s in segs], axis=0),
        "truncated": np.stack([s.truncated for s in segs], axis=0),
    }


# --------------------------------------------------------------------------- #
# 缓冲
# --------------------------------------------------------------------------- #
@dataclass
class BufferAudit:
    kind: str = ""
    capacity_bytes: int = 0
    slots: int = 0
    capacity_slots: int = 0
    payload_bytes: int = 0
    unique_segments_seen: int = 0
    admissions: int = 0
    duplicates_rejected: int = 0
    evictions: int = 0
    replacements: int = 0
    oversized_rejected: int = 0
    first_eviction_at: Optional[int] = None
    first_replacement_at: Optional[int] = None
    source_tag_counts: Dict[str, int] = field(default_factory=dict)
    draw_tag_counts: Dict[str, int] = field(default_factory=dict)
    content_hash: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class _BaseReplay:
    """共同账本：字节预算、首次接纳计数、去重、来源标签（只审计）。"""

    kind = "base"
    accepts_duplicate_copies = False

    def __init__(self, capacity_bytes: int, seed: int = 0, name: str = ""):
        self.capacity_bytes = int(capacity_bytes)
        self.name = name or self.kind
        self.segments: List[Segment] = []
        self._tags: List[Optional[str]] = []
        self._seen_keys: set = set()
        self._n_seen = 0                 # 唯一片段接纳计数（= seen_count）
        self._admissions = 0
        self._duplicates_rejected = 0
        self._evictions = 0
        self._replacements = 0
        self._oversized = 0
        self._first_eviction_at: Optional[int] = None
        self._first_replacement_at: Optional[int] = None
        self._source_tag_counts: Dict[str, int] = {}
        self._draw_tag_counts: Dict[str, int] = {}
        self._payload = 0                # 增量维护的真实数组载荷字节

    # ---- 基础 ----
    def __len__(self) -> int:
        return len(self.segments)

    def payload_bytes(self) -> int:
        return int(self._payload)

    def recompute_payload_bytes(self) -> int:
        return int(sum(s.array_nbytes() for s in self.segments))

    def capacity_slots(self) -> int:
        return Segment.slots_for_budget(self.capacity_bytes)

    def _register(self, seg: Segment, tag: Optional[str]) -> bool:
        """返回 True 表示这是**首次**接纳（seen_count +1）。"""
        if seg.array_nbytes() > self.capacity_bytes:
            self._oversized += 1
            raise ValueError(f"单片段 {seg.array_nbytes()} B 超过预算 {self.capacity_bytes} B")
        key = seg.admission_key()
        first = key not in self._seen_keys
        if first:
            self._seen_keys.add(key)
            self._n_seen += 1
        self._admissions += 1
        if tag is not None:
            self._source_tag_counts[tag] = self._source_tag_counts.get(tag, 0) + 1
        return first

    def _note_draws(self, idx: Sequence[int]) -> None:
        for i in idx:
            if i < len(self._tags):
                t = self._tags[i]
                if t is not None:
                    self._draw_tag_counts[t] = self._draw_tag_counts.get(t, 0) + 1

    def admit(self, seg: Segment, tag: Optional[str] = None) -> bool:
        raise NotImplementedError

    def sample(self, n: int, rng: np.random.Generator) -> List[Segment]:
        """有放回取样（两库未满但非空时也用放回，协议 §6.3）。"""
        if not self.segments:
            return []
        idx = rng.integers(0, len(self.segments), size=int(n))
        self._note_draws(idx)
        return [self.segments[int(i)] for i in idx]

    def clear(self) -> None:
        self.segments = []
        self._tags = []
        self._payload = 0

    def audit(self) -> BufferAudit:
        h = hashlib.sha256()
        for s in self.segments:
            h.update(s.content_key().encode("ascii"))
        return BufferAudit(
            kind=self.kind, capacity_bytes=self.capacity_bytes, slots=len(self.segments),
            capacity_slots=self.capacity_slots(), payload_bytes=self.payload_bytes(),
            unique_segments_seen=self._n_seen, admissions=self._admissions,
            duplicates_rejected=self._duplicates_rejected, evictions=self._evictions,
            replacements=self._replacements, oversized_rejected=self._oversized,
            first_eviction_at=self._first_eviction_at,
            first_replacement_at=self._first_replacement_at,
            source_tag_counts=dict(self._source_tag_counts),
            draw_tag_counts=dict(self._draw_tag_counts),
            content_hash=h.hexdigest(),
        )

    def assert_within_budget(self) -> None:
        if self.payload_bytes() > self.capacity_bytes:
            raise AssertionError(
                f"{self.name}: payload {self.payload_bytes()} B > budget {self.capacity_bytes} B")


class ReservoirBuffer(_BaseReplay):
    """等长计费的均匀 reservoir：等概率保留长期覆盖（协议 §6.2）。"""

    kind = "reservoir"

    def __init__(self, capacity_bytes: int, seed: int = 0, rng: Optional[np.random.Generator] = None,
                 name: str = "reservoir"):
        super().__init__(capacity_bytes, seed=seed, name=name)
        self._rng = rng if rng is not None else np.random.default_rng(int(seed))

    def admit(self, seg: Segment, tag: Optional[str] = None) -> bool:
        first = self._register(seg, tag)
        if not first:
            self._duplicates_rejected += 1
            return False
        n_slots = self.capacity_slots()
        n = self._n_seen                      # 首次接纳序号（从 1 开始）
        if len(self.segments) < n_slots:
            self.segments.append(seg)
            self._tags.append(tag)
            self._payload += seg.array_nbytes()
            return True
        j = int(self._rng.integers(0, n))
        if j < n_slots:
            self._payload += seg.array_nbytes() - self.segments[j].array_nbytes()
            self.segments[j] = seg
            self._tags[j] = tag
            self._replacements += 1
            if self._first_replacement_at is None:
                self._first_replacement_at = n
        else:
            self._evictions += 1
            if self._first_eviction_at is None:
                self._first_eviction_at = n
        self.assert_within_budget()
        return True


class FIFOBuffer(_BaseReplay):
    """固定字节预算的近期窗口：满则丢最旧（协议 §6.3 近期库）。"""

    kind = "fifo"

    def admit(self, seg: Segment, tag: Optional[str] = None) -> bool:
        first = self._register(seg, tag)
        if not first:
            self._duplicates_rejected += 1
            return False
        self.segments.append(seg)
        self._tags.append(tag)
        self._payload += seg.array_nbytes()
        while self.segments and self._payload > self.capacity_bytes:
            old = self.segments.pop(0)
            self._tags.pop(0)
            self._payload -= old.array_nbytes()
            self._evictions += 1
            if self._first_eviction_at is None:
                self._first_eviction_at = self._n_seen
        self.assert_within_budget()
        return True


class DualMemory(_BaseReplay):
    """双时间尺度记忆：近期 FIFO（0.25B）+ 长期 Reservoir（0.75B）。

    两库各自独立计费，合计 ≤ B；同一片段可同时进入两库，第二份是**物理副本**（双份计费）。
    """

    kind = "dual"
    accepts_duplicate_copies = True

    def __init__(self, capacity_bytes: int, short_fraction: float = DEFAULT_SHORT_FRACTION,
                 long_fraction: float = DEFAULT_LONG_FRACTION, seed: int = 0,
                 rng: Optional[np.random.Generator] = None):
        super().__init__(capacity_bytes, seed=seed, name="dual")
        if abs(short_fraction + long_fraction - 1.0) > 1e-9:
            raise ValueError("short_fraction + long_fraction 必须为 1")
        self.short_fraction = float(short_fraction)
        self.long_fraction = float(long_fraction)
        self.short_bytes = int(round(capacity_bytes * short_fraction))
        self.long_bytes = int(capacity_bytes) - self.short_bytes
        rs = None if rng is None else np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        self.short = FIFOBuffer(self.short_bytes, name="dual_short")
        self.long = ReservoirBuffer(self.long_bytes, seed=seed + 1, rng=rs, name="dual_long")

    def __len__(self) -> int:
        return len(self.short) + len(self.long)

    def payload_bytes(self) -> int:
        return self.short.payload_bytes() + self.long.payload_bytes()

    def recompute_payload_bytes(self) -> int:
        """真实载荷重算（含两库各自的副本），用于与增量账本对拍。

        ``_BaseReplay`` 的实现按 ``self.segments`` 求和，而 DualMemory 没有这个字段
        （内容分布在 short/long 两个子库中），所以必须显式覆盖；否则重算会静默返回 0，
        使"账本 vs 重算"的对拍永远通过。
        """
        return int(self.short.recompute_payload_bytes() + self.long.recompute_payload_bytes())

    def admit(self, seg: Segment, tag: Optional[str] = None) -> bool:
        first = self._register(seg, tag)          # 审计/去重只在这里记一次
        if not first:
            self._duplicates_rejected += 1
            return False
        # 长期库：占副本（真实复制）
        self.long.admit(seg.copy(), tag=tag)
        # 近期库：占另一个副本（与 long 的副本也不同对象）
        self.short.admit(seg.copy(), tag=tag)
        self.assert_within_budget()
        return True

    def sample(self, n: int, rng: np.random.Generator) -> List[Segment]:
        raise RuntimeError("DualMemory 需按 (n_short, n_long) 取样，见 sample_split()")

    def sample_split(self, n_short: int, n_long: int, rng: np.random.Generator):
        """返回 (segs, meta)；空库按协议规定的回退上报。"""
        meta = {"short_requested": int(n_short), "long_requested": int(n_long),
                "short_drawn": 0, "long_drawn": 0, "short_fallback_to_long": 0,
                "long_fallback_to_short": 0, "fallback_to_current": 0}
        if len(self.short) == 0 and len(self.long) == 0:
            meta["fallback_to_current"] = int(n_short + n_long)
            return [], meta
        s = self.short.sample(n_short, rng) if len(self.short) else []
        meta["short_drawn"] = len(s)
        if len(s) < n_short:
            need = n_short - len(s)
            extra = self.long.sample(need, rng) if len(self.long) else []
            meta["short_fallback_to_long"] = len(extra)
            meta["fallback_to_current"] += need - len(extra)
            s = s + extra
        l = self.long.sample(n_long, rng) if len(self.long) else []
        meta["long_drawn"] = len(l)
        if len(l) < n_long:
            need = n_long - len(l)
            extra = self.short.sample(need, rng) if len(self.short) else []
            meta["long_fallback_to_short"] = len(extra)
            meta["fallback_to_current"] += need - len(extra)
            l = l + extra
        return s + l, meta

    def audit(self) -> BufferAudit:
        a = super().audit()
        a.kind = "dual"
        a.payload_bytes = self.payload_bytes()
        a.slots = len(self.short) + len(self.long)
        a.evictions = self.short._evictions + self.long._evictions
        a.replacements = self.long._replacements
        a.first_eviction_at = self.short._first_eviction_at
        a.first_replacement_at = self.long._first_replacement_at
        a.source_tag_counts = _merge_counts(self.short._source_tag_counts, self.long._source_tag_counts)
        a.draw_tag_counts = _merge_counts(self.short._draw_tag_counts, self.long._draw_tag_counts)
        return a

    def sub_audits(self) -> Dict[str, dict]:
        return {"short": self.short.audit().to_dict(), "long": self.long.audit().to_dict()}


def _merge_counts(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out


def make_replay(kind: str, capacity_bytes: int = DEFAULT_REPLAY_BYTES, seed: int = 0,
                short_fraction: float = DEFAULT_SHORT_FRACTION,
                long_fraction: float = DEFAULT_LONG_FRACTION):
    if kind in ("reservoir", "R", "C"):
        return ReservoirBuffer(capacity_bytes, seed=seed)
    if kind == "fifo":
        return FIFOBuffer(capacity_bytes)
    if kind in ("dual", "D"):
        return DualMemory(capacity_bytes, short_fraction, long_fraction, seed=seed)
    if kind in ("none", "S", "F"):
        return None
    raise ValueError(f"未知回放类型 {kind!r}")


if __name__ == "__main__":  # pragma: no cover
    import json
    bd = Segment.payload_breakdown()
    slot = Segment.slot_bytes()
    print(json.dumps({"payload_breakdown_bytes": bd, "slot_bytes": slot,
                      "slots_for_4MB": Segment.slots_for_budget(DEFAULT_REPLAY_BYTES)}, indent=2))
