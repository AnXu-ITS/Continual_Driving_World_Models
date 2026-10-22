"""Bounded, byte-budgeted replay with FIFO and Reservoir semantics.

Protocol sections 6 and 7.  Three properties are load-bearing and are enforced
here rather than by convention:

1. **Real byte accounting.**  Capacity is ``budget // slot_nbytes`` where
   ``slot_nbytes`` is summed from the actual ``numpy`` buffers of a slot
   (:meth:`src.config.TensorSpec.slot_nbytes`), never a literal.  A sample whose
   real size differs from the declared layout is refused, because the slot count
   would silently change (protocol section 7.1).
2. **Arrival counting.**  The Reservoir ``seen_count`` increases only when a
   scenario is *first* accepted into the cache.  Re-offering a scenario that is
   already live, re-sampling it for a minibatch, or restoring a checkpoint must
   not count again (protocol sections 6 and 9).
3. **No free path back to raw data.**  A slot stores arrays and bookkeeping ids
   only.  No filesystem path is retained, so an evicted scenario cannot be
   recovered from disk through the training API (protocol section 7.2).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import TensorSpec
from .dataset import Sample, slot_nbytes_of

__all__ = [
    "ReplayBudgetError",
    "ReplayLayoutError",
    "AddResult",
    "ReplaySlot",
    "ReplayBuffer",
    "make_replay_buffer",
]

#: Metadata keys that may be kept inside a slot.  Anything else (paths, hashes,
#: arbitrary provenance) is dropped so a slot cannot become a free pointer back
#: to the raw archive.
_ALLOWED_META: Tuple[str, ...] = (
    "scenario_id",
    "city_name",
    "provenance_group_id",
    "arrival_index",
    "focal_track_id",
    "focal_type",
    "aux_count",
)

_COMPARABLE_KEYS: Tuple[str, ...] = (
    "actor_states",
    "actor_valid",
    "actor_type",
    "aux_target",
    "map_points",
    "map_point_valid",
    "map_attrs",
    "map_polyline_valid",
)


class ReplayBudgetError(RuntimeError):
    """Raised when an insertion cannot be billed inside the configured budget."""


class ReplayLayoutError(ReplayBudgetError):
    """Raised when a sample's real size differs from the declared slot layout."""


@dataclass
class AddResult:
    accepted: bool
    counted: bool
    replaced: bool
    evicted_scenario_id: Optional[str]
    reason: str = ""


@dataclass
class ReplaySlot:
    tensors: Dict[str, np.ndarray]
    meta: Dict[str, Any]
    nbytes: int

    @property
    def scenario_id(self) -> str:
        return str(self.meta["scenario_id"])


class ReplayBuffer:
    """Fixed-capacity replay cache under a byte budget.

    ``policy`` is ``"fifo"`` (evict the oldest complete scenario first) or
    ``"reservoir"`` (uniform sample over all arrived scenarios).
    """

    def __init__(
        self,
        capacity_bytes: int,
        policy: str,
        spec: TensorSpec,
        seed: int = 0,
        name: str = "replay",
    ) -> None:
        policy = policy.lower()
        if policy not in ("fifo", "reservoir"):
            raise ValueError(f"unknown replay policy {policy!r}")
        if capacity_bytes <= 0:
            raise ReplayBudgetError("replay budget must be positive")
        self.capacity_bytes = int(capacity_bytes)
        self.policy = policy
        self.spec = spec
        self.name = name
        # Computed from real allocated buffers, not from a literal.
        self.slot_bytes = int(spec.slot_nbytes())
        if self.slot_bytes > self.capacity_bytes:
            raise ReplayBudgetError(
                f"replay budget {self.capacity_bytes} bytes cannot hold a single "
                f"{self.slot_bytes}-byte slot; recompute the budget or the layout"
            )
        self.capacity = self.capacity_bytes // self.slot_bytes
        self.rng = np.random.default_rng(int(seed))
        self._slots: List[ReplaySlot] = []
        self._index: Dict[str, ReplaySlot] = {}
        self._live_ids: set = set()
        self._counted_ids: set = set()
        self._seen_count = 0
        self.evictions = 0
        self.evicted_ids: List[str] = []
        self.duplicate_offers = 0
        self.source_counts: Dict[str, int] = {"current": 0, "buffer": 0}
        self.insert_counter = 0

    # -- properties -------------------------------------------------------- #
    @property
    def seen_count(self) -> int:
        """Distinct scenarios ever accepted; the Reservoir arrival counter."""
        return self._seen_count

    @property
    def billed_bytes(self) -> int:
        return len(self._slots) * self.slot_bytes

    def __len__(self) -> int:
        return len(self._slots)

    def scenario_ids(self) -> List[str]:
        return [slot.scenario_id for slot in self._slots]

    def city_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for slot in self._slots:
            city = str(slot.meta.get("city_name", "unknown"))
            counts[city] = counts.get(city, 0) + 1
        return counts

    # -- insertion --------------------------------------------------------- #
    def add(self, sample: Sample | Mapping[str, Any]) -> AddResult:
        tensors, meta = _extract(sample)
        actual = slot_nbytes_of(tensors)
        if actual != self.slot_bytes:
            raise ReplayLayoutError(
                f"sample layout is {actual} bytes but the declared slot layout is "
                f"{self.slot_bytes} bytes; adding a field changes the capacity, so "
                "the budget and slot count must be recomputed"
            )
        scenario_id = str(meta["scenario_id"])
        if scenario_id in self._live_ids:
            # A currently cached scenario is not a new arrival: no counting and
            # no duplicate storage (protocol section 6).
            self.duplicate_offers += 1
            return AddResult(False, False, False, None, reason="already_live")

        counted = False
        if scenario_id not in self._counted_ids:
            self._counted_ids.add(scenario_id)
            self._seen_count += 1
            counted = True

        slot = ReplaySlot(
            tensors={k: np.array(v, copy=True) for k, v in tensors.items()},
            meta={k: meta.get(k) for k in _ALLOWED_META},
            nbytes=actual,
        )
        self.insert_counter += 1

        if len(self._slots) < self.capacity:
            self._slots.append(slot)
            self._index[scenario_id] = slot
            self._live_ids.add(scenario_id)
            return AddResult(True, counted, False, None)

        if self.policy == "fifo":
            # FIFO keeps the slots in arrival order and evicts the front, so the
            # next eviction removes the *next* oldest complete scenario.
            victim = self._slots.pop(0)
            self._slots.append(slot)
        else:
            # Textbook Algorithm R: the i-th arrival replaces slot j with
            # probability k/i, which keeps a uniform sample of all arrivals.
            i = self._seen_count
            j = int(self.rng.integers(1, i + 1))
            if j > self.capacity:
                return AddResult(False, counted, False, None, reason="reservoir_skip")
            victim = self._slots[j - 1]
            self._slots[j - 1] = slot

        self._index.pop(victim.scenario_id, None)
        self._live_ids.discard(victim.scenario_id)
        self._index[scenario_id] = slot
        self._live_ids.add(scenario_id)
        self.evictions += 1
        self.evicted_ids.append(victim.scenario_id)
        return AddResult(True, counted, True, victim.scenario_id)

    def add_many(self, samples: Iterable[Sample | Mapping[str, Any]]) -> List[AddResult]:
        return [self.add(s) for s in samples]

    # -- retrieval --------------------------------------------------------- #
    def get(self, scenario_id: str) -> ReplaySlot:
        slot = self._index.get(str(scenario_id))
        if slot is None:
            raise KeyError(
                f"{scenario_id!r} is not in the replay cache; evicted content is "
                "not recoverable through the training API"
            )
        return slot

    def __contains__(self, scenario_id: object) -> bool:
        return str(scenario_id) in self._index

    def slots(self) -> Sequence[ReplaySlot]:
        return tuple(self._slots)

    def as_samples(self) -> List[Sample]:
        return [
            Sample(tensors={k: np.array(v, copy=True) for k, v in s.tensors.items()},
                   meta=dict(s.meta))
            for s in self._slots
        ]

    # -- minibatch construction -------------------------------------------- #
    def sample_indices(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros(0, dtype=np.int64)
        if len(self._slots) == 0:
            raise ReplayBudgetError("cannot sample from an empty replay cache")
        return self.rng.integers(0, len(self._slots), size=int(n))

    # -- audit ------------------------------------------------------------- #
    def content_hash(self) -> str:
        """Hash of the current cache content, used for the intervention audit."""
        h = hashlib.sha256()
        for slot in sorted(self._slots, key=lambda s: s.scenario_id):
            h.update(slot.scenario_id.encode("utf-8"))
            for key in _COMPARABLE_KEYS:
                arr = np.ascontiguousarray(slot.tensors[key])
                h.update(str(arr.shape).encode("utf-8"))
                h.update(arr.tobytes())
        return h.hexdigest()

    def audit(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "policy": self.policy,
            "capacity_bytes": self.capacity_bytes,
            "slot_bytes": self.slot_bytes,
            "capacity_slots": self.capacity,
            "n_slots": len(self._slots),
            "billed_bytes": self.billed_bytes,
            "seen_count": self._seen_count,
            "n_counted_ids": len(self._counted_ids),
            "evictions": self.evictions,
            "duplicate_offers": self.duplicate_offers,
            "city_counts": self.city_counts(),
            "content_hash": self.content_hash(),
            "source_counts": dict(self.source_counts),
        }

    # -- checkpointing ----------------------------------------------------- #
    def state_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.policy,
            "name": self.name,
            "capacity_bytes": self.capacity_bytes,
            "slot_bytes": self.slot_bytes,
            "capacity": self.capacity,
            "seen_count": self._seen_count,
            "counted_ids": sorted(self._counted_ids),
            "live_ids": sorted(self._live_ids),
            "evictions": self.evictions,
            "evicted_ids": list(self.evicted_ids),
            "duplicate_offers": self.duplicate_offers,
            "source_counts": dict(self.source_counts),
            "rng_state": self.rng.bit_generator.state,
            "content_hash": self.content_hash(),
            "slots": [
                {"meta": copy.deepcopy(s.meta),
                 "tensors": {k: np.array(v, copy=True) for k, v in s.tensors.items()}}
                for s in self._slots
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore without counting anything again (protocol section 9).

        The restored ``seen_count`` is taken from the checkpoint verbatim; live
        and already-counted scenario ids are restored too, so a subsequent
        re-offer of the same scenario cannot double count.
        """
        if str(state.get("policy")) != self.policy:
            raise ValueError("checkpoint policy does not match buffer policy")
        if int(state.get("slot_bytes", -1)) != self.slot_bytes:
            raise ReplayLayoutError("checkpoint slot layout does not match")
        self._slots = []
        for entry in state.get("slots", []):
            tensors = {k: np.array(v, copy=True) for k, v in entry["tensors"].items()}
            self._slots.append(
                ReplaySlot(
                    tensors=tensors,
                    meta=copy.deepcopy(entry["meta"]),
                    nbytes=slot_nbytes_of(tensors),
                )
            )
        self._index = {slot.scenario_id: slot for slot in self._slots}
        self._live_ids = set(state.get("live_ids", self._index.keys()))
        self._counted_ids = set(state.get("counted_ids", self._live_ids))
        self._seen_count = int(state.get("seen_count", len(self._counted_ids)))
        self.evictions = int(state.get("evictions", 0))
        self.evicted_ids = list(state.get("evicted_ids", []))
        self.duplicate_offers = int(state.get("duplicate_offers", 0))
        self.source_counts = dict(state.get("source_counts", {"current": 0, "buffer": 0}))
        rng_state = state.get("rng_state")
        if rng_state is not None:
            self.rng.bit_generator.state = rng_state

    def to_json(self) -> str:
        audit = self.audit()
        return json.dumps(audit, indent=2, default=str)


def _extract(sample: Sample | Mapping[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    if isinstance(sample, Sample):
        return sample.tensors, sample.meta
    if isinstance(sample, Mapping):
        tensors = sample.get("tensors")
        meta = sample.get("meta")
        if tensors is None or meta is None:
            raise TypeError("mapping samples must carry 'tensors' and 'meta'")
        return tensors, meta
    raise TypeError(f"unsupported sample type {type(sample)!r}")


def make_replay_buffer(
    capacity_bytes: int,
    policy: str,
    spec: TensorSpec,
    seed: int = 0,
    name: str = "replay",
) -> ReplayBuffer:
    return ReplayBuffer(capacity_bytes, policy, spec, seed=seed, name=name)


def select_minibatch(
    current: Sequence[Sample],
    buffer: Optional[ReplayBuffer],
    batch_size: int,
    n_current: int,
    n_buffer: int,
    rng: np.random.Generator,
) -> List[Sample]:
    """Assemble one effective batch of whole scenarios.

    Protocol section 6.1: sequential training draws 32 current scenes; replay
    methods draw 16 current + 16 buffer.  The sampling unit is a complete
    scenario, never an agent or an arbitrary window.
    """
    if n_current + n_buffer != batch_size:
        raise ValueError("current + buffer composition must equal the batch size")
    if len(current) == 0:
        raise ValueError("current pool is empty")
    picks: List[Sample] = []
    idx = rng.integers(0, len(current), size=int(n_current))
    for i in idx:
        cur = current[int(i)]
        picks.append(Sample(tensors=cur.tensors, meta={**cur.meta, "source": "current"}))
    if n_buffer:
        if buffer is None:
            raise ValueError("buffer composition requested without a replay buffer")
        for j in buffer.sample_indices(n_buffer):
            slot = buffer.slots()[int(j)]
            meta = dict(slot.meta)
            meta["source"] = "buffer"
            picks.append(Sample(tensors=slot.tensors, meta=meta))
    if buffer is not None:
        buffer.source_counts["current"] = buffer.source_counts.get("current", 0) + n_current
        buffer.source_counts["buffer"] = buffer.source_counts.get("buffer", 0) + n_buffer
    return picks
