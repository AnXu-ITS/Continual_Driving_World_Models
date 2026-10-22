"""E4 训练：**boundary-blind, fixed-cadence updates on a block-generated episodic stream**。

协议 §4.1、§6.1–§6.5
--------------------
- 训练入口 `MethodRunner.run_packet(packet)` **只**接收当前包：没有 block 序号、没有机制标签、
  没有"是否边界"的布尔量。更新触发在流侧只看到达计数。
- 每到达 1,000 转移 → 25 次 optimizer updates（协议固定节奏）；每块 500、每链 10,000。
- 五种方法（协议 §6.1）：

  | ID | 名称 | 每 update 的 batch 组成 |
  |---|---|---|
  | F  | Frozen                 | 不更新、不用训练回放 |
  | S  | Sequential             | 32 当前段，无跨包记忆 |
  | R  | Reservoir              | 16 当前 + 16 reservoir |
  | D  | DualMemoryInspired     | 16 当前 + 8 近期 FIFO + 8 长期 reservoir |
  | C  | ReservoirCBPInspired   | 与 R 同数据/同预算 + 速度预测器隐藏层的局部单元维护 |

- 所有更新方法同模型、同 M0、同 update 数与总 batch=32、同损失与 optimizer（AdamW，
  lr=3e-4、weight_decay=1e-4、clip=10，不在机制边界重启 schedule）。
- R 与 C 使用**相同数据顺序、相同接纳随机数与相同 buffer 抽样索引**，以隔离局部单元维护的作用
  （协议 §6.2）；CBP 的重置随机数独立，不改变后续采集/回放随机序列。
- `valid_optimizer_updates` 只在**真正执行了 optimizer.step** 时 +1：梯度累积的 microstep 与
  AMP 跳过的 step 都不计入（交接 §6.4）。CBP 也只在该时刻被调用一次。
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from . import replay as replay_mod
from .cbp_adapter import CBPAdapter, CBPConfig, make_cbp
from .replay import (DEFAULT_LONG_FRACTION, DEFAULT_REPLAY_BYTES, DEFAULT_SHORT_FRACTION,
                     DualMemory, FIFOBuffer, ReservoirBuffer, Segment, segments_to_batch)
from .rssm import E4RSSM, ModelConfig, NormStats, build_model, state_hash
from .stream import (BLOCKS, CausalStream, Iteration, Packet, PRETRAIN_TRANSITIONS,
                     PRETRAIN_UPDATES, TRANSITIONS_PER_BLOCK, UPDATES_PER_TRIGGER,
                     UPDATES_TRIGGER_EVERY, sequence_for)

METHODS: Tuple[str, ...] = ("Frozen", "Sequential", "Reservoir", "DualMemoryInspired",
                            "ReservoirCBPInspired")
UPDATING_METHODS: Tuple[str, ...] = METHODS[1:]
SHORT_NAMES: Dict[str, str] = {"Frozen": "F", "Sequential": "S", "Reservoir": "R",
                               "DualMemoryInspired": "D", "ReservoirCBPInspired": "C"}

TOTAL_BATCH_SEGMENTS: int = 32
CURRENT_SEGMENTS: int = 16
RESERVOIR_SEGMENTS: int = 16
DUAL_SHORT_SEGMENTS: int = 8
DUAL_LONG_SEGMENTS: int = 8

LR: float = 3e-4
WEIGHT_DECAY: float = 1e-4
GRAD_CLIP: float = 10.0


def _as_train_state(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalise the ``train_rng`` entry of a checkpoint.

    Older checkpoints (and the raw ``generator_state()`` form) store a bare byte
    list, which does not say which device produced it.  Reading those back as a
    CPU state is the only defensible interpretation, because a CPU payload is
    5056 bytes and a CUDA one 16 - the length itself identifies the device.
    """
    entry = state.get("train_rng")
    if isinstance(entry, Mapping):
        return dict(entry)
    payload = list(entry or [])
    device = "cuda" if (payload and payload[0] <= 64) else "cpu"
    return {"device": device, "state": payload}


def _state_to_device(state: Mapping[str, Any], device) -> Dict[str, Any]:
    """Move a model state dict onto ``device`` before loading it.

    ``state_dict()`` is stored on the CPU so a checkpoint is portable, but
    ``nn.Module.load_state_dict`` copies values into the existing parameters and
    **buffers** in place.  A buffer such as the observation normalisation
    statistics (``obs_mean``/``obs_scale``) therefore stays on the CPU, and the
    first forward pass fails with
    ``Expected all tensors to be on the same device ... cuda:0 and cpu``.
    """
    import torch as _torch

    target = _torch.device(device)
    out: Dict[str, Any] = {}
    for key, value in state.items():
        if _torch.is_tensor(value):
            out[key] = value.detach().to(target).clone()
        else:
            out[key] = value
    return out


def _sub_state(buf) -> dict:
    """记忆库的账本状态（不含片段内容；内容由调用方单独保存）。"""
    return {
        "seen_keys": sorted(buf._seen_keys),
        "n_seen": int(buf._n_seen),
        "admissions": int(buf._admissions),
        "duplicates_rejected": int(buf._duplicates_rejected),
        "evictions": int(buf._evictions),
        "replacements": int(buf._replacements),
        "oversized": int(buf._oversized),
        "first_eviction_at": buf._first_eviction_at,
        "first_replacement_at": buf._first_replacement_at,
        "source_tag_counts": dict(buf._source_tag_counts),
        "draw_tag_counts": dict(buf._draw_tag_counts),
    }


def _restore_sub(buf, base: Mapping[str, Any], segments: Sequence[Segment],
                 tags: Sequence[Optional[str]]) -> None:
    """恢复一个库：内容 + 账本 + 增量字节计数，**不重新计数接纳**。"""
    buf.segments = [s.copy() for s in segments]
    buf._tags = list(tags)
    buf._seen_keys = set(base["seen_keys"])
    buf._n_seen = int(base["n_seen"])
    buf._admissions = int(base["admissions"])
    buf._duplicates_rejected = int(base["duplicates_rejected"])
    buf._evictions = int(base["evictions"])
    buf._replacements = int(base["replacements"])
    buf._oversized = int(base["oversized"])
    buf._first_eviction_at = base["first_eviction_at"]
    buf._first_replacement_at = base["first_replacement_at"]
    buf._source_tag_counts = dict(base["source_tag_counts"])
    buf._draw_tag_counts = dict(base["draw_tag_counts"])
    buf._payload = int(sum(s.array_nbytes() for s in buf.segments))


def _merge_cbp_parts(parts: Sequence[dict]) -> dict:
    """把多个 microstep 的 CBP 采集拼接成一个 batch（梯度累积时仍覆盖全部有效位置）。"""
    if not parts:
        return {}
    if len(parts) == 1:
        return parts[0]
    return {
        "activation": torch.cat([p["activation"] for p in parts], dim=0),
        "valid": torch.cat([p["valid"] for p in parts], dim=0),
    }


@dataclass
class MethodSpec:
    method: str
    uses_memory: bool
    uses_cbp: bool
    n_current: int
    n_memory: int
    description: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)


METHOD_SPECS: Dict[str, MethodSpec] = {    "Frozen": MethodSpec("Frozen", False, False, 0, 0, "不更新、不用训练回放；如实计费"),
    "Sequential": MethodSpec("Sequential", False, False, TOTAL_BATCH_SEGMENTS, 0,
                             "只用当前包 32 段，无跨包记忆"),
    "Reservoir": MethodSpec("Reservoir", True, False, CURRENT_SEGMENTS, RESERVOIR_SEGMENTS,
                            "16 当前 + 16 均匀 reservoir（总预算 B）"),
    "DualMemoryInspired": MethodSpec("DualMemoryInspired", True, False, CURRENT_SEGMENTS,
                                     DUAL_SHORT_SEGMENTS + DUAL_LONG_SEGMENTS,
                                     "16 当前 + 8 近期 FIFO(0.25B) + 8 长期 reservoir(0.75B)"),
    "ReservoirCBPInspired": MethodSpec("ReservoirCBPInspired", True, True, CURRENT_SEGMENTS,
                                       RESERVOIR_SEGMENTS,
                                       "与 R 同数据/同预算 + 速度预测器隐藏层局部单元维护"),
}


# --------------------------------------------------------------------------- #
# 方法运行器
# --------------------------------------------------------------------------- #
class MethodRunner:
    """一个方法的全部学习状态：模型、optimizer、记忆、CBP、RNG。"""

    def __init__(self, method: str, model: E4RSSM, seed: int = 0,
                 total_bytes: int = DEFAULT_REPLAY_BYTES,
                 short_fraction: float = DEFAULT_SHORT_FRACTION,
                 long_fraction: float = DEFAULT_LONG_FRACTION,
                 cbp_cfg: Optional[CBPConfig] = None,
                 lr: float = LR, weight_decay: float = WEIGHT_DECAY,
                 device: str | torch.device = "cpu"):
        if method not in METHOD_SPECS:
            raise KeyError(f"未知方法 {method!r}；可用 {METHODS}")
        self.method = method
        self.spec = METHOD_SPECS[method]
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.seed = int(seed)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=float(lr),
                                           weight_decay=float(weight_decay))
        self.scaler = None                     # AMP 未启用（FP32 默认路径，协议 §13）

        self.total_bytes = int(total_bytes)
        # Buffer ownership, verified against METHOD_SPECS: the five protocol arms are
        # Frozen / Sequential / Reservoir / DualMemoryInspired / ReservoirCBPInspired,
        # so FIFO exists only as DualMemory's short-term component - it is deliberately
        # NOT a standalone arm and therefore has no METHOD_SPECS entry (constructing a
        # MethodRunner named "FIFO" raises KeyError, which is the intended guard).
        if method in ("Reservoir", "ReservoirCBPInspired"):
            self.memory = ReservoirBuffer(self.total_bytes, seed=self.seed)
        elif method == "DualMemoryInspired":
            self.memory = DualMemory(self.total_bytes, short_fraction, long_fraction,
                                     seed=self.seed)
        else:
            self.memory = None

        if self.spec.uses_cbp:
            cfg = cbp_cfg or CBPConfig(seed=self.seed)
            cfg.seed = self.seed
            self.cbp: Optional[CBPAdapter] = CBPAdapter(self.model, cfg, enabled=True)
        else:
            self.cbp = None

        # 随机流分离（协议 §6.2/§6.4）：R 与 C 的 replay_rng 用同一 seed → 同抽样索引
        self.replay_rng = np.random.default_rng(self.seed * 3 + 11)
        self.current_rng = np.random.default_rng(self.seed * 3 + 12)
        # train_rng must be on the same device as the model, and its state SIZE depends
        # on that choice: a CPU generator carries 5056 bytes of state, a CUDA generator
        # 16.  A checkpoint therefore has to record the device it was taken on, or a
        # restore onto a differently-configured runner cannot rebuild the generator
        # ("Expected either a CPUGeneratorImplStateLegacy of size 5048 or a
        # CPUGeneratorImplState of size 5056 but found the input RNG state size to be 16").
        self.rng_device = str(self.device)
        self.train_rng = torch.Generator(device=self.rng_device).manual_seed(self.seed * 3 + 13)

        self.valid_optimizer_updates = 0
        self.microsteps_seen = 0
        self.skipped_optimizer_steps = 0
        self.skipped_updates_no_data = 0
        self.updates_requested = 0
        self.draw_source_counts: Dict[str, int] = {}
        self.buffer_source_counts: Dict[str, int] = {}
        self.current_draws = 0
        self.current_shortfall = 0
        self.current_empty_fallback = 0
        self.valid_targets_total = 0
        self.last_loss_terms: Dict[str, float] = {}
        self.loss_history: List[Dict[str, float]] = []

    # ---- 参数访问 ----
    def parameters(self):
        return self.model.parameters()

    # ---- RNG state (device independent representation) ----
    def generator_state(self) -> List[int]:
        """Portable ``train_rng`` state: ``[length, *bytes]``.

        Two device differences have to be normalised:

        * CPU returns a 5056-byte ``ByteTensor``; CUDA returns a **16-byte**
          ``uint8`` tensor (a seed/offset pair).  The sizes differ, so the state
          must record its own length - hence the length prefix.
        * ``set_state`` demands a ``torch.ByteTensor`` (``torch.uint8``) of
          exactly the original length on the **CPU** device, and rejects both a
          differently sized tensor and a CUDA tensor with
          ``TypeError: RNG state must be a torch.ByteTensor``.

        Use :meth:`train_state` / :meth:`from_state_dict` rather than these two
        methods directly when moving a checkpoint between devices: the generator
        has to be *rebuilt* on the recorded device first.
        """
        import torch as _torch

        raw = self.train_rng.get_state()
        if not _torch.is_tensor(raw):
            raw = _torch.as_tensor(raw)
        vals = [int(x) for x in raw.to("cpu", _torch.uint8).flatten().tolist()]
        return [len(vals)] + vals

    def restore_generator_state(self, state: Sequence[int]) -> None:
        """Restore a state produced by :meth:`generator_state`.

        The tensor must be built on the **CPU** even for a CUDA generator:
        ``torch.Generator(device="cuda").set_state`` accepts a CPU ``uint8``
        tensor of the matching length and rejects a CUDA tensor with
        ``TypeError: RNG state must be a torch.ByteTensor``.
        """
        import torch as _torch

        vals = [int(x) for x in state]
        expected = vals[0]
        payload = vals[1:]
        if len(payload) != expected:
            raise ValueError(
                f"generator state length mismatch: header says {expected}, got {len(payload)}")
        tensor = _torch.tensor(payload, dtype=_torch.uint8, device="cpu")
        self.train_rng.set_state(tensor)

    def train_state(self) -> Dict[str, Any]:
        """``{"device": <generator device>, "state": [...]}`` for portable checkpoints."""
        return {"device": str(self.rng_device), "state": self.generator_state()}

    @staticmethod
    def rebuild_generator(train_state: Mapping[str, Any]) -> Tuple[Any, str]:
        """Return ``(generator, device)`` rebuilt on the device the state was taken on.

        The state's own length decides which device is even possible: a 16-byte
        payload can only be a CUDA generator, a 5056-byte payload only a CPU one.
        Rebuilding on the recorded device is therefore required, not cosmetic.
        """
        import torch as _torch

        device = str(train_state.get("device", "cpu"))
        state = list(train_state.get("state", []))
        gen = _torch.Generator(device=device).manual_seed(0)
        tensor = _torch.tensor(state[1:], dtype=_torch.uint8, device="cpu")
        gen.set_state(tensor)
        return gen, device

    def core_state_hash(self) -> str:
        """模型 + optimizer 的 hash（**不含**方法特有记忆/CBP/RNG）。

        用于核对 R 与 C 在 rho=0 时是否走同一条参数路径。"""
        h = hashlib.sha256()
        h.update(state_hash(self.model).encode("ascii"))
        sd = self.optimizer.state_dict()
        for name, p in sorted(sd["state"].items()):
            h.update(str(name).encode("ascii"))
            for k, v in sorted(p.items()):
                h.update(str(k).encode("ascii"))
                arr = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
                h.update(np.ascontiguousarray(arr).tobytes())
        for g in sd["param_groups"]:
            h.update(json.dumps({k: v for k, v in g.items() if k != "params"},
                                sort_keys=True, default=str).encode("utf-8"))
        return h.hexdigest()

    def state_hash(self) -> str:
        """完整 learner 状态 hash（模型+optimizer+记忆+RNG+CBP），用于探针隔离对拍。"""
        h = hashlib.sha256()
        h.update(self.core_state_hash().encode("ascii"))
        if self.memory is not None:
            h.update(self.memory.audit().content_hash.encode("ascii"))
        h.update(json.dumps(self.replay_rng.bit_generator.state, default=str,
                            sort_keys=True).encode("utf-8"))
        h.update(json.dumps(self.current_rng.bit_generator.state, default=str,
                            sort_keys=True).encode("utf-8"))
        h.update(np.asarray(self.generator_state(), dtype=np.int64).tobytes())
        if self.cbp is not None:
            h.update(json.dumps(self.cbp.checkpoint(), sort_keys=True).encode("utf-8"))
        return h.hexdigest()

    # ---- 记忆 ----
    def initialize_memory_from_pretrain(self, segments: Sequence[Segment], tag: str = "M0") -> int:
        """用共同 M0 的 A 预训练记录按原采集顺序初始化记忆（每段仅接纳一次）。"""
        if self.memory is None:
            return 0
        n = 0
        for seg in segments:
            if self.memory.admit(seg, tag=tag):
                n += 1
        self._bump_buffer_sources(tag, n)
        return n

    def _bump_buffer_sources(self, tag: str, n: int) -> None:
        if n:
            self.buffer_source_counts[tag] = self.buffer_source_counts.get(tag, 0) + int(n)

    # ---- 一个固定节奏窗口 ----
    def run_packet(self, packet: Packet, n_updates: int = UPDATES_PER_TRIGGER) -> Dict[str, int]:
        """接纳当前包一次，然后跑**恰好** n_updates 次优化更新，最后由调用方 expire。

        入口不接收 block/机制/边界信息：本方法对"是否边界"不可见。
        """
        packet._check_live()
        if self.spec.method == "Frozen":
            self.updates_requested += int(n_updates)
            return {"admitted": 0, "valid_updates": 0, "skipped_no_data": 0}

        admitted = 0
        if self.memory is not None:
            for seg in packet.segments:
                tag = f"blk{packet.block_indices[0]}" if packet.block_indices else "pkt"
                if self.memory.admit(seg, tag=tag):
                    admitted += 1
            self._bump_buffer_sources("packet", admitted)

        valid = 0
        skipped = 0
        for _ in range(int(n_updates)):
            self.updates_requested += 1
            batch, info = self._make_batch(packet)
            if batch is None:
                self.skipped_updates_no_data += 1
                skipped += 1
                continue
            out = self.train_step(batch)
            valid += int(out["valid_optimizer_update"])
        return {"admitted": admitted, "valid_updates": valid, "skipped_no_data": skipped}

    # ---- batch 组装 ----
    def _make_batch(self, packet: Packet) -> Tuple[Optional[dict], dict]:
        info: Dict[str, int] = {}
        if self.spec.method == "Sequential":
            cur, short = packet.draw_current(self.spec.n_current, self.current_rng)
            self.current_draws += len(cur)
            self.current_shortfall += short
            segs = cur
            info["current"] = len(cur)
            info["missing"] = short
        else:
            cur, short = packet.draw_current(self.spec.n_current, self.current_rng)
            self.current_draws += len(cur)
            self.current_shortfall += short
            info["current"] = len(cur)
            info["missing"] = short
            if isinstance(self.memory, DualMemory):
                mem, meta = self.memory.sample_split(DUAL_SHORT_SEGMENTS, DUAL_LONG_SEGMENTS,
                                                     self.replay_rng)
                self.current_empty_fallback += int(meta["fallback_to_current"])
                if meta["fallback_to_current"]:
                    extra, _ = packet.draw_current(int(meta["fallback_to_current"]), self.current_rng)
                    mem = mem + extra
                info.update({k: int(v) for k, v in meta.items()})
            elif self.memory is not None:
                want = self.spec.n_memory
                mem = self.memory.sample(want, self.replay_rng)
                if len(mem) < want:
                    self.current_empty_fallback += want - len(mem)
                    extra, _ = packet.draw_current(want - len(mem), self.current_rng)
                    info["memory_fallback_to_current"] = want - len(mem)
                    mem = mem + extra
                info["memory"] = len(mem)
            else:
                mem = []
            segs = cur + mem
        if not segs:
            return None, info
        info["batch"] = len(segs)
        batch_np = segments_to_batch(segs)
        batch = {k: torch.as_tensor(v, device=self.device) for k, v in batch_np.items()}
        return batch, info

    # ---- 一次（或多次 microstep 合成的）有效更新 ----
    def train_step(self, batch: dict, micro_steps: int = 1,
                   amp_scale_before: Optional[float] = None,
                   amp_scale_after: Optional[float] = None) -> Dict[str, float]:
        """一次有效 optimizer update。

        - `micro_steps > 1` 模拟梯度累积：只在最后一次做 step，`valid_optimizer_updates` 只 +1。
        - `amp_scale_after < amp_scale_before` 表示 AMP 因 inf/nan 跳过了该 step：不计年龄、
          不累积 CBP credit，也不增加 `valid_optimizer_updates`。
        """
        B = batch["actions"].shape[0]
        micro = max(1, int(micro_steps))
        self.model.cbp_capture = bool(self.cbp is not None and self.cbp.enabled)
        self.model.train(True)
        self.optimizer.zero_grad(set_to_none=True)
        terms: Dict[str, float] = {}
        cbp_parts: List[dict] = []
        vt_total = 0.0
        for m in range(micro):
            lo = (B * m) // micro
            hi = (B * (m + 1)) // micro
            sub = {k: v[lo:hi] for k, v in batch.items()}
            if sub["actions"].shape[0] == 0:
                continue
            out = self.model.loss(sub, generator=self.train_rng)
            loss = out["total"] / micro
            loss.backward()
            self.microsteps_seen += 1
            if self.model.last_cbp_stats is not None:
                cbp_parts.append(self.model.last_cbp_stats)
            for k, v in out.items():
                if k == "valid_targets":
                    vt_total += float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
                else:
                    terms[k] = float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
        terms["valid_targets"] = vt_total
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)

        skipped = False
        if amp_scale_before is not None and amp_scale_after is not None:
            skipped = float(amp_scale_after) < float(amp_scale_before)
            if skipped:
                self.skipped_optimizer_steps += 1
                self.optimizer.zero_grad(set_to_none=True)
        if not skipped:
            self.optimizer.step()
            self.valid_optimizer_updates += 1
            if self.cbp is not None:
                stats = _merge_cbp_parts(cbp_parts)
                self.cbp.on_valid_update(self.model, stats.get("activation"),
                                         stats.get("valid"), self.optimizer,
                                         update_index=self.valid_optimizer_updates)
        self.model.last_cbp_stats = None
        self.valid_targets_total += int(terms.get("valid_targets", 0.0))
        self.last_loss_terms = terms
        self.loss_history.append(terms)
        return {"valid_optimizer_update": 0 if skipped else 1, **terms}

    # ---- 审计 ----
    def state_dict(self) -> dict:
        """一个方法继续训练所需的**完整**状态（恢复检查用）。

        包含：模型权重、optimizer 全部状态、三种随机流（replay/current/train）、
        CBP 适配器状态，以及记忆库的**完整内容**（不是统计量）。恢复必须不重新计数任何
        片段接纳，也不重新读盘——所以记忆内容必须进 checkpoint。
        """
        d: Dict[str, Any] = {
            "method": self.method, "seed": int(self.seed),
            "model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "replay_rng": copy.deepcopy(self.replay_rng.bit_generator.state),
            "current_rng": copy.deepcopy(self.current_rng.bit_generator.state),
            "train_rng": self.train_state(),
            "valid_optimizer_updates": int(self.valid_optimizer_updates),
            "microsteps_seen": int(self.microsteps_seen),
            "updates_requested": int(self.updates_requested),
            "current_draws": int(self.current_draws),
            "current_shortfall": int(self.current_shortfall),
            "current_empty_fallback": int(self.current_empty_fallback),
            "valid_targets_total": int(self.valid_targets_total),
            "buffer_source_counts": dict(self.buffer_source_counts),
            "loss_history_len": len(self.loss_history),
            "state_hash": self.state_hash(),
        }
        if self.memory is not None:
            d["memory"] = self._memory_state()
        if self.cbp is not None:
            d["cbp"] = self.cbp.checkpoint()
        return d

    def _memory_state(self) -> dict:
        """记忆库完整状态（含片段内容），使恢复不依赖任何外部数据。

        DualMemory 没有自己的 ``_rng``：它的重采随机数在 ``long`` 子库里，``short``
        是确定性 FIFO（不需要随机数）。因此两个子库各自的账本与随机数分别保存，
        不能假设父对象有一个统一的 ``_rng``。
        """
        mem = self.memory
        if isinstance(mem, DualMemory):
            return {
                "kind": "dual",
                "capacity_bytes": mem.capacity_bytes,
                "short_fraction": mem.short_fraction,
                "long_fraction": mem.long_fraction,
                "short": [s.copy() for s in mem.short.segments],
                "short_tags": list(mem.short._tags),
                "long": [s.copy() for s in mem.long.segments],
                "long_tags": list(mem.long._tags),
                "short_state": _sub_state(mem.short),
                "long_state": _sub_state(mem.long),
                "long_rng": copy.deepcopy(mem.long._rng.bit_generator.state),
            }
        return {
            "kind": mem.kind,
            "capacity_bytes": mem.capacity_bytes,
            "segments": [s.copy() for s in mem.segments],
            "tags": list(mem._tags),
            "rng_state": copy.deepcopy(getattr(mem, "_rng", np.random.default_rng(0)).bit_generator.state),
            "base": _sub_state(mem),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any], model: E4RSSM,
                        total_bytes: int = DEFAULT_REPLAY_BYTES,
                        short_fraction: float = DEFAULT_SHORT_FRACTION,
                        long_fraction: float = DEFAULT_LONG_FRACTION,
                        cbp_cfg: Optional[CBPConfig] = None,
                        lr: float = LR, weight_decay: float = WEIGHT_DECAY,
                        device: str | torch.device = "cpu") -> "MethodRunner":
        """从 :meth:`state_dict` 恢复，不重新接纳、不重新计数任何片段。"""
        runner = cls(state["method"], model, seed=int(state.get("seed", 0)),
                     total_bytes=total_bytes, short_fraction=short_fraction,
                     long_fraction=long_fraction, cbp_cfg=cbp_cfg,
                     lr=lr, weight_decay=weight_decay, device=device)
        runner.model.load_state_dict(_state_to_device(state["model"], runner.device))
        runner.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        runner.replay_rng.bit_generator.state = copy.deepcopy(state["replay_rng"])
        runner.current_rng.bit_generator.state = copy.deepcopy(state["current_rng"])
        runner.train_rng, runner.rng_device = cls.rebuild_generator(_as_train_state(state))
        runner.valid_optimizer_updates = int(state.get("valid_optimizer_updates", 0))
        runner.microsteps_seen = int(state.get("microsteps_seen", 0))
        runner.updates_requested = int(state.get("updates_requested", 0))
        runner.current_draws = int(state.get("current_draws", 0))
        runner.current_shortfall = int(state.get("current_shortfall", 0))
        runner.current_empty_fallback = int(state.get("current_empty_fallback", 0))
        runner.valid_targets_total = int(state.get("valid_targets_total", 0))
        runner.buffer_source_counts = dict(state.get("buffer_source_counts", {}))
        if "memory" in state:
            runner._restore_memory(state["memory"])
        if "cbp" in state and runner.cbp is not None:
            runner._restore_cbp(state["cbp"])
        return runner

    def _restore_memory(self, mem_state: Mapping[str, Any]) -> None:
        mem = self.memory
        if mem is None:
            return
        if isinstance(mem, DualMemory) and mem_state.get("kind") == "dual":
            _restore_sub(mem.short, mem_state["short_state"], mem_state["short"],
                         mem_state["short_tags"])
            _restore_sub(mem.long, mem_state["long_state"], mem_state["long"],
                         mem_state["long_tags"])
            mem.long._rng.bit_generator.state = copy.deepcopy(mem_state["long_rng"])
            return
        _restore_sub(mem, mem_state["base"], mem_state["segments"], mem_state["tags"])
        if hasattr(mem, "_rng"):
            mem._rng.bit_generator.state = copy.deepcopy(mem_state["rng_state"])

    def _restore_cbp(self, cbp_state: Mapping[str, Any]) -> None:
        self.cbp.restore_checkpoint(cbp_state)

    def audit(self) -> dict:
        d = {
            "method": self.method, "seed": self.seed,
            "updates_requested": self.updates_requested,
            "valid_optimizer_updates": self.valid_optimizer_updates,
            "microsteps_seen": self.microsteps_seen,
            "skipped_optimizer_steps": self.skipped_optimizer_steps,
            "skipped_updates_no_data": self.skipped_updates_no_data,
            "current_draws": self.current_draws, "current_shortfall": self.current_shortfall,
            "current_empty_fallback": self.current_empty_fallback,
            "valid_targets_total": self.valid_targets_total,
            "buffer_source_counts": dict(self.buffer_source_counts),
            "draw_source_counts": dict(self.draw_source_counts),
        }
        if self.memory is not None:
            d["memory"] = self.memory.audit().to_dict()
            if isinstance(self.memory, DualMemory):
                d["memory_sub"] = self.memory.sub_audits()
                d["replay_payload_bytes_total"] = self.memory.payload_bytes()
        if self.cbp is not None:
            d["cbp"] = self.cbp.audit()
        return d


# --------------------------------------------------------------------------- #
# M0 预训练与链式运行
# --------------------------------------------------------------------------- #
def pretrain_m0(backend: str = "sumo", seed: int = 0, transitions: int = PRETRAIN_TRANSITIONS,
                updates: int = PRETRAIN_UPDATES, model_cfg: Optional[ModelConfig] = None,
                norm: Optional[NormStats] = None, device: str = "cpu",
                batch_segments: int = TOTAL_BATCH_SEGMENTS, log_every: int = 200,
                **env_kwargs) -> Tuple[E4RSSM, List[Segment], dict]:
    """共同 M0：用独立 A 数据预训练一次（默认 20,000 转移 / 2,000 updates）。

    **M0 不执行 CBP**，所有方法从完全相同的模型与 optimizer 分叉。
    返回 (model, pretrain_segments_in_collection_order, audit)。
    """
    from .sumo_env import make_env

    per_block = int(transitions)
    env = make_env(backend, regime="A", **env_kwargs)
    # 单一 A block 覆盖全部 M0 转移：只在 M0 末尾产生一次 collector_cutoff，
    # 不在每 1,000 转移人为截断（收尾截断只在 block 边界，协议 §3.2）。
    stream = CausalStream(env, ("A",), transitions_per_block=per_block,
                          updates_trigger_every=UPDATES_TRIGGER_EVERY, seed=seed)
    model = build_model(model_cfg, norm, seed=seed).to(torch.device(device))
    runner = MethodRunner("Sequential", model, seed=seed, device=device)

    segments: List[Segment] = []
    n_tr = 0
    update_counter = 0
    pending: List[Segment] = []
    for it in stream:
        n_tr += 1
        if it.packet is not None:
            pending.extend(it.packet.segments)
            it.packet.expire()
    # 用已到达的段做固定次数更新（M0 阶段允许重复采样当前已到达的段，协议 §4.1）
    if not pending:
        raise RuntimeError("M0 预训练未产生任何片段（检查 episode 长度与 block 预算）")
    for _u in range(int(updates)):
        idx = runner.current_rng.integers(0, len(pending), size=int(batch_segments))
        segs = [pending[int(i)] for i in idx]
        batch_np = segments_to_batch(segs)
        batch = {k: torch.as_tensor(v, device=torch.device(device)) for k, v in batch_np.items()}
        runner.train_step(batch)
        update_counter += 1
    segments = list(pending)
    audit = {"transitions_collected": n_tr, "segments_available": len(segments),
             "updates": update_counter, "valid_optimizer_updates": runner.valid_optimizer_updates,
             "final_loss_terms": runner.last_loss_terms,
             "param_count": model.param_count()}
    env.close()
    return model, segments, audit


def fork_runners(m0_model: E4RSSM, m0_segments: Sequence[Segment], seed: int = 0,
                 methods: Sequence[str] = UPDATING_METHODS,
                 total_bytes: int = DEFAULT_REPLAY_BYTES, device: str = "cpu",
                 cbp_cfg: Optional[CBPConfig] = None) -> Dict[str, MethodRunner]:
    """从同一 M0 分叉出各方法（权重/optimizer 完全一致；CBP 年龄/效用/credit 从零开始）。"""
    runners: Dict[str, MethodRunner] = {}
    for m in methods:
        model = copy.deepcopy(m0_model)
        r = MethodRunner(m, model, seed=seed, total_bytes=total_bytes, device=device,
                         cbp_cfg=cbp_cfg)
        r.initialize_memory_from_pretrain(m0_segments, tag="M0")
        runners[m] = r
    return runners


def run_chain_order(runners: Dict[str, MethodRunner], stream: CausalStream,
                    updates_per_trigger: int = UPDATES_PER_TRIGGER,
                    on_packet: Optional[Callable[[Packet, Dict[str, dict]], None]] = None
                    ) -> Dict[str, dict]:
    """所有方法读取**同一**外生采集流；每个包由各方法各自接纳一次并跑固定次数更新。"""
    per_method: Dict[str, dict] = {m: {"admitted": 0, "valid_updates": 0, "skipped_no_data": 0,
                                      "packets": 0} for m in runners}
    for it in stream:
        pkt = it.packet
        if pkt is None:
            continue
        results: Dict[str, dict] = {}
        for m, r in runners.items():
            res = r.run_packet(pkt, n_updates=updates_per_trigger)
            results[m] = res
            agg = per_method[m]
            agg["admitted"] += res["admitted"]
            agg["valid_updates"] += res["valid_updates"]
            agg["skipped_no_data"] += res["skipped_no_data"]
            agg["packets"] += 1
        if on_packet is not None:
            on_packet(pkt, results)
        pkt.expire()          # 更新结束后当前包立即失效
    return per_method


def make_runner(method: str, model: Optional[E4RSSM] = None, seed: int = 0,
                model_cfg: Optional[ModelConfig] = None, **kwargs) -> MethodRunner:
    m = model if model is not None else build_model(model_cfg, None, seed=seed)
    return MethodRunner(method, m, seed=seed, **kwargs)


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="E4 训练自检（短规模）")
    ap.add_argument("--backend", default="toy", choices=["sumo", "toy"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transitions-per-block", type=int, default=200)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--order", default="O1")
    args = ap.parse_args()

    from .sumo_env import make_env

    sched = sequence_for(args.order)[: args.blocks]
    env = make_env(args.backend, regime=sched[0])
    stream = CausalStream(env, sched, transitions_per_block=args.transitions_per_block,
                         updates_trigger_every=100, seed=args.seed)
    model = build_model(ModelConfig.small(), None, seed=args.seed)
    runners = {m: MethodRunner(m, copy.deepcopy(model), seed=args.seed) for m in UPDATING_METHODS}
    out = run_chain_order(runners, stream, updates_per_trigger=5)
    print(json.dumps(out, indent=2))
    for m, r in runners.items():
        print(m, "valid_updates=", r.valid_optimizer_updates, "last_loss=",
              {k: round(v, 4) for k, v in r.last_loss_terms.items() if k != "valid_targets"})
    env.close()
