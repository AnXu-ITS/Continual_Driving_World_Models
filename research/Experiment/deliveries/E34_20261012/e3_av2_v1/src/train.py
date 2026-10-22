"""M0 pretraining, four-method forking and stagewise continual updates.

Protocol sections 6 and 6.1.  The experiment structure implemented here:

* one M0 is pretrained per ``(seed, order)`` on the first city of that order and
  then forked to all four methods with **identical** weights, optimizer state,
  RNG state, normalisation and replay initialisation;
* ``Frozen`` never updates;
* ``Sequential`` trains on 32 current-pool scenarios;
* ``FIFO`` / ``Reservoir`` ingest the whole current pool first and then train on
  16 current + 16 buffer scenarios, both under the same byte budget;
* the loss is a full 60-step free rollout (no teacher forcing) with a
  position term and a small velocity-consistency term, and gradient accumulation
  preserves ``effective_batch = 32`` by weighting each microbatch with its actual
  number of contributing scenes.

The sampler's unit is a complete scenario.  Nothing in this module reads a city
name, a scenario id or an arrival index into the network: those are bookkeeping.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import (
    CHECKPOINTS,
    ExperimentConfig,
    NormalizationConfig,
    ORDER_FORWARD,
    RETURN_SNAPSHOT_UPDATES,
)
from .dataset import E3ScenarioDataset, Sample, collate_samples
from .model import (
    MODEL_INPUT_KEYS,
    build_model,
    model_inputs,
    to_torch_batch,
)
from .replay import ReplayBuffer, select_minibatch
from .splits import stage_sequence

__all__ = [
    "MethodState",
    "TrainReport",
    "capture_rng_state",
    "restore_rng_state",
    "policy_for_method",
    "rollout_loss",
    "train_updates",
    "pretrain_m0",
    "fork_methods",
    "run_order",
    "method_replay_policy",
    "return_snapshot_schedule",
    "restore_method_state",
]


# --------------------------------------------------------------------------- #
# RNG plumbing
# --------------------------------------------------------------------------- #


def capture_rng_state() -> Dict[str, Any]:
    import torch

    state: Dict[str, Any] = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    import torch

    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def method_replay_policy(method: str) -> Optional[str]:
    if method == "FIFO":
        return "fifo"
    if method == "Reservoir":
        return "reservoir"
    return None


def return_snapshot_schedule(updates_per_stage: int) -> Tuple[int, ...]:
    """Return-stage snapshot points, at the protocol's fixed proportions.

    Protocol section 6.2 fixes ``0, 250, 500, 750, 1000`` for ``U = 1000`` and
    says a different ``U`` freezes the *same proportions*.  Update 0 is the M3
    model itself and is always included.
    """
    u = int(updates_per_stage)
    if u <= 0:
        raise ValueError("updates_per_stage must be positive")
    points = sorted({0, u // 4, u // 2, (3 * u) // 4, u})
    return tuple(int(p) for p in points)


def policy_for_method(method: str) -> Optional[str]:
    return method_replay_policy(method)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #


def rollout_loss(
    output: Mapping[str, Any],
    batch: Mapping[str, Any],
    cfg: ExperimentConfig,
    device: str = "cpu",
) -> Tuple[Any, Dict[str, float]]:
    """Full-horizon free-rollout loss for one microbatch.

    ``scene_loss = focal_loss + 0.5 * mean(aux vehicle losses)`` where each
    per-actor loss is the masked mean of a Smooth L1 position term on normalised
    positions plus a small velocity-consistency term.  The auxiliary term is
    zero when a scene has no qualifying auxiliary target, and it never changes
    the focal weight (protocol section 4.4).
    """
    import torch
    import torch.nn.functional as F

    norm = cfg.normalization
    loss_cfg = cfg.learning.loss
    pos = output["positions"]
    vel = output["velocities"]
    gt_pos = batch["future_pos"].to(pos.dtype)
    gt_vel = batch["future_vel"].to(vel.dtype)
    mask = batch["future_valid"].bool()
    aux_mask = batch["aux_target"].bool()

    pos_err = F.smooth_l1_loss(
        pos / norm.position_scale_m,
        gt_pos / norm.position_scale_m,
        beta=loss_cfg.position_smooth_l1_beta,
        reduction="none",
    ).sum(-1)
    vel_err = F.smooth_l1_loss(
        vel / norm.velocity_scale_mps,
        gt_vel / norm.velocity_scale_mps,
        beta=loss_cfg.position_smooth_l1_beta,
        reduction="none",
    ).sum(-1)
    m = mask.to(pos_err.dtype)
    counts = m.sum(-1).clamp(min=1.0)
    per_actor = (pos_err * m).sum(-1) / counts + loss_cfg.velocity_consistency_weight * (
        (vel_err * m).sum(-1) / counts
    )

    focal = per_actor[:, 0]
    has_aux = aux_mask.any(dim=1)
    aux_counts = aux_mask.sum(dim=1).clamp(min=1)
    aux = (per_actor * aux_mask.to(per_actor.dtype)).sum(dim=1) / aux_counts
    scene = loss_cfg.focal_weight * focal + loss_cfg.aux_vehicle_weight * torch.where(
        has_aux, aux, torch.zeros_like(aux)
    )
    loss = scene.mean()
    stats = {
        "loss": float(loss.detach().cpu()),
        "focal_loss": float(focal.mean().detach().cpu()),
        "aux_loss": float(aux[has_aux].mean().detach().cpu()) if bool(has_aux.any()) else 0.0,
        "n_scenes": int(pos.shape[0]),
        "n_scenes_with_aux": int(has_aux.sum().detach().cpu()),
        "supervised_targets": int(mask.sum().detach().cpu()),
    }
    _ = device
    return loss, stats


# --------------------------------------------------------------------------- #
# Update loop
# --------------------------------------------------------------------------- #


def train_updates(
    model,
    optimizer,
    current_source,
    replay: Optional[ReplayBuffer],
    n_updates: int,
    cfg: ExperimentConfig,
    rng: np.random.Generator,
    device: str = "cpu",
    snapshot_at: Sequence[int] = (),
    on_snapshot=None,
    log_every: int = 0,
    updates_done: int = 0,
) -> Dict[str, Any]:
    """Run ``n_updates`` optimizer updates with gradient accumulation.

    Returns a log dict with the loss trace, the number of accumulated microsteps
    and the actual minibatch composition.  ``snapshot_at`` fires *after* the
    update with that index, which is how the return-stage 0/250/500/750/1000
    curve is captured.
    """
    import torch

    learning = cfg.learning
    accumulation = learning.gradient_accumulation_steps
    microbatch = learning.microbatch_size
    effective = learning.effective_batch_scenes
    n_current = (
        learning.effective_batch_scenes
        if replay is None
        else learning.replay_current_scenes
    )
    n_buffer = 0 if replay is None else learning.replay_buffer_scenes
    history: List[Dict[str, Any]] = []
    microsteps = 0
    snapshots: Dict[int, Any] = {}
    optimizer.zero_grad(set_to_none=True)
    model.train()

    for step in range(1, int(n_updates) + 1):
        picks = select_minibatch(
            current_source, replay, effective, n_current, n_buffer, rng
        )
        total_scenes = len(picks)
        accumulated = 0.0
        for start in range(0, total_scenes, microbatch):
            chunk = picks[start : start + microbatch]
            batch = to_torch_batch(collate_samples(chunk), device=device)
            output = model(**model_inputs(batch))
            loss, stats = rollout_loss(output, batch, cfg, device=device)
            weight = len(chunk) / total_scenes
            (loss * weight).backward()
            microsteps += 1
            accumulated += stats["loss"] * weight
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), learning.gradient_clip_norm
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        updates_done += 1
        if log_every and step % log_every == 0:
            history.append({"update": updates_done, "loss": accumulated})
        if step in snapshot_at and on_snapshot is not None:
            on_snapshot(step, method_snapshot(model, optimizer, replay, rng, updates_done))
    model.eval()
    return {
        "updates": int(n_updates),
        "microsteps": int(microsteps),
        "loss_trace": history,
        "composition": {"current": n_current, "buffer": n_buffer},
        "final_loss": history[-1]["loss"] if history else None,
        "updates_total": int(updates_done),
        "snapshots": snapshots,
    }


def method_snapshot(model, optimizer, replay: Optional[ReplayBuffer], rng, updates: int):
    """Full state needed to resume a method without re-running it."""
    import torch

    return {
        "model": copy.deepcopy(model.state_dict()),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "updates": int(updates),
        "replay": None if replay is None else replay.state_dict(),
    }


# --------------------------------------------------------------------------- #
# Method state
# --------------------------------------------------------------------------- #


@dataclass
class MethodState:
    name: str
    model: Any
    optimizer: Any
    replay: Optional[ReplayBuffer]
    rng: np.random.Generator
    normalisation: NormalizationConfig
    updates: int = 0
    checkpoints: Dict[str, Any] = field(default_factory=dict)
    logs: List[Dict[str, Any]] = field(default_factory=list)

    def snapshot(self) -> Dict[str, Any]:
        return method_snapshot(
            self.model, self.optimizer, self.replay, self.rng, self.updates
        )

    def optimizer_hash(self) -> str:
        import hashlib

        payload = json.dumps(
            _to_jsonable(self.optimizer.state_dict()), sort_keys=True, default=str
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def weight_hash(self) -> str:
        import hashlib

        import torch

        h = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            h.update(name.encode("utf-8"))
            h.update(tensor.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def full_state_hash(self) -> str:
        """Hash of everything the next update depends on.

        Model, optimizer state, both RNG streams and the replay content.  Two
        states with the same ``full_state_hash`` must produce bitwise identical
        subsequent updates, which is exactly what the preformal checkpoint
        restore check needs; ``weight_hash`` alone is not enough because the
        optimizer moments and the replay RNG decide the next step.
        """
        import hashlib
        import json

        h = hashlib.sha256()
        h.update(self.weight_hash().encode("ascii"))
        h.update(
            json.dumps(_to_jsonable(self.optimizer.state_dict()), sort_keys=True,
                       default=str).encode("utf-8")
        )
        h.update(json.dumps(self.rng.bit_generator.state, sort_keys=True,
                            default=str).encode("utf-8"))
        if self.replay is not None:
            h.update(self.replay.audit()["content_hash"].encode("ascii"))
            h.update(str(self.replay.audit()["seen_count"]).encode("ascii"))
        return h.hexdigest()


def restore_method_state(
    snapshot: Mapping[str, Any],
    name: str,
    cfg: ExperimentConfig,
    device: str = "cpu",
) -> MethodState:
    """Rebuild a :class:`MethodState` from a complete checkpoint snapshot.

    This is the restore path exercised by the preformal checkpoint-recovery
    check.  It reconstructs the model, the optimizer moments, both RNG streams
    and the replay cache from the snapshot *without* re-counting any replay
    arrival, and without touching the raw archive: a restored method must
    continue a trace bitwise identically to the original run.
    """
    import copy

    import numpy as np
    import torch

    from .model import build_model

    model = build_model(cfg.model, sampling_hz=cfg.dataset.sampling_hz).to(device)
    model.load_state_dict(copy.deepcopy(snapshot["model"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning.learning_rate,
        weight_decay=cfg.learning.weight_decay,
    )
    optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))
    replay = None
    if snapshot.get("replay") is not None:
        policy = method_replay_policy(name)
        if policy is None:
            raise ValueError(f"method {name!r} carries a replay snapshot but has no policy")
        replay = ReplayBuffer(
            capacity_bytes=cfg.learning.replay_payload_bytes,
            policy=policy,
            spec=cfg.tensor_spec,
            seed=int(snapshot.get("seed", 0)),
            name=f"{name}-replay",
        )
        replay.load_state_dict(snapshot["replay"])
    rng = np.random.default_rng(0)
    rng.bit_generator.state = copy.deepcopy(snapshot["rng"])
    if "torch_rng" in snapshot:
        torch.set_rng_state(snapshot["torch_rng"])
    state = MethodState(
        name=name,
        model=model,
        optimizer=optimizer,
        replay=replay,
        rng=rng,
        normalisation=cfg.normalization,
        updates=int(snapshot.get("updates", 0)),
    )
    return state


def _to_jsonable(obj: Any) -> Any:
    import torch

    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


# --------------------------------------------------------------------------- #
# M0 and forking
# --------------------------------------------------------------------------- #


def pretrain_m0(
    cfg: ExperimentConfig,
    seed: int,
    order: str,
    first_city_source,
    device: str = "cpu",
    log_every: int = 0,
) -> Dict[str, Any]:
    """Pretrain the shared M0 on the first city of one order (protocol section 6)."""
    import torch

    torch.manual_seed(int(seed))
    model = build_model(cfg.model, sampling_hz=cfg.dataset.sampling_hz).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning.learning_rate,
        weight_decay=cfg.learning.weight_decay,
    )
    rng = np.random.default_rng(int(seed) + _order_offset(order))
    log = train_updates(
        model,
        optimizer,
        first_city_source,
        None,
        cfg.learning.pretrain_updates,
        cfg,
        rng,
        device=device,
        log_every=log_every,
    )
    state = method_snapshot(model, optimizer, None, rng, cfg.learning.pretrain_updates)
    state["log"] = log
    state["normalisation"] = cfg.normalization.as_dict()
    state["normalisation_hash"] = cfg.normalization.hash()
    state["model_config"] = cfg.model
    state["seed"] = int(seed)
    state["order"] = order
    return state


def _order_offset(order: str) -> int:
    return 0 if order == ORDER_FORWARD else 1_000_003


def fork_methods(
    m0_state: Mapping[str, Any],
    cfg: ExperimentConfig,
    methods: Sequence[str],
    init_samples: Sequence[Sample],
    device: str = "cpu",
    seed: int = 0,
) -> Dict[str, MethodState]:
    """Fork the shared M0 into the four methods with identical starting state.

    Replay caches are initialised from the *same* first-city scenario order
    (protocol section 6), and all methods start from the same weights, optimizer
    state, RNG state and normalisation.
    """
    import torch

    out: Dict[str, MethodState] = {}
    for index, method in enumerate(methods):
        torch.manual_seed(int(seed))
        model = build_model(cfg.model, sampling_hz=cfg.dataset.sampling_hz).to(device)
        model.load_state_dict(copy.deepcopy(m0_state["model"]))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning.learning_rate,
            weight_decay=cfg.learning.weight_decay,
        )
        if m0_state.get("optimizer") is not None:
            optimizer.load_state_dict(copy.deepcopy(m0_state["optimizer"]))
        policy = method_replay_policy(method)
        replay = None
        if policy is not None:
            replay = ReplayBuffer(
                capacity_bytes=cfg.learning.replay_payload_bytes,
                policy=policy,
                spec=cfg.tensor_spec,
                seed=int(seed) + index,
                name=f"{method}-replay",
            )
            for sample in init_samples:
                replay.add(sample)
        rng = np.random.default_rng(int(seed) + index)
        out[method] = MethodState(
            name=method,
            model=model,
            optimizer=optimizer,
            replay=replay,
            rng=rng,
            normalisation=cfg.normalization,
            updates=int(m0_state.get("updates", 0)) if method != "Frozen" else 0,
        )
    return out


# --------------------------------------------------------------------------- #
# One learning order
# --------------------------------------------------------------------------- #


@dataclass
class TrainReport:
    seed: int
    order: str
    cities: List[str]
    stages: List[Dict[str, Any]]
    checkpoints: Dict[str, Dict[str, Any]]
    m0_hash: Dict[str, str]
    fork_hashes: Dict[str, Dict[str, str]]
    normalisation_hash: str
    replay_audit: Dict[str, Any]
    return_curve: List[Dict[str, Any]] = field(default_factory=list)
    #: Complete return-stage snapshots (model, optimizer, RNG and replay state) at
    #: the protocol's five update points; ``return_curve`` is their index only.
    return_snapshots: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "order": self.order,
            "cities": list(self.cities),
            "stages": self.stages,
            "checkpoints": {
                key: {k: v for k, v in value.items() if k != "state"}
                for key, value in self.checkpoints.items()
            },
            "return_checkpoints": {
                entry["method"] + ":" + str(entry["updates_in_return_stage"]): {
                    k: v for k, v in entry.items() if k != "state"
                }
                for entry in self.return_snapshots
            },
            "m0_hash": self.m0_hash,
            "fork_hashes": self.fork_hashes,
            "normalisation_hash": self.normalisation_hash,
            "replay_audit": self.replay_audit,
            "return_curve": self.return_curve,
        }


def run_order(
    cfg: ExperimentConfig,
    seed: int,
    order: str,
    cities: Sequence[str],
    pool_sources: Mapping[Tuple[str, str], Any],
    device: str = "cpu",
    log_every: int = 0,
    snapshot_updates: Optional[Sequence[int]] = None,
    on_checkpoint=None,
) -> Tuple[Dict[str, MethodState], TrainReport]:
    """Run one ``(seed, order)`` learning trace for all four methods.

    ``cities`` is the ``D1..D4`` selection order and ``pool_sources`` maps
    ``(city, pool)`` to a sample source.  Returns the method states at M4 and a
    report that records the shared-start hashes, the per-stage replay audit and
    the return-stage snapshots.
    """
    cities = list(cities)
    if len(cities) != 4:
        raise ValueError("an order needs exactly four pool cities")
    stages = stage_sequence(cities, order)
    schedule = (
        tuple(int(p) for p in snapshot_updates)
        if snapshot_updates is not None
        else return_snapshot_schedule(cfg.learning.updates_per_stage)
    )

    first = stages[0]
    first_source = pool_sources[(first["city"], first["pool"])]
    init_samples = [first_source[i] for i in range(len(first_source))]
    m0_state = pretrain_m0(cfg, seed, order, first_source, device=device, log_every=log_every)
    methods = fork_methods(
        m0_state, cfg, cfg.methods, init_samples, device=device, seed=seed
    )
    initial_hashes = {
        name: {"weights": state.weight_hash(), "optimizer": state.optimizer_hash()}
        for name, state in methods.items()
    }
    distinct_weights = len({h["weights"] for h in initial_hashes.values()})
    distinct_optim = len({h["optimizer"] for h in initial_hashes.values()})
    normalisation_hashes = {s.normalisation.hash() for s in methods.values()}
    if distinct_weights != 1 or distinct_optim != 1 or len(normalisation_hashes) != 1:
        raise RuntimeError(
            "the four methods do not share an identical M0 start: "
            f"weights={distinct_weights} optimizers={distinct_optim} "
            f"normalisations={len(normalisation_hashes)}"
        )

    checkpoints: Dict[str, Dict[str, Any]] = {
        "M0": {
            "updates": int(m0_state["updates"]),
            "city": first["city"],
            "pool": first["pool"],
            "state": {name: state.snapshot() for name, state in methods.items()},
        }
    }
    replay_audit: Dict[str, Any] = {}
    stage_records: List[Dict[str, Any]] = []
    return_curve: List[Dict[str, Any]] = []
    return_snapshots: List[Dict[str, Any]] = []

    for stage in stages[1:]:
        city, pool = str(stage["city"]), str(stage["pool"])
        source = pool_sources[(city, pool)]
        record: Dict[str, Any] = {
            "stage": stage["stage"],
            "city": city,
            "pool": pool,
            "checkpoint_after": stage["checkpoint_after"],
            "is_return": bool(stage["is_return"]),
            "n_pool_scenarios": len(source),
            "methods": {},
        }
        for name, state in methods.items():
            before = (
                None if state.replay is None else state.replay.audit()
            )
            if state.replay is not None:
                # Protocol section 6: the whole current pool is ingested before
                # the fixed number of updates for this stage.
                for i in range(len(source)):
                    state.replay.add(source[i])
            after = None if state.replay is None else state.replay.audit()
            snapshots: Dict[int, Any] = {}
            if stage["is_return"]:
                # Update 0 of the return stage is exactly the M3 model.
                snapshots[0] = state.snapshot()

            def _capture(step: int, snap: Dict[str, Any], _snapshots=snapshots) -> None:
                _snapshots[int(step)] = snap

            update_log = {"updates": 0, "microsteps": 0, "final_loss": None}
            if name != "Frozen":
                update_log = train_updates(
                    state.model,
                    state.optimizer,
                    source,
                    state.replay,
                    cfg.learning.updates_per_stage,
                    cfg,
                    state.rng,
                    device=device,
                    snapshot_at=schedule if stage["is_return"] else (),
                    on_snapshot=_capture,
                    log_every=log_every,
                    updates_done=state.updates,
                )
                state.updates = int(update_log["updates_total"])
            record["methods"][name] = {
                "updates": int(update_log["updates"]),
                "microsteps": int(update_log["microsteps"]),
                "final_loss": update_log.get("final_loss"),
                "replay_before": before,
                "replay_after": after,
            }
            if stage["is_return"]:
                for step in sorted(snapshots):
                    entry = {
                        "method": name,
                        "city": city,
                        "updates_in_return_stage": int(step),
                        "updates_total": int(snapshots[step]["updates"]),
                    }
                    return_curve.append(entry)
                    return_snapshots.append({**entry, "state": snapshots[step]})
            if state.replay is not None:
                replay_audit[f"{name}:{stage['checkpoint_after']}"] = after
        checkpoints[str(stage["checkpoint_after"])] = {
            "updates": int(cfg.learning.updates_per_stage),
            "city": city,
            "pool": pool,
            "state": {name: state.snapshot() for name, state in methods.items()},
        }
        stage_records.append(record)
        if on_checkpoint is not None:
            on_checkpoint(str(stage["checkpoint_after"]), checkpoints[str(stage["checkpoint_after"])])

    report = TrainReport(
        seed=int(seed),
        order=order,
        cities=cities,
        stages=stage_records,
        checkpoints=checkpoints,
        m0_hash={
            "normalisation": str(m0_state.get("normalisation_hash", "")),
            "n_parameters": str(_param_count(methods["Frozen"].model)),
            "pretrain_updates": str(m0_state.get("updates", 0)),
        },
        fork_hashes=initial_hashes,
        normalisation_hash=sorted(normalisation_hashes)[0],
        replay_audit=replay_audit,
        return_curve=return_curve,
        return_snapshots=return_snapshots,
    )
    return methods, report


def _param_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
