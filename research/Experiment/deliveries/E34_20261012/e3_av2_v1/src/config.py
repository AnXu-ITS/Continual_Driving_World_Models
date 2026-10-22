"""Resolved executable configuration for the E3_AV2_v1 experiment.

The design protocol (``E3_Argoverse2_Continual_Prediction_Protocol.md``,
E3-AV2-DESIGN-v1.0) carries a *draft* YAML in section 14.  That YAML is a design
specification, not an executable config: this module turns it into frozen
dataclasses with the remaining implementation choices resolved and recorded.

Nothing here performs research decisions that the protocol reserved for a
recorded development decision (city set, panel sizes, replay budget, model
width).  Where the protocol is silent the choice is made explicit in
``protocol/implementation_notes.md`` and materialised as a field default here.

Hard rule enforced by this module: ``writing_authorized`` must be ``False``.
Any run entry point calls :func:`guard_writing_disabled` before doing work.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Fixed protocol constants (protocol sections 3.3, 4.3, 5.2)
# --------------------------------------------------------------------------- #

#: Window geometry: 50 history samples, origin at index 49, 60 future samples.
HISTORY_STEPS: int = 50
FUTURE_STEPS: int = 60
TOTAL_STEPS: int = HISTORY_STEPS + FUTURE_STEPS  # 110
ORIGIN_INDEX: int = HISTORY_STEPS - 1  # t = 49
FUTURE_START_INDEX: int = HISTORY_STEPS  # 50
FUTURE_END_INDEX: int = TOTAL_STEPS  # exclusive -> 110

#: Per-actor state vector layout, protocol section 5.1.
STATE_COMPONENTS: Tuple[str, ...] = ("x", "y", "vx", "vy", "sin_h", "cos_h")
STATE_DIM: int = len(STATE_COMPONENTS)  # 6

#: Map point feature layout, protocol section 5.2.
MAP_POINT_COMPONENTS: Tuple[str, ...] = ("x", "y", "tx", "ty")
MAP_POINT_DIM: int = len(MAP_POINT_COMPONENTS)  # 4

#: Map polyline attribute layout: (kind, lane type, intersection flag).
MAP_ATTR_COMPONENTS: Tuple[str, ...] = ("kind", "lane_type", "is_intersection")
MAP_ATTR_DIM: int = len(MAP_ATTR_COMPONENTS)  # 3

#: Object-type codes stored as ``uint8``.  Index 0 is reserved for padding.
OBJECT_TYPE_CODES: Dict[str, int] = {
    "none": 0,
    "vehicle": 1,
    "pedestrian": 2,
    "motorcyclist": 3,
    "cyclist": 4,
    "bus": 5,
    "static": 6,
    "background": 7,
    "construction": 8,
    "riderless_bicycle": 9,
    "unknown": 10,
}
OBJECT_TYPE_NAMES: Tuple[str, ...] = tuple(
    sorted(OBJECT_TYPE_CODES, key=OBJECT_TYPE_CODES.__getitem__)
)
N_OBJECT_TYPES: int = len(OBJECT_TYPE_CODES)

#: Map polyline kind codes.
POLYLINE_KIND_CODES: Dict[str, int] = {"pad": 0, "lane": 1, "crosswalk": 2}
#: Lane-type codes (AV2 ``LaneType``); 0 is ``n/a``.
LANE_TYPE_CODES: Dict[str, int] = {"n/a": 0, "VEHICLE": 1, "BIKE": 2, "BUS": 3}

#: Research roles (protocol section 3.1).
ROLES: Tuple[str, ...] = (
    "development_train",
    "development_eval",
    "preformal_dev",
    "formal_training",
    "formal_evaluation",
    "unused",
)
#: Roles that supply gradient updates.
TRAINING_ROLES: Tuple[str, ...] = ("development_train", "formal_training")
#: Training pools inside ``formal_training`` (protocol section 4.2).
POOLS: Tuple[str, ...] = ("core", "return")

#: Method matrix (protocol section 6).
METHODS: Tuple[str, ...] = ("Frozen", "Sequential", "FIFO", "Reservoir")
REPLAY_METHODS: Tuple[str, ...] = ("FIFO", "Reservoir")
UPDATING_METHODS: Tuple[str, ...] = ("Sequential", "FIFO", "Reservoir")

#: Learning orders (protocol section 6).
ORDER_FORWARD: str = "forward_then_first_city_return"  # D1 D2 D3 D4 D1_return
ORDER_REVERSE: str = "reverse_then_first_city_return"  # D4 D3 D2 D1 D4_return
ORDERS: Tuple[str, ...] = (ORDER_FORWARD, ORDER_REVERSE)

#: Checkpoint labels (protocol section 6.2).
CHECKPOINTS: Tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4")
PRIMARY_CHECKPOINT: str = "M3"
RETURN_SNAPSHOT_UPDATES: Tuple[int, ...] = (0, 250, 500, 750, 1000)

#: Aggregate soft cap: an experiment-level safety net, not a protocol number.
_SLOT_TENSOR_SPEC: Tuple[Tuple[str, str, Tuple[int, ...]], ...] = (
    ("actor_states", "float32", (24, 110, 6)),
    ("actor_valid", "bool", (24, 110)),
    ("actor_type", "uint8", (24,)),
    ("aux_target", "bool", (24,)),
    ("map_points", "float32", (64, 20, 4)),
    ("map_point_valid", "bool", (64, 20)),
    ("map_attrs", "uint8", (64, 3)),
    ("map_polyline_valid", "bool", (64,)),
)


@dataclass(frozen=True)
class TensorSpec:
    """Shape/dtype contract for one deterministic preprocessed replay slot.

    Protocol section 7.1 lists exactly these eight arrays.  The byte size of a
    slot is **computed** from the real ``numpy`` buffers (see
    :meth:`slot_nbytes`); nothing in this code base may hardcode 88,064 bytes or
    1,135 slots.  Adding a field changes the size and therefore the capacity.
    """

    actor_slots: int = 24
    total_steps: int = TOTAL_STEPS
    state_dim: int = STATE_DIM
    map_polylines: int = 64
    points_per_polyline: int = 20
    map_point_dim: int = MAP_POINT_DIM
    map_attr_dim: int = MAP_ATTR_DIM

    # -- shape helpers ---------------------------------------------------- #
    @property
    def shapes(self) -> Dict[str, Tuple[int, ...]]:
        return {
            "actor_states": (self.actor_slots, self.total_steps, self.state_dim),
            "actor_valid": (self.actor_slots, self.total_steps),
            "actor_type": (self.actor_slots,),
            "aux_target": (self.actor_slots,),
            "map_points": (
                self.map_polylines,
                self.points_per_polyline,
                self.map_point_dim,
            ),
            "map_point_valid": (self.map_polylines, self.points_per_polyline),
            "map_attrs": (self.map_polylines, self.map_attr_dim),
            "map_polyline_valid": (self.map_polylines,),
        }

    @property
    def dtypes(self) -> Dict[str, str]:
        return {
            "actor_states": "float32",
            "actor_valid": "bool",
            "actor_type": "uint8",
            "aux_target": "bool",
            "map_points": "float32",
            "map_point_valid": "bool",
            "map_attrs": "uint8",
            "map_polyline_valid": "bool",
        }

    # -- real byte accounting --------------------------------------------- #
    def empty_slot(self) -> Dict[str, Any]:
        """Allocate one zeroed slot using real ``numpy`` buffers."""
        import numpy as np

        out: Dict[str, Any] = {}
        for name, dtype in self.dtypes.items():
            out[name] = np.zeros(self.shapes[name], dtype=np.dtype(dtype))
        return out

    def slot_nbytes(self) -> int:
        """Bytes billed per replay slot, summed from actual buffer ``nbytes``."""
        return sum(int(arr.nbytes) for arr in self.empty_slot().values())

    def capacity_slots(self, budget_bytes: int) -> int:
        """How many whole slots fit into ``budget_bytes`` (floor division)."""
        n = self.slot_nbytes()
        if n <= 0:  # pragma: no cover - defensive
            raise ValueError("slot size must be positive")
        return int(budget_bytes) // n

    def validate(self) -> None:
        if self.total_steps != TOTAL_STEPS:
            raise ValueError(
                f"total_steps must be {TOTAL_STEPS} (50 history + 60 future), "
                f"got {self.total_steps}"
            )
        if self.state_dim != STATE_DIM:
            raise ValueError(f"state_dim must be {STATE_DIM}, got {self.state_dim}")
        if self.actor_slots < 1:
            raise ValueError("actor_slots must be >= 1 (focal always present)")


def default_tensor_spec(
    actor_slots: int = 24,
    map_polylines: int = 64,
    points_per_polyline: int = 20,
) -> TensorSpec:
    spec = TensorSpec(
        actor_slots=actor_slots,
        map_polylines=map_polylines,
        points_per_polyline=points_per_polyline,
    )
    spec.validate()
    return spec


# --------------------------------------------------------------------------- #
# Configuration dataclasses
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NormalizationConfig:
    """Fixed physical scales, shared byte-for-byte by all four methods.

    Protocol section 5.1 forbids estimating mean/variance from all future
    cities.  These are predetermined physical scales, so the normalisation is
    identical for every method, seed and order and is part of the M0 fork
    contract.
    """

    position_scale_m: float = 50.0
    velocity_scale_mps: float = 15.0
    source: str = "predetermined_physical_scale"

    def as_dict(self) -> Dict[str, float]:
        return {
            "position_scale_m": float(self.position_scale_m),
            "velocity_scale_mps": float(self.velocity_scale_mps),
        }

    def hash(self) -> str:
        return _sha256_json(self.as_dict())


@dataclass(frozen=True)
class DatasetConfig:
    name: str = "argoverse2_motion_forecasting"
    root: str = r"C:\E34_data\av2_motion"
    train_source: str = "official_train"
    formal_eval_source: str = "official_val"
    official_test_use: bool = False
    target_type: str = "focal_vehicle"
    history_steps: int = HISTORY_STEPS
    future_steps: int = FUTURE_STEPS
    sampling_hz: int = 10
    city_preference: Tuple[str, ...] = ("PIT", "MIA", "ATX", "DTW", "PAO", "WDC")
    n_cities: int = 4
    core_per_city_target: int = 4000
    return_per_city_target: int = 4000
    eval_per_city_target: int = 1000
    dev_train_per_city_target: int = 1000
    dev_eval_per_city_target: int = 250
    preformal_per_city_target: int = 64
    min_eval_per_city: int = 300
    min_train_pool_per_city: int = 1000
    # -- implementation choices (see implementation_notes.md) ------------- #
    max_neighbour_distance_m: float = 100.0
    min_history_valid_points: int = 10
    require_full_future: bool = True
    strict_observed_segment: bool = True
    timestamp_tolerance_s: float = 1e-3
    map_search_roots: Tuple[str, ...] = ()
    allow_shared_fallback_map: bool = False
    shared_fallback_map_path: Optional[str] = None
    split_salt: str = "E3_AV2_v1"
    hash_group_count: int = 256
    group_mode: str = "auto"  # auto | slice_id | map_sha | hash_bucket
    cache_size: int = 256

    def __post_init__(self) -> None:
        if self.history_steps != HISTORY_STEPS or self.future_steps != FUTURE_STEPS:
            raise ValueError(
                "E3 fixes a 50-history / 60-future window; do not change it in "
                "a config file (protocol section 3.3)."
            )
        if self.official_test_use:
            raise ValueError("E3 does not use the official test split (section 3.1)")
        if self.group_mode not in ("auto", "slice_id", "map_sha", "hash_bucket"):
            raise ValueError(f"unknown group_mode {self.group_mode!r}")


@dataclass(frozen=True)
class ModelConfig:
    actor_slots: int = 24
    history_hidden: int = 128
    attention_layers: int = 2
    attention_heads: int = 4
    map_polylines: int = 64
    points_per_polyline: int = 20
    output_modes: int = 1
    future_teacher_forcing: bool = False
    map_pool_width: int = 128
    decoder_hidden: int = 128
    ffn_expansion: int = 4
    polyline_gru_layers: int = 1
    dropout: float = 0.0
    position_increment_uses_v_next: bool = True
    type_embed_dim: int = 128

    def __post_init__(self) -> None:
        if self.output_modes != 1:
            raise ValueError("E3 outputs a single deterministic mode (section 5.3)")
        if self.future_teacher_forcing:
            raise ValueError("E3 trains a full free rollout (section 5.4)")
        if self.attention_heads != 4 or self.history_hidden != 128:
            raise ValueError(
                "protocol section 5.3 fixes hidden=128 and 4 attention heads"
            )


@dataclass(frozen=True)
class LossConfig:
    """Loss weights.  Development-determined, identical for all four methods."""

    position_smooth_l1_beta: float = 1.0
    velocity_consistency_weight: float = 0.1
    aux_vehicle_weight: float = 0.5
    focal_weight: float = 1.0


@dataclass(frozen=True)
class LearningConfig:
    mode: str = "stagewise"
    orders: Tuple[str, ...] = ORDERS
    pretrain_updates: int = 1000
    updates_per_stage: int = 1000
    effective_batch_scenes: int = 32
    replay_current_scenes: int = 16
    replay_buffer_scenes: int = 16
    replay_payload_bytes: int = 100_000_000
    optimizer: str = "AdamW"
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 10.0
    formal_seeds: Tuple[int, ...] = (71001, 71002, 71003, 71004, 71005)
    development_seeds: Tuple[int, ...] = (71101, 71102)
    preformal_seed: int = 71201
    microbatch_size: int = 8
    device: str = "cpu"
    num_workers: int = 0  # never >0: Loader workers break under the file sandbox
    amp: bool = False
    loss: LossConfig = field(default_factory=LossConfig)
    #: ``protocol`` keeps the frozen 32 = 16 + 16 composition.  ``unit_test_micro``
    #: and ``development_micro`` shrink the effective batch proportionally for
    #: mechanics tests and smoke runs; they must never be used for reported
    #: numbers, and the profile name travels with every produced record.
    scale_profile: str = "protocol"

    def __post_init__(self) -> None:
        if self.scale_profile == "protocol":
            if (self.replay_current_scenes, self.replay_buffer_scenes) != (16, 16):
                raise ValueError(
                    "replay methods use 16 current + 16 buffer = effective batch 32 "
                    "(protocol section 6.1)"
                )
            if self.effective_batch_scenes != 32:
                raise ValueError("the protocol effective batch is 32 scenes")
        else:
            if self.replay_current_scenes + self.replay_buffer_scenes != (
                self.effective_batch_scenes
            ):
                raise ValueError(
                    "current + buffer must equal the effective batch in every profile"
                )
        if self.effective_batch_scenes % self.microbatch_size != 0:
            raise ValueError(
                "microbatch_size must divide effective_batch_scenes so that "
                "gradient accumulation preserves the effective batch"
            )
        if self.mode != "stagewise":
            raise ValueError("E3 uses the stagewise protocol (section 6)")
        if self.replay_payload_bytes <= 0:
            raise ValueError("replay payload budget must be positive")

    @property
    def gradient_accumulation_steps(self) -> int:
        return self.effective_batch_scenes // self.microbatch_size

    def tensor_spec(self, model: "ModelConfig") -> TensorSpec:
        return default_tensor_spec(
            actor_slots=model.actor_slots,
            map_polylines=model.map_polylines,
            points_per_polyline=model.points_per_polyline,
        )

    def replay_capacity_slots(self, model: "ModelConfig") -> int:
        return self.tensor_spec(model).capacity_slots(self.replay_payload_bytes)


@dataclass(frozen=True)
class AnalysisConfig:
    primary_metric: str = "focal_ADE_m"
    primary_checkpoint: str = "M3_before_return"
    primary_contrast: str = "FIFO_minus_Reservoir_old_three_cities"
    forgetting_baseline: str = "first_learned_checkpoint"
    bootstrap: str = "paired_crossed_seed_and_provenance_group"
    resamples: int = 10000
    rng: int = 91301
    equivalence_claims: bool = False
    interval: Tuple[float, float] = (2.5, 97.5)

    def __post_init__(self) -> None:
        if self.equivalence_claims:
            raise ValueError("E3 makes no equivalence claims (section 9.2)")


@dataclass(frozen=True)
class CompletionConfig:
    terminal_state: str = "WAITING_FOR_USER_OPTIMIZATION"
    manuscript_write: bool = False
    next_action: str = "await_user_review"


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: str = "E3_AV2_v1"
    status: str = "DESIGN_NOT_FROZEN"
    writing_authorized: bool = False
    preserve_e1_e2: bool = True
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    methods: Tuple[str, ...] = METHODS
    completion: CompletionConfig = field(default_factory=CompletionConfig)
    data_dir: str = ""
    results_dir: str = ""

    def __post_init__(self) -> None:
        if self.writing_authorized:
            raise ValueError(
                "writing_authorized must remain False for E3_AV2_v1 "
                "(WORKFLOW_CONTROL.json, protocol section 0)"
            )
        if tuple(self.methods) != METHODS:
            raise ValueError(
                f"E3 fixes exactly the four methods {METHODS}; got {self.methods}"
            )
        if self.completion.manuscript_write:
            raise ValueError("manuscript_write must remain False")

    # -- derived helpers --------------------------------------------------- #
    @property
    def tensor_spec(self) -> TensorSpec:
        return self.learning.tensor_spec(self.model)

    @property
    def replay_capacity_slots(self) -> int:
        return self.tensor_spec.capacity_slots(self.learning.replay_payload_bytes)

    @property
    def normalization(self) -> NormalizationConfig:
        return NormalizationConfig()

    def resolved_dict(self) -> Dict[str, Any]:
        return _to_jsonable(self)

    def hash(self) -> str:
        """Stable protocol hash of the fully resolved config."""
        return _sha256_json(self.resolved_dict())

    def to_yaml(self) -> str:
        import yaml

        return yaml.safe_dump(self.resolved_dict(), sort_keys=True)


# --------------------------------------------------------------------------- #
# YAML loading
# --------------------------------------------------------------------------- #


class ConfigError(ValueError):
    """Raised when a config file carries unknown or forbidden fields."""


def _coerce_tuple(value: Any) -> Tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    raise ConfigError(f"expected a list, got {type(value).__name__}")


def _build(cls: type, data: Mapping[str, Any], path: str = "") -> Any:
    """Recursively build a frozen dataclass from a mapping, fail-closed.

    Unknown keys are an error: protocol section 7 (freeze checklist) requires
    that no field of the executable config is left unparsed or silently ignored.
    """
    from typing import get_type_hints

    if not isinstance(data, Mapping):
        raise ConfigError(f"{path or cls.__name__}: expected a mapping")
    hints = get_type_hints(cls)
    defaults = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(defaults))
    if unknown:
        raise ConfigError(
            f"unknown config field(s) at {path or cls.__name__}: {unknown}"
        )
    kwargs: Dict[str, Any] = {}
    for name, value in data.items():
        ftype = hints.get(name)
        if isinstance(ftype, type) and is_dataclass(ftype) and isinstance(value, Mapping):
            kwargs[name] = _build(ftype, value, f"{path}{name}.")
        elif isinstance(value, list) and not isinstance(
            getattr(cls, name, None), property
        ):
            kwargs[name] = _coerce_tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: Optional[str | Path] = None) -> ExperimentConfig:
    """Load a resolved config from YAML, overlaying it on the defaults."""
    if path is None:
        return ExperimentConfig()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config file not found: {p}")
    import yaml

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return config_from_dict(raw)


def config_from_dict(raw: Mapping[str, Any]) -> ExperimentConfig:
    """Build an :class:`ExperimentConfig` from a (possibly partial) mapping."""
    data = dict(raw)
    # The draft YAML in protocol section 14 carries bookkeeping keys that are
    # not part of the executable surface; they are validated instead of stored.
    if data.get("preserve_e1_e2") is False:
        raise ConfigError("E1/E2 must stay read-only (preserve_e1_e2=False)")
    data.pop("preserve_e1_e2", None)
    # ``completion`` is the frozen terminal state declaration; it is validated
    # by CompletionConfig rather than carried as an executable knob.
    completion = data.pop("completion", None)
    if completion is not None:
        _build(CompletionConfig, completion, "completion.")
    learning = dict(data.get("learning", {}))
    analysis = dict(data.get("analysis", {}))
    if "primary_metric" in learning:
        analysis.setdefault("primary_metric", learning.pop("primary_metric"))
    data["learning"] = learning
    if analysis:
        data["analysis"] = analysis
    # Section 14 stores "methods" at the top level; keep that spelling.
    return _build(ExperimentConfig, data)


def guard_writing_disabled(cfg: ExperimentConfig, workflow_control: Optional[Path] = None):
    """Fail closed if any writing/export switch is on.

    Protocol section 13 requires that the experimental program cannot modify a
    protected manuscript and that post-processing has no paper-output exit.
    """
    if cfg.writing_authorized:
        raise PermissionError("writing_authorized is True; E3 must not write prose")
    if cfg.completion.manuscript_write:
        raise PermissionError("manuscript_write is True; refusing to continue")
    if workflow_control is None:
        candidate = Path(__file__).resolve().parents[2] / ".research" / "WORKFLOW_CONTROL.json"
        workflow_control = candidate if candidate.exists() else None
    if workflow_control is not None and Path(workflow_control).exists():
        wc = json.loads(Path(workflow_control).read_text(encoding="utf-8"))
        if wc.get("writing_authorized") is True:
            raise PermissionError("WORKFLOW_CONTROL.writing_authorized is True")
        if wc.get("manuscript_export_enabled") is True:
            raise PermissionError("WORKFLOW_CONTROL.manuscript_export_enabled is True")
        if wc.get("mode") not in (None, "experiments_only"):
            raise PermissionError(f"unexpected WORKFLOW_CONTROL mode {wc.get('mode')!r}")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def default_config(**overrides: Any) -> ExperimentConfig:
    """Convenience constructor used by tests and development scripts."""
    return ExperimentConfig(**overrides)


def micro_scale_config(
    effective_batch_scenes: int = 4,
    microbatch_size: int = 4,
    pretrain_updates: int = 1,
    updates_per_stage: int = 1,
    replay_payload_bytes: int = 100_000_000,
    profile: str = "unit_test_micro",
    **overrides: Any,
) -> ExperimentConfig:
    """Shrink the batch/update budget for mechanics tests and smoke runs.

    The scientific window, the four-method matrix and the models stay untouched;
    only the batch composition and the update counts shrink proportionally.  The
    profile name is carried in the config so a record produced with it can never
    be mistaken for a protocol-scale result.
    """
    half = max(1, int(effective_batch_scenes) // 2)
    learning = LearningConfig(
        pretrain_updates=int(pretrain_updates),
        updates_per_stage=int(updates_per_stage),
        effective_batch_scenes=int(effective_batch_scenes),
        replay_current_scenes=half,
        replay_buffer_scenes=int(effective_batch_scenes) - half,
        replay_payload_bytes=int(replay_payload_bytes),
        microbatch_size=int(microbatch_size),
        scale_profile=profile,
    )
    return ExperimentConfig(learning=learning, **overrides)
