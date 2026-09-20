"""配置加载：dataclass + 可选 YAML 合并。

保持单一事实来源；正式主比较前调用 :func:`freeze` 写入 JSON，确保解封后不再变。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class EnvConfig:
    name: str = "toy_ramp_merge"
    history_steps: int = 10
    prediction_steps: int = 15
    dt: float = 0.2
    max_episode_steps: int = 150
    regime_a: str = "yield"
    regime_b: str = "no_yield"
    lead_gap: float = 32.0
    lane_change_mode: int = 256


@dataclass
class ModelConfig:
    hidden: int = 192
    obs_noise: float = 0.0
    min_std: float = 0.05
    share_ego_kinematics: bool = True


@dataclass
class TrainingConfig:
    seed: int = 0
    lr: float = 1e-3
    batch_size: int = 64
    updates_per_phase: int = 2000
    current_replay_ratio: float = 1.0
    seq_len: int = 25
    recovery_interval: int = 250


@dataclass
class BufferConfig:
    # FIFO 与 Reservoir 共享同一字节预算（不是 segment 计数）。
    # 单位：字节；容量由开发数据覆盖 + 预先声明的资源目标决定，不按"更易出现遗忘"挑选。
    capacity_bytes: int = 1_000_000


@dataclass
class PlannerConfig:
    horizon: int = 15
    n_candidates: int = 7
    accel_set: list = field(default_factory=lambda: [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    cost_w_safety: float = 1.0
    cost_w_comfort: float = 0.1
    cost_w_goal: float = 0.5
    violation_tailgate_m: float = 3.0
    violation_merge_timeout: float = 60.0


@dataclass
class EvalConfig:
    n_seeds: int = 5
    seeds: list = field(default_factory=list)
    orders: list = field(default_factory=lambda: ["ABA", "BAB", "AAA"])
    n_test_episodes_per_regime: int = 150
    steps_per_phase: int = 20000
    stratify: list = field(default_factory=lambda: ["initial_gap", "relative_speed", "time_margin"])
    audit_repeats_per_candidate: int = 10
    reproducibility_prefix: str = "same"
    n_decision_states: int = 60
    n_prediction_episodes_per_regime: int = 150
    prediction_origin_stride: int = 15
    arms: list = field(default_factory=lambda: ["frozen", "sequential", "fifo", "reservoir"])


@dataclass
class IdentifiabilityConfig:
    train_ratio: float = 0.8
    labeled_upper_bound_only: bool = True
    stratify_no_cue: bool = True


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    buffers: BufferConfig = field(default_factory=BufferConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    identifiability: IdentifiabilityConfig = field(default_factory=IdentifiabilityConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return _merge(cls(), data)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path is not None:
            p = Path(path)
            if p.exists():
                try:
                    import yaml  # type: ignore
                except ImportError:
                    raise ImportError("需要 PyYAML 读取 YAML 配置；或直接用 Config() 默认值")
                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                cfg = _merge(cfg, data)
        return cfg

    def freeze(self, path: str | Path) -> None:
        """开发冻结：把配置落盘为 JSON，后续运行必须用该冻结版本。"""
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


def _merge(cfg: Config, data: dict) -> Config:
    import typing
    for section, values in data.items():
        if not hasattr(cfg, section) or not isinstance(values, dict):
            raise ValueError(f"Unknown or invalid config section: {section}")
        sub = getattr(cfg, section)
        # get_type_hints 会把 `from __future__ import annotations` 的字符串注解解析为真实类型
        field_types = typing.get_type_hints(sub)
        for k, v in values.items():
            if not hasattr(sub, k):
                raise ValueError(f"Unknown config field: {section}.{k}")
            setattr(sub, k, _coerce(field_types.get(k), v))
    return cfg


def _coerce(ftype, v):
    """按 dataclass 字段类型强制转换（PyYAML 会把 `1e-3` 解析成字符串）。"""
    if v is None:
        return v
    import typing
    origin = typing.get_origin(ftype)
    if origin is list:
        return list(v)
    if ftype is bool:
        if not isinstance(v, bool):
            raise ValueError("Boolean configuration values must be JSON/YAML booleans")
        return v
    if ftype is int:
        return int(float(v)) if isinstance(v, str) else int(v)
    if ftype is float:
        return float(v)
    return v
