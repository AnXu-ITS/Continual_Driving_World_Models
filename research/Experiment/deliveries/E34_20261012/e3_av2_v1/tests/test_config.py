"""Config contract: tensor sizes are computed, protocol guards fail closed."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from src.config import (
    FUTURE_START_INDEX,
    HISTORY_STEPS,
    METHODS,
    ORIGIN_INDEX,
    TOTAL_STEPS,
    ExperimentConfig,
    LearningConfig,
    ModelConfig,
    TensorSpec,
    config_from_dict,
    default_tensor_spec,
    guard_writing_disabled,
    micro_scale_config,
)


def test_slot_bytes_are_computed_not_hardcoded():
    spec = default_tensor_spec()
    arrays = spec.empty_slot()
    manual = sum(int(a.nbytes) for a in arrays.values())
    assert spec.slot_nbytes() == manual
    # The protocol's 88,064 bytes must fall out of the real buffers.
    assert spec.slot_nbytes() == 88_064
    assert spec.capacity_slots(100_000_000) == 1_135


def test_capacity_follows_an_added_field():
    """Adding a field must change the billed size and therefore the capacity."""
    spec = default_tensor_spec()
    base_bytes = spec.slot_nbytes()
    base_slots = spec.capacity_slots(100_000_000)
    bigger = dataclasses.replace(spec, map_polylines=128)
    assert bigger.slot_nbytes() > base_bytes
    assert bigger.capacity_slots(100_000_000) < base_slots


def test_window_and_index_constants():
    assert HISTORY_STEPS == 50 and TOTAL_STEPS == 110
    assert ORIGIN_INDEX == 49
    assert FUTURE_START_INDEX == 50
    assert FUTURE_START_INDEX - ORIGIN_INDEX == 1


def test_dataset_config_rejects_a_changed_window():
    from src.config import DatasetConfig

    with pytest.raises(ValueError):
        DatasetConfig(history_steps=20)
    with pytest.raises(ValueError):
        DatasetConfig(official_test_use=True)


def test_model_config_rejects_multi_mode_and_teacher_forcing():
    with pytest.raises(ValueError):
        ModelConfig(output_modes=6)
    with pytest.raises(ValueError):
        ModelConfig(future_teacher_forcing=True)
    with pytest.raises(ValueError):
        ModelConfig(attention_heads=8)


def test_learning_config_keeps_the_protocol_batch_composition():
    with pytest.raises(ValueError):
        LearningConfig(replay_current_scenes=32, replay_buffer_scenes=0)
    with pytest.raises(ValueError):
        LearningConfig(effective_batch_scenes=32, microbatch_size=5)


def test_micro_profile_is_explicit_and_still_balanced():
    cfg = micro_scale_config(effective_batch_scenes=4, microbatch_size=2)
    assert cfg.learning.scale_profile == "unit_test_micro"
    assert cfg.learning.replay_current_scenes + cfg.learning.replay_buffer_scenes == 4
    assert cfg.learning.gradient_accumulation_steps == 2


def test_writing_authorized_is_structurally_forbidden():
    with pytest.raises(ValueError):
        ExperimentConfig(writing_authorized=True)
    cfg = ExperimentConfig()
    guard_writing_disabled(cfg, workflow_control=Path("does-not-exist.json"))
    control = Path(__file__).resolve().parents[3] / ".research" / "WORKFLOW_CONTROL.json"
    if control.exists():
        guard_writing_disabled(cfg, workflow_control=control)


def test_methods_are_fixed():
    with pytest.raises(ValueError):
        ExperimentConfig(methods=("Frozen", "Sequential", "FIFO", "Reservoir", "EWC"))
    assert ExperimentConfig().methods == METHODS


def test_config_hash_is_stable_and_yaml_round_trips(tmp_path):
    cfg = ExperimentConfig()
    assert cfg.hash() == ExperimentConfig().hash()
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(cfg.to_yaml(), encoding="utf-8")
    from src.config import load_config

    reloaded = load_config(yaml_path)
    assert reloaded.hash() == cfg.hash()


def test_unknown_config_field_fails_closed():
    with pytest.raises(Exception):
        config_from_dict({"experiment": "E3_AV2_v1", "mystery_knob": 1})


def test_normalisation_is_shared_and_hashable():
    cfg = ExperimentConfig()
    assert cfg.normalization.hash() == ExperimentConfig().normalization.hash()
    assert cfg.normalization.source == "predetermined_physical_scale"


def test_replay_capacity_helper_matches_spec():
    cfg = ExperimentConfig()
    assert cfg.replay_capacity_slots == cfg.tensor_spec.capacity_slots(
        cfg.learning.replay_payload_bytes
    )
    assert cfg.learning.replay_payload_bytes == 100_000_000
