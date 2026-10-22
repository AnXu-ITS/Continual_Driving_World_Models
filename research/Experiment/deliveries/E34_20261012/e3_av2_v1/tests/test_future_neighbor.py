"""Inference must never read a neighbour's future state or mask.

Protocol sections 4.4, 5.3 and the section 13 acceptance table: the rollout
advances every actor with the model's own prediction; ground-truth future
neighbour states only ever appear on the loss/metric side.
"""

from __future__ import annotations

import numpy as np
import torch

from src.dataset import Sample, collate_samples, history_view, labels_view
from src.model import MODEL_INPUT_KEYS, build_model, model_inputs, to_torch_batch


def _with_scrambled_neighbour_future(sample: Sample, mode: str) -> Sample:
    tensors = {k: np.array(v, copy=True) for k, v in sample.tensors.items()}
    if mode == "state":
        tensors["actor_states"][1:, 50:, :] *= -13.0
    elif mode == "mask":
        tensors["actor_valid"][1:, 50:] = ~tensors["actor_valid"][1:, 50:]
    elif mode == "both":
        tensors["actor_states"][1:, 50:, :] += 991.0
        tensors["actor_valid"][1:, 50:] = ~tensors["actor_valid"][1:, 50:]
    else:  # pragma: no cover - defensive
        raise ValueError(mode)
    return Sample(tensors=tensors, meta=dict(sample.meta))


def test_neighbour_future_state_does_not_reach_the_model(one_sample, base_config):
    model = build_model(base_config.model).eval()
    with torch.no_grad():
        base = model(**model_inputs(to_torch_batch(collate_samples([one_sample]), "cpu")))
    for mode in ("state", "mask", "both"):
        scrambled = _with_scrambled_neighbour_future(one_sample, mode)
        with torch.no_grad():
            out = model(**model_inputs(to_torch_batch(collate_samples([scrambled]), "cpu")))
        assert torch.equal(base["positions"], out["positions"]), mode
        assert torch.equal(base["velocities"], out["velocities"]), mode


def test_only_the_focal_future_is_used_by_the_metrics(one_sample):
    """The evaluator reads labels; the encoder path does not even see them."""
    scrambled = _with_scrambled_neighbour_future(one_sample, "both")
    labels_base = labels_view(one_sample.tensors)
    labels_new = labels_view(scrambled.tensors)
    # focal supervision is untouched ...
    assert np.array_equal(labels_base["future_pos"][0], labels_new["future_pos"][0])
    # ... while the neighbour supervision did change, so the perturbation is real.
    assert not np.array_equal(labels_base["future_pos"][1], labels_new["future_pos"][1])


def test_model_rollout_does_not_copy_ground_truth(one_sample, base_config):
    """A rollout that matched the labels exactly would mean teacher forcing."""
    model = build_model(base_config.model).eval()
    with torch.no_grad():
        out = model(**model_inputs(to_torch_batch(collate_samples([one_sample]), "cpu")))
    predicted = out["positions"][0].numpy()
    labels = labels_view(one_sample.tensors)["future_pos"]
    valid = labels_view(one_sample.tensors)["future_valid"]
    if valid[1:].any():
        assert not np.allclose(predicted[1:][valid[1:]], labels[1:][valid[1:]], atol=1e-9)


def test_rollout_updates_neighbours_with_its_own_predictions(one_sample, base_config):
    """Neighbours move: a rollout that ignored them would freeze them in place."""
    model = build_model(base_config.model).eval()
    with torch.no_grad():
        out = model(**model_inputs(to_torch_batch(collate_samples([one_sample]), "cpu")))
    positions = out["positions"][0].numpy()
    neighbour_motion = np.linalg.norm(positions[1:, -1] - positions[1:, 0], axis=-1)
    assert np.any(neighbour_motion > 1e-6)


def test_model_input_keys_are_exactly_the_history_surface():
    assert set(MODEL_INPUT_KEYS) == {
        "actor_states",
        "actor_valid",
        "actor_type",
        "map_points",
        "map_point_valid",
        "map_attrs",
        "map_polyline_valid",
    }
    assert not any("future" in key for key in MODEL_INPUT_KEYS)
