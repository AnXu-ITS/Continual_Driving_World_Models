"""Time authority: the future cannot influence the input, the encoder or the rollout.

Protocol section 3.3 and the section 13 acceptance table.  These tests are the
reason :func:`src.dataset.history_view` exists: the slot keeps all 110 steps
because it is a complete preprocessed sample, and the model is handed a copy of
the first 50 only.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.config import HISTORY_STEPS, ORIGIN_INDEX
from src.dataset import collate_samples, history_view, labels_view
from src.model import MODEL_INPUT_KEYS, build_model, model_inputs, to_torch_batch


def _perturb_future(tensors):
    out = {k: np.array(v, copy=True) for k, v in tensors.items()}
    out["actor_states"][:, HISTORY_STEPS:, :] += 137.0
    out["actor_states"][:, HISTORY_STEPS:, 4:] = -1.0
    out["actor_valid"][:, HISTORY_STEPS:] = ~out["actor_valid"][:, HISTORY_STEPS:]
    return out


def test_future_perturbation_leaves_the_model_input_bitwise_identical(one_sample):
    before = history_view(one_sample.tensors)
    after = history_view(_perturb_future(one_sample.tensors))
    assert set(before) == set(after)
    for key in before:
        assert np.array_equal(before[key], after[key]), f"{key} changed"


def test_future_perturbation_does_not_change_the_focal_hidden_state(one_sample, base_config):
    model = build_model(base_config.model).eval()
    batch_before = to_torch_batch(collate_samples([one_sample]), "cpu")
    perturbed = type(one_sample)(tensors=_perturb_future(one_sample.tensors), meta=one_sample.meta)
    batch_after = to_torch_batch(collate_samples([perturbed]), "cpu")

    with torch.no_grad():
        hidden_before = model.focal_hidden_state(**model_inputs(batch_before))
        hidden_after = model.focal_hidden_state(**model_inputs(batch_after))
        out_before = model(**model_inputs(batch_before))
        out_after = model(**model_inputs(batch_after))

    assert torch.equal(hidden_before, hidden_after)
    assert torch.equal(out_before["positions"], out_after["positions"])
    assert torch.equal(out_before["velocities"], out_after["velocities"])


def test_labels_are_derived_from_the_same_slot(one_sample):
    labels = labels_view(one_sample.tensors)
    assert labels["future_pos"].shape == (24, 60, 2)
    assert labels["future_valid"].shape == (24, 60)
    # The focal label really is the future part of the stored state.
    states = one_sample.tensors["actor_states"]
    assert np.array_equal(labels["future_pos"][0], states[0, HISTORY_STEPS:, :2])


def test_model_refuses_a_tensor_that_contains_the_future(one_sample, base_config):
    model = build_model(base_config.model).eval()
    batch = to_torch_batch(collate_samples([one_sample]), "cpu")
    inputs = model_inputs(batch)
    full = dict(inputs)
    full["actor_states"] = torch.cat(
        [inputs["actor_states"], inputs["actor_states"][:, :, :1, :]], dim=2
    )
    with pytest.raises(ValueError, match="history window"):
        model(**full)


def test_model_input_surface_carries_no_labels_or_identifiers(one_sample):
    batch = collate_samples([one_sample, one_sample])
    assert "future_pos" in batch and "aux_target" in batch  # present in the batch ...
    inputs = model_inputs(batch)
    assert set(inputs) == set(MODEL_INPUT_KEYS)
    for forbidden in ("future_pos", "future_valid", "future_vel", "aux_target", "meta"):
        assert forbidden not in inputs
    # ... and no identifier ever becomes a model input key.
    for forbidden in (
        "scenario_id",
        "scenario_ids",
        "city_name",
        "provenance_group_id",
        "split",
        "stage",
        "order",
    ):
        assert forbidden not in inputs


def test_identical_tensors_with_different_identity_predict_identically(one_sample, base_config):
    """UUID/city are bookkeeping: changing them cannot change a prediction."""
    model = build_model(base_config.model).eval()
    sample_a = type(one_sample)(
        tensors={k: np.array(v, copy=True) for k, v in one_sample.tensors.items()},
        meta={**one_sample.meta, "scenario_id": "aaaa", "city_name": "PIT"},
    )
    sample_b = type(one_sample)(
        tensors={k: np.array(v, copy=True) for k, v in one_sample.tensors.items()},
        meta={**one_sample.meta, "scenario_id": "zzzz", "city_name": "WDC"},
    )
    with torch.no_grad():
        out_a = model(**model_inputs(to_torch_batch(collate_samples([sample_a]), "cpu")))
        out_b = model(**model_inputs(to_torch_batch(collate_samples([sample_b]), "cpu")))
    assert torch.equal(out_a["positions"], out_b["positions"])


def test_prediction_origin_is_index_49(one_sample):
    states = one_sample.tensors["actor_states"]
    valid = one_sample.tensors["actor_valid"]
    assert valid[0, ORIGIN_INDEX]
    # The focal frame puts the focal start position on the origin.
    assert np.allclose(states[0, ORIGIN_INDEX, :2], 0.0, atol=1e-4)
    # And its heading is the local x-axis: (sin, cos) == (0, 1).
    assert np.allclose(states[0, ORIGIN_INDEX, 4:], [0.0, 1.0], atol=1e-6)
