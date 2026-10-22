"""Model contract: parameter budget, single mode, determinism, gradient flow."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.dataset import collate_samples
from src.model import (
    E3PredictionModel,
    build_model,
    count_parameters,
    model_inputs,
    to_torch_batch,
)
from src.train import rollout_loss


def test_parameter_count_sits_in_the_designed_band(base_config):
    model = build_model(base_config.model)
    n = model.n_parameters()
    assert n == count_parameters(model)
    assert 1_000_000 <= n <= 5_000_000, f"parameter count {n} outside the 1-5M band"


def test_reported_description_matches_the_protocol_table(base_config):
    model = build_model(base_config.model)
    description = model.describe()
    assert description["history_hidden"] == 128
    assert description["attention_layers"] == 2
    assert description["attention_heads"] == 4
    assert description["map_pool_width"] == 128
    assert description["decoder_hidden"] == 128
    assert description["actor_slots"] == 24
    assert description["map_polylines"] == 64
    assert description["points_per_polyline"] == 20
    assert description["output_modes"] == 1
    assert description["future_teacher_forcing"] is False


def test_single_deterministic_output(one_sample, base_config):
    model = build_model(base_config.model).eval()
    batch = to_torch_batch(collate_samples([one_sample]), "cpu")
    with torch.no_grad():
        out_a = model(**model_inputs(batch))
        out_b = model(**model_inputs(batch))
    assert out_a["positions"].shape == (1, 24, 60, 2)
    assert out_a["velocities"].shape == (1, 24, 60, 2)
    assert torch.equal(out_a["positions"], out_b["positions"])
    assert torch.isfinite(out_a["positions"]).all()


def test_batch_dimension_is_honoured(sample_dataset, base_config):
    _, dataset = sample_dataset
    model = build_model(base_config.model).eval()
    batch = to_torch_batch(collate_samples([dataset[0], dataset[1], dataset[2]]), "cpu")
    with torch.no_grad():
        out = model(**model_inputs(batch))
    assert out["positions"].shape[0] == 3


def test_velocity_integration_convention_is_the_documented_one(one_sample, base_config):
    model = build_model(base_config.model).eval()
    batch = to_torch_batch(collate_samples([one_sample]), "cpu")
    with torch.no_grad():
        out = model(**model_inputs(batch))
    pos, vel = out["positions"][0], out["velocities"][0]
    initial = out["positions"][0][:, 0]
    dt = model.dt
    # p[t+1] = p[t] + v[t+1] * dt with v[t+1] the velocity the rollout reports.
    assert torch.allclose(initial, pos[:, 0], atol=1e-6)
    assert torch.allclose(pos[:, 1] - pos[:, 0], vel[:, 1] * dt, atol=1e-5)


def test_gradients_flow_to_every_parameter_group(one_sample, base_config):
    model = build_model(base_config.model).train()
    batch = to_torch_batch(collate_samples([one_sample]), "cpu")
    out = model(**model_inputs(batch))
    loss, stats = rollout_loss(out, batch, base_config)
    loss.backward()
    assert np.isfinite(stats["loss"])
    missing = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, f"parameters without a finite gradient: {missing[:5]}"


def test_map_perturbation_changes_the_prediction(one_sample, base_config):
    """A dependency check: the map branch must actually influence the output."""
    model = build_model(base_config.model).eval()
    batch = collate_samples([one_sample])
    with torch.no_grad():
        base = model(**model_inputs(to_torch_batch(batch, "cpu")))["positions"].clone()
    shifted = {k: np.array(v, copy=True) for k, v in one_sample.tensors.items()}
    shifted["map_points"][:, :, 0] += 40.0
    from src.dataset import Sample

    other = Sample(tensors=shifted, meta=dict(one_sample.meta))
    with torch.no_grad():
        changed = model(**model_inputs(to_torch_batch(collate_samples([other]), "cpu")))[
            "positions"
        ]
    assert not torch.allclose(base, changed, atol=1e-6)


def test_model_accepts_a_map_free_input_without_producing_nan(one_sample, base_config):
    """Excluded upstream, but the model must stay numerically finite if it happens."""
    model = build_model(base_config.model).eval()
    tensors = {k: np.array(v, copy=True) for k, v in one_sample.tensors.items()}
    tensors["map_polyline_valid"][:] = False
    tensors["map_point_valid"][:] = False
    tensors["map_points"][:] = 0.0
    from src.dataset import Sample

    sample = Sample(tensors=tensors, meta=dict(one_sample.meta))
    with torch.no_grad():
        out = model(**model_inputs(to_torch_batch(collate_samples([sample]), "cpu")))
    assert torch.isfinite(out["positions"]).all()


def test_output_head_starts_near_zero_velocity_increment(base_config):
    """A fresh model should not predict violent manoeuvres out of the box."""
    model = E3PredictionModel(base_config.model).eval()
    weight = model.decoder.delta_head.weight.detach()
    assert torch.all(weight.abs() < 0.1)
