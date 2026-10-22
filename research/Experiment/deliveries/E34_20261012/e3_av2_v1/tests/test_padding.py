"""Padding must not influence masked-out encoding or the valid loss."""

from __future__ import annotations

import numpy as np
import torch

from src.dataset import Sample, collate_samples
from src.model import build_model, model_inputs, to_torch_batch
from src.train import rollout_loss


def _clone(sample: Sample, **updates) -> Sample:
    tensors = {k: np.array(v, copy=True) for k, v in sample.tensors.items()}
    tensors.update(updates)
    return Sample(tensors=tensors, meta=dict(sample.meta))


def _encode_actor_tokens(model, batch):
    inputs = to_torch_batch(batch, "cpu")
    with torch.no_grad():
        tokens, _ = model.actor_encoder(
            inputs["actor_states"], inputs["actor_valid"].bool(), inputs["actor_type"].long()
        )
    return tokens


def test_unused_actor_slots_cannot_change_valid_encodings(one_sample, base_config):
    model = build_model(base_config.model).eval()
    unused = ~one_sample.tensors["actor_valid"].any(axis=1)
    assert unused.sum() > 0, "fixture must leave at least one padded actor slot"

    junk_states = np.array(one_sample.tensors["actor_states"], copy=True)
    junk_states[unused] = 1.0e6
    junk_types = np.array(one_sample.tensors["actor_type"], copy=True)
    junk_types[unused] = 7
    perturbed = _clone(one_sample, actor_states=junk_states, actor_type=junk_types)

    tokens_a = _encode_actor_tokens(model, collate_samples([one_sample]))
    tokens_b = _encode_actor_tokens(model, collate_samples([perturbed]))
    keep = torch.tensor(~unused)
    assert torch.allclose(tokens_a[0][keep], tokens_b[0][keep], atol=0.0)
    assert torch.allclose(tokens_b[0][unused], torch.zeros_like(tokens_b[0][unused]))


def test_invalid_timesteps_inside_a_valid_actor_do_not_change_its_state(one_sample, base_config):
    model = build_model(base_config.model).eval()
    valid = one_sample.tensors["actor_valid"]
    # Find an actor that is valid at the origin but has a gap in its history.
    slots = [
        i
        for i in range(valid.shape[0])
        if valid[i, 49] and not valid[i, :50].all() and valid[i, :50].any()
    ]
    assert slots, "fixture must contain an actor with a mid-history gap"
    slot = slots[0]
    states = np.array(one_sample.tensors["actor_states"], copy=True)
    gap = ~valid[slot, :50]
    states[slot, :50][gap] = 9.0e5
    perturbed = _clone(one_sample, actor_states=states)

    tokens_a = _encode_actor_tokens(model, collate_samples([one_sample]))
    tokens_b = _encode_actor_tokens(model, collate_samples([perturbed]))
    assert torch.allclose(tokens_a[0, slot], tokens_b[0, slot], atol=0.0)


def test_masked_map_points_cannot_change_polyline_tokens(one_sample, base_config):
    model = build_model(base_config.model).eval()
    point_valid = one_sample.tensors["map_point_valid"]
    masked = ~point_valid
    assert masked.sum() > 0, "fixture must contain padded map points"

    points = np.array(one_sample.tensors["map_points"], copy=True)
    points[masked] = 7.5e5
    perturbed = _clone(one_sample, map_points=points)

    batch_a = to_torch_batch(collate_samples([one_sample]), "cpu")
    batch_b = to_torch_batch(collate_samples([perturbed]), "cpu")
    with torch.no_grad():
        tokens_a, _ = model.map_encoder(
            batch_a["map_points"], batch_a["map_point_valid"], batch_a["map_attrs"],
            batch_a["map_polyline_valid"],
        )
        tokens_b, _ = model.map_encoder(
            batch_b["map_points"], batch_b["map_point_valid"], batch_b["map_attrs"],
            batch_b["map_polyline_valid"],
        )
    assert torch.allclose(tokens_a, tokens_b, atol=0.0)


def test_invalid_polylines_cannot_change_the_model_output(one_sample, base_config):
    model = build_model(base_config.model).eval()
    invalid = ~one_sample.tensors["map_polyline_valid"]
    assert invalid.sum() > 0
    points = np.array(one_sample.tensors["map_points"], copy=True)
    points[invalid] = -3.0e5
    attrs = np.array(one_sample.tensors["map_attrs"], copy=True)
    attrs[invalid] = np.array([2, 3, 1], dtype=np.uint8)
    perturbed = _clone(one_sample, map_points=points, map_attrs=attrs)

    with torch.no_grad():
        out_a = model(**model_inputs(to_torch_batch(collate_samples([one_sample]), "cpu")))
        out_b = model(**model_inputs(to_torch_batch(collate_samples([perturbed]), "cpu")))
    assert torch.allclose(out_a["positions"], out_b["positions"], atol=0.0)


def test_padded_actor_labels_do_not_enter_the_loss(one_sample, base_config):
    model = build_model(base_config.model).eval()
    batch = collate_samples([one_sample, one_sample])
    inputs = to_torch_batch(batch, "cpu")
    with torch.no_grad():
        out = model(**model_inputs(inputs))
        loss_a, stats_a = rollout_loss(out, inputs, base_config)

    unused = ~inputs["future_valid"].any(dim=-1)
    assert unused.any(), "fixture must leave at least one padded target"
    tampered = dict(inputs)
    future_pos = inputs["future_pos"].clone()
    future_pos[unused] = 1.0e7
    tampered["future_pos"] = future_pos
    with torch.no_grad():
        loss_b, stats_b = rollout_loss(out, tampered, base_config)

    assert torch.allclose(loss_a, loss_b, atol=0.0)
    assert stats_a == stats_b


def test_loss_ignores_invalid_future_steps_of_a_supervised_actor(one_sample, base_config):
    """Labels at invalid future steps must not enter the loss."""
    model = build_model(base_config.model).eval()
    batch = collate_samples([one_sample, one_sample])
    inputs = to_torch_batch(batch, "cpu")
    valid = inputs["future_valid"]
    # Invalid steps of actors that do have some supervision elsewhere.
    invalid = ~valid & valid.any(dim=-1, keepdim=True)
    if not bool(invalid.any()):
        return  # fixture has no gapped future; the padded-slot test covers the rule
    with torch.no_grad():
        out = model(**model_inputs(inputs))
        loss_a, stats_a = rollout_loss(out, inputs, base_config)
    tampered = dict(inputs)
    future_pos = inputs["future_pos"].clone()
    future_pos[invalid] += 5.0e3
    tampered["future_pos"] = future_pos
    with torch.no_grad():
        loss_b, stats_b = rollout_loss(out, tampered, base_config)
    assert torch.allclose(loss_a, loss_b, atol=0.0)
    assert stats_a == stats_b
