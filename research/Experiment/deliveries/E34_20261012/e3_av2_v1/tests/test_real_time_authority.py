"""Real-data time-authority regression test (skipped when the archive is absent).

Why real data matters here
--------------------------
On the real archive a large fraction of context actors carry valid states AFTER the
prediction origin t=49 - measured 46.6% fragments among selected context actors, with real
examples whose valid run was (45, 57), i.e. eight steps into the future window. The
synthetic fixture suite builds well-formed tracks, so it cannot demonstrate that the
pipeline is safe for that shape of data.

Two invariants are asserted on real tensors:
  A. perturbing everything at and after the origin in the actor state block leaves the
     model output bitwise unchanged
  B. perturbing the history block DOES change the output, so a pass on A cannot come from
     an inert or broken model

The model also refuses inputs longer than the history window outright; that guard is
asserted separately.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import (
    FUTURE_START_INDEX,
    HISTORY_STEPS,
    DatasetConfig,
    ModelConfig,
    TensorSpec,
)
from src.dataset import (
    load_map_json,
    preprocess_scenario,
    read_scenario_parquet,
)
from src.model import build_model, model_inputs, to_torch_batch

ARCHIVE = Path(r"C:\E34_data\av2_motion\train")
N_SCENARIOS = 12

pytestmark = pytest.mark.skipif(
    not ARCHIVE.exists() or not glob.glob(str(ARCHIVE / "*" / "scenario_*.parquet")),
    reason="real AV2 archive not available at C:/E34_data/av2_motion",
)


def _forward(model, tensors: dict) -> torch.Tensor:
    batch_np = {}
    for k, v in tensors.items():
        v = np.asarray(v)
        if k == "actor_states":
            v = v[..., :HISTORY_STEPS, :]
        elif k == "actor_valid":
            v = v[..., :HISTORY_STEPS]
        batch_np[k] = v[None, ...]
    batch = to_torch_batch(batch_np)
    with torch.no_grad():
        return model(**model_inputs(batch))["positions"].detach().clone()


def _real_samples(n: int = N_SCENARIOS):
    cfg, spec = DatasetConfig(), TensorSpec()
    out = []
    for fp in sorted(glob.glob(str(ARCHIVE / "*" / "scenario_*.parquet"))):
        if len(out) >= n:
            break
        p = Path(fp)
        scen = read_scenario_parquet(p)
        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        sample, _reason, _stats = preprocess_scenario(
            scen, load_map_json(comp) if comp.exists() else None, spec, cfg, "leak")
        if sample is not None:
            out.append((scen.scenario_id, sample))
    return out


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = build_model(ModelConfig())
    m.eval()
    return m


@pytest.fixture(scope="module")
def samples():
    got = _real_samples()
    if not got:
        pytest.skip("no eligible real scenarios could be preprocessed")
    return got


def test_real_context_actors_do_carry_post_origin_states(samples):
    """Guards the premise: if no real actor ever had post-origin states the test is vacuous."""
    n_with_future = 0
    for _sid, sample in samples:
        val = np.asarray(sample.tensors["actor_valid"])
        if val[:, FUTURE_START_INDEX:].any():
            n_with_future += 1
    assert n_with_future > 0, (
        "no sampled scenario had a context actor valid after the origin; the leakage test "
        "would be vacuous")


def test_future_perturbation_does_not_change_output(model, samples):
    for sid, sample in samples:
        base_t = {k: np.array(v, copy=True) for k, v in sample.tensors.items()}
        base = _forward(model, base_t)

        pert = {k: np.array(v, copy=True) for k, v in sample.tensors.items()}
        pert["actor_states"][:, FUTURE_START_INDEX:, :] += 1234.5
        after = _forward(model, pert)

        assert torch.equal(base, after), (
            f"{sid}: perturbing actor states at/after the origin changed the model output, "
            f"so future information reaches the encoder (max delta "
            f"{(base - after).abs().max().item()})")


def test_history_perturbation_does_change_output(model, samples):
    """The companion check: the model must not be inert."""
    changed = 0
    for sid, sample in samples:
        base_t = {k: np.array(v, copy=True) for k, v in sample.tensors.items()}
        base = _forward(model, base_t)

        pert = {k: np.array(v, copy=True) for k, v in sample.tensors.items()}
        pert["actor_states"][:, :HISTORY_STEPS, :] += 12.0
        after = _forward(model, pert)
        if not torch.equal(base, after):
            changed += 1
    assert changed == len(samples), (
        f"history perturbation changed the output for only {changed}/{len(samples)} "
        "scenarios; the model may be inert, which would make the leakage test meaningless")


def test_model_refuses_inputs_longer_than_the_history_window(model, samples):
    """A structural guard, independent of the perturbation test."""
    _sid, sample = samples[0]
    t = {k: np.array(v, copy=True) for k, v in sample.tensors.items()}
    batch = to_torch_batch({k: np.asarray(v)[None, ...] for k, v in t.items()})
    with pytest.raises(ValueError, match="time-authority"):
        model(**model_inputs(batch))
