"""Checkpoint / restore must move *every* state entry onto the model's device.

Regression chain behind these tests - all three were found only by running the
development chain on the GPU, because every unit test kept the model and the
checkpoint on the same device:

1. ``MethodRunner.state_dict()`` stored the model on the CPU (correct: a
   checkpoint must be portable).
2. ``load_state_dict`` copies values into the existing parameters and **buffers**
   in place, so a buffer like ``obs_mean``/``obs_scale`` stayed on the CPU.
3. The first forward pass then failed with
   ``Expected all tensors to be on the same device, but found at least two
   devices, cuda:0 and cpu!``.

``_state_to_device`` fixes it; these tests lock the behaviour in on whatever
device is available.
"""

from __future__ import annotations

import pytest
import torch

from src.rssm import ModelConfig, build_model
from src.train import MethodRunner, _state_to_device


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_state_to_device_moves_tensors_and_keeps_non_tensors():
    state = {"w": torch.zeros(2), "b": torch.ones(1), "meta": "abc", "n": 3}
    out = _state_to_device(state, _device())
    assert out["w"].device.type == _device()
    assert out["b"].device.type == _device()
    assert out["meta"] == "abc" and out["n"] == 3
    # the input must not be modified in place
    assert state["w"].device.type == "cpu"


def test_loaded_state_has_no_mixed_devices():
    dev = _device()
    src = build_model(ModelConfig.small(), None, seed=0)
    state = {k: v.detach().to("cpu").clone() for k, v in src.state_dict().items()}
    assert all(v.device.type == "cpu" for v in state.values())

    dst = build_model(ModelConfig.small(), None, seed=0).to(dev)
    dst.load_state_dict(_state_to_device(state, dev))
    for name, tensor in dst.state_dict().items():
        assert tensor.device.type == dev, f"{name} stayed on {tensor.device}"
    # buffers specifically: these are what broke the forward pass
    assert dst.obs_mean.device.type == dev
    assert dst.obs_scale.device.type == dev


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_forward_after_cross_device_restore():
    state = {k: v.detach().to("cpu").clone()
             for k, v in build_model(ModelConfig.small(), None, seed=0).state_dict().items()}
    model = build_model(ModelConfig.small(), None, seed=0).to("cuda")
    model.load_state_dict(_state_to_device(state, "cuda"))
    obs = torch.zeros(2, 51, ModelConfig.small().obs_dim, device="cuda")
    acts = torch.zeros(2, 50, 1, device="cuda")
    out = model.forward_segment(obs, acts, torch.ones(2, 51, dtype=torch.bool, device="cuda"),
                                torch.ones(2, 50, dtype=torch.bool, device="cuda"))
    assert len(out["d"]) == 50


def test_generator_state_records_its_device_and_is_portable():
    """A checkpoint taken on one device must restore on a differently-configured runner.

    Regression: the probe matrix in the development chain loaded a **CUDA**
    checkpoint into a runner configured for the CPU.  The CPU generator then
    rejected the 16-byte CUDA state with
    ``Expected either a CPUGeneratorImplStateLegacy of size 5048 or a
    CPUGeneratorImplState of size 5056 but found the input RNG state size to be 16``.
    The checkpoint now records the device, and the restore rebuilds the generator
    on that device.
    """
    dev = _device()
    model = build_model(ModelConfig.small(), None, seed=0).to(dev)
    r = MethodRunner("Reservoir", model, seed=5, device=dev)
    _ = torch.randn(3, device=dev, generator=r.train_rng)
    entry = r.train_state()
    assert entry["device"] == dev
    assert entry["state"][0] == len(entry["state"]) - 1

    # restore onto a runner configured for the OTHER device
    other = "cpu" if dev == "cuda" else ("cuda" if torch.cuda.is_available() else "cpu")
    if other == dev:
        pytest.skip("only one device available")
    model2 = build_model(ModelConfig.small(), None, seed=0).to(other)
    r2 = MethodRunner.from_state_dict(r.state_dict(), model2, device=other)
    assert str(r2.rng_device) == dev, "the generator must be rebuilt on the recorded device"
    assert r2.generator_state() == entry["state"]
    # and it is genuinely the same stream
    x = torch.randn(4, device=dev, generator=r.train_rng)
    y = torch.randn(4, device=dev, generator=r2.train_rng)
    assert torch.equal(x, y)


def test_legacy_bare_generator_state_is_read_by_length():
    """An old checkpoint stores a bare byte list; its length identifies the device."""
    from src.train import _as_train_state

    assert _as_train_state({"train_rng": [16] + [0] * 16})["device"] == "cuda"
    assert _as_train_state({"train_rng": [5056] + [0] * 5056})["device"] == "cpu"
    assert _as_train_state({"train_rng": {"device": "cuda", "state": [16] + [0] * 16}})[
        "device"] == "cuda"
