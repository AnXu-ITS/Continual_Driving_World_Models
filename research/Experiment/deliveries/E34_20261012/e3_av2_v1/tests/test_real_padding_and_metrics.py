"""Real-data padding invariant, and the first metric-scale check on real AV2 data.

Part 1 (padding): protocol 5.3 requires padding to not update the hidden state. The real
archive makes this non-trivial because 46.6% of selected context actors are fragments and
some have a single valid history point. The encoder compacts and packs each actor's valid
subsequence, so this asserts that masked values are inert even in that case.

Part 2 (metric scale): the constant-velocity baseline is computed on real scenarios to
establish the metric scale. This is the first on-model metric number produced from real
data, and it is a sanity anchor: a learned model must beat constant velocity, and an ADE
outside a physically sensible range would indicate a coordinate or unit error rather than
a modelling result.

Both parts skip cleanly when the archive is absent.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import (
    FUTURE_STEPS,
    HISTORY_STEPS,
    ORIGIN_INDEX,
    DatasetConfig,
    ModelConfig,
    TensorSpec,
)
from src.dataset import (
    labels_view,
    load_map_json,
    preprocess_scenario,
    read_scenario_parquet,
)
from src.metrics import constant_velocity_baseline
from src.model import ActorEncoder

ARCHIVE = Path(r"C:\E34_data\av2_motion\train")

pytestmark = pytest.mark.skipif(
    not ARCHIVE.exists() or not glob.glob(str(ARCHIVE / "*" / "scenario_*.parquet")),
    reason="real AV2 archive not available at C:/E34_data/av2_motion",
)


def _samples(n: int):
    cfg, spec = DatasetConfig(), TensorSpec()
    got = []
    for fp in sorted(glob.glob(str(ARCHIVE / "*" / "scenario_*.parquet"))):
        if len(got) >= n:
            break
        p = Path(fp)
        scen = read_scenario_parquet(p)
        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        sample, _r, _s = preprocess_scenario(
            scen, load_map_json(comp) if comp.exists() else None, spec, cfg, "t")
        if sample is not None:
            got.append(sample)
    if not got:
        pytest.skip("no eligible real scenarios")
    return got


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    e = ActorEncoder(ModelConfig())
    e.eval()
    return e


def _tokens(enc, st, va, ty):
    with torch.no_grad():
        tok, _ = enc(torch.as_tensor(st, dtype=torch.float32),
                     torch.as_tensor(va, dtype=torch.bool),
                     torch.as_tensor(ty, dtype=torch.long))
    return tok.detach().clone()


def test_masked_timesteps_never_reach_the_recurrent_unit(encoder):
    """Protocol 5.3 on real fragments."""
    checked = 0
    for sample in _samples(12):
        st = np.asarray(sample.tensors["actor_states"])[None, :, :HISTORY_STEPS, :].copy()
        va = np.asarray(sample.tensors["actor_valid"])[None, :, :HISTORY_STEPS].copy()
        ty = np.asarray(sample.tensors["actor_type"])[None, ...]
        base = _tokens(encoder, st, va, ty)

        if (~va).any():
            pert = st.copy()
            pert[~va] += 987.25
            assert torch.equal(base, _tokens(encoder, pert, va, ty)), (
                "masked timestep values changed the actor token")
            checked += 1

        # the model must still be sensitive to real history
        if va.any():
            pert2 = st.copy()
            pert2[va] += 5.0
            assert not torch.equal(base, _tokens(encoder, pert2, va, ty))
    assert checked > 0, "no scenario had masked timesteps; the test would be vacuous"


def test_single_valid_history_point_is_supported(encoder):
    """A realistic real-data case: 44 of 5837 selected actors had exactly one point."""
    for sample in _samples(8):
        st = np.asarray(sample.tensors["actor_states"])[None, :, :HISTORY_STEPS, :].copy()
        va = np.asarray(sample.tensors["actor_valid"])[None, :, :HISTORY_STEPS].copy()
        ty = np.asarray(sample.tensors["actor_type"])[None, ...]

        va1 = np.zeros_like(va)
        for slot in range(va.shape[1]):
            idx = np.flatnonzero(va[0, slot])
            if idx.size:
                va1[0, slot, idx[-1]] = True
        if not va1.any():
            continue

        a = st.copy()
        a[~va1] += 987.25
        b = a.copy()
        b[~va1] = -3.5
        assert torch.equal(_tokens(encoder, a, va1, ty),
                           _tokens(encoder, b, va1, ty)), (
            "with a single valid point the token still depended on masked values")


def test_actor_with_no_valid_history_gets_a_zero_token(encoder):
    for sample in _samples(6):
        st = np.asarray(sample.tensors["actor_states"])[None, :, :HISTORY_STEPS, :]
        va = np.asarray(sample.tensors["actor_valid"])[None, :, :HISTORY_STEPS].copy()
        ty = np.asarray(sample.tensors["actor_type"])[None, ...]
        va[0, -1, :] = False
        tok = _tokens(encoder, st, va, ty)
        assert float(tok[0, -1].abs().max()) == 0.0, (
            "an actor with no valid history must produce an all-zero token")


def test_constant_velocity_baseline_is_physically_sensible_on_real_data():
    """Anchor the metric scale. Detects coordinate/unit errors, not model quality."""
    ades = []
    for sample in _samples(40):
        t = sample.tensors
        # Sample tensors are unbatched: [N, T, S] / [N, T]. Future targets are reachable
        # ONLY through labels_view, which is the enforced boundary between model input
        # and supervision.
        hist = np.asarray(t["actor_states"])[:, :HISTORY_STEPS, :]
        valid_h = np.asarray(t["actor_valid"])[:, :HISTORY_STEPS]
        labels = labels_view(t)
        fut = np.asarray(labels["future_pos"])
        fv = np.asarray(labels["future_valid"])

        # focal is slot 0
        idx = np.flatnonzero(valid_h[0])
        if idx.size < 2 or not fv[0].any():
            continue
        pred = constant_velocity_baseline(hist[0][:, :2], valid_h[0], n_future=FUTURE_STEPS)
        err = np.linalg.norm(pred - fut[0], axis=-1)[fv[0]]
        if err.size:
            ades.append(float(err.mean()))

    assert ades, "no focal trajectories were scoreable"
    mean_ade = float(np.mean(ades))
    # A physically sensible constant-velocity ADE over a 6 s horizon is on the order of
    # metres. Values far outside this band mean a transform/unit problem, not a bad model.
    assert 0.05 < mean_ade < 50.0, (
        f"constant-velocity focal ADE on real data is {mean_ade:.4f} m, outside the "
        "physically plausible band; suspect a coordinate or unit error")
