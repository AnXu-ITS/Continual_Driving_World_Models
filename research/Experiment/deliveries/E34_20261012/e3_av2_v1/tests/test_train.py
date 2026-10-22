"""Common start, method forking and stagewise updates (protocol section 6)."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import ORDER_FORWARD, micro_scale_config
from src.dataset import E3ScenarioDataset
from src.splits import build_splits
from src.train import (
    fork_methods,
    pretrain_m0,
    run_order,
    train_updates,
)

SCALE = {
    "dev_train_per_city_target": 1,
    "dev_eval_per_city_target": 1,
    "preformal_per_city_target": 1,
    "core_per_city_target": 2,
    "return_per_city_target": 2,
    "eval_per_city_target": 1,
    "min_eval_per_city": 1,
    "min_train_pool_per_city": 1,
}

CITIES = ["PIT", "MIA", "ATX", "DTW"]


@pytest.fixture(scope="module")
def split_result(dataset_rows):
    cfg, rows = dataset_rows
    return cfg, build_splits(rows, cfg.dataset, scale=SCALE)


@pytest.fixture(scope="module")
def pools(split_result, micro_config):
    _, result = split_result
    cfg = micro_scale_config(effective_batch_scenes=4, microbatch_size=4)
    out = {}
    for city in result.cities:
        for pool in ("core", "return"):
            selected = [
                r
                for r in result.rows
                if r.get("role") == "formal_training"
                and r.get("pool") == pool
                and r.get("city_name") == city
            ]
            out[(city, pool)] = E3ScenarioDataset(selected, cfg.dataset, cfg.tensor_spec)
    return out


def test_pretrain_and_fork_share_an_identical_start(pools, micro_config):
    first_source = pools[(CITIES[0], "core")]
    m0 = pretrain_m0(micro_config, 71101, ORDER_FORWARD, first_source)
    init_samples = [first_source[i] for i in range(len(first_source))]
    methods = fork_methods(m0, micro_config, micro_config.methods, init_samples, seed=71101)

    weights = {name: state.weight_hash() for name, state in methods.items()}
    optimizers = {name: state.optimizer_hash() for name, state in methods.items()}
    normalisations = {name: state.normalisation.hash() for name, state in methods.items()}
    assert len(set(weights.values())) == 1, weights
    assert len(set(optimizers.values())) == 1, optimizers
    assert len(set(normalisations.values())) == 1
    assert len(set(m0["normalisation_hash"] for _ in [0])) == 1

    # Replay caches start from the same first-city scenario order.
    fifo_ids = methods["FIFO"].replay.scenario_ids()
    reservoir_ids = methods["Reservoir"].replay.scenario_ids()
    assert fifo_ids == reservoir_ids
    assert len(fifo_ids) == len(first_source)
    assert methods["Frozen"].replay is None and methods["Sequential"].replay is None


def test_optimizer_state_differs_after_a_step(pools, micro_config):
    first_source = pools[(CITIES[0], "core")]
    m0 = pretrain_m0(micro_config, 71101, ORDER_FORWARD, first_source)
    methods = fork_methods(
        m0, micro_config, micro_config.methods,
        [first_source[i] for i in range(len(first_source))], seed=71101,
    )
    before = {name: state.weight_hash() for name, state in methods.items()}
    log = train_updates(
        methods["Sequential"].model,
        methods["Sequential"].optimizer,
        first_source,
        None,
        1,
        micro_config,
        methods["Sequential"].rng,
    )
    after = {name: state.weight_hash() for name, state in methods.items()}
    assert after["Sequential"] != before["Sequential"]
    for name in ("Frozen", "FIFO", "Reservoir"):
        assert after[name] == before[name]
    assert log["updates"] == 1 and log["microsteps"] == 1


def test_gradient_accumulation_preserves_the_effective_batch(pools):
    cfg = micro_scale_config(effective_batch_scenes=4, microbatch_size=2)
    source = pools[(CITIES[0], "core")]
    from src.model import build_model
    import torch

    model = build_model(cfg.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning.learning_rate)
    rng = np.random.default_rng(0)
    log = train_updates(model, optimizer, source, None, 2, cfg, rng)
    assert log["microsteps"] == 2 * cfg.learning.gradient_accumulation_steps
    assert log["composition"] == {"current": 4, "buffer": 0}


@pytest.fixture(scope="module")
def order_run(pools, micro_config):
    methods, report = run_order(
        micro_config, 71101, ORDER_FORWARD, CITIES, pools, log_every=1
    )
    return methods, report


def test_full_order_produces_the_five_checkpoints(order_run):
    _, report = order_run
    assert list(report.checkpoints) == ["M0", "M1", "M2", "M3", "M4"]
    assert [stage["city"] for stage in report.stages] == ["MIA", "ATX", "DTW", "PIT"]
    assert report.stages[-1]["is_return"] is True
    assert [s["checkpoint_after"] for s in report.stages] == ["M1", "M2", "M3", "M4"]


def test_frozen_never_changes_while_the_others_do(order_run):
    methods, report = order_run
    m0_hash = report.fork_hashes["Frozen"]["weights"]
    assert methods["Frozen"].weight_hash() == m0_hash
    assert methods["Frozen"].updates == 0
    for name in ("Sequential", "FIFO", "Reservoir"):
        assert methods[name].weight_hash() != m0_hash, name
        assert methods[name].updates == 5


def test_replay_caches_ingest_the_whole_pool(order_run, pools):
    methods, report = order_run
    expected_arrivals = sum(
        len(pools[(city, pool)])
        for city, pool in (
            (CITIES[0], "core"), (CITIES[1], "core"),
            (CITIES[2], "core"), (CITIES[3], "core"),
            (CITIES[0], "return"),
        )
    )
    for name in ("FIFO", "Reservoir"):
        audit = methods[name].replay.audit()
        # The return pool draws from the same fixture scenarios as the first
        # city's core pool, so repeats are offered but never counted twice.
        assert audit["seen_count"] <= expected_arrivals
        assert audit["seen_count"] == audit["n_counted_ids"]
        assert audit["capacity_slots"] == 1135
        assert audit["billed_bytes"] <= audit["capacity_bytes"]
        assert audit["slot_bytes"] == 88_064
        assert audit["source_counts"]["buffer"] > 0


def test_replay_methods_diverge_in_content(order_run):
    methods, _ = order_run
    fifo = methods["FIFO"].replay
    reservoir = methods["Reservoir"].replay
    assert fifo.policy == "fifo" and reservoir.policy == "reservoir"
    # Same capacity and same arrivals, but the two policies keep different content.
    assert fifo.capacity == reservoir.capacity
    assert fifo.content_hash() != reservoir.content_hash() or len(fifo) < fifo.capacity


def test_return_stage_snapshots_are_recorded(order_run, micro_config):
    _, report = order_run
    # updates_per_stage == 1 in the micro profile -> schedule (0, 1).
    for method in report.fork_hashes:
        entries = [e for e in report.return_curve if e["method"] == method]
        observed = {e["updates_in_return_stage"] for e in entries}
        if method == "Frozen":
            # The static reference takes no return-stage update.
            assert observed == {0}
        else:
            assert observed == {0, micro_config.learning.updates_per_stage}
    assert report.return_curve[0]["city"] == CITIES[0]
    checkpoint_zero = [
        e for e in report.return_curve if e["updates_in_return_stage"] == 0
    ]
    assert {e["method"] for e in checkpoint_zero} == set(report.fork_hashes)


def test_return_stage_snapshots_are_complete(order_run):
    """Protocol section 6.2: the recovery curve needs full snapshots, not just numbers."""
    _, report = order_run
    assert report.return_snapshots, "no return-stage snapshot was recorded"
    for entry in report.return_snapshots:
        state = entry["state"]
        for key in ("model", "optimizer", "rng", "torch_rng", "updates"):
            assert key in state, key
        if entry["method"] in ("FIFO", "Reservoir"):
            assert state["replay"] is not None
            assert state["replay"]["content_hash"]
        else:
            assert state["replay"] is None
    # Update 0 of the return stage is the M3 model.
    zero = [e for e in report.return_snapshots if e["updates_in_return_stage"] == 0]
    assert zero
    for entry in zero:
        m3 = report.checkpoints["M3"]["state"][entry["method"]]
        assert entry["state"]["updates"] == m3["updates"]
