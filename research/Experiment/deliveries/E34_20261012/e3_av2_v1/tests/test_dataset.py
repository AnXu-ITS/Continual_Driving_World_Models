"""Dataset contract: eligibility, fixed tensors, history-only selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.config import HISTORY_STEPS, ORIGIN_INDEX, default_tensor_spec
from src.dataset import (
    EXCLUSION_REASONS,
    MapStore,
    labels_view,
    load_map_json,
    preprocess_scenario,
    read_scenario_parquet,
    resample_polyline,
    select_actor_slots,
    window_anomaly,
)
from src.geometry import local_to_world
from src.synthetic import ScenarioSpec, make_map, make_scenario, write_scenario

SPEC = default_tensor_spec()


def _preprocess(scenario, map_json, cfg, tmp_path, name="fixture", layout="archive"):
    paths = write_scenario(scenario, tmp_path, map_json=map_json, layout=layout)
    raw = read_scenario_parquet(paths["parquet"])
    map_data = load_map_json(paths["map"]) if map_json is not None else None
    sample, reason, stats = preprocess_scenario(raw, map_data, SPEC, cfg, "g0", "file")
    return sample, reason, stats


@pytest.fixture()
def cfg(base_config):
    return base_config.dataset


def test_fixed_tensor_contract(one_sample):
    spec = default_tensor_spec()
    for name, shape in spec.shapes.items():
        arr = one_sample.tensors[name]
        assert arr.shape == shape, name
        assert str(arr.dtype) == spec.dtypes[name], name
    assert one_sample.nbytes() == spec.slot_nbytes() == 88_064


def test_healthy_scenario_is_eligible(cfg, tmp_path):
    scenario = make_scenario("ok-1", city="PIT", seed=5)
    sample, reason, stats = _preprocess(
        scenario, make_map(seed=1, origin=(587000.0, 4474000.0)), cfg, tmp_path
    )
    assert reason == ""
    assert sample is not None
    assert stats["n_valid_future"] == 60
    assert stats["n_valid_history"] == 50
    assert stats["valid_at_origin"]


@pytest.mark.parametrize(
    "spec_kwargs,expected",
    [
        ({"focal_type": "pedestrian"}, "focal_not_vehicle"),
        ({"missing_future_tail": 3}, "insufficient_future_labels"),
        ({"missing_history_prefix": 45}, "insufficient_history"),
        ({"observed_in_future": True}, "observed_segment_anomaly"),
        ({"dt_ns": 200_000_000}, "timestamp_dt_anomaly"),
    ],
)
def test_eligibility_reasons_are_controlled(cfg, tmp_path, spec_kwargs, expected):
    scenario = make_scenario("bad-1", city="PIT", seed=6, spec=ScenarioSpec(**spec_kwargs))
    _, reason, _ = _preprocess(
        scenario, make_map(seed=1, origin=(587000.0, 4474000.0)), cfg, tmp_path
    )
    assert reason == expected
    assert reason in EXCLUSION_REASONS


def test_missing_map_is_a_data_problem_not_a_silent_substitute(cfg, tmp_path):
    scenario = make_scenario("nomap-1", city="PIT", seed=7)
    _, reason, stats = _preprocess(scenario, None, cfg, tmp_path)
    assert reason == "map_missing"
    assert stats["map_present"] is False


def test_map_store_reports_missing_instead_of_guessing(cfg, tmp_path):
    scenario = make_scenario("nomap-2", city="PIT", seed=8)
    paths = write_scenario(scenario, tmp_path, map_json=None)
    store = MapStore(search_roots=[])
    map_data, source = store.get(read_scenario_parquet(paths["parquet"]))
    assert map_data is None and source == "missing"


def test_actor_selection_is_ordered_by_history_distance(cfg, tmp_path):
    scenario = make_scenario("slots-1", city="PIT", seed=9, spec=ScenarioSpec(n_neighbours=10))
    foc = scenario.track(scenario.focal_track_id)
    ids, distances = select_actor_slots(scenario, foc, cfg, 6)
    assert ids[0] == scenario.focal_track_id
    assert distances[0] == 0.0
    assert list(distances[1:]) == sorted(distances[1:])
    assert len(ids) <= 6


def test_actor_selection_uses_history_only(cfg, tmp_path):
    """A changed future must not change which actors are in the context window."""
    base_map = make_map(seed=2, origin=(587000.0, 4474000.0))
    scenario = make_scenario("hist-1", city="PIT", seed=10, spec=ScenarioSpec(n_neighbours=6))
    for track in scenario.tracks[1:]:
        track.position[HISTORY_STEPS:] = 1.0e5  # absurd futures
        track.velocity[HISTORY_STEPS:] = -500.0
        track.heading[HISTORY_STEPS:] = 3.0
    sample_a, reason_a, _ = _preprocess(scenario, base_map, cfg, tmp_path / "a")

    scenario_b = make_scenario("hist-1", city="PIT", seed=10, spec=ScenarioSpec(n_neighbours=6))
    sample_b, reason_b, _ = _preprocess(scenario_b, base_map, cfg, tmp_path / "b")

    assert reason_a == reason_b == ""
    assert np.array_equal(
        sample_a.tensors["actor_valid"][:, :HISTORY_STEPS],
        sample_b.tensors["actor_valid"][:, :HISTORY_STEPS],
    )
    assert np.array_equal(
        sample_a.tensors["actor_states"][:, :HISTORY_STEPS],
        sample_b.tensors["actor_states"][:, :HISTORY_STEPS],
    )
    assert np.array_equal(sample_a.tensors["actor_type"], sample_b.tensors["actor_type"])


def test_map_selection_ignores_the_true_future(cfg, tmp_path):
    """Protocol section 5.2: the map is centred on the origin, never clipped by the future."""
    base_map = make_map(seed=3, origin=(587000.0, 4474000.0))
    scenario = make_scenario("map-1", city="PIT", seed=11)
    sample_a, reason_a, _ = _preprocess(scenario, base_map, cfg, tmp_path / "a")

    up_turn = make_scenario("map-1", city="PIT", seed=11)
    focal = up_turn.track(up_turn.focal_track_id)
    focal.position[50:] = focal.position[ORIGIN_INDEX] - np.cumsum(
        np.tile(np.array([0.0, 5.0]), (60, 1)), axis=0
    )
    sample_b, reason_b, _ = _preprocess(up_turn, base_map, cfg, tmp_path / "b")

    assert reason_a == reason_b == ""
    assert np.array_equal(sample_a.tensors["map_points"], sample_b.tensors["map_points"])
    assert np.array_equal(
        sample_a.tensors["map_polyline_valid"], sample_b.tensors["map_polyline_valid"]
    )
    assert np.array_equal(sample_a.tensors["map_attrs"], sample_b.tensors["map_attrs"])
    assert sample_a.meta["stats"]["origin_x"] == pytest.approx(
        sample_b.meta["stats"]["origin_x"]
    )


def test_map_polyline_count_is_capped_and_padded(cfg, tmp_path):
    scenario = make_scenario("map-2", city="PIT", seed=12)
    big_map = make_map(seed=4, origin=(587000.0, 4474000.0), n_roads=8, segments_per_road=20)
    sample, reason, stats = _preprocess(scenario, big_map, cfg, tmp_path)
    assert reason == ""
    assert stats["n_map_polylines_total"] > SPEC.map_polylines
    valid = sample.tensors["map_polyline_valid"]
    assert valid.sum() == SPEC.map_polylines
    assert sample.tensors["map_points"].shape == (64, 20, 4)


def test_small_map_is_padded_with_masks(cfg, tmp_path):
    scenario = make_scenario("map-3", city="PIT", seed=13)
    small_map = make_map(seed=5, origin=(587000.0, 4474000.0), n_roads=1, segments_per_road=1, n_crosswalks=0)
    sample, reason, _ = _preprocess(scenario, small_map, cfg, tmp_path)
    assert reason == ""
    assert 0 < sample.tensors["map_polyline_valid"].sum() < SPEC.map_polylines
    invalid = ~sample.tensors["map_polyline_valid"]
    assert not sample.tensors["map_points"][invalid].any()


def test_aux_targets_are_vehicles_visible_at_the_origin(one_sample):
    types = one_sample.tensors["actor_type"]
    aux = one_sample.tensors["aux_target"]
    valid = one_sample.tensors["actor_valid"]
    from src.config import OBJECT_TYPE_CODES

    assert not aux[0], "the focal is not its own auxiliary target"
    for slot in np.flatnonzero(aux):
        assert types[slot] == OBJECT_TYPE_CODES["vehicle"]
        assert valid[slot, ORIGIN_INDEX]


def test_local_frame_round_trips_back_to_world(one_sample):
    stats = one_sample.meta["stats"]
    origin = np.array([stats["origin_x"], stats["origin_y"]])
    heading = stats["origin_heading_rad"]
    local = one_sample.tensors["actor_states"][0, ORIGIN_INDEX, :2]
    world = local_to_world(local, origin, heading)
    assert np.allclose(world, origin, atol=1e-6)


def test_resample_polyline_pads_and_marks(  ):
    points = np.array([[0.0, 0.0], [10.0, 0.0]])
    out, valid = resample_polyline(points, 20)
    assert out.shape == (20, 2) and valid.all()
    assert np.allclose(np.linalg.norm(np.diff(out, axis=0), axis=1), 10.0 / 19, atol=1e-9)
    single, single_valid = resample_polyline(np.array([[3.0, 4.0]]), 20)
    assert single_valid.sum() == 1 and np.allclose(single[0], [3.0, 4.0])
    assert not single[1:].any()


def test_labels_come_from_the_slot_and_respect_validity(one_sample):
    labels = labels_view(one_sample.tensors)
    valid = one_sample.tensors["actor_valid"]
    assert np.array_equal(labels["future_valid"], valid[:, HISTORY_STEPS:])
    assert np.array_equal(
        labels["aux_target"], one_sample.tensors["aux_target"]
    )


def test_window_anomaly_detection(cfg):
    ok = make_scenario("w-1", city="PIT", seed=14)
    assert window_anomaly(ok, cfg) is None
    bad = make_scenario("w-2", city="PIT", seed=15, spec=ScenarioSpec(observed_in_future=True))
    assert window_anomaly(bad, cfg) == "observed_segment_anomaly"
    slow = make_scenario("w-3", city="PIT", seed=16, spec=ScenarioSpec(dt_ns=300_000_000))
    assert window_anomaly(slow, cfg) == "timestamp_dt_anomaly"


def test_synthetic_parquet_round_trips_through_the_official_loader(tmp_path):
    """Keeps the fixture schema honest against the installed official API."""
    pytest.importorskip("av2.datasets.motion_forecasting.scenario_serialization")
    from av2.datasets.motion_forecasting.scenario_serialization import (
        load_argoverse_scenario_parquet,
    )

    scenario = make_scenario("roundtrip-1", city="PIT", seed=17)
    paths = write_scenario(scenario, tmp_path, map_json=make_map(1), layout="archive")
    loaded = load_argoverse_scenario_parquet(Path(paths["parquet"]))
    assert loaded.scenario_id == scenario.scenario_id
    assert loaded.city_name == scenario.city_name
    assert loaded.focal_track_id == scenario.focal_track_id
    assert len(loaded.timestamps_ns) == 110
    focal = next(t for t in loaded.tracks if t.track_id == scenario.focal_track_id)
    assert len(focal.object_states) == 110
    observed = [s.observed for s in focal.object_states]
    assert all(observed[:50]) and not any(observed[50:])


def test_synthetic_map_fixture_is_readable_by_the_official_map_api(tmp_path):
    """The map fixture must be a valid official ``log_map_archive_*.json``."""
    map_api = pytest.importorskip("av2.map.map_api")
    import json

    path = tmp_path / "log_map_archive_fixture-1.json"
    path.write_text(json.dumps(make_map(seed=1, origin=(0.0, 0.0))), encoding="utf-8")
    static_map = map_api.ArgoverseStaticMap.from_json(path)
    assert len(static_map.vector_lane_segments) > 0
    assert len(static_map.vector_pedestrian_crossings) >= 1
    centerline = static_map.get_lane_segment_centerline(next(iter(static_map.vector_lane_segments)))
    assert centerline.shape[1] == 3
