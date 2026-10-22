"""Coordinate contract: exact rigid transform, exact inverse, rotated velocities."""

from __future__ import annotations

import numpy as np
import pytest

from src.geometry import (
    focal_frame_from_history,
    focal_rotation,
    local_to_world,
    resolve_start_heading,
    world_to_local,
    wrap_angle,
)


def test_round_trip_positions_exact():
    rng = np.random.default_rng(3)
    for _ in range(25):
        heading = rng.uniform(-np.pi, np.pi)
        origin = rng.uniform(-500, 500, size=2)
        pts = rng.uniform(-200, 200, size=(17, 2))
        local = world_to_local(pts, origin, heading)
        back = local_to_world(local, origin, heading)
        assert np.allclose(back, pts, atol=1e-9, rtol=0)


def test_round_trip_velocities_rotate_without_translation():
    heading = 0.7
    origin = np.array([100.0, -50.0])
    velocity = np.array([3.0, 4.0])
    local_v = world_to_local(velocity, origin, heading, rotate_only=True)
    assert np.allclose(local_to_world(local_v, origin, heading, rotate_only=True), velocity)
    # A pure rotation preserves the magnitude and never adds the origin.
    assert np.isclose(np.linalg.norm(local_v), 5.0)
    assert not np.allclose(local_v, velocity + origin)


def test_rotation_is_orthonormal():
    rot = focal_rotation(0.37)
    assert np.allclose(rot @ rot.T, np.eye(2), atol=1e-12)
    assert np.isclose(np.linalg.det(rot), 1.0)


def test_origin_lands_on_the_x_axis():
    heading = 1.1
    origin = np.array([12.0, 30.0])
    ahead = origin + 10.0 * np.array([np.cos(heading), np.sin(heading)])
    local = world_to_local(np.stack([origin, ahead]), origin, heading)
    assert np.allclose(local[0], [0.0, 0.0], atol=1e-12)
    assert np.allclose(local[1], [10.0, 0.0], atol=1e-9)


def test_wrap_angle_range():
    assert wrap_angle(0.0) == 0.0
    assert wrap_angle(np.pi) == pytest.approx(np.pi)
    assert wrap_angle(-np.pi) == pytest.approx(np.pi)
    assert wrap_angle(3 * np.pi) == pytest.approx(np.pi)
    assert wrap_angle(2 * np.pi + 0.25) == pytest.approx(0.25)


def test_focal_frame_from_history_uses_the_last_valid_point():
    history = np.array([[0.0, 0.0], [1.0, 0.0], [9.0, 9.0], [10.0, 0.0]])
    valid = np.array([True, True, False, True])
    origin, heading = focal_frame_from_history(history, valid)
    assert np.allclose(origin, [10.0, 0.0])
    assert heading == pytest.approx(0.0)


def test_missing_heading_rule_is_history_only():
    history = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    valid = np.array([True, True, True])
    heading = resolve_start_heading(history, valid)
    assert heading == pytest.approx(np.pi / 4)
    # A single valid point falls back to a fixed 0.0 rather than inventing motion.
    assert resolve_start_heading(history, np.array([False, False, True])) == 0.0


def test_shape_validation():
    with pytest.raises(ValueError):
        world_to_local(np.zeros((4, 3)), np.zeros(2), 0.0)
    with pytest.raises(ValueError):
        local_to_world(np.zeros((4, 1)), np.zeros(2), 0.0)
