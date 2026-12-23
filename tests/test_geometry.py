import numpy as np
import pytest

from src.geometry import TrackGeometry


def straight(n=4, length=10.0, width=8.0):
    nodes = np.array(
        [[[i * length, 0, 0], [(i + 1) * length, 0, 0]] for i in range(n)], dtype=np.float32
    )
    return TrackGeometry(nodes, np.full((n, 1), width, dtype=np.float32))


def test_offset_matches_sympy_reference():
    from sympy import Line3D, Point3D

    rng = np.random.default_rng(0)
    a = rng.uniform(-50, 50, (20, 3))
    a[:, 1] = 0
    b = a + rng.uniform(5, 15, (20, 3))
    b[:, 1] = 0
    geo = TrackGeometry(np.stack([a, b], 1), np.full((20, 1), 100.0))
    for i in range(20):
        p = a[i] + 0.5 * (b[i] - a[i]) + np.array([0.3, 0, -0.2])
        pose = geo.query(p, p + (b[i] - a[i]))
        line = Line3D(Point3D(*a[pose.segment]), Point3D(*b[pose.segment]))
        ref = float(line.distance(Point3D(*p)).evalf())
        assert abs(abs(pose.offset) - ref) < 1e-4


def test_offset_sign_and_on_track():
    geo = straight()
    assert geo.query(np.array([15, 0, 3.0]), np.array([16, 0, 3.0])).offset == pytest.approx(3.0)
    assert geo.query(np.array([15, 0, -3.0]), np.array([16, 0, -3.0])).offset == pytest.approx(-3.0)
    assert geo.query(np.array([15, 0, 3.9]), np.array([16, 0, 3.9])).on_track
    assert not geo.query(np.array([15, 0, 4.1]), np.array([16, 0, 4.1])).on_track


def test_heading_aligned_perpendicular_and_flipped():
    geo = straight()
    p = np.array([15, 0, 0.0])
    aligned = geo.query(p, p + [1, 0, 0])
    assert aligned.heading_cos == pytest.approx(1.0)
    assert aligned.heading_sin == pytest.approx(0.0, abs=1e-6)
    assert geo.query(p, p + [0, 0, 1]).heading_sin == pytest.approx(1.0)
    flipped = TrackGeometry(geo.path_nodes, geo.path_width, flip_direction=True)
    assert flipped.query(p, p + [1, 0, 0]).heading_cos == pytest.approx(-1.0)


def test_bridge_picks_same_level_segment():
    nodes = np.array([[[0, 0, -10], [0, 0, 10]], [[-10, 8, 0], [10, 8, 0]]], dtype=np.float32)
    geo = TrackGeometry(nodes, np.full((2, 1), 6.0, dtype=np.float32))
    assert geo.query(np.array([1, 8, 0.5]), np.array([2, 8, 0.5])).segment == 1
    assert geo.query(np.array([0.5, 0, 1]), np.array([0.5, 0, 2])).segment == 0


def test_nearest_answers_many_points_like_a_plain_search():
    rng = np.random.default_rng(0)
    nodes = np.cumsum(rng.normal(size=(61, 3)) * [5, 1, 5], axis=0)
    path = np.stack([nodes[:-1], nodes[1:]], axis=1)
    points = nodes[rng.integers(0, 61, 200)] + rng.normal(size=(200, 3)) * 4
    segments, along = TrackGeometry(path, np.ones(60)).nearest(points)
    for p, s, t in zip(points, segments, along):
        ts = np.clip([(p - a) @ (b - a) / ((b - a) @ (b - a)) for a, b in path], 0, 1)
        far = [np.linalg.norm(p - (a + u * (b - a))) for (a, b), u in zip(path, ts)]
        assert far[s] == pytest.approx(min(far)) and t == pytest.approx(ts[s])
