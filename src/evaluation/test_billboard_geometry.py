"""
Tests for the gaze functions in src/geometry/billboard_geometry.py.

The exact angular distance is checked against a brute-force search over a dense
grid of points on the billboard, which shares no code with the exact method.

Run from the project root:  python -m pytest tests/test_billboard_geometry.py
"""

import numpy as np

from src.config.camera_billboard import BILLBOARD_CONFIG
from src.geometry.billboard_geometry import (
    angles_from_direction,
    angular_distance_to_billboard,
    direction_from_angles,
    gaze_hit_point,
    gaze_hits_billboard,
    get_billboard_center,
    get_billboard_corners,
    get_billboard_rectangle,
    needed_view_angles,
)

CFG = BILLBOARD_CONFIG
RECT = get_billboard_rectangle(CFG)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def toward(P, target):
    return unit(np.asarray(target, dtype=float) - np.asarray(P, dtype=float))


def grid_vectors(P, nx=801, ny=401):
    """Vectors from the head to a dense grid of points on the billboard."""
    xs = np.linspace(RECT["x_min"], RECT["x_max"], nx)
    ys = np.linspace(RECT["y_min"], RECT["y_max"], ny)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X - P[0], Y - P[1], -P[2] * np.ones_like(X)], axis=-1)


def brute_force_distance(P, g):
    V = grid_vectors(P)
    cos = (V @ g) / np.linalg.norm(V, axis=-1)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).min())


# ----------------------------------------------------------------------
# Basics
# ----------------------------------------------------------------------

def test_rectangle_from_config():
    assert RECT == {"x_min": -3.0, "x_max": 3.0, "y_min": 3.0, "y_max": 6.0}


def test_cardinal_directions():
    assert np.allclose(direction_from_angles(0, 0), [0, 0, -1])
    assert np.allclose(direction_from_angles(90, 0), [1, 0, 0])
    assert np.allclose(direction_from_angles(0, 90), [0, 1, 0])
    assert np.allclose(direction_from_angles(-90, 0), [-1, 0, 0])


def test_angles_round_trip():
    rng = np.random.default_rng(0)

    for _ in range(200):
        bearing = rng.uniform(-179, 179)
        elevation = rng.uniform(-89, 89)
        back = angles_from_direction(direction_from_angles(bearing, elevation))

        assert abs(back[0] - bearing) < 1e-9 and abs(back[1] - elevation) < 1e-9


def test_zero_direction_raises():
    try:
        gaze_hit_point([0, 1.6, 10], [0, 0, 0], CFG)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_gaze_length_does_not_matter():
    P = [2.0, 1.6, 12.0]
    g = toward(P, [0.5, 4.0, 0])

    assert gaze_hit_point(P, g, CFG) == gaze_hit_point(P, 7.5 * g, CFG)
    assert angular_distance_to_billboard(P, 7.5 * g, CFG) == 0.0


# ----------------------------------------------------------------------
# Hitting the billboard
# ----------------------------------------------------------------------

def test_looking_at_center_and_corners_hits():
    targets = [get_billboard_center(CFG)] + list(get_billboard_corners(CFG).values())

    for P in ([0, 1.6, 12], [8, 1.6, 12], [-5, 1.7, 30], [1, 1.0, 8]):
        for target in targets:
            g = toward(P, target)

            assert gaze_hits_billboard(P, g, CFG)
            assert angular_distance_to_billboard(P, g, CFG) < 1e-6


def test_hit_point_is_the_target():
    rng = np.random.default_rng(1)

    for _ in range(100):
        P = [rng.uniform(-10, 10), rng.uniform(1.0, 1.8), rng.uniform(7, 40)]
        target = [rng.uniform(-3, 3), rng.uniform(3, 6), 0.0]

        hit = gaze_hit_point(P, toward(P, target), CFG)

        assert abs(hit[0] - target[0]) < 1e-9 and abs(hit[1] - target[1]) < 1e-9


def test_level_gaze_from_12m_misses_below_the_bottom_edge():
    P = [0, 1.6, 12]
    g = direction_from_angles(0, 0)

    assert not gaze_hits_billboard(P, g, CFG)

    expected = np.degrees(np.arctan2(3.0 - 1.6, 12.0))  # bottom edge, straight ahead
    assert abs(angular_distance_to_billboard(P, g, CFG) - expected) < 1e-9


def test_gaze_just_outside_each_edge_misses():
    P = [0, 1.6, 12]

    for target in ([3.4, 4.5, 0], [-3.4, 4.5, 0], [0, 6.4, 0], [0, 2.6, 0]):
        g = toward(P, target)

        assert not gaze_hits_billboard(P, g, CFG)
        assert angular_distance_to_billboard(P, g, CFG) > 0


# ----------------------------------------------------------------------
# Exactness of the angular distance
# ----------------------------------------------------------------------

def test_distance_matches_brute_force():
    rng = np.random.default_rng(2)

    for case in range(80):
        P = np.array([rng.uniform(-12, 12), rng.uniform(1.0, 1.8), rng.uniform(7, 40)])

        if case % 2 == 0:
            g = unit(rng.normal(size=3))                       # any direction
        else:
            center_dir = toward(P, get_billboard_center(CFG))   # near the billboard
            g = unit(center_dir + rng.normal(scale=0.35, size=3))

        exact = angular_distance_to_billboard(P, g, CFG)
        brute = brute_force_distance(P, g)

        assert exact <= brute + 1e-6          # sampling can only overestimate
        assert brute - exact < 0.1            # and only by the grid spacing


def test_looking_away_is_more_than_90_degrees_from_the_billboard():
    P = np.array([1.0, 1.6, 15.0])
    g = np.array([0.0, 0.0, 1.0])

    assert gaze_hit_point(P, g, CFG) is None
    assert not gaze_hits_billboard(P, g, CFG)

    exact = angular_distance_to_billboard(P, g, CFG)

    assert exact > 90.0
    assert abs(exact - brute_force_distance(P, g)) < 0.1


def test_sideways_gaze_has_no_hit_point():
    P = [0, 1.6, 12]
    g = [1.0, 0.0, 0.0]

    assert gaze_hit_point(P, g, CFG) is None
    assert angular_distance_to_billboard(P, g, CFG) > 0


# ----------------------------------------------------------------------
# Not in front of the billboard
# ----------------------------------------------------------------------

def test_head_not_in_front_returns_none():
    for P in ([0, 1.6, 0.0], [0, 1.6, -5.0]):
        g = [0, 0, -1.0]

        assert gaze_hit_point(P, g, CFG) is None
        assert not gaze_hits_billboard(P, g, CFG)
        assert angular_distance_to_billboard(P, g, CFG) is None
        assert needed_view_angles(P, CFG) is None


# ----------------------------------------------------------------------
# Needed view angles
# ----------------------------------------------------------------------

def test_needed_angles_known_values():
    a = needed_view_angles([0, 1.6, 12], CFG)

    assert abs(a["center"][0]) < 1e-9
    assert abs(a["center"][1] - 13.59) < 0.01
    assert abs(a["bearing_range"][0] + 14.04) < 0.01 and abs(a["bearing_range"][1] - 14.04) < 0.01
    assert abs(a["elevation_range"][0] - 6.46) < 0.01
    assert abs(a["elevation_range"][1] - 20.14) < 0.01      # top edge straight ahead, not a corner

    b = needed_view_angles([8, 1.6, 12], CFG)

    assert abs(b["elevation_range"][0] - 4.92) < 0.01
    assert abs(b["elevation_range"][1] - 18.70) < 0.01


def test_needed_angles_match_dense_sampling():
    rng = np.random.default_rng(3)

    for _ in range(60):
        P = np.array([rng.uniform(-15, 15), rng.uniform(0.8, 6.5), rng.uniform(5, 40)])

        V = grid_vectors(P)
        bearing = np.degrees(np.arctan2(V[..., 0], -V[..., 2]))
        elevation = np.degrees(np.arctan2(V[..., 1], np.hypot(V[..., 0], V[..., 2])))

        a = needed_view_angles(P, CFG)

        assert abs(a["bearing_range"][0] - bearing.min()) < 0.05
        assert abs(a["bearing_range"][1] - bearing.max()) < 0.05
        assert abs(a["elevation_range"][0] - elevation.min()) < 0.05
        assert abs(a["elevation_range"][1] - elevation.max()) < 0.05


def test_gaze_at_needed_center_angles_hits():
    P = np.array([-4.0, 1.6, 18.0])
    a = needed_view_angles(P, CFG)

    g = direction_from_angles(*a["center"])

    assert gaze_hits_billboard(P, g, CFG)
