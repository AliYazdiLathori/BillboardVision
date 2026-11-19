"""
Billboard world-position geometry for BillboardVision.

Derives the billboard's position and extent in the same world coordinate
system used by camera_geometry.py:
  X : right   (X = 0 is the billboard's horizontal center)
  Y : up      (height above the ground)
  Z : forward (Z = 0 is the billboard's own face plane)

See camera_geometry.py (same folder) for the full coordinate convention this
module shares.

Looking at the billboard
------------------------
The billboard is the rectangle X in [-WIDTH/2, WIDTH/2], Y in [BOTTOM_HEIGHT,
TOP_HEIGHT] in the plane Z = 0. People stand at Z > 0 and look toward -Z.
Directions are described by two angles in this world frame:
  bearing   : angle in the horizontal plane, 0 = straight at the billboard
              (toward -Z), positive toward +X
  elevation : angle above the horizontal, positive = looking up

A gaze is a ray from the head along such a direction. It hits the billboard
if it crosses the plane Z = 0 inside the rectangle. If it misses,
angular_distance_to_billboard() says by how many degrees.

These angles are in the WORLD frame. How a head-pose model's yaw and pitch
map onto them is a separate question (it depends on the model's frame).

Note: WIDTH and HEIGHT are both given directly in BILLBOARD_CONFIG, but
HEIGHT is also implied by TOP_HEIGHT - BOTTOM_HEIGHT (currently 6.0 - 3.0
= 3.0, matching HEIGHT = 3.0). This module treats BOTTOM_HEIGHT/TOP_HEIGHT
as the source of truth for vertical extent, since they also fix the
billboard's placement above the ground, not just its size -- so HEIGHT
itself is never read here. If HEIGHT and (TOP_HEIGHT - BOTTOM_HEIGHT) are
ever edited out of sync, this module will silently use the latter and
ignore HEIGHT, the same way CAMERA_HEIGHT was dropped in favor of
TOP_HEIGHT + CAMERA_VERTICAL_OFFSET in camera_geometry.py.
"""

import numpy as np

from src.config.camera_billboard import BILLBOARD_CONFIG


def get_billboard_center(config):
    """
    Returns the billboard's center point in world coordinates: (X, Y, Z).
    """
    x = 0.0
    y = (config["BOTTOM_HEIGHT"] + config["TOP_HEIGHT"]) / 2.0
    z = 0.0
    return (x, y, z)


def get_billboard_corners(config):
    """
    Returns the billboard's four corners in world coordinates, as a dict:
    {"top_left", "top_right", "bottom_left", "bottom_right"}, each an
    (X, Y, Z) tuple.

    Useful later for projecting the billboard's outline into an image
    (via CameraGeometry.ground_to_pixel-style logic) or for computing
    the distance from a person to the billboard's nearest edge rather
    than just its center.
    """
    half_width = config["WIDTH"] / 2.0
    bottom = config["BOTTOM_HEIGHT"]
    top = config["TOP_HEIGHT"]

    return {
        "top_left": (-half_width, top, 0.0),
        "top_right": (half_width, top, 0.0),
        "bottom_left": (-half_width, bottom, 0.0),
        "bottom_right": (half_width, bottom, 0.0),
    }


def get_billboard_rectangle(config):
    """
    Returns the billboard's extent in its own plane (Z = 0), in meters:
    {"x_min", "x_max", "y_min", "y_max"}.
    """
    half_width = config["WIDTH"] / 2.0

    return {
        "x_min": -half_width,
        "x_max": half_width,
        "y_min": config["BOTTOM_HEIGHT"],
        "y_max": config["TOP_HEIGHT"],
    }


# ----------------------------------------------------------------------
# Directions and angles
# ----------------------------------------------------------------------

def direction_from_angles(bearing_deg, elevation_deg):
    """Unit direction (X, Y, Z) for a bearing and an elevation, in degrees."""
    b = np.radians(bearing_deg)
    e = np.radians(elevation_deg)

    return np.array(
        [np.cos(e) * np.sin(b), np.sin(e), -np.cos(e) * np.cos(b)]
    )


def angles_from_direction(direction):
    """(bearing, elevation) in degrees of a direction vector (X, Y, Z)."""
    v = np.asarray(direction, dtype=float)

    bearing = np.degrees(np.arctan2(v[0], -v[2]))
    elevation = np.degrees(np.arctan2(v[1], np.hypot(v[0], v[2])))

    return float(bearing), float(elevation)


def _unit(vector):
    v = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(v)

    if norm == 0:
        raise ValueError("a direction cannot be the zero vector")

    return v / norm


def _angle_between(u, v):
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ----------------------------------------------------------------------
# Gaze against the billboard
# ----------------------------------------------------------------------

def gaze_hit_point(head_position, gaze_direction, config):
    """
    Where the gaze ray crosses the billboard's plane (Z = 0), as (X, Y) in
    meters -- whether or not that point is inside the billboard.

    Returns None if the ray never reaches the plane: the person is not in
    front of it (Z <= 0), or looks sideways or away (direction has Z >= 0).
    """
    P = np.asarray(head_position, dtype=float)
    g = _unit(gaze_direction)

    if P[2] <= 0 or g[2] >= 0:
        return None

    t = -P[2] / g[2]

    return float(P[0] + t * g[0]), float(P[1] + t * g[1])


def gaze_hits_billboard(head_position, gaze_direction, config):
    """True if the gaze ray crosses the billboard rectangle (edges count)."""
    hit = gaze_hit_point(head_position, gaze_direction, config)

    if hit is None:
        return False

    rect = get_billboard_rectangle(config)
    tol = 1e-9

    return (
        rect["x_min"] - tol <= hit[0] <= rect["x_max"] + tol
        and rect["y_min"] - tol <= hit[1] <= rect["y_max"] + tol
    )


def _angle_to_edge(g, a, b):
    """
    Smallest angle (degrees) between the unit direction g and any direction
    from the head to a point on a straight edge. a and b are the vectors from
    the head to the two ends of the edge.

    Seen from the head, a straight edge is an arc of a great circle. The
    closest point of that circle to g is g projected onto the circle's plane.
    If that point lies on the arc, it is the answer; otherwise the closest
    point is one of the two ends.
    """
    ends = min(_angle_between(g, a), _angle_between(g, b))

    n = np.cross(a, b)
    n_norm = np.linalg.norm(n)

    if n_norm < 1e-12:
        return ends

    n = n / n_norm
    q = g - np.dot(g, n) * n
    q_norm = np.linalg.norm(q)

    if q_norm < 1e-12:
        return 90.0  # g is perpendicular to the plane: every point is 90 deg away

    q = q / q_norm

    on_arc = (
        np.dot(np.cross(a, q), n) >= -1e-12
        and np.dot(np.cross(q, b), n) >= -1e-12
    )

    return _angle_between(g, q) if on_arc else ends


def angular_distance_to_billboard(head_position, gaze_direction, config):
    """
    How far (degrees) the gaze is from the billboard: 0 if the gaze ray
    hits it, otherwise the smallest angle between the gaze direction and
    any direction from the head to a point of the billboard.

    Exact, not sampled. Returns None if the person is not in front of the
    billboard (Z <= 0).
    """
    P = np.asarray(head_position, dtype=float)
    g = _unit(gaze_direction)

    if P[2] <= 0:
        return None

    if gaze_hits_billboard(P, g, config):
        return 0.0

    rect = get_billboard_rectangle(config)

    corners = [
        np.array([rect["x_min"], rect["y_min"], 0.0]) - P,
        np.array([rect["x_max"], rect["y_min"], 0.0]) - P,
        np.array([rect["x_max"], rect["y_max"], 0.0]) - P,
        np.array([rect["x_min"], rect["y_max"], 0.0]) - P,
    ]

    # A gaze that misses is closest to the boundary of the billboard.
    return min(
        _angle_to_edge(g, corners[i], corners[(i + 1) % 4]) for i in range(4)
    )


def needed_view_angles(head_position, config):
    """
    The bearing and elevation (degrees, world frame) a head at this position
    must point to look at the billboard:

      {"center":          (bearing, elevation) toward the billboard's center,
       "bearing_range":   (min, max) over the whole billboard,
       "elevation_range": (min, max) over the whole billboard}

    The two ranges are exact, but together they form a bounding box: the real
    set of directions that hit the billboard is slightly curved inside it. Use
    gaze_hits_billboard() or angular_distance_to_billboard() for the decision.

    Returns None if the person is not in front of the billboard (Z <= 0).
    """
    P = np.asarray(head_position, dtype=float)

    if P[2] <= 0:
        return None

    rect = get_billboard_rectangle(config)

    def look(x, y):
        return angles_from_direction(np.array([x, y, 0.0]) - P)

    center_x, center_y, _ = get_billboard_center(config)

    # Bearing depends only on X, so the two side edges give its extremes.
    bearings = [look(x, rect["y_min"])[0] for x in (rect["x_min"], rect["x_max"])]

    # For a given height, elevation is largest where the billboard is closest
    # to the head (in X) and smallest where it is farthest, so the extremes
    # are at the two side edges and at the point straight in front of the head.
    x_near = min(max(P[0], rect["x_min"]), rect["x_max"])
    elevations = [
        look(x, y)[1]
        for x in (rect["x_min"], rect["x_max"], x_near)
        for y in (rect["y_min"], rect["y_max"])
    ]

    return {
        "center": look(center_x, center_y),
        "bearing_range": (min(bearings), max(bearings)),
        "elevation_range": (min(elevations), max(elevations)),
    }


if __name__ == "__main__":
    # Minimal self-test / sanity check.
    # Run directly: python -m src.geometry.billboard_geometry

    center = get_billboard_center(BILLBOARD_CONFIG)
    print(f"Billboard center: {center}")
    assert center == (0.0, 4.5, 0.0)

    corners = get_billboard_corners(BILLBOARD_CONFIG)
    for name, point in corners.items():
        print(f"  {name}: {point}")

    assert corners["top_left"][0] == -3.0
    assert corners["top_right"][0] == 3.0
    assert corners["bottom_left"][1] == 3.0
    assert corners["top_left"][1] == 6.0
    print("Self-test OK.")