"""
Billboard geometry for display and evaluation.

Nothing here is on the decision path. These functions describe the billboard
as seen from a person, or measure by how much a gaze misses it, which is useful
for overlays, for debugging, and for comparing a hit/miss decision against a
continuous score on labeled data.

Same world frame as billboard_geometry.py.
"""

import numpy as np

from src.geometry.billboard_geometry import (
    angle_between,
    gaze_hits_billboard,
    get_billboard_rectangle,
    position_in_front,
    unit_vector,
)


def get_billboard_center(config):
    """The billboard's center point (X, Y, Z)."""
    return (0.0, (config["BOTTOM_HEIGHT"] + config["TOP_HEIGHT"]) / 2.0, 0.0)


def get_billboard_corners(config):
    """The four corners as {"top_left", "top_right", "bottom_left", "bottom_right"}, each (X, Y, Z)."""
    rect = get_billboard_rectangle(config)

    return {
        "top_left": (rect["x_min"], rect["y_max"], 0.0),
        "top_right": (rect["x_max"], rect["y_max"], 0.0),
        "bottom_left": (rect["x_min"], rect["y_min"], 0.0),
        "bottom_right": (rect["x_max"], rect["y_min"], 0.0),
    }


def needed_view_angles(position, config):
    """
    The bearing and elevation (degrees, world frame) a head at this position
    must point to look at the billboard:

      {"center":          (bearing, elevation) toward the billboard's center,
       "bearing_range":   (min, max) over the whole billboard,
       "elevation_range": (min, max) over the whole billboard}

    Bearing is the horizontal angle from straight at the billboard (toward -Z),
    positive toward +X. Elevation is the angle above the horizontal.

    The ranges are exact, but together they form a bounding box. The real set
    of directions that hit the billboard is slightly curved inside it, so use
    gaze_hits_billboard() for decisions.

    Returns None if the person is not in front of the billboard.
    """
    P = position_in_front(position)

    if P is None:
        return None

    rect = get_billboard_rectangle(config)

    def bearing(x):
        # Depends only on x: the billboard plane is a fixed distance P[2] away.
        return float(np.degrees(np.arctan2(x - P[0], P[2])))

    def elevation(x, y):
        return float(np.degrees(np.arctan2(y - P[1], np.hypot(x - P[0], P[2]))))

    # The point across the billboard's width that is closest to the person
    # sideways: the person's own X, limited to the billboard's width.
    x_near = float(np.clip(P[0], rect["x_min"], rect["x_max"]))

    # At a given height, elevation is largest at x_near (shortest distance)
    # and smallest at the far side edge, so the extremes are among these six.
    elevations = [
        elevation(x, y)
        for x in (rect["x_min"], rect["x_max"], x_near)
        for y in (rect["y_min"], rect["y_max"])
    ]
    bearings = [bearing(rect["x_min"]), bearing(rect["x_max"])]

    center_x, center_y, _ = get_billboard_center(config)

    return {
        "center": (bearing(center_x), elevation(center_x, center_y)),
        "bearing_range": (min(bearings), max(bearings)),
        "elevation_range": (min(elevations), max(elevations)),
    }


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
    ends = min(angle_between(g, a), angle_between(g, b))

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

    return angle_between(g, q) if on_arc else ends


def angular_distance_to_billboard(position, gaze_direction, config):
    """
    By how many degrees a gaze misses the billboard: 0 if the gaze ray hits it,
    otherwise the smallest angle between the gaze direction and any direction
    from the head to a point of the billboard. Exact, not sampled.

    Returns None if the person is not in front of the billboard.
    """
    P = position_in_front(position)
    g = unit_vector(gaze_direction)

    if P is None:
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
