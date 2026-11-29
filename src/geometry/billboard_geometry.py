"""
Billboard geometry: the functions the decisions use.

World frame (same as camera_geometry.py): X right, Y up, Z away from the
billboard's face. The billboard is the rectangle X in [-WIDTH/2, WIDTH/2],
Y in [BOTTOM_HEIGHT, TOP_HEIGHT] in the plane Z = 0. People stand at Z > 0.

Two checks, one for each kind of direction:

  gaze_hits_billboard(position, gaze_direction, config)
      A full 3D direction, for the head: does the gaze ray cross the billboard?

  horizontal_angular_distance_to_billboard(position, direction, config)
      A direction on the ground, for the torso and the walking direction: how
      many degrees is it from the billboard's side edges? Height is ignored.

Both treat a person who is not in front of the billboard (Z <= 0) as "no".

Everything that is only for display and evaluation (the angle by which a gaze
misses, the angle ranges needed to see the billboard, the corners) is in
billboard_diagnostics.py.
"""

import numpy as np


def get_billboard_rectangle(config):
    """The billboard's extent in its own plane, in meters."""
    half_width = config["WIDTH"] / 2.0

    return {
        "x_min": -half_width,
        "x_max": half_width,
        "y_min": config["BOTTOM_HEIGHT"],
        "y_max": config["TOP_HEIGHT"],
    }


# ----------------------------------------------------------------------
# Small helpers, shared with billboard_diagnostics.py
# ----------------------------------------------------------------------

def position_in_front(position):
    """The position as a float array, or None if the person is not in front of the billboard."""
    P = np.asarray(position, dtype=float)
    return P if P[2] > 0 else None


def unit_vector(vector):
    v = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(v)

    if norm == 0:
        raise ValueError("a direction cannot be the zero vector")

    return v / norm


def angle_between(u, v):
    """Angle in degrees between two vectors of any length."""
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _cross2(a, b):
    """2D cross product: positive if b is counter-clockwise from a."""
    return a[0] * b[1] - a[1] * b[0]


# ----------------------------------------------------------------------
# Head: a 3D gaze against the billboard
# ----------------------------------------------------------------------

def gaze_hit_point(position, gaze_direction):
    """
    Where the gaze ray crosses the billboard's plane (Z = 0), as (X, Y) in
    meters, whether or not that point is inside the billboard.

    The ray is position + t * direction. It reaches Z = 0 when
    position_z + t * direction_z = 0, so t = -position_z / direction_z.

    Returns None if the ray never reaches the plane: the person is not in
    front of the billboard, or looks sideways or away (direction Z >= 0).
    """
    P = position_in_front(position)
    g = unit_vector(gaze_direction)

    if P is None or g[2] >= 0:
        return None

    t = -P[2] / g[2]

    return float(P[0] + t * g[0]), float(P[1] + t * g[1])


def gaze_hits_billboard(position, gaze_direction, config):
    """True if the gaze ray crosses the billboard rectangle (edges count)."""
    hit = gaze_hit_point(position, gaze_direction)

    if hit is None:
        return False

    rect = get_billboard_rectangle(config)
    tol = 1e-9

    return (
        rect["x_min"] - tol <= hit[0] <= rect["x_max"] + tol
        and rect["y_min"] - tol <= hit[1] <= rect["y_max"] + tol
    )


# ----------------------------------------------------------------------
# Torso and walking direction: a direction on the ground
# ----------------------------------------------------------------------

def horizontal_angular_distance_to_billboard(position, direction, config):
    """
    How many degrees, looking down on the map, a direction is from the
    billboard as seen from this position. 0 if the direction points between the
    billboard's two side edges, otherwise the angle to the nearer edge.

    Only the X and Z parts of position and direction are used. For the torso
    (front and back look the same) call it for a direction and for its opposite
    and keep the smaller result.

    Returns None if the person is not in front of the billboard or the
    direction has no horizontal part.
    """
    P = position_in_front(position)
    d = np.array([direction[0], direction[2]], dtype=float)

    if P is None or np.linalg.norm(d) < 1e-12:
        return None

    rect = get_billboard_rectangle(config)

    # Vectors on the map from the person to the billboard's two side edges.
    edge_1 = np.array([rect["x_min"] - P[0], -P[2]])
    edge_2 = np.array([rect["x_max"] - P[0], -P[2]])

    # d points between the edges if it lies on the same side of edge_1 as
    # edge_2, and on the same side of edge_2 as edge_1.
    side = np.sign(_cross2(edge_1, edge_2))

    if np.sign(_cross2(edge_1, d)) == side and np.sign(_cross2(d, edge_2)) == side:
        return 0.0

    return min(angle_between(d, edge_1), angle_between(d, edge_2))
