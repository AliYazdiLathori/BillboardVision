"""
Tunable numbers for the attention estimation.

Geometry of the camera and the billboard lives in camera_billboard.py; this
file holds everything else that is a threshold or an assumption. Sections are
added as the pipeline grows.
"""

ATTENTION_CONFIG = {

    # ------------------------------------------------------------------
    # Head position  (src/geometry/head_position.py)
    # ------------------------------------------------------------------

    # Average height (m) above the ground of the point the head pixel stands
    # for (the average of nose, eyes and ears, a little below the top of the
    # head). Used when the feet cannot be used. This is NOT body height: a
    # 1.7 m person has this point at about 1.57 m.
    "AVERAGE_HEAD_HEIGHT": 1.58,

    # Height (m) of the ankle keypoints above the ground.
    "ANKLE_HEIGHT": 0.08,

    # A computed head height outside this range (m) is not trusted; the
    # average height is used instead. This also bounds the damage a wrong
    # feet position can do.
    "HEAD_HEIGHT_RANGE": (1.2, 2.0),

    # Largest sideways distance (m) allowed between the head's line of sight
    # and the vertical line above the feet. Larger means head and feet do not
    # belong together (for example feet of another person).
    "MAX_HEAD_FEET_OFFSET": 1.0,

    # A box whose bottom is within this many pixels of the bottom edge of the
    # frame is treated as having its feet cut off.
    "FEET_EDGE_MARGIN_PX": 10,

    # Keypoint confidence needed to use an ankle / a face keypoint for
    # locating the feet / the head.
    "ANKLE_MIN_CONFIDENCE": 0.5,
    "HEAD_KEYPOINT_MIN_CONFIDENCE": 0.3,

    # Number of confident face keypoints needed to locate the head.
    "MIN_HEAD_KEYPOINTS": 2,

    # When too few face keypoints are usable, the head point is taken this
    # fraction of the box height below the top of the box. Only used when the
    # feet are visible, because otherwise the box height is truncated.
    "HEAD_TOP_FRACTION": 0.065,
}
