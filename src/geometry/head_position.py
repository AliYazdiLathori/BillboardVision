"""
Head position of a person in world coordinates.

A single pixel only gives a line of sight, not a position. The head position
is found by adding one fact about the person.

Method C (computed height), used when the feet can be used
-----------------------------------------------------------
The feet touch the ground, so their pixel gives a ground position (X0, Z0).
The head is assumed to be above the feet. The head pixel's line of sight
passes over that spot at some height, and that height is the person's head
height. The head position is the point on the line of sight closest to the
vertical line standing on the feet.

Two checks guard it. The computed height must lie in HEAD_HEIGHT_RANGE, and
the line of sight must pass within MAX_HEAD_FEET_OFFSET of the vertical line.
The first catches feet that are wrong in depth, the second catches feet that
are wrong sideways. If a check fails, the average height is used instead.

Fallback (average height), used when the feet cannot be used
------------------------------------------------------------
The head's line of sight is intersected with the horizontal plane at
AVERAGE_HEAD_HEIGHT. This is used when the feet are cut off by the bottom of
the frame (a box bottom at the frame edge says nothing about the feet), when
the feet position fails a check, or when the feet are not seen at all.

Feet
----
For walking people the midpoint of the two ankles is a better ground point
than the bottom of the box, which follows whichever foot is lowest. Ankle
keypoints sit above the ground, so they are intersected with a plane at
ANKLE_HEIGHT. If no ankle is confident, the bottom of the box is used
(sole level).

Assumptions: flat ground, person upright enough that the head is roughly
above the feet, and all pixels expressed in the same frame size as the
CameraGeometry instance (the original frame, not a resized one).
"""

from dataclasses import dataclass

import numpy as np

from src.config.attention_config import ATTENTION_CONFIG


# COCO keypoint indices (YOLO pose)
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 0, 1, 2, 3, 4
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
FACE_KEYPOINTS = (NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR)


@dataclass
class HeadPosition:
    """
    position : (X, Y, Z) world coordinates of the head point
    ground   : (X, Z) under the person (for the fallback: under the head)
    source   : "computed", "average_height" or "feet_only"
    note     : "ok", or why the computed method was not used:
               "feet_not_visible", "feet_above_horizon", "height_out_of_range",
               "head_feet_offset", "head_feet_inconsistent",
               "head_above_horizon", "no_head_pixel"
    """

    position: np.ndarray
    ground: tuple
    source: str
    note: str


class HeadPositionEstimator:

    def __init__(self, camera_geometry, config=None):

        cfg = ATTENTION_CONFIG if config is None else config

        self.geo = camera_geometry

        self.average_head_height = cfg["AVERAGE_HEAD_HEIGHT"]
        self.ankle_height = cfg["ANKLE_HEIGHT"]
        self.height_range = cfg["HEAD_HEIGHT_RANGE"]
        self.max_offset = cfg["MAX_HEAD_FEET_OFFSET"]
        self.edge_margin = cfg["FEET_EDGE_MARGIN_PX"]
        self.ankle_min_confidence = cfg["ANKLE_MIN_CONFIDENCE"]
        self.head_min_confidence = cfg["HEAD_KEYPOINT_MIN_CONFIDENCE"]
        self.min_head_keypoints = cfg["MIN_HEAD_KEYPOINTS"]
        self.head_top_fraction = cfg["HEAD_TOP_FRACTION"]

    # ------------------------------------------------------------------
    # Finding the feet and the head in the pose
    # ------------------------------------------------------------------

    def feet_from_pose(self, keypoints, confidences, bbox):
        """
        Returns (pixel, plane_height) for locating the feet, or (None, None)
        when the feet are outside the frame.

        keypoints: (17, 2) pixel coordinates, confidences: (17,),
        bbox: [x1, y1, x2, y2].
        """

        bottom_limit = self.geo.frame_height - self.edge_margin

        if bbox[3] >= bottom_limit:
            return None, None

        ankles = [
            keypoints[i]
            for i in (LEFT_ANKLE, RIGHT_ANKLE)
            if confidences[i] >= self.ankle_min_confidence
        ]

        if any(a[1] >= bottom_limit for a in ankles):
            return None, None

        if ankles:
            return np.mean(ankles, axis=0), self.ankle_height

        return np.array([(bbox[0] + bbox[2]) / 2.0, bbox[3]]), 0.0

    def head_pixel_from_pose(self, keypoints, confidences, bbox, feet_visible):
        """
        Pixel standing for the head: the average of the confident face
        keypoints. If too few are confident, a point just below the top of the
        box (only when the feet are visible, so the box height is real).
        Returns None if neither works.
        """

        points = [
            keypoints[i]
            for i in FACE_KEYPOINTS
            if confidences[i] >= self.head_min_confidence
        ]

        if len(points) >= self.min_head_keypoints:
            return np.mean(points, axis=0)

        if feet_visible:
            height = bbox[3] - bbox[1]
            return np.array(
                [(bbox[0] + bbox[2]) / 2.0, bbox[1] + self.head_top_fraction * height]
            )

        return None

    # ------------------------------------------------------------------
    # Head position
    # ------------------------------------------------------------------

    def estimate_from_pose(self, keypoints, confidences, bbox):
        """Convenience: pose in, HeadPosition (or None) out."""

        feet_pixel, feet_height = self.feet_from_pose(keypoints, confidences, bbox)

        head_pixel = self.head_pixel_from_pose(
            keypoints, confidences, bbox, feet_pixel is not None
        )

        return self.estimate(head_pixel, feet_pixel, feet_height)

    def estimate(self, head_pixel, feet_pixel, feet_height):
        """
        head_pixel  : (px, py) or None
        feet_pixel  : (px, py) or None when the feet are not usable
        feet_height : height (m) of the plane the feet pixel lies on
        Returns a HeadPosition, or None if nothing can be located.
        """

        note = "feet_not_visible"
        feet_ground = None

        if feet_pixel is not None:
            feet_ground = self.geo.pixel_to_plane(
                float(feet_pixel[0]), float(feet_pixel[1]), feet_height
            )
            if feet_ground is None:
                note = "feet_above_horizon"

        if head_pixel is None:
            if feet_ground is None:
                return None
            return self._above_feet(feet_ground)

        head_pixel = (float(head_pixel[0]), float(head_pixel[1]))

        if feet_ground is not None:
            result, note = self._computed(head_pixel, feet_ground)
            if result is not None:
                return result

        result = self._from_average_height(head_pixel, note)
        if result is not None:
            return result

        if feet_ground is not None:
            fallback = self._above_feet(feet_ground)
            fallback.note = "head_above_horizon"
            return fallback

        return None

    # ------------------------------------------------------------------
    # The three ways of getting a head position
    # ------------------------------------------------------------------

    def _computed(self, head_pixel, feet_ground):
        """Method C. Returns (HeadPosition, "ok") or (None, reason)."""

        cam = self.geo.camera_position
        d = self.geo.pixel_to_world_ray(*head_pixel)

        horizontal = d[0] ** 2 + d[2] ** 2
        if horizontal < 1e-12:
            return None, "head_feet_inconsistent"

        t = ((feet_ground[0] - cam[0]) * d[0] + (feet_ground[1] - cam[2]) * d[2]) / horizontal
        if t <= 0:
            return None, "head_feet_inconsistent"

        point = cam + t * d

        offset = float(np.hypot(point[0] - feet_ground[0], point[2] - feet_ground[1]))
        if offset > self.max_offset:
            return None, "head_feet_offset"

        if not (self.height_range[0] <= point[1] <= self.height_range[1]):
            return None, "height_out_of_range"

        return (
            HeadPosition(
                position=point,
                ground=(float(point[0]), float(point[2])),
                source="computed",
                note="ok",
            ),
            "ok",
        )

    def _from_average_height(self, head_pixel, note):
        """Head's line of sight meets the plane at the average head height."""

        ground = self.geo.pixel_to_plane(*head_pixel, self.average_head_height)

        if ground is None:
            return None

        return HeadPosition(
            position=np.array([ground[0], self.average_head_height, ground[1]]),
            ground=ground,
            source="average_height",
            note=note,
        )

    def _above_feet(self, feet_ground):
        """No usable head pixel: head straight above the feet at the average height."""

        return HeadPosition(
            position=np.array([feet_ground[0], self.average_head_height, feet_ground[1]]),
            ground=feet_ground,
            source="feet_only",
            note="no_head_pixel",
        )
