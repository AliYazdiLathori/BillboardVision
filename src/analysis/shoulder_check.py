"""
Body check from the shoulders.

Question: is the torso turned roughly toward the billboard (or away from it),
or clearly side-on? This is a cheap gate in front of the expensive head-pose
model. It can reject people. It cannot confirm them, because a shoulder line
looks the same from the front and from the back.

How it works
------------
1. Each shoulder pixel gives a line of sight, a ray from the camera.
2. If the shoulders are level, both lie on one horizontal plane. Rescale each
   ray so that its vertical part is 1, and the difference of the two rays is
   the direction of the shoulder line on the ground:

       u = r_right / r_right.y  -  r_left / r_left.y

   The unknown shoulder height multiplies both rays by the same factor, so it
   cancels. No shoulder coordinates, no person height and no position are
   needed. Which shoulder is the left one does not matter either.
3. The torso faces perpendicular to the shoulder line: f = (u_z, 0, -u_x).
   Front and back are indistinguishable, so f and -f are both tried.
4. horizontal_angular_distance_to_billboard() gives the degrees between that
   direction and the billboard's nearest side edge, seen from the person
   (0 if it points between the edges). The smaller of the two results is
   kept: off_billboard.
5. off_billboard <= BODY_TOLERANCE_DEG means "consistent", otherwise
   "inconsistent".

Reliability
-----------
The four shoulder coordinates are moved by the expected keypoint noise in all
16 corner combinations. The reliability is the share of these measurements,
the original included, that give the same verdict. A clear case gives 1.0; a
person near the tolerance boundary, or far away where the shoulders are only
a few pixels wide, gives less.

Assumptions: shoulders level (sideways tilt is the main error source), flat
ground, and pixels in the same frame size as the CameraGeometry instance.
"""

from dataclasses import dataclass
from itertools import product
from typing import Optional

import numpy as np

from src.config.attention_config import ATTENTION_CONFIG
from src.config.camera_billboard import BILLBOARD_CONFIG
from src.geometry.billboard_geometry import horizontal_angular_distance_to_billboard


# COCO keypoint indices (YOLO pose)
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6


@dataclass
class ShoulderResult:
    """
    state          : "consistent", "inconsistent" or "unknown"
    off_billboard  : degrees beyond the billboard's nearest edge, front or
                     back, whichever is smaller; None if unknown
    reliability    : 0..1, share of noise-shifted measurements with the same
                     verdict; 0 if unknown
    separation_px  : distance between the two shoulder keypoints, in pixels
    note           : "ok", or why the state is unknown:
                     "no_position", "shoulder_keypoints_not_confident",
                     "shoulders_too_close", "shoulder_line_undefined"
    """

    state: str
    off_billboard: Optional[float]
    reliability: float
    separation_px: float
    note: str


class ShoulderChecker:

    def __init__(self, camera_geometry, billboard_config=None, config=None):

        cfg = ATTENTION_CONFIG if config is None else config

        self.geo = camera_geometry
        self.billboard = BILLBOARD_CONFIG if billboard_config is None else billboard_config

        self.tolerance = cfg["BODY_TOLERANCE_DEG"]
        self.min_confidence = cfg["SHOULDER_MIN_CONFIDENCE"]
        self.min_separation = cfg["SHOULDER_MIN_SEPARATION_PX"]
        self.pixel_noise = cfg["SHOULDER_PIXEL_NOISE_PX"]

    def check(self, keypoints, confidences, position):
        """
        keypoints  : (17, 2) pixel coordinates
        confidences: (17,)
        position   : (X, Y, Z) world position of the person, for example
                     HeadPosition.position from head_position.py. Only X and Z
                     are used.
        """

        if position is None or position[2] <= 0:
            return self._unknown("no_position")

        if (
            confidences[LEFT_SHOULDER] < self.min_confidence
            or confidences[RIGHT_SHOULDER] < self.min_confidence
        ):
            return self._unknown("shoulder_keypoints_not_confident")

        left = np.asarray(keypoints[LEFT_SHOULDER], dtype=float)
        right = np.asarray(keypoints[RIGHT_SHOULDER], dtype=float)

        separation = float(np.linalg.norm(right - left))

        if separation < self.min_separation:
            return self._unknown("shoulders_too_close", separation)

        off = self._off_billboard(left, right, position)

        if off is None:
            return self._unknown("shoulder_line_undefined", separation)

        consistent = off <= self.tolerance

        return ShoulderResult(
            state="consistent" if consistent else "inconsistent",
            off_billboard=off,
            reliability=self._reliability(left, right, position, consistent),
            separation_px=separation,
            note="ok",
        )

    # ------------------------------------------------------------------

    def _off_billboard(self, left, right, position):
        """Degrees beyond the billboard's nearest edge, or None if undefined."""

        r_left = self.geo.pixel_to_world_ray(*left)
        r_right = self.geo.pixel_to_world_ray(*right)

        # Both shoulders must be below the camera's horizon.
        if r_left[1] > -1e-9 or r_right[1] > -1e-9:
            return None

        u = r_right / r_right[1] - r_left / r_left[1]

        if np.hypot(u[0], u[2]) < 1e-12:
            return None

        facing = np.array([u[2], 0.0, -u[0]])

        front = horizontal_angular_distance_to_billboard(position, facing, self.billboard)
        back = horizontal_angular_distance_to_billboard(position, -facing, self.billboard)

        if front is None or back is None:
            return None

        return min(front, back)

    def _reliability(self, left, right, position, consistent):
        """Share of noise-shifted measurements that give the same verdict."""

        sigma = self.pixel_noise
        agree = 1
        total = 1

        for dx_l, dy_l, dx_r, dy_r in product((-sigma, sigma), repeat=4):
            off = self._off_billboard(
                left + np.array([dx_l, dy_l]), right + np.array([dx_r, dy_r]), position
            )

            total += 1

            if off is not None and (off <= self.tolerance) == consistent:
                agree += 1

        return agree / total

    @staticmethod
    def _unknown(note, separation=float("nan")):
        return ShoulderResult("unknown", None, 0.0, separation, note)
