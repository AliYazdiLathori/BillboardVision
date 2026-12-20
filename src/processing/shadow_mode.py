"""
Shadow mode: run every cheap gate on every person and write the results down,
without letting any gate change what the pipeline does.

The pipeline calls observe() once per processed sample with its tracked people.
For each person the observer works out:
  - where the head and the feet are in the image, and the head's position in
    the world (head_position.py, step 1)
  - what the shoulder gate says (shoulder_check.py, step 3)
and writes a row (shadow_logger.py). The walking-heading gate and the head-pose
model get their columns in the same row once they exist.

Two safety rules:
  - A person whose processing fails is logged with the error in the note column,
    and the run goes on. Shadow mode must never be able to stop a capture run.
  - The one exception is a frame size that differs from the one the camera
    geometry was built for. That would make every position silently wrong, so
    it stops with an error on the first sample.

Each tracked person is expected to have:
  track.track_id
  track.original_bbox   (x1, y1, x2, y2) in pixels of the original frame
  track.pose            {"keypoints": (n, 17, 2), "confidence": (n, 17)} in pixels of
                        the original frame, as returned by PoseEstimator (the first
                        person, index 0, is used) -- or None
"""

import numpy as np

from src.analysis.shoulder_check import ShoulderChecker
from src.config.attention_config import ATTENTION_CONFIG
from src.config.camera_billboard import BILLBOARD_CONFIG
from src.database.shadow_logger import ShadowLogger, ShadowRecord
from src.geometry.camera_geometry import CameraGeometry
from src.geometry.head_position import HeadPositionEstimator


class ShadowObserver:

    def __init__(
        self,
        root_dir,
        run_name,
        frame_size,
        fps=None,
        video_path=None,
        every_n_samples=None,
        billboard_config=None,
        attention_config=None,
    ):
        """
        root_dir   : the project root (the same Path given to CSVStorage)
        run_name   : name for this run, for example the video's file name
        frame_size : (width, height) of the ORIGINAL frames, not the resized
                     tracking frames
        fps        : frames per second of the video, or None for a live camera
        """
        attention = ATTENTION_CONFIG if attention_config is None else attention_config
        billboard = BILLBOARD_CONFIG if billboard_config is None else billboard_config

        width, height = int(frame_size[0]), int(frame_size[1])
        self.frame_size = (width, height)

        self.geometry = CameraGeometry(billboard, width, height)
        self.head_position = HeadPositionEstimator(self.geometry, attention)
        self.shoulders = ShoulderChecker(self.geometry, billboard, attention)

        self.every_n_samples = (
            attention["SHADOW_LOG_EVERY_N_SAMPLES"] if every_n_samples is None else every_n_samples
        )

        self.logger = ShadowLogger(
            root_dir,
            run_name,
            video_path=video_path,
            frame_size=self.frame_size,
            fps=fps,
            billboard_config=billboard,
            attention_config=attention,
        )

        self.samples_seen = 0
        self.samples_logged = 0
        self.errors = 0
        self._shape_checked = False

    def observe(self, frame_index, time_s, tracks, frame_shape):
        """
        frame_index : frame number in the video
        time_s      : seconds since the start (for a camera: since the start of the run)
        tracks      : the tracked people of this sample
        frame_shape : shape of the original frame, (height, width, ...)
        """
        self._check_frame_shape(frame_shape)

        due = self.samples_seen % self.every_n_samples == 0
        self.samples_seen += 1

        if not due:
            return

        self.samples_logged += 1

        for track in tracks:
            self.logger.log(self._record_for(frame_index, time_s, track))

    def close(self):
        if self.logger.closed:
            return

        self.logger.close(
            extra_meta={
                "samples_seen": self.samples_seen,
                "samples_logged": self.samples_logged,
                "errors": self.errors,
            }
        )

        print(
            f"Shadow log: {self.logger.rows_written} rows, {self.errors} errors -> "
            f"{self.logger.csv_path}"
        )

    # ------------------------------------------------------------------

    def _check_frame_shape(self, frame_shape):
        if self._shape_checked:
            return

        height, width = int(frame_shape[0]), int(frame_shape[1])

        if (width, height) != self.frame_size:
            raise ValueError(
                f"The shadow observer was built for {self.frame_size[0]}x{self.frame_size[1]} "
                f"frames but the pipeline delivers {width}x{height}. Every position would be "
                f"wrong. Pass the size of the original frames."
            )

        self._shape_checked = True

    def _record_for(self, frame_index, time_s, track):
        track_id = track.track_id
        bbox = getattr(track, "original_bbox", None)
        pose = getattr(track, "pose", None)

        try:
            if pose is None or len(pose["keypoints"]) == 0:
                return ShadowRecord.from_results(frame_index, time_s, track_id, bbox=bbox, note="no_pose")

            keypoints = np.asarray(pose["keypoints"][0], dtype=float)
            confidences = np.asarray(pose["confidence"][0], dtype=float)

            estimator = self.head_position

            feet_pixel, feet_height = estimator.feet_from_pose(keypoints, confidences, bbox)
            head_pixel = estimator.head_pixel_from_pose(
                keypoints, confidences, bbox, feet_pixel is not None
            )
            head = estimator.estimate(head_pixel, feet_pixel, feet_height)

            shoulder = self.shoulders.check(
                keypoints, confidences, None if head is None else head.position
            )

            return ShadowRecord.from_results(
                frame_index,
                time_s,
                track_id,
                bbox=bbox,
                head_position=head,
                shoulder=shoulder,
                keypoints=keypoints,
                confidences=confidences,
                head_pixel=head_pixel,
                feet_pixel=feet_pixel,
                feet_plane_height=feet_height,
            )

        except Exception as error:
            self.errors += 1
            message = " ".join(f"{type(error).__name__}: {error}".split())[:200]

            return ShadowRecord.from_results(
                frame_index, time_s, track_id, bbox=_safe_bbox(bbox), note=f"error: {message}"
            )


def _safe_bbox(bbox):
    """The box if it looks like four numbers, otherwise None."""
    try:
        return bbox if bbox is not None and len(bbox) == 4 else None
    except TypeError:
        return None
