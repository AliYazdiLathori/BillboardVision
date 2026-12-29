"""Evaluate hypothetical billboard geometry without filtering pedestrians."""

import json
import math
from collections.abc import Set

import numpy as np

from src.analysis.shoulder_check import ShoulderChecker
from src.config.attention_config import ATTENTION_CONFIG
from src.config.camera_billboard import BILLBOARD_CONFIG
from src.geometry.camera_geometry import CameraGeometry
from src.geometry.head_position import HeadPositionEstimator


class ShadowObserver:
    """Return one diagnostic row per track on selected processed samples."""

    def __init__(
        self,
        frame_size: tuple[int, int],
        *,
        every_n_samples: int = 1,
        log_keypoints: bool = True,
        billboard_config=None,
        attention_config=None,
    ):
        if every_n_samples < 1:
            raise ValueError("every_n_samples must be positive")
        self.frame_size = frame_size
        self.every_n_samples = every_n_samples
        self.log_keypoints = log_keypoints
        self.samples_seen = 0

        billboard = (
            BILLBOARD_CONFIG if billboard_config is None else billboard_config
        )
        attention = (
            ATTENTION_CONFIG if attention_config is None else attention_config
        )
        geometry = CameraGeometry(billboard, *frame_size)
        self.head_position = HeadPositionEstimator(geometry, attention)
        self.shoulders = ShoulderChecker(geometry, billboard, attention)
        self.metadata = {
            "frame_size": frame_size,
            "billboard_config": dict(billboard),
            "attention_config": dict(attention),
            "every_n_samples": every_n_samples,
            "log_keypoints": log_keypoints,
        }

    def observe(
        self, frame_index: int, time_s: float, tracks, frame_shape, *,
        predicted_ids: Set[int] = frozenset(),
        skipped_pose_ids: Set[int] = frozenset(),
    ) -> list[dict]:
        """Use zero-based source frames and original-resolution pixels."""
        height, width = frame_shape[:2]
        if (width, height) != self.frame_size:
            raise ValueError(
                f"Expected original frame size {self.frame_size}, "
                f"got {(width, height)}"
            )

        due = self.samples_seen % self.every_n_samples == 0
        self.samples_seen += 1
        if not due:
            return []

        rows = []
        for track in tracks:
            predicted = track.track_id in predicted_ids
            skipped = track.track_id in skipped_pose_ids
            row: dict = {
                "frame_index": frame_index,
                "time_s": time_s,
                "track_id": track.track_id,
                "bbox_source": "predicted" if predicted else "matched",
                "pose_status": "skipped" if skipped else "no_pose",
                "shoulder_state": "unknown",
            }
            try:
                self._evaluate(track, row)
            except Exception as error:
                # A bad pose must not prevent analysis of the remaining tracks.
                row["error"] = f"{type(error).__name__}: {error}"[:200]
            rows.append(row)
        return rows

    def _evaluate(self, track, row: dict) -> None:
        bbox = track.original_bbox
        row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"] = bbox
        if row["pose_status"] == "skipped":
            return
        pose = track.pose
        if pose is None or len(pose["keypoints"]) == 0:
            row["note"] = "no_pose"
            return

        row["pose_status"] = "detected"
        points = np.asarray(pose["keypoints"][0], dtype=float)
        confidence = np.asarray(pose["confidence"][0], dtype=float)
        if points.shape != (17, 2) or confidence.shape != (17,):
            raise ValueError("Expected 17 COCO keypoints with confidence")
        if not np.isfinite(points).all() or not np.isfinite(confidence).all():
            raise ValueError("Non-finite pose values")
        if self.log_keypoints:
            row["keypoints_json"] = json.dumps([
                [x, y, score] for (x, y), score in zip(points, confidence)
            ])

        head = self.head_position.estimate_from_pose(points, confidence, bbox)
        if head is not None:
            row["head_x_m"], row["head_y_m"], row["head_z_m"] = head.position
            row["head_source"] = head.source
            row["head_note"] = head.note

        shoulder = self.shoulders.check(
            points, confidence, None if head is None else head.position
        )
        row["shoulder_state"] = shoulder.state
        row["shoulder_off_billboard_deg"] = shoulder.off_billboard
        row["shoulder_reliability"] = shoulder.reliability
        if math.isfinite(shoulder.separation_px):
            row["shoulder_separation_px"] = shoulder.separation_px
        row["shoulder_note"] = shoulder.note
