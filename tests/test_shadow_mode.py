import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.database.csv_storage import CSVStorage
from src.processing.shadow_mode import ShadowObserver


FRAME_SIZE = (640, 480)
FRAME_SHAPE = (480, 640, 3)


def person(track_id=1):
    """Synthetic COCO pose in original-frame pixels."""
    points = np.zeros((1, 17, 2))
    points[0, :5] = [320, 250]
    points[0, 5:7] = [[295, 280], [345, 280]]
    points[0, 15:17] = [[310, 420], [330, 420]]
    return SimpleNamespace(
        track_id=track_id,
        original_bbox=[280, 240, 360, 430],
        pose={"keypoints": points, "confidence": np.ones((1, 17))},
    )


class ShadowModeTests(unittest.TestCase):
    def test_default_observer_writes_gate_results_and_keypoints(self):
        observer = ShadowObserver(FRAME_SIZE)
        track = person()
        with TemporaryDirectory() as root:
            with CSVStorage(Path(root)) as storage:
                for frame in (0, 1):
                    rows = observer.observe(
                        frame, frame / 10, [track], FRAME_SHAPE
                    )
                    storage.save_analysis(rows)
            with storage.analysis_file_path.open(
                newline="", encoding="utf-8"
            ) as file:
                first, second = csv.DictReader(file)
            self.assertNotIn("run_id", first)
            self.assertEqual(first["bbox_source"], "matched")
            self.assertEqual(first["pose_status"], "detected")
            self.assertEqual(first["frame_index"], "0")
            self.assertEqual(second["frame_index"], "1")
            self.assertEqual(first["shoulder_state"], "consistent")
            self.assertEqual(float(first["shoulder_separation_px"]), 50)
            self.assertTrue(first["head_source"])
            points = json.loads(first["keypoints_json"])
            self.assertEqual(len(points), 17)
            self.assertEqual(points[5], [295, 280, 1])
            metadata = json.loads(storage.metadata_path.read_text())
            self.assertEqual(metadata["analysis_rows"], 2)
            self.assertEqual(metadata["analysis_errors"], 0)

    def test_sampling_counts_processed_samples_including_empty_scenes(self):
        observer = ShadowObserver(
            FRAME_SIZE, every_n_samples=2, log_keypoints=False
        )
        self.assertEqual(observer.observe(5, 0.1, [], FRAME_SHAPE), [])
        self.assertFalse(observer.observe(11, 0.3, [person()], FRAME_SHAPE))
        (row,) = observer.observe(17, 0.5, [person()], FRAME_SHAPE)
        self.assertEqual(row["frame_index"], 17)
        self.assertNotIn("keypoints_json", row)
        self.assertEqual(row["shoulder_state"], "consistent")

    def test_invalid_pose_is_isolated_and_other_tracks_are_evaluated(self):
        observer = ShadowObserver(FRAME_SIZE)
        invalid = person()
        invalid.pose["keypoints"][0, 5, 0] = np.nan
        valid = person(2)
        bad, good = observer.observe(1, 0.1, [invalid, valid], FRAME_SHAPE)
        self.assertEqual(bad["shoulder_state"], "unknown")
        self.assertIn("Non-finite pose", bad["error"])
        self.assertEqual(good["track_id"], 2)
        self.assertEqual(good["shoulder_state"], "consistent")

    def test_low_confidence_does_not_invent_a_verdict(self):
        observer = ShadowObserver(FRAME_SIZE)
        track = person()
        track.pose["confidence"][0, 5] = 0.1
        (row,) = observer.observe(0, 0.0, [track], FRAME_SHAPE)
        self.assertEqual(row["shoulder_state"], "unknown")
        self.assertEqual(
            row["shoulder_note"], "shoulder_keypoints_not_confident"
        )
        self.assertNotIn("shoulder_separation_px", row)

    def test_frame_size_mismatch_is_rejected(self):
        observer = ShadowObserver(FRAME_SIZE)
        with self.assertRaisesRegex(ValueError, "original frame size"):
            observer.observe(1, 0.1, [], (240, 320, 3))

    def test_analysis_flushes_by_row_count_across_samples(self):
        observer = ShadowObserver(FRAME_SIZE)
        with TemporaryDirectory() as root:
            with CSVStorage(Path(root), analysis_flush_rows=2) as storage:
                file = storage.analysis_file
                with patch.object(file, "flush", wraps=file.flush) as flush:
                    storage.save_analysis(
                        observer.observe(1, 0.1, [person()], FRAME_SHAPE)
                    )
                    flush.assert_not_called()
                    tracks = [person(), person(2)]
                    storage.save_analysis(
                        observer.observe(2, 0.2, tracks, FRAME_SHAPE)
                    )
                    flush.assert_called_once()
            self.assertTrue(file.closed)

    def test_invalid_intervals_are_rejected(self):
        with self.assertRaises(ValueError):
            ShadowObserver(FRAME_SIZE, every_n_samples=0)
        with TemporaryDirectory() as root, self.assertRaises(ValueError):
            CSVStorage(Path(root), analysis_flush_rows=0)
