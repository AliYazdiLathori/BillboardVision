import csv
import importlib.util
import sys
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

# Import OpenCV before any test patches sys.modules. Reloading its native
# extension after the patch is restored can leave cv2.dnn incomplete.
import cv2
import numpy as np

from src.database.csv_storage import CSVStorage
from src.tracking.deep_sort.nn_matching import NearestNeighborDistanceMetric
from src.tracking.deep_sort.tracker import Tracker


class VideoProcessTests(unittest.TestCase):
    """Exercise the video loop, real tracker and CSV writer without footage."""

    @classmethod
    def setUpClass(cls):
        settings = Mock(
            VIDEO_CONFIG={"IS_CAM": False},
            DATA_RECORD_RATE=5,
            DATA_RECORD=True,
            SHOW_PROCESSING_OUTPUT=False,
            SHOW_TRACKING_ID=False,
            SHOW_DETECT=False,
            MIN_CONF=0.2,
            NMS_THRESH=0.2,
        )
        spec = importlib.util.find_spec("src.processing.video_process")
        cls.video = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            "src.config.setting": settings,
            "tkinter": Mock(),
        }):
            spec.loader.exec_module(cls.video)

    def setUp(self):
        self.video.cv2 = Mock(spec=cv2)
        self.video.cv2.waitKey.return_value = -1
        self.video.progress = Mock()
        self.cap = Mock()
        # 10 FPS at 5 samples/s processes frames 2, 4, 6, ...
        self.cap.get.return_value = 10
        self.tracker = Tracker(
            NearestNeighborDistanceMetric("cosine", 0.7), max_age=1
        )

    def run_clip(self, frame_count):
        frame = np.zeros((120, 80, 3), dtype=np.uint8)
        frames = [(True, frame)] * frame_count
        self.cap.read.side_effect = frames + [(False, None)]
        detector = Mock()
        # Three observations confirm one person, then the scene is empty.
        person = ([[10, 20, 40, 80]], [0.9], [(30, 60)])
        empty = ([], [], [])
        detector.detect.side_effect = [person] * 3 + [empty] * frame_count
        pose = Mock()
        pose.estimate_batch.return_value = {}

        with TemporaryDirectory() as root:
            with CSVStorage(Path(root)) as storage:
                self.video.video_process(
                    self.cap, 80, Mock(return_value=[[1.0, 0.0]]),
                    self.tracker, storage, detector, pose, Mock(),
                )
            with storage.movement_file_path.open(
                newline="", encoding="utf-8"
            ) as file:
                return list(csv.DictReader(file))

    def test_video_end_after_miss_and_unsampled_frame(self):
        (row,) = self.run_clip(9)
        self.assertEqual(row["Entry time"], "2")
        self.assertEqual(row["Exit Time"], "9")
        self.assertEqual(row["Last observed time"], "6")
        self.assertEqual(row["Exit reason"], "video_end")

    def test_video_ends_while_person_is_visible(self):
        (row,) = self.run_clip(6)
        self.assertEqual(row["Last observed time"], "6")
        self.assertEqual(row["Exit Time"], "6")
        self.assertEqual(row["Exit reason"], "video_end")

    def test_user_stop_uses_current_frame_before_end_of_clip(self):
        self.video.cv2.waitKey.side_effect = [-1, -1, -1, ord("q")]
        (row,) = self.run_clip(12)
        self.assertEqual(row["Exit Time"], "8")
        self.assertEqual(row["Last observed time"], "6")
        self.assertEqual(row["Exit reason"], "user_stop")
        self.assertEqual(self.cap.read.call_count, 8)

    def test_expired_track_is_not_written_again_at_video_end(self):
        (row,) = self.run_clip(12)
        self.assertEqual(row["Last observed time"], "6")
        self.assertEqual(row["Exit Time"], "10")
        self.assertEqual(row["Exit reason"], "expired")

    def test_video_end_skips_unconfirmed_tracks(self):
        self.assertEqual(self.run_clip(4), [])

    def test_camera_stop_uses_datetimes_for_all_three_timestamps(self):
        clock = Mock()
        times = [datetime(2026, 12, 23, 12, 0, s) for s in (1, 2, 3, 4, 5)]
        clock.datetime.now.side_effect = times
        self.video.cv2.waitKey.side_effect = [-1, -1, -1, ord("q")]
        with (
            patch.object(self.video, "IS_CAM", True),
            patch.object(self.video, "datetime", clock),
        ):
            (row,) = self.run_clip(6)
        self.assertEqual(row["Entry time"], str(times[0]))
        self.assertEqual(row["Last observed time"], str(times[2]))
        self.assertEqual(row["Exit Time"], str(times[4]))
        self.assertEqual(row["Exit reason"], "user_stop")
