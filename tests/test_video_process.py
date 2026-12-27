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
from src.processing.shadow_mode import ShadowObserver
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

    def run_clip(
        self, frame_count, observer=None, pose_results=None, frame=None,
        *, samples=None,
    ):
        if frame is None:
            frame = np.zeros((120, 80, 3), dtype=np.uint8)
        frames = [(True, frame)] * frame_count
        self.cap.read.side_effect = frames + [(False, None)]
        self.detector = Mock()
        self.encoder = Mock(side_effect=lambda frame, boxes: [[1.0, 0.0]] * len(boxes))
        if samples is None:
            # Three observations confirm one person, then the scene is empty.
            person = ([[10, 20, 40, 80]], [0.9], [(30, 60)])
            empty = ([], [], [])
            samples = [person] * 3 + [empty] * frame_count
        self.detector.detect.side_effect = samples
        pose = Mock()
        pose.estimate_batch.return_value = pose_results or {}
        body = Mock()
        body.estimate.return_value = None

        with TemporaryDirectory() as root:
            with CSVStorage(Path(root)) as storage:
                self.video.video_process(
                    self.cap, self.encoder, self.tracker, storage,
                    self.detector, pose, body,
                    shadow_observer=observer,
                )

            def rows(path):
                with path.open(newline="", encoding="utf-8") as file:
                    return list(csv.DictReader(file))

            self.analysis = rows(storage.analysis_file_path)
            self.observations = rows(storage.observation_file_path)
            self.crowd = rows(storage.crowd_file_path)
            return rows(storage.movement_file_path)

    def test_crowd_includes_empty_frames_and_skips_unsampled_frames(self):
        self.run_clip(7, samples=[([], [], [])] * 3)
        self.assertEqual(self.observations, [])
        self.assertEqual(self.crowd, [
            {
                "Time": str(index + 1), "Human Count": "0",
                "frame_index": str(index), "time_s": str(index / 10),
                "detection_count": "0", "tentative_count": "0",
                "confirmed_count": "0",
            }
            for index in (1, 3, 5)
        ])

    def test_crowd_counts_match_observations_for_each_frame(self):
        one = ([[10, 20, 20, 80]], [0.9], [(20, 60)])
        both = (
            [[10, 20, 20, 80], [50, 20, 20, 80]], [0.9, 0.8],
            [(20, 60), (60, 60)],
        )
        self.run_clip(10, samples=[one, one, both, one, ([], [], [])])
        self.assertEqual(len(self.crowd), 5)
        self.assertEqual(self.crowd[2]["tentative_count"], "1")
        self.assertEqual(self.crowd[2]["confirmed_count"], "1")
        self.assertEqual(self.crowd[2]["Human Count"], "1")
        self.assertEqual(self.crowd[2]["detection_count"], "2")
        for frame in self.crowd:
            states = [
                row["track_state"] for row in self.observations
                if row["frame_index"] == frame["frame_index"]
                and row["time_s"] == frame["time_s"]
            ]
            self.assertEqual(int(frame["detection_count"]), len(states))
            for state in ("tentative", "confirmed"):
                self.assertEqual(
                    int(frame[f"{state}_count"]), states.count(state)
                )

    def test_observations_capture_state_before_later_updates_and_expiry(self):
        (movement,) = self.run_clip(10)
        self.assertEqual(len(self.observations), 3)
        for row, index, state in zip(
            self.observations, [1, 3, 5], ["tentative", "tentative", "confirmed"],
            strict=True,
        ):
            self.assertEqual(row["track_id"], movement["Track ID"])
            self.assertEqual(int(row["frame_index"]), index)
            self.assertEqual(float(row["time_s"]), index / 10)
            self.assertEqual(row["track_state"], state)

    def test_observations_keep_reordered_boxes_and_skip_predicted_track(self):
        both = (
            [[10, 20, 20, 80], [50, 20, 20, 80]], [0.9, 0.8],
            [(20, 60), (60, 60)],
        )
        reversed_order = (
            [[48, 20, 20, 80], [12, 20, 20, 80]], [0.72, 0.95],
            [(58, 60), (22, 60)],
        )
        left_only = ([[14, 20, 20, 80]], [0.87], [(24, 60)])
        self.run_clip(10, samples=[both] * 3 + [reversed_order, left_only])
        self.assertEqual(len(self.observations), 9)
        # Both confirmed tracks remain visible, but only one has a measurement.
        self.assertEqual(self.crowd[-1]["Human Count"], "2")
        self.assertEqual(self.crowd[-1]["detection_count"], "1")
        self.assertEqual(self.crowd[-1]["confirmed_count"], "1")
        self.assertEqual(self.crowd[-1]["tentative_count"], "0")
        measurements = [
            (row["track_id"], row["frame_index"], float(row["detection_confidence"]),
             tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2")))
            for row in self.observations if int(row["frame_index"]) >= 7
        ]
        self.assertCountEqual(measurements, [
            ("1", "7", 0.95, (12, 20, 32, 100)),
            ("2", "7", 0.72, (48, 20, 68, 100)),
            ("1", "9", 0.87, (14, 20, 34, 100)),
        ])

    def test_discarded_tentative_detection_remains_in_observations(self):
        person = ([[10, 20, 40, 80]], [0.6], [(30, 60)])
        self.assertEqual(self.run_clip(4, samples=[person, ([], [], [])]), [])
        self.assertEqual(self.tracker.tracks, [])
        (row,) = self.observations
        self.assertEqual(row["track_state"], "tentative")
        self.assertEqual(row["frame_index"], "1")

    def test_disabled_recording_skips_crowd_and_observation_rows(self):
        with patch.object(self.video, "DATA_RECORD", False):
            self.run_clip(6)
        self.assertEqual(self.observations, [])
        self.assertEqual(self.crowd, [])

    def test_only_preview_is_resized_and_screen_is_checked_once(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        screen = Mock()
        screen.winfo_screenwidth.return_value = 1280
        screen.winfo_screenheight.return_value = 800
        self.video.cv2.resize.side_effect = cv2.resize
        self.video.cv2.INTER_AREA = cv2.INTER_AREA
        with (
            patch.object(self.video, "SHOW_PROCESSING_OUTPUT", True),
            patch.object(self.video.tk, "Tk", return_value=screen) as tk,
        ):
            self.run_clip(6, ShadowObserver((1920, 1080)), frame=frame)
        tk.assert_called_once()
        screen.destroy.assert_called_once()
        self.assertIs(self.detector.detect.call_args.args[0], frame)
        self.assertIs(self.encoder.call_args.args[0], frame)
        (row,) = self.analysis
        self.assertEqual([row[key] for key in (
            "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"
        )], ["10", "20", "50", "100"])
        self.assertEqual(self.video.cv2.imshow.call_count, 3)
        preview = self.video.cv2.imshow.call_args.args[1]
        self.assertEqual(preview.shape[:2], (648, 1152))

    def test_portrait_preview_fits_height_and_small_frames_are_unchanged(self):
        self.video.cv2.resize.side_effect = cv2.resize
        self.video.cv2.INTER_AREA = cv2.INTER_AREA
        portrait = np.zeros((1600, 900, 3), dtype=np.uint8)
        small = self.video.resize_for_display(portrait, 1200, 800)
        self.assertEqual(small.shape[:2], (800, 450))
        self.assertIs(self.video.resize_for_display(small, 1200, 900), small)

    def test_disabled_preview_skips_screen_lookup(self):
        with patch.object(self.video, "_preview_bounds") as bounds:
            self.run_clip(2)
        bounds.assert_not_called()
        self.video.cv2.imshow.assert_not_called()

    def test_video_samples_use_source_frame_index_and_fps(self):
        observer = Mock()
        observer.observe.return_value = []
        self.run_clip(6, observer)
        samples = [call.args[:2] for call in observer.observe.call_args_list]
        self.assertEqual(samples, [(1, 0.1), (3, 0.3), (5, 0.5)])

    def test_camera_samples_use_elapsed_monotonic_time(self):
        observer = Mock()
        observer.observe.return_value = []
        clock = Mock()
        # Camera start, two samples, then the end of processing.
        clock.monotonic.side_effect = [20.0, 20.25, 21.0, 22.0]
        with (
            patch.object(self.video, "IS_CAM", True),
            patch.object(self.video, "time", clock),
        ):
            self.run_clip(2, observer)
        samples = [call.args[:2] for call in observer.observe.call_args_list]
        self.assertEqual(samples, [(0, 0.25), (1, 1.0)])
        self.assertEqual([
            (int(row["frame_index"]), float(row["time_s"]))
            for row in self.observations
        ], samples)
        self.assertEqual([
            (int(row["frame_index"]), float(row["time_s"]))
            for row in self.crowd
        ], samples)

    def test_sample_time_requires_a_clock_or_valid_frame_rate(self):
        for fps in (None, 0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                self.video.calculate_sample_time(5, fps, None)

    def test_bad_fps_is_rejected_before_sampling(self):
        for fps in (None, float("nan"), float("inf")):
            self.cap.get.return_value = fps
            with self.subTest(fps=fps), self.assertRaisesRegex(
                ValueError, "source FPS"
            ):
                self.run_clip(2)
            self.cap.read.assert_not_called()

    def test_real_observer_records_missing_pose_in_same_run(self):
        (movement,) = self.run_clip(6, ShadowObserver((80, 120)))
        (row,) = self.analysis
        self.assertEqual(row["track_id"], movement["Track ID"])
        self.assertEqual(row["frame_index"], "5")
        self.assertEqual(row["time_s"], "0.5")
        self.assertEqual(row["note"], "no_pose")

    def test_negative_gate_does_not_remove_a_person(self):
        observer = ShadowObserver((80, 120))
        # A shoulder line running into depth makes the torso face sideways.
        points = np.zeros((1, 17, 2))
        points[0, :5] = [40, 56]
        points[0, 5:7] = [[40, 58], [40, 70]]
        points[0, 15:17] = [[35, 75], [45, 75]]
        pose = {"keypoints": points, "confidence": np.ones((1, 17))}
        (movement,) = self.run_clip(6, observer, {1: pose})
        self.assertEqual(movement["Track ID"], "1")
        self.assertEqual(self.crowd[-1]["Human Count"], "1")
        self.assertEqual(self.analysis[0]["shoulder_state"], "inconsistent")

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
        self.assertEqual(
            [r["frame_index"] for r in self.crowd], ["1", "3", "5", "7"]
        )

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
        self.assertEqual(
            [r["Time"] for r in self.crowd], [str(t) for t in times[:4]]
        )
        self.assertEqual(row["Last observed time"], str(times[2]))
        self.assertEqual(row["Exit Time"], str(times[4]))
        self.assertEqual(row["Exit reason"], "user_stop")
