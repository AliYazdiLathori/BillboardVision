import csv
import importlib.util
import sys
import unittest
from datetime import datetime
from itertools import repeat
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
from src.utils.progress import format_processing_summary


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
        # 10 FPS at 5 samples/s selects zero-based indices 0, 2, 4, ...
        self.cap.get.return_value = 10
        self.tracker = Tracker(
            NearestNeighborDistanceMetric("cosine", 0.7),
            max_age_seconds=0.2, prediction_timeout_seconds=0.2,
        )

    def run_clip(
        self, frame_count, observer=None, pose_results=None, frame=None,
        *, samples=None, estimate_pose_on_predictions=True, orientation=None,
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
        self.pose = Mock()
        self.pose.estimate_batch.side_effect = lambda frame, tracks: {
            track.track_id: (pose_results or {}).get(track.track_id)
            for track in tracks
        }
        body = Mock()
        body.estimate.return_value = orientation

        with TemporaryDirectory() as root:
            with CSVStorage(Path(root)) as storage:
                self.stats = self.video.video_process(
                    self.cap, self.encoder, self.tracker, storage,
                    self.detector, self.pose, body,
                    shadow_observer=observer,
                    estimate_pose_on_predictions=estimate_pose_on_predictions,
                )

            def rows(path):
                with path.open(newline="", encoding="utf-8") as file:
                    return list(csv.DictReader(file))

            self.analysis = rows(storage.analysis_file_path)
            self.observations = rows(storage.observation_file_path)
            self.crowd = rows(storage.crowd_file_path)
            return rows(storage.movement_file_path)

    def test_single_frame_clip_starts_at_zero(self):
        self.run_clip(1)
        (row,) = self.observations
        self.assertEqual(row["frame_index"], "0")
        self.assertEqual(float(row["time_s"]), 0.0)
        self.assertEqual(self.crowd[0]["Time"], "1")

    def test_summary_counts_unsampled_tail_and_measures_elapsed_time(self):
        with patch.object(self.video.time, "perf_counter", side_effect=[10, 10.5]):
            self.run_clip(8)
        self.assertEqual(self.stats.decoded_frames, 8)
        self.assertEqual(self.stats.processed_frames, len(self.crowd))
        self.assertEqual(self.stats.skipped_frames, 4)
        self.assertEqual(self.stats.elapsed_seconds, 0.5)
        self.assertEqual(self.stats.video_seconds, 0.8)
        self.assertEqual(self.stats.source_throughput, 16)
        self.assertEqual(self.stats.processing_throughput, 8)
        self.assertEqual(self.stats.realtime_speed, 1.6)
        self.assertEqual(self.stats.exit_reason, "video_end")

    def test_empty_input_and_zero_elapsed_time_do_not_divide_by_zero(self):
        with patch.object(self.video.time, "perf_counter", return_value=10):
            self.run_clip(0)
        self.assertEqual(self.stats.decoded_frames, 0)
        self.assertEqual(self.stats.processed_frames, 0)
        self.assertEqual(self.stats.video_seconds, 0)
        self.assertIsNone(self.stats.source_throughput)
        self.assertIsNone(self.stats.processing_throughput)
        self.assertIsNone(self.stats.realtime_speed)
        summary = format_processing_summary(self.stats, 5)
        self.assertEqual(summary.count("N/A"), 3)

    def test_24_fps_uses_first_frame_at_or_after_each_deadline(self):
        self.cap.get.return_value = 24
        self.run_clip(240)
        # ceil(n * 24 / 5), computed independently using integer arithmetic.
        expected = [(n * 24 + 4) // 5 for n in range(50)]
        self.assertEqual([int(r["frame_index"]) for r in self.crowd], expected)
        self.assertEqual(self.detector.detect.call_count, 50)
        self.assertEqual(float(self.crowd[1]["time_s"]), 5 / 24)
        self.assertEqual(self.crowd[15]["frame_index"], "72")

    def test_fractional_fps_matches_afternoon_recording(self):
        fps = 29.994569427415378
        self.cap.get.return_value = fps
        self.run_clip(1819)
        self.assertEqual(len(self.crowd), 304)
        for n, row in enumerate(self.crowd):
            index = int(row["frame_index"])
            self.assertLess((index - 1) / fps, n / 5)
            self.assertGreaterEqual(index / fps, n / 5)
            self.assertEqual(float(row["time_s"]), index / fps)

    def test_slow_sources_process_each_frame_once(self):
        for fps in (2.5, 5):
            with self.subTest(fps=fps):
                self.cap.get.return_value = fps
                self.run_clip(8, samples=[([], [], [])] * 8)
                self.assertEqual(self.detector.detect.call_count, 8)
                self.assertEqual(
                    [int(r["frame_index"]) for r in self.crowd], list(range(8))
                )

    def test_source_timeline_survives_a_million_frames(self):
        # A high synthetic FPS keeps the test to two inference calls.
        self.cap.get.return_value = 1_000_000
        frames = repeat((True, np.zeros((2, 2, 3), dtype=np.uint8)), 1_000_001)
        self.cap.read = lambda: next(frames, (False, None))
        detector = Mock()
        detector.detect.return_value = ([], [], [])
        storage = Mock()
        with patch.object(self.video, "DATA_RECORD_RATE", 1):
            self.video.video_process(
                self.cap, Mock(), self.tracker, storage, detector, Mock(), Mock()
            )
        self.assertEqual(
            [call.kwargs["frame_index"] for call in storage.save_crowd.call_args_list],
            [0, 1_000_000],
        )

    def test_crowd_includes_empty_frames_and_skips_unsampled_frames(self):
        self.run_clip(6, samples=[([], [], [])] * 3)
        self.assertEqual(self.observations, [])
        self.assertEqual(self.crowd, [
            {
                "Time": str(index + 1), "Human Count": "0",
                "frame_index": str(index), "time_s": str(index / 10),
                "detection_count": "0", "tentative_count": "0",
                "confirmed_count": "0",
            }
            for index in (0, 2, 4)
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
            self.observations, [0, 2, 4], ["tentative", "tentative", "confirmed"],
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
            for row in self.observations if int(row["frame_index"]) >= 6
        ]
        self.assertCountEqual(measurements, [
            ("1", "6", 0.95, (12, 20, 32, 100)),
            ("2", "6", 0.72, (48, 20, 68, 100)),
            ("1", "8", 0.87, (14, 20, 34, 100)),
        ])

    def test_discarded_tentative_detection_remains_in_observations(self):
        person = ([[10, 20, 40, 80]], [0.6], [(30, 60)])
        self.assertEqual(self.run_clip(4, samples=[person, ([], [], [])]), [])
        self.assertEqual(self.tracker.tracks, [])
        (row,) = self.observations
        self.assertEqual(row["track_state"], "tentative")
        self.assertEqual(row["frame_index"], "0")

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
        self.assertEqual(samples, [(0, 0.0), (2, 0.2), (4, 0.4)])

    def test_camera_samples_use_elapsed_monotonic_time(self):
        observer = Mock()
        observer.observe.return_value = []
        clock = Mock()
        # Capture timestamps and elapsed processing time use separate clocks.
        clock.monotonic.side_effect = [20.0, 20.25, 21.0]
        clock.perf_counter.side_effect = [30.0, 32.0]
        with (
            patch.object(self.video, "IS_CAM", True),
            patch.object(self.video, "time", clock),
        ):
            self.run_clip(2, observer)
        samples = [call.args[:2] for call in observer.observe.call_args_list]
        self.assertEqual(samples, [(0, 0.25), (1, 1.0)])
        self.assertEqual(self.stats.processed_frames, 2)
        self.assertEqual(self.stats.skipped_frames, 0)
        self.assertEqual(self.stats.processing_throughput, 1.0)
        self.assertIsNone(self.stats.source_fps)
        self.assertIsNone(self.stats.video_seconds)
        self.assertIsNone(self.stats.realtime_speed)
        summary = format_processing_summary(self.stats, None)
        self.assertIn("every frame", summary)
        self.assertEqual(summary.count("N/A"), 3)
        self.assertEqual([
            (int(row["frame_index"]), float(row["time_s"]))
            for row in self.observations
        ], samples)
        self.assertEqual([
            (int(row["frame_index"]), float(row["time_s"]))
            for row in self.crowd
        ], samples)

    def test_irregular_camera_gaps_use_monotonic_time_and_keep_dates(self):
        self.tracker = Tracker(
            NearestNeighborDistanceMetric("cosine", 0.7),
            max_age_seconds=3, prediction_timeout_seconds=1,
        )
        person = ([[10, 20, 40, 80]], [0.9], [(30, 60)])
        empty = ([], [], [])
        # Confirm at 0.5 s, predict through 1.5 s, expire just after 3.5 s.
        elapsed = [0, 0.1, 0.5, 1.5, 1.51, 3.5, 3.51]
        dates = [datetime(2026, 12, 23, 12, 0, s) for s in range(8)]
        clock = Mock()
        clock.monotonic.side_effect = [100] + [100 + t for t in elapsed]
        clock.perf_counter.side_effect = [0, 4]
        with (
            patch.object(self.video, "IS_CAM", True),
            patch.object(self.video, "time", clock),
            patch.object(self.video, "datetime") as wall_clock,
        ):
            wall_clock.datetime.now.side_effect = dates
            (movement,) = self.run_clip(
                len(elapsed), samples=[person] * 3 + [empty] * 3 + [person]
            )
        self.assertEqual(
            [int(r["Human Count"]) for r in self.crowd], [0, 0, 1, 1, 0, 0, 0]
        )
        self.assertEqual(self.crowd[3]["detection_count"], "0")
        self.assertEqual(self.crowd[3]["confirmed_count"], "0")
        self.assertEqual(
            [r["track_id"] for r in self.observations], ["1", "1", "1", "2"]
        )
        self.assertEqual(movement["Last observed time"], str(dates[2]))
        self.assertEqual(movement["Exit Time"], str(dates[6]))
        self.assertEqual(movement["Exit reason"], "expired")

    def test_recording_uses_actual_time_at_fractional_fps(self):
        self.tracker = Tracker(
            NearestNeighborDistanceMetric("cosine", 0.7),
            max_age_seconds=3, prediction_timeout_seconds=1,
        )
        self.cap.get.return_value = 29.994569427415378
        (movement,) = self.run_clip(110)
        # 30 and 90 frames are slightly longer than 1 and 3 seconds.
        self.assertEqual(self.crowd[6]["Human Count"], "1")
        self.assertEqual(self.crowd[7]["Human Count"], "0")
        self.assertEqual(movement["Last observed time"], "13")
        self.assertEqual(movement["Exit Time"], "103")
        self.assertEqual(movement["Exit reason"], "expired")

    def test_sample_time_requires_a_clock_or_valid_frame_rate(self):
        for fps in (None, 0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                self.video.calculate_sample_time(5, fps, None)

    def test_bad_fps_is_rejected_before_sampling(self):
        for fps in (None, 0, -1, float("nan"), float("inf")):
            self.cap.get.return_value = fps
            with self.subTest(fps=fps), self.assertRaisesRegex(
                ValueError, "source FPS"
            ):
                self.run_clip(2)
            self.cap.read.assert_not_called()

    def test_invalid_target_rate_is_rejected_before_sampling(self):
        for rate in (None, 0, -1, float("nan"), float("inf")):
            with self.subTest(rate=rate), patch.object(
                self.video, "DATA_RECORD_RATE", rate
            ):
                with self.assertRaisesRegex(ValueError, "DATA_RECORD_RATE"):
                    self.run_clip(2)
                self.cap.read.assert_not_called()

    def test_real_observer_records_missing_pose_in_same_run(self):
        (movement,) = self.run_clip(8, ShadowObserver((80, 120)))
        row, prediction = self.analysis
        self.assertEqual(row["track_id"], movement["Track ID"])
        self.assertEqual(row["frame_index"], "4")
        self.assertEqual(row["time_s"], "0.4")
        self.assertEqual(row["bbox_source"], "matched")
        self.assertEqual(row["pose_status"], "no_pose")
        self.assertEqual(row["note"], "no_pose")
        self.assertEqual(prediction["bbox_source"], "predicted")
        self.assertEqual(prediction["pose_status"], "no_pose")

    def test_pose_modes_keep_tracking_and_clear_skipped_predictions(self):
        both = (
            [[10, 20, 20, 80], [50, 20, 20, 80]], [0.9, 0.8],
            [(20, 60), (60, 60)],
        )
        left = ([[10, 20, 20, 80]], [0.9], [(20, 60)])
        samples = [both] * 3 + [left, ([], [], [])]
        pose = {
            "keypoints": np.ones((1, 17, 2)),
            "confidence": np.zeros((1, 17)),
        }
        runs = {}
        for enabled in (True, False):
            self.tracker = Tracker(
                NearestNeighborDistanceMetric("cosine", 0.7),
                max_age_seconds=3, prediction_timeout_seconds=1,
            )
            with patch.object(self.video, "draw_pose_batch"):
                movements = self.run_clip(
                    10, ShadowObserver((80, 120)), {1: pose, 2: pose},
                    samples=samples, estimate_pose_on_predictions=enabled,
                    orientation={"pose_confidence": 0.9},
                )
            runs[enabled] = (movements, self.crowd, self.observations)
            batches = [
                [t.track_id for t in call.args[1]]
                for call in self.pose.estimate_batch.call_args_list
            ]
            expected = [[1, 2]] * 3 if enabled else [[1, 2], [1]]
            self.assertEqual(batches, expected)
            self.assertEqual(len(self.analysis), 6)
            self.assertEqual(self.crowd[-1]["Human Count"], "2")
            self.assertEqual(self.crowd[-1]["detection_count"], "0")
            for row in self.analysis:
                predicted = (row["frame_index"] == "8" or (
                    row["frame_index"] == "6" and row["track_id"] == "2"
                ))
                source = "predicted" if predicted else "matched"
                self.assertEqual(row["bbox_source"], source)
                skipped = predicted and not enabled
                status = "skipped" if skipped else "detected"
                self.assertEqual(row["pose_status"], status)
                self.assertEqual(bool(row["keypoints_json"]), not skipped)
                if skipped:
                    self.assertEqual(row["shoulder_state"], "unknown")
                    self.assertEqual(row["note"], "")
                    self.assertEqual(row["error"], "")
            if not enabled:
                for track in self.tracker.tracks:
                    self.assertIsNone(track.pose)
                    self.assertIsNone(track.body_orientation)
        self.assertEqual(runs[True], runs[False])

    def test_estimator_distinguishes_empty_result_from_invalid_crop(self):
        spec = importlib.util.find_spec("src.analysis.pose_estimate")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"ultralytics": Mock()}):
            spec.loader.exec_module(module)
        estimator = module.PoseEstimator("fake.pt", "cpu")
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        outside = Mock(track_id=1, original_bbox=[120, 0, 140, 50])
        inside = Mock(track_id=2, original_bbox=[10, 0, 30, 50])
        estimator.model.return_value = [Mock(keypoints=None)]
        results = estimator.estimate_batch(frame, [outside, inside])
        self.assertEqual(results, {2: None})
        self.assertEqual(len(estimator.model.call_args.args[0]), 1)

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
        (row,) = self.run_clip(8)
        self.assertEqual(row["Entry time"], "1")
        self.assertEqual(row["Exit Time"], "8")
        self.assertEqual(row["Last observed time"], "5")
        self.assertEqual(row["Exit reason"], "video_end")

    def test_video_ends_while_person_is_visible(self):
        (row,) = self.run_clip(5)
        self.assertEqual(row["Last observed time"], "5")
        self.assertEqual(row["Exit Time"], "5")
        self.assertEqual(row["Exit reason"], "video_end")

    def test_user_stop_uses_current_frame_before_end_of_clip(self):
        self.video.cv2.waitKey.side_effect = [-1, -1, -1, ord("q")]
        (row,) = self.run_clip(12)
        self.assertEqual(row["Exit Time"], "7")
        self.assertEqual(row["Last observed time"], "5")
        self.assertEqual(row["Exit reason"], "user_stop")
        self.assertEqual(self.cap.read.call_count, 7)
        self.assertEqual(self.stats.exit_reason, "user_stop")
        self.assertEqual(self.stats.decoded_frames, 7)
        self.assertEqual(self.stats.processed_frames, 4)
        self.assertEqual(self.stats.skipped_frames, 3)
        self.assertEqual(self.stats.video_seconds, 0.7)
        self.assertEqual(
            [r["frame_index"] for r in self.crowd], ["0", "2", "4", "6"]
        )

    def test_expired_track_is_not_written_again_at_video_end(self):
        (row,) = self.run_clip(12)
        self.assertEqual(row["Last observed time"], "5")
        self.assertEqual(row["Exit Time"], "9")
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
