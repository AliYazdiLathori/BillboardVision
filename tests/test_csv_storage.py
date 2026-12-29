import csv
import importlib.util
import json
import sys
import unittest
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.database.csv_storage import CSVStorage
from src.utils.progress import ProcessingStats


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


class CSVStorageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_observation_file_has_header_even_without_detections(self):
        with CSVStorage(self.root) as storage:
            storage.save_observations([])
        path = storage.result_directory / "observation.csv"
        self.assertEqual(read_csv(path), [[
            "track_id", "frame_index", "time_s", "x1", "y1", "x2", "y2",
            "detection_confidence", "track_state",
        ]])
        meta = json.loads(storage.metadata_path.read_text())
        self.assertEqual(meta["observation_rows"], 0)

    def test_observation_flush_and_close_preserve_measurements(self):
        row = {
            "track_id": 7, "frame_index": 5, "time_s": 0.25,
            "x1": 10.5, "y1": 15, "x2": 30.75, "y2": 80,
            "detection_confidence": 0.89, "track_state": "tentative",
        }
        with CSVStorage(self.root, observation_flush_rows=2) as storage:
            path = storage.observation_file_path
            storage.save_observations([row])
            storage.save_observations([
                {**row, "frame_index": 9, "time_s": 0.45},
                {**row, "track_id": 8, "frame_index": 9, "time_s": 0.45},
            ])
            self.assertEqual(read_csv(path)[1], [
                "7", "5", "0.25", "10.5", "15", "30.75", "80",
                "0.89", "tentative",
            ])
        self.assertTrue(storage.observation_file.closed)
        self.assertEqual(len(read_csv(path)), 4)
        meta = json.loads(storage.metadata_path.read_text())
        self.assertEqual(meta["observation_rows"], 3)

    def test_invalid_observation_flush_interval_creates_no_files(self):
        with self.assertRaisesRegex(ValueError, "observation_flush_rows"):
            CSVStorage(self.root, observation_flush_rows=0)
        self.assertFalse((self.root / "results").exists())

    def test_same_second_runs_preserve_previous_and_legacy_results(self):
        parent = self.root / "results" / "csv"
        parent.mkdir(parents=True)
        legacy = ["movement_data.csv", "crowd_data.csv", "video_info.csv"]
        for name in legacy:
            (parent / name).write_bytes(b"previous results")

        with patch("src.database.csv_storage.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 23, 14, 30, 15)
            with CSVStorage(self.root, "Afternoon1") as first:
                first.save_crowd(
                    1, 2, frame_index=0, time_s=0,
                    tentative_count=0, confirmed_count=2,
                )
            original = {
                path: path.read_bytes()
                for path in first.result_directory.iterdir()
            }
            with CSVStorage(self.root, "Afternoon1") as second:
                second.save_crowd(
                    1, 9, frame_index=0, time_s=0,
                    tentative_count=0, confirmed_count=9,
                )

        base = "2026-12-23_14-30-15_Afternoon1"
        self.assertEqual(first.result_directory.name, base)
        self.assertEqual(second.result_directory.name, base + "_2")
        self.assertEqual(read_csv(second.crowd_file_path)[1][:2], ["1", "9"])
        for path, contents in original.items():
            self.assertEqual(path.read_bytes(), contents)
        for name in legacy:
            self.assertEqual((parent / name).read_bytes(), b"previous results")

    def test_csv_compatibility_and_metadata(self):
        config = {"detection": {"min_confidence": 0.2}}
        with CSVStorage(self.root, metadata=config) as storage:
            running = json.loads(storage.metadata_path.read_text())
            self.assertEqual(running["status"], "running")
            storage.save_movement(
                7, 10, 15, [(2, 3), (4, 5)],
                last_observed_time=12, exit_reason="expired",
            )
            storage.save_crowd(
                10, 1, frame_index=9, time_s=0.3,
                tentative_count=2, confirmed_count=1,
            )
            storage.save_video_info(False, 6, 30, 1080, 3, "start", "end")
        storage.close()

        self.assertEqual(read_csv(storage.movement_file_path), [
            ["Track ID", "Entry time", "Exit Time", "Movement Tracks",
             "Last observed time", "Exit reason"],
            ["7", "10", "15", "[(2, 3), (4, 5)]", "12", "expired"],
        ])
        self.assertEqual(read_csv(storage.crowd_file_path), [
            ["Time", "Human Count", "frame_index", "time_s",
             "detection_count", "tentative_count", "confirmed_count"],
            ["10", "1", "9", "0.3", "3", "2", "1"],
        ])
        self.assertEqual(read_csv(storage.video_info_file_path), [
            ["Is Camera", "Data Record Frame", "Video FPS", "Frame Size",
             "Track Max Age", "Start Time", "End Time"],
            ["False", "6", "30", "1080", "3", "start", "end"],
        ])
        meta = json.loads(storage.metadata_path.read_text())
        self.assertEqual(meta["run_id"], storage.result_directory.name)
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["detection"], config["detection"])

    def test_exclusive_open_and_cleanup_on_partial_initialization(self):
        # Simulate another writer placing a file after directory reservation.
        existing = self.root / "crowd_data.csv"
        existing.write_bytes(b"keep")
        opened = []
        original_open = Path.open

        def capture_open(path, *args, **kwargs):
            file = original_open(path, *args, **kwargs)
            opened.append(file)
            return file

        with (
            patch("src.database.csv_storage._create_run_directory",
                  return_value=self.root),
            patch.object(Path, "open", capture_open),
        ):
            with self.assertRaises(FileExistsError):
                CSVStorage(self.root)
        self.assertEqual(existing.read_bytes(), b"keep")
        self.assertTrue(opened[0].closed)

    def test_abnormal_exit_closes_files_and_preserves_partial_rows(self):
        cases = [(KeyboardInterrupt, "interrupted"), (ValueError, "failed")]
        for error, status in cases:
            with self.subTest(status=status):
                with self.assertRaises(error):
                    with CSVStorage(self.root) as storage:
                        storage.save_crowd(
                            1, 0, frame_index=0, time_s=0,
                            tentative_count=1, confirmed_count=0,
                        )
                        storage.save_observations([{
                            "track_id": 1, "frame_index": 0, "time_s": 0,
                            "x1": 1, "y1": 2, "x2": 3, "y2": 4,
                            "detection_confidence": 0.8, "track_state": "tentative",
                        }])
                        raise error()
                self.assertTrue(storage.crowd_file.closed)
                self.assertTrue(storage.movement_file.closed)
                self.assertTrue(storage.video_info_file.closed)
                self.assertTrue(storage.analysis_file.closed)
                self.assertTrue(storage.observation_file.closed)
                self.assertEqual(len(read_csv(storage.observation_file_path)), 2)
                rows = read_csv(storage.crowd_file_path)
                self.assertEqual(rows[1], ["1", "0", "0", "0", "1", "1", "0"])
                meta = json.loads(storage.metadata_path.read_text())
                self.assertEqual(meta["status"], status)
                self.assertEqual(meta["observation_rows"], 1)


class PipelineStorageTests(unittest.TestCase):
    """Run the real entry point against temporary paths and fake ML modules."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        models = self.root / "models" / "pretrained"
        models.mkdir(parents=True)
        for name in ("det.pt", "pose.pt", "mars-small128.pb"):
            (models / name).touch()

        modules = {name: Mock() for name in (
            "cv2", "torch", "torchvision", "src.analysis.body_orientation",
            "src.analysis.pose_estimate", "src.detection.yolo_detector",
            "src.processing.video_process",
            "src.tracking.deep_sort", "src.tracking.deep_sort.tracker",
        )}
        modules["src.config.setting"] = Mock(
            DATA_RECORD_RATE=5, MIN_CONF=0.25,
            ESTIMATE_POSE_ON_PREDICTIONS=True,
            POSE_CONFIG={"MODEL_VERSION": "pose.pt"},
            YOLO_CONFIG={"MODEL_VERSION": "det.pt"},
            VIDEO_CONFIG={"VIDEO_CAP": "clip.mp4", "IS_CAM": False,
                          "START_TIME": datetime(2026, 12, 23)},
            TRACK_MAX_AGE=3,
            TRACK_PREDICTION_TIMEOUT=1,
        )
        project = Path(__file__).resolve().parents[1]
        script = project / "scripts" / "run_pipeline.py"
        spec = importlib.util.spec_from_file_location("test_pipeline", script)
        self.pipeline = importlib.util.module_from_spec(spec)
        with (
            patch.dict(sys.modules, modules),
            patch("builtins.__import__", wraps=__import__) as imports,
        ):
            spec.loader.exec_module(self.pipeline)
        self.pipeline_imports = [call.args[0] for call in imports.call_args_list]
        self.pipeline.ROOT_DIR = self.root
        self.pipeline.video_process.return_value = ProcessingStats(
            decoded_frames=30, processed_frames=5, elapsed_seconds=0.5,
            source_fps=30, exit_reason="video_end",
        )
        self.cap = self.pipeline.cv2.VideoCapture.return_value
        self.cap.get.return_value = 30
        self.csv_dir = self.root / "results" / "csv"

    def test_torchvision_loads_before_tensorflow_encoder(self):
        # A reversed import order can abort the entire Python process.
        self.assertLess(
            self.pipeline_imports.index("torchvision"),
            self.pipeline_imports.index("src.tracking.deep_sort"),
        )

    def test_terminal_summary_uses_actual_counts_on_user_stop(self):
        # The file advertises 30 frames, but only 13 were decoded before q.
        self.pipeline.video_process.return_value = ProcessingStats(
            decoded_frames=13, processed_frames=3, elapsed_seconds=0.5,
            source_fps=30, exit_reason="user_stop",
        )
        with patch("sys.stdout", new_callable=StringIO) as output:
            self.pipeline.main()
        text = output.getvalue()
        self.assertEqual(text.count("Processing Summary"), 1)
        self.assertNotIn("Processed FPS:", text)
        lines = [" ".join(line.split()) for line in text.splitlines()]
        for expected in (
            "Source FPS 30.000", "Target sampling rate 5.00 FPS",
            "Decoded frames 13", "Processed frames 3", "Skipped frames 10",
            "Video covered 0.43 s", "Execution time 0.50 s",
            "Source throughput 26.00 FPS", "Processing throughput 6.00 FPS",
            "Real-time speed 0.87x", "Exit reason user_stop",
        ):
            self.assertIn(expected, lines)

    def test_auto_device_selection(self):
        cuda = self.pipeline.torch.cuda
        for cuda_available, expected in ((True, 0), (False, "cpu")):
            with self.subTest(cuda_available=cuda_available):
                cuda.is_available.return_value = cuda_available
                self.assertEqual(self.pipeline.resolve_device("auto"), expected)

    def test_explicit_device_selection(self):
        for device in ("cpu", 0, 1, "cuda:0"):
            self.assertEqual(self.pipeline.resolve_device(device), device)
        self.pipeline.torch.cuda.is_available.assert_not_called()

    def load_detector_module(self):
        spec = importlib.util.find_spec("src.detection.yolo_detector")
        detector_module = importlib.util.module_from_spec(spec)
        ultralytics = Mock()
        with patch.dict(sys.modules, {
            "ultralytics": ultralytics,
            "src.config.setting": Mock(MIN_CONF=0.25),
        }):
            spec.loader.exec_module(detector_module)
        return detector_module, ultralytics.YOLO.return_value

    def test_detector_passes_cpu_and_gpu_to_model(self):
        detector_module, model = self.load_detector_module()
        model_path = self.root / "models" / "pretrained" / "det.pt"
        for device in ("cpu", 0):
            with self.subTest(device=device):
                detector_module.create_yolo_detector(str(model_path), device)
                model.to.assert_called_with(device)

    def test_detector_filters_low_confidence_and_non_person_boxes(self):
        detector_module, model = self.load_detector_module()
        detector = detector_module.create_yolo_detector(device="cpu")
        model.return_value = [Mock(boxes=[
            Mock(cls=[0], conf=[0.1]),
            Mock(cls=[1], conf=[0.95]),
            Mock(cls=[0], conf=[0.8], xyxy=[[10, 20, 50, 100]]),
        ])]
        frame = object()
        self.assertEqual(detector.detect(frame), (
            [[10, 20, 40, 80]], [0.8], [(30, 60)]
        ))
        model.assert_called_once_with(frame, conf=0.25, verbose=False)

    def test_unopened_video_does_not_create_storage(self):
        self.cap.isOpened.return_value = False
        with self.assertRaises(ValueError):
            self.pipeline.main()
        self.cap.release.assert_called_once()
        self.assertFalse(self.csv_dir.exists())

    def test_invalid_fps_stops_before_loading_models_or_creating_files(self):
        self.cap.get.return_value = 0
        with self.assertRaisesRegex(ValueError, "source FPS"):
            self.pipeline.main()
        self.pipeline.create_yolo_detector.assert_not_called()
        self.cap.release.assert_called_once()
        self.assertFalse(self.csv_dir.exists())

    def test_variable_intervals_do_not_claim_a_fixed_csv_stride(self):
        self.cap.get.return_value = 24
        self.pipeline.main()
        storage = self.pipeline.video_process.call_args.args[3]
        sampler = self.pipeline.video_process.call_args.kwargs["sampler"]
        self.assertEqual(sampler.source_fps, 24)
        self.assertEqual(sampler.sample_rate, 5)
        header, info = read_csv(storage.video_info_file_path)
        self.assertEqual(info[header.index("Data Record Frame")], "")
        self.assertEqual(float(info[header.index("Video FPS")]), 24)
        self.assertEqual(self.pipeline.Tracker.call_args.kwargs, {
            "max_age_seconds": 3, "prediction_timeout_seconds": 1,
        })

    def test_slow_video_caps_sampling_without_changing_track_timeouts(self):
        self.cap.get.return_value = 2.5
        self.pipeline.main()
        storage = self.pipeline.video_process.call_args.args[3]
        processing = json.loads(storage.metadata_path.read_text())["processing"]
        self.assertEqual(processing["target_sampling_rate"], 5)
        self.assertEqual(processing["sampling_rate"], 2.5)
        kwargs = self.pipeline.Tracker.call_args.kwargs
        self.assertEqual(kwargs["max_age_seconds"], 3)
        header, info = read_csv(storage.video_info_file_path)
        self.assertEqual(info[header.index("Data Record Frame")], "1")

    def test_camera_does_not_require_a_frame_rate_for_tracking(self):
        self.pipeline.VIDEO_CONFIG.update(IS_CAM=True, VIDEO_CAP=0)
        self.pipeline.main()
        kwargs = self.pipeline.video_process.call_args.kwargs
        self.assertIsNone(kwargs["sampler"])
        self.assertEqual(self.pipeline.Tracker.call_args.kwargs, {
            "max_age_seconds": 3, "prediction_timeout_seconds": 1,
        })

    def test_encoder_failure_preserves_existing_run(self):
        with CSVStorage(self.root) as prior:
            prior.save_crowd(
                1, 5, frame_index=0, time_s=0,
                tentative_count=0, confirmed_count=5,
            )
        encoder = self.pipeline.gdet.create_box_encoder
        encoder.side_effect = RuntimeError("encoder")
        with self.assertRaisesRegex(RuntimeError, "encoder"):
            self.pipeline.main()
        self.cap.release.assert_called_once()
        runs = list(self.csv_dir.iterdir())
        self.assertEqual(runs, [prior.result_directory])
        self.assertEqual(read_csv(prior.crowd_file_path)[1][:2], ["1", "5"])

    def test_processing_failure_closes_resources(self):
        self.pipeline.video_process.side_effect = RuntimeError("processing")
        with self.assertRaisesRegex(RuntimeError, "processing"):
            self.pipeline.main()
        storage = self.pipeline.video_process.call_args.args[3]
        self.assertTrue(storage.closed)
        meta = json.loads(storage.metadata_path.read_text())
        self.assertEqual(meta["status"], "failed")
        self.assertTrue(storage.analysis_file.closed)
        self.cap.release.assert_called_once()

    def test_pipeline_records_configured_values(self):
        cv2 = self.pipeline.cv2
        self.cap.get.side_effect = {
            cv2.CAP_PROP_FRAME_WIDTH: 1920,
            cv2.CAP_PROP_FRAME_HEIGHT: 1080,
            cv2.CAP_PROP_FRAME_COUNT: 300,
            cv2.CAP_PROP_FPS: 30,
        }.__getitem__
        self.pipeline.main()
        storage = self.pipeline.video_process.call_args.args[3]
        meta = json.loads(storage.metadata_path.read_text())
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["video"], "clip.mp4")
        self.assertEqual(meta["detector"], "det.pt")
        self.assertEqual(meta["pose_model"], "pose.pt")
        self.assertEqual(meta["detection"]["min_confidence"], 0.25)
        self.assertEqual(meta["detection"]["nms"], "ultralytics")
        self.assertNotIn("nms_threshold", meta["detection"])
        self.assertEqual(meta["processing"]["sampling_rate"], 5)
        self.assertEqual(meta["processing"]["sampling_mode"], "timestamp")
        self.assertEqual(meta["processing"]["source_fps"], 30)
        self.assertEqual(meta["processing"]["target_sampling_rate"], 5)
        self.assertEqual(meta["tracking"]["max_age_seconds"], 3)
        self.assertEqual(meta["tracking"]["prediction_timeout_seconds"], 1)
        self.assertEqual(meta["analysis"]["frame_size"], [1920, 1080])
        self.assertIs(meta["analysis"]["estimate_pose_on_predictions"], True)
        self.assertEqual(meta["processing"]["frame_width"], 1920)
        self.assertEqual(meta["processing"]["frame_height"], 1080)
        self.assertTrue(storage.analysis_file_path.is_file())
        self.assertFalse((self.root / "results" / "shadow").exists())
        header, info = read_csv(storage.video_info_file_path)
        self.assertEqual(info[header.index("Frame Size")], "1920")
        self.assertEqual(info[header.index("Data Record Frame")], "6")

    def test_disabled_pose_predictions_reach_processor_and_metadata(self):
        self.pipeline.ESTIMATE_POSE_ON_PREDICTIONS = False
        self.pipeline.main()
        call = self.pipeline.video_process.call_args
        self.assertIs(call.kwargs["estimate_pose_on_predictions"], False)
        metadata = json.loads(call.args[3].metadata_path.read_text())
        analysis = metadata["analysis"]
        self.assertIs(analysis["estimate_pose_on_predictions"], False)
        (header,) = read_csv(call.args[3].analysis_file_path)
        self.assertEqual(header[-2:], ["bbox_source", "pose_status"])
