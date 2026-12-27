import csv
import importlib.util
import json
import sys
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.database.csv_storage import CSVStorage


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


class CSVStorageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_same_second_runs_preserve_previous_and_legacy_results(self):
        parent = self.root / "results" / "csv"
        parent.mkdir(parents=True)
        legacy = ["movement_data.csv", "crowd_data.csv", "video_info.csv"]
        for name in legacy:
            (parent / name).write_bytes(b"previous results")

        with patch("src.database.csv_storage.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 23, 14, 30, 15)
            with CSVStorage(self.root, "Afternoon1") as first:
                first.save_crowd(1, 2)
            original = {
                path: path.read_bytes()
                for path in first.result_directory.iterdir()
            }
            with CSVStorage(self.root, "Afternoon1") as second:
                second.save_crowd(1, 9)

        base = "2026-12-23_14-30-15_Afternoon1"
        self.assertEqual(first.result_directory.name, base)
        self.assertEqual(second.result_directory.name, base + "_2")
        self.assertEqual(read_csv(second.crowd_file_path)[1], ["1", "9"])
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
            storage.save_crowd(10, 1)
            storage.save_video_info(False, 6, 30, 1080, 3, "start", "end")
        storage.close()

        self.assertEqual(read_csv(storage.movement_file_path), [
            ["Track ID", "Entry time", "Exit Time", "Movement Tracks",
             "Last observed time", "Exit reason"],
            ["7", "10", "15", "[(2, 3), (4, 5)]", "12", "expired"],
        ])
        self.assertEqual(read_csv(storage.crowd_file_path), [
            ["Time", "Human Count"], ["10", "1"],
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
                        storage.save_crowd(1, 3)
                        raise error()
                self.assertTrue(storage.crowd_file.closed)
                self.assertTrue(storage.movement_file.closed)
                self.assertTrue(storage.video_info_file.closed)
                self.assertTrue(storage.analysis_file.closed)
                rows = read_csv(storage.crowd_file_path)
                self.assertEqual(rows[1], ["1", "3"])
                meta = json.loads(storage.metadata_path.read_text())
                self.assertEqual(meta["status"], status)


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
            "cv2", "torch", "src.analysis.body_orientation",
            "src.analysis.pose_estimate", "src.detection.yolo_detector",
            "src.processing.video_process",
            "src.tracking.deep_sort", "src.tracking.deep_sort.tracker",
        )}
        modules["src.config.setting"] = Mock(
            DATA_RECORD_RATE=5, FRAME_SIZE=1080, MIN_CONF=0.25, NMS_THRESH=0.3,
            POSE_CONFIG={"MODEL_VERSION": "pose.pt"},
            YOLO_CONFIG={"MODEL_VERSION": "det.pt"},
            VIDEO_CONFIG={"VIDEO_CAP": "clip.mp4", "IS_CAM": False,
                          "START_TIME": datetime(2026, 12, 23)},
            TRACK_MAX_AGE=3,
        )
        project = Path(__file__).resolve().parents[1]
        script = project / "scripts" / "run_pipeline.py"
        spec = importlib.util.spec_from_file_location("test_pipeline", script)
        self.pipeline = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.pipeline)
        self.pipeline.ROOT_DIR = self.root
        self.cap = self.pipeline.cv2.VideoCapture.return_value
        self.cap.get.return_value = 30
        self.csv_dir = self.root / "results" / "csv"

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

    def test_detector_passes_cpu_and_gpu_to_model(self):
        spec = importlib.util.find_spec("src.detection.yolo_detector")
        detector_module = importlib.util.module_from_spec(spec)
        ultralytics = Mock()
        with patch.dict(sys.modules, {
            "ultralytics": ultralytics,
            "src.config.setting": Mock(MIN_CONF=0.25),
        }):
            spec.loader.exec_module(detector_module)

        model_path = self.root / "models" / "pretrained" / "det.pt"
        for device in ("cpu", 0):
            with self.subTest(device=device):
                detector_module.create_yolo_detector(str(model_path), device)
                ultralytics.YOLO.return_value.to.assert_called_with(device)

    def test_unopened_video_does_not_create_storage(self):
        self.cap.isOpened.return_value = False
        with self.assertRaises(ValueError):
            self.pipeline.main()
        self.cap.release.assert_called_once()
        self.assertFalse(self.csv_dir.exists())

    def test_encoder_failure_preserves_existing_run(self):
        with CSVStorage(self.root) as prior:
            prior.save_crowd(1, 5)
        encoder = self.pipeline.gdet.create_box_encoder
        encoder.side_effect = RuntimeError("encoder")
        with self.assertRaisesRegex(RuntimeError, "encoder"):
            self.pipeline.main()
        self.cap.release.assert_called_once()
        runs = list(self.csv_dir.iterdir())
        self.assertEqual(runs, [prior.result_directory])
        self.assertEqual(read_csv(prior.crowd_file_path)[1], ["1", "5"])

    def test_processing_failure_closes_resources(self):
        self.pipeline.video_process.side_effect = RuntimeError("processing")
        with self.assertRaisesRegex(RuntimeError, "processing"):
            self.pipeline.main()
        storage = self.pipeline.video_process.call_args.args[4]
        self.assertTrue(storage.closed)
        meta = json.loads(storage.metadata_path.read_text())
        self.assertEqual(meta["status"], "failed")
        self.assertTrue(storage.analysis_file.closed)
        self.cap.release.assert_called_once()

    def test_pipeline_records_configured_values(self):
        self.pipeline.main()
        storage = self.pipeline.video_process.call_args.args[4]
        meta = json.loads(storage.metadata_path.read_text())
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["video"], "clip.mp4")
        self.assertEqual(meta["detector"], "det.pt")
        self.assertEqual(meta["pose_model"], "pose.pt")
        self.assertEqual(meta["detection"]["min_confidence"], 0.25)
        self.assertEqual(meta["detection"]["nms_threshold"], 0.3)
        self.assertEqual(meta["processing"]["sampling_rate"], 5)
        self.assertEqual(meta["tracking"]["max_age_seconds"], 3)
        self.assertEqual(meta["analysis"]["frame_size"], [30, 30])
        self.assertTrue(storage.analysis_file_path.is_file())
        self.assertFalse((self.root / "results" / "shadow").exists())
        self.assertEqual(len(read_csv(storage.video_info_file_path)), 2)
