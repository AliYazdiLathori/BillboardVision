import datetime
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import torch
# Load TorchVision's Triton dependency before the Deep SORT encoder imports
# TensorFlow. Loading Triton later during NMS can abort in native LLVM code.
import torchvision  # noqa: F401

from src.analysis.body_orientation import BodyOrientationEstimator
from src.analysis.pose_estimate import PoseEstimator
from src.config.setting import (
    DATA_RECORD_RATE,
    ESTIMATE_POSE_ON_PREDICTIONS,
    MIN_CONF,
    POSE_CONFIG,
    TRACK_MAX_AGE,
    TRACK_PREDICTION_TIMEOUT,
    VIDEO_CONFIG,
    YOLO_CONFIG,
)
from src.database.csv_storage import CSVStorage
from src.detection.yolo_detector import create_yolo_detector
from src.processing.sampling import RecordingSampler
from src.processing.shadow_mode import ShadowObserver
from src.processing.video_process import video_process
from src.tracking.deep_sort import generate_detections as gdet
from src.tracking.deep_sort import nn_matching
from src.tracking.deep_sort.tracker import Tracker
from src.utils.progress import format_processing_summary

ROOT_DIR = Path(__file__).resolve().parents[1]


def resolve_device(device: str | int) -> str | int:
    if device == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    return device


def main():
    source = VIDEO_CONFIG["VIDEO_CAP"]
    is_cam = VIDEO_CONFIG["IS_CAM"]
    run_name = "camera" if is_cam else Path(str(source)).stem
    model_dir = ROOT_DIR / "models" / "pretrained"
    model_path = model_dir / YOLO_CONFIG.get("MODEL_VERSION", "yolov8m.pt")
    pose_path = model_dir / POSE_CONFIG.get("MODEL_VERSION", "yolov8n-pose.pt")
    encoder_path = model_dir / "mars-small128.pb"
    for path in (model_path, pose_path, encoder_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing model: {path}")

    with ExitStack() as resources:
        cap = cv2.VideoCapture(source)
        resources.callback(cap.release)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")

        sampler = None
        if not is_cam:
            sampler = RecordingSampler(cap.get(cv2.CAP_PROP_FPS), DATA_RECORD_RATE)

        device = resolve_device(YOLO_CONFIG.get("DEVICE", "cpu"))
        pose_device = resolve_device(POSE_CONFIG.get("DEVICE", "cpu"))
        print(f"Loading {model_path.name}...")
        detector = create_yolo_detector(
            yolo_version=str(model_path), device=device
        )
        print(f"Loading {pose_path.name}...")
        pose_estimator = PoseEstimator(
            model_path=str(pose_path), device=pose_device
        )
        body_orientation = BodyOrientationEstimator()

        max_cosine_distance = 0.7
        nn_budget = None
        encoder = gdet.create_box_encoder(encoder_path, batch_size=1)
        metric = nn_matching.NearestNeighborDistanceMetric(
            "cosine", max_cosine_distance, nn_budget
        )
        tracker = Tracker(
            metric, max_age_seconds=TRACK_MAX_AGE,
            prediction_timeout_seconds=TRACK_PREDICTION_TIMEOUT,
        )

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        shadow_observer = ShadowObserver(frame_size=(frame_width, frame_height))
        metadata = {
            "video": str(source),
            "is_camera": is_cam,
            "analysis": {
                **shadow_observer.metadata,
                "estimate_pose_on_predictions": ESTIMATE_POSE_ON_PREDICTIONS,
            },
            "detector": model_path.name,
            "pose_model": pose_path.name,
            "detection": {
                "device": device,
                "min_confidence": MIN_CONF,
                "nms": "ultralytics",
            },
            "pose_device": pose_device,
            "tracking": {
                "encoder": encoder_path.name,
                "max_age_seconds": TRACK_MAX_AGE,
                "prediction_timeout_seconds": TRACK_PREDICTION_TIMEOUT,
                "max_cosine_distance": max_cosine_distance,
                "nn_budget": nn_budget,
            },
            "processing": {
                "frame_width": frame_width,
                "frame_height": frame_height,
                "sampling_mode": "every_frame" if is_cam else "timestamp",
                "target_sampling_rate": None if is_cam else DATA_RECORD_RATE,
                "sampling_rate": sampler.sample_rate if sampler else None,
                "source_fps": sampler.source_fps if sampler else None,
                "camera_approx_fps": (
                    VIDEO_CONFIG.get("CAM_APPROX_FPS") if is_cam else None
                ),
            },
        }
        storage = resources.enter_context(
            CSVStorage(ROOT_DIR, run_name, metadata)
        )
        print(f"CSV results: {storage.result_directory}")

        start_time = time.time()
        resources.callback(cv2.destroyAllWindows)
        stats = video_process(
            cap, encoder, tracker, storage,
            detector_obj=detector,
            pose_estimator=pose_estimator,
            body_orientation_estimator=body_orientation,
            shadow_observer=shadow_observer,
            sampler=sampler,
            estimate_pose_on_predictions=ESTIMATE_POSE_ON_PREDICTIONS,
        )

        end_time = time.time()
        if sampler is None:
            fps = stats.processing_throughput
            record_frame = 1
        else:
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = sampler.source_fps
            record_frame = sampler.frame_interval
            start_time = VIDEO_CONFIG["START_TIME"]
            duration = datetime.timedelta(seconds=round(frame_count / fps))
            end_time = start_time + duration

        storage.save_video_info(
            IS_CAM=is_cam,
            DATA_RECORD_FRAME=record_frame,
            VID_FPS=fps,
            FRAME_SIZE=frame_width,
            TRACK_MAX_AGE=TRACK_MAX_AGE,
            START_TIME=start_time,
            END_TIME=end_time,
        )

    # Start on a fresh line after the in-place progress indicator.
    print()
    print(format_processing_summary(stats, None if is_cam else DATA_RECORD_RATE))


if __name__ == "__main__":
    main()
