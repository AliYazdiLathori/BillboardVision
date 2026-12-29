import csv
import json
import re
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path


OBSERVATION_COLUMNS = (
    "track_id", "frame_index", "time_s", "x1", "y1", "x2", "y2",
    "detection_confidence", "track_state",
)

ANALYSIS_COLUMNS = (
    "frame_index", "time_s", "track_id",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "head_x_m", "head_y_m", "head_z_m", "head_source", "head_note",
    "shoulder_state", "shoulder_off_billboard_deg", "shoulder_reliability",
    "shoulder_separation_px", "shoulder_note", "keypoints_json", "note", "error",
    "bbox_source", "pose_status",
)


def _create_run_directory(root_dir: Path, run_name: str) -> Path:
    parent = root_dir / "results" / "csv"
    parent.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", run_name).strip("._") or "run"
    base = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{name}"
    directory = parent / base
    number = 1
    while True:
        try:
            # Reserve the name in one operation, even across concurrent runs.
            directory.mkdir()
            return directory
        except FileExistsError:
            number += 1
            directory = parent / f"{base}_{number}"


class CSVStorage:
    """Own all CSV files and metadata for a single pipeline run."""

    def __init__(
        self,
        root_dir: Path,
        run_name: str = "run",
        metadata: dict | None = None,
        *,
        analysis_flush_rows: int = 500,
        observation_flush_rows: int = 500,
    ):
        if analysis_flush_rows < 1:
            raise ValueError("analysis_flush_rows must be positive")
        if observation_flush_rows < 1:
            raise ValueError("observation_flush_rows must be positive")
        self.observation_flush_rows = observation_flush_rows
        self.observation_rows = 0
        self.analysis_flush_rows = analysis_flush_rows
        self.analysis_rows = 0
        self.analysis_errors = 0
        self.result_directory = _create_run_directory(root_dir, run_name)
        self.movement_file_path = self.result_directory / "movement_data.csv"
        self.crowd_file_path = self.result_directory / "crowd_data.csv"
        self.video_info_file_path = self.result_directory / "video_info.csv"
        self.observation_file_path = self.result_directory / "observation.csv"
        self.analysis_file_path = self.result_directory / "analysis.csv"
        self.metadata_path = self.result_directory / "metadata.json"
        self._metadata = {
            **(metadata or {}),
            "run_id": self.result_directory.name,
            "created_at": datetime.now().astimezone().isoformat(),
            "status": "running",
        }
        self.closed = False

        with ExitStack() as files:
            def open_csv(path: Path):
                file = path.open("x", newline="", encoding="utf-8")
                return files.enter_context(file)

            self.movement_file = open_csv(self.movement_file_path)
            self.crowd_file = open_csv(self.crowd_file_path)
            self.video_info_file = open_csv(self.video_info_file_path)
            self.observation_file = open_csv(self.observation_file_path)
            self.observation_writer = csv.DictWriter(
                self.observation_file, fieldnames=OBSERVATION_COLUMNS
            )
            self.observation_writer.writeheader()
            self.analysis_file = open_csv(self.analysis_file_path)
            self.analysis_writer = csv.DictWriter(
                self.analysis_file, fieldnames=ANALYSIS_COLUMNS
            )
            self.analysis_writer.writeheader()
            self.movement_writer = csv.writer(self.movement_file)
            self.crowd_writer = csv.writer(self.crowd_file)
            self.video_info_writer = csv.writer(self.video_info_file)

            self.movement_writer.writerow([
                "Track ID", "Entry time", "Exit Time", "Movement Tracks",
                "Last observed time", "Exit reason",
            ])
            self.crowd_writer.writerow([
                "Time", "Human Count", "frame_index", "time_s",
                "detection_count", "tentative_count", "confirmed_count",
            ])
            self.video_info_writer.writerow([
                "Is Camera", "Data Record Frame", "Video FPS", "Frame Size",
                "Track Max Age", "Start Time", "End Time",
            ])
            self._write_metadata(self.metadata_path)
            self._files = files.pop_all()

    def _write_metadata(self, path: Path) -> None:
        with path.open("x", encoding="utf-8") as file:
            json.dump(self._metadata, file, indent=2)
            file.write("\n")

    def save_movement(
        self, track_id, entry_time, exit_time, movement_tracks, *,
        last_observed_time, exit_reason: str,
    ) -> None:
        """Store the last matched detection separately from finalization."""
        self.movement_writer.writerow([
            track_id, entry_time, exit_time, movement_tracks,
            last_observed_time, exit_reason,
        ])

    def save_crowd(
        self, time: int | datetime, human_count: int, *,
        frame_index: int, time_s: float,
        tentative_count: int, confirmed_count: int,
    ) -> None:
        """Record one sampled frame, including frames with zero detections.

        Time retains the one-based video frame number or camera datetime.
        Human Count includes visible predictions. The remaining fields use
        the zero-based frame index and current measurements in observation.csv.
        """
        detection_count = tentative_count + confirmed_count
        self.crowd_writer.writerow([
            time, human_count, frame_index, time_s,
            detection_count, tentative_count, confirmed_count,
        ])

    def save_observations(self, rows: list[dict]) -> None:
        """Write one processed frame's detector measurements."""
        for row in rows:
            self.observation_writer.writerow(row)
            self.observation_rows += 1
            if self.observation_rows % self.observation_flush_rows == 0:
                self.observation_file.flush()

    def save_analysis(self, rows: list[dict]) -> None:
        """Stream a single sample's diagnostics into this run."""
        for row in rows:
            self.analysis_writer.writerow(row)
            self.analysis_rows += 1
            if row.get("error"):
                self.analysis_errors += 1
            if self.analysis_rows % self.analysis_flush_rows == 0:
                self.analysis_file.flush()

    def save_video_info(
        self, IS_CAM, DATA_RECORD_FRAME, VID_FPS, FRAME_SIZE, TRACK_MAX_AGE,
        START_TIME, END_TIME,
    ):
        if isinstance(START_TIME, float):
            START_TIME = datetime.fromtimestamp(START_TIME).strftime(
                "%d/%m/%Y, %H:%M:%S"
            )
        if isinstance(END_TIME, float):
            END_TIME = datetime.fromtimestamp(END_TIME).strftime(
                "%d/%m/%Y, %H:%M:%S"
            )
        self.video_info_writer.writerow([
            IS_CAM, DATA_RECORD_FRAME, VID_FPS, FRAME_SIZE, TRACK_MAX_AGE,
            START_TIME, END_TIME,
        ])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if isinstance(exc, KeyboardInterrupt):
            self.close("interrupted")
        elif exc_type is not None:
            self.close("failed")
        else:
            self.close()

    def close(self, status: str = "completed") -> None:
        """A completed run exited normally, including a user-requested stop."""
        if self.closed:
            return
        self._files.close()
        self.closed = True
        self._metadata["status"] = status
        self._metadata["observation_rows"] = self.observation_rows
        self._metadata["analysis_rows"] = self.analysis_rows
        self._metadata["analysis_errors"] = self.analysis_errors
        # Publish only a fully written update to this run's own metadata.
        temporary = self.metadata_path.with_suffix(".tmp")
        self._write_metadata(temporary)
        temporary.replace(self.metadata_path)
