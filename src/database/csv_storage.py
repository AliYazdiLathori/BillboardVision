import csv
import json
import re
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path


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
    """Own the three CSV files and metadata for a single pipeline run."""

    def __init__(
        self,
        root_dir: Path,
        run_name: str = "run",
        metadata: dict | None = None,
    ):
        self.result_directory = _create_run_directory(root_dir, run_name)
        self.movement_file_path = self.result_directory / "movement_data.csv"
        self.crowd_file_path = self.result_directory / "crowd_data.csv"
        self.video_info_file_path = self.result_directory / "video_info.csv"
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
            self.movement_writer = csv.writer(self.movement_file)
            self.crowd_writer = csv.writer(self.crowd_file)
            self.video_info_writer = csv.writer(self.video_info_file)

            self.movement_writer.writerow([
                "Track ID", "Entry time", "Exit Time", "Movement Tracks",
                "Last observed time", "Exit reason",
            ])
            self.crowd_writer.writerow(["Time", "Human Count"])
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

    def save_crowd(self, time, human_count):
        self.crowd_writer.writerow([time, human_count])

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
        # Publish only a fully written update to this run's own metadata.
        temporary = self.metadata_path.with_suffix(".tmp")
        self._write_metadata(temporary)
        temporary.replace(self.metadata_path)
