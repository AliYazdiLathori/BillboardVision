"""
Shadow-mode logger.

In shadow mode every cheap gate and the head-pose model compute their results
and write them down, but none of them is allowed to skip or change anything.
Afterwards the log is compared with what actually happened in the video, which
is how each gate's reliability is measured on real scenes.

One row is written per person per processed sample. Each run gets its own pair
of files in <root>/results/shadow/ :

    <run_name>.csv        one row per person per sample (the columns below)
    <run_name>.meta.json  how the run was made: video, frame size, fps, the
                          billboard and attention settings, the column list

An existing file is never overwritten: a second run with the same name becomes
<run_name>_2.csv, and so on. (CSVStorage reopens its files in write mode, which
would destroy earlier shadow runs.)

Raw inputs are logged next to the results (head and feet pixels, and the full
keypoint list as JSON), so any gate can be re-run offline with other settings
without processing the video again.

Columns that belong to steps that are not built yet (walking heading, head
pose) are part of the schema from the start and stay empty until those steps
write them, so logs from different dates stay comparable.

Empty cell = not available. A blank is never written as zero.

Labeling: export_label_sheet() turns a log into a sheet with blank label
columns, to fill in by hand while watching the video:
    label_facing   toward / away / side / unsure
                   (toward and away both mean the torso points along the line
                   to the billboard; side means it is turned across it)
    label_looking  yes / no / unsure
    label_notes    free text
"""

import csv
import json
import math
import re
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, get_args

import numpy as np

from src.config.attention_config import ATTENTION_CONFIG
from src.config.camera_billboard import BILLBOARD_CONFIG


SCHEMA_VERSION = 1


@dataclass
class ShadowRecord:
    """One person at one sample. Everything after track_id may be empty."""

    # --- which person, when -------------------------------------------------
    frame: int                       # frame number in the video
    time_s: float                    # seconds since the start of the video
    track_id: int

    # --- box (pixels of the original frame) ---------------------------------
    bbox_x1: Optional[float] = None
    bbox_y1: Optional[float] = None
    bbox_x2: Optional[float] = None
    bbox_y2: Optional[float] = None

    # --- inputs of the head position (pixels of the original frame) ---------
    head_px: Optional[float] = None
    head_py: Optional[float] = None
    feet_px: Optional[float] = None
    feet_py: Optional[float] = None
    feet_plane_height_m: Optional[float] = None

    # --- head position (step 1), world meters -------------------------------
    head_x_m: Optional[float] = None
    head_y_m: Optional[float] = None
    head_z_m: Optional[float] = None
    head_source: Optional[str] = None        # computed / average_height / feet_only
    head_note: Optional[str] = None

    # --- shoulder gate (step 3) ---------------------------------------------
    shoulder_state: Optional[str] = None     # consistent / inconsistent / unknown
    shoulder_off_billboard_deg: Optional[float] = None
    shoulder_reliability: Optional[float] = None
    shoulder_separation_px: Optional[float] = None
    shoulder_note: Optional[str] = None

    # --- walking-heading gate (step 4, empty until it exists) ---------------
    heading_state: Optional[str] = None
    heading_off_billboard_deg: Optional[float] = None
    heading_speed_mps: Optional[float] = None
    heading_reliability: Optional[float] = None

    # --- head-pose model (step 5, empty until it exists) --------------------
    head_pose_ran: Optional[bool] = None     # blank = no model yet, 0 = skipped, 1 = ran
    head_yaw_deg: Optional[float] = None
    head_pitch_deg: Optional[float] = None
    head_roll_deg: Optional[float] = None
    head_size_px: Optional[float] = None
    head_blur: Optional[float] = None
    gaze_hit: Optional[bool] = None
    gaze_hit_share: Optional[float] = None   # share of slightly rotated gazes that hit
    gaze_miss_deg: Optional[float] = None    # by how much the gaze misses (evaluation only)

    # --- raw pose, so any gate can be re-run offline ------------------------
    keypoints_json: Optional[str] = None     # [[x, y, confidence], ...]

    # --- free text -----------------------------------------------------------
    note: Optional[str] = None

    @classmethod
    def from_results(
        cls,
        frame,
        time_s,
        track_id,
        bbox=None,
        head_position=None,
        shoulder=None,
        heading=None,
        head_pose=None,
        keypoints=None,
        confidences=None,
        head_pixel=None,
        feet_pixel=None,
        feet_plane_height=None,
        note=None,
    ):
        """
        Build a record from the objects the pipeline already has.

        head_position : HeadPosition (head_position.py) or None
        shoulder      : ShoulderResult (shoulder_check.py) or None
        heading       : dict with state, off_billboard_deg, speed_mps, reliability
        head_pose     : dict with yaw_deg, pitch_deg, roll_deg, size_px, blur,
                        gaze_hit, gaze_hit_share, gaze_miss_deg; {"ran": False}
                        records "the model was skipped for this person"
        keypoints     : (N, 2) pixels, confidences: (N,)
        Missing pieces stay empty. Unknown keys in the dicts are ignored.
        """
        record = cls(frame=int(frame), time_s=float(time_s), track_id=int(track_id))

        if bbox is not None and len(bbox) == 4:
            record.bbox_x1, record.bbox_y1, record.bbox_x2, record.bbox_y2 = (
                _number(v) for v in bbox
            )

        if head_pixel is not None:
            record.head_px, record.head_py = _number(head_pixel[0]), _number(head_pixel[1])

        if feet_pixel is not None:
            record.feet_px, record.feet_py = _number(feet_pixel[0]), _number(feet_pixel[1])
            record.feet_plane_height_m = _number(feet_plane_height)

        if head_position is not None:
            position = _get(head_position, "position")
            if position is not None:
                record.head_x_m, record.head_y_m, record.head_z_m = (_number(v) for v in position)
            record.head_source = _get(head_position, "source")
            record.head_note = _get(head_position, "note")

        if shoulder is not None:
            record.shoulder_state = _get(shoulder, "state")
            record.shoulder_off_billboard_deg = _number(_get(shoulder, "off_billboard"))
            record.shoulder_reliability = _number(_get(shoulder, "reliability"))
            record.shoulder_separation_px = _number(_get(shoulder, "separation_px"))
            record.shoulder_note = _get(shoulder, "note")

        if heading is not None:
            record.heading_state = _get(heading, "state")
            record.heading_off_billboard_deg = _number(_get(heading, "off_billboard_deg"))
            record.heading_speed_mps = _number(_get(heading, "speed_mps"))
            record.heading_reliability = _number(_get(heading, "reliability"))

        if head_pose is not None:
            record.head_pose_ran = bool(_get(head_pose, "ran", True))
            record.head_yaw_deg = _number(_get(head_pose, "yaw_deg"))
            record.head_pitch_deg = _number(_get(head_pose, "pitch_deg"))
            record.head_roll_deg = _number(_get(head_pose, "roll_deg"))
            record.head_size_px = _number(_get(head_pose, "size_px"))
            record.head_blur = _number(_get(head_pose, "blur"))
            hit = _get(head_pose, "gaze_hit")
            record.gaze_hit = None if hit is None else bool(hit)
            record.gaze_hit_share = _number(_get(head_pose, "gaze_hit_share"))
            record.gaze_miss_deg = _number(_get(head_pose, "gaze_miss_deg"))

        if keypoints is not None:
            record.keypoints_json = _keypoints_to_json(keypoints, confidences)

        record.note = note

        return record


COLUMNS = [f.name for f in fields(ShadowRecord)]


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------

class ShadowLogger:

    def __init__(
        self,
        root_dir,
        run_name,
        video_path=None,
        frame_size=None,
        fps=None,
        flush_every_rows=None,
        log_keypoints=None,
        billboard_config=None,
        attention_config=None,
        extra_meta=None,
    ):
        """
        root_dir : the project root (the same Path given to CSVStorage)
        run_name : name for this run, for example the video's file name
        """
        attention = ATTENTION_CONFIG if attention_config is None else attention_config

        self.flush_every_rows = (
            attention["SHADOW_LOG_FLUSH_EVERY_ROWS"] if flush_every_rows is None else flush_every_rows
        )
        self.log_keypoints = (
            attention["SHADOW_LOG_KEYPOINTS"] if log_keypoints is None else log_keypoints
        )

        self._meta = {
            "schema_version": SCHEMA_VERSION,
            "video_path": None if video_path is None else str(video_path),
            "frame_size": None if frame_size is None else [int(frame_size[0]), int(frame_size[1])],
            "fps": None if fps is None else float(fps),
            "log_keypoints": bool(self.log_keypoints),
            "billboard_config": dict(BILLBOARD_CONFIG if billboard_config is None else billboard_config),
            "attention_config": dict(attention),
            "columns": COLUMNS,
        }
        if extra_meta:
            self._meta.update(extra_meta)

        directory = Path(root_dir) / "results" / "shadow"
        directory.mkdir(parents=True, exist_ok=True)

        self.csv_path, self._file = self._create_file(directory, run_name)
        self.meta_path = self.csv_path.with_suffix(".meta.json")
        self._meta["run_name"] = self.csv_path.stem
        self._meta["csv_file"] = self.csv_path.name
        self._meta["created_utc"] = _utc_now()

        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._file.flush()

        self.rows_written = 0
        self.closed = False
        self._write_meta(finished=False)

    @staticmethod
    def _create_file(directory, run_name):
        """Open a new CSV file; never overwrite an existing one."""
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(run_name)).strip("._") or "run"
        number = 1

        while True:
            suffix = "" if number == 1 else f"_{number}"
            path = directory / f"{name}{suffix}.csv"
            try:
                return path, open(path, "x", newline="", encoding="utf-8")
            except FileExistsError:
                number += 1

    def log(self, record):
        """Write one ShadowRecord."""
        if self.closed:
            raise ValueError("the shadow logger is closed")

        cells = []
        for name in COLUMNS:
            value = getattr(record, name)
            if name == "keypoints_json" and not self.log_keypoints:
                value = None
            cells.append(_cell(value))

        self._writer.writerow(cells)
        self.rows_written += 1

        if self.rows_written % self.flush_every_rows == 0:
            self._file.flush()

    def close(self, extra_meta=None):
        """Finish the run. Safe to call twice."""
        if self.closed:
            return

        if extra_meta:
            self._meta.update(extra_meta)

        self._file.flush()
        self._file.close()
        self.closed = True
        self._write_meta(finished=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def _write_meta(self, finished):
        self._meta["rows_written"] = self.rows_written
        self._meta["finished"] = finished
        self._meta["closed_utc"] = _utc_now() if finished else None

        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self._meta, f, indent=2, default=_json_default)


# ----------------------------------------------------------------------
# Reading and labeling
# ----------------------------------------------------------------------

def read_shadow_log(path):
    """
    Read a shadow log into a list of dicts with proper types: ints, floats,
    booleans, strings, and the keypoints as a list of [x, y, confidence].
    Empty cells become None.
    """
    types = {f.name: _base_type(f.type) for f in fields(ShadowRecord)}
    rows = []

    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {}
            for name, text in raw.items():
                if text == "":
                    row[name] = None
                elif name == "keypoints_json":
                    row[name] = json.loads(text)
                elif types[name] is bool:
                    row[name] = text == "1"
                elif types[name] is int:
                    row[name] = int(text)
                elif types[name] is float:
                    row[name] = float(text)
                else:
                    row[name] = text
            rows.append(row)

    return rows


LABEL_COLUMNS = ["label_facing", "label_looking", "label_notes"]


def export_label_sheet(log_path, out_path, every_seconds=2.0):
    """
    Write a labeling sheet from a shadow log: for each person, one row every
    `every_seconds` of video, with blank label columns to fill in by hand.

    Refuses to overwrite an existing sheet, because the labels are hand work.
    Returns the number of rows written.
    """
    rows = sorted(read_shadow_log(log_path), key=lambda r: (r["track_id"], r["time_s"]))

    columns = [
        "frame", "time_s", "track_id", "distance_m",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    ] + LABEL_COLUMNS

    picked = []
    last_time = {}

    for row in rows:
        track = row["track_id"]
        if track in last_time and row["time_s"] - last_time[track] < every_seconds - 1e-9:
            continue
        last_time[track] = row["time_s"]
        picked.append(row)

    picked.sort(key=lambda r: (r["frame"], r["track_id"]))

    with open(out_path, "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)

        for row in picked:
            x, z = row["head_x_m"], row["head_z_m"]
            distance = None if x is None or z is None else math.hypot(x, z)

            writer.writerow(
                [_cell(row["frame"]), _cell(row["time_s"]), _cell(row["track_id"]), _cell(distance)]
                + [_cell(row[c]) for c in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
                + ["", "", ""]
            )

    return len(picked)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _base_type(annotation):
    args = [a for a in get_args(annotation) if a is not type(None)]
    return args[0] if args else annotation


def _get(obj, name, default=None):
    """Read a field from an object or from a dict."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _number(value):
    """A plain float, or None."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) or math.isinf(value) else value


def _keypoints_to_json(keypoints, confidences):
    points = np.asarray(keypoints, dtype=float)
    if confidences is None:
        rows = [[round(float(x), 2), round(float(y), 2)] for x, y in points[:, :2]]
    else:
        conf = np.asarray(confidences, dtype=float)
        rows = [
            [round(float(x), 2), round(float(y), 2), round(float(c), 3)]
            for (x, y), c in zip(points[:, :2], conf)
        ]
    return json.dumps(rows, separators=(",", ":"))


def _cell(value):
    """Text for one CSV cell. None and NaN become an empty cell."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.6f}".rstrip("0").rstrip(".") or "0"
    return str(value)


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)
