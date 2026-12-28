"""Sampling deadlines for constant-frame-rate recordings."""

import math


class RecordingSampler:
    """Select the first available frame at or after each scheduled time."""

    def __init__(self, source_fps: float | None, target_fps: float):
        if source_fps is None or not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("A recording requires a positive, finite source FPS")
        if target_fps is None or not math.isfinite(target_fps) or target_fps <= 0:
            raise ValueError("DATA_RECORD_RATE must be positive and finite")

        self.source_fps = float(source_fps)
        self.sample_rate = min(self.source_fps, float(target_fps))
        self.sample_number = 0
        self.next_sample_time = 0.0

    def is_due(self, time_s: float) -> bool:
        """Check each decoded frame once, starting at time zero."""
        if time_s < self.next_sample_time:
            return False

        # Anchor every deadline to zero so delays and rounding cannot accumulate.
        self.sample_number += 1
        self.next_sample_time = self.sample_number / self.sample_rate
        return True

    @property
    def frame_interval(self) -> int | None:
        """The legacy CSV interval is only meaningful for uniform frame gaps."""
        interval = self.source_fps / self.sample_rate
        return int(interval) if interval.is_integer() else None
