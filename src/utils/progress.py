import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class ProcessingStats:
    """Counts and elapsed time for one run, including any unsampled frames."""

    decoded_frames: int
    processed_frames: int
    elapsed_seconds: float
    source_fps: float | None
    exit_reason: str

    @property
    def skipped_frames(self) -> int:
        return self.decoded_frames - self.processed_frames

    @property
    def video_seconds(self) -> float | None:
        """Coverage includes the duration of the last decoded frame."""
        if self.source_fps is None:
            return None
        return self.decoded_frames / self.source_fps

    def _per_second(self, amount: float | None) -> float | None:
        if amount is None or self.elapsed_seconds <= 0:
            return None
        return amount / self.elapsed_seconds

    @property
    def source_throughput(self) -> float | None:
        return self._per_second(self.decoded_frames)

    @property
    def processing_throughput(self) -> float | None:
        return self._per_second(self.processed_frames)

    @property
    def realtime_speed(self) -> float | None:
        return self._per_second(self.video_seconds)


def format_processing_summary(
    stats: ProcessingStats, target_fps: float | None
) -> str:
    """Format the terminal report for either a recording or a live camera."""
    def metric(value: float | None, unit: str, digits: int = 2) -> str:
        return "N/A" if value is None else f"{value:.{digits}f}{unit}"

    target = "every frame" if target_fps is None else metric(target_fps, " FPS")
    return "\n".join([
        "========== Processing Summary ==========",
        "",
        f"Source FPS              {metric(stats.source_fps, '', 3)}",
        f"Target sampling rate    {target}",
        "",
        f"Decoded frames          {stats.decoded_frames}",
        f"Processed frames        {stats.processed_frames}",
        f"Skipped frames          {stats.skipped_frames}",
        "",
        f"Video covered           {metric(stats.video_seconds, ' s')}",
        f"Execution time          {metric(stats.elapsed_seconds, ' s')}",
        "",
        f"Source throughput       {metric(stats.source_throughput, ' FPS')}",
        f"Processing throughput   {metric(stats.processing_throughput, ' FPS')}",
        f"Real-time speed         {metric(stats.realtime_speed, 'x')}",
        "",
        f"Exit reason             {stats.exit_reason}",
        "",
        "========================================",
    ])


def progress(frame_count):

    sys.stdout.write(
        f"\rProcessing frame: {frame_count}"
    )

    sys.stdout.flush()
