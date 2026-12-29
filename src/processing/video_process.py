import datetime
import math
import time

import cv2
import tkinter as tk


from src.processing.sampling import RecordingSampler
from src.tracking.tracking import detect_human
from src.utils.colors import RGB_COLORS
from src.utils.progress import ProcessingStats, progress
from src.utils.pose_visualizer import draw_pose_batch




from src.config.setting import (
    SHOW_DETECT,
    DATA_RECORD,
    SHOW_TRACKING_ID,
    SHOW_PROCESSING_OUTPUT,
    VIDEO_CONFIG,
    DATA_RECORD_RATE
)


IS_CAM = VIDEO_CONFIG["IS_CAM"]


def calculate_sample_time(
    frame_index: int,
    source_fps: float | None,
    camera_start: float | None,
) -> float:
    """Return elapsed seconds for a camera or a constant-rate video."""
    if camera_start is not None:
        return time.monotonic() - camera_start
    if source_fps is None or not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("A recording requires a positive, finite frame rate")
    return frame_index / source_fps


def _observation_rows(frame_index: int, time_s: float, associations) -> list[dict]:
    """Snapshot current detector boxes in original pixels and zero-based frames."""
    rows = []
    for track, detection in associations:
        x1, y1, x2, y2 = detection.to_tlbr()
        rows.append({
            "track_id": track.track_id,
            "frame_index": frame_index,
            "time_s": time_s,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "detection_confidence": detection.confidence,
            "track_state": "confirmed" if track.is_confirmed() else "tentative",
        })
    return rows


def _record_movement_data(storage, movement):
    storage.save_movement(
        track_id=movement.track_id,
        entry_time=movement.entry_time,
        last_observed_time=movement.last_observed_time,
        exit_time=movement.exit_time,
        exit_reason=movement.exit_reason,
        movement_tracks=movement.positions,
    )


def _end_video(tracker, exit_time, storage, exit_reason):
    """Finalize confirmed tracks without changing their last observation."""
    for track in tracker.tracks:
        if track.is_confirmed():
            track.exit_time = exit_time
            track.exit_reason = exit_reason
            _record_movement_data(storage, track)


def _preview_bounds() -> tuple[int, int]:
    """Leave room for the window title bar and desktop panels."""
    root = tk.Tk()
    try:
        root.withdraw()
        return (
            int(root.winfo_screenwidth() * 0.9),
            int(root.winfo_screenheight() * 0.9),
        )
    finally:
        root.destroy()


def resize_for_display(frame, max_width: int, max_height: int):
    """Fit the annotated image on screen without stretching or enlarging it."""
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height)
    if scale >= 1:
        return frame
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def video_process(
    cap, encoder, tracker, storage, detector_obj, pose_estimator,
    body_orientation_estimator, shadow_observer=None,
    *, sampler: RecordingSampler | None = None,
    estimate_pose_on_predictions: bool = True,
) -> ProcessingStats:
    preview_bounds = _preview_bounds() if SHOW_PROCESSING_OUTPUT else None
    if IS_CAM:
        camera_start = time.monotonic()
        source_fps = None
        sampler = None
    else:
        camera_start = None
        if sampler is None:
            sampler = RecordingSampler(cap.get(cv2.CAP_PROP_FPS), DATA_RECORD_RATE)
        source_fps = sampler.source_fps

    frame_count = 0
    processed_frames = 0
    started = time.perf_counter()

    while True:
        ret, original_frame = cap.read()
        if not ret:
            exit_reason = "video_end"
            break

        # Keep the source timeline continuous, even on very long recordings.
        frame_index = frame_count
        frame_count += 1
        sample_time_s = calculate_sample_time(
            frame_index, source_fps, camera_start
        )
        if sampler is not None and not sampler.is_due(sample_time_s):
            continue

        processed_frames += 1
        record_time = datetime.datetime.now() if IS_CAM else frame_count

        humans_detected, expired, associations = detect_human(
            detector_obj, original_frame, encoder, tracker, record_time,
            sample_time_s=sample_time_s,
        )
        human_count = len(humans_detected)
        if DATA_RECORD:
            observations = _observation_rows(
                frame_index, sample_time_s, associations
            )
            storage.save_observations(observations)
            confirmed_count = sum(
                row["track_state"] == "confirmed" for row in observations
            )
            storage.save_crowd(
                time=record_time,
                human_count=human_count,
                frame_index=frame_index,
                time_s=sample_time_s,
                tentative_count=len(observations) - confirmed_count,
                confirmed_count=confirmed_count,
            )

        # Both box types use the tracker estimate. A match means there was
        # also a detector measurement for this identity on this sample.
        matched_ids = {track.track_id for track, _ in associations}
        visible_ids = {track.track_id for track in humans_detected}
        predicted_ids = visible_ids - matched_ids
        pose_candidates = []
        for track in humans_detected:
            track.original_bbox = list(map(int, track.to_tlbr()))
            track.pose = None
            track.body_orientation = None
            if estimate_pose_on_predictions or track.track_id in matched_ids:
                pose_candidates.append(track)

        pose_results = (
            pose_estimator.estimate_batch(original_frame, pose_candidates)
            if pose_candidates else {}
        )
        for track in pose_candidates:
            track.pose = pose_results.get(track.track_id)
            if track.pose is None:
                continue

            body_orientation = body_orientation_estimator.estimate(
                track.pose, track.original_bbox
            )

            if body_orientation is not None:
                #temporary debug
                print(
                    f"ID:{track.track_id} "
                    f"confidence:{body_orientation['pose_confidence']:.2f}"
                )
                track.body_orientation = body_orientation

            else:
                #temporary debug
                print(
                    f"ID:{track.track_id} no pose"
                )
                track.body_orientation = None

        # Gate results are diagnostics only. Keep all tracks for later stages.
        if shadow_observer is not None:
            rows = shadow_observer.observe(
                frame_index, sample_time_s, humans_detected, original_frame.shape,
                predicted_ids=predicted_ids,
                skipped_pose_ids=visible_ids - pose_results.keys(),
            )
            storage.save_analysis(rows)

        #visualize pose detection
        frame = draw_pose_batch(original_frame,humans_detected)


        # Save finished tracks
        for movement in expired:

            _record_movement_data(
                storage,
                movement
            )



        # Draw detected people
        for track in humans_detected:


            x, y, w, h = track.original_bbox


            track_id = track.track_id



            if SHOW_DETECT:

                cv2.rectangle(
                    frame,
                    (x, y),
                    (w, h),
                    RGB_COLORS["green"],
                    2
                )



            if SHOW_TRACKING_ID:

                cv2.putText(
                    frame,
                    str(track_id),
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    RGB_COLORS["green"],
                    2
                )
        if SHOW_DETECT:
            cv2.putText(
                frame,
                f"Crowd count: {human_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                3
            )
        if preview_bounds is not None:
            display_frame = resize_for_display(frame, *preview_bounds)
            cv2.imshow("Processed Output", display_frame)

        else:

            progress(processed_frames)



        if cv2.waitKey(1) & 0xFF == ord('q'):
            exit_reason = "user_stop"
            break

    # A recording may end between samples. Use the last decoded frame.
    exit_time = datetime.datetime.now() if IS_CAM else frame_count
    _end_video(tracker, exit_time, storage, exit_reason)

    cv2.destroyAllWindows()

    return ProcessingStats(
        decoded_frames=frame_count,
        processed_frames=processed_frames,
        elapsed_seconds=time.perf_counter() - started,
        source_fps=source_fps,
        exit_reason=exit_reason,
    )
