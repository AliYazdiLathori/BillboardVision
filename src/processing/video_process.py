import datetime
import math
import time

import imutils
import cv2
import tkinter as tk


from src.tracking.tracking import detect_human
from src.utils.colors import RGB_COLORS
from src.utils.progress import progress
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


def resize_for_display(frame, max_width, max_height):

        height, width = frame.shape[:2]

        scale = min(
            max_width / width,
            max_height / height,
            1.0
        )

        new_width = int(width * scale)
        new_height = int(height * scale)

        return cv2.resize(
            frame,
            (new_width, new_height)
        )


def video_process(cap,frame_size,encoder,tracker,storage,detector_obj,pose_estimator,body_orientation_estimator,shadow_observer=None):

    camera_start = None
    source_fps = None
    if IS_CAM:
        camera_start = time.monotonic()
        record_interval = 1
    else:
        reported_fps = cap.get(cv2.CAP_PROP_FPS)
        if reported_fps is None or not math.isfinite(reported_fps):
            raise ValueError("Missing or non-finite source FPS")
        source_fps = float(reported_fps)
        if source_fps <= 0:
            source_fps = 30.0
        record_interval = int(source_fps / DATA_RECORD_RATE)

    frame_count = 0
    display_frame_count = 0



    while True:


        ret, original_frame = cap.read()



        if not ret:
            exit_reason = "video_end"
            break



        frame_count += 1



        # Avoid integer overflow
        if frame_count > 1000000:

            frame_count = 0
            display_frame_count = 0



        # Process only selected frames
        if frame_count % record_interval != 0:
            continue

        # Timestamp the sample before resizing and inference.
        frame_index = frame_count - 1
        sample_time_s = calculate_sample_time(
            frame_index, source_fps, camera_start
        )
        display_frame_count += 1



        lower_res_frame = imutils.resize(
            original_frame,
            width=frame_size
        )



        record_time = datetime.datetime.now() if IS_CAM else frame_count



        humans_detected, expired = detect_human(detector_obj,lower_res_frame,encoder,tracker,record_time)

        #Convert coordination of tracks on Low resolution frame to the original video resolution
        tracking_h, tracking_w = lower_res_frame.shape[:2]

        original_h, original_w = original_frame.shape[:2]


        scale_x = original_w / tracking_w
        scale_y = original_h / tracking_h

        for track in humans_detected:

            x1, y1, x2, y2 = map(
                int,
                track.to_tlbr().tolist()
            )


            original_bbox = [
                int(x1 * scale_x),
                int(y1 * scale_y),
                int(x2 * scale_x),
                int(y2 * scale_y)
            ]


            track.original_bbox = original_bbox




        #Estimate the pose of confirmed trackes
        pose_results = pose_estimator.estimate_batch(original_frame,humans_detected)

        # Attach pose and calculate body orientation
        for track in humans_detected:


            track.pose = None
            track.body_orientation = None


            if track.track_id not in pose_results:
                continue


            # Save pose
            track.pose = pose_results[
                track.track_id
            ]


            # Bounding box
            bbox = track.original_bbox


            # Estimate body orientation
            body_orientation = body_orientation_estimator.estimate(
                track.pose,
                bbox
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
                frame_index, sample_time_s, humans_detected, original_frame.shape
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



        human_count = len(humans_detected)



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



        if DATA_RECORD:

            storage.save_crowd(
                time=record_time,
                human_count=human_count
            )



        

        if SHOW_PROCESSING_OUTPUT:

            # get the display resoution 
            root = tk.Tk()

            screen_width = root.winfo_screenwidth()
            screen_height = root.winfo_screenheight()

            root.destroy()

            # adjust the video to the monitor size
            display_frame = resize_for_display(
                frame,
                screen_width,
                screen_height
            )

            cv2.imshow(
                "Processed Output",
                display_frame
            )

        else:

            progress(display_frame_count)



        if cv2.waitKey(1) & 0xFF == ord('q'):
            exit_reason = "user_stop"
            break

    # A recording may end between samples. Use the last decoded frame.
    exit_time = datetime.datetime.now() if IS_CAM else frame_count
    _end_video(tracker, exit_time, storage, exit_reason)

    cv2.destroyAllWindows()

    if camera_start is not None:
        elapsed = time.monotonic() - camera_start
        return frame_count / elapsed if elapsed > 0 else None
    return source_fps
