import numpy as np

from .deep_sort.detection import Detection
from .deep_sort.track import Track


def detect_human(
    detector_obj, frame, encoder, tracker, frame_time, *, sample_time_s: float
) -> tuple[list[Track], list[Track], list[tuple[Track, Detection]]]:
    """Return visible tracks, expired tracks and current (track, detection) pairs.

    Visible tracks can include predictions. Pairs only represent measurements
    from this sample and also include tentative tracks.
    """
    boxes, confidences, centroids = detector_obj.detect(frame)
    detections = []

    # YOLO already handles confidence filtering and duplicate suppression.
    if len(boxes) > 0:
        features = encoder(frame, np.asarray(boxes))
        detections = [
            Detection(box, score, np.asarray(center), feature)
            for box, score, center, feature in zip(
                boxes, confidences, centroids, features, strict=True
            )
        ]

    # Even an empty sample advances predictions and expiry for each track.
    tracker.predict()
    expired, associations = tracker.update(
        detections, frame_time, sample_time_s=sample_time_s
    )

    visible = [
        track for track in tracker.tracks
        if track.is_confirmed()
        and track.observed_within(
            sample_time_s, tracker.prediction_timeout_seconds
        )
    ]
    return visible, expired, associations
