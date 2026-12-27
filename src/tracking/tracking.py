import numpy as np

from .deep_sort.detection import Detection
from .deep_sort.track import Track


def detect_human(
    detector_obj, frame, encoder, tracker, frame_time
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

    # An empty sample still counts toward each track's missed-update limit.
    tracker.predict()
    expired, associations = tracker.update(detections, frame_time)

    if not detections:
        return [], expired, associations

    visible = [
        track for track in tracker.tracks
        if track.is_confirmed() and track.time_since_update <= 5
    ]
    return visible, expired, associations
