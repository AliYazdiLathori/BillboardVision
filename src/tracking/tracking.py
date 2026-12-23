import cv2
import numpy as np

from src.config.setting import MIN_CONF, NMS_THRESH
from .deep_sort.detection import Detection


def detect_human(detector_obj, frame, encoder, tracker, frame_time):
    """Advance Deep SORT one sample and return visible and expired tracks."""
    boxes, confidences, centroids = detector_obj.detect(frame)
    detections = []

    if len(boxes) > 0:
        indices = cv2.dnn.NMSBoxes(boxes, confidences, MIN_CONF, NMS_THRESH)
        if len(indices) > 0:
            indices = np.array(indices).reshape(-1)
            filtered_boxes = np.array([boxes[i] for i in indices])
            features = encoder(frame, filtered_boxes)
            detections = [
                Detection(box, confidences[i], np.array(centroids[i]), feature)
                for i, box, feature in zip(indices, filtered_boxes, features)
            ]

    # An empty sample still counts toward each track's missed-update limit.
    tracker.predict()
    expired = tracker.update(detections, frame_time)

    if not detections:
        return [], expired

    visible = [
        track for track in tracker.tracks
        if track.is_confirmed() and track.time_since_update <= 5
    ]
    return visible, expired
