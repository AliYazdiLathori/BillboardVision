# vim: expandtab:ts=4:sw=4
from __future__ import absolute_import
import math

import numpy as np
from . import kalman_filter
from . import linear_assignment
from . import iou_matching
from .detection import Detection
from .track import Track


class Tracker:
    """
    This is the multi-target tracker.

    Parameters
    ----------
    metric : nn_matching.NearestNeighborDistanceMetric
        A distance metric for measurement-to-track association.
    max_age_seconds : float
        Maximum time since a confirmed track's last detection for matching.
    prediction_timeout_seconds : float
        Maximum time to display a confirmed track without a current detection.
    n_init : int
        Number of consecutive detections before the track is confirmed. The
        track state is set to `Deleted` if a miss occurs within the first
        `n_init` frames.

    Attributes
    ----------
    metric : nn_matching.NearestNeighborDistanceMetric
        The distance metric used for measurement to track association.
    n_init : int
        Number of frames that a track remains in initialization phase.
    kf : kalman_filter.KalmanFilter
        A Kalman filter to filter target trajectories in image space.
    tracks : List[Track]
        The list of active tracks at the current time step.

    """

    def __init__(
        self, metric, max_iou_distance=0.7, *, max_age_seconds: float,
        prediction_timeout_seconds: float, n_init=3,
    ):
        if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
            raise ValueError("TRACK_MAX_AGE must be positive and finite")
        if not 0 <= prediction_timeout_seconds <= max_age_seconds:
            raise ValueError(
                "TRACK_PREDICTION_TIMEOUT must be between 0 and TRACK_MAX_AGE"
            )
        self.metric = metric
        self.max_iou_distance = max_iou_distance
        self.max_age_seconds = max_age_seconds
        self.prediction_timeout_seconds = prediction_timeout_seconds
        self.n_init = n_init

        self.kf = kalman_filter.KalmanFilter()
        self.tracks = []
        self._next_id = 1

    def predict(self):
        """Propagate track state distributions one time step forward.

        This function should be called once every time step, before `update`.
        """
        for track in self.tracks:
            track.predict(self.kf)

    def update(
        self, detections: list[Detection], time, *, sample_time_s: float
    ) -> tuple[list[Track], list[tuple[Track, Detection]]]:
        """Perform measurement update and track management.

        Parameters
        ----------
        detections : List[deep_sort.detection.Detection]
            A list of detections at the current time step.
        time : int or datetime
            Source frame number or camera time of this sample.
        sample_time_s : float
            Elapsed recording time or monotonic camera time in seconds.

        Returns
        -------
        expired : list of Track
            Confirmed tracks that expired on this sample.
        associations : list of (Track, Detection)
            One pair per current detection, including new tentative tracks.
            Tracks are mutable. Read their state before the next prediction.

        """
        # A late detection must not revive an expired identity, even if
        # this is the first sample after a long pause in capture.
        expired = []
        for track in self.tracks:
            if track.is_confirmed() and not track.observed_within(
                sample_time_s, self.max_age_seconds
            ):
                track.mark_expired(time)
                expired.append(track)
        self.tracks = [t for t in self.tracks if not t.is_recorded()]

        matches, unmatched_tracks, unmatched_detections = self._match(detections)

        associations = []
        for track_idx, detection_idx in matches:
            track = self.tracks[track_idx]
            detection = detections[detection_idx]
            track.update(self.kf, detection, time, sample_time_s=sample_time_s)
            associations.append((track, detection))
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        for detection_idx in unmatched_detections:
            detection = detections[detection_idx]
            track = self._initiate_track(detection, time, sample_time_s)
            associations.append((track, detection))
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        # Update distance metric.
        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        features, targets = [], []
        for track in self.tracks:
            if not track.is_confirmed():
                continue
            features += track.features
            targets += [track.track_id for _ in track.features]
            track.features = []
        self.metric.partial_fit(
            np.asarray(features), np.asarray(targets), active_targets)

        return expired, associations

    def _match(self, detections):

        def gated_metric(tracks, dets, track_indices, detection_indices):
            features = np.array([dets[i].feature for i in detection_indices])
            targets = np.array([tracks[i].track_id for i in track_indices])
            cost_matrix = self.metric.distance(features, targets)
            cost_matrix = linear_assignment.gate_cost_matrix(
                self.kf, cost_matrix, tracks, dets, track_indices,
                detection_indices)

            return cost_matrix

        # Split track set into confirmed and unconfirmed tracks.
        confirmed_tracks = [
            i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [
            i for i, t in enumerate(self.tracks) if not t.is_confirmed()]

        # Associate confirmed tracks using appearance features.
        matches_a, unmatched_tracks_a, unmatched_detections = \
            linear_assignment.matching_cascade(
                gated_metric, self.metric.matching_threshold,
                self.tracks, detections, confirmed_tracks)

        # Associate remaining tracks together with unconfirmed tracks using IOU.
        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a if
            self.tracks[k].time_since_update == 1]
        unmatched_tracks_a = [
            k for k in unmatched_tracks_a if
            self.tracks[k].time_since_update != 1]
        matches_b, unmatched_tracks_b, unmatched_detections = \
            linear_assignment.min_cost_matching(
                iou_matching.iou_cost, self.max_iou_distance, self.tracks,
                detections, iou_track_candidates, unmatched_detections)

        matches = matches_a + matches_b
        unmatched_tracks = list(set(unmatched_tracks_a + unmatched_tracks_b))
        return matches, unmatched_tracks, unmatched_detections

    def _initiate_track(
        self, detection: Detection, time, sample_time_s: float
    ) -> Track:
        mean, covariance = self.kf.initiate(detection.to_xyah())
        track = Track(
            mean, covariance, self._next_id, time, detection.centroid,
            self.n_init, sample_time_s=sample_time_s,
            feature=detection.feature,
        )
        self.tracks.append(track)
        self._next_id += 1
        return track
