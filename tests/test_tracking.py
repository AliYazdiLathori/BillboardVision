import unittest
from unittest.mock import Mock, call

from src.tracking.deep_sort.nn_matching import NearestNeighborDistanceMetric
from src.tracking.deep_sort.tracker import Tracker
from src.tracking.tracking import detect_human


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.detector = Mock()
        self.encoder = Mock(return_value=[[1.0, 0.0]])
        metric = NearestNeighborDistanceMetric("cosine", 0.7)
        self.tracker = Tracker(
            metric, max_age_seconds=3, prediction_timeout_seconds=1, n_init=3
        )

    def sample(self, time, score=None, *, sample_time_s=None):
        if score is None:
            self.detector.detect.return_value = ([], [], [])
        else:
            self.detector.detect.return_value = (
                [[10, 20, 40, 80]], [score], [(30, 60)]
            )
        return detect_human(
            self.detector, None, self.encoder, self.tracker, time,
            sample_time_s=time if sample_time_s is None else sample_time_s,
        )

    def confirm_person(self):
        for time in (1, 2, 3):
            self.sample(time, 0.9)
        (person,) = self.tracker.tracks
        self.assertTrue(person.is_confirmed())
        return person

    def test_empty_sample_predicts_then_updates_once(self):
        self.tracker = Mock(tracks=[])
        self.tracker.update.return_value = ([], [])
        self.assertEqual(self.sample(12), ([], [], []))
        self.assertEqual(
            self.tracker.mock_calls,
            [call.predict(), call.update([], 12, sample_time_s=12)]
        )
        self.encoder.assert_not_called()

    def test_no_boxes_from_detector_counts_as_a_miss(self):
        person = self.confirm_person()
        self.encoder.reset_mock()
        self.assertEqual(self.sample(4), ([person], [], []))
        self.encoder.assert_not_called()
        self.assertEqual(person.time_since_update, 1)

    def test_overlapping_people_reach_tracker_in_detector_order(self):
        boxes = [[10, 20, 40, 80], [25, 20, 40, 80]]
        centers = [(30, 60), (45, 60)]
        self.detector.detect.return_value = (boxes, [0.7, 0.9], centers)
        self.encoder.return_value = [[1.0, 0.0], [0.0, 1.0]]
        tracker = Mock(tracks=[])
        tracker.update.return_value = ([], [])
        detect_human(
            self.detector, None, self.encoder, tracker, 1, sample_time_s=0
        )
        self.assertEqual(self.encoder.call_args.args[1].tolist(), boxes)
        detections, _ = tracker.update.call_args.args
        self.assertEqual([d.tlwh.tolist() for d in detections], boxes)
        self.assertEqual([d.confidence for d in detections], [0.7, 0.9])
        self.assertEqual([tuple(d.centroid) for d in detections], centers)
        self.assertEqual([d.feature.tolist() for d in detections],
                         self.encoder.return_value)

    def test_normal_detections_keep_the_same_identity(self):
        for time in (1, 2, 3, 4):
            visible, expired, associations = self.sample(time, 0.9)
            (person,) = self.tracker.tracks
            ((track, detection),) = associations
            self.assertIs(track, person)
            self.assertEqual(track.track_id, 1)
            self.assertEqual(track.is_tentative(), time < 3)
            self.assertEqual(detection.confidence, 0.9)
            self.assertEqual(visible, [] if time < 3 else [person])
            self.assertEqual(expired, [])
        self.assertEqual(person.hits, 4)
        self.assertEqual(person.time_since_update, 0)
        self.assertEqual(self.encoder.call_count, 4)

    def test_reordered_detections_preserve_measurements_by_track_id(self):
        boxes = [[10, 20, 40, 80], [310, 20, 40, 80]]
        self.detector.detect.return_value = (
            boxes, [0.8, 0.9], [(30, 60), (330, 60)]
        )
        self.encoder.return_value = [[1.0, 0.0], [0.0, 1.0]]
        for time in (1, 2, 3):
            detect_human(
                self.detector, None, self.encoder, self.tracker, time,
                sample_time_s=time,
            )
        left, right = self.tracker.tracks
        self.assertTrue(left.is_confirmed() and right.is_confirmed())

        # Reverse the order and shift both boxes so the Kalman estimates
        # differ from the detector measurements.
        self.detector.detect.return_value = (
            [[306, 20, 40, 80], [14, 20, 40, 80]],
            [0.95, 0.87], [(326, 60), (34, 60)],
        )
        self.encoder.return_value = [[0.0, 1.0], [1.0, 0.0]]
        _, _, pairs = detect_human(
            self.detector, None, self.encoder, self.tracker, 4, sample_time_s=4
        )
        self.assertEqual(len(pairs), 2)
        measurements = {
            track.track_id: (det.to_tlbr().tolist(), det.confidence)
            for track, det in pairs
        }
        self.assertEqual(measurements, {
            left.track_id: ([14, 20, 54, 100], 0.87),
            right.track_id: ([306, 20, 346, 100], 0.95),
        })

    def test_existing_and_new_track_each_get_one_detection(self):
        existing = self.confirm_person()
        self.detector.detect.return_value = (
            [[310, 20, 40, 80], [10, 20, 40, 80]],
            [0.75, 0.85], [(330, 60), (30, 60)],
        )
        self.encoder.return_value = [[0.0, 1.0], [1.0, 0.0]]
        visible, expired, pairs = detect_human(
            self.detector, None, self.encoder, self.tracker, 4, sample_time_s=4
        )
        self.assertEqual(visible, [existing])
        self.assertEqual(expired, [])
        _, new = self.tracker.tracks
        self.assertTrue(new.is_tentative())
        self.assertCountEqual(
            [(track, det.confidence) for track, det in pairs],
            [(existing, 0.85), (new, 0.75)],
        )

    def test_only_matched_detections_advance_last_observed_time(self):
        self.sample(10, 0.9, sample_time_s=1.0)
        (person,) = self.tracker.tracks
        self.assertEqual(person.entry_time, 10)
        self.assertEqual(person.last_observed_time, 10)
        self.assertIsNone(person.exit_time)
        self.assertIsNone(person.exit_reason)

        for time in (15, 20):
            self.sample(time, 0.9, sample_time_s=time / 10)
            self.assertEqual(person.last_observed_time, time)

        self.sample(25, sample_time_s=2.5)
        self.assertEqual(person.last_observed_time, 20)
        self.assertEqual(person.last_observed_s, 2.0)
        self.sample(30, 0.9, sample_time_s=3.0)
        self.assertEqual(person.last_observed_s, 3.0)
        self.assertEqual(self.tracker.tracks, [person])
        self.assertEqual(person.entry_time, 10)
        self.assertEqual(person.last_observed_time, 30)
        self.assertIsNone(person.exit_time)
        self.assertIsNone(person.exit_reason)

    def test_brief_gap_keeps_prediction_then_reacquires_person(self):
        person = self.confirm_person()
        self.assertEqual(self.sample(4), ([person], [], []))
        self.assertEqual(self.tracker.tracks, [person])
        self.assertEqual(person.time_since_update, 1)
        visible, expired, pairs = self.sample(5, 0.8)
        self.assertEqual(visible, [person])
        self.assertEqual(expired, [])
        ((track, detection),) = pairs
        self.assertIs(track, person)
        self.assertEqual(detection.confidence, 0.8)
        self.assertEqual(person.time_since_update, 0)
        self.assertEqual(person.hits, 4)

    def test_confirmed_track_expires_once_after_max_age(self):
        person = self.confirm_person()
        for time in (4, 5, 6):
            expected = [person] if time == 4 else []
            self.assertEqual(self.sample(time), (expected, [], []))
            self.assertEqual(self.tracker.tracks, [person])
            self.assertEqual(person.time_since_update, time - 3)

        self.assertEqual(self.sample(7), ([], [person], []))
        self.assertEqual(person.last_observed_time, 3)
        self.assertEqual(person.exit_time, 7)
        self.assertEqual(person.exit_reason, "expired")
        self.assertEqual(self.tracker.tracks, [])
        self.assertEqual(self.sample(8), ([], [], []))

    def test_many_misses_keep_history_and_allow_matching_at_deadline(self):
        person = self.confirm_person()
        for step in range(1, 30):
            visible, expired, pairs = self.sample(
                3 + step, sample_time_s=3 + step / 10
            )
            self.assertEqual(visible, [person] if step <= 10 else [])
            self.assertEqual((expired, pairs), ([], []))
        self.assertEqual(len(person.positions), 3)
        self.assertEqual(person.last_observed_s, 3)
        visible, expired, pairs = self.sample(33, 0.9, sample_time_s=6.0)
        self.assertEqual((visible, expired), ([person], []))
        self.assertIs(pairs[0][0], person)
        self.assertEqual(len(person.positions), 4)
        self.assertEqual(
            self.sample(34, sample_time_s=7.0), ([person], [], [])
        )
        self.assertEqual(self.sample(35, sample_time_s=7.0001), ([], [], []))

    def test_long_pause_expires_before_matching_the_same_detection(self):
        person = self.confirm_person()
        visible, expired, pairs = self.sample(4, 0.9, sample_time_s=6.0001)
        self.assertEqual((visible, expired), ([], [person]))
        self.assertEqual(person.exit_time, 4)
        self.assertEqual(person.last_observed_time, 3)
        self.assertNotIn(person.track_id, self.tracker.metric.samples)
        ((new, _),) = pairs
        self.assertNotEqual(new.track_id, person.track_id)
        self.assertTrue(new.is_tentative())
        self.assertEqual(self.tracker.tracks, [new])

    def test_zero_timeout_hides_predictions_but_keeps_identity(self):
        self.tracker = Tracker(
            self.tracker.metric, max_age_seconds=2.5,
            prediction_timeout_seconds=0,
        )
        person = self.confirm_person()
        # A zero timeout disables predictions even on a repeated timestamp.
        self.assertEqual(self.sample(4, sample_time_s=3.0), ([], [], []))
        self.assertEqual(self.tracker.tracks, [person])
        self.assertEqual(self.sample(5, sample_time_s=5.6), ([], [person], []))

    def test_recent_track_has_matching_priority_after_a_gap(self):
        # Identical boxes make both tracks plausible. Distinct appearance
        # features let us update only the second track before the tie.
        box = [10, 20, 40, 80]
        self.detector.detect.return_value = (
            [box, box], [0.9, 0.9], [(30, 60), (30, 60)]
        )
        self.encoder.return_value = [[1.0, 0.0], [0.0, 1.0]]
        for i in range(3):
            detect_human(
                self.detector, None, self.encoder, self.tracker, i + 1,
                sample_time_s=i / 10,
            )
        older, recent = self.tracker.tracks
        self.encoder.return_value = [[0.0, 1.0]]
        self.sample(4, 0.9, sample_time_s=0.3)
        self.assertEqual(older.time_since_update, 1)
        self.encoder.return_value = [[1.0, 1.0]]
        _, _, pairs = self.sample(5, 0.9, sample_time_s=0.4)
        self.assertIs(pairs[0][0], recent)

    def test_invalid_timeouts_are_rejected(self):
        for age, timeout in (
            (0, 0), (-1, 0), (float("inf"), 1), (float("nan"), 1),
            (3, -1), (3, 4), (3, float("inf")), (3, float("nan")),
        ):
            with (
                self.subTest(age=age, timeout=timeout),
                self.assertRaises(ValueError),
            ):
                Tracker(
                    self.tracker.metric, max_age_seconds=age,
                    prediction_timeout_seconds=timeout,
                )

    def test_expiry_timing_is_independent_of_other_pedestrians(self):
        person = self.confirm_person()
        # A second person appears far away with a different appearance.
        self.detector.detect.return_value = (
            [[310, 20, 40, 80]], [0.9], [(330, 60)]
        )
        self.encoder.return_value = [[0.0, 1.0]]
        for time in (4, 5, 6, 7):
            visible, expired, pairs = detect_human(
                self.detector, None, self.encoder, self.tracker, time,
                sample_time_s=time,
            )
            self.assertEqual(person in visible, time == 4)
            self.assertEqual(expired, [person] if time == 7 else [])
            ((observed, detection),) = pairs
            self.assertIsNot(observed, person)
            self.assertEqual(detection.tlwh.tolist(), [310, 20, 40, 80])
            if time == 4:
                # The missed person can still be displayed as a prediction.
                self.assertEqual(visible, [person])
                self.assertTrue(observed.is_tentative())

        self.assertEqual(person.last_observed_time, 3)
        self.assertEqual(person.exit_time, 7)
        (other,) = visible
        self.assertNotEqual(other.track_id, person.track_id)
        self.assertEqual(other.last_observed_time, 7)

    def test_tentative_track_is_discarded_on_first_miss(self):
        _, _, pairs = self.sample(1, 0.9)
        (person,) = self.tracker.tracks
        ((track, detection),) = pairs
        self.assertIs(track, person)
        self.assertTrue(person.is_tentative())
        self.assertEqual(self.sample(2), ([], [], []))
        self.assertEqual(detection.confidence, 0.9)
        self.assertTrue(person.is_deleted())
        self.assertEqual(self.tracker.tracks, [])
