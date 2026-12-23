import importlib.util
import sys
import unittest
from unittest.mock import Mock, call, patch

from src.tracking.deep_sort.nn_matching import NearestNeighborDistanceMetric
from src.tracking.deep_sort.tracker import Tracker


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load a private copy so tests need no video file and leave settings
        # unchanged for other tests.
        spec = importlib.util.find_spec("src.tracking.tracking")
        cls.tracking = importlib.util.module_from_spec(spec)
        settings = Mock(MIN_CONF=0.2, NMS_THRESH=0.2)
        with patch.dict(sys.modules, {"src.config.setting": settings}):
            spec.loader.exec_module(cls.tracking)

    def setUp(self):
        self.detector = Mock()
        self.encoder = Mock(return_value=[[1.0, 0.0]])
        metric = NearestNeighborDistanceMetric("cosine", 0.7)
        self.tracker = Tracker(metric, max_age=3, n_init=3)

    def sample(self, time, score=None):
        if score is None:
            self.detector.detect.return_value = ([], [], [])
        else:
            self.detector.detect.return_value = (
                [[10, 20, 40, 80]], [score], [(30, 60)]
            )
        return self.tracking.detect_human(
            self.detector, None, self.encoder, self.tracker, time
        )

    def confirm_person(self):
        for time in (1, 2, 3):
            self.sample(time, 0.9)
        (person,) = self.tracker.tracks
        self.assertTrue(person.is_confirmed())
        return person

    def test_empty_sample_predicts_then_updates_once(self):
        self.tracker = Mock(tracks=[])
        self.tracker.update.return_value = []
        self.assertEqual(self.sample(12), ([], []))
        self.assertEqual(
            self.tracker.mock_calls, [call.predict(), call.update([], 12)]
        )
        self.encoder.assert_not_called()

    def test_all_boxes_rejected_by_nms_count_as_a_miss(self):
        person = self.confirm_person()
        self.encoder.reset_mock()
        self.assertEqual(self.sample(4, 0.1), ([], []))
        self.encoder.assert_not_called()
        self.assertEqual(person.time_since_update, 1)

    def test_normal_detections_keep_the_same_identity(self):
        self.assertEqual(self.sample(1, 0.9), ([], []))
        (person,) = self.tracker.tracks
        self.assertEqual(self.sample(2, 0.9), ([], []))
        self.assertEqual(self.sample(3, 0.9), ([person], []))
        self.assertEqual(self.sample(4, 0.9), ([person], []))
        self.assertEqual(person.hits, 4)
        self.assertEqual(person.time_since_update, 0)
        self.assertEqual(self.encoder.call_count, 4)

    def test_only_matched_detections_advance_last_observed_time(self):
        self.sample(10, 0.9)
        (person,) = self.tracker.tracks
        self.assertEqual(person.entry_time, 10)
        self.assertEqual(person.last_observed_time, 10)
        self.assertIsNone(person.exit_time)
        self.assertIsNone(person.exit_reason)

        for time in (15, 20):
            self.sample(time, 0.9)
            self.assertEqual(person.last_observed_time, time)

        self.sample(25)
        self.assertEqual(person.last_observed_time, 20)
        self.sample(30, 0.9)
        self.assertEqual(self.tracker.tracks, [person])
        self.assertEqual(person.entry_time, 10)
        self.assertEqual(person.last_observed_time, 30)
        self.assertIsNone(person.exit_time)
        self.assertIsNone(person.exit_reason)

    def test_brief_gap_hides_predictions_then_reacquires_person(self):
        person = self.confirm_person()
        self.assertEqual(self.sample(4), ([], []))
        self.assertEqual(self.tracker.tracks, [person])
        self.assertEqual(person.time_since_update, 1)
        self.assertEqual(self.sample(5, 0.9), ([person], []))
        self.assertEqual(person.time_since_update, 0)
        self.assertEqual(person.hits, 4)

    def test_confirmed_track_expires_once_after_max_age(self):
        person = self.confirm_person()
        for time in (4, 5, 6):
            self.assertEqual(self.sample(time), ([], []))
            self.assertEqual(self.tracker.tracks, [person])
            self.assertEqual(person.time_since_update, time - 3)

        self.assertEqual(self.sample(7), ([], [person]))
        self.assertEqual(person.last_observed_time, 3)
        self.assertEqual(person.exit_time, 7)
        self.assertEqual(person.exit_reason, "expired")
        self.assertEqual(self.tracker.tracks, [])
        self.assertEqual(self.sample(8), ([], []))

    def test_expiry_timing_is_independent_of_other_pedestrians(self):
        person = self.confirm_person()
        # A second person appears far away with a different appearance.
        self.detector.detect.return_value = (
            [[310, 20, 40, 80]], [0.9], [(330, 60)]
        )
        self.encoder.return_value = [[0.0, 1.0]]
        for time in (4, 5, 6, 7):
            visible, expired = self.tracking.detect_human(
                self.detector, None, self.encoder, self.tracker, time
            )
            self.assertEqual(expired, [person] if time == 7 else [])

        self.assertEqual(person.last_observed_time, 3)
        self.assertEqual(person.exit_time, 7)
        (other,) = visible
        self.assertNotEqual(other.track_id, person.track_id)
        self.assertEqual(other.last_observed_time, 7)

    def test_tentative_track_is_discarded_on_first_miss(self):
        self.sample(1, 0.9)
        (person,) = self.tracker.tracks
        self.assertTrue(person.is_tentative())
        self.assertEqual(self.sample(2), ([], []))
        self.assertTrue(person.is_deleted())
        self.assertEqual(self.tracker.tracks, [])
